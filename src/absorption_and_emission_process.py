"""Wrapped @njit functions for the absorption/emission physics kernel."""

import math

import numpy as np
import scipy.constants as scc
from numba import get_num_threads, get_thread_id, njit, prange, uint64

from src.rng import keyed_uniform

from util.simulation_typing import (
    ECSAtoms,
    ECSLasers,
    F64Array,
    I32Array,
    I64Array,
    LightAtomInteraction,
    MagneticField,
)

# Local intensities below this are treated as dark. Worst case (resonant,
# two-level) the discarded scattering rate is (Γ/2)·I/I_sat ≈ 0.7 s⁻¹,
# i.e. ≪ 1 event over any realistic flight time.
MIN_INTENSITY = 1e-6  # W/m²


@njit(inline="always")
def _advance_with_gravity(
    positions: F64Array,
    velocities: F64Array,
    atom_id: int,
    vel: F64Array,
    dt: float,
) -> None:
    """Translate one atom by vel·dt and apply the gravity kick to v_y."""
    positions[atom_id, 0] += vel[0] * dt
    positions[atom_id, 1] += vel[1] * dt
    positions[atom_id, 2] += vel[2] * dt
    velocities[atom_id, 1] -= scc.g * dt


@njit(inline="always")
def _next_step_length(
    prev_len: float,
    db: float,
    last_ds: float,
    step_cap: float,
    step_max: float,
) -> float:
    """Field-change controller: next sub-step length so that the field VECTOR changes by ~step_cap (T).

    db = |dB| over the last sub-step of length last_ds (m). Growth <= x2, result in [1 um, step_max].
    """
    new_len = 0.9 * step_cap * last_ds / db if db > 0.0 else 2.0 * prev_len
    return max(min(new_len, 2.0 * prev_len, step_max), 1e-6)


@njit(parallel=True)
def absorption_and_emission_default_timestep(
    atom_ids: I32Array,
    simulation_atoms: ECSAtoms,
    lasers: ECSLasers,
    simulation_interaction: LightAtomInteraction,
    magnetic_field: MagneticField,
    excitation_counter: I64Array,
    default_timestep: float,
    kernel_seed: np.uint64,
    step: np.uint64,
    beam_photons: I64Array,
    excitation_hist: I64Array | None = None,
    substep_counter: I64Array | None = None,
    step_cap: float = 0.0,
    step_max: float = 1e-4,
) -> None:
    """Advance the given atoms over one default timestep (core physics kernel).

    For each alive atom this samples scattering events, applies recoil, and
    advances position/clock until the default timestep is consumed. Mutates
    ``simulation_atoms`` and ``excitation_counter`` in place.

    Parameters
    ----------
    atom_ids : ndarray
        Indices of the atoms to process.
    simulation_atoms : ECSAtoms
        Atom container; positions/velocities/clocks updated in place.
    lasers : ECSLasers
        Laser beams.
    simulation_interaction : LightAtomInteraction
        Interaction model providing rates and branching ratios.
    magnetic_field : MagneticField
        Field model used for Zeeman shifts and adaptive stepping.
    excitation_counter : ndarray
        Per-atom scattering-event counter, incremented in place.
    default_timestep : float
        Length of the step, in s.
    kernel_seed : np.uint64
        RNG key from the run's random_seed (src/rng.py).
    step : np.uint64
        Step index, RNG counter: every draw = f(kernel_seed, atom, step, draw).
    beam_photons : ndarray
        int64 (n_lasers,): scattering events per beam (the beam that drove the
        absorption) are added in place.
    excitation_hist : ndarray, optional
        int64 (n_ground_states, 3): events per (ground state, absorbed
        polarization) are added in place.
    substep_counter : ndarray, optional
        Per-thread ``int64`` cells (length >= n_threads). Each inner while-loop
        iteration (one substep) increments ``substep_counter[tid]``. Lightweight
        benchmark instrumentation (plan 04-06): purely additive, touches no
        physics branch; the total is reduced (summed) in the Python driver.
    step_cap : float, optional
        Field-change sub-step control, in T: sub-steps are sized so that the
        field vector seen along the path changes by about ``step_cap``.
        0 = |B| tiers of the field model.
    step_max : float, optional
        Upper bound of the sub-step length with ``step_cap > 0``, in m.
    """
    n_lasers = lasers.n_lasers
    laser_handedness = lasers.handedness
    wave_vectors = lasers.wave_vectors
    # Laser parameters as plain arrays, read by scalar index in the prange: a
    # jitclass attribute read or row view per laser and sub-step is an atomic
    # refcount update on memory shared by all threads (LB-2026-12-04-02).
    laser_origins = lasers.origins
    laser_directions = lasers.normalized_directions
    laser_waists = lasers.beam_waists
    laser_wavelengths = lasers.beam_wavelengths
    laser_intensities = lasers.initial_intensities
    laser_refractive_indices = lasers.refractive_indices
    laser_frequencies = lasers.beam_frequencies
    laser_detunings = lasers.detunings
    transition_frequency = simulation_atoms.transition_frequency
    natural_linewidth = simulation_atoms.natural_linewidth
    atom_mass = simulation_atoms.mass
    n_ground_states = simulation_interaction.number_of_ground_states
    n_excited_states = simulation_interaction.number_of_excited_states

    # Sparse per-call clock indexed by `idx`, not by `atom_id`. Avoids a
    # zero-fill over n_atoms_total each step (was O(N_total), now O(N_alive)).
    accumulated_times = np.zeros(atom_ids.size, dtype=np.float64)

    # Hoist jitclass attribute lookups so the inner loop touches plain arrays.
    positions_arr = simulation_atoms.positions
    velocities_arr = simulation_atoms.velocities
    groundstates_arr = simulation_atoms.groundstates
    max_step_lengths_arr = simulation_atoms.max_step_lengths
    b_vec_arr = simulation_atoms.magnetic_field_vectors
    b_norm_arr = simulation_atoms.magnetic_field_strength
    pending_tau_arr = simulation_atoms.pending_optical_depth

    # THREAD-LOCAL WORKSPACES: allocate once per call (shape = (nthreads, ...))
    nthreads = get_num_threads()
    work_intensity = np.empty((nthreads, n_lasers), dtype=np.float64)
    work_doppler = np.empty((nthreads, n_lasers), dtype=np.float64)
    work_relI = np.empty((nthreads, n_lasers, 3), dtype=np.float64)
    work_sat = np.empty(
        (nthreads, n_lasers, n_excited_states, 3), dtype=np.float64
    )
    work_exc_rates = np.empty(
        (nthreads, n_lasers, n_excited_states, 3), dtype=np.float64
    )
    # Zeeman shifts depend on (gs, ex, pol, B) — independent of the laser. We
    # precompute the effective transition frequency f₀ + Δ_Zeeman once per
    # while-iter as a 2D table, saving n_lasers× shift evaluations.
    work_eff_trans_freq = np.empty(
        (nthreads, n_excited_states, 3), dtype=np.float64
    )
    # Line strengths are laser-independent too: one lookup per substep.
    work_strength = np.empty(
        (nthreads, n_excited_states, 3), dtype=np.float64
    )
    work_branch = np.empty(
        (nthreads, n_excited_states, n_ground_states, 3), dtype=np.float64
    )
    work_hist = np.zeros((nthreads, n_ground_states, 3), dtype=np.int64)
    work_beam = np.zeros((nthreads, n_lasers), dtype=np.int64)

    for idx in prange(atom_ids.size):
        atom_id = atom_ids[idx]
        tid = get_thread_id()
        # keyed RNG: draw counter and Philox block, fresh per atom-step
        draw = 0
        block = (uint64(0), uint64(0), uint64(0), uint64(0))

        # local references into per-thread workspace
        intensity_at_position = work_intensity[tid]
        doppler_shifts = work_doppler[tid]
        relative_intensity_per_polarization = work_relI[tid]
        saturation_parameters = work_sat[tid]
        excitation_rates = work_exc_rates[tid]
        eff_trans_freq = work_eff_trans_freq[tid]
        strengths = work_strength[tid]
        branching_ratios = work_branch[tid]

        last_ds = 0.0  # path length of the last sub-step

        # main loop for this atom
        while accumulated_times[idx] < default_timestep:
            substep_counter[tid] += 1  # additive benchmark instrumentation
            pos = positions_arr[atom_id]
            vel = velocities_arr[atom_id]
            bx0 = b_vec_arr[atom_id, 0]
            by0 = b_vec_arr[atom_id, 1]
            bz0 = b_vec_arr[atom_id, 2]
            # Field from scalar positions: passing the atoms jitclass into the
            # field model costs shared-refcount contention (LB-2026-12-04-04).
            fbx, fby, fbz = magnetic_field.field_at(
                positions_arr[atom_id, 0],
                positions_arr[atom_id, 1],
                positions_arr[atom_id, 2],
            )
            b_vec_arr[atom_id, 0] = fbx
            b_vec_arr[atom_id, 1] = fby
            b_vec_arr[atom_id, 2] = fbz
            b_norm_arr[atom_id] = math.sqrt(
                fbx * fbx + fby * fby + fbz * fbz
            )
            prev_len = max_step_lengths_arr[atom_id]
            if step_cap <= 0.0 or prev_len <= 0.0:
                # |B| tiers; with step_cap > 0 they only seed a new atom
                magnetic_field.calculate_max_step_length(
                    simulation_atoms, atom_id
                )
            elif last_ds > 0.0:
                db = math.sqrt(
                    (b_vec_arr[atom_id, 0] - bx0) ** 2
                    + (b_vec_arr[atom_id, 1] - by0) ** 2
                    + (b_vec_arr[atom_id, 2] - bz0) ** 2
                )
                max_step_lengths_arr[atom_id] = _next_step_length(
                    prev_len, db, last_ds, step_cap, step_max
                )
            speed = math.sqrt(vel[0] ** 2 + vel[1] ** 2 + vel[2] ** 2)
            atom_ground_state = groundstates_arr[atom_id]
            atom_max_step_length = max_step_lengths_arr[atom_id]
            b_vec = b_vec_arr[atom_id]
            b_norm = b_norm_arr[atom_id]

            # Zeeman shifts are independent of the laser — precompute the
            # effective transition frequency once per (ex, pol) for this atom.
            for ex in range(n_excited_states):
                for pol in range(3):
                    zeeman_shift = simulation_interaction.calculate_transition_frequency_shift(
                        ground_state=atom_ground_state,
                        excited_state=ex,
                        polarization=pol,
                        magnetic_field_strength=b_norm,
                    )
                    eff_trans_freq[ex, pol] = (
                        zeeman_shift + transition_frequency
                    )
                    strengths[ex, pol] = simulation_interaction.calculate_transition_strength(
                        polarization=pol,
                        ground_state=atom_ground_state,
                        excited_state=ex,
                        magnetic_field_strength=b_norm,
                    )

            # Per-laser geometry + saturation, accumulating total saturation.
            total_saturation_parameter = 0.0
            for j in range(n_lasers):
                intensity = beam_intensity_at_position(
                    pos,
                    laser_origins,
                    laser_directions,
                    j,
                    laser_waists[j],
                    laser_wavelengths[j],
                    laser_intensities[j],
                    laser_refractive_indices[j],
                )
                intensity_at_position[j] = intensity

                if intensity > MIN_INTENSITY:
                    doppler_shifts[j] = (
                        wave_vectors[j, 0] * vel[0]
                        + wave_vectors[j, 1] * vel[1]
                        + wave_vectors[j, 2] * vel[2]
                    )

                    if b_norm <= 0.0:
                        angle_jB = 0.0
                    else:
                        dot = (
                            b_vec[0] * laser_directions[j, 0]
                            + b_vec[1] * laser_directions[j, 1]
                            + b_vec[2] * laser_directions[j, 2]
                        )
                        cosval = dot / b_norm
                        if cosval > 1.0:
                            cosval = 1.0
                        elif cosval < -1.0:
                            cosval = -1.0
                        angle_jB = math.acos(cosval)

                    sq0, sq1, sq2 = calculate_handedness_to_polarization(
                        angle_jB, laser_handedness[j]
                    )

                    # relI depends only on (j, pol), not on ex — hoist out.
                    relI0 = sq0 * intensity
                    relI1 = sq1 * intensity
                    relI2 = sq2 * intensity
                    relative_intensity_per_polarization[j, 0] = relI0
                    relative_intensity_per_polarization[j, 1] = relI1
                    relative_intensity_per_polarization[j, 2] = relI2

                    doppler_j = doppler_shifts[j]
                    laser_freq_j = laser_frequencies[j]
                    detuning_j = laser_detunings[j]

                    for ex in range(n_excited_states):
                        for pol in range(3):
                            if pol == 0:
                                relI = relI0
                            elif pol == 1:
                                relI = relI1
                            else:
                                relI = relI2
                            sat = simulation_interaction.saturation_from_strength(
                                transition_strength=strengths[ex, pol],
                                effective_transition_frequency=eff_trans_freq[
                                    ex, pol
                                ],
                                doppler_shift=doppler_j,
                                laser_beam_frequency=laser_freq_j,
                                detuning=detuning_j,
                                laser_intensity=relI,
                                natural_linewidth=natural_linewidth,
                            )
                            saturation_parameters[j, ex, pol] = sat
                            total_saturation_parameter += sat
                else:
                    doppler_shifts[j] = 0.0
                    relative_intensity_per_polarization[j, 0] = 0.0
                    relative_intensity_per_polarization[j, 1] = 0.0
                    relative_intensity_per_polarization[j, 2] = 0.0
                    for ex in range(n_excited_states):
                        for pol in range(3):
                            saturation_parameters[j, ex, pol] = 0.0

            # Compute excitation rates.
            simulation_interaction.calculate_rate(
                saturation_parameters,
                total_saturation_parameter,
                natural_linewidth,
                excitation_rates,
            )

            # compute total_excitation_rate by accumulation
            total_excitation_rate = 0.0
            for j in range(n_lasers):
                for ex in range(n_excited_states):
                    for pol in range(3):
                        total_excitation_rate += excitation_rates[j, ex, pol]

            remaining_time = default_timestep - accumulated_times[idx]

            # Pending optical-depth quota τ (dimensionless, rate-invariant).
            pending_tau = pending_tau_arr[atom_id]
            has_pending = pending_tau > 0.0

            if total_excitation_rate <= 0.0:
                # Locally dark: no optical depth accrues. Advance ballistically
                # and carry any pending τ unchanged (never resample here).
                motion_dt = magnetic_field.calculate_max_time_step(
                    atom_max_step_length, vel
                )
                dt = motion_dt
                if dt > remaining_time:
                    dt = remaining_time
                    accumulated_times[idx] = default_timestep
                else:
                    accumulated_times[idx] += dt

                _advance_with_gravity(
                    positions_arr, velocities_arr, atom_id, vel, dt
                )
                last_ds = speed * dt
                continue

            # rate > 0: draw τ once per event, then derive the event time from
            # the *current* local rate each substep (τ is carried, not t_event).
            if has_pending:
                tau = pending_tau
            else:
                ku, block = keyed_uniform(
                    kernel_seed, atom_id, step, draw, block
                )
                draw += 1
                tau = -math.log(1.0 - ku)

            t_event = tau / total_excitation_rate

            mean_free_path_length = magnetic_field.calculate_mean_free_path(
                t_event, vel
            )
            motion_dt = magnetic_field.calculate_max_time_step(
                atom_max_step_length, vel
            )

            if math.fabs(mean_free_path_length) >= atom_max_step_length:
                # geometry-limited motion advance; drain τ by rate·dt
                dt = motion_dt
                if dt > remaining_time:
                    dt = remaining_time
                    accumulated_times[idx] = default_timestep
                else:
                    accumulated_times[idx] += dt

                _advance_with_gravity(
                    positions_arr, velocities_arr, atom_id, vel, dt
                )
                last_ds = speed * dt

                new_tau = tau - total_excitation_rate * dt
                if new_tau < 0.0:
                    new_tau = 0.0
                pending_tau_arr[atom_id] = new_tau

                continue

            # event valid
            if t_event <= remaining_time:
                _advance_with_gravity(
                    positions_arr, velocities_arr, atom_id, vel, t_event
                )
                last_ds = speed * t_event

                excitation_counter[atom_id] += 1
                accumulated_times[idx] += t_event
                pending_tau_arr[atom_id] = 0.0

                # fast flattened selection over the same excitation_rates buffer
                ku, block = keyed_uniform(
                    kernel_seed, atom_id, step, draw, block
                )
                draw += 1
                idx_laser, atom_excited_state, exciting_polarization = (
                    determine_exciting_laser_flat(
                        excitation_rates, total_excitation_rate, ku
                    )
                )

                work_hist[tid, atom_ground_state, exciting_polarization] += 1
                work_beam[tid, idx_laser] += 1

                # compute branching ratios for selected excited state
                for gs in range(n_ground_states):
                    for pol in range(3):
                        branching_ratios[atom_excited_state, gs, pol] = (
                            simulation_interaction.calculate_branching_ratio(
                                ground_state=gs,
                                excited_state=atom_excited_state,
                                polarization=pol,
                                magnetic_field_strength=b_norm,
                            )
                        )

                # deexcite
                ku, block = keyed_uniform(
                    kernel_seed, atom_id, step, draw, block
                )
                draw += 1
                new_ground, emitted_pol = determine_deexcitation_transition(
                    branching_ratios[atom_excited_state], ku
                )
                groundstates_arr[atom_id] = new_ground

                # Recoil — combined absorption + spontaneous emission. Sampling
                # of the spontaneous-emission unit vector is inlined to avoid
                # the 3-array allocation `random_angle_in_sphere` would do.
                u, block = keyed_uniform(
                    kernel_seed, atom_id, step, draw, block
                )
                v, block = keyed_uniform(
                    kernel_seed, atom_id, step, draw + 1, block
                )
                draw += 2
                ct = 2.0 * u - 1.0
                st = math.sqrt(1.0 - ct * ct)
                phi = 2.0 * math.pi * v
                em_x = st * math.cos(phi)
                em_y = st * math.sin(phi)
                em_z = ct

                abs_coef = scc.hbar / atom_mass
                em_coef = (scc.h * transition_frequency) / (scc.c * atom_mass)
                wvx = wave_vectors[idx_laser, 0]
                wvy = wave_vectors[idx_laser, 1]
                wvz = wave_vectors[idx_laser, 2]
                velocities_arr[atom_id, 0] += abs_coef * wvx + em_coef * em_x
                velocities_arr[atom_id, 1] += abs_coef * wvy + em_coef * em_y
                velocities_arr[atom_id, 2] += abs_coef * wvz + em_coef * em_z

                continue
            else:
                # event beyond this default timestep: drain τ by rate·delta
                # and carry the remainder to the next step.
                delta = remaining_time
                _advance_with_gravity(
                    positions_arr, velocities_arr, atom_id, vel, delta
                )
                last_ds = speed * delta

                new_tau = tau - total_excitation_rate * delta
                if new_tau < 0.0:
                    new_tau = 0.0
                pending_tau_arr[atom_id] = new_tau
                accumulated_times[idx] = default_timestep

        # end while for atom

    # per-thread counts: a shared += in the prange lost ~0.2 % of counts
    for t in range(nthreads):
        for gs in range(n_ground_states):
            for pol in range(3):
                excitation_hist[gs, pol] += work_hist[t, gs, pol]
        for j in range(n_lasers):
            beam_photons[j] += work_beam[t, j]

    return


@njit
def beam_intensity_at_position(
    atom_position: F64Array,
    laser_origins: F64Array,
    laser_directions: F64Array,
    j: int,
    beam_waist: float,
    beam_wavelength: float,
    initial_intensity: float,
    refractive_index: float,
) -> float:
    """Intensity of Gaussian beam j (row of origins/directions) at the atom.

    Uses the identity radial² = |diff|² − axial² so we never materialise the
    cross product or call sqrt for the radial component, and we keep width²
    instead of width to skip another sqrt.
    """
    dx = atom_position[0] - laser_origins[j, 0]
    dy = atom_position[1] - laser_origins[j, 1]
    dz = atom_position[2] - laser_origins[j, 2]

    axial_distance = (
        dx * laser_directions[j, 0]
        + dy * laser_directions[j, 1]
        + dz * laser_directions[j, 2]
    )

    diff_sq = dx * dx + dy * dy + dz * dz
    radial_sq = diff_sq - axial_distance * axial_distance
    if radial_sq < 0.0:
        radial_sq = 0.0  # guard against rounding when diff is nearly axial

    waist_sq = beam_waist * beam_waist
    rayleigh_range = (math.pi * waist_sq * refractive_index) / beam_wavelength
    z_over_zR = axial_distance / rayleigh_range
    width_sq = waist_sq * (1.0 + z_over_zR * z_over_zR)

    return initial_intensity * math.exp(-2.0 * radial_sq / width_sq)


@njit
def determine_exciting_laser_flat(
    excitation_rates: F64Array,
    total_excitation_rate: float,
    u: float,
) -> tuple[int, int, int]:
    """Sample which (laser, excited_state, polarization) excites an atom.

    Draws from the flattened excitation-rate array proportional to rate;
    assumes total_excitation_rate > 0. ``u`` is a uniform random number in
    [0, 1).

    Returns
    -------
    tuple of int
        (laser_index, excited_state, polarization).
    """
    r = u * total_excitation_rate
    cum = 0.0
    n_lasers = excitation_rates.shape[0]
    n_excited = excitation_rates.shape[1]
    n_pol = excitation_rates.shape[2]
    for j in range(n_lasers):
        for ex in range(n_excited):
            for pol in range(n_pol):
                cum += excitation_rates[j, ex, pol]
                if cum >= r:
                    return j, ex, pol
    # safety fallback
    return n_lasers - 1, n_excited - 1, n_pol - 1


@njit
def determine_deexcitation_transition(
    branching_probs: F64Array,
    u: float,
) -> tuple[int, int]:
    """Determine the spontaneous decay transition based on branching probabilities.

    Parameters
    ----------
    branching_probs : np.ndarray
        A 2D array of shape (n_ground_states, 3) representing the probabilities
        for spontaneous emission from a given excited state into each ground state
        and polarization channel.
    u : float
        Uniform random number in [0, 1).

    Returns
    -------
    Tuple[int, int]
        - ground_state (int): The index of the destination ground state.
        - polarization (int): The polarization index (0=σ⁻, 1=π, 2=σ⁺) of the emitted photon.
    """
    total = np.sum(branching_probs)
    if total == 0.0:
        raise ValueError("Branching probabilities are all zero.")

    rnd = u * total
    cumulative = 0.0

    for g in range(branching_probs.shape[0]):
        for pol in range(3):
            cumulative += branching_probs[g, pol]
            if cumulative >= rnd:
                return g, pol

    # Safety fallback (should never happen due to numerical errors)
    return branching_probs.shape[0] - 1, 2


@njit(inline="always")
def calculate_handedness_to_polarization(
    angle_laser_magnetic_field: float,
    handedness: int,
) -> tuple[float, float, float]:
    """Squared dipole matrix elements (sigma-, pi, sigma+) for a probe beam.

    Depends on the beam handedness and the angle theta between propagation
    direction and the local B-axis. Returns three scalars to avoid heap
    allocation in the inner loop.
    """
    c = math.cos(angle_laser_magnetic_field)
    s2 = math.sin(angle_laser_magnetic_field) ** 2

    if handedness == 1:
        return 0.25 * (1.0 - c) ** 2, 0.5 * s2, 0.25 * (1.0 + c) ** 2
    elif handedness == -1:
        return 0.25 * (1.0 + c) ** 2, 0.5 * s2, 0.25 * (1.0 - c) ** 2
    # handedness == 0: linear polarisation along k̂. σ± = ½ sin²θ, π = cos²θ.
    return 0.5 * s2, c * c, 0.5 * s2
