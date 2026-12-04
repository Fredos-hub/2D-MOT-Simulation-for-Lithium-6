"""Simulation: step loop, atom activation, boundary checks, and lifecycle."""

from collections.abc import Callable

import numpy as np
from numba import get_num_threads, njit, parallel_chunksize

from src.absorption_and_emission_process import (
    absorption_and_emission_default_timestep,
)
from src.checkpoint import ATOM_ARRAYS
from src.modulation import laser_factors
from src.rng import WARMUP_STEP, kernel_seed
from util.simulation_typing import (
    ECSAtoms,
    ECSLasers,
    F64Array,
    I32Array,
    I64Array,
    LightAtomInteraction,
    MagneticField,
)

# prange chunk size of the physics kernel: dynamic chunks of 8 atoms balance
# the threads on hybrid CPUs (x1.16 at ~5k alive atoms, x1.01-1.07 at ~20k,
# never slower; LB-2026-12-04-07/08). 0 = Numba's static split.
PARALLEL_CHUNKSIZE = 8


class Simulation:
    """Simulate atoms interacting with lasers and a magnetic field.

    Gravity (scipy.constants.g, -y direction) is applied inside
    absorption_and_emission_default_timestep at every time advance.
    """

    def __init__(
        self,
        lasers: ECSLasers,
        magnetic_field: MagneticField,
        simulation_atoms: ECSAtoms,
        simulation_interaction: LightAtomInteraction,
        max_step_number: int,
        step_resolution: int,
        simulated_time: float,
        boundaries: F64Array,
        default_timestep: float = 1e-5,
        voxel_size: float = 1e-5,
        laser_t_on: F64Array | None = None,
        laser_t_off: F64Array | None = None,
        modulations: list[dict] | None = None,
        laser_modulation: I64Array | None = None,
        step_cap: float = 2e-5,
        step_max: float = 5e-5,
        random_seed: int = 0,
    ) -> None:

        # setup objects
        self.lasers = lasers
        self.magnetic_field = magnetic_field
        self.simulation_atoms = simulation_atoms
        self.simulation_interaction = simulation_interaction
        self.boundaries = boundaries

        # procedural simulation parameters
        self.max_step_number = max_step_number
        self.current_step = 0
        self.simulated_time = simulated_time
        self.step_resolution = step_resolution
        self.default_timestep = default_timestep
        # field-change sub-step control (T, m); step_cap = 0: |B| tiers of the field model
        self.step_cap = step_cap
        self.step_max = step_max
        self.voxel_size = voxel_size
        # kernel RNG key: each draw = f(seed, atom, step, draw), see src/rng.py
        self.kernel_seed = kernel_seed(random_seed)

        # Laser active intervals [t_on, t_off) in global sim time; default always-on.
        # Edges are snapped to step indices so that e.g. t_on = 3*dt is not missed
        # by one ulp when comparing against i*dt.
        n_lasers = lasers.n_lasers
        t_on = laser_t_on if laser_t_on is not None else np.zeros(n_lasers)
        t_off = (
            laser_t_off
            if laser_t_off is not None
            else np.full(n_lasers, np.inf)
        )
        self.laser_on_step = np.rint(t_on / default_timestep).astype(np.int64)
        self.laser_off_step = np.full(
            n_lasers, np.iinfo(np.int64).max, dtype=np.int64
        )
        finite = np.isfinite(t_off)
        self.laser_off_step[finite] = np.rint(
            t_off[finite] / default_timestep
        ).astype(np.int64)
        self._base_beam_powers = lasers.beam_powers.copy()
        self._base_intensities = lasers.initial_intensities.copy()
        # Per-step power factor of every laser: gate x modulation map.
        self.laser_factor = laser_factors(
            max_step_number + 1,
            default_timestep,
            self.laser_on_step,
            self.laser_off_step,
            modulations or [],
            laser_modulation
            if laser_modulation is not None
            else np.full(n_lasers, -1),
        )

        # Counter for absorption/emission events for each atom.
        self.excitation_counter = np.zeros(
            self.simulation_atoms.n, dtype=np.int64
        )
        self.excitation_hist = np.zeros(
            (self.simulation_interaction.number_of_ground_states, 3),
            dtype=np.int64,
        )
        # per-step diagnostics (excitation_hist.csv, beam_photons.csv): counts
        # of the last step; excitation_hist above is the run total
        self.excitation_hist_step = np.zeros_like(self.excitation_hist)
        self.beam_photons_step = np.zeros(lasers.n_lasers, dtype=np.int64)

        # Benchmark instrumentation (plan 04-06): one int64 cell per Numba
        # thread. The kernel increments substep_counter[tid] once per inner
        # substep; the total over the run is read via `total_substeps`.
        self.substep_counter = np.zeros(get_num_threads(), dtype=np.int64)

    @property
    def total_substeps(self) -> int:
        """Total inner substeps executed so far (summed over threads)."""
        return int(self.substep_counter.sum())

    def warmup(self, stop_callback: Callable[[], bool] | None = None) -> None:
        """Run two throwaway steps to trigger Numba JIT compilation.

        Parameters
        ----------
        stop_callback : callable, optional
            Polled between steps; if it returns True the warmup raises to
            abort early.
        """
        # warmup moves atom 0 and counts its events: restore both afterwards
        atoms = self.simulation_atoms
        saved = {n: getattr(atoms, n)[0:1].copy() for n in ATOM_ARRAYS}
        saved_count = self.excitation_counter[0]
        saved_substeps = self.substep_counter.copy()
        for k in range(2):
            if stop_callback and stop_callback():
                raise Exception("Canceled during warmup.")
            atoms.magnetic_field_strength[0] = 0.1
            absorption_and_emission_default_timestep(
                atom_ids=np.array([0], dtype=np.int32),
                simulation_atoms=self.simulation_atoms,
                simulation_interaction=self.simulation_interaction,
                magnetic_field=self.magnetic_field,
                lasers=self.lasers,
                excitation_counter=self.excitation_counter,
                default_timestep=self.default_timestep,
                kernel_seed=self.kernel_seed,
                step=WARMUP_STEP + np.uint64(k),
                beam_photons=self.beam_photons_step,
                excitation_hist=self.excitation_hist_step,
                substep_counter=self.substep_counter,
                step_cap=self.step_cap,
                step_max=self.step_max,
            )
        for n, value in saved.items():
            getattr(atoms, n)[0:1] = value
        self.excitation_counter[0] = saved_count
        self.substep_counter[:] = saved_substeps
        self.excitation_hist_step[:] = 0
        self.beam_photons_step[:] = 0
        print("Warmup step completed.")

    def step(
        self,
        i: int,
    ) -> tuple[bool, ECSAtoms, I64Array, I32Array, I64Array]:
        """Process a single simulation step.

        Returns (cont, simulation_atoms, excitation_counter, alive_ids,
        excitation_hist); cont is False once the run has ended.
        """
        # 0) Activate inactive atoms whose overshoot means they should start now
        # status: -1 = inactive (not yet "born"), 0 = dead, 1 = alive
        self.excitation_hist_step[:] = 0
        self.beam_photons_step[:] = 0

        inactive_mask = self.simulation_atoms.status == -1
        if np.any(inactive_mask):
            inactive_ids = np.where(inactive_mask)[0]
            # activate those that will have an event within the upcoming default timestep
            to_activate_mask = (
                self.simulation_atoms.time_overshoot[inactive_ids]
                <= self.default_timestep
            )
            ids_to_activate = inactive_ids[to_activate_mask]
            if ids_to_activate.size > 0:
                # mark them alive; keep their time_overshoot value (the inner event loop will use it)
                self.simulation_atoms.status[ids_to_activate] = 1

        # 1) Find alive atoms
        alive_ids = check_if_alive(
            self.simulation_atoms.atom_ids, self.simulation_atoms.status
        )
        if alive_ids.size == 0:
            print("No atoms live, simulation stopping.")
            # return consistent tuple
            return (
                False,
                self.simulation_atoms,
                self.excitation_counter,
                alive_ids,
                self.excitation_hist,
            )

        # 2) Laser power factors (t_on/t_off gate x modulation map).
        # Idempotent each step, so this stays correct across checkpoint resume.
        f = self.laser_factor[min(i, len(self.laser_factor) - 1)]
        self.lasers.beam_powers[:] = self._base_beam_powers * f
        self.lasers.initial_intensities[:] = self._base_intensities * f

        # 3) Do physics
        with parallel_chunksize(PARALLEL_CHUNKSIZE):
            absorption_and_emission_default_timestep(
                atom_ids=alive_ids,
                simulation_atoms=self.simulation_atoms,
                simulation_interaction=self.simulation_interaction,
                magnetic_field=self.magnetic_field,
                lasers=self.lasers,
                excitation_counter=self.excitation_counter,
                default_timestep=self.default_timestep,
                kernel_seed=self.kernel_seed,
                step=np.uint64(i),
                beam_photons=self.beam_photons_step,
                excitation_hist=self.excitation_hist_step,
                substep_counter=self.substep_counter,
                step_cap=self.step_cap,
                step_max=self.step_max,
            )
        self.excitation_hist += self.excitation_hist_step

        # 5) Advance the step counter
        self.current_step = i + 1

        self.simulation_atoms.subjective_time += self.default_timestep
        # 6) process boundary/time kills (same logic as before)

        # Boundary kills (z)
        z_alive = self.simulation_atoms.positions[alive_ids, 2]
        too_far = np.abs(z_alive) >= self.boundaries[2]
        ids_to_kill_z = alive_ids[too_far]
        self.simulation_atoms.status[ids_to_kill_z] = 0

        # Boundary kills (y)
        # FIXME: Zeeman Boundaries
        y_alive = self.simulation_atoms.positions[alive_ids, 1]
        too_far = np.abs(y_alive) >= self.boundaries[1]
        ids_to_kill_y = alive_ids[too_far]
        self.simulation_atoms.status[ids_to_kill_y] = 0

        # Boundary kills (x)
        x_alive = self.simulation_atoms.positions[alive_ids, 0]
        too_far = np.abs(x_alive) >= self.boundaries[0]
        ids_to_kill_x = alive_ids[too_far]
        self.simulation_atoms.status[ids_to_kill_x] = 0

        # Subtract default_timestep from still-inactive atoms' overshoot
        # (clamp >= 0)
        inactive_mask = self.simulation_atoms.status == -1
        if np.any(inactive_mask):
            leftover = (
                self.simulation_atoms.time_overshoot[inactive_mask]
                - self.default_timestep
            )
            # clamp to zero to avoid negatives
            leftover = np.where(leftover < 0.0, 0.0, leftover)
            self.simulation_atoms.time_overshoot[inactive_mask] = leftover

        # 7) Max‐step check
        if self.current_step >= self.max_step_number:
            print("Maximum step number reached, simulation stopping.")
            self.simulation_atoms.status[:] = 0
            return (
                False,
                self.simulation_atoms,
                self.excitation_counter,
                alive_ids,
                self.excitation_hist,
            )

        # always return consistent tuple
        return (
            True,
            self.simulation_atoms,
            self.excitation_counter,
            alive_ids,
            self.excitation_hist,
        )

    def finalize(self) -> None:
        """Finalize the run; currently a no-op."""
        return


@njit
def check_if_alive(atom_ids: I32Array, statuses: I32Array) -> I32Array:
    """Return only the atom_ids whose status is 1 (alive)."""
    alive_mask = statuses[atom_ids] == 1
    return atom_ids[alive_mask]
