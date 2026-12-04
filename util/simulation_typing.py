"""Interfaces of the jitclasses that cross the Numba boundary.

Type hints and editor tooltips only. The implementations are jitclasses in
src/ (atoms, lasers, magnetic_field, interactions); they are not checked
against these Protocols at runtime. tests/test_simulation_typing.py keeps
attribute names/dtypes and method signatures in sync.

Units are SI: m, s, kg, T, W; "Hz" is cyclic frequency, "rad/s" angular.
Array shapes use n = number of atom slots, n_lasers = number of beams.
"""

from typing import Protocol

import numpy as np
import numpy.typing as npt

F64Array = npt.NDArray[np.float64]
I32Array = npt.NDArray[np.int32]
I64Array = npt.NDArray[np.int64]


class ECSAtoms(Protocol):
    """Atom container, one row per atom slot (Li6, Sr88 in src/atoms.py)."""

    n: int
    """Number of atom slots."""
    mass: float
    """Atomic mass, kg."""
    mass_u: float
    """Atomic mass, u."""
    natural_linewidth: float
    """Natural linewidth Γ of the cooling line, rad/s."""
    transition_frequency: float
    """Line centre of the cooling transition at B = 0, Hz."""
    saturation_intensity: float
    """Two-level saturation intensity π h c Γ / (3 λ³), W/m²."""
    velocities: F64Array
    """(n, 3) velocity, m/s."""
    positions: F64Array
    """(n, 3) position, m."""
    magnetic_field_vectors: F64Array
    """(n, 3) field at the atom, T (MagneticField.calculate_magnetic_field)."""
    magnetic_field_strength: F64Array
    """(n,) |B| at the atom, T."""
    max_step_lengths: F64Array
    """(n,) sub-step length limit, m (|B| tiers or field-change control)."""
    subjective_time: F64Array
    """(n,) per-atom clock, s."""
    time_overshoot: F64Array
    """(n,) injection clock before activation, s."""
    pending_optical_depth: F64Array
    """(n,) optical depth left to the next excitation, carried across
    sub-steps (0 = none drawn)."""
    status: I32Array
    """(n,) -1 not yet injected, 1 alive, 0 dead."""
    location_tags: I32Array
    """(n,) setup-region tag (checkpointed, not used by the kernel)."""
    groundstates: I32Array
    """(n,) index into the interaction's ground-state list."""
    atom_ids: I32Array
    """(n,) unique atom id."""

    def set_starting_conditions(
        self,
        positions: F64Array,
        velocities: F64Array,
        groundstates: I32Array,
        starting_times: F64Array,
    ) -> None:
        """Load the initial state of all n slots.

        positions, velocities: (n, 3), m and m/s. groundstates: (n,).
        starting_times: (n,) injection times, s, stored in time_overshoot.
        status is not touched: atoms stay -1 until Simulation.step
        activates them.
        """
        ...


class ECSLasers(Protocol):
    """Gaussian beams (LaserComponent in src/lasers.py), one row per beam."""

    n_lasers: int
    """Number of beams."""
    beam_waists: F64Array
    """(n_lasers,) 1/e² intensity radius at the focus, m."""
    origins: F64Array
    """(n_lasers, 3) focus position, m."""
    normalized_directions: F64Array
    """(n_lasers, 3) unit propagation vector."""
    beam_powers: F64Array
    """(n_lasers,) total power, W."""
    beam_frequencies: F64Array
    """(n_lasers,) reference frequency, Hz (JSON: MHz)."""
    detunings: F64Array
    """(n_lasers,) detuning added to the reference, rad/s (JSON: Γ)."""
    handedness: I32Array
    """(n_lasers,) +1 helicity +1 (σ⁺ for k ∥ B), -1 helicity -1,
    0 linear."""
    wave_vectors: F64Array
    """(n_lasers, 3) k = 2π/λ · direction, rad/m."""
    beam_wavelengths: F64Array
    """(n_lasers,) vacuum wavelength c / beam_frequency, m."""
    initial_intensities: F64Array
    """(n_lasers,) peak intensity 2P / (π w²), W/m²."""
    refractive_indices: F64Array
    """(n_lasers,) refractive index for the Rayleigh range (1 = vacuum)."""

    def add_laser(
        self,
        index: int,
        waist: float,
        origin: F64Array,
        direction: F64Array,
        beam_power: float,
        beam_frequency: float,
        detuning: float,
        handedness: int,
    ) -> None:
        """Fill row `index` and derive direction, λ, k and peak intensity.

        waist: m. origin, direction: (3,), direction need not be
        normalised. beam_power: W. beam_frequency: Hz. detuning: rad/s.
        handedness: +1, -1 or 0 (see `handedness`).
        """
        ...


class MagneticField(Protocol):
    """Static field model (src/magnetic_field.py).

    Ideal, Zeeman, Elliptical, DipoleBar, CuboidBar and Grid models. The
    kernel calls the per-atom methods with a scalar atom index from inside
    its per-atom loop. Most models also have field_at_positions(positions)
    -> (B, |B|) for plots; it is not part of this interface.
    """

    def field_at(
        self, x: float, y: float, z: float
    ) -> tuple[float, float, float]:
        """B (T) at the point (x, y, z) in m."""
        ...

    def calculate_magnetic_field(
        self, simulation_atoms: ECSAtoms, atom_id: int
    ) -> None:
        """Write B (T) and |B| of atom `atom_id` into
        magnetic_field_vectors and magnetic_field_strength."""
        ...

    def calculate_max_step_length(
        self, simulation_atoms: ECSAtoms, atom_id: int
    ) -> None:
        """Set max_step_lengths[atom_id] (m) from the |B| tiers at the
        atom's current field."""
        ...

    def calculate_mean_free_path(
        self, mean_excitation_time: float, atom_velocity: F64Array
    ) -> float:
        """Distance (m) covered in mean_excitation_time (s) at
        atom_velocity (3,), m/s."""
        ...

    def calculate_max_time_step(
        self, max_step_length: float, atom_velocity: F64Array
    ) -> float:
        """Time (s) to cover max_step_length (m) at atom_velocity (3,),
        m/s."""
        ...


class LightAtomInteraction(Protocol):
    """Level model (src/interactions.py).

    Lithium6Level, Lithium18Level, SimpleEighteenLevel, Lithium4Level,
    Lithium6Diagonalizer and Lithium6DiagonalizerTable interactions.
    polarization: 0 σ⁻, 1 π, 2 σ⁺ (Δm = pol - 1, quantisation axis
    along B). ground_state / excited_state index the model's level lists.
    """

    number_of_ground_states: int
    """Number of ground sublevels."""
    number_of_excited_states: int
    """Number of excited sublevels."""

    def calculate_transition_frequency_shift(
        self,
        polarization: int,
        ground_state: int,
        excited_state: int,
        magnetic_field_strength: float,
    ) -> float:
        """Line position relative to transition_frequency at |B| (T), Hz."""
        ...

    def calculate_transition_strength(
        self,
        polarization: int,
        ground_state: int,
        excited_state: int,
        magnetic_field_strength: float,
    ) -> float:
        """Line strength |CG|² at |B| (T); 0 for forbidden lines.

        The kernel evaluates it once per sub-step for all lines.
        """
        ...

    def saturation_from_strength(
        self,
        transition_strength: float,
        effective_transition_frequency: float,
        doppler_shift: float,
        laser_beam_frequency: float,
        detuning: float,
        laser_intensity: float,
        natural_linewidth: float,
    ) -> float:
        """Saturation parameter of one beam on one line (per laser).

        transition_strength: |CG|² from calculate_transition_strength.
        effective_transition_frequency: Zeeman-shifted line, Hz.
        doppler_shift, detuning: rad/s. laser_beam_frequency: Hz.
        laser_intensity: W/m² in this polarization. natural_linewidth:
        rad/s. Returns exactly 0 for transition_strength = 0.
        """
        ...

    def calculate_rate(
        self,
        saturation_parameters: F64Array,
        total_saturation_parameter: float,
        natural_linewidth: float,
        excitation_rates: F64Array,
    ) -> None:
        """Fill excitation_rates (1/s) in place.

        Both arrays have shape (n_lasers, number_of_excited_states, 3).
        total_saturation_parameter: sum over all beams and lines.
        natural_linewidth: rad/s.
        """
        ...

    def calculate_branching_ratio(
        self,
        polarization: int,
        ground_state: int,
        excited_state: int,
        magnetic_field_strength: float,
    ) -> float:
        """Spontaneous-decay weight excited_state -> ground_state in this
        polarization channel at |B| (T)."""
        ...
