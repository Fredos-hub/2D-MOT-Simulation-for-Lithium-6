"""Compile-time choice of the saturation path from the interaction's methods.

Base API (sufficient): calculate_transition_frequency_shift,
calculate_saturation_parameter, calculate_rate, calculate_branching_ratio.
A class that also defines calculate_transition_strength and
saturation_from_strength gets the fast path: strengths are looked up once per
sub-step and the per-laser call only applies the class's own saturation
formula. Numba resolves the choice while typing the kernel, so there is no
runtime branch.
"""

from numba.extending import overload

FAST_PATH_METHODS = ("calculate_transition_strength", "saturation_from_strength")
# The helpers are inlined at the Numba IR level: as separate functions every call
# increfs/decrefs the one shared jitclass instance from all threads (~7x slower kernel).


def has_fast_path(interaction_type):
    """True if the jitclass instance type implements the optional fast path."""
    return all(m in interaction_type.jit_methods for m in FAST_PATH_METHODS)


def transition_strength(
    interaction, polarization, ground_state, excited_state, b
):
    """Line strength for the fast path (0.0 and unused for base-API classes)."""


@overload(transition_strength, inline="always")
def _ol_transition_strength(
    interaction, polarization, ground_state, excited_state, b
):
    if has_fast_path(interaction):

        def impl(interaction, polarization, ground_state, excited_state, b):
            return interaction.calculate_transition_strength(
                polarization, ground_state, excited_state, b
            )

    else:

        def impl(interaction, polarization, ground_state, excited_state, b):
            return 0.0

    return impl


def saturation_parameter(
    interaction, strength, polarization, b, ground_state, excited_state,
    laser_intensity, natural_linewidth, saturation_intensity,
    effective_transition_frequency, doppler_shift, laser_beam_frequency,
    detuning,
):
    """Saturation parameter of one laser on one line."""


@overload(saturation_parameter, inline="always")
def _ol_saturation_parameter(
    interaction, strength, polarization, b, ground_state, excited_state,
    laser_intensity, natural_linewidth, saturation_intensity,
    effective_transition_frequency, doppler_shift, laser_beam_frequency,
    detuning,
):
    if has_fast_path(interaction):

        def impl(
            interaction, strength, polarization, b, ground_state,
            excited_state, laser_intensity, natural_linewidth,
            saturation_intensity, effective_transition_frequency,
            doppler_shift, laser_beam_frequency, detuning,
        ):
            return interaction.saturation_from_strength(
                strength, effective_transition_frequency, doppler_shift,
                laser_beam_frequency, detuning, laser_intensity,
                natural_linewidth,
            )

    else:

        def impl(
            interaction, strength, polarization, b, ground_state,
            excited_state, laser_intensity, natural_linewidth,
            saturation_intensity, effective_transition_frequency,
            doppler_shift, laser_beam_frequency, detuning,
        ):
            return interaction.calculate_saturation_parameter(
                polarization=polarization,
                magnetic_field_strength=b,
                ground_state=ground_state,
                excited_state=excited_state,
                laser_intensity=laser_intensity,
                natural_linewidth=natural_linewidth,
                saturation_intensity=saturation_intensity,
                effective_transition_frequency=effective_transition_frequency,
                doppler_shift=doppler_shift,
                laser_beam_frequency=laser_beam_frequency,
                detuning=detuning,
            )

    return impl
