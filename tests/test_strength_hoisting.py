"""Kernel strength hoisting: the per-substep strength lookup plus
common._calculate_saturation_parameter must equal each class's own
calculate_saturation_parameter bit for bit."""

import numpy as np
import pytest
from numba import njit

import src.interaction_wrappers.common as common
import src.interactions as interactions

GAMMA = 2 * np.pi * 5.8724e6
F0 = 446.799677e12


@njit
def _old(inter, pol, gs, es, B, I, f_eff, dop, f_laser, det):
    return inter.calculate_saturation_parameter(
        polarization=pol,
        magnetic_field_strength=B,
        ground_state=gs,
        excited_state=es,
        laser_intensity=I,
        natural_linewidth=GAMMA,
        saturation_intensity=25.4,
        effective_transition_frequency=f_eff,
        doppler_shift=dop,
        laser_beam_frequency=f_laser,
        detuning=det,
    )


@njit
def _hoisted(inter, pol, gs, es, B, I, f_eff, dop, f_laser, det):
    strength = inter.calculate_transition_strength(
        polarization=pol,
        ground_state=gs,
        excited_state=es,
        magnetic_field_strength=B,
    )
    if strength == 0.0:
        return 0.0
    return common._calculate_saturation_parameter(
        effective_transition_frequency=f_eff,
        doppler_shift=dop,
        laser_beam_frequency=f_laser,
        detuning=det,
        transition_strength=strength,
        laser_intensity=I,
        natural_linewidth=GAMMA,
    )


def _table():
    rng = np.random.default_rng(1)
    b_axis = np.linspace(0.0, 0.05, 9)
    return interactions.Lithium6DiagonalizerTableInteraction(
        b_axis, rng.normal(size=(9, 6, 12)), rng.random((9, 6, 12, 3))
    )


MODELS = {
    "6level": interactions.Lithium6LevelInteraction,
    "18level": interactions.Lithium18LevelInteraction,
    "diagonalizer": interactions.Lithium6DiagonalizerInteraction,
    "table": _table,
    "4level": interactions.Lithium4LevelInteraction,
    "simple18": interactions.SimpleEighteenLevelInteraction,
}


@pytest.mark.parametrize("name", MODELS)
def test_hoisted_saturation_is_identical(name):
    inter = MODELS[name]()
    nonzero = 0
    for B in (0.0, 3e-5, 1e-3, 4.2e-3, 2.7e-2):
        for gs in range(inter.number_of_ground_states):
            for es in range(inter.number_of_excited_states):
                for pol in range(3):
                    args = (inter, pol, gs, es, B, 37.5, F0 - 76.75e6,
                            2 * np.pi * 1.3e6, F0, -2 * np.pi * 40e6)
                    old, new = _old(*args), _hoisted(*args)
                    assert old == new, (gs, es, pol, B, old, new)
                    nonzero += old > 0.0
    # 4-level is inert on main (code review 2026-10-20), all lines 0
    assert nonzero > 0 or name == "4level"
