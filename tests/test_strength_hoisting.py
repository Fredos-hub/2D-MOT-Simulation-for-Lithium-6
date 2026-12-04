"""Saturation API: the kernel looks up calculate_transition_strength once per
sub-step and calls saturation_from_strength per laser. Every interaction class
must implement both; forbidden lines must give exactly 0.

Equality with the old per-laser calculate_saturation_parameter (removed) was
shown bit for bit for every class before the removal (LB-2026-12-02-25,
LB-2026-12-03-09).
"""

import inspect

import numpy as np
import pytest
from numba import njit

import src.interactions as interactions

GAMMA = 2 * np.pi * 5.8724e6
F0 = 446.799677e12
REQUIRED = ("calculate_transition_strength", "saturation_from_strength")


@njit
def _sat(inter, pol, gs, es, B):
    strength = inter.calculate_transition_strength(
        polarization=pol,
        ground_state=gs,
        excited_state=es,
        magnetic_field_strength=B,
    )
    return strength, inter.saturation_from_strength(
        transition_strength=strength,
        effective_transition_frequency=F0 - 76.75e6,
        doppler_shift=2 * np.pi * 1.3e6,
        laser_beam_frequency=F0,
        detuning=-2 * np.pi * 40e6,
        laser_intensity=37.5,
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
    "18exact": interactions.Lithium18LevelExactInteraction,
    "18table": interactions.Lithium18LevelTableInteraction,
    "diagonalizer": interactions.Lithium6DiagonalizerInteraction,
    "table": _table,
    "4level": interactions.Lithium4LevelInteraction,
    "simple18": interactions.SimpleEighteenLevelInteraction,
}


def _interaction_classes():
    """All jitclasses in src.interactions that provide the interaction API."""
    return [
        cls for _, cls in inspect.getmembers(interactions, inspect.isclass)
        if hasattr(cls, "class_type")
        and "calculate_transition_frequency_shift" in cls.class_type.jit_methods
    ]


def test_every_interaction_class_implements_saturation_api():
    classes = _interaction_classes()
    assert len(classes) >= len(MODELS)
    for cls in classes:
        missing = [m for m in REQUIRED if m not in cls.class_type.jit_methods]
        assert not missing, (cls.__name__, missing)


@pytest.mark.parametrize("name", MODELS)
def test_forbidden_lines_zero_allowed_positive(name):
    inter = MODELS[name]()
    allowed = 0
    for B in (0.0, 3e-5, 1e-3, 4.2e-3, 2.7e-2):
        for gs in range(inter.number_of_ground_states):
            for es in range(inter.number_of_excited_states):
                for pol in range(3):
                    strength, sat = _sat(inter, pol, gs, es, B)
                    if strength == 0.0:
                        assert sat == 0.0, (gs, es, pol, B, sat)
                    else:
                        assert sat > 0.0, (gs, es, pol, B, strength, sat)
                        allowed += 1
    # 4-level is inert on main (code review 2026-10-20), all lines 0
    assert allowed > 0 or name == "4level"
