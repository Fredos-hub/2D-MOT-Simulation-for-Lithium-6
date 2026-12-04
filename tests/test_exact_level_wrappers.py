"""Exact m_F-block levels (exact_level_wrappers, Lithium18LevelExactInteraction)."""

import inspect

import numpy as np

import src.diagonalizer_setup as ds
import src.interactions as interactions
from src.interaction_wrappers import diagonalizer_wrappers as diw
from src.interaction_wrappers import exact_level_wrappers as ex

GAMMA_HZ = 5.8724e6


def test_selectable():
    cls = interactions.Lithium18LevelExactInteraction
    assert inspect.isclass(cls)
    model = cls()
    assert model.number_of_ground_states == 6
    assert model.number_of_excited_states == 12


def test_reference_and_normalization():
    """B=0 cycling line at the production reference, cycling = 0.25,
    strengths from each ground state sum to 0.5 at every field."""
    assert np.isclose(ex.shift(5, 11, 0.0), diw._CYCLING_GROUND_OFFSET,
                      atol=1e-3)
    for B in (0.0, 1e-4, 1e-3, 1e-2, 3e-2):
        assert np.isclose(ex.strength(2, 5, 11, B), 0.25, rtol=1e-12)
        for g in range(6):
            total = sum(ex.strength(p, g, e, B)
                        for p in range(3) for e in range(12))
            assert np.isclose(total, 0.5, rtol=1e-12)


def test_matches_diagonalizer_high_field():
    """Same Hamiltonian as the live diagonalizer, whose labels are right
    above 27 G (its order-map glitch sits below)."""
    for B in (3e-3, 1e-2, 3e-2):
        for p in range(3):
            for g in range(6):
                for e in range(12):
                    assert abs(ex.shift(g, e, B) - diw.shift(g, e, B)) < 1.0
                    assert abs(ex.strength(p, g, e, B)
                               - diw.strength(p, g, e, B)) < 1e-12


def test_ground_hyperfine_splitting():
    """F=1/2 and F=3/2 lines to the same excited state differ by 1.5 A."""
    A = ds.LI6_D2["ground"]["A"]
    split = ex.shift(0, 8, 1e-9) - ex.shift(1, 8, 1e-9)
    assert abs(split - 1.5 * A) < 0.01 * GAMMA_HZ
