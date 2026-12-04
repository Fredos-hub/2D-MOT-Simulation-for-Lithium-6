"""Tabulated exact levels (level_table_wrappers) against the exact solution."""

import numpy as np

import src.interactions as interactions
from src.interaction_wrappers import exact_level_wrappers as ex
from src.interaction_wrappers import level_table_wrappers as tab

GAMMA_HZ = 5.8724e6
LINES = [(p, g, e) for p in range(3) for g in range(6) for e in range(12)]


def _fields(n=400):
    rng = np.random.default_rng(3)
    return np.concatenate([[0.0, tab.B_MAX], 10 ** rng.uniform(-8, -1, n),
                           rng.uniform(0.0, tab.B_MAX, n // 4)])


def test_selectable():
    model = interactions.Lithium18LevelTableInteraction()
    assert model.number_of_ground_states == 6
    assert model.number_of_excited_states == 12


def test_matches_exact_within_tolerance():
    """LB-2026-12-03-15 bounds with margin: 1e-4 Gamma, 5e-5 strength."""
    for B in _fields():
        for p, g, e in LINES:
            s_ex = ex.strength(p, g, e, B)
            assert abs(tab.strength(p, g, e, B) - s_ex) < 5e-5, (p, g, e, B)
            if s_ex > 1e-4:
                d = tab.shift(g, e, B) - ex.shift(g, e, B)
                assert abs(d) < 1e-4 * GAMMA_HZ, (g, e, B, d)


def test_forbidden_lines_zero():
    for B in (0.0, 1e-3, 0.05, 0.3):
        for p, g, e in LINES:
            if tab.LINE_INDEX[p, g, e] < 0:
                assert tab.strength(p, g, e, B) == 0.0


def test_exact_above_table_range():
    for B in (tab.B_MAX * (1 + 1e-9), 0.2, 0.5):
        for p, g, e in LINES:
            assert tab.strength(p, g, e, B) == ex.strength(p, g, e, B)
            assert tab.shift(g, e, B) == ex.shift(g, e, B)
