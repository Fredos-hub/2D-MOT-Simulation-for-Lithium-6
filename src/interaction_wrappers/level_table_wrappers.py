"""Tabulated exact Li-6 D2 levels: fit-speed lookup of exact_level_wrappers.

Built at import from the exact m_F-block solution: 6 ground + 12 excited
energies (shift = E_e - E_g, polarization-free) and the 44 m_F-allowed
(pol, g, e) strengths on nodes uniform in sqrt(B), 0 <= B <= B_MAX, linear
interpolation with an O(1) node index. Deviation from exact: <= 5.6e-5
Gamma in position, <= 2e-5 in strength (LB-2026-12-03-15). Above B_MAX the
exact solution is evaluated.

The tables are module globals, i.e. compile-time constants of the lookups
(no jitclass array members, so no refcount contention under prange). No
cache=True here: the Numba cache would not notice a change of the levels.
"""

import math

import numpy as np
from numba import njit

from src.interaction_wrappers import exact_level_wrappers as ex

B_MAX = 0.1  # T (1000 G)
N_NODES = 2000


def _build() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Ground term -E_g, excited term E_e - LINE0 + offset (Hz), strengths, index map."""
    B = np.square(np.linspace(0.0, math.sqrt(B_MAX), N_NODES))
    eg = np.array([[ex._energy(ex.G_N, ex.G_RANK, ex.G_H0, ex.G_Z, g, b)
                    for b in B] for g in range(6)])
    ee = np.array([[ex._energy(ex.E_N, ex.E_RANK, ex.E_H0, ex.E_Z, e, b)
                    for b in B] for e in range(12)])
    idx = np.full((3, 6, 12), -1, dtype=np.int64)
    rows = []
    for p in range(3):
        for g in range(6):
            for e in range(12):
                if abs(ex.EXCITED_MF[e] - ex.GROUND_MF[g] - (p - 1)) < 1e-9:
                    idx[p, g, e] = len(rows)
                    rows.append([ex.strength(p, g, e, b) for b in B])
    excited = ee - ex.LINE0 + ex._CYCLING_GROUND_OFFSET
    return -eg, excited, np.array(rows), idx


GROUND_TERM, EXCITED_TERM, STRENGTH, LINE_INDEX = _build()
_INV_DU = (N_NODES - 1) / math.sqrt(B_MAX)
_LAST = N_NODES - 2


@njit(inline="always")
def _bracket(B: float) -> tuple[int, float]:
    """Lower node index and fraction for 0 <= B <= B_MAX."""
    x = math.sqrt(B) * _INV_DU
    i = int(x)
    if i > _LAST:
        i = _LAST
    return i, x - i


@njit
def shift(gs: int, es: int, B: float) -> float:
    """Line position in Hz, B=0 cycling line at _CYCLING_GROUND_OFFSET."""
    if B > B_MAX:
        return ex.shift(gs, es, B)
    i, f = _bracket(B)
    a = EXCITED_TERM[es, i] + GROUND_TERM[gs, i]
    b = EXCITED_TERM[es, i + 1] + GROUND_TERM[gs, i + 1]
    return a + f * (b - a)


@njit
def strength(pol: int, gs: int, es: int, B: float) -> float:
    """|<e| d_q |g>|^2 with cycling = 0.25, q = pol - 1."""
    k = LINE_INDEX[pol, gs, es]
    if k < 0:
        return 0.0
    if B > B_MAX:
        return ex.strength(pol, gs, es, B)
    i, f = _bracket(B)
    a = STRENGTH[k, i]
    return a + f * (STRENGTH[k, i + 1] - a)
