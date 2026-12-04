"""Exact Li-6 D2 line positions and strengths from m_F blocks.

m_F is conserved for B along the quantization axis, so
H = A I.J + B_hfs Q + g_J mu_B B m_J (g_I = 0) splits into blocks of size
<= 2 (ground, Breit-Rabi) and <= 3 (excited), solved in closed form per call.
Label = energy rank inside the m_F block = zero-field F order (same-m_F states
never cross). Strengths from the eigenvectors and J-only Clebsch-Gordan
coefficients (nuclear spin is a spectator), cycling = 0.25.
Constants, labels and the line reference are those of diagonalizer_setup /
diagonalizer_wrappers. Replaces the Eureqa fits of eighteen_level_wrappers
(fitted at ground A = 150 MHz, 10-1000 G piece off by up to 2.7 Gamma).
"""

import math

import numpy as np
from numba import njit

import src.diagonalizer_setup as ds
from src.interaction_wrappers.diagonalizer_wrappers import (
    _CYCLING_GROUND_OFFSET,
)

I_N = ds.LI6_D2["I"]
MUB = ds.BOHR_MAGNETON / ds.H_PLANCK  # Hz/T


def _e0(F, J, A, Bq):
    """Zero-field hyperfine energy of level F (Hz)."""
    K = F * (F + 1) - I_N * (I_N + 1) - J * (J + 1)
    if J < 1:
        return 0.5 * A * K
    q = Bq * (1.5 * K * (K + 1) - 2 * I_N * (I_N + 1) * J * (J + 1))
    return 0.5 * A * K + q / (4 * I_N * (2 * I_N - 1) * J * (2 * J - 1))


def _block(J, gJ, A, Bq, mF, B):
    """Block Hamiltonian (Hz) in |m_J, m_I>, m_J + m_I = mF, m_J descending."""
    basis = [(mj, mF - mj) for mj in np.arange(J, -J - 0.5, -1.0)
             if abs(mF - mj) <= I_N + 1e-9]
    n = len(basis)
    ij = np.zeros((3, 3))
    for k, (mj, mi) in enumerate(basis):
        ij[k, k] = mj * mi
        if k + 1 < n:  # |mJ, mI> <-> |mJ - 1, mI + 1>
            ij[k, k + 1] = ij[k + 1, k] = 0.5 * math.sqrt(
                (J * (J + 1) - mj * (mj - 1))
                * (I_N * (I_N + 1) - mi * (mi + 1)))
    H = A * ij
    if Bq != 0.0:
        H += Bq * (3 * ij @ ij + 1.5 * ij
                   - I_N * (I_N + 1) * J * (J + 1) * np.eye(3)) / (
            2 * I_N * (2 * I_N - 1) * J * (2 * J - 1))
    mJ = np.zeros(3)
    mI = np.zeros(3)
    for k, (mj, mi) in enumerate(basis):
        H[k, k] += gJ * MUB * B * mj
        mJ[k], mI[k] = mj, mi
    return H, mJ, mI, n


def _manifold(m, F_lab, mF_lab):
    """Per labelled state: size, rank, H0 upper triangle, Zeeman diag, basis."""
    J, gJ, A, Bq = m["J"], m["g_J"], m["A"], m["B_hfs"]
    e0 = np.array([_e0(F, J, A, Bq) for F in F_lab])
    k_all = range(len(F_lab))
    rank = np.array([np.sum((mF_lab == mF_lab[k]) & (e0 < e0[k]))
                     for k in k_all], dtype=np.int64)
    N = np.zeros(len(F_lab), dtype=np.int64)
    H0, Z = np.zeros((len(F_lab), 6)), np.zeros((len(F_lab), 3))
    mJ, mI = np.zeros((len(F_lab), 3)), np.zeros((len(F_lab), 3))
    for k in k_all:
        h0, mJ[k], mI[k], N[k] = _block(J, gJ, A, Bq, mF_lab[k], 0.0)
        H0[k] = h0[0, 0], h0[0, 1], h0[0, 2], h0[1, 1], h0[1, 2], h0[2, 2]
        Z[k] = np.diag(_block(J, gJ, A, Bq, mF_lab[k], 1.0)[0] - h0)
    return N, rank, H0, Z, mJ, mI


G_N, G_RANK, G_H0, G_Z, G_MJ, G_MI = _manifold(
    ds.LI6_D2["ground"], ds.GROUND_F, ds.GROUND_MF)
E_N, E_RANK, E_H0, E_Z, E_MJ, E_MI = _manifold(
    ds.LI6_D2["excited"], ds.EXCITED_F, ds.EXCITED_MF)
GROUND_MF = ds.GROUND_MF.astype(np.float64)
EXCITED_MF = ds.EXCITED_MF.astype(np.float64)


def _cg(mJ, q):
    """<J'=3/2, mJ+q | J=1/2, mJ; 1, q> (absorption, cycling = 1)."""
    if q == 0:
        return math.sqrt(2.0 / 3.0)
    return 1.0 if q * mJ > 0 else math.sqrt(1.0 / 3.0)


def _coupling():
    """COUP[pol, gs, es, a, b]: 0.5 CG between basis vectors (cycling 0.25)."""
    C = np.zeros((3, 6, 12, 3, 3))
    for p in range(3):
        q = p - 1
        for g in range(6):
            for e in range(12):
                for a in range(E_N[e]):
                    for b in range(G_N[g]):
                        if (abs(E_MI[e, a] - G_MI[g, b]) < 1e-9
                                and abs(E_MJ[e, a] - G_MJ[g, b] - q) < 1e-9):
                            C[p, g, e, a, b] = 0.5 * _cg(G_MJ[g, b], q)
    return C


COUP = _coupling()


@njit(cache=True)
def _eigvals3(a, b, c, d, e, f):
    """Ascending eigenvalues of [[a,b,c],[b,d,e],[c,e,f]], trigonometric."""
    q = (a + d + f) / 3
    p = math.sqrt(((a - q) ** 2 + (d - q) ** 2 + (f - q) ** 2
                   + 2 * (b * b + c * c + e * e)) / 6)
    A, D, F = (a - q) / p, (d - q) / p, (f - q) / p
    Bb, Cc, Ee = b / p, c / p, e / p
    r = 0.5 * (A * (D * F - Ee * Ee) - Bb * (Bb * F - Ee * Cc)
               + Cc * (Bb * Ee - D * Cc))
    phi = math.acos(min(1.0, max(-1.0, r))) / 3
    w2 = q + 2 * p * math.cos(phi)
    w0 = q + 2 * p * math.cos(phi + 2 * math.pi / 3)
    return w0, 3 * q - w0 - w2, w2


@njit(cache=True)
def _vec3(a, b, c, d, e, f, w):
    """Unit eigenvector for w: largest cross product of two rows of H - w."""
    rows = ((a - w, b, c), (b, d - w, e), (c, e, f - w))
    best, v0, v1, v2 = -1.0, 0.0, 0.0, 0.0
    for i, j in ((0, 1), (0, 2), (1, 2)):
        x, y = rows[i], rows[j]
        c0 = x[1] * y[2] - x[2] * y[1]
        c1 = x[2] * y[0] - x[0] * y[2]
        c2 = x[0] * y[1] - x[1] * y[0]
        nn = c0 * c0 + c1 * c1 + c2 * c2
        if nn > best:
            best, v0, v1, v2 = nn, c0, c1, c2
    nn = math.sqrt(best)
    return v0 / nn, v1 / nn, v2 / nn


@njit(cache=True)
def _energy(N, rank, H0, Z, k, B):
    h, z = H0[k], Z[k]
    a, d, f = h[0] + B * z[0], h[3] + B * z[1], h[5] + B * z[2]
    if N[k] == 1:
        return a
    if N[k] == 2:
        r = math.hypot(0.5 * (a - d), h[1])
        return 0.5 * (a + d) + (r if rank[k] == 1 else -r)
    return _eigvals3(a, h[1], h[2], d, h[4], f)[rank[k]]


@njit(cache=True)
def _vector(N, rank, H0, Z, k, B):
    h, z = H0[k], Z[k]
    a, d, f = h[0] + B * z[0], h[3] + B * z[1], h[5] + B * z[2]
    if N[k] == 1:
        return 1.0, 0.0, 0.0
    if N[k] == 2:
        th = 0.5 * math.atan2(2 * h[1], a - d)
        if rank[k] == 1:
            return math.cos(th), math.sin(th), 0.0
        return -math.sin(th), math.cos(th), 0.0
    w = _eigvals3(a, h[1], h[2], d, h[4], f)[rank[k]]
    return _vec3(a, h[1], h[2], d, h[4], f, w)


LINE0 = (_energy(E_N, E_RANK, E_H0, E_Z, 11, 0.0)
         - _energy(G_N, G_RANK, G_H0, G_Z, 5, 0.0))  # B=0 cycling line, Hz


@njit(cache=True)
def shift(gs, es, B):
    """Line position in Hz, B=0 cycling line at _CYCLING_GROUND_OFFSET."""
    eg = _energy(G_N, G_RANK, G_H0, G_Z, gs, B)
    ee = _energy(E_N, E_RANK, E_H0, E_Z, es, B)
    return ee - eg - LINE0 + _CYCLING_GROUND_OFFSET


@njit(cache=True)
def strength(pol, gs, es, B):
    """|<e| d_q |g>|^2 with cycling = 0.25, q = pol - 1."""
    if abs(EXCITED_MF[es] - GROUND_MF[gs] - (pol - 1)) > 1e-9:
        return 0.0
    vg = _vector(G_N, G_RANK, G_H0, G_Z, gs, B)
    ve = _vector(E_N, E_RANK, E_H0, E_Z, es, B)
    amp = 0.0
    for a in range(3):
        for b in range(3):
            amp += ve[a] * COUP[pol, gs, es, a, b] * vg[b]
    return amp * amp
