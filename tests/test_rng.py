"""Keyed kernel RNG (src/rng.py): known answers, uniformity, reproducibility."""

import json
import os
from pathlib import Path

import numba
import numpy as np
import pytest
from numba import njit, uint64

from src.parameters import Parameters
from src.rng import keyed_uniform, philox4x32

REPO_ROOT = Path(__file__).resolve().parents[1]

# Random123 kat_vectors, philox4x32_10: (counter, key, expected output)
KAT = [
    ((0, 0, 0, 0), (0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
    (
        (0xFFFFFFFF,) * 4,
        (0xFFFFFFFF,) * 2,
        (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD),
    ),
    (
        (0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344),
        (0xA4093822, 0x299F31D0),
        (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1),
    ),
]


@njit
def _stream(seed_k, atom_id, step, n):
    out = np.empty(n)
    block = (uint64(0), uint64(0), uint64(0), uint64(0))
    for d in range(n):
        out[d], block = keyed_uniform(seed_k, atom_id, step, d, block)
    return out


@pytest.mark.parametrize("ctr, key, ref", KAT)
def test_philox_known_answers(ctr, key, ref):
    out = philox4x32(*map(np.uint64, ctr), *map(np.uint64, key))
    assert [int(x) for x in out] == list(ref)


def test_uniform_range_and_moments():
    u = np.concatenate(
        [_stream(np.uint64(12345), a, np.uint64(7), 1000) for a in range(200)]
    )
    assert u.min() >= 0.0 and u.max() < 1.0
    assert abs(u.mean() - 0.5) < 0.005
    assert abs(u.var() - 1.0 / 12.0) < 0.002


def test_stream_depends_on_every_key_part():
    seed, atom, step = np.uint64(1), 3, np.uint64(5)
    base = _stream(seed, atom, step, 8)
    assert np.array_equal(base, _stream(seed, atom, step, 8))
    for args in (
        (np.uint64(2), atom, step),  # seed, low half
        (np.uint64(1 + 2**40), atom, step),  # seed, high half
        (seed, 4, step),
        (seed, atom, np.uint64(6)),
    ):
        assert not np.array_equal(base, _stream(*args, 8))


@pytest.fixture
def small_config(tmp_path):
    d = json.loads(
        (REPO_ROOT / "setup parameters" / "Tiecke_Setup.json").read_text()
    )
    d["Atoms"]["number"] = 200
    d["Simulation"]["interaction"] = "Lithium6LevelInteraction"  # 4-level scatters nothing
    path = tmp_path / "small.json"
    path.write_text(json.dumps(d))
    prev = os.getcwd()
    os.chdir(REPO_ROOT)
    try:
        yield str(path)
    finally:
        os.chdir(prev)


def _final_state(config, n_threads, chunk, steps=20):
    sim = Parameters(config).build_simulation()
    numba.set_num_threads(n_threads)
    try:
        sim.warmup()
        with numba.parallel_chunksize(chunk):
            for i in range(steps):
                if not sim.step(i)[0]:
                    break
    finally:
        numba.set_num_threads(numba.config.NUMBA_NUM_THREADS)
    at = sim.simulation_atoms
    return [
        at.positions.copy(),
        at.velocities.copy(),
        at.groundstates.copy(),
        sim.excitation_counter.copy(),
        sim.excitation_hist.copy(),
    ]


def test_kernel_independent_of_threads_and_chunks(small_config):
    a = _final_state(small_config, 1, 0)
    b = _final_state(small_config, numba.config.NUMBA_NUM_THREADS, 8)
    assert a[3].sum() > 0, "no scattering events: test config too weak"
    for x, y in zip(a, b):
        assert np.array_equal(x, y)
