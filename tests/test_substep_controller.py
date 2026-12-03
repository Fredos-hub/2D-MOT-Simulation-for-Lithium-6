"""Field-change sub-step controller: step-length rule, config parsing, cap = 0 = |B| tiers."""
import json
from pathlib import Path

import numpy as np
import pytest

from src.absorption_and_emission_process import _next_step_length
from src.parameters import Parameters

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_SETUP = REPO_ROOT / "setup parameters" / "Tiecke_Setup.json"


@pytest.fixture(autouse=True)
def _repo_root_cwd(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)  # Parameters resolves GUI/schema relative to CWD


def _config(tmp_path, **sim):
    d = json.loads(BASE_SETUP.read_text())
    d["Atoms"]["number"] = 20
    d["Simulation"]["simulated_time"] = 0.5  # > n_steps: the last step ends the run
    d["Simulation"].update(sim)
    path = tmp_path / "setup.json"
    path.write_text(json.dumps(d))
    return str(path)


def _run(path, n_steps=5):
    sim = Parameters(path).build_simulation()
    sim.warmup()
    for i in range(n_steps):
        sim.step(i)
    atoms = sim.simulation_atoms
    alive = np.flatnonzero(np.asarray(atoms.status) == 1)
    assert alive.size
    return sim, alive


def test_step_length_rule():
    cap, smax = 2e-5, 5e-5
    assert _next_step_length(20e-6, cap, 10e-6, cap, smax) == pytest.approx(9e-6)
    assert _next_step_length(10e-6, 1e-9, 10e-6, cap, smax) == pytest.approx(20e-6)  # growth <= x2
    assert _next_step_length(40e-6, 0.0, 10e-6, cap, smax) == pytest.approx(smax)
    assert _next_step_length(10e-6, 1.0, 10e-6, cap, smax) == pytest.approx(1e-6)  # floor


def test_config_units_and_defaults(tmp_path):
    p = Parameters(_config(tmp_path))
    assert p.is_valid(), p.errors
    assert (p.substep_field_cap, p.substep_max_length) == pytest.approx((2e-5, 5e-5))
    p = Parameters(_config(tmp_path, substep_field_cap=0.0, substep_max_length=100.0))
    assert p.is_valid(), p.errors
    assert (p.substep_field_cap, p.substep_max_length) == pytest.approx((0.0, 1e-4))


def test_cap_zero_uses_field_tiers(tmp_path):
    sim, alive = _run(_config(tmp_path, substep_field_cap=0.0))
    atoms = sim.simulation_atoms
    stored = np.array(atoms.max_step_lengths)[alive]
    for i in alive:  # tier for the field the last sub-step saw
        sim.magnetic_field.calculate_max_step_length(atoms, i)
    np.testing.assert_array_equal(np.array(atoms.max_step_lengths)[alive], stored)


def test_cap_bounds_step_length(tmp_path):
    sim, alive = _run(_config(tmp_path, substep_max_length=20.0))
    L = np.array(sim.simulation_atoms.max_step_lengths)[alive]
    assert np.all((L >= 1e-6) & (L <= 20e-6))
