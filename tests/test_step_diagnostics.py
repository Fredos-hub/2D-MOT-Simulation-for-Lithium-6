"""Per-step diagnostics (beam_photons.csv, excitation_hist.csv) and a traceless warmup.

Per step, the beam counts and the (ground state, polarization) histogram both
add up to the new scattering events; an inactive beam scatters nothing; the
worker writes one row per step to each file, also across a checkpoint resume.
Tiny 18-level sims (atoms at rest in the beam overlap; the 4-level model
scatters nothing).
"""

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

import src.batch_worker as batch_worker
from src.batch_worker import BatchSimulationWorker
from src.checkpoint import ATOM_ARRAYS
from src.parameters import Parameters

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_SETUP = REPO_ROOT / "setup parameters" / "Tiecke_Setup.json"
OFF_BEAM = 2  # switched on after the run ends


def _config(n_atoms=20, t_ms=0.2):
    d = json.loads(BASE_SETUP.read_text())
    d["Atoms"]["number"] = n_atoms  # at rest in the beam overlap: scatter at once
    d["Atoms"]["sample_file"] = ""
    d["Atoms"]["start_position"] = [0.0, 0.0, 0.0]
    d["Atoms"]["start_velocity"] = [0.0, 0.0, 0.0]
    d["Simulation"]["simulated_time"] = t_ms
    d["Lasers"][OFF_BEAM]["t_on"] = 10 * t_ms
    return d


@pytest.fixture(autouse=True)
def _repo_root_cwd():
    prev = os.getcwd()
    os.chdir(REPO_ROOT)
    try:
        yield
    finally:
        os.chdir(prev)


@pytest.fixture
def tiny_input(tmp_path):
    (tmp_path / "tiny.json").write_text(json.dumps(_config()))
    return str(tmp_path), "tiny.json"


@pytest.fixture
def isolated_results(tmp_path, monkeypatch):
    root = tmp_path / "repo_root"
    root.mkdir()
    monkeypatch.setattr(batch_worker, "REPO_ROOT", str(root))
    return root


def _rows(run0, name):
    with open(os.path.join(run0, name), newline="") as f:
        r = csv.reader(f)
        header = next(r)
        return header, np.array([[int(x) for x in row] for row in r if row])


def test_warmup_leaves_no_trace(tiny_input):
    directory, fn = tiny_input
    sim = Parameters(os.path.join(directory, fn)).build_simulation()
    at = sim.simulation_atoms
    before = {n: getattr(at, n).copy() for n in ATOM_ARRAYS}
    sim.warmup()
    for n in ATOM_ARRAYS:
        assert np.array_equal(getattr(at, n), before[n]), n
    assert sim.excitation_counter.sum() == 0
    assert sim.excitation_hist.sum() == 0
    assert sim.substep_counter.sum() == 0
    assert sim.beam_photons_step.sum() == 0
    assert sim.excitation_hist_step.sum() == 0


def test_step_counts_match_scattering_events(tiny_input):
    directory, fn = tiny_input
    sim = Parameters(os.path.join(directory, fn)).build_simulation()
    sim.warmup()
    total = 0
    for i in range(sim.max_step_number):
        before = int(sim.excitation_counter.sum())
        cont = sim.step(i)[0]
        events = int(sim.excitation_counter.sum()) - before
        assert int(sim.beam_photons_step.sum()) == events
        assert int(sim.excitation_hist_step.sum()) == events
        assert sim.beam_photons_step[OFF_BEAM] == 0
        total += events
        if not cont:
            break
    assert total > 0, "test config scatters no photons"
    assert int(sim.excitation_hist.sum()) == total


def test_worker_writes_one_row_per_step(tiny_input, isolated_results):
    directory, fn = tiny_input
    w = BatchSimulationWorker(directory, [fn], checkpoint_interval=1e9)
    w.run()
    run0 = os.path.join(w.batch_folder, "run_0")
    n_lasers = len(_config()["Lasers"])
    header, beam = _rows(run0, "beam_photons.csv")
    assert header == ["step"] + [f"beam_{k}" for k in range(n_lasers)]
    header, hist = _rows(run0, "excitation_hist.csv")
    assert header[0] == "step" and header[1:4] == ["g0_sm", "g0_pi", "g0_sp"]
    assert (len(header) - 1) % 3 == 0
    assert list(beam[:, 0]) == list(range(len(beam)))
    assert np.array_equal(beam[:, 0], hist[:, 0])
    assert np.array_equal(beam[:, 1:].sum(axis=1), hist[:, 1:].sum(axis=1))
    assert beam[:, 1:].min() >= 0 and beam[:, 1 + OFF_BEAM].sum() == 0
    assert beam[:, 1:].sum() > 0


def test_resume_continues_without_duplicate_steps(tiny_input, isolated_results):
    directory, fn = tiny_input
    w = BatchSimulationWorker(directory, [fn], checkpoint_interval=0.0)
    w.progressChanged.connect(
        lambda p: setattr(w, "_stop_current", True) if p >= 30 else None
    )
    w.run()
    run0 = os.path.join(w.batch_folder, "run_0")
    _, before = _rows(run0, "beam_photons.csv")
    BatchSimulationWorker("", [], resume_checkpoint_dir=run0).run()
    for name in ("beam_photons.csv", "excitation_hist.csv"):
        _, after = _rows(run0, name)
        steps = list(after[:, 0])
        assert len(steps) == len(set(steps)), f"duplicate steps in {name}"
        assert max(steps) > max(before[:, 0])
