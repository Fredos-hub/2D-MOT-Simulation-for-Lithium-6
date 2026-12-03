"""Strength hoisting with compile-time dispatch (interaction_wrappers/dispatch.py).

Built-in classes take the fast path; their dispatched saturation must equal
their own calculate_saturation_parameter bit for bit. A class with only the
base API must still work: dispatch falls back to calculate_saturation_parameter
and the kernel runs with it.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from numba import int32, njit, typeof
from numba.experimental import jitclass

import src.interaction_wrappers.dispatch as dispatch
import src.interactions as interactions
from src.parameters import Parameters

GAMMA = 2 * np.pi * 5.8724e6
F0 = 446.799677e12
REPO_ROOT = Path(__file__).resolve().parents[1]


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
def _dispatched(inter, pol, gs, es, B, I, f_eff, dop, f_laser, det):
    s = dispatch.transition_strength(inter, pol, gs, es, B)
    return dispatch.saturation_parameter(
        inter, s, pol, B, gs, es, I, GAMMA, 25.4, f_eff, dop, f_laser, det
    )


def _table():
    rng = np.random.default_rng(1)
    b_axis = np.linspace(0.0, 0.05, 9)
    return interactions.Lithium6DiagonalizerTableInteraction(
        b_axis, rng.normal(size=(9, 6, 12)), rng.random((9, 6, 12, 3))
    )


@jitclass([
    ("inner", interactions.Lithium6LevelInteraction.class_type.instance_type),
    ("number_of_ground_states", int32),
    ("number_of_excited_states", int32),
])
class BaseApiOnly:
    """6-level model behind the base API only (no fast-path methods)."""

    def __init__(self):
        self.inner = interactions.Lithium6LevelInteraction()
        self.number_of_ground_states = self.inner.number_of_ground_states
        self.number_of_excited_states = self.inner.number_of_excited_states

    def calculate_transition_frequency_shift(
        self, polarization, ground_state, excited_state,
        magnetic_field_strength,
    ):
        return self.inner.calculate_transition_frequency_shift(
            polarization, ground_state, excited_state, magnetic_field_strength
        )

    def calculate_saturation_parameter(
        self, polarization, magnetic_field_strength, ground_state,
        excited_state, laser_intensity, natural_linewidth,
        saturation_intensity, effective_transition_frequency, doppler_shift,
        laser_beam_frequency, detuning,
    ):
        return self.inner.calculate_saturation_parameter(
            polarization, magnetic_field_strength, ground_state,
            excited_state, laser_intensity, natural_linewidth,
            saturation_intensity, effective_transition_frequency,
            doppler_shift, laser_beam_frequency, detuning,
        )

    def calculate_rate(
        self, saturation_parameters, total_saturation_parameter,
        natural_linewidth, excitation_rates,
    ):
        self.inner.calculate_rate(
            saturation_parameters, total_saturation_parameter,
            natural_linewidth, excitation_rates,
        )

    def calculate_branching_ratio(
        self, polarization, ground_state, excited_state,
        magnetic_field_strength,
    ):
        return self.inner.calculate_branching_ratio(
            polarization, ground_state, excited_state, magnetic_field_strength
        )


MODELS = {
    "6level": interactions.Lithium6LevelInteraction,
    "18level": interactions.Lithium18LevelInteraction,
    "diagonalizer": interactions.Lithium6DiagonalizerInteraction,
    "table": _table,
    "4level": interactions.Lithium4LevelInteraction,
    "simple18": interactions.SimpleEighteenLevelInteraction,
}


def _compare(inter, ref):
    nonzero = 0
    for B in (0.0, 3e-5, 1e-3, 4.2e-3, 2.7e-2):
        for gs in range(inter.number_of_ground_states):
            for es in range(inter.number_of_excited_states):
                for pol in range(3):
                    args = (pol, gs, es, B, 37.5, F0 - 76.75e6,
                            2 * np.pi * 1.3e6, F0, -2 * np.pi * 40e6)
                    old, new = _old(ref, *args), _dispatched(inter, *args)
                    assert old == new, (gs, es, pol, B, old, new)
                    nonzero += old > 0.0
    return nonzero


@pytest.mark.parametrize("name", MODELS)
def test_fast_path_is_identical(name):
    inter = MODELS[name]()
    assert dispatch.has_fast_path(typeof(inter))
    # 4-level is inert on main (code review 2026-10-20), all lines 0
    assert _compare(inter, inter) > 0 or name == "4level"


def test_base_api_class_uses_its_own_saturation():
    wrapped = BaseApiOnly()
    assert not dispatch.has_fast_path(typeof(wrapped))
    assert _compare(wrapped, interactions.Lithium6LevelInteraction()) > 0


def test_kernel_runs_with_base_api_class(tmp_path, monkeypatch):
    monkeypatch.chdir(REPO_ROOT)  # Parameters resolves GUI/schema relative to CWD
    d = json.loads((REPO_ROOT / "setup parameters" / "Tiecke_Setup.json").read_text())
    d["Atoms"]["number"] = 20
    d["Simulation"]["interaction"] = "Lithium6LevelInteraction"
    d["Simulation"]["simulated_time"] = 0.5  # > steps run: the last step ends the run
    path = tmp_path / "setup.json"
    path.write_text(json.dumps(d))
    sim = Parameters(str(path)).build_simulation()
    sim.simulation_interaction = BaseApiOnly()
    sim.warmup()
    for i in range(5):
        sim.step(i)
    assert np.asarray(sim.excitation_counter).sum() > 0
