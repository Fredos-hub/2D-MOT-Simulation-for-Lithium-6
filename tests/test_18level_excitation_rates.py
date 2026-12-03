"""
Sanity-check for Lithium18LevelInteraction excitation rates at |B|=0.

For an atom pinned in ground state 4 (|F=3/2, mF=-3/2>) and resonant light
(detuning = 0, doppler = 0) the per-polarization total excitation rate must
follow the dipole sum rule

    sigma-  :  pi  :  sigma+   =   3 : 2 : 1

i.e. 1 : 2/3 : 1/3 normalized. This holds when s_total << 1 so the
saturation denominator doesn't compress the ratio.
"""
import math
import numpy as np
import pytest

from src.interactions import Lithium18LevelInteraction
from src.interaction_wrappers import eighteen_level_wrappers as elw


# --- Li-6 D2 line constants (only the linewidth enters the rate formula) ---
NATURAL_LINEWIDTH = 2 * math.pi * 5.8724e6      # rad/s
TRANSITION_FREQUENCY = 446.799677e12            # Hz
SATURATION_INTENSITY = 25.4                     # W/m^2 (API parity; unused in formula)

# --- Test conditions ---
GROUND_STATE = 4
B_FIELD = 0.0
DETUNING = 0.0
DOPPLER = 0.0
LASER_INTENSITY = 0.05      # W/m^2 -- keeps max per-transition s ~ 1e-3
INTERVAL_S = 1.0e-3         # 1 ms per trial
N_TRIALS = 200              # repeat to tighten Poisson statistics
SEED = 42

EXPECTED_RATIO = np.array([1.0, 2.0 / 3.0, 1.0 / 3.0])      # sigma-, pi, sigma+  (3 : 2 : 1 sum)
RTOL = 0.05


def _total_excitation_rate(interaction, gs: int, driving_pol: int) -> float:
    """Sum 0.5*s*Gamma/(1+s_total) over all excited states, mirroring common._calculate_excitation_rate."""
    n_ex = interaction.number_of_excited_states
    sats = np.zeros(n_ex)
    for ex in range(n_ex):
        sats[ex] = interaction.calculate_saturation_parameter(
            driving_pol,          # polarization
            B_FIELD,              # magnetic_field_strength
            gs,                   # ground_state
            ex,                   # excited_state
            LASER_INTENSITY,      # laser_intensity
            NATURAL_LINEWIDTH,    # natural_linewidth
            SATURATION_INTENSITY, # saturation_intensity
            TRANSITION_FREQUENCY, # effective_transition_frequency
            DOPPLER,              # doppler_shift
            TRANSITION_FREQUENCY, # laser_beam_frequency
            DETUNING,             # detuning
        )
    s_total = sats.sum()
    return float(np.sum(0.5 * sats * NATURAL_LINEWIDTH / (1.0 + s_total)))


def _monte_carlo_count(rate: float, interval: float, rng: np.random.Generator) -> int:
    """Count Poisson events in `interval` by sampling t_event = -log(r)/rate, like the kernel."""
    count = 0
    t = 0.0
    while True:
        t += -math.log(rng.random()) / rate
        if t > interval:
            return count
        count += 1


@pytest.fixture(scope="module")
def interaction():
    return Lithium18LevelInteraction()


def test_analytical_excitation_rate_ratio(interaction):
    rates = np.array([_total_excitation_rate(interaction, GROUND_STATE, p) for p in range(3)])
    np.testing.assert_allclose(rates / rates[0], EXPECTED_RATIO, rtol=RTOL,
                               err_msg=f"Analytical ratio mismatch: {rates / rates[0]}")


def test_monte_carlo_excitation_count_ratio(interaction):
    rng = np.random.default_rng(SEED)
    rates = [_total_excitation_rate(interaction, GROUND_STATE, p) for p in range(3)]
    counts = np.array([
        sum(_monte_carlo_count(r, INTERVAL_S, rng) for _ in range(N_TRIALS))
        for r in rates
    ], dtype=np.float64)
    np.testing.assert_allclose(counts / counts[0], EXPECTED_RATIO, rtol=RTOL,
                               err_msg=f"MC ratio mismatch: {counts / counts[0]}")


# --- Test 1: linearity in intensity --------------------------------------
def test_saturation_parameter_linear_in_intensity(interaction):
    """At s << 1, saturation parameter is linear in laser intensity."""
    intensities = [1e-4, 2e-4, 4e-4]            # W/m^2 -- well below saturation
    sats = [
        interaction.calculate_saturation_parameter(
            0, B_FIELD, GROUND_STATE, 10,       # sigma-, gs=4, ex=10 (strongest)
            I, NATURAL_LINEWIDTH, SATURATION_INTENSITY,
            TRANSITION_FREQUENCY, DOPPLER, TRANSITION_FREQUENCY, DETUNING,
        )
        for I in intensities
    ]
    assert sats[1] / sats[0] == pytest.approx(2.0, rel=1e-9)
    assert sats[2] / sats[0] == pytest.approx(4.0, rel=1e-9)


# --- Test 2: Lorentzian detuning profile ---------------------------------
def test_lorentzian_detuning_profile(interaction):
    """s(d) / s(0) = 1 / (1 + (2d/Gamma)^2)."""
    detunings = NATURAL_LINEWIDTH * np.array([-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0])
    sats = np.array([
        interaction.calculate_saturation_parameter(
            0, B_FIELD, GROUND_STATE, 10,
            LASER_INTENSITY, NATURAL_LINEWIDTH, SATURATION_INTENSITY,
            TRANSITION_FREQUENCY, DOPPLER, TRANSITION_FREQUENCY, d,
        )
        for d in detunings
    ])
    expected = 1.0 / (1.0 + (2.0 * detunings / NATURAL_LINEWIDTH) ** 2)
    np.testing.assert_allclose(sats / sats[3], expected, rtol=1e-6)


# --- Test 8: every excited state has decay channels + total invariant ----
def test_every_excited_state_has_decay_channels(interaction):
    """No excited state may have all decay channels zero at B=0 (catches a zeroed row)."""
    for ex in range(interaction.number_of_excited_states):
        total = sum(
            interaction.calculate_branching_ratio(pol, gs, ex, B_FIELD)
            for gs in range(interaction.number_of_ground_states)
            for pol in range(3)
        )
        assert total > 0.0, f"Excited state {ex} has zero total decay rate at B=0"


def test_18level_per_ground_state_transition_strength_sum_is_half():
    """Excitation sum rule: Sum_{ex, pol} |CG|^2 = 0.5 for every ground state."""
    sums = np.array([
        sum(elw.calculate_transition_strength(gs, ex, pol, B_FIELD)
            for ex in range(12) for pol in range(3))
        for gs in range(6)
    ])
    np.testing.assert_allclose(sums, 0.5, rtol=0.02,
        err_msg=f"per-gs sums: {sums}")


def test_18level_per_excited_state_transition_strength_sum_is_quarter():
    """Deexcitation sum rule: Sum_{gs, pol} |CG|^2 = 0.25 for every excited state."""
    sums = np.array([
        sum(elw.calculate_transition_strength(gs, ex, pol, B_FIELD)
            for gs in range(6) for pol in range(3))
        for ex in range(12)
    ])
    np.testing.assert_allclose(sums, 0.25, rtol=0.02,
        err_msg=f"per-ex sums: {sums}")


def _exact_zeeman_shifts(B):
    """Exact Li-6 D2 transition shifts E(B) - E(0) in Hz, indexed [gs, ex],
    from the diagonalizer (same state labels as both 18-level models)."""
    from src import diagonalizer_setup as ds
    s = ds.get_li6_setup()

    def shifts(H, Z, J, fsq, mf, f):
        def energies(b):
            v = ds._labeled_vectors(H, Z, b, s["I"], J, fsq, mf, f)
            return np.einsum("ik,ij,jk->k", v, H + b * Z, v) / ds.H_PLANCK
        return energies(B) - energies(0.0)

    g = shifts(s["Hg_hfs"], s["Hg_zee"], s["Jg"], s["fsq_g"],
               ds.GROUND_MF, ds.GROUND_F)
    e = shifts(s["He_hfs"], s["He_zee"], s["Je"], s["fsq_e"],
               ds.EXCITED_MF, ds.EXCITED_F)
    return e[None, :] - g[:, None]


def _allowed_transitions():
    from src import diagonalizer_setup as ds
    return [(gs, ex, pol) for gs in range(6) for ex in range(12)
            for pol in range(3)
            if ds.li6_d2_strength(gs, ex, pol, 1e-7) > 1e-3]


def _model_shift(model, pol, gs, ex, B):
    return (model.calculate_transition_frequency_shift(pol, gs, ex, B)
            - model.calculate_transition_frequency_shift(pol, gs, ex, 0.0))


def test_simple_18level_zeeman_slopes_match_exact_at_zero_field():
    """As B -> 0 the exact slopes are g_F*mF; the simple model must reproduce
    them. 1e-7 T: the 2P3/2 HFS is only a few MHz, so 0.1 G is already
    ~30 % non-linear and cannot serve as the linear-regime field."""
    from src.interactions import SimpleEighteenLevelInteraction
    simple = SimpleEighteenLevelInteraction()
    B = 1e-7
    exact = _exact_zeeman_shifts(B)
    for gs, ex, pol in _allowed_transitions():
        if abs(exact[gs, ex] / B) < 1e6:  # (near-)zero slope
            continue
        np.testing.assert_allclose(
            _model_shift(simple, pol, gs, ex, B) / B, exact[gs, ex] / B,
            rtol=0.02, err_msg=f"(gs={gs}, ex={ex}, pol={pol})")


@pytest.mark.parametrize("B", [1e-7, 1e-6, 1e-5, 3e-5, 1e-4])
def test_full_18level_zeeman_shift_matches_exact_below_1G(B):
    """The empirical full-model fit must stay within 0.15 Gamma of the exact
    shift up to 1 G (worst today: 0.124 Gamma, transitions 4->2 and 5->8).
    Compared in absolute frequency: a slope ratio blows up a constant ~10 kHz
    fit offset as 1/B near zero field."""
    full = Lithium18LevelInteraction()
    exact = _exact_zeeman_shifts(B)
    gamma_hz = NATURAL_LINEWIDTH / (2 * math.pi)
    for gs, ex, pol in _allowed_transitions():
        err = abs(_model_shift(full, pol, gs, ex, B) - exact[gs, ex])
        assert err < 0.15 * gamma_hz, (
            f"(gs={gs}, ex={ex}, pol={pol}) B={B:g} T: "
            f"|full - exact| = {err / gamma_hz:.3f} Gamma")


def test_18level_zeeman_slopes_converge_to_6level_at_high_field():
    """In the Paschen-Back regime (B ~ 0.5 T, Zeeman >> HFS) the set of unique
    Zeeman slopes per polarization for allowed 18-level transitions must coincide
    with the 6-level slopes -- only m_J matters once HFS is perturbative."""
    from src.interactions import Lithium6LevelInteraction
    six = Lithium6LevelInteraction()
    full18 = Lithium18LevelInteraction()

    B_high = 0.5    # Tesla
    dB = 1e-4

    def slope(interaction, gs, ex, pol):
        return (interaction.calculate_transition_frequency_shift(pol, gs, ex, B_high + dB)
                - interaction.calculate_transition_frequency_shift(pol, gs, ex, B_high)) / dB

    def collect(slopes_list, tol):
        """De-duplicate slopes within `tol` (rad/s/T) to get the unique set."""
        unique = []
        for s in slopes_list:
            if not any(abs(s - u) < tol for u in unique):
                unique.append(s)
        return sorted(unique)

    for pol in range(3):
        six_slopes = []
        for gs in range(2):
            for ex in range(4):
                if six.calculate_branching_ratio(pol, gs, ex, B_high) > 1e-6:
                    six_slopes.append(slope(six, gs, ex, pol))

        full_slopes = []
        for gs in range(6):
            for ex in range(12):
                if elw.calculate_transition_strength(gs, ex, pol, B_high) < 1e-6:
                    continue
                full_slopes.append(slope(full18, gs, ex, pol))

        if not six_slopes or not full_slopes:
            continue

        tol = 0.05 * max(abs(s) for s in six_slopes)
        six_unique = collect(six_slopes, tol)
        full_unique = collect(full_slopes, tol)

        np.testing.assert_allclose(full_unique, six_unique, rtol=0.05, atol=tol,
            err_msg=f"pol={pol}: 18-level unique slopes {full_unique} "
                    f"!= 6-level slopes {six_unique}")


# --- Test 9: 3:2:1 sum rule for both stretched states --------------------
@pytest.mark.parametrize("gs, expected_ratio", [
    (4, (1.0, 2.0 / 3.0, 1.0 / 3.0)),   # |F=3/2, mF=-3/2>, stretched
    (5, (1.0 / 3.0, 2.0 / 3.0, 1.0)),   # |F=3/2, mF=+3/2>, mirror-stretched
])
def test_stretched_state_dipole_ratio(gs, expected_ratio):
    """Both stretched F=3/2 ground states obey the 3:2:1 dipole sum ratio (or its mirror)."""
    sums = np.array([
        sum(elw.calculate_transition_strength(gs, ex, pol, B_FIELD) for ex in range(12))
        for pol in range(3)
    ])
    norm = sums / sums.max()
    np.testing.assert_allclose(norm, expected_ratio, rtol=RTOL,
        err_msg=f"gs={gs} dipole ratio mismatch: {norm}")
