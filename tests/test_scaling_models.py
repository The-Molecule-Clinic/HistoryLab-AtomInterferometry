"""Tests for core/scaling_models.py (HDX-001 model comparison + budget).

Covers the analysis stage of docs/EXPERIMENTAL_PROTOCOL.md:

1. Boundary conditions of the protocol formulas (t = 0 -> exp(0) = 1,
   Omega = 0 -> D = 0 for every model);
2. Correct selection of the null model M0 by AIC and BIC on pure noise,
   including a non-zero systematic budget;
3. Reliable recognition of injected M1 / M3 / M4 signals with amplitude
   recovery at significance |Z| >= 5;
4. Correct arithmetic of compute_systematic_budget (gravity-gradient
   coupling, canonical RSS combination) and SYSTEMATICS_DOMINATE integration
   with the canonical status machine when systematics exceed 50%.

All datasets are generated from fixed seeds: the suite is deterministic.
"""

import numpy as np
import pytest

from core.scaling_models import (
    FIT_STATUS_UNIDENTIFIABLE,
    MODEL_NAMES,
    MODEL_SPECS,
    SYSTEMATIC_COMPONENTS,
    compute_systematic_budget,
    extract_channels,
    fit_model,
    model_basis,
    run_protocol,
)
from core.statistics import combine_errors, even, odd
from core.status import SYSTEMATICS_DOMINATE

# Campaign grid mirroring the HDX-001 scan (Omega x T_prep) with a spread of
# interferometer times so that M3/M4 are distinguishable from M1.
OMEGAS = np.repeat(np.array([1e-4, 3e-4, 1e-3, 3e-3, 1e-2]), 4)
TPREPS = np.tile(np.array([2.0, 5.0, 10.0, 20.0]), 5)
TIMES = np.array([0.2, 0.5, 1.0, 2.0] * 5)
SIGMA_STAT = 1e-8


def make_records(D, sigma_stat=SIGMA_STAT):
    return [
        {
            "omega": float(o),
            "t_prep": float(tp),
            "T": float(t),
            "D_odd": float(d),
            "sigma_stat": float(sigma_stat),
        }
        for o, tp, t, d in zip(OMEGAS, TPREPS, TIMES, D)
    ]


# ----------------------------------------------------------------------
# 1. Boundary conditions of the protocol formulas
# ----------------------------------------------------------------------

def test_memory_factor_is_one_at_zero_time():
    # t = 0 -> exp(-0/tau) = 1 for any tau > 0.
    assert model_basis("M3", 1.0, 10.0, T=0.0, tau=2.0)[0] == 1.0
    assert model_basis("M4", 1.0, 3.0, T=0.0, tau=0.5)[0] == 3.0


def test_history_channel_vanishes_at_zero_rotation():
    # Omega = 0 -> D = 0 identically for every model M1-M4.
    for name in ("M1", "M2", "M3", "M4"):
        basis = model_basis(name, 0.0, 5.0, T=[0.5], tau=1.0)
        assert np.all(basis == 0.0), name
    # M0 has no parameters: its basis is identically zero and A undefined.
    assert np.all(model_basis("M0", [1e-3, 1e-2], [2.0, 5.0]) == 0.0)


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError):
        model_basis("M9", 1e-3, 2.0)
    with pytest.raises(ValueError):
        model_basis("M3", 1e-3, 2.0, T=0.5)  # missing tau
    with pytest.raises(ValueError):
        model_basis("M3", 1e-3, 2.0, T=0.5, tau=-1.0)
    with pytest.raises(ValueError):
        fit_model("M1", [1e-3], [2.0], [0.5], [1e-6], [0.0])  # sigma <= 0


def test_extract_channels_mirrors_canonical_formulas():
    phi_plus, phi_minus = 0.37, -0.11
    channels = extract_channels(phi_plus, phi_minus)
    assert channels["D_odd"] == pytest.approx(odd(phi_plus, phi_minus))
    assert channels["D_even"] == pytest.approx(even(phi_plus, phi_minus))


# ----------------------------------------------------------------------
# 2. Null model M0 selection on pure noise with a systematic budget
# ----------------------------------------------------------------------

def test_M0_selected_by_aic_and_bic_on_pure_noise():
    rng = np.random.default_rng(7319)
    D = rng.normal(0.0, SIGMA_STAT, len(OMEGAS))
    result = run_protocol(
        make_records(D),
        systematic_inputs={
            "k_eff": 1.61e7,
            "T": 0.5,
            "sigma_laser_phase": 1e-9,
            "sigma_vibration": 2e-9,
        },
    )
    assert result["best_aic"] == "M0"
    assert result["best_bic"] == "M0"
    # M0 carries no parameters: chi2 = aic = bic and A / Z stay undefined.
    m0 = result["models"]["M0"]
    assert m0["k"] == 0
    assert m0["A"] is None and m0["Z"] is None
    # The campaign weights by sigma_total = sqrt(sigma_stat^2 + sigma_sys^2),
    # so the null chi2 is taken in units of the full budget, not sigma_stat.
    sigma_sys_campaign = float(combine_errors(1e-9, 2e-9))
    sigma_total = np.sqrt(SIGMA_STAT ** 2 + sigma_sys_campaign ** 2)
    assert m0["chi2"] == pytest.approx(float(np.sum((D / sigma_total) ** 2)))
    assert m0["aic"] == pytest.approx(m0["chi2"])
    assert m0["bic"] == pytest.approx(m0["chi2"])
# ----------------------------------------------------------------------
# 3. Injected-signal recognition (M1, M3, M4) at |Z| >= 5
# ----------------------------------------------------------------------

def test_M1_injection_detected_and_amplitude_recovered():
    rng = np.random.default_rng(20260915)
    true_a = 2e-4
    D = true_a * OMEGAS + rng.normal(0.0, SIGMA_STAT, len(OMEGAS))
    fit = fit_model("M1", OMEGAS, TPREPS, TIMES, D, np.full(len(OMEGAS), SIGMA_STAT))
    assert fit["Z"] >= 5.0
    assert abs(fit["A"] - true_a) <= 3.0 * fit["sigma_A"]
    result = run_protocol(make_records(D))
    assert result["best_aic"] == "M1"
    assert result["best_bic"] == "M1"
    assert result["physics_claim"] == "BLOCKED"


def test_M3_injection_detected_and_amplitude_recovered():
    rng = np.random.default_rng(424242)
    true_a, true_tau = 2e-4, 1.0
    D = (
        true_a
        * OMEGAS
        * np.exp(-TIMES / true_tau)
        + rng.normal(0.0, SIGMA_STAT, len(OMEGAS))
    )
    sigma_total = np.full(len(OMEGAS), SIGMA_STAT)
    fit = fit_model("M3", OMEGAS, TPREPS, TIMES, D, sigma_total)
    assert fit["Z"] >= 5.0
    assert abs(fit["A"] - true_a) <= 3.0 * fit["sigma_A"]
    assert abs(fit["tau"] - true_tau) <= 0.25 * true_tau
    result = run_protocol(make_records(D))
    assert result["best_aic"] == "M3"


def test_M4_injection_detected_and_amplitude_recovered():
    rng = np.random.default_rng(90210)
    true_a, true_tau = 2e-4, 1.5
    D = (
        true_a
        * OMEGAS
        * TPREPS
        * np.exp(-TIMES / true_tau)
        + rng.normal(0.0, SIGMA_STAT, len(OMEGAS))
    )
    sigma_total = np.full(len(OMEGAS), SIGMA_STAT)
    fit = fit_model("M4", OMEGAS, TPREPS, TIMES, D, sigma_total)
    assert fit["Z"] >= 5.0
    assert abs(fit["A"] - true_a) <= 3.0 * fit["sigma_A"]
    assert abs(fit["tau"] - true_tau) <= 0.25 * true_tau
    result = run_protocol(make_records(D))
    assert result["best_aic"] == "M4"


# ----------------------------------------------------------------------
# 4. Systematic budget arithmetic and SYSTEMATICS_DOMINATE integration
# ----------------------------------------------------------------------

def test_systematic_budget_components_and_gravity_gradient():
    k_eff = 1.61e7
    T, T_zz, delta_z, delta_v_z = 0.5, -3.0e-6, 1.2e-4, 5.0e-6
    extras = {
        "sigma_laser_phase": 2e-8,
        "sigma_zeeman_magnetic_gradient": 1e-8,
        "sigma_stark_shift": 5e-9,
        "sigma_wavefront_aberration": 3e-9,
        "sigma_reversal_imperfection": 2e-8,
        "sigma_thermal_expansion": 4e-9,
        "sigma_vibration": 1e-8,
        "sigma_raman_frequency_drift": 6e-9,
        "sigma_contrast_calibration": 5e-9,
    }
    budget = compute_systematic_budget(
        k_eff=k_eff, T=T, T_zz=T_zz, delta_z=delta_z, delta_v_z=delta_v_z, **extras
    )
    # Exactly ten components plus the RSS-combined total.
    assert len(SYSTEMATIC_COMPONENTS) == 10
    assert set(budget) == set(SYSTEMATIC_COMPONENTS) | {"sigma_sys"}
    # Gravity-gradient coupling: magnitude of k_eff * T_zz * (dz + dv*T) * T^2.
    expected_gg = abs(k_eff * T_zz * (delta_z + delta_v_z * T) * T ** 2)
    assert budget["gravity_gradient"] == pytest.approx(expected_gg, rel=1e-12)
    # Canonical RSS combination of all ten components.
    expected_sys = float(combine_errors(*[budget[name] for name in SYSTEMATIC_COMPONENTS]))
    assert budget["sigma_sys"] == pytest.approx(expected_sys, rel=1e-12)
    # Negative T_zz must not leak a negative uncertainty into the budget.
    assert all(budget[name] >= 0.0 for name in SYSTEMATIC_COMPONENTS)


def test_dominant_systematics_force_SYSTEMATICS_DOMINATE():
    rng = np.random.default_rng(112358)
    true_a = 2e-4
    D = true_a * OMEGAS + rng.normal(0.0, SIGMA_STAT, len(OMEGAS))
    # A vibration floor of 1e-3 rad swamps sigma_stat = 1e-8: the systematic
    # budget exceeds 50% of every sigma_total, so the canonical status
    # machine refuses any interpretation regardless of signal strength.
    result = run_protocol(
        make_records(D, sigma_stat=1e-9),
        systematic_inputs={"k_eff": 1.61e7, "T": 0.5, "sigma_vibration": 1e-3},
    )
    assert result["sigma_sys"] == pytest.approx(1e-3)
    assert set(result["record_statuses"]) == {SYSTEMATICS_DOMINATE}
    assert result["status"] == SYSTEMATICS_DOMINATE
    assert result["physics_claim"] == "BLOCKED"


def test_records_accept_reversal_pairs_via_canonical_channels():
    true_a = 2e-4
    # Same campaign supplied as +Omega/-Omega reversal pairs instead of a
    # pre-extracted odd channel: run_protocol must reproduce D_odd itself.
    # The identical jitter cancels exactly in the canonical odd combination.
    # Under the mandatory standard-model subtraction rule a raw-pair campaign
    # must supply the standard prediction; here the campaign carries pure
    # history signal, so the explicit standard odd is identically zero and
    # the residual equals D_odd unchanged.
    d_odd = true_a * OMEGAS
    jitter = SIGMA_STAT / 100.0
    records = [
        {
            "omega": float(o),
            "t_prep": float(tp),
            "T": float(t),
            "phi_plus": float(d + jitter),
            "phi_minus": float(-d + jitter),
            "sigma_stat": SIGMA_STAT,
        }
        for o, tp, t, d in zip(OMEGAS, TPREPS, TIMES, d_odd)
    ]
    zero_standard = np.zeros_like(OMEGAS)
    result = run_protocol(records, D_odd_standard=zero_standard)
    assert result["models"]["M1"]["A"] == pytest.approx(true_a, rel=1e-9)
    assert result["n_records"] == len(OMEGAS)
    # Information-criterion arithmetic for the parameterised models.
    for name in MODEL_NAMES:
        fit = result["models"][name]
        k = MODEL_SPECS[name]["k"]
        assert fit["aic"] == pytest.approx(fit["chi2"] + 2.0 * k)
        assert fit["bic"] == pytest.approx(fit["chi2"] + k * np.log(fit["n"]))


# ----------------------------------------------------------------------
# 5. Identifiability guard: constant readout time / constant T_prep
# ----------------------------------------------------------------------

def test_constant_readout_time_does_not_crash_m3():
    # Regression (stress-test blocker): a campaign where every point shares
    # the same readout time T = 2.0 s makes A and tau mathematically
    # indistinguishable in M3/M4. The fitter must NOT crash: it flags both
    # exponential models as UNIDENTIFIABLE_DESIGN with AIC = BIC = inf and
    # excludes them from winner selection, so the null model M0 wins.
    rng = np.random.default_rng(20260915)
    n = 20
    omega = np.linspace(1e-4, 1e-2, n)
    t_prep = np.linspace(2.0, 20.0, n)
    T = np.full(n, 2.0)  # degenerate design: single readout time, std(T) = 0
    D = rng.normal(0.0, SIGMA_STAT, n)
    sigma = np.full(n, SIGMA_STAT)

    # Direct fit_model calls must return a flagged result instead of raising.
    for name in ("M3", "M4"):
        fit = fit_model(name, omega, t_prep, T, D, sigma)
        assert fit["identifiable"] is False
        assert fit["status"] == FIT_STATUS_UNIDENTIFIABLE
        assert np.isinf(fit["aic"]) and np.isinf(fit["bic"])
        assert fit["A"] is None and fit["tau"] is None

    # End-to-end: run_protocol survives and M0 is selected as the winner.
    records = [
        {
            "omega": float(o),
            "t_prep": float(tp),
            "T": float(t),
            "D_odd": float(d),
            "sigma_stat": SIGMA_STAT,
        }
        for o, tp, t, d in zip(omega, t_prep, T, D)
    ]
    result = run_protocol(records)
    assert result["best_aic"] == "M0"
    assert result["best_bic"] == "M0"
    assert result["models"]["M3"]["identifiable"] is False
    assert result["models"]["M4"]["identifiable"] is False


def test_M4_requires_Tprep_variation_but_M3_does_not():
    # Identifiability asymmetry: M3 needs only variation in the readout
    # time T, while M4 additionally requires variation in T_prep (otherwise
    # A*T_prep collapses into a constant amplitude factor).
    rng = np.random.default_rng(31415)
    n = 20
    omega = np.linspace(1e-4, 1e-2, n)
    T = np.linspace(0.2, 2.0, n)  # varying readout time -> M3 identifiable
    sigma = np.full(n, SIGMA_STAT)

    t_prep_constant = np.full(n, 5.0)
    D = rng.normal(0.0, SIGMA_STAT, n)
    assert fit_model("M3", omega, t_prep_constant, T, D, sigma)["identifiable"] is True
    m4_const = fit_model("M4", omega, t_prep_constant, T, D, sigma)
    assert m4_const["identifiable"] is False
    assert m4_const["status"] == FIT_STATUS_UNIDENTIFIABLE
    assert np.isinf(m4_const["aic"])

    t_prep_varying = np.linspace(2.0, 20.0, n)
    assert fit_model("M4", omega, t_prep_varying, T, D, sigma)["identifiable"] is True


# ----------------------------------------------------------------------
# 6. Mandatory standard-model subtraction: known physics alone selects M0
# ----------------------------------------------------------------------

def test_standard_physics_alone_selects_m0():
    # Regression (stress-test blocker): a campaign of raw (+Omega, -Omega)
    # pairs carrying ONLY the known standard Coriolis response (no injected
    # history memory) must select M0 after the mandatory subtraction of the
    # standard model. Fitting the raw signal instead would let the linear
    # Coriolis term be misread as an M1 history amplitude.
    from core.physical_model import load_config, standard_phase

    cfg = load_config()
    v_perp = float(cfg["v_perp_m_s"])
    assert v_perp > 0.0  # non-blind configuration: odd response is non-zero

    def std_pair(omega, T):
        # Full standard phases at this point's readout time; the Earth-rotation
        # part is even and cancels in the odd channel by construction.
        cfg_point = {**cfg, "T_free_s": float(T)}
        return (
            standard_phase(cfg_point, +float(omega)),
            standard_phase(cfg_point, -float(omega)),
        )

    def standard_odd_fn(omega, t_prep, T):
        return np.array([odd(*std_pair(o, t)) for o, t in zip(omega, T)])

    # Sanity: the synthetic campaign really carries a non-zero standard odd.
    assert not np.allclose(standard_odd_fn(OMEGAS, TPREPS, TIMES), 0.0)

    jitter = SIGMA_STAT / 100.0  # identical on both arms: cancels in odd()
    records = [
        {
            "omega": float(o),
            "t_prep": float(tp),
            "T": float(t),
            "phi_plus": float(p) + jitter,
            "phi_minus": float(m) + jitter,
            "sigma_stat": SIGMA_STAT,
        }
        for o, tp, t, (p, m) in zip(OMEGAS, TPREPS, TIMES, map(std_pair, OMEGAS, TIMES))
    ]

    # Without a standard prediction the raw-pair campaign is rejected outright.
    with pytest.raises(ValueError, match="standard-model"):
        run_protocol(records)

    # With the mandatory subtraction the residual vanishes and M0 wins by AIC
    # and BIC; all five models stay identifiable on this varied-T design.
    result = run_protocol(records, standard_odd_fn=standard_odd_fn)
    assert result["best_aic"] == "M0"
    assert result["best_bic"] == "M0"
    for name in MODEL_NAMES:
        assert result["models"][name]["identifiable"] is True
    # The M1 amplitude of the residual is consistent with zero (no history).
    assert abs(result["models"]["M1"]["A"]) <= 3.0 * result["models"]["M1"]["sigma_A"]