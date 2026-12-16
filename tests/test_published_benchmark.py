"""Regression tests for analysis/published_benchmark.py (87Rb literature benchmark).

Controls on the published Mach-Zehnder parameters (Peters, Chung, Chu,
Metrologia 38, 25 (2001); Barrett et al., Comptes Rendus Physique 15,
875-883 (2014), arXiv:1412.0711):

1. bit-consistent (< 1e-12 relative) agreement between the canonical
   Coriolis phase of core/physical_model.py and the published analytic
   formula Delta_phi_cor = 2 k_eff Omega v_perp T^2;
2. no false positive on the null campaign: strict M0 selection by AIC and
   BIC with per-record |Z| < 2 after the mandatory standard subtraction;
3. confident recognition of the injected weak history signal on the same
   realistic background (winner != M0, amplitude significance |Z| >= 5);
4. exact seed reproducibility of the whole campaign;
5. CLI summary integrity (physics_claim stays BLOCKED, exit code 0).

All datasets come from the fixed benchmark seed: the suite is deterministic.
"""

import numpy as np
import pytest

from analysis import published_benchmark as pb
from core import physical_model


def test_coriolis_phase_matches_published_formula():
    # Float64 machine-precision identity of the odd-channel Coriolis phase.
    check = pb.check_coriolis_formula()
    assert check["max_rel_error"] < 1e-12
    # Direct spot check at the Earth rate and a mid-range readout time.
    T, omega = 0.1, pb.OMEGA_EARTH_RAD_S
    cfg = {**pb.benchmark_cfg(T, omega), "g_m_s2": 0.0}
    canonical = physical_model.standard_odd(cfg)
    assert canonical == pytest.approx(pb.coriolis_shift_analytic(omega, T), rel=1e-12)


def test_null_campaign_selects_M0_without_false_positive():
    result = pb.run_campaign(injection_amplitude=0.0)
    assert result["n_records"] == 24
    assert result["best_aic"] == "M0"
    assert result["best_bic"] == "M0"
    # Strict no-false-positive gate: every record stays below |Z| = 2 and
    # the canonical status machine never escalates beyond NULL_COMPATIBLE.
    diag = pb.campaign_residuals()
    assert float(np.max(diag["abs_z"])) < 2.0
    assert set(result["record_statuses"]) == {"NULL_COMPATIBLE"}
    assert result["physics_claim"] == "BLOCKED"


def test_injection_detected_over_realistic_budget():
    result = pb.run_campaign(injection_amplitude=pb.INJECTION_AMPLITUDE)
    # The weak injected signal must confidently leave the null model ...
    assert result["best_aic"] != "M0"
    assert result["best_bic"] != "M0"
    winner = result["models"][result["best_aic"]]
    # ... with amplitude significance |Z| >= 5 on the full systematic budget.
    assert winner["Z"] is not None and winner["Z"] >= 5.0
    # The M1 amplitude is recovered within the fit uncertainty.
    m1 = result["models"]["M1"]
    assert abs(m1["A"] - pb.INJECTION_AMPLITUDE) <= 3.0 * m1["sigma_A"]
    assert result["physics_claim"] == "BLOCKED"


def test_campaign_is_reproducible_by_seed():
    # Same seed -> bit-identical campaign: residuals and every fit criterion.
    r1 = pb.run_campaign(injection_amplitude=pb.INJECTION_AMPLITUDE, seed=pb.SEED)
    r2 = pb.run_campaign(injection_amplitude=pb.INJECTION_AMPLITUDE, seed=pb.SEED)
    assert r1["best_aic"] == r2["best_aic"] and r1["best_bic"] == r2["best_bic"]
    for name in r1["models"]:
        assert r1["models"][name]["chi2"] == r2["models"][name]["chi2"]
        assert r1["models"][name]["aic"] == r2["models"][name]["aic"]
        assert r1["models"][name]["bic"] == r2["models"][name]["bic"]
    d1 = pb.campaign_residuals(seed=pb.SEED)
    d2 = pb.campaign_residuals(seed=pb.SEED)
    assert np.array_equal(d1["residual"], d2["residual"])
    assert np.array_equal(d1["abs_z"], d2["abs_z"])


def test_cli_summary_reports_success_and_blocks_claim(capsys):
    exit_code = pb.main()
    out = capsys.readouterr().out
    assert exit_code == 0
    assert "ALL CHECKS PASSED" in out
    assert "M0 / M0" in out          # null winner line
    assert "M1 / M1" in out          # injection winner line
    assert "BLOCKED" in out          # physics claim invariant