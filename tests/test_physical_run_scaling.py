"""Stage C regression tests: analysis/physical_run.py (defect D2).

Pins two properties of the null-control simulation:

1. Under H0 the normalized residual Z = r / error has unit variance
   (the old scan drew both arms with std=error, so std(Z) came out at
   ~1/sqrt(2) = 0.707 and significance was understated).
2. The scaling scan is seed-reproducible and Tprep genuinely enters the
   reported physics through the alpha_hist_2sigma_limit column
   (the Tprep axis used to be decoration: params.T was fixed and the
   loop variable never reached any model call).
"""

import math
import statistics

import pytest

from analysis import physical_run
from core.status import classify_status


def test_simulate_is_seed_reproducible():
    a = physical_run.simulate(seed=7319, n=10_000)
    b = physical_run.simulate(seed=7319, n=10_000)

    # Only the wall-clock timestamp may differ.
    a.pop("timestamp")
    b.pop("timestamp")
    assert a == b


def test_z_under_h0_has_unit_variance():
    # Pool Z samples over independent seeds: 120 runs x (20 scan cells
    # + 1 main reversal) = 2520 draws. Sampling error of the std is
    # ~1/sqrt(2*2520) ~= 1.4%, so rel=0.06 is a conservative band.
    zs = []
    for seed in range(1, 121):
        res = physical_run.simulate(seed=seed, n=1_000)
        zs.append(res["phase"]["Z"])
        zs.extend(row["Z"] for row in res["scaling_scan"])

    assert len(zs) == 120 * 21
    assert statistics.pstdev(zs) == pytest.approx(1.0, rel=0.06)
    assert abs(statistics.fmean(zs)) < 0.15


def test_scan_error_matches_odd_combination_formula():
    # error = sigma / sqrt(2 n): two independent arms of std sigma/sqrt(n)
    # combined as (phi_plus - phi_minus)/2.
    n = 4_000
    res = physical_run.simulate(seed=7319, n=n)
    expected_error = physical_run.SIGMA / math.sqrt(2 * n)

    assert res["phase"]["error"] == pytest.approx(expected_error)
    for row in res["scaling_scan"]:
        assert row["error_rad"] == pytest.approx(expected_error)


def test_alpha_limit_makes_tprep_genuine():
    # alpha_hist_2sigma_limit = 2*error/(Omega*Tprep): halving Omega*Tprep
    # doubles the bound, i.e. Tprep now reaches the reported physics.
    res = physical_run.simulate(seed=7319, n=1_000)
    rows = {(row["Omega"], row["Tprep"]): row for row in res["scaling_scan"]}

    for row in res["scaling_scan"]:
        expected = 2.0 * row["error_rad"] / (row["Omega"] * row["Tprep"])
        assert row["alpha_hist_2sigma_limit"] == pytest.approx(expected)

    # Tprep 5 vs 10 at Omega=1e-3: the bound scales as 1/Tprep.
    assert rows[(1e-3, 5.0)]["alpha_hist_2sigma_limit"] == pytest.approx(
        2.0 * rows[(1e-3, 10.0)]["alpha_hist_2sigma_limit"]
    )


def test_status_uses_canonical_classifier():
    res = physical_run.simulate(seed=7319, n=10_000)

    assert res["status"] == classify_status(
        res["phase"]["residual"], res["phase"]["error"], 0.0
    )


def test_no_history_signal_is_injected():
    # H0 bookkeeping: the model block must keep flagging the run as a
    # pure null control.
    res = physical_run.simulate(seed=7319, n=1_000)

    assert res["model"]["artificial_history_signal"] is False
    assert res["physics_claim"] == "BLOCKED"