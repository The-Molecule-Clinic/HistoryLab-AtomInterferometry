"""Regression tests for the canonical status machine (core/status.py).

Stage B (defect D3): one source of truth for the README decision table,
shared by historylab.py, core/analyze.py and dashboard/app.py. Pins all
six statuses, the inclusive Z = 5 boundary, the SYSTEMATICS_DOMINATE
rule (> 50% of sigma_total), and stdlib-only operation (no numpy).
"""

import subprocess
import sys
from pathlib import Path

import pytest

import historylab
from core.status import (
    CANDIDATE_ANOMALY,
    INTERESTING_BUT_NOT_SIGNIFICANT,
    INVALID_UNCERTAINTY,
    NULL_COMPATIBLE,
    NULL_CONTROL,
    STATUSES,
    SYSTEMATICS_DOMINATE,
    classify_status,
)

ROOT = Path(__file__).resolve().parents[1]


def test_all_six_statuses_are_exported():
    assert STATUSES == {
        NULL_CONTROL,
        INVALID_UNCERTAINTY,
        SYSTEMATICS_DOMINATE,
        NULL_COMPATIBLE,
        INTERESTING_BUT_NOT_SIGNIFICANT,
        CANDIDATE_ANOMALY,
    }
    assert len(STATUSES) == 6


def test_null_control():
    assert classify_status(0.0, 0.0, 0.0) == NULL_CONTROL


def test_invalid_uncertainty():
    assert classify_status(1e-7, 0.0, 0.0) == INVALID_UNCERTAINTY


def test_systematics_dominate_above_half_budget():
    # sigma_sys = 6e-7 > 0.5 * 1e-6 -> SYSTEMATICS_DOMINATE regardless of Z.
    assert classify_status(0.0, 1e-6, 6e-7) == SYSTEMATICS_DOMINATE


def test_systematics_below_half_budget_falls_through_to_z():
    # sigma_sys = 4e-7 <= 0.5 * 1e-6 -> Z-rule applies; residual 1e-7 => Z=0.1.
    assert classify_status(1e-7, 1e-6, 4e-7) == NULL_COMPATIBLE


def test_null_compatible_below_2_sigma():
    # Z = 1.9e-6 / 1e-6 = 1.9 < 2 -> NULL_COMPATIBLE.
    assert classify_status(1.9e-6, 1e-6, 0.0) == NULL_COMPATIBLE


def test_interesting_band_is_two_inclusive_five_exclusive():
    # README: 2 <= |Z| < 5 -> INTERESTING_BUT_NOT_SIGNIFICANT.
    assert classify_status(2e-6, 1e-6, 0.0) == INTERESTING_BUT_NOT_SIGNIFICANT
    assert (
        classify_status(4.999e-6, 1e-6, 0.0)
        == INTERESTING_BUT_NOT_SIGNIFICANT
    )


def test_candidate_anomaly_at_discovery_threshold_inclusive():
    # Boundary: |Z| exactly 5 is already CANDIDATE_ANOMALY (inclusive).
    assert classify_status(5e-6, 1e-6, 0.0) == CANDIDATE_ANOMALY
    assert classify_status(9e-6, 1e-6, 0.0) == CANDIDATE_ANOMALY


def test_nan_residual_is_invalid_not_anomaly():
    # NaN must not silently classify as CANDIDATE_ANOMALY (nan comparisons).
    assert classify_status(float("nan"), 1e-6, 0.0) == INVALID_UNCERTAINTY


def test_historylab_delegates_to_canonical_module():
    result = {
        "residual_phase": 4.9e-6,
        "sigma_total": 1e-6,
        "sigma_systematic": 0.0,
    }
    assert (
        historylab.scientific_status(result, {})
        == INTERESTING_BUT_NOT_SIGNIFICANT
    )


def test_core_analyze_uses_canonical_statuses():
    # The V6 pipeline must import the canonical classifier, not a private
    # threshold table. Checked statically to avoid running main().
    source = (ROOT / "core" / "analyze.py").read_text()
    assert "from core.status import classify_status" in source
    assert '"ANOMALY_CANDIDATE"' not in source


def test_status_module_is_stdlib_only():
    # core/status.py must import nothing beyond the stdlib (historylab.py,
    # a stdlib-only CLI, depends on it).
    code = (
        f"import sys; sys.path.insert(0, {str(ROOT)!r});"
        "import core.status;"
        "bad = sorted(m for m in sys.modules"
        " if m.split('.')[0] == 'numpy');"
        "print('NUMPY' if bad else 'STDLIB_ONLY')"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert out == "STDLIB_ONLY"


# ----------------------------------------------------------------------
# historylab.py integration: calculate() + scientific_status() delegation
# ----------------------------------------------------------------------

def _data(residual_phase, sigma_stat=1e-7, sigma_laser=0.0):
    """Synthetic measurement dict.

    phi_plus = r, phi_minus = -r with zero standard prediction gives
    measured_odd = r and residual = r exactly.
    """
    return {
        "experiment": "TEST-STATUS",
        "phi_plus": residual_phase,
        "phi_minus": -residual_phase,
        "standard_plus": 0.0,
        "standard_minus": 0.0,
        "sigma_stat": sigma_stat,
        "sigma_laser": sigma_laser,
        "sigma_magnetic": 0.0,
        "sigma_rotation": 0.0,
        "sigma_gradient": 0.0,
    }


def test_calculate_odd_and_z():
    result = historylab.calculate(_data(3e-7))

    assert result["measured_odd_phase"] == pytest.approx(3e-7)
    assert result["standard_odd_phase"] == pytest.approx(0.0)
    assert result["residual_phase"] == pytest.approx(3e-7)
    assert result["Z"] == pytest.approx(3.0)


def test_status_null_control():
    result = historylab.calculate(_data(0.0, sigma_stat=0.0))
    assert historylab.scientific_status(result, {}) == "NULL_CONTROL"


def test_status_invalid_uncertainty():
    result = historylab.calculate(_data(1e-7, sigma_stat=0.0))
    assert historylab.scientific_status(result, {}) == "INVALID_UNCERTAINTY"


def test_status_systematics_dominate():
    result = historylab.calculate(_data(1e-8, sigma_stat=1e-7, sigma_laser=1e-6))
    assert historylab.scientific_status(result, {}) == "SYSTEMATICS_DOMINATE"


def test_status_null_compatible_below_2sigma():
    result = historylab.calculate(_data(1e-7))  # Z = 1
    assert historylab.scientific_status(result, {}) == "NULL_COMPATIBLE"


def test_status_interesting_between_2_and_5_sigma():
    result = historylab.calculate(_data(4.9e-7))  # Z = 4.9
    assert (
        historylab.scientific_status(result, {})
        == "INTERESTING_BUT_NOT_SIGNIFICANT"
    )


def test_status_candidate_anomaly_at_discovery_threshold():
    # Boundary: Z exactly 5.0 is already CANDIDATE_ANOMALY (inclusive).
    result = historylab.calculate(_data(5e-7))
    assert historylab.scientific_status(result, {}) == "CANDIDATE_ANOMALY"


def test_analyze_file_example_null():
    path = ROOT / "results" / "example_null.json"
    output = historylab.analyze_file(str(path))

    assert output["status"] == "NULL_COMPATIBLE"
    assert output["new_physics_claim_allowed"] is False
    assert output["replication_required"] is False