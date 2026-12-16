"""Stage E tests: unit coverage for core/analyze.py (V6 pipeline).

Covers the pure helpers (gaussian, synthetic_measurement, load_real_data)
and compute_result(), which was extracted from main() so that the V6
computation can be exercised without I/O or RNG side effects.

Artifact policy: results/HDX-PHYSICAL-V6.json is regenerated ONLY by an
explicit command (`python3 -m core.analyze`); tests never rewrite it —
numeric reconciliation lives in tests/test_artifact_reproducibility.py.
"""

import math
import random

import pytest

from core import analyze as v6
from core.physical_model import load_config, odd_sensitivity, standard_phase


def test_gaussian_delegates_to_rng():
    # The noise model is pinned to rng.gauss(0, sigma): reproducible
    # across runs for a fixed seed (Mersenne Twister + polar method).
    # Two identically-seeded streams: each call consumes one draw.
    rng = random.Random(7)
    ref = random.Random(7)
    assert v6.gaussian(rng, 3.0) == ref.gauss(0.0, 3.0)


def test_synthetic_measurement_is_standard_plus_noise():
    cfg = load_config()
    sigma = cfg["sigma_phase_rad"]
    omega = cfg["Omega_test_rad_s"]
    baseline = standard_phase(cfg, omega)

    # Sample the noise component directly (subtract the deterministic
    # standard phase first to avoid cancellation at |phi| ~ 4e7 rad).
    rng = random.Random(20260915)
    n = 20_000
    noise = [v6.synthetic_measurement(cfg, omega, rng) - baseline for _ in range(n)]

    mean = math.fsum(noise) / n
    var = math.fsum((x - mean) ** 2 for x in noise) / (n - 1)
    assert mean == pytest.approx(0.0, abs=6.0 * sigma / math.sqrt(n))
    assert math.sqrt(var) == pytest.approx(sigma, rel=0.05)


def test_load_real_data_absent_and_present(tmp_path, monkeypatch):
    # data/real_data.json is not part of the repository; the pipeline
    # must degrade to SIMULATION (None) rather than fail.
    monkeypatch.setattr(v6, "ROOT", tmp_path)
    assert v6.load_real_data() is None

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "real_data.json").write_text('{"phi_plus": 1.5, "phi_minus": -2.5}')
    assert v6.load_real_data() == {"phi_plus": 1.5, "phi_minus": -2.5}


def test_compute_result_is_pure_and_consistent():
    cfg = load_config()
    std = standard_phase(cfg, +cfg["Omega_test_rad_s"])
    phi_plus = std + 1.0e-6
    phi_minus = standard_phase(cfg, -cfg["Omega_test_rad_s"]) - 2.0e-6

    result = v6.compute_result(cfg, phi_plus, phi_minus, "TEST")

    # No side effects: a second call with the same inputs is identical.
    assert v6.compute_result(cfg, phi_plus, phi_minus, "TEST") == result

    expected_error = math.sqrt(2.0) * cfg["sigma_phase_rad"] / 2.0
    assert result["source"] == "TEST"
    assert result["measured_odd_phase"] == pytest.approx(0.5 * (phi_plus - phi_minus))
    assert result["error_phase"] == pytest.approx(expected_error)
    assert result["residual_phase"] == pytest.approx(
        result["measured_odd_phase"] - result["standard_odd_phase"]
    )
    assert result["Z"] == pytest.approx(result["residual_phase"] / expected_error)
    # Status delegates to the canonical machine (core/status.py).
    from core.status import STATUSES, classify_status

    assert result["status"] in STATUSES
    assert result["status"] == classify_status(
        result["residual_phase"], expected_error, 0.0
    )
    assert result["physics_claim"] == "BLOCKED"


def test_compute_result_rotation_blind_config():
    # v_perp_m_s = 0 makes the standard model rotation-blind: the odd
    # sensitivity and the standard odd phase are identically zero, so a
    # non-zero measured odd residual is pure noise (no reversal signal).
    cfg = dict(load_config())
    cfg["v_perp_m_s"] = 0.0

    assert odd_sensitivity(cfg) == 0.0
    result = v6.compute_result(cfg, 1.0e-9, -1.0e-9, "TEST")
    assert result["odd_sensitivity_rad_per_rad_s"] == 0.0
    assert result["standard_odd_phase"] == 0.0