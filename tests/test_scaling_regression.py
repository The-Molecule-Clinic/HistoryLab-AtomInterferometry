"""Scaling-scan / Monte-Carlo regression tests for hdx001.py."""

import math
import random

import pytest

import hdx001
from core.statistics import odd as canonical_odd


def test_odd_matches_canonical_statistics():
    assert hdx001.odd(2.0, -1.0) == pytest.approx(canonical_odd(2.0, -1.0))


def test_run_condition_error_scales_with_n(monkeypatch):
    # Shrink N for a fast regression run; the estimator must still be
    # close to sigma / sqrt(N).
    monkeypatch.setattr(hdx001, "N", 20_000)
    monkeypatch.setattr(hdx001, "RNG", random.Random(7319))

    cond = hdx001.run_condition(1e-3, 10.0, +1, 2.0)

    expected_error = hdx001.SIGMA_PHASE / math.sqrt(20_000)
    assert cond["error"] == pytest.approx(expected_error, rel=0.25)
    assert cond["N"] == 20_000


def test_permutation_test_p_value_range():
    rng = random.Random(1)
    a = [rng.gauss(0.0, 1.0) for _ in range(200)]
    b = [rng.gauss(0.0, 1.0) for _ in range(200)]

    p_value, observed = hdx001.permutation_test(a, b, iterations=200)

    assert 0.0 < p_value <= 1.0
    assert isinstance(observed, float)


def test_standard_phase_null_control_semantics():
    # HDX-001 ships with HISTORY_COEFFICIENT = 0.0: the standard history
    # model is identically zero (pure null control, no artificial signal).
    # `sign` is reversal-arm bookkeeping only — with the zero coefficient
    # it cannot change the prediction for either arm.
    assert hdx001.HISTORY_COEFFICIENT == 0.0
    assert hdx001.standard_phase(1e-3, 10.0, +1, 2.0) == 0.0
    assert hdx001.standard_phase(1e-3, 10.0, -1, 2.0) == 0.0