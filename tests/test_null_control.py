"""Null-control regression tests: core.analysis + physics.standard_model."""

import json
from pathlib import Path

import numpy as np
import pytest

from core import analysis as core_analysis
from core.statistics import combine_errors, odd, z_score
from physics.standard_model import (
    PhysicalParameters,
    odd_phase,
    standard_phase,
)

ROOT = Path(__file__).resolve().parents[1]


def test_example_null_json_is_null_compatible():
    data = json.loads((ROOT / "results" / "example_null.json").read_text())

    result = core_analysis.analyze(data)

    assert result["null_consistent_2sigma"] is True
    assert result["candidate_anomaly_5sigma"] is False
    assert abs(result["Z"]) < 2.0


def test_statistics_module_properties():
    assert odd(1.5, -0.5) == pytest.approx(1.0)
    assert z_score(3.0, 1.0) == pytest.approx(3.0)
    assert combine_errors(3.0, 4.0) == pytest.approx(5.0)
    # Zero uncertainty must not produce a fabricated significance.
    assert np.isnan(z_score(1.0, 0.0))


def test_standard_model_reversal_symmetry():
    params = PhysicalParameters(g=9.81, k_eff=1.6e7, T=2.0)

    plus = standard_phase(params, +1e-3)
    minus = standard_phase(params, -1e-3)

    # Gravity term is even in Omega; the rotation term flips sign, so
    # the odd part equals 2 * k_eff * Omega * T^2 exactly.
    expected_odd = 2.0 * params.k_eff * 1e-3 * params.T**2

    assert odd_phase(plus, minus) == pytest.approx(expected_odd)
    assert odd_phase(minus, plus) == pytest.approx(-expected_odd)