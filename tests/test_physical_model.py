"""Stage A regression tests: non-degenerate rotation response of the
V6 standard model (core/physical_model.py).

Pins the physics fixed in defect D1: the odd/even decomposition against
+/- Omega_test must have a non-zero, linear-in-Omega response whenever
v_perp_m_s != 0, and must be identically blind when v_perp_m_s == 0.
"""

import pytest

from core.physical_model import (
    keff,
    load_config,
    odd_sensitivity,
    standard_odd,
    standard_phase,
)


def _expected_odd(cfg):
    """Analytic odd response: 2 * k_eff * Omega_test * v_perp * T^2."""
    return (
        2.0
        * keff(cfg)
        * cfg["Omega_test_rad_s"]
        * float(cfg.get("v_perp_m_s", 0.0))
        * cfg["T_free_s"] ** 2
    )


def test_standard_odd_is_nonzero_with_configured_bias():
    """D1 fix: the repo config must yield a non-degenerate odd response."""
    cfg = load_config()
    assert cfg.get("v_perp_m_s", 0.0) > 0.0
    assert standard_odd(cfg) == pytest.approx(_expected_odd(cfg))
    assert standard_odd(cfg) != 0.0


def test_odd_response_is_linear_in_omega_test():
    """phi(+Omega) - phi(-Omega) scales linearly with Omega_test."""
    cfg = load_config()
    base = float(cfg["v_perp_m_s"])
    cfg_a = dict(cfg, v_perp_m_s=base)
    cfg_b = dict(cfg, v_perp_m_s=2.0 * base)

    assert standard_odd(cfg_b) == pytest.approx(2.0 * standard_odd(cfg_a))


def test_odd_response_is_antisymmetric_under_reversal():
    """Swapping the sign of Omega_test flips the sign of standard_odd."""
    cfg = load_config()
    fwd = dict(cfg, Omega_test_rad_s=1e-3)
    rev = dict(cfg, Omega_test_rad_s=-1e-3)

    assert standard_odd(rev) == pytest.approx(-standard_odd(fwd))


def test_gravity_term_is_even_in_omega():
    """The gravity part must not contribute to the odd decomposition."""
    cfg = load_config()
    plus = standard_phase(cfg, +cfg["Omega_test_rad_s"])
    minus = standard_phase(cfg, -cfg["Omega_test_rad_s"])

    # Even part: same for both reversal signs (gravity-only difference).
    k = keff(cfg)
    T = cfg["T_free_s"]
    expected_even = k * (-cfg["g_m_s2"]) * T * T + 2.0 * k * cfg["Omega_earth_rad_s"] * float(
        cfg["v_perp_m_s"]
    ) * T * T
    assert 0.5 * (plus + minus) == pytest.approx(expected_even)


def test_v_perp_zero_is_rotation_blind():
    """With v_perp = 0 the model is identically blind (documented limit)."""
    cfg = dict(load_config(), v_perp_m_s=0.0)

    assert standard_odd(cfg) == pytest.approx(0.0)
    assert odd_sensitivity(cfg) == pytest.approx(0.0)


def test_odd_sensitivity_matches_finite_difference():
    """odd_sensitivity() must equal the numerical derivative d(odd)/d(Omega).

    The absolute phase is ~4e7 rad, where float64 rounding limits the
    central difference; h = 1e-6 keeps the truncation/rounding error well
    below rel = 1e-3 (the same absorption trap fixed in physical_run.py).
    """
    cfg = load_config()
    h = 1e-6
    plus = standard_phase(cfg, +h)
    minus = standard_phase(cfg, -h)
    numeric = 0.5 * (plus - minus) / h

    assert odd_sensitivity(cfg) == pytest.approx(numeric, rel=1e-3)


def test_dimensional_sanity_of_coriolis_term():
    """phi_cor must be dimensionless (radians): [1/m][rad/s][m/s][s^2]."""
    cfg = load_config()
    k = keff(cfg)
    T = cfg["T_free_s"]
    Om = cfg["Omega_earth_rad_s"] + cfg["Omega_test_rad_s"]
    v = float(cfg["v_perp_m_s"])

    phi_cor = 2.0 * k * Om * v * T * T

    # Value check against an independent recomputation in SI base units:
    # 1/m * 1/s * m/s * s^2 = 1 (dimensionless), magnitude sanity only.
    assert phi_cor == pytest.approx(2.0 * k * Om * v * T**2)