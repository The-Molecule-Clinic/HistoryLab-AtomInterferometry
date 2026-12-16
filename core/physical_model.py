import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def load_config():
    with open(ROOT / "config" / "experiment.json") as f:
        return json.load(f)

def keff(cfg):
    return 4.0 * math.pi / cfg["lambda_laser_m"]

def standard_phase(cfg, omega, v_perp=None):
    """Leading-order light-pulse atom-interferometer phase.

        phi     = phi_gravity + phi_coriolis
        phi_g   = -k_eff * g * T^2
        phi_cor = 2 * k_eff * (Omega_earth + omega) * v_perp * T^2

    Dimensional check (both terms are radians):
        [k_eff] = 1/m, [g] = m/s^2, [T] = s    -> phi_g dimensionless
        [k_eff][Omega] = 1/(m s), [v_perp] = m/s, [T^2] = s^2
                                               -> phi_cor dimensionless

    v_perp is the controlled horizontal (transverse) velocity bias that
    makes the interferometer rotation-sensitive; it is read from the
    config key "v_perp_m_s" when not passed explicitly. The Coriolis
    term is linear and odd in the total rotation rate, so the odd /
    even decomposition against +/- Omega_test has a non-zero response:

        standard_odd = 2 * k_eff * Omega_test * v_perp * T^2

    With v_perp = 0 the rotation response vanishes identically and the
    reversal test would be blind to Omega_test; callers must therefore
    use a non-zero bias for any reversal campaign.
    """
    T = cfg["T_free_s"]
    g = cfg["g_m_s2"]
    Om = cfg["Omega_earth_rad_s"] + omega
    k = keff(cfg)

    if v_perp is None:
        v_perp = float(cfg.get("v_perp_m_s", 0.0))

    phi_g = k * (-g) * T * T
    phi_cor = 2.0 * k * Om * v_perp * T * T

    return phi_g + phi_cor


def odd_sensitivity(cfg):
    """d(standard_odd)/d(Omega_test) = 2 * k_eff * v_perp * T^2.

    Units: rad per (rad/s). Zero when v_perp = 0 (blind configuration).
    """
    return 2.0 * keff(cfg) * float(cfg.get("v_perp_m_s", 0.0)) * cfg["T_free_s"] ** 2

def standard_odd(cfg):
    p = standard_phase(cfg, +cfg["Omega_test_rad_s"])
    m = standard_phase(cfg, -cfg["Omega_test_rad_s"])
    return 0.5 * (p - m)

def summarize(cfg):
    p = standard_phase(cfg, +cfg["Omega_test_rad_s"])
    m = standard_phase(cfg, -cfg["Omega_test_rad_s"])
    odd = 0.5 * (p - m)
    even = 0.5 * (p + m)

    return {
        "phi_plus_standard": p,
        "phi_minus_standard": m,
        "standard_odd_phase": odd,
        "standard_even_phase": even,
        "keff": keff(cfg)
    }
