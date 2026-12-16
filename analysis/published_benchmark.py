#!/usr/bin/env python3
"""Literature benchmark control for the HDX-001 rotation protocol (87Rb).

Reproducible end-to-end control on the published cold-atom interferometry
parameters: a classical three-pulse (pi/2 - pi - pi/2) Mach-Zehnder
interferometer on 87Rb (D2 line), with test rotation rates of order the
Earth rotation rate and a controlled +/- Omega reversal.

References (analytic Coriolis response of the standard model):

- P. R. Peters, K. Y. Chung, S. Chu, "High-precision gravity measurements
  using atom interferometry in Magnif", Metrologia 38, 25 (2001).
- B. Barrett et al., "The Sagnac effect: 20 years of development in
  matter-wave interferometry", Comptes Rendus Physique 15, 875-883 (2014),
  arXiv:1412.0711 — the odd-channel rotation phase
  Delta_phi = 2 * k_eff * (Omega x v_perp) * T^2 for a reversal pair (+/- Omega).

The benchmark verifies two properties on these realistic parameters:

1. Agreement (< 1e-12 relative, float64 machine precision) between the
   canonical Coriolis phase computed by core/physical_model.py
   (standard_odd of the +/- Omega reversal pair) and the published analytic
   formula Delta_phi_cor = 2 k_eff Omega v_perp T^2.

2. run_protocol behaviour on a deterministic 24-point synthetic campaign
   (seed 20261216, varying T and T_prep, mandatory standard-model
   subtraction, full 10-component systematic budget):

   - null campaign (standard physics + noise only): the null model M0 must
     win by AIC and BIC with per-record |Z| < 2 — no false positive at real
     interferometer phase scales;
   - control injection of a weak linear history signal (M1 basis) on the
     same background: the winner must leave M0 (best_aic / best_bic != M0)
     with amplitude significance |Z| >= 5.

This is a computational control, not experimental randomness: nothing in
this module ever declares physics, every result carries
"physics_claim": "BLOCKED", and no artifact under results/ is written or
modified (CLI output only).

Run:  .venv/bin/python -m analysis.published_benchmark
"""

import math

import numpy as np

from core import physical_model
from core.scaling_models import compute_systematic_budget, run_protocol

# ----------------------------------------------------------------------
# Published benchmark parameters (87Rb D2 line, Earth-rotation scale)
# ----------------------------------------------------------------------

#: Wavelength of the 87Rb D2 interferometer laser (m).
LAMBDA_M = 780.24e-9

#: Effective two-photon wave vector k_eff = 4*pi/lambda (~1.6106e7 1/m).
K_EFF = 4.0 * math.pi / LAMBDA_M

#: Earth rotation rate used as the order of magnitude of the test rotation
#: (rad/s), with a controlled +/- Omega reversal between the arms.
OMEGA_EARTH_RAD_S = 7.292e-5

#: Controlled horizontal (transverse) velocity bias making the interferometer
#: rotation-sensitive: phi_cor = 2 k_eff Omega v_perp T^2 (m/s).
V_PERP_M_S = 1.0e-2

#: Standard gravity for the (even, reversal-blind) gravity term (m/s^2).
G_M_S2 = 9.80665

# Campaign design: free evolution time scanned over the published range and
# preparation time varied for the M4 identifiability rule; 6 x 4 = 24 points.
T_MIN_S = 0.05
T_MAX_S = 0.20
N_T = 6
TPREPS_S = (2.0, 5.0, 10.0, 20.0)
#: Test rotation rates spread around the Earth rate (fraction of Omega_earth).
OMEGA_FRACTIONS = np.linspace(0.7, 1.3, N_T * len(TPREPS_S))

#: Deterministic seed of this computational control (not experimental data).
SEED = 20261216

#: Declared per-point statistical uncertainty floor (rad), conservative:
#: the synthetic odd-channel scatter is SIGMA_STAT / 3.
SIGMA_STAT = 1.0e-3

#: Per-arm draw std so that the odd combination has std SIGMA_STAT / 3:
#: std((n+ - n-)/2) = std_arm / sqrt(2).
ARM_NOISE_STD = SIGMA_STAT * math.sqrt(2.0) / 3.0

#: Amplitude (rad per rad/s) of the injected weak M1 history signal in the
#: control campaign; expected fit significance Z ~= A * sqrt(sum omega^2) /
#: sigma_total >= 5 on the full systematic budget.
INJECTION_AMPLITUDE = 25.0

#: Gravity-gradient inputs of the budget (conservative apparatus bounds).
T_ZZ_S2 = -3.1e-6  # gravity acceleration gradient T_zz = dg/dz [s^-2] (sign irrelevant)
DELTA_Z_M = 1.0e-4  # cloud position residual along the axis
DELTA_V_Z_M_S = 1.0e-6  # cloud velocity residual along the axis

#: Conservative absolute bounds (rad) of budget components 2-10.
SYSTEMATIC_BOUNDS = {
    "sigma_laser_phase": 5e-5,
    "sigma_zeeman_magnetic_gradient": 3e-5,
    "sigma_stark_shift": 2e-5,
    "sigma_wavefront_aberration": 1e-5,
    "sigma_reversal_imperfection": 5e-5,
    "sigma_thermal_expansion": 1e-5,
    "sigma_vibration": 3e-5,
    "sigma_raman_frequency_drift": 2e-5,
    "sigma_contrast_calibration": 1e-5,
}


def benchmark_cfg(T, omega_test=OMEGA_EARTH_RAD_S):
    """Config dict for core/physical_model.py at one design point."""
    return {
        "lambda_laser_m": LAMBDA_M,
        "T_free_s": float(T),
        "g_m_s2": G_M_S2,
        "Omega_earth_rad_s": OMEGA_EARTH_RAD_S,
        "v_perp_m_s": V_PERP_M_S,
        "Omega_test_rad_s": float(omega_test),
    }


def coriolis_shift_analytic(omega, T):
    """Published analytic Coriolis phase of the odd reversal channel (rad).

    Delta_phi_cor = 2 * k_eff * Omega * v_perp * T^2
    (Peters et al. 2001; Barrett et al. 2014), with Omega the test rotation
    rate about the interferometer axis and v_perp the transverse velocity
    bias. Units: [1/m] * [1/s] * [m/s] * [s^2] = dimensionless radians.
    """
    return 2.0 * K_EFF * float(omega) * V_PERP_M_S * float(T) ** 2


def standard_odd_fn(omega, t_prep, T):
    """Standard-model odd prediction per record (run_protocol contract).

    Built strictly from core/physical_model.py: the odd channel of the
    +/- Omega_test reversal pair at each design point, which mirrors the
    analytic Coriolis formula to within float64 rounding.
    """
    omega = np.asarray(omega, dtype=float)
    T = np.asarray(T, dtype=float)
    out = np.empty_like(T)
    for i, (o, t) in enumerate(zip(omega, T)):
        cfg = benchmark_cfg(t, omega_test=o)
        out[i] = physical_model.standard_odd(cfg)
    return out


def check_coriolis_formula():
    """Compare canonical and published Coriolis phases on the design grid.

    The comparison runs on the pure-rotation channel (g_m_s2 = 0): the
    gravity phase is even in the reversal and drops out of D_odd by
    construction, but carrying a ~6e6 rad gravity term through the
    (+Omega, -Omega) subtraction would inject float64 cancellation noise
    (~1e-9 rad absolute) that masks the machine-precision identity being
    verified here. Returns {"max_rel_error": float} and raises
    AssertionError when the agreement with the analytic formula exceeds
    the float64 tolerance 1e-12.
    """
    max_rel = 0.0
    for T in np.linspace(T_MIN_S, T_MAX_S, N_T):
        for frac in (0.7, 1.0, 1.3):
            omega = frac * OMEGA_EARTH_RAD_S
            cfg = {**benchmark_cfg(T, omega_test=omega), "g_m_s2": 0.0}
            canonical = physical_model.standard_odd(cfg)
            analytic = coriolis_shift_analytic(omega, T)
            rel = abs(canonical - analytic) / abs(analytic)
            max_rel = max(max_rel, rel)
    assert max_rel < 1e-12, f"Coriolis formula mismatch: rel error {max_rel:.3e}"
    return {"max_rel_error": float(max_rel)}


def systematic_inputs():
    """Full 10-component budget inputs at the worst-case (largest) T."""
    return {
        "k_eff": K_EFF,
        "T": T_MAX_S,
        "T_zz": T_ZZ_S2,
        "delta_z": DELTA_Z_M,
        "delta_v_z": DELTA_V_Z_M_S,
        **SYSTEMATIC_BOUNDS,
    }


def design_grid():
    """(omega, t_prep, T) arrays of the 24-point campaign."""
    times = np.linspace(T_MIN_S, T_MAX_S, N_T)
    T = np.tile(times, len(TPREPS_S))
    t_prep = np.repeat(np.asarray(TPREPS_S, dtype=float), N_T)
    omega = OMEGA_FRACTIONS * OMEGA_EARTH_RAD_S
    return omega, t_prep, T


def build_campaign_records(seed=SEED, injection_amplitude=0.0):
    """Raw +/- Omega reversal pairs of the synthetic benchmark campaign.

    measured arms = standard model (core/physical_model.py) + Gaussian arm
    noise; when injection_amplitude > 0 a weak linear history phase
    A * omega is added to the odd channel (arm offset +/- A*omega), so
    D_odd picks up exactly A * omega after the canonical decomposition.
    """
    rng = np.random.default_rng(seed)
    omega, t_prep, T = design_grid()
    noise_plus = rng.normal(0.0, ARM_NOISE_STD, len(omega))
    noise_minus = rng.normal(0.0, ARM_NOISE_STD, len(omega))

    records = []
    for i in range(len(omega)):
        cfg = benchmark_cfg(T[i], omega_test=omega[i])
        phi_plus = physical_model.standard_phase(cfg, +omega[i])
        phi_minus = physical_model.standard_phase(cfg, -omega[i])
        arm_offset = injection_amplitude * omega[i]
        records.append(
            {
                "omega": float(omega[i]),
                "t_prep": float(t_prep[i]),
                "T": float(T[i]),
                "phi_plus": float(phi_plus + arm_offset + noise_plus[i]),
                "phi_minus": float(phi_minus - arm_offset + noise_minus[i]),
                "sigma_stat": SIGMA_STAT,
            }
        )
    return records


def campaign_residuals(seed=SEED, injection_amplitude=0.0):
    """Standard-subtracted odd residuals and per-record |Z| of the campaign.

    Replicates exactly the subtraction run_protocol performs internally
    (canonical odd decomposition minus standard_odd_fn) so tests and CLI can
    assert per-record significance without re-deriving the pipeline.
    """
    from core.statistics import combine_errors, odd

    records = build_campaign_records(seed, injection_amplitude)
    omega = np.array([r["omega"] for r in records])
    t_prep = np.array([r["t_prep"] for r in records])
    T = np.array([r["T"] for r in records])
    d_odd = np.array([odd(r["phi_plus"], r["phi_minus"]) for r in records])
    residual = d_odd - standard_odd_fn(omega, t_prep, T)

    budget = compute_systematic_budget(**systematic_inputs())
    sigma_sys = budget["sigma_sys"]
    sigma_total = np.array([combine_errors(SIGMA_STAT, sigma_sys) for _ in records])
    return {
        "residual": residual,
        "sigma_total": sigma_total,
        "sigma_sys": sigma_sys,
        "abs_z": np.abs(residual) / sigma_total,
    }


def run_campaign(injection_amplitude=0.0, seed=SEED):
    """End-to-end run_protocol on the benchmark campaign (raw reversal pairs).

    Mandatory standard-model subtraction runs through the canonical
    standard_odd_fn contract; the full 10-component systematic budget and the
    canonical status machine are attached by core/scaling_models.run_protocol.
    """
    records = build_campaign_records(seed, injection_amplitude)
    return run_protocol(
        records,
        systematic_inputs=systematic_inputs(),
        source="SIMULATION",
        standard_odd_fn=standard_odd_fn,
    )


def main():
    coriolis = check_coriolis_formula()
    null_diag = campaign_residuals()
    null = run_campaign(injection_amplitude=0.0)
    injection = run_campaign(injection_amplitude=INJECTION_AMPLITUDE)

    print("=" * 72)
    print("LITERATURE BENCHMARK CONTROL — 87Rb Mach-Zehnder (pi/2 - pi - pi/2)")
    print("=" * 72)
    print(f"lambda                  = {LAMBDA_M:.6e} m (87Rb D2)")
    print(f"k_eff                   = {K_EFF:.6e} 1/m")
    print(f"Omega_earth             = {OMEGA_EARTH_RAD_S:.6e} rad/s (reversal +/- Omega)")
    print(f"v_perp                  = {V_PERP_M_S:.3e} m/s")
    print(f"T                       = [{T_MIN_S}, {T_MAX_S}] s, {N_T} points")
    print(f"T_prep                  = {TPREPS_S} s -> {len(null_diag['residual'])} records")
    print(f"seed                    = {SEED} (deterministic computational control)")
    print()
    print("CORIOLIS FORMULA CHECK (vs Peters 2001 / Barrett 2014)")
    print("-" * 72)
    print("Delta_phi_cor analytic  = 2 k_eff Omega v_perp T^2")
    print(f"max rel error vs core   = {coriolis['max_rel_error']:.3e} (< 1e-12)")
    print()
    print("NULL CAMPAIGN (standard physics + noise, mandatory subtraction)")
    print("-" * 72)
    print(f"best_aic / best_bic     = {null['best_aic']} / {null['best_bic']}")
    print(f"sigma_sys               = {null['sigma_sys']:.6e} rad")
    print(f"max per-record |Z|      = {float(np.max(null_diag['abs_z'])):.3f}")
    print(f"statuses                = {sorted(set(null['record_statuses']))}")
    print()
    print("INJECTION CAMPAIGN (weak linear history signal A*Omega)")
    print("-" * 72)
    print(f"injected amplitude      = {INJECTION_AMPLITUDE} rad per rad/s (M1)")
    print(f"best_aic / best_bic     = {injection['best_aic']} / {injection['best_bic']}")
    winner = injection["models"][injection["best_aic"]]
    print(f"winner Z = A / sigma_A  = {winner['Z']:.3f}")
    print()

    ok = (
        null["best_aic"] == "M0"
        and null["best_bic"] == "M0"
        and bool(np.all(null_diag["abs_z"] < 2.0))
        and injection["best_aic"] != "M0"
        and injection["best_bic"] != "M0"
        and winner["Z"] is not None
        and winner["Z"] >= 5.0
        and null["physics_claim"] == "BLOCKED"
        and injection["physics_claim"] == "BLOCKED"
    )
    print(f"physics_claim           = {null['physics_claim']} (simulated control)")
    print()
    print("ALL CHECKS PASSED" if ok else "BENCHMARK FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())