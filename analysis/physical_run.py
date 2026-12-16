#!/usr/bin/env python3
"""HDX-PHYSICAL-001 null-control simulation (stdlib-only chain).

Computational control, not experimental randomness: measured = standard
model + statistical noise, NO history signal is injected. Deliverables:

1. Main reversal run at (Omega, T_free). Noise is applied in the
   odd/even subspace to avoid float64 absorption into ~6e8 rad phases.
2. Scaling scan over the (Omega, Tprep) grid. Under H0 the standard
   prediction is Tprep-independent by construction; the scan reports a
   2-sigma upper limit on any hypothetical history coupling alpha in
   phi_hist = alpha * Omega * Tprep — this is where Tprep genuinely
   enters the reported physics. Scan noise normalization was fixed in
   Stage C (defect D2): per-arm draws use sigma/sqrt(N), so
   Z = residual / error has unit variance under H0 (previously the
   draws used std=error, understating |Z| by sqrt(2)).
"""

import json
import math
import random
import sys
from datetime import UTC, datetime
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.status import classify_status  # stdlib-only canonical machine
from physics.standard_model import (
    PhysicalParameters,
    even_phase,
    odd_phase,
    standard_phase,
)

# Script-relative root: identical to ~/HistoryLab for the canonical
# checkout, but portable if the repository is moved.
ROOT = _ROOT

# Experimental knobs (module level; simulate() accepts explicit overrides).
PARAMS = PhysicalParameters(
    g=9.81,
    k_eff=1.6e7,
    T=2.0,
)

OMEGA = 1.0e-3
SIGMA = 1.0e-6
N = 1_000_000

# Deterministic seed: this is a computational control,
# not experimental randomness.
SEED = 7319

TPREPS = [2.0, 5.0, 10.0, 20.0]
OMEGAS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]

def odd_error(sigma, n):
    """1-sigma error of the odd combination of two independent arms.

    odd = (phi_plus - phi_minus)/2 with independent per-arm means of
    error sigma/sqrt(n) each gives sqrt(2)*sigma/sqrt(n)/2 = sigma/sqrt(2n).
    """
    return sigma / math.sqrt(2.0 * n)


def simulate(seed=SEED, params=PARAMS, omega=OMEGA, sigma=SIGMA, n=N,
             tpreps=TPREPS, omegas=OMEGAS):
    """Run the null-control simulation; return the result dict.

    Deterministic given `seed` (the "timestamp" field excepted) with no
    I/O side effects: measured = standard model + statistical noise,
    NO history signal is injected (H0).
    """
    rng = random.Random(seed)

    phi_plus_standard = standard_phase(params, +omega)
    phi_minus_standard = standard_phase(params, -omega)

    standard_odd = odd_phase(phi_plus_standard, phi_minus_standard)
    standard_even = even_phase(phi_plus_standard, phi_minus_standard)

    # FLOAT64 ABSORPTION BUG FIX (unchanged from the original script):
    # The absolute phase is ~6.3e8 rad, where the float64 ulp is ~1.2e-7 rad.
    # Noise of sigma/sqrt(n) ~ 1e-9 rad added to the ABSOLUTE phase is
    # absorbed entirely by rounding (phi_measured == phi_standard bitwise),
    # which degenerates the null test: Z = 0 arithmetically, not
    # statistically. The noise is therefore applied in the odd/even
    # subspace, where the large standard contribution cancels exactly and
    # the residual keeps full precision.
    noise_plus = rng.gauss(0.0, sigma / math.sqrt(n))
    noise_minus = rng.gauss(0.0, sigma / math.sqrt(n))

    measured_odd = standard_odd + (noise_plus - noise_minus) / 2.0
    measured_even = standard_even + (noise_plus + noise_minus) / 2.0

    # Reporting-only absolute phases (these may still round onto the
    # standard values; the residual above is computed exactly).
    phi_plus_measured = phi_plus_standard + noise_plus
    phi_minus_measured = phi_minus_standard + noise_minus

    residual = measured_odd - standard_odd
    error = odd_error(sigma, n)
    z = residual / error if error else float("nan")

    # Scaling scan over (Tprep, Omega). Under H0 the standard dynamics
    # are Tprep-independent, so the expected residual is zero in every
    # cell; each cell also reports a 2-sigma upper limit on a
    # hypothetical history coupling alpha in phi_hist = alpha*Omega*Tprep.
    # That limit is the channel through which Tprep genuinely enters the
    # reported physics (D2 fix: the Tprep axis used to be decoration).
    scan = []

    for tprep in tpreps:
        for om in omegas:
            p_plus = standard_phase(params, +om)
            p_minus = standard_phase(params, -om)

            expected = odd_phase(p_plus, p_minus)

            # D2 normalization fix: each arm is drawn with std
            # sigma/sqrt(n), NOT with the odd-combination error. The old
            # code drew both arms with std=error, so (n1-n2)/2 had
            # std = error/sqrt(2) and Z = r/error came out with unit
            # variance understated by sqrt(2) (~0.71x).
            n1 = rng.gauss(0.0, sigma / math.sqrt(n))
            n2 = rng.gauss(0.0, sigma / math.sqrt(n))

            measured = expected + (n1 - n2) / 2.0

            r = measured - expected

            alpha_limit = (
                2.0 * error / (om * tprep) if om * tprep else float("inf")
            )

            scan.append({
                "Omega": om,
                "Tprep": tprep,
                "Omega_Tprep": om * tprep,
                "residual_rad": r,
                "error_rad": error,
                "Z": r / error if error else float("nan"),
                "alpha_hist_2sigma_limit": alpha_limit,
            })

    return {
        "experiment": "HDX-PHYSICAL-001",
        "timestamp": datetime.now(UTC).isoformat(),

        "model": {
            "type": "standard_physics_null_control",
            "artificial_history_signal": False,
        },

        "parameters": {
            "N": n,
            "sigma_phase": sigma,
            "Omega": omega,
            "T_free": params.T,
            "g": params.g,
            "k_eff": params.k_eff,
        },

        "phase": {
            "phi_plus_standard": phi_plus_standard,
            "phi_minus_standard": phi_minus_standard,
            "phi_plus_measured": phi_plus_measured,
            "phi_minus_measured": phi_minus_measured,
            "standard_odd": standard_odd,
            "standard_even": standard_even,
            "measured_odd": measured_odd,
            "measured_even": measured_even,
            "residual": residual,
            "error": error,
            "Z": z,
        },

        "scaling_scan": scan,

        # Canonical status machine (core/status.py); this pipeline has no
        # systematic-error budget, so sigma_systematic = 0.
        "status": classify_status(residual, error, 0.0),
        "physics_claim": "BLOCKED",
    }


def main():
    result = simulate()

    out = ROOT / "results" / "HDX-PHYSICAL-001.json"

    with open(out, "w") as f:
        json.dump(result, f, indent=2)

    phase = result["phase"]
    parameters = result["parameters"]

    print("=" * 72)
    print("HISTORYLAB PHYSICAL MODEL")
    print("=" * 72)
    print(f"N                         = {parameters['N']:,}")
    print(f"Omega                     = {parameters['Omega']:.6g} rad/s")
    print(f"T_free                    = {parameters['T_free']:.6g} s")
    print(f"k_eff                     = {parameters['k_eff']:.6g} 1/m")
    print()
    print("STANDARD MODEL")
    print("-" * 72)
    print(f"phi(+Omega)               = {phase['phi_plus_standard']:+.12e} rad")
    print(f"phi(-Omega)               = {phase['phi_minus_standard']:+.12e} rad")
    print(f"standard odd              = {phase['standard_odd']:+.12e} rad")
    print()
    print("MEASURED / SIMULATED NULL")
    print("-" * 72)
    print(f"measured odd              = {phase['measured_odd']:+.12e} rad")
    print(f"residual                  = {phase['residual']:+.12e} rad")
    print(f"error                     = {phase['error']:.12e} rad")
    print(f"Z                         = {phase['Z']:+.6f}")
    print()
    print("STATUS")
    print("-" * 72)
    print(result["status"])
    print("Physics claim             = BLOCKED")
    print()
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
