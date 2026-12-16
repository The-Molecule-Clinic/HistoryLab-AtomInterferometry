import json
import math
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Package-qualified import; the sys.path bootstrap above keeps this file
# runnable both as a script (python3 core/analyze.py) and as a module
# (python3 -m core.analyze) from any working directory.
from core.physical_model import (
    load_config,
    odd_sensitivity,
    standard_phase,
    summarize,
)
from core.status import classify_status


def load_real_data():
    path = ROOT / "data" / "real_data.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)

def gaussian(rng, sigma):
    return rng.gauss(0.0, sigma)

def synthetic_measurement(cfg, omega, rng):
    return standard_phase(cfg, omega) + gaussian(rng, cfg["sigma_phase_rad"])

def compute_result(cfg, phi_plus, phi_minus, source):
    """Assemble the V6 result dict from two measured phases (pure).

    No I/O and no RNG: the caller supplies phi_plus / phi_minus (real or
    synthetic) plus a provenance label. Extracted from main() so tests
    can reproduce the committed results/HDX-PHYSICAL-V6.json artifact
    deterministically with the same seed. Arithmetic is bit-identical to
    the previous inline computation.
    """
    std = summarize(cfg)
    sens = odd_sensitivity(cfg)

    measured_odd = 0.5 * (phi_plus - phi_minus)
    standard_odd = std["standard_odd_phase"]
    residual = measured_odd - standard_odd

    # Independent phase uncertainties for + and -.
    error = math.sqrt(2.0) * cfg["sigma_phase_rad"] / 2.0
    z = residual / error if error else float("nan")

    return {
        "experiment": cfg["experiment"],
        "source": source,
        "N": cfg["N"],
        "Omega_test_rad_s": cfg["Omega_test_rad_s"],
        "Tprep_s": cfg["Tprep_s"],
        "T_free_s": cfg["T_free_s"],
        "v_perp_m_s": float(cfg.get("v_perp_m_s", 0.0)),
        "odd_sensitivity_rad_per_rad_s": sens,
        "phi_plus_measured": phi_plus,
        "phi_minus_measured": phi_minus,
        "phi_plus_standard": std["phi_plus_standard"],
        "phi_minus_standard": std["phi_minus_standard"],
        "measured_odd_phase": measured_odd,
        "standard_odd_phase": standard_odd,
        "residual_phase": residual,
        "error_phase": error,
        "Z": z,
        # Canonical status machine (core/status.py); sigma_systematic is 0
        # here because this pipeline's error budget is statistical-only.
        "status": classify_status(residual, error, 0.0),
        "physics_claim": "BLOCKED"
    }


def main():
    cfg = load_config()
    real = load_real_data()

    sens = odd_sensitivity(cfg)
    rng = random.Random(20260915)

    if sens == 0.0:
        # Rotation-blind configuration: the odd/even reversal test cannot
        # distinguish +/- Omega at all (standard_odd == 0 identically).
        print(
            "WARNING: v_perp_m_s is missing or zero — the standard model "
            "is rotation-blind; set a non-zero v_perp_m_s in "
            "config/experiment.json before running a reversal campaign."
        )

    if real:
        phi_plus = float(real["phi_plus"])
        phi_minus = float(real["phi_minus"])
        source = "REAL_DATA"
    else:
        phi_plus = synthetic_measurement(
            cfg, +cfg["Omega_test_rad_s"], rng
        )
        phi_minus = synthetic_measurement(
            cfg, -cfg["Omega_test_rad_s"], rng
        )
        source = "SIMULATION"

    result = compute_result(cfg, phi_plus, phi_minus, source)

    # Pure helpers re-derived for the human-readable report below;
    # values are identical to those inside compute_result().
    std = summarize(cfg)
    standard_odd = std["standard_odd_phase"]
    measured_odd = result["measured_odd_phase"]
    residual = result["residual_phase"]
    error = result["error_phase"]
    z = result["Z"]

    out = ROOT / "results" / "HDX-PHYSICAL-V6.json"
    with open(out, "w") as f:
        json.dump(result, f, indent=2)

    report = ROOT / "reports" / "HDX-PHYSICAL-V6.txt"

    text = f"""
======================================================================
HISTORYLAB V6 — PHYSICAL ATOM INTERFEROMETER
======================================================================

SOURCE
------
{source}

EXPERIMENT
----------
{cfg["experiment"]}

N              = {cfg["N"]}
Omega_test     = {cfg["Omega_test_rad_s"]:.9e} rad/s
Tprep          = {cfg["Tprep_s"]:.3f} s
T_free         = {cfg["T_free_s"]:.3f} s
sigma_phase    = {cfg["sigma_phase_rad"]:.3e} rad

----------------------------------------------------------------------
STANDARD PHYSICS
----------------------------------------------------------------------

keff                    = {std["keff"]:.12e} 1/m
phi(+Omega) standard    = {std["phi_plus_standard"]:.12e} rad
phi(-Omega) standard    = {std["phi_minus_standard"]:.12e} rad
standard odd phase     = {standard_odd:.12e} rad
odd sensitivity         = {sens:.12e} rad per (rad/s)

----------------------------------------------------------------------
MEASUREMENT
----------------------------------------------------------------------

phi(+Omega) measured    = {phi_plus:.12e} rad
phi(-Omega) measured    = {phi_minus:.12e} rad

measured odd phase      = {measured_odd:.12e} rad
residual phase          = {residual:.12e} rad
error                   = {error:.12e} rad
Z                       = {z:.6f}

----------------------------------------------------------------------
DECISION
----------------------------------------------------------------------

STATUS                  = {result["status"]}
PHYSICS CLAIM           = BLOCKED

Important:
A non-zero residual is NOT automatically new physics.
The V6 pipeline requires independent systematic-error analysis,
reversal tests, scaling tests and eventually real experimental data.

======================================================================
"""

    report.write_text(text)

    print(text)
    print(f"Saved JSON:   {out}")
    print(f"Saved report: {report}")

    # Optional local Bambino review.
    try:
        p = subprocess.run(
            ["ollama", "run", "bambino:latest"],
            input=text + "\nGive a concise scientific review. Do not claim new physics.",
            check=False,
            text=True,
            capture_output=True,
            timeout=300
        )
        review = ROOT / "reports" / "bambino_v6_review.txt"
        review.write_text(p.stdout)
        print(f"Saved Bambino review: {review}")
    except Exception as e:  # noqa: BLE001 - graceful degradation when Ollama is absent
        print(f"Bambino review skipped: {e}")

if __name__ == "__main__":
    main()
