#!/usr/bin/env python3

import json
import math
import os
import random
import statistics
from datetime import datetime

LAB = os.path.expanduser("~/HistoryLab")
RESULTS = os.path.join(LAB, "results")
REPORTS = os.path.join(LAB, "reports")
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(REPORTS, exist_ok=True)

# ============================================================
# HDX-001
# History Dependence Experiment
#
# IMPORTANT:
# This is a computational protocol.
# It does NOT establish new physics.
# It tests whether the analysis can distinguish:
#   standard prediction vs residual history-dependent signal.
# ============================================================

N = 1_000_000
SIGMA_PHASE = 1.0e-6

# Null-control reference coefficient for the standard history model.
# HDX-001 is a computational NULL test: under H0 ("future dynamics is
# determined by the complete current physical state") the standard
# rotational history contribution is exactly zero, so the measured
# residual is pure Monte-Carlo noise. HISTORY_COEFFICIENT = 0.0 encodes
# "Artificial history signal = OFF" (printed in the report and stored as
# artificial_history_signal: false in results/HDX-001.json).
# Setting it non-zero would turn the protocol into an injection test and
# change the null semantics; any such campaign must be explicit, blind
# and pre-registered (see tests/test_blind_injection.py for the blind
# discipline used elsewhere in this repo).
HISTORY_COEFFICIENT = 0.0

OMEGAS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
TPREPS = [2.0, 5.0, 10.0, 20.0]

RNG = random.Random(7319)


def normal(mean, sigma):
    return RNG.gauss(mean, sigma)


def standard_phase(omega, tprep, sign, tfree):
    """Standard rotational history contribution (null-control reference).

    phi_std = HISTORY_COEFFICIENT * omega * tprep * sign * tfree

    This is deliberately an explicit reference model. The residual is
    measured AFTER subtracting this prediction. With the shipped null
    control (HISTORY_COEFFICIENT = 0.0) the prediction is identically
    0.0 for every input, so under H0 the residual is pure statistical
    noise — that is exactly what HDX-001 validates.

    `sign` (+1/-1) is reversal-arm bookkeeping: run_condition() records
    it in its return dict and the reversal test pairs the +Omega/-Omega
    arms. With the zero coefficient it cannot change the value; it is
    kept in the signature because it is part of the protocol API and
    documents which reversal arm a condition belongs to.
    """
    return HISTORY_COEFFICIENT * omega * tprep * sign * tfree


def run_condition(omega, tprep, sign, tfree):
    std = standard_phase(omega, tprep, sign, tfree)

    samples = [
        std + normal(0.0, SIGMA_PHASE)
        for _ in range(N)
    ]

    mean = statistics.fmean(samples)
    error = statistics.stdev(samples) / math.sqrt(N)

    return {
        "omega": omega,
        "Tprep": tprep,
        "sign": sign,
        "T_free": tfree,
        "N": N,
        "standard_phase": std,
        "measured_phase": mean,
        "error": error
    }


# Mirrors core/statistics.py::odd (the canonical numpy statistics
# module); this Monte-Carlo protocol stays stdlib-only by design —
# keep the formula in sync.
def odd(plus, minus):
    return (plus - minus) / 2.0


def permutation_test(a, b, iterations=5000):
    observed = statistics.fmean(a) - statistics.fmean(b)

    pooled = list(a) + list(b)
    n_a = len(a)

    count = 0

    for _ in range(iterations):
        RNG.shuffle(pooled)

        da = statistics.fmean(pooled[:n_a])
        db = statistics.fmean(pooled[n_a:])

        if abs(da - db) >= abs(observed):
            count += 1

    return (count + 1) / (iterations + 1), observed


def main():
    print("=" * 76)
    print("HISTORYLAB — HDX-001")
    print("=" * 76)

    print("N =", N)
    print("sigma_phase =", SIGMA_PHASE)
    print("Artificial history signal = OFF")
    print()

    # --------------------------------------------------------
    # 1. Main reversal experiment
    # --------------------------------------------------------

    plus = run_condition(1e-3, 10.0, +1, 2.0)
    minus = run_condition(1e-3, 10.0, -1, 2.0)

    measured_odd = odd(
        plus["measured_phase"],
        minus["measured_phase"]
    )

    standard_odd = odd(
        plus["standard_phase"],
        minus["standard_phase"]
    )

    residual = measured_odd - standard_odd

    sigma = math.sqrt(
        plus["error"]**2 +
        minus["error"]**2
    ) / 2.0

    z = residual / sigma if sigma else 0.0

    print("1. REVERSAL TEST")
    print("-" * 76)
    print(f"phi(+Omega) = {plus['measured_phase']:+.12e}")
    print(f"phi(-Omega) = {minus['measured_phase']:+.12e}")
    print(f"standard odd = {standard_odd:+.12e}")
    print(f"residual = {residual:+.12e}")
    print(f"error = {sigma:.12e}")
    print(f"Z = {z:+.6f}")

    # --------------------------------------------------------
    # 2. Scaling scan
    # --------------------------------------------------------

    scaling = []

    print()
    print("2. OMEGA / Tprep SCALING")
    print("-" * 76)

    for tprep in TPREPS:
        for omega in OMEGAS:

            p = run_condition(omega, tprep, +1, 2.0)
            m = run_condition(omega, tprep, -1, 2.0)

            measured = odd(
                p["measured_phase"],
                m["measured_phase"]
            )

            standard = odd(
                p["standard_phase"],
                m["standard_phase"]
            )

            r = measured - standard

            e = math.sqrt(
                p["error"]**2 +
                m["error"]**2
            ) / 2.0

            zz = r / e if e else 0.0

            row = {
                "Omega": omega,
                "Tprep": tprep,
                "Omega_Tprep": omega*tprep,
                "residual": r,
                "error": e,
                "Z": zz
            }

            scaling.append(row)

            print(
                f"{omega:.1e}  "
                f"{tprep:5.1f}  "
                f"{omega*tprep:.3e}  "
                f"{r:+.6e}  "
                f"{e:.6e}  "
                f"{zz:+.3f}"
            )

    # --------------------------------------------------------
    # 3. Permutation validation
    # --------------------------------------------------------

    print()
    print("3. PERMUTATION TEST")
    print("-" * 76)

    # smaller sample here because permutation is intentionally
    # a validation test rather than the production estimator
    n_perm = 5000

    a = [
        normal(0, SIGMA_PHASE)
        for _ in range(n_perm)
    ]

    b = [
        normal(0, SIGMA_PHASE)
        for _ in range(n_perm)
    ]

    p_value, observed = permutation_test(a, b, 2000)

    print(f"Observed difference = {observed:+.12e}")
    print(f"Permutation p-value = {p_value:.6f}")

    # --------------------------------------------------------
    # 4. Null interpretation
    # --------------------------------------------------------

    if abs(z) < 2:
        status = "NULL_COMPATIBLE"
    elif abs(z) < 5:
        status = "INTERESTING_BUT_NOT_SIGNIFICANT"
    else:
        status = "CANDIDATE_ANOMALY"

    # No matter what happens:
    # one computational run can NEVER declare new physics.
    claim = "BLOCKED"

    result = {
        "experiment": "HDX-001",
        "timestamp": datetime.now().isoformat(),
        "N": N,
        "sigma_phase": SIGMA_PHASE,
        "artificial_history_signal": False,

        "main_test": {
            "Omega": 1e-3,
            "Tprep": 10.0,
            "T_free": 2.0,
            "measured_odd": measured_odd,
            "standard_odd": standard_odd,
            "residual": residual,
            "error": sigma,
            "Z": z
        },

        "permutation": {
            "observed_difference": observed,
            "p_value": p_value
        },

        "scaling": scaling,

        "scientific_status": status,

        "new_physics_claim": claim,

        "interpretation": {
            "null_test": abs(z) < 2,
            "replication_required": abs(z) >= 2,
            "independent_replication_required": True
        }
    }

    path = os.path.join(
        RESULTS,
        "HDX-001.json"
    )

    with open(path, "w") as f:
        json.dump(result, f, indent=2)

    # --------------------------------------------------------
    # 5. Final report
    # --------------------------------------------------------

    report = os.path.join(
        REPORTS,
        "HDX-001_report.txt"
    )

    with open(report, "w") as f:

        f.write("HISTORYLAB — HDX-001\n")
        f.write("=" * 76 + "\n\n")

        f.write("PURPOSE\n")
        f.write(
            "Test whether a residual remains after subtraction of the "
            "complete standard reference model.\n\n"
        )

        f.write("MAIN RESULT\n")
        f.write(
            f"Residual = {residual:+.12e} rad\n"
            f"Error    = {sigma:.12e} rad\n"
            f"Z        = {z:+.6f}\n\n"
        )

        f.write(f"STATUS = {status}\n\n")

        f.write(
            "IMPORTANT:\n"
            "This computational experiment does not establish new physics.\n"
            "A candidate anomaly requires systematic reversal, blind analysis,\n"
            "scaling consistency and independent replication.\n\n"
        )

        f.write(
            f"Permutation p-value = {p_value:.6f}\n"
        )

    print()
    print("=" * 76)
    print("FINAL HDX-001 STATUS")
    print("=" * 76)
    print("Residual =", f"{residual:+.12e}", "rad")
    print("Error    =", f"{sigma:.12e}", "rad")
    print("Z        =", f"{z:+.6f}")
    print("Status   =", status)
    print("Physics claim =", claim)
    print()
    print("Saved:")
    print(path)
    print(report)
    print("=" * 76)


if __name__ == "__main__":
    main()
