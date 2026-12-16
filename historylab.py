#!/usr/bin/env python3

import json
import math
import os
import sys
import urllib.request
from datetime import datetime

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core.status import classify_status  # path bootstrap must precede

LAB = os.path.expanduser("~/HistoryLab")
RESULTS = os.path.join(LAB, "results")
REPORTS = os.path.join(LAB, "reports")

os.makedirs(RESULTS, exist_ok=True)
os.makedirs(REPORTS, exist_ok=True)

# NOTE: the odd/even decomposition, error combination and z-score used
# in calculate() mirror the canonical numpy module core/statistics.py.
# The scientific status machine lives in core/status.py (single source
# of truth, matching the README decision table). This CLI stays
# stdlib-only (no numpy dependency) by design; keep formulas in sync.


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def save_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def safe_float(x):
    return float(x)


def calculate(d):
    phi_plus = safe_float(d.get("phi_plus", 0))
    phi_minus = safe_float(d.get("phi_minus", 0))

    std_plus = safe_float(d.get("standard_plus", 0))
    std_minus = safe_float(d.get("standard_minus", 0))

    sigma_stat = abs(safe_float(d.get("sigma_stat", 0)))

    systematic_names = [
        "sigma_laser",
        "sigma_magnetic",
        "sigma_rotation",
        "sigma_gradient",
    ]

    systematic = [
        abs(safe_float(d.get(x, 0)))
        for x in systematic_names
    ]

    sigma_sys = math.sqrt(sum(x*x for x in systematic))
    sigma_total = math.sqrt(sigma_stat**2 + sigma_sys**2)

    measured_odd = (phi_plus - phi_minus) / 2
    standard_odd = (std_plus - std_minus) / 2

    residual = measured_odd - standard_odd

    if sigma_total > 0:
        z = residual / sigma_total
    else:
        z = 0.0 if residual == 0 else float("inf")

    return {
        "measured_odd_phase": measured_odd,
        "standard_odd_phase": standard_odd,
        "residual_phase": residual,
        "sigma_stat": sigma_stat,
        "sigma_systematic": sigma_sys,
        "sigma_total": sigma_total,
        "Z": z,
        "abs_Z": abs(z),
    }


def scientific_status(result, d):
    """Delegate to the canonical status machine (core/status.py)."""
    return classify_status(
        result["residual_phase"],
        result["sigma_total"],
        result["sigma_systematic"],
    )


def analyze_file(path):
    d = load_json(path)
    result = calculate(d)
    status = scientific_status(result, d)

    output = {
        "experiment": d.get("experiment", "UNKNOWN"),
        "timestamp": datetime.now().isoformat(),
        "input_file": path,
        "N": d.get("N"),
        "Omega": d.get("Omega"),
        "Tprep": d.get("Tprep"),
        "T_free": d.get("T_free"),
        "calculation": result,
        "status": status,
        "new_physics_claim_allowed": False,
        "replication_required": status == "CANDIDATE_ANOMALY",
    }

    return output


def print_result(r):
    c = r["calculation"]

    print()
    print("=" * 72)
    print("HISTORYLAB v1.0")
    print("=" * 72)

    print(f"Experiment:          {r['experiment']}")
    print(f"N:                   {r['N']}")
    print(f"Omega:               {r['Omega']}")
    print(f"Tprep:               {r['Tprep']}")
    print(f"T_free:              {r['T_free']}")

    print()
    print("MEASUREMENT")
    print("-" * 72)
    print(f"Measured odd phase:  {c['measured_odd_phase']:+.12e}")
    print(f"Standard odd phase:  {c['standard_odd_phase']:+.12e}")
    print(f"Residual phase:      {c['residual_phase']:+.12e}")

    print()
    print("UNCERTAINTY")
    print("-" * 72)
    print(f"Statistical:         {c['sigma_stat']:.6e}")
    print(f"Systematic:          {c['sigma_systematic']:.6e}")
    print(f"Total:               {c['sigma_total']:.6e}")

    print()
    print("SIGNIFICANCE")
    print("-" * 72)
    print(f"Z:                   {c['Z']:+.6f}")

    print()
    print("SCIENTIFIC STATUS")
    print("-" * 72)
    print(f"{r['status']}")

    print()
    if r["status"] == "NULL_CONTROL":
        print("Control dataset behaves exactly as expected.")
        print("This validates the analysis pipeline, not physical reality.")

    elif r["status"] == "NULL_COMPATIBLE":
        print("Residual is compatible with zero.")
        print("No evidence for history dependence.")

    elif r["status"] == "INTERESTING_BUT_NOT_SIGNIFICANT":
        print("A residual exists, but it is below discovery significance.")
        print("Do NOT interpret as new physics.")

    elif r["status"] == "SYSTEMATICS_DOMINATE":
        print("Systematic uncertainty is too large.")
        print("Improve systematic control before interpreting the residual.")

    elif r["status"] == "CANDIDATE_ANOMALY":
        print("Potential anomaly detected.")
        print("This is NOT a discovery.")
        print("Independent replication and systematic reversal are required.")

    print()
    print("NEW PHYSICS CLAIM:", "BLOCKED")
    print("=" * 72)


def newest_result():
    files = []

    for f in os.listdir(RESULTS):
        if f.endswith(".json") and not f.startswith("analysis_"):
            files.append(os.path.join(RESULTS, f))

    if not files:
        return None

    return max(files, key=os.path.getmtime)


def call_bambino(result):
    prompt = f"""
You are the scientific assistant inside HistoryLab.

The Python analysis is authoritative.
You MUST NOT alter numerical results or statistical thresholds.

Interpret this result:

{json.dumps(result, indent=2)}

Important rules:

1. A null-compatible result is not proof of a universal law.
2. A >5 sigma residual is only a candidate anomaly.
3. New physics must NEVER be declared from one dataset.
4. Systematic errors must be considered separately from statistics.
5. Artificial injection tests validate the analysis pipeline only.
6. A real claim requires independent replication.
7. Do not invent missing experimental information.

Return exactly:

STATUS
STATISTICAL INTERPRETATION
SYSTEMATIC RISKS
WHAT THIS RESULT ESTABLISHES
WHAT IT DOES NOT ESTABLISH
NEXT TEST
"""

    payload = {
        "model": "bambino:latest",
        "stream": False,
        "messages": [
            {
                "role": "system",
                "content": "You are a cautious scientific analysis assistant."
            },
            {
                "role": "user",
                "content": prompt
            }
        ]
    }

    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}
    )

    try:
        with urllib.request.urlopen(req, timeout=300) as response:
            data = json.loads(response.read().decode())

        return data["message"]["content"]

    except Exception as e:  # noqa: BLE001 - graceful degradation when Ollama is absent
        return f"Bambino unavailable: {e}"


def main():
    if len(sys.argv) > 1:
        path = os.path.abspath(sys.argv[1])
    else:
        path = newest_result()

    if not path:
        print("No experiment JSON files found in:")
        print(RESULTS)
        return

    result = analyze_file(path)

    out_name = "analysis_" + os.path.basename(path)
    out_path = os.path.join(RESULTS, out_name)

    save_json(out_path, result)

    print_result(result)

    print()
    print("=" * 72)
    print("BAMBINO")
    print("=" * 72)

    answer = call_bambino(result)
    print(answer)

    report_name = (
        "bambino_" +
        os.path.splitext(os.path.basename(path))[0] +
        ".txt"
    )

    report_path = os.path.join(REPORTS, report_name)

    with open(report_path, "w") as f:
        f.write(answer)

    print()
    print("Report saved:")
    print(report_path)


if __name__ == "__main__":
    main()
