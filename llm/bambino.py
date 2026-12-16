#!/usr/bin/env python3
"""Local Bambino scientific review of the HDX-PHYSICAL-001 result.

Reads results/HDX-PHYSICAL-001.json, asks the local Ollama model
(bambino:latest) for a cautious assessment, and saves it to
reports/HDX-PHYSICAL-001_bambino.txt. All work lives behind main() so
importing llm.bambino has no side effects; `python3 llm/bambino.py`
(as used by run_physical.sh / run_final.sh) behaves exactly as before.
"""

import json
import os
import subprocess
import sys

ROOT = os.path.expanduser("~/HistoryLab")
RESULT = os.path.join(ROOT, "results", "HDX-PHYSICAL-001.json")


def build_prompt(data):
    return f"""
You are the local scientific analysis assistant for HistoryLab.

Analyze ONLY the supplied computational result.
Do not invent experimental evidence.
Do not claim discovery of new physics.
Distinguish clearly between:
1. computational null test,
2. real experimental evidence,
3. systematic uncertainty.

Return a concise scientific assessment with:
- result,
- statistical interpretation,
- what is and is not established,
- recommended next experimental measurement.

DATA:
{json.dumps(data, indent=2)}
"""


def run_bambino(prompt):
    try:
        p = subprocess.run(
            ["ollama", "run", "bambino:latest", prompt],
            check=False,
            text=True,
            capture_output=True,
            timeout=600,
        )

        if p.returncode != 0:
            print("Ollama error:")
            print(p.stderr)
            sys.exit(p.returncode)

        report = p.stdout

    except Exception as e:  # noqa: BLE001 - graceful degradation when Ollama is absent
        report = f"Bambino unavailable: {e}"

    return report


def main():
    with open(RESULT) as f:
        data = json.load(f)

    report = run_bambino(build_prompt(data))

    out = os.path.join(
        ROOT,
        "reports",
        "HDX-PHYSICAL-001_bambino.txt"
    )

    with open(out, "w") as f:
        f.write(report)

    print()
    print("=" * 72)
    print("BAMBINO SCIENTIFIC REVIEW")
    print("=" * 72)
    print(report)
    print()
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
