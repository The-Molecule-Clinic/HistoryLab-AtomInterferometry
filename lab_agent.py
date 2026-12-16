import json
import os
import subprocess
import urllib.request

LAB = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(LAB, "results")
REPORTS = os.path.join(LAB, "reports")

def ollama_available():
    try:
        r = subprocess.run(
            ["ollama", "list"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10
        )
        return r.returncode == 0
    except Exception:  # noqa: BLE001 - graceful degradation when Ollama is absent
        return False

def ask_bambino(prompt):
    payload = {
        "model": "bambino:latest",
        "stream": False,
        "messages": [
            {
                "role": "system",
                "content": """You are the local scientific assistant for HistoryLab.

You may interpret experimental results, identify statistical or
systematic concerns, summarize evidence, and recommend the next
pre-registered control.

You MUST NOT:
- invent experimental data;
- change statistical thresholds after seeing data;
- treat one anomalous result as discovery;
- introduce an artificial history signal into real-data analysis;
- claim new physics without reversal, systematic, and replication checks.

The null hypothesis is:
future dynamics is determined by the complete current physical state.

Distinguish clearly between:
1. statistical fluctuation,
2. known systematic effect,
3. unresolved anomaly,
4. evidence requiring independent replication.

Python calculations are authoritative; your role is interpretation."""
            },
            {"role": "user", "content": prompt}
        ]
    }

    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}
    )

    with urllib.request.urlopen(req, timeout=300) as response:
        result = json.loads(response.read().decode())

    return result["message"]["content"]

def latest_json():
    files = [
        os.path.join(RESULTS, f)
        for f in os.listdir(RESULTS)
        if f.endswith(".json")
    ]
    if not files:
        return None
    return max(files, key=os.path.getmtime)

def main():
    print("=" * 70)
    print("HISTORYLAB — LOCAL SCIENTIFIC AGENT")
    print("=" * 70)

    latest = latest_json()

    if latest is None:
        print("\nNo experimental result found yet.")
        print("Create a measurement JSON in:")
        print(RESULTS)
        return

    with open(latest) as f:
        data = json.load(f)

    print("\nLatest result:")
    print(json.dumps(data, indent=2))

    if not ollama_available():
        print("\nOllama is not available.")
        print("Start Ollama and make sure bambino:latest exists.")
        return

    prompt = f"""
Analyze the latest HistoryLab result.

Data:
{json.dumps(data, indent=2)}

Give a concise scientific assessment with exactly these sections:

STATUS
STATISTICAL INTERPRETATION
SYSTEMATIC CONCERNS
WHAT HAS BEEN ESTABLISHED
WHAT HAS NOT BEEN ESTABLISHED
NEXT PRE-REGISTERED TEST

Do not call it new physics unless the required controls and independent
replication have passed.
"""

    answer = ask_bambino(prompt)

    print("\n" + "=" * 70)
    print("BAMBINO ANALYSIS")
    print("=" * 70)
    print(answer)

    report = os.path.join(
        REPORTS,
        "bambino_latest_analysis.txt"
    )

    with open(report, "w") as f:
        f.write(answer)

    print("\nSaved:", report)

if __name__ == "__main__":
    main()
