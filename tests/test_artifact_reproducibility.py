"""Stage E: reconciliation of the committed results/*.json artifacts.

Policy: artifacts in results/ are regenerated ONLY by an explicit command
(`python3 -m core.analyze`, `PYTHONPATH=. python3 analysis/physical_run.py`,
`python3 hdx001.py`). The tests below recompute with the same seeds and
compare IN MEMORY; they never rewrite the committed files.

- HDX-PHYSICAL-V6.json   : bit-exact reproduction from seed 20260915 via
                           core.analyze.compute_result().
- HDX-PHYSICAL-001.json  : exact reproduction from seed 7319 via
                           analysis.physical_run.simulate() (all fields
                           except the wall-clock `timestamp`).
- HDX-001.json           : structural + internal-consistency checks (its
                           main() is a ~40 s Monte-Carlo campaign; we pin
                           the schema and Z = residual / error relations
                           instead of redrawing it).
"""

import json
import random
from pathlib import Path

import pytest

import hdx001
from analysis import physical_run
from core import analyze as v6
from core.physical_model import load_config
from core.status import STATUSES

ROOT = Path(__file__).resolve().parents[1]


def _committed(name):
    with open(ROOT / "results" / name) as f:
        return json.load(f)


def test_v6_artifact_reproduces_from_seed():
    cfg = load_config()
    rng = random.Random(20260915)
    phi_plus = v6.synthetic_measurement(cfg, +cfg["Omega_test_rad_s"], rng)
    phi_minus = v6.synthetic_measurement(cfg, -cfg["Omega_test_rad_s"], rng)
    fresh = v6.compute_result(cfg, phi_plus, phi_minus, "SIMULATION")

    committed = _committed("HDX-PHYSICAL-V6.json")
    assert set(fresh) == set(committed)
    for key, value in committed.items():
        # Same seed + same op order => bit-exact equality (JSON floats
        # round-trip exactly through Python's repr).
        assert fresh[key] == value, key


def test_physical_001_artifact_reproduces_from_seed():
    fresh = physical_run.simulate()
    committed = _committed("HDX-PHYSICAL-001.json")
    fresh.pop("timestamp")
    committed.pop("timestamp")
    assert fresh == committed


def test_hdx001_artifact_internal_consistency():
    data = _committed("HDX-001.json")

    assert data["experiment"] == "HDX-001"
    assert data["artificial_history_signal"] is False
    assert data["new_physics_claim"] == "BLOCKED"
    assert data["scientific_status"] in STATUSES

    # Scaling grid matches the module constants of hdx001.py.
    n_rows = len(hdx001.TPREPS) * len(hdx001.OMEGAS)
    assert len(data["scaling"]) == n_rows

    for row in data["scaling"]:
        assert row["error"] > 0.0
        assert row["Z"] == pytest.approx(row["residual"] / row["error"])

    main_test = data["main_test"]
    assert main_test["error"] > 0.0
    assert main_test["Z"] == pytest.approx(main_test["residual"] / main_test["error"])