"""Numerical smoke check on published figure data, NOT HDX-001 validation.

The dimensionless contrast measurements exercise only the generic weighted-
least-squares routine. The arbitrary constant and index bases are numerical
controls, not scientific models; fitted coefficients are not physical estimates.
No physics model or anomaly classification is applied to the observations.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np

from core.scaling_models import _weighted_fit
from core.status import classify_status

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/external_zenodo_7187202/Fig3a.csv"
SHA256 = "bf525f36d5eb238314b3bf01257eb720a9dbacedc16a4e2871f0a868ce89bcc6"


def main() -> None:
    data = SOURCE.read_bytes()
    assert hashlib.sha256(data).hexdigest() == SHA256
    rows = list(csv.reader(data.decode("utf-8").splitlines()))
    assert rows[0] == ["Exp data"]
    assert rows[1][1:] == ["Contrast", "Contrast sigma"]
    measured = []
    for row in rows[2:]:
        if row[0] == "Fit":
            break
        assert len(row) == 3
        measured.append(tuple(Decimal(v) for v in row))
    assert len(measured) == 11
    assert all(t.is_finite() and y.is_finite() and s.is_finite()
               and s > 0 for t, y, s in measured)
    n = len(measured)
    d = np.array([float(row[1]) for row in measured])
    s = np.array([float(row[2]) for row in measured])
    checks = []
    with localcontext() as ctx:
        ctx.prec = 60
        for tag, basis in (
            ("constant", [Decimal(1)] * n),
            ("row_index_control", [Decimal(i + 1) for i in range(n)]),
        ):
            w = [1 / row[2] ** 2 for row in measured]
            bb = sum(b * b * wi for b, wi in zip(basis, w, strict=True))
            dy = sum(b * row[1] * wi for b, row, wi in
                     zip(basis, measured, w, strict=True))
            a = dy / bb
            chi = sum(((row[1] - a * b) / row[2]) ** 2
                      for row, b in zip(measured, basis, strict=True))
            sigma = (1 / bb).sqrt()
            actual = _weighted_fit(np.array(basis, dtype=float), d, s)
            reference = (float(a), float(chi), float(sigma))
            assert all(math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-12)
                       for x, y in zip(actual, reference, strict=True))
            # Information-criterion arithmetic is checked independently;
            # this does not invoke the domain-specific fit_model function.
            aic = actual[1] + 2
            bic = actual[1] + math.log(n)
            assert math.isclose(aic, float(chi + 2), rel_tol=1e-12)
            assert math.isclose(bic, float(chi + Decimal(n).ln()), rel_tol=1e-12)
            checks.append({"basis": tag, "wls_matches_decimal": True,
                           "aic_bic_arithmetic_matches_decimal": True})
    # These are synthetic unit controls, not classifications of Berkeley data.
    statuses = [(0, 1, 0, "NULL_COMPATIBLE"),
                (2, 1, 0, "INTERESTING_BUT_NOT_SIGNIFICANT"),
                (5, 1, 0, "CANDIDATE_ANOMALY"),
                (5, 1, 0.6, "SYSTEMATICS_DOMINATE"),
                (1, 0, 0, "INVALID_UNCERTAINTY")]
    assert all(classify_status(a, b, c) == expected
               for a, b, c, expected in statuses)
    print(json.dumps({
        "dataset_doi": "10.5281/zenodo.7187202",
        "file": SOURCE.name,
        "sha256": SHA256,
        "observations": n,
        "units": "dimensionless contrast",
        "checks": checks,
        "synthetic_status_controls": len(statuses),
        "experimental_status": "NOT_EVALUATED_INSUFFICIENT_HDX_INPUTS",
        "limitations": [
            "Published figure summaries, not independent raw measurements.",
            "Author fit excluded; no physical model fitted.",
            "AIC/BIC arithmetic only; domain-specific model selection not tested.",
            "No phase residual, reversal pairs, systematic budget, or HDX claim."
        ]
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
