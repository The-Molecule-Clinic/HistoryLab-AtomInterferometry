"""Canonical scientific status machine for HistoryLab (stdlib-only).

Single source of truth for the decision table documented in README.md:

| Condition                                   | Status                        |
|---------------------------------------------|-------------------------------|
| sigma_total == 0 and residual == 0          | NULL_CONTROL                  |
| sigma_total == 0, residual != 0             | INVALID_UNCERTAINTY           |
| non-finite Z (e.g. NaN)                     | INVALID_UNCERTAINTY           |
| sigma_sys > 50% of sigma_total              | SYSTEMATICS_DOMINATE          |
| |Z| < 2                                     | NULL_COMPATIBLE               |
| 2 <= |Z| < 5                                | INTERESTING_BUT_NOT_SIGNIFICANT |
| |Z| >= 5                                    | CANDIDATE_ANOMALY             |

This module deliberately has no numpy dependency so that stdlib-only
entry points (historylab.py, core/analyze.py, dashboard/app.py) can all
import the exact same classification logic.
"""

import math

DISCOVERY_Z = 5.0
INTERESTING_Z = 2.0
MAX_SYSTEMATIC_FRACTION = 0.5

NULL_CONTROL = "NULL_CONTROL"
INVALID_UNCERTAINTY = "INVALID_UNCERTAINTY"
SYSTEMATICS_DOMINATE = "SYSTEMATICS_DOMINATE"
NULL_COMPATIBLE = "NULL_COMPATIBLE"
INTERESTING_BUT_NOT_SIGNIFICANT = "INTERESTING_BUT_NOT_SIGNIFICANT"
CANDIDATE_ANOMALY = "CANDIDATE_ANOMALY"

#: Complete vocabulary of scientific statuses (README decision table).
STATUSES = frozenset({
    NULL_CONTROL,
    INVALID_UNCERTAINTY,
    SYSTEMATICS_DOMINATE,
    NULL_COMPATIBLE,
    INTERESTING_BUT_NOT_SIGNIFICANT,
    CANDIDATE_ANOMALY,
})


def classify_status(residual_phase, sigma_total, sigma_systematic):
    """Map a residual and its uncertainty budget to the canonical status.

    Parameters are in radians; all uncertainties must be >= 0 (callers
    combine per-source systematics into sigma_systematic beforehand).
    """
    if sigma_total == 0:
        if residual_phase == 0:
            return NULL_CONTROL
        return INVALID_UNCERTAINTY

    z = abs(residual_phase) / sigma_total
    if math.isnan(z):
        return INVALID_UNCERTAINTY

    if sigma_systematic > MAX_SYSTEMATIC_FRACTION * sigma_total:
        return SYSTEMATICS_DOMINATE

    if z < INTERESTING_Z:
        return NULL_COMPATIBLE

    if z < DISCOVERY_Z:
        return INTERESTING_BUT_NOT_SIGNIFICANT

    return CANDIDATE_ANOMALY