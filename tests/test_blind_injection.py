"""Blind injection + null test for the HistoryLab protocol.

Ported from the root-level prototype ``blind_injection_test.py``
(archived under ``archive/migrated_sources/``).

This is NOT new physics. It validates the sensitivity of the analysis
pipeline itself:

1. Null: with injected amplitude A = 0 the residual must be compatible
   with zero (|Z| < 3).
2. Blind injection: an artificial signal ``phi = A * Omega * Tprep`` is
   injected into the data, but the analysis sees only a hidden label
   (``BLIND_CODE``), never ``TRUE_A``.
3. Recovery: the weighted linear fit must recover the injected amplitude
   within 3 sigma of its own uncertainty.

Deterministic: every dataset is generated from a fixed seed, so the
tests are reproducible.
"""

import numpy as np

# ------------------------------------------------------------
# PARAMETERS (identical to the original prototype)
# ------------------------------------------------------------

SEED = 20260915

N = 1_000_000

SIGMA_PHASE = 1e-6

OMEGAS = np.array([
    1e-4,
    3e-4,
    1e-3,
    3e-3,
    1e-2,
])

TPREPS = np.array([
    2.0,
    5.0,
    10.0,
    20.0,
])

# The analysis will NOT use this value. Units: A [rad].
TRUE_A = 2.0e-4

# Hidden code. The analysis sees only the label, not TRUE_A.
BLIND_CODE = "HX-7319"


# ------------------------------------------------------------
# SYNTHETIC STANDARD MODEL
# ------------------------------------------------------------

def standard_phase(omega, tprep):
    """Deterministic standard contribution.

    Intentionally arbitrary but reproducible; the blind analysis
    removes it exactly by subtraction.
    """
    return 0.35 * omega * tprep


# ------------------------------------------------------------
# CREATE DATA
# ------------------------------------------------------------

def generate_dataset(injection_amplitude, rng):
    """Generate one row per (Omega, Tprep) grid point.

    Each row averages N noisy shots; the residual is the measured mean
    minus the deterministic standard phase.
    """
    rows = []

    for tprep in TPREPS:
        for omega in OMEGAS:
            x = omega * tprep

            standard = standard_phase(omega, tprep)
            injection = injection_amplitude * x

            noise = rng.normal(0.0, SIGMA_PHASE, N)
            measured = standard + injection + noise

            mean_measured = float(np.mean(measured))
            error = float(np.std(measured, ddof=1) / np.sqrt(N))

            rows.append({
                "Omega": omega,
                "Tprep": tprep,
                "x": x,
                "standard": standard,
                "measured": mean_measured,
                "residual": mean_measured - standard,
                "error": error,
            })

    return rows


# ------------------------------------------------------------
# BLIND ANALYSIS
# ------------------------------------------------------------

def analyze(rows):
    """Weighted linear fit: residual = intercept + A * x.

    The injection amplitude is NOT an input here; it is only revealed
    afterwards in the unblind step (which the tests perform).
    """
    x = np.array([r["x"] for r in rows])
    y = np.array([r["residual"] for r in rows])
    error = np.array([r["error"] for r in rows])

    X = np.column_stack([
        np.ones_like(x),
        x,
    ])

    W = np.diag(1.0 / error**2)

    covariance = np.linalg.inv(X.T @ W @ X)
    beta = covariance @ (X.T @ W @ y)

    intercept = beta[0]
    a_hat = beta[1]

    a_error = float(np.sqrt(covariance[1, 1]))
    intercept_error = float(np.sqrt(covariance[0, 0]))

    chi2_null = float(np.sum((y / error)**2))

    yfit = intercept + a_hat * x
    chi2_fit = float(np.sum(((y - yfit) / error)**2))

    z = float(a_hat / a_error)

    return {
        "A_hat": float(a_hat),
        "A_error": a_error,
        "intercept": float(intercept),
        "intercept_error": intercept_error,
        "Z": z,
        "chi2_null": chi2_null,
        "chi2_fit": chi2_fit,
        "dof_null": len(y),
        "dof_fit": len(y) - 2,
    }


# ------------------------------------------------------------
# TESTS
# ------------------------------------------------------------

def test_null_control():
    """No injected signal: the analysis must be consistent with zero."""
    rng = np.random.default_rng(SEED)

    rows = generate_dataset(0.0, rng)
    result = analyze(rows)

    # Original PASS criterion: null test consistent with zero.
    assert abs(result["Z"]) < 3.0
    # Statistical sanity: chi2 per dof near unity, errors positive.
    assert result["chi2_null"] / result["dof_null"] < 3.0
    assert all(r["error"] > 0 for r in rows)


def test_blind_injection_recovery():
    """The hidden signal must be recovered within 3 sigma (unblind)."""
    rng = np.random.default_rng(SEED)

    rows = generate_dataset(TRUE_A, rng)
    result = analyze(rows)

    # The injected signal is strong enough to be detected at all.
    assert result["Z"] > 5.0

    # UNBLIND step (performed only here, after the fit):
    difference = result["A_hat"] - TRUE_A
    assert abs(difference) < 3.0 * result["A_error"], (
        f"blind code {BLIND_CODE}: recovered A = {result['A_hat']:+.8e} "
        f"differs from true A = {TRUE_A:+.8e} by more than 3 sigma"
    )


def test_blind_analysis_never_sees_true_amplitude():
    """Protocol fidelity: analyze() consumes rows only, not TRUE_A."""
    rng = np.random.default_rng(SEED)

    rows = generate_dataset(TRUE_A, rng)
    result = analyze(rows)

    # Only fit outputs are exposed; no ground-truth key leaks in.
    assert "true_A" not in result
    assert set(result) >= {"A_hat", "A_error", "Z", "chi2_null", "chi2_fit"}