import numpy as np

# ============================================================
# BLIND INJECTION + NULL TEST
# ============================================================
#
# Цель:
#
# 1. Проверить null: при A = 0 остаток совместим с нулём.
#
# 2. Blind injection:
#    искусственный сигнал добавляется в данные,
#    но анализ получает только скрытый код.
#
# 3. Проверить, способен ли анализ восстановить:
#
#       residual = A * Omega * Tprep
#
# ВАЖНО:
# Это НЕ новая физика.
# Это проверка чувствительности самого метода.
# ============================================================

rng = np.random.default_rng(20260915)

# ------------------------------------------------------------
# PARAMETERS
# ------------------------------------------------------------

N = 1_000_000

sigma_phase = 1e-6

# Grid
OMEGAS = np.array([
    1e-4,
    3e-4,
    1e-3,
    3e-3,
    1e-2
])

TPREPS = np.array([
    2.0,
    5.0,
    10.0,
    20.0
])

# ------------------------------------------------------------
# TRUE INJECTION
# ------------------------------------------------------------
#
# The analysis will NOT use this value.
#
# Units:
#
# A [rad]
#
# signal:
#
# phi = A * Omega * Tprep
#
# ------------------------------------------------------------

TRUE_A = 2.0e-4

# Hidden code.
# The analysis sees only the label, not TRUE_A.

BLIND_CODE = "HX-7319"


# ============================================================
# SYNTHETIC STANDARD MODEL
# ============================================================

def standard_phase(
    Omega,
    Tprep
):

    # Deterministic standard contribution.
    #
    # This is intentionally arbitrary but reproducible.
    # The blind analysis removes it exactly.

    return (
        0.35
        * Omega
        * Tprep
    )


# ============================================================
# CREATE DATA
# ============================================================

def generate_dataset(
    injection_amplitude
):

    rows = []

    for Tprep in TPREPS:

        for Omega in OMEGAS:

            x = (
                Omega
                * Tprep
            )

            standard = standard_phase(
                Omega,
                Tprep
            )

            injection = (
                injection_amplitude
                * x
            )

            noise = rng.normal(
                0.0,
                sigma_phase,
                N
            )

            measured = (
                standard
                + injection
                + noise
            )

            mean_measured = np.mean(
                measured
            )

            error = (
                np.std(
                    measured,
                    ddof=1
                )
                / np.sqrt(N)
            )

            # Standard-model subtraction
            residual = (
                mean_measured
                - standard
            )

            rows.append({
                "Omega": Omega,
                "Tprep": Tprep,
                "x": x,
                "standard": standard,
                "measured": mean_measured,
                "residual": residual,
                "error": error
            })

    return rows


# ============================================================
# BLIND ANALYSIS
# ============================================================

def analyze(
    rows
):

    x = np.array([
        r["x"]
        for r in rows
    ])

    y = np.array([
        r["residual"]
        for r in rows
    ])

    error = np.array([
        r["error"]
        for r in rows
    ])

    # --------------------------------------------------------
    # Fit:
    #
    # residual = intercept + A*x
    #
    # --------------------------------------------------------

    X = np.column_stack([
        np.ones_like(x),
        x
    ])

    W = np.diag(
        1.0 / error**2
    )

    covariance = np.linalg.inv(
        X.T @ W @ X
    )

    beta = covariance @ (
        X.T @ W @ y
    )

    intercept = beta[0]
    A_hat = beta[1]

    A_error = np.sqrt(
        covariance[1, 1]
    )

    intercept_error = np.sqrt(
        covariance[0, 0]
    )

    # --------------------------------------------------------
    # Null chi-square
    # --------------------------------------------------------

    chi2_null = np.sum(
        (y / error)**2
    )

    # --------------------------------------------------------
    # Linear fit chi-square
    # --------------------------------------------------------

    yfit = (
        intercept
        + A_hat * x
    )

    chi2_fit = np.sum(
        ((y - yfit) / error)**2
    )

    dof_null = len(y)

    dof_fit = (
        len(y) - 2
    )

    # --------------------------------------------------------
    # Significance of slope
    # --------------------------------------------------------

    Z = (
        A_hat
        / A_error
    )

    return {
        "A_hat": A_hat,
        "A_error": A_error,
        "intercept": intercept,
        "intercept_error": intercept_error,
        "Z": Z,
        "chi2_null": chi2_null,
        "chi2_fit": chi2_fit,
        "dof_null": dof_null,
        "dof_fit": dof_fit
    }


# ============================================================
# RUN NULL
# ============================================================

print()
print("=" * 90)
print("1. NULL TEST")
print("=" * 90)

print()
print("N =", f"{N:,}")
print("sigma_phase =", sigma_phase)
print()
print("No injected history signal.")
print()

null_rows = generate_dataset(
    0.0
)

null_result = analyze(
    null_rows
)

print(
    f"Recovered A = "
    f"{null_result['A_hat']:+.8e}"
    f" +/- "
    f"{null_result['A_error']:.3e}"
)

print(
    f"Z = "
    f"{null_result['Z']:+.4f} sigma"
)

print(
    f"intercept = "
    f"{null_result['intercept']:+.8e}"
    f" +/- "
    f"{null_result['intercept_error']:.3e}"
)

print(
    f"chi2(null) = "
    f"{null_result['chi2_null']:.4f}"
)

print(
    f"chi2(fit) = "
    f"{null_result['chi2_fit']:.4f}"
)


# ============================================================
# BLIND INJECTION
# ============================================================

print()
print("=" * 90)
print("2. BLIND INJECTION")
print("=" * 90)

print()

print(
    "A hidden history-dependent signal has been injected."
)

print(
    "The analysis does NOT use the injection amplitude."
)

print(
    f"Blind code = {BLIND_CODE}"
)

print()

blind_rows = generate_dataset(
    TRUE_A
)

blind_result = analyze(
    blind_rows
)


# ============================================================
# REVEAL
# ============================================================

print()
print("=" * 90)
print("3. BLIND ANALYSIS RESULT")
print("=" * 90)

print()

print(
    f"Recovered A = "
    f"{blind_result['A_hat']:+.8e}"
    f" +/- "
    f"{blind_result['A_error']:.3e}"
)

print(
    f"Detection significance = "
    f"{blind_result['Z']:+.3f} sigma"
)

print()

print(
    f"intercept = "
    f"{blind_result['intercept']:+.8e}"
    f" +/- "
    f"{blind_result['intercept_error']:.3e}"
)

print()

print(
    f"chi2(null) = "
    f"{blind_result['chi2_null']:.4f}"
)

print(
    f"chi2(fit) = "
    f"{blind_result['chi2_fit']:.4f}"
)


# ============================================================
# NOW REVEAL TRUE VALUE
# ============================================================

print()
print("=" * 90)
print("4. UNBLIND")
print("=" * 90)

print()

print(
    f"True injected A = "
    f"{TRUE_A:+.8e}"
)

print(
    f"Recovered A     = "
    f"{blind_result['A_hat']:+.8e}"
)

difference = (
    blind_result["A_hat"]
    - TRUE_A
)

print(
    f"Difference      = "
    f"{difference:+.8e}"
)

relative_error = (
    difference
    / TRUE_A
)

print(
    f"Relative error  = "
    f"{relative_error:+.4%}"
)


# ============================================================
# RECOVERY TEST
# ============================================================

print()
print("=" * 90)
print("5. RECOVERY TEST")
print("=" * 90)

print()

if (
    abs(
        difference
    )
    <
    3.0
    * blind_result["A_error"]
):

    print(
        "PASS:"
    )

    print(
        "The blind analysis recovered the injected "
        "signal within 3 sigma."
    )

else:

    print(
        "FAIL:"
    )

    print(
        "The analysis did not recover the injected "
        "signal reliably."
    )


# ============================================================
# NULL TEST
# ============================================================

print()
print("=" * 90)
print("6. NULL CONTROL")
print("=" * 90)

print()

if abs(
    null_result["Z"]
) < 3.0:

    print(
        "PASS:"
    )

    print(
        "Null test is consistent with zero."
    )

else:

    print(
        "WARNING:"
    )

    print(
        "Null test shows an unexpected offset."
    )


# ============================================================
# SAVE
# ============================================================

with open(
    "blind_injection_result.txt",
    "w"
) as f:

    f.write(
        "NULL\n"
    )

    f.write(
        f"A_hat={null_result['A_hat']}\n"
    )

    f.write(
        f"A_error={null_result['A_error']}\n"
    )

    f.write(
        f"Z={null_result['Z']}\n"
    )

    f.write(
        "\nBLIND\n"
    )

    f.write(
        f"A_hat={blind_result['A_hat']}\n"
    )

    f.write(
        f"A_error={blind_result['A_error']}\n"
    )

    f.write(
        f"Z={blind_result['Z']}\n"
    )

    f.write(
        f"true_A={TRUE_A}\n"
    )


print()
print("=" * 90)
print("DONE")
print("=" * 90)

