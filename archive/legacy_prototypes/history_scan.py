import numpy as np
import matplotlib.pyplot as plt
import csv
import time

# ============================================================
# HISTORY EFFECT — STATISTICAL SCAN
# ============================================================

rng = np.random.default_rng(20260915)

# ------------------------------------------------------------
# Physical parameters
# ------------------------------------------------------------

T = 2.0
Tprep = 10.0
Omega = 1e-3

k_eff = 1.6e7

# Measurement noise per shot
sigma_phase = 1e-4

# Conversion:
# phase = k_eff * a * T^2
scale = k_eff * T**2

# ------------------------------------------------------------
# Scan parameters
# ------------------------------------------------------------

N_values = [
    1_000,
    10_000,
    100_000,
    1_000_000
]

repeats = 20

alpha_values = np.array([
    0.0,
    1e-15,
    3e-15,
    1e-14,
    3e-14,
    1e-13,
    3e-13,
    1e-12
])

# ============================================================
# MODEL
# ============================================================
#
# alpha_H describes a deliberately introduced hypothetical
# history-dependent acceleration:
#
#       a_H = alpha_H * Omega * Tprep
#
# IMPORTANT:
#
# This is NOT claimed to be a real physical law.
# It is only a controlled injected signal.
#
# The purpose is to determine whether our statistical method
# can distinguish a nonzero signal from noise.
#
# ============================================================


def injected_acceleration(alpha, sign):

    return (
        alpha
        * (sign * Omega)
        * Tprep
    )


# ============================================================
# PAIRED MEASUREMENT
# ============================================================
#
# +Omega and -Omega are measured as a pair.
#
# After the hypothetical history, both systems are reset to
# exactly the same state.
#
# Therefore any remaining difference is ONLY the injected
# history signal + measurement noise.
#
# ============================================================


def paired_phase_difference(alpha, N):

    # --------------------------------------------------------
    # Artificial history-dependent acceleration
    # --------------------------------------------------------

    a_plus = injected_acceleration(
        alpha,
        +1
    )

    a_minus = injected_acceleration(
        alpha,
        -1
    )

    # --------------------------------------------------------
    # Convert acceleration to interferometer phase
    # --------------------------------------------------------

    phi_plus_signal = (
        a_plus * scale
    )

    phi_minus_signal = (
        a_minus * scale
    )

    # --------------------------------------------------------
    # Measurement noise
    # --------------------------------------------------------

    noise_plus = rng.normal(
        0.0,
        sigma_phase,
        N
    )

    noise_minus = rng.normal(
        0.0,
        sigma_phase,
        N
    )

    phi_plus = (
        phi_plus_signal
        + noise_plus
    )

    phi_minus = (
        phi_minus_signal
        + noise_minus
    )

    # --------------------------------------------------------
    # Pair difference
    # --------------------------------------------------------

    delta = (
        phi_plus
        - phi_minus
    )

    mean_delta = np.mean(delta)

    std_delta = np.std(
        delta,
        ddof=1
    )

    sem_delta = (
        std_delta
        / np.sqrt(N)
    )

    # --------------------------------------------------------
    # Convert to equivalent acceleration
    #
    # Difference between + and - is 2*a_H.
    #
    # --------------------------------------------------------

    measured_acceleration = (
        mean_delta
        / (2.0 * scale)
    )

    acceleration_error = (
        sem_delta
        / (2.0 * scale)
    )

    if acceleration_error > 0:

        z = (
            measured_acceleration
            / acceleration_error
        )

    else:

        z = np.nan

    return (
        measured_acceleration,
        acceleration_error,
        z
    )


# ============================================================
# RUN CONTROL SCALING TEST
# ============================================================

print()
print("=" * 80)
print("HISTORY TEST — STATISTICAL SCALING")
print("=" * 80)

print()
print("First: alpha_H = 0")
print("Checking whether uncertainty decreases as 1/sqrt(N).")
print()

scaling_results = []

for N in N_values:

    values = []

    errors = []

    z_values = []

    for _ in range(repeats):

        a, err, z = paired_phase_difference(
            0.0,
            N
        )

        values.append(a)
        errors.append(err)
        z_values.append(z)

    mean_a = np.mean(values)
    mean_err = np.mean(errors)
    rms_a = np.std(values, ddof=1)

    scaling_results.append([
        N,
        mean_a,
        mean_err,
        rms_a
    ])

    print(
        f"N={N:>9,}   "
        f"mean={mean_a:+.3e}   "
        f"mean_error={mean_err:.3e}   "
        f"run_to_run={rms_a:.3e}"
    )


# ============================================================
# SIGNAL SCAN
# ============================================================

print()
print("=" * 80)
print("HISTORY SIGNAL SCAN")
print("=" * 80)

print()
print(
    "For each alpha_H we calculate the average detection "
    "significance."
)

print()

scan_results = []

N_signal = 100_000

for alpha in alpha_values:

    z_values = []

    measured_values = []

    errors = []

    for _ in range(repeats):

        a, err, z = paired_phase_difference(
            alpha,
            N_signal
        )

        measured_values.append(a)
        errors.append(err)
        z_values.append(z)

    mean_a = np.mean(
        measured_values
    )

    mean_err = np.mean(
        errors
    )

    mean_z = np.mean(
        z_values
    )

    rms_z = np.std(
        z_values,
        ddof=1
    )

    scan_results.append([
        alpha,
        mean_a,
        mean_err,
        mean_z,
        rms_z
    ])

    print(
        f"alpha={alpha:.1e}   "
        f"measured={mean_a:+.3e}   "
        f"error={mean_err:.3e}   "
        f"Z={mean_z:+.3f} +/- {rms_z:.3f}"
    )


# ============================================================
# SAVE CSV
# ============================================================

with open(
    "history_scan_results.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "N",
        "mean_acceleration",
        "mean_error",
        "run_to_run"
    ])

    for row in scaling_results:

        writer.writerow(row)


with open(
    "history_signal_scan.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "alpha_H",
        "measured_acceleration",
        "error",
        "mean_Z",
        "Z_std"
    ])

    for row in scan_results:

        writer.writerow(row)


# ============================================================
# PLOT 1 — 1/SQRT(N)
# ============================================================

Ns = np.array([
    x[0]
    for x in scaling_results
])

observed = np.array([
    x[3]
    for x in scaling_results
])

# Reference scaling normalized to first point

reference = (
    observed[0]
    * np.sqrt(
        Ns[0] / Ns
    )
)

plt.figure(
    figsize=(9, 6)
)

plt.loglog(
    Ns,
    observed,
    "o-",
    label="simulation"
)

plt.loglog(
    Ns,
    reference,
    "--",
    label="1/sqrt(N)"
)

plt.xlabel(
    "Number of shots N"
)

plt.ylabel(
    "Run-to-run acceleration scatter [m/s²]"
)

plt.title(
    "Statistical scaling of the control experiment"
)

plt.grid(
    True,
    which="both",
    alpha=0.25
)

plt.legend()

plt.tight_layout()

plt.savefig(
    "scaling.png",
    dpi=160
)


# ============================================================
# PLOT 2 — DETECTION SIGNAL
# ============================================================

alphas_plot = np.array([
    row[0]
    for row in scan_results
])

z_plot = np.array([
    row[3]
    for row in scan_results
])

z_std_plot = np.array([
    row[4]
    for row in scan_results
])

plt.figure(
    figsize=(9, 6)
)

plt.errorbar(
    alphas_plot,
    np.abs(z_plot),
    yerr=z_std_plot,
    fmt="o-",
    capsize=4
)

plt.axhline(
    1,
    color="gray",
    linestyle="--",
    label="1 sigma"
)

plt.axhline(
    3,
    color="orange",
    linestyle="--",
    label="3 sigma"
)

plt.axhline(
    5,
    color="red",
    linestyle="--",
    label="5 sigma"
)

plt.xscale("symlog", linthresh=1e-15)

plt.xlabel(
    "Injected alpha_H"
)

plt.ylabel(
    "|Detection significance| [sigma]"
)

plt.title(
    "Detectability of artificial history-dependent signal"
)

plt.grid(
    True,
    which="both",
    alpha=0.25
)

plt.legend()

plt.tight_layout()

plt.savefig(
    "detection.png",
    dpi=160
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 80)
print("FILES CREATED")
print("=" * 80)

print()
print("history_scan_results.csv")
print("history_signal_scan.csv")
print("scaling.png")
print("detection.png")

print()
print("=" * 80)
print("DONE")
print("=" * 80)

