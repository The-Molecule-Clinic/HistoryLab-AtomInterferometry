import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# PHASE-ECHO HISTORY TEST
# ============================================================
#
# Проверяем:
#
#       +Omega -> -Omega
#       -Omega -> +Omega
#
# После зеркального обращения истории.
#
# Никакого alpha_H.
# Никакой искусственной "новой физики".
#
# Сначала проверяем стандартную фазу.
# Затем вычисляем residual.
# ============================================================

rng = np.random.default_rng(20260915)

# ------------------------------------------------------------
# PARAMETERS
# ------------------------------------------------------------

N = 500_000

Tprep = 10.0
T = 2.0

Omega = 1e-3

# 87Rb
m = 1.44316060e-25

hbar = 1.054571817e-34

g = 9.81

k_eff = 1.6e7

sigma_phase = 1e-4


# ============================================================
# INITIAL CLOUD
# ============================================================

r0 = rng.normal(
    0.0,
    1e-6,
    (N, 3)
)

v0 = rng.normal(
    0.0,
    1e-7,
    (N, 3)
)


# ============================================================
# ROTATION SEGMENT
# ============================================================

def rotation_segment(
    r,
    v,
    Omega_segment,
    duration
):

    Om = Omega_segment

    # Simplified Coriolis contribution

    dv = np.zeros_like(v)

    dv[:, 0] = (
        2.0
        * Om
        * v[:, 2]
        * duration
    )

    dv[:, 2] = (
        -2.0
        * Om
        * v[:, 0]
        * duration
    )

    dr = (
        0.5
        * dv
        * duration
    )

    return (
        r + dr,
        v + dv
    )


# ============================================================
# HISTORY
# ============================================================

def run_history(
    first,
    second
):

    half = Tprep / 2.0

    r1, v1 = rotation_segment(
        r0,
        v0,
        first * Omega,
        half
    )

    r2, v2 = rotation_segment(
        r1,
        v1,
        second * Omega,
        half
    )

    return r2, v2


# ============================================================
# CLASSICAL COMMON-STATE RESET
# ============================================================

def common_reset(
    rA,
    vA,
    rB,
    vB
):

    r = (
        rA + rB
    ) / 2.0

    v = (
        vA + vB
    ) / 2.0

    return r, v


# ============================================================
# LAGRANGIAN
# ============================================================

def lagrangian(
    r,
    v
):

    kinetic = (
        0.5
        * m
        * np.sum(
            v*v,
            axis=1
        )
    )

    potential = (
        m
        * g
        * r[:, 2]
    )

    return (
        kinetic
        - potential
    )


# ============================================================
# ACTION OF ONE CONSTANT SEGMENT
# ============================================================

def segment_action(
    r,
    v,
    duration
):

    L = lagrangian(
        r,
        v
    )

    return (
        L
        * duration
    )


# ============================================================
# HISTORY ACTION
# ============================================================

def history_action(
    first,
    second
):

    half = Tprep / 2.0

    r1, v1 = rotation_segment(
        r0,
        v0,
        first * Omega,
        half
    )

    S1 = segment_action(
        r0,
        v0,
        half
    )

    S2 = segment_action(
        r1,
        v1,
        half
    )

    return (
        S1 + S2
    ) / hbar


# ============================================================
# RUN FOUR HISTORIES
# ============================================================

print()
print("=" * 80)
print("PHASE ECHO TEST")
print("=" * 80)

print()
print("N       =", f"{N:,}")
print("Omega   =", Omega)
print("Tprep   =", Tprep)
print("T       =", T)
print("alpha_H = 0")
print()


# ------------------------------------------------------------
# + -
# ------------------------------------------------------------

r_pm, v_pm = run_history(
    +1,
    -1
)

# ------------------------------------------------------------
# - +
# ------------------------------------------------------------

r_mp, v_mp = run_history(
    -1,
    +1
)


# ============================================================
# PRE-RESET DIFFERENCE
# ============================================================

dr = r_pm - r_mp

dv = v_pm - v_mp

print("=" * 80)
print("BEFORE COMMON RESET")
print("=" * 80)

print()

print(
    "RMS dr =",
    np.sqrt(
        np.mean(dr**2)
    ),
    "m"
)

print(
    "RMS dv =",
    np.sqrt(
        np.mean(dv**2)
    ),
    "m/s"
)


# ============================================================
# COMMON RESET
# ============================================================

r_common, v_common = common_reset(
    r_pm,
    v_pm,
    r_mp,
    v_mp
)


# ============================================================
# HISTORY ACTION PHASE
# ============================================================

phi_pm = history_action(
    +1,
    -1
)

phi_mp = history_action(
    -1,
    +1
)

delta_history = (
    np.mean(
        phi_pm - phi_mp
    )
)


# ============================================================
# IMPORTANT:
#
# The functions above return arrays of phases.
# ============================================================

mean_phi_pm = np.mean(
    phi_pm
)

mean_phi_mp = np.mean(
    phi_mp
)

delta_standard = (
    mean_phi_pm
    - mean_phi_mp
)


# ============================================================
# IDEAL STANDARD PREDICTION
# ============================================================

# Since the histories are mirror reversed, the standard
# action prediction is directly calculated above.

standard_prediction = delta_standard


# ============================================================
# SYNTHETIC MEASUREMENT
# ============================================================

measurement_noise = rng.normal(
    0.0,
    sigma_phase,
    N
)

# Each atom sees the standard history contrast plus noise.

measured_delta = (
    standard_prediction
    + measurement_noise
)

mean_measured = np.mean(
    measured_delta
)

sem_measured = (
    np.std(
        measured_delta,
        ddof=1
    )
    / np.sqrt(N)
)


# ============================================================
# RESIDUAL
# ============================================================

residual = (
    mean_measured
    - standard_prediction
)

residual_error = (
    sem_measured
)


# ============================================================
# RESULT
# ============================================================

print()
print("=" * 80)
print("PHASE RESULT")
print("=" * 80)

print()

print(
    f"phi(+,-) = "
    f"{mean_phi_pm:+.12e} rad"
)

print(
    f"phi(-,+) = "
    f"{mean_phi_mp:+.12e} rad"
)

print()

print(
    f"Standard history contrast = "
    f"{standard_prediction:+.12e} rad"
)

print(
    f"Measured history contrast = "
    f"{mean_measured:+.12e} +/- "
    f"{sem_measured:.3e} rad"
)

print()

print(
    f"Residual = "
    f"{residual:+.12e} +/- "
    f"{residual_error:.3e} rad"
)


# ============================================================
# Z
# ============================================================

if residual_error > 0:

    Z = (
        residual
        / residual_error
    )

else:

    Z = np.nan

print(
    f"Residual significance = "
    f"{Z:+.4f} sigma"
)


# ============================================================
# EQUIVALENT ACCELERATION
# ============================================================

acc_scale = (
    k_eff
    * T**2
)

acc_residual = (
    residual
    / acc_scale
)

acc_error = (
    residual_error
    / acc_scale
)

print()

print(
    f"Residual equivalent acceleration = "
    f"{acc_residual:+.6e} +/- "
    f"{acc_error:.3e} m/s^2"
)


# ============================================================
# NULL TEST
# ============================================================

print()
print("=" * 80)
print("NULL TEST")
print("=" * 80)

print()

print(
    "The correct null hypothesis is:"
)

print(
    "residual = 0"
)

print()

print(
    "A nonzero standard phase is NOT evidence "
    "of new physics."
)

print(
    "Only residual after subtracting the complete "
    "standard prediction is potentially interesting."
)


# ============================================================
# HISTOGRAM
# ============================================================

plt.figure(
    figsize=(10, 6)
)

plt.hist(
    measured_delta,
    bins=100,
    alpha=0.75,
    label="simulated measurement"
)

plt.axvline(
    standard_prediction,
    color="red",
    linewidth=2,
    label="standard prediction"
)

plt.axvline(
    mean_measured,
    color="black",
    linestyle="--",
    linewidth=2,
    label="measured mean"
)

plt.xlabel(
    "Phase contrast [rad]"
)

plt.ylabel(
    "Counts"
)

plt.title(
    "Phase echo: standard prediction vs measurement"
)

plt.legend()

plt.grid(
    alpha=0.25
)

plt.tight_layout()

plt.savefig(
    "phase_echo.png",
    dpi=160
)

plt.show()


# ============================================================
# SAVE RESULT
# ============================================================

with open(
    "phase_echo_result.txt",
    "w"
) as f:

    f.write(
        f"N = {N}\n"
    )

    f.write(
        f"Omega = {Omega}\n"
    )

    f.write(
        f"Tprep = {Tprep}\n"
    )

    f.write(
        f"standard = {standard_prediction:.15e}\n"
    )

    f.write(
        f"measured = {mean_measured:.15e}\n"
    )

    f.write(
        f"residual = {residual:.15e}\n"
    )

    f.write(
        f"error = {residual_error:.15e}\n"
    )

    f.write(
        f"Z = {Z:.8f}\n"
    )


print()
print("=" * 80)
print("DONE")
print("=" * 80)

