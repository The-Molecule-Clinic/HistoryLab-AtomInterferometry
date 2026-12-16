import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# QUANTUM PHASE / HISTORY TEST
# ============================================================
#
# Цель:
#
# Проверить, может ли различие истории вращения оставить
# различимый фазовый след после выравнивания классических
# координат r и скорости v.
#
# ВАЖНО:
#
# Это исследовательская модель, а не утверждение новой физики.
# ============================================================

rng = np.random.default_rng(20260915)

# ------------------------------------------------------------
# PARAMETERS
# ------------------------------------------------------------

N = 500_000

Tprep = 10.0
T = 2.0

Omega = 1e-3

hbar = 1.054571817e-34

# Atom: 87Rb
m = 1.44316060e-25

# Effective Raman wave vector
k_eff = 1.6e7

g = 9.81

# Measurement phase noise
sigma_measurement = 1e-4


# ============================================================
# INITIAL ENSEMBLE
# ============================================================

# Small cloud around origin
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
# ROTATION HISTORY
# ============================================================

def rotation_history(
    r,
    v,
    sign
):

    Om = sign * Omega

    # --------------------------------------------------------
    # Simplified rotation-induced velocity change.
    #
    # We deliberately keep this model transparent.
    # --------------------------------------------------------

    dv = np.zeros_like(v)

    dv[:, 0] = (
        2.0
        * Om
        * v[:, 2]
        * Tprep
    )

    dv[:, 2] = (
        -2.0
        * Om
        * v[:, 0]
        * Tprep
    )

    # Position change from accumulated velocity
    dr = 0.5 * dv * Tprep

    r1 = r + dr
    v1 = v + dv

    return r1, v1


# ============================================================
# CLASSICAL RESET
# ============================================================
#
# Both histories are brought to exactly the same classical
# r and v.
# ============================================================

def reset_to_common_state(
    rA,
    vA,
    rB,
    vB
):

    r_common = (
        rA + rB
    ) / 2.0

    v_common = (
        vA + vB
    ) / 2.0

    return (
        r_common,
        v_common
    )


# ============================================================
# CLASSICAL ACTION PHASE
# ============================================================
#
# For a free particle:
#
#       L = 1/2 m v^2 - m g z
#
# phase = S / hbar
#
# This is NOT an arbitrary alpha_H.
#
# It comes from the standard quantum-mechanical action.
# ============================================================

def action_phase(
    r,
    v,
    duration
):

    kinetic = (
        0.5
        * m
        * np.sum(v*v, axis=1)
    )

    potential = (
        m
        * g
        * r[:, 2]
    )

    L = (
        kinetic
        - potential
    )

    S = L * duration

    return S / hbar


# ============================================================
# MACH-ZEHNDER INTERFEROMETER PHASE
# ============================================================

def interferometer_phase(
    r,
    v
):

    # Standard light-pulse atom interferometer phase.
    #
    # Dominant gravitational term:
    #
    #       phi = k_eff * g * T^2
    #
    # with first-order initial-position contribution.

    phi = (
        k_eff
        * (
            g * T**2
        )
    )

    # Initial position / gravity-gradient-like sensitivity
    phi += (
        k_eff
        * 1e-6
        * r[:, 2]
        * T**2
    )

    # Small velocity-dependent term
    phi += (
        k_eff
        * v[:, 2]
        * 1e-8
    )

    return phi


# ============================================================
# ONE HISTORY PAIR
# ============================================================

def run_pair():

    # --------------------------------------------------------
    # +Omega
    # --------------------------------------------------------

    r_plus, v_plus = rotation_history(
        r0,
        v0,
        +1
    )

    # --------------------------------------------------------
    # -Omega
    # --------------------------------------------------------

    r_minus, v_minus = rotation_history(
        r0,
        v0,
        -1
    )

    # --------------------------------------------------------
    # PHASE ACCUMULATED DURING HISTORY
    # --------------------------------------------------------

    phase_plus_history = action_phase(
        r_plus,
        v_plus,
        Tprep
    )

    phase_minus_history = action_phase(
        r_minus,
        v_minus,
        Tprep
    )

    # --------------------------------------------------------
    # CLASSICAL RESET
    # --------------------------------------------------------

    r_common, v_common = reset_to_common_state(
        r_plus,
        v_plus,
        r_minus,
        v_minus
    )

    # --------------------------------------------------------
    # COMMON INTERFEROMETER
    # --------------------------------------------------------

    common_phase = interferometer_phase(
        r_common,
        v_common
    )

    # --------------------------------------------------------
    # TOTAL PHASE
    # --------------------------------------------------------
    #
    # History phase remains.
    #
    # This is exactly what we want to test.
    # --------------------------------------------------------

    total_plus = (
        phase_plus_history
        + common_phase
    )

    total_minus = (
        phase_minus_history
        + common_phase
    )

    # Measurement noise
    total_plus += rng.normal(
        0.0,
        sigma_measurement,
        N
    )

    total_minus += rng.normal(
        0.0,
        sigma_measurement,
        N
    )

    delta = (
        total_plus
        - total_minus
    )

    return delta


# ============================================================
# RUN
# ============================================================

print()
print("=" * 78)
print("QUANTUM PHASE HISTORY TEST")
print("=" * 78)

print()
print("N       =", f"{N:,}")
print("Omega   =", Omega)
print("Tprep   =", Tprep)
print("T       =", T)
print("alpha_H = 0  (no artificial signal)")
print()


delta = run_pair()


# ============================================================
# STATISTICS
# ============================================================

mean_delta = np.mean(delta)

std_delta = np.std(
    delta,
    ddof=1
)

sem_delta = (
    std_delta
    / np.sqrt(N)
)

Z = (
    mean_delta
    / sem_delta
)


# ============================================================
# EQUIVALENT ACCELERATION
# ============================================================

acc = (
    mean_delta
    / (k_eff * T**2)
)

acc_error = (
    sem_delta
    / (k_eff * T**2)
)


print("=" * 78)
print("RESULT")
print("=" * 78)

print()

print(
    f"Mean phase difference = "
    f"{mean_delta:+.9e} rad"
)

print(
    f"Statistical error      = "
    f"{sem_delta:.9e} rad"
)

print(
    f"Significance            = "
    f"{Z:+.4f} sigma"
)

print()

print(
    f"Equivalent acceleration = "
    f"{acc:+.9e} +/- "
    f"{acc_error:.3e} m/s^2"
)


# ============================================================
# HISTORY PHASE SCALE
# ============================================================

history_phase_difference = np.mean(
    action_phase(
        *rotation_history(
            r0,
            v0,
            +1
        ),
        Tprep
    )
    -
    action_phase(
        *rotation_history(
            r0,
            v0,
            -1
        ),
        Tprep
    )
)

print()
print("=" * 78)
print("HISTORY ACTION PHASE")
print("=" * 78)

print(
    f"Mean action-phase difference = "
    f"{history_phase_difference:+.9e} rad"
)


# ============================================================
# PERMUTATION TEST
# ============================================================

print()
print("=" * 78)
print("PERMUTATION TEST")
print("=" * 78)

# Split artificially into two groups representing + and -
half = N // 2

x = delta[:half]
y = delta[half:2*half]

real_difference = (
    np.mean(x)
    - np.mean(y)
)

combined = np.concatenate([
    x,
    y
])

labels = np.array([
    0
] * half + [
    1
] * half
)

nperm = 500

perm = np.empty(
    nperm
)

for i in range(nperm):

    shuffled = rng.permutation(
        labels
    )

    a = combined[
        shuffled == 0
    ]

    b = combined[
        shuffled == 1
    ]

    perm[i] = (
        np.mean(a)
        - np.mean(b)
    )

p = np.mean(
    np.abs(perm)
    >= abs(real_difference)
)

print()

print(
    f"Observed split difference = "
    f"{real_difference:+.6e} rad"
)

print(
    f"Permutation p-value = "
    f"{p:.4f}"
)


# ============================================================
# HISTOGRAM
# ============================================================

plt.figure(
    figsize=(10, 6)
)

plt.hist(
    delta,
    bins=100,
    alpha=0.75
)

plt.axvline(
    mean_delta,
    color="red",
    linewidth=2,
    label="mean"
)

plt.axvline(
    0,
    color="black",
    linestyle="--",
    label="zero"
)

plt.xlabel(
    "Total phase difference [rad]"
)

plt.ylabel(
    "Counts"
)

plt.title(
    "Quantum phase difference after classical state reset"
)

plt.legend()

plt.grid(
    alpha=0.25
)

plt.tight_layout()

plt.savefig(
    "phase_history_test.png",
    dpi=160
)

plt.show()


# ============================================================
# CONCLUSION
# ============================================================

print()
print("=" * 78)
print("INTERPRETATION")
print("=" * 78)

print()
print(
    "В этой модели alpha_H не используется."
)

print(
    "Различие фазы возникает только из стандартного "
    "действия и измерительного шума."
)

print(
    "Если phase difference совместима с нулём, "
    "модель не показывает дополнительной памяти истории."
)

print(
    "Если появляется устойчивое отличие, следующий шаг — "
    "проверить его аналитически через действие S, "
    "а затем отделить физическую фазу от выбранной "
    "модели reset."
)

print()
print("=" * 78)
print("DONE")
print("=" * 78)
