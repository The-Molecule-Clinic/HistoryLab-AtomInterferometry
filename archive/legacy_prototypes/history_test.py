import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# ============================================================
# HISTORY-INDEPENDENCE TEST
# ============================================================
#
# Главный вопрос:
#
#   Разные истории движения
#          |
#          v
#   одинаковые r и v
#          |
#          v
#   одинаковая последующая динамика
#          |
#          v
#   остаётся ли разность фазы?
#
# ============================================================

rng = np.random.default_rng(12345)

# ------------------------------------------------------------
# Интерферометр
# ------------------------------------------------------------

T = 2.0
k_eff = 1.6e7

# ------------------------------------------------------------
# Земная гравитация
# ------------------------------------------------------------

g0 = np.array([
    0.0,
    0.0,
    -9.81
])

# Градиент гравитации
Gamma = np.array([
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 3.0e-6]
])

# ------------------------------------------------------------
# История вращения
# ------------------------------------------------------------

Tprep = 10.0
Omega0 = 1.0e-3

# ------------------------------------------------------------
# Статистика
# ------------------------------------------------------------

N = 1000

sigma_r = 1e-6
sigma_v = 1e-7

sigma_phase = 1e-4

# ------------------------------------------------------------
# Гипотетический эффект
#
# Сначала = 0.
#
# Потом автоматически можно поставить:
#
# alpha_H = 1e-10
#
# ------------------------------------------------------------

alpha_H = 0.0


# ============================================================
# ROTATION HISTORY
# ============================================================

def omega_history(t, Omega):

    ramp = 0.5

    if t < 0:
        return 0.0

    if t < ramp:
        return Omega * t / ramp

    if t < Tprep - ramp:
        return Omega

    if t < Tprep:
        return Omega * (Tprep - t) / ramp

    return 0.0


def omega_dot_history(t, Omega):

    ramp = 0.5

    if 0.0 < t < ramp:
        return Omega / ramp

    if Tprep - ramp < t < Tprep:
        return -Omega / ramp

    return 0.0


def omega_vector(Omega):

    return np.array([
        0.0,
        Omega,
        0.0
    ])


# ============================================================
# STANDARD DYNAMICS
# ============================================================

def standard_dynamics(
    t,
    state,
    Omega_command
):

    r = state[:3]
    v = state[3:]

    Omega = omega_history(
        t,
        Omega_command
    )

    Omega_dot = omega_dot_history(
        t,
        Omega_command
    )

    w = omega_vector(Omega)
    wdot = omega_vector(Omega_dot)

    # Gravity + gradient
    a_g = g0 + Gamma @ r

    # Coriolis
    a_cor = -2.0 * np.cross(
        w,
        v
    )

    # Centrifugal
    a_cent = -np.cross(
        w,
        np.cross(w, r)
    )

    # Euler
    a_euler = -np.cross(
        wdot,
        r
    )

    a = (
        a_g
        + a_cor
        + a_cent
        + a_euler
    )

    return np.concatenate([
        v,
        a
    ])


# ============================================================
# HYPOTHETICAL HISTORY EFFECT
# ============================================================

def history_effect(Omega):

    return np.array([
        0.0,
        0.0,
        alpha_H * Omega * Tprep
    ])


# ============================================================
# HISTORY DYNAMICS WITH OPTIONAL EFFECT
# ============================================================

def history_dynamics(
    t,
    state,
    Omega_command
):

    result = standard_dynamics(
        t,
        state,
        Omega_command
    )

    # Добавляем гипотетический эффект
    # ТОЛЬКО во время истории.
    #
    # После Tprep он исчезает.

    if t <= Tprep:

        result[3:] += history_effect(
            Omega_command
        )

    return result


# ============================================================
# PROPAGATE HISTORY
# ============================================================

def propagate_history(
    r0,
    v0,
    Omega
):

    state0 = np.concatenate([
        r0,
        v0
    ])

    return solve_ivp(
        history_dynamics,
        (0.0, Tprep),
        state0,
        args=(Omega,),
        rtol=1e-10,
        atol=1e-13,
        max_step=0.01,
        dense_output=True
    )


# ============================================================
# IDENTICAL STATE RESET
# ============================================================
#
# Это центральная часть теста.
#
# Мы НЕ позволяем разнице конечных r,v
# автоматически объяснять фазовый сигнал.
#
# Обе истории получают один и тот же
# контрольный конечный state.
#
# ============================================================

def common_final_state(
    state_plus,
    state_minus
):

    # Среднее двух состояний.
    #
    # В реальном эксперименте это соответствовало бы
    # активной компенсации положения/скорости.

    r_plus = state_plus[:3]
    v_plus = state_plus[3:]

    r_minus = state_minus[:3]
    v_minus = state_minus[3:]

    r_common = (
        r_plus + r_minus
    ) / 2.0

    v_common = (
        v_plus + v_minus
    ) / 2.0

    return np.concatenate([
        r_common,
        v_common
    ])


# ============================================================
# IDENTICAL POST-HISTORY DYNAMICS
# ============================================================

def interferometer_dynamics(
    t,
    state
):

    r = state[:3]
    v = state[3:]

    # Вращение полностью выключено.
    #
    # После reset обе системы имеют:
    #
    # одинаковые r
    # одинаковые v
    #
    # и теперь абсолютно одинаковую динамику.

    a = g0 + Gamma @ r

    return np.concatenate([
        v,
        a
    ])


# ============================================================
# INTERFEROMETER PHASE
# ============================================================

def phase_from_common_state(
    state
):

    sol = solve_ivp(
        interferometer_dynamics,
        (0.0, 2.0*T),
        state,
        rtol=1e-10,
        atol=1e-13,
        max_step=0.01,
        dense_output=True
    )

    s1 = sol.sol(0.0)
    s2 = sol.sol(T)
    s3 = sol.sol(2*T)

    z1 = s1[2]
    z2 = s2[2]
    z3 = s3[2]

    phi = k_eff * (
        z1
        - 2.0*z2
        + z3
    )

    return phi


# ============================================================
# ONE PAIRED EXPERIMENT
# ============================================================

def paired_experiment():

    # Одинаковая начальная система
    r0 = rng.normal(
        0.0,
        sigma_r,
        3
    )

    v0 = rng.normal(
        0.0,
        sigma_v,
        3
    )

    # --------------------------------------------------------
    # HISTORY +
    # --------------------------------------------------------

    plus = propagate_history(
        r0,
        v0,
        +Omega0
    )

    state_plus = plus.sol(Tprep)

    # --------------------------------------------------------
    # HISTORY -
    # --------------------------------------------------------

    minus = propagate_history(
        r0,
        v0,
        -Omega0
    )

    state_minus = minus.sol(Tprep)

    # --------------------------------------------------------
    # BEFORE RESET
    # --------------------------------------------------------

    delta_before = (
        state_plus
        - state_minus
    )

    # --------------------------------------------------------
    # FORCE IDENTICAL FINAL STATE
    # --------------------------------------------------------

    common = common_final_state(
        state_plus,
        state_minus
    )

    # --------------------------------------------------------
    # SAME STATE -> SAME DYNAMICS
    # --------------------------------------------------------

    phi_plus = phase_from_common_state(
        common
    )

    phi_minus = phase_from_common_state(
        common
    )

    # --------------------------------------------------------
    # REALISTIC MEASUREMENT NOISE
    # --------------------------------------------------------

    phi_plus += rng.normal(
        0.0,
        sigma_phase
    )

    phi_minus += rng.normal(
        0.0,
        sigma_phase
    )

    delta_phi = (
        phi_plus
        - phi_minus
    )

    return (
        delta_before,
        phi_plus,
        phi_minus,
        delta_phi
    )


# ============================================================
# RUN STATISTICS
# ============================================================

print()
print("=" * 75)
print("HISTORY-INDEPENDENCE EXPERIMENT")
print("=" * 75)

print()
print("N =", N)
print("Omega =", Omega0)
print("Tprep =", Tprep)
print("alpha_H =", alpha_H)

delta_states = []
delta_phases = []

for i in range(N):

    ds, pp, pm, dp = paired_experiment()

    delta_states.append(ds)
    delta_phases.append(dp)

delta_states = np.array(
    delta_states
)

delta_phases = np.array(
    delta_phases
)


# ============================================================
# STATE DIFFERENCE BEFORE RESET
# ============================================================

mean_state_difference = np.mean(
    delta_states,
    axis=0
)

std_state_difference = np.std(
    delta_states,
    axis=0
)


# ============================================================
# PHASE DIFFERENCE
# ============================================================

mean_delta_phi = np.mean(
    delta_phases
)

std_delta_phi = np.std(
    delta_phases,
    ddof=1
)

sem_delta_phi = (
    std_delta_phi
    / np.sqrt(N)
)


# ============================================================
# CONVERT TO ACCELERATION
# ============================================================

scale = k_eff * T**2

equivalent_acceleration = (
    mean_delta_phi
    / scale
)

equivalent_error = (
    sem_delta_phi
    / scale
)


# ============================================================
# PRINT
# ============================================================

print()
print("=" * 75)
print("STATE DIFFERENCE BEFORE RESET")
print("=" * 75)

print(
    "dx =",
    mean_state_difference[0],
    "m"
)

print(
    "dy =",
    mean_state_difference[1],
    "m"
)

print(
    "dz =",
    mean_state_difference[2],
    "m"
)

print(
    "dvx =",
    mean_state_difference[3],
    "m/s"
)

print(
    "dvy =",
    mean_state_difference[4],
    "m/s"
)

print(
    "dvz =",
    mean_state_difference[5],
    "m/s"
)


print()
print("=" * 75)
print("PHASE RESULT AFTER IDENTICAL STATE RESET")
print("=" * 75)

print(
    f"Delta phase = "
    f"{mean_delta_phi:.6e} +/- "
    f"{sem_delta_phi:.3e} rad"
)

print(
    f"Equivalent acceleration = "
    f"{equivalent_acceleration:.6e} +/- "
    f"{equivalent_error:.3e} m/s^2"
)

if sem_delta_phi > 0:

    significance = (
        abs(mean_delta_phi)
        / sem_delta_phi
    )

    print(
        f"Statistical significance = "
        f"{significance:.3f} sigma"
    )


print()
print("=" * 75)
print("INTERPRETATION")
print("=" * 75)

print(
    "После reset обе истории получают один и тот же "
    "r(t=0), v(t=0)."
)

print(
    "Поэтому обычная последующая ньютоновская динамика "
    "не должна помнить знак предыдущего вращения."
)

print(
    "Если alpha_H = 0 и Delta phase совместима с нулём, "
    "обычная модель проходит контроль."
)

print(
    "Если при alpha_H != 0 появляется воспроизводимый "
    "Delta phase, это означает, что введённый нами "
    "искусственный history-сигнал действительно "
    "можно статистически обнаружить."
)


# ============================================================
# PLOT
# ============================================================

plt.figure(
    figsize=(9, 5)
)

plt.hist(
    delta_phases,
    bins=40,
    alpha=0.75
)

plt.axvline(
    mean_delta_phi,
    color="red",
    linewidth=2,
    label="mean"
)

plt.axvline(
    0.0,
    color="black",
    linestyle="--",
    label="zero"
)

plt.xlabel(
    "Phase difference [rad]"
)

plt.ylabel(
    "Counts"
)

plt.title(
    "History difference after identical-state reset"
)

plt.legend()

plt.grid(
    alpha=0.25
)

plt.tight_layout()

plt.show()
