import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

rng = np.random.default_rng(42)

# ============================================================
# PARAMETERS
# ============================================================

T = 2.0
k_eff = 1.6e7

g0 = np.array([0.0, 0.0, -9.81])

Gamma = np.array([
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 3.0e-6]
])

N = 500

sigma_r = 1e-6
sigma_v = 1e-7
sigma_phase = 1e-4

Omega0 = 1e-3
Tprep = 10.0

# ============================================================
# IMPORTANT TEST SWITCH
#
# 0.0 = CONTROL: no hypothetical effect
#
# 1e-10 = artificial history-dependent effect
# ============================================================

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
    return np.array([0.0, Omega, 0.0])


# ============================================================
# ARTIFICIAL HISTORY EFFECT
# ============================================================

def history_acceleration(Omega, alpha):

    return np.array([
        0.0,
        0.0,
        alpha * Omega * Tprep
    ])


# ============================================================
# 3D DYNAMICS DURING PREPARATION
# ============================================================

def dynamics(t, state, Omega_command, alpha):

    r = state[:3]
    v = state[3:]

    Omega = omega_history(t, Omega_command)
    Omega_dot = omega_dot_history(t, Omega_command)

    w = omega_vector(Omega)
    wdot = omega_vector(Omega_dot)

    a_gravity = g0 + Gamma @ r

    a_coriolis = -2.0 * np.cross(w, v)

    a_centrifugal = -np.cross(
        w,
        np.cross(w, r)
    )

    a_euler = -np.cross(
        wdot,
        r
    )

    a_history = history_acceleration(
        Omega_command,
        alpha
    )

    acceleration = (
        a_gravity
        + a_coriolis
        + a_centrifugal
        + a_euler
        + a_history
    )

    return np.concatenate((v, acceleration))


# ============================================================
# PREPARATION
# ============================================================

def prepare_atom(r0, v0, Omega, alpha):

    state0 = np.concatenate((r0, v0))

    return solve_ivp(
        dynamics,
        (0.0, Tprep),
        state0,
        args=(Omega, alpha),
        rtol=1e-9,
        atol=1e-12,
        max_step=0.02,
        dense_output=True
    )


# ============================================================
# FREE EVOLUTION AFTER PREPARATION
# ============================================================

def free_dynamics(t, state, Omega, alpha):

    r = state[:3]
    v = state[3:]

    a_gravity = g0 + Gamma @ r

    a_history = history_acceleration(
        Omega,
        alpha
    )

    acceleration = (
        a_gravity
        + a_history
    )

    return np.concatenate((v, acceleration))


# ============================================================
# INTERFEROMETER
# ============================================================

def interferometer_phase(
    r_start,
    v_start,
    Omega,
    alpha
):

    state0 = np.concatenate(
        (r_start, v_start)
    )

    sol = solve_ivp(
        free_dynamics,
        (0.0, 2.0*T),
        state0,
        args=(Omega, alpha),
        rtol=1e-9,
        atol=1e-12,
        max_step=0.01,
        dense_output=True
    )

    s1 = sol.sol(0.0)
    s2 = sol.sol(T)
    s3 = sol.sol(2*T)

    z1 = s1[2]
    z2 = s2[2]
    z3 = s3[2]

    phi1 = k_eff * z1
    phi2 = k_eff * z2
    phi3 = k_eff * z3

    return phi1 - 2.0*phi2 + phi3


# ============================================================
# ONE SHOT
# ============================================================

def one_shot(Omega, alpha):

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

    preparation = prepare_atom(
        r0,
        v0,
        Omega,
        alpha
    )

    state_start = preparation.sol(Tprep)

    r_start = state_start[:3]
    v_start = state_start[3:]

    phase = interferometer_phase(
        r_start,
        v_start,
        Omega,
        alpha
    )

    phase += rng.normal(
        0.0,
        sigma_phase
    )

    return phase


# ============================================================
# MANY SHOTS
# ============================================================

def experiment(Omega, alpha):

    phases = np.array([
        one_shot(Omega, alpha)
        for _ in range(N)
    ])

    mean = np.mean(phases)

    error = (
        np.std(phases, ddof=1)
        / np.sqrt(N)
    )

    return mean, error


# ============================================================
# RUN EXPERIMENT
# ============================================================

print()
print("=" * 70)
print("3D ATOM INTERFEROMETER")
print("=" * 70)

print(f"N       = {N}")
print(f"T       = {T} s")
print(f"Omega   = {Omega0} rad/s")
print(f"Tprep   = {Tprep} s")
print(f"alpha_H = {alpha_H}")

print()
print("Running +Omega ...")

phi_plus, err_plus = experiment(
    +Omega0,
    alpha_H
)

print("Running -Omega ...")

phi_minus, err_minus = experiment(
    -Omega0,
    alpha_H
)


# ============================================================
# EVEN / ODD
# ============================================================

phi_even = (
    phi_plus + phi_minus
) / 2.0

phi_odd = (
    phi_plus - phi_minus
) / 2.0

err = 0.5 * np.sqrt(
    err_plus**2 + err_minus**2
)

scale = k_eff * T**2

a_even = phi_even / scale
a_odd = phi_odd / scale

a_err = err / scale


# ============================================================
# EXPECTED ARTIFICIAL SIGNAL
# ============================================================

expected_plus = (
    alpha_H * Omega0 * Tprep
)

expected_minus = -expected_plus


# ============================================================
# RESULTS
# ============================================================

print()
print("=" * 70)
print("RESULT")
print("=" * 70)

print(
    f"phi(+Omega) = "
    f"{phi_plus:.6e} +/- {err_plus:.3e} rad"
)

print(
    f"phi(-Omega) = "
    f"{phi_minus:.6e} +/- {err_minus:.3e} rad"
)

print()

print(
    f"EVEN phase = "
    f"{phi_even:.6e} +/- {err:.3e} rad"
)

print(
    f"ODD phase  = "
    f"{phi_odd:.6e} +/- {err:.3e} rad"
)

print()

print(
    f"EVEN acceleration = "
    f"{a_even:.6e} +/- {a_err:.3e} m/s^2"
)

print(
    f"ODD acceleration  = "
    f"{a_odd:.6e} +/- {a_err:.3e} m/s^2"
)

print()

print("EXPECTED TEST SIGNAL:")

print(
    f"aH(+Omega) = "
    f"{expected_plus:.6e} m/s^2"
)

print(
    f"aH(-Omega) = "
    f"{expected_minus:.6e} m/s^2"
)

print()
print("=" * 70)


# ============================================================
# TRAJECTORY
# ============================================================

r0 = np.zeros(3)
v0 = np.zeros(3)

demo = prepare_atom(
    r0,
    v0,
    Omega0,
    alpha_H
)

t = np.linspace(
    0,
    Tprep,
    1000
)

states = demo.sol(t)

x = states[0]
y = states[1]
z = states[2]

fig = plt.figure(figsize=(12, 8))

ax = fig.add_subplot(
    221,
    projection="3d"
)

ax.plot(x, y, z)

ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")
ax.set_zlabel("z [m]")

ax.set_title(
    "3D atomic trajectory"
)

ax2 = fig.add_subplot(222)

ax2.plot(t, z)

ax2.set_xlabel("time [s]")
ax2.set_ylabel("z [m]")

ax2.grid(alpha=0.3)

ax3 = fig.add_subplot(223)

ax3.plot(t, x)

ax3.set_xlabel("time [s]")
ax3.set_ylabel("x [m]")

ax3.grid(alpha=0.3)

ax4 = fig.add_subplot(224)

ax4.plot(t, y)

ax4.set_xlabel("time [s]")
ax4.set_ylabel("y [m]")

ax4.grid(alpha=0.3)

plt.suptitle(
    "3D atomic trajectory during rotation history"
)

plt.tight_layout()

plt.show()
