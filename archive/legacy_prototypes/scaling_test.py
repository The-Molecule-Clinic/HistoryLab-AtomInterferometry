import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# SCALING TEST
# ============================================================
#
# Проверяем остаток после стандартного фазового предсказания.
#
# Никакого alpha_H.
# Никакого искусственного history signal.
#
# Для каждой пары (Omega, Tprep):
#
#   +Omega -> -Omega
#   -Omega -> +Omega
#
# вычисляется стандартное действие непосредственно по траектории,
# затем измеряется residual.
#
# ============================================================

rng = np.random.default_rng(20260915)

# ------------------------------------------------------------
# GLOBAL PARAMETERS
# ------------------------------------------------------------

N = 200_000

T = 2.0

m = 1.44316060e-25       # 87Rb
hbar = 1.054571817e-34

g = 9.81

k_eff = 1.6e7

sigma_phase = 1e-4

# Scaling grid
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

# Number of numerical time steps in each preparation segment
NSTEPS = 1000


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
# ROTATION DYNAMICS
# ============================================================

def acceleration(v, Omega):

    # Coriolis acceleration:
    #
    # a = -2 Omega x v
    #
    # Omega is along y.
    #
    # Omega vector = (0, Omega, 0)
    #
    # Omega x v =
    # (-Omega*vz, 0, Omega*vx)
    #
    # therefore:
    #
    # -2 Omega x v =
    # (+2 Omega*vz, 0, -2 Omega*vx)

    a = np.zeros_like(v)

    a[:, 0] = 2.0 * Omega * v[:, 2]

    a[:, 2] = -2.0 * Omega * v[:, 0]

    return a


# ============================================================
# ONE NUMERICAL SEGMENT
# ============================================================

def propagate_segment(
    r,
    v,
    Omega,
    duration
):

    dt = duration / NSTEPS

    # Trapezoidal / velocity-Verlet style propagation

    for _ in range(NSTEPS):

        a0 = acceleration(
            v,
            Omega
        )

        r_new = (
            r
            + v * dt
            + 0.5 * a0 * dt**2
        )

        # Approximate velocity at new point
        v_half = (
            v
            + 0.5 * a0 * dt
        )

        a1 = acceleration(
            v_half,
            Omega
        )

        v_new = (
            v
            + 0.5
            * (
                a0 + a1
            )
            * dt
        )

        r = r_new
        v = v_new

    return r, v


# ============================================================
# LAGRANGIAN
# ============================================================

def lagrangian(r, v):

    kinetic = (
        0.5
        * m
        * np.sum(
            v * v,
            axis=1
        )
    )

    potential = (
        m
        * g
        * r[:, 2]
    )

    return kinetic - potential


# ============================================================
# ACTION INTEGRATION
# ============================================================

def propagate_with_action(
    r,
    v,
    Omega,
    duration
):

    dt = duration / NSTEPS

    S = np.zeros(
        len(r)
    )

    for _ in range(NSTEPS):

        L0 = lagrangian(
            r,
            v
        )

        a0 = acceleration(
            v,
            Omega
        )

        r_new = (
            r
            + v * dt
            + 0.5 * a0 * dt**2
        )

        v_half = (
            v
            + 0.5 * a0 * dt
        )

        a1 = acceleration(
            v_half,
            Omega
        )

        v_new = (
            v
            + 0.5
            * (
                a0 + a1
            )
            * dt
        )

        L1 = lagrangian(
            r_new,
            v_new
        )

        S += (
            0.5
            * (
                L0 + L1
            )
            * dt
        )

        r = r_new
        v = v_new

    return r, v, S


# ============================================================
# HISTORY
# ============================================================

def run_history(
    first_sign,
    second_sign,
    Omega,
    Tprep
):

    half = Tprep / 2.0

    # First half
    r1, v1, S1 = propagate_with_action(
        r0.copy(),
        v0.copy(),
        first_sign * Omega,
        half
    )

    # Second half
    r2, v2, S2 = propagate_with_action(
        r1,
        v1,
        second_sign * Omega,
        half
    )

    return (
        r2,
        v2,
        S1 + S2
    )


# ============================================================
# STANDARD PHASE
# ============================================================

def interferometer_phase(
    r,
    v
):

    # Standard light-pulse atom interferometer phase.
    #
    # This term is identical after common reset.
    #
    # It is intentionally kept separate from the history action.

    phi = (
        k_eff
        * g
        * T**2
    )

    return np.full(
        len(r),
        phi
    )


# ============================================================
# SINGLE SCALING POINT
# ============================================================

def run_point(
    Omega,
    Tprep
):

    # --------------------------------------------------------
    # + -> -
    # --------------------------------------------------------

    r_pm, v_pm, S_pm = run_history(
        +1,
        -1,
        Omega,
        Tprep
    )

    # --------------------------------------------------------
    # - -> +
    # --------------------------------------------------------

    r_mp, v_mp, S_mp = run_history(
        -1,
        +1,
        Omega,
        Tprep
    )

    # --------------------------------------------------------
    # Classical differences before reset
    # --------------------------------------------------------

    dr = r_pm - r_mp

    dv = v_pm - v_mp

    rms_dr = np.sqrt(
        np.mean(dr**2)
    )

    rms_dv = np.sqrt(
        np.mean(dv**2)
    )

    # --------------------------------------------------------
    # Common state
    # --------------------------------------------------------

    r_common = (
        r_pm + r_mp
    ) / 2.0

    v_common = (
        v_pm + v_mp
    ) / 2.0

    # --------------------------------------------------------
    # History phase
    # --------------------------------------------------------

    phi_pm = S_pm / hbar

    phi_mp = S_mp / hbar

    # --------------------------------------------------------
    # Common interferometer phase
    # --------------------------------------------------------

    phi_common = interferometer_phase(
        r_common,
        v_common
    )

    total_pm = (
        phi_pm
        + phi_common
    )

    total_mp = (
        phi_mp
        + phi_common
    )

    # --------------------------------------------------------
    # Standard prediction
    # --------------------------------------------------------

    standard = np.mean(
        phi_pm - phi_mp
    )

    # --------------------------------------------------------
    # Simulated measurement
    # --------------------------------------------------------

    measured = (
        total_pm
        - total_mp
    )

    measured = (
        measured
        + rng.normal(
            0.0,
            sigma_phase,
            N
        )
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

    # --------------------------------------------------------
    # Residual
    # --------------------------------------------------------

    residual = (
        mean_measured
        - standard
    )

    z = (
        residual
        / error
    )

    # --------------------------------------------------------
    # Equivalent acceleration
    # --------------------------------------------------------

    acc_scale = (
        k_eff
        * T**2
    )

    acc_residual = (
        residual
        / acc_scale
    )

    acc_error = (
        error
        / acc_scale
    )

    return {
        "Omega": Omega,
        "Tprep": Tprep,
        "x": Omega * Tprep,
        "standard": standard,
        "measured": mean_measured,
        "residual": residual,
        "error": error,
        "Z": z,
        "acc": acc_residual,
        "acc_error": acc_error,
        "rms_dr": rms_dr,
        "rms_dv": rms_dv
    }


# ============================================================
# RUN SCAN
# ============================================================

print()
print("=" * 90)
print("HISTORY-PHASE SCALING TEST")
print("=" * 90)

print()
print("N       =", f"{N:,}")
print("T       =", T)
print("NSTEPS  =", NSTEPS)
print("sigma   =", sigma_phase)
print("alpha_H = 0")
print()


results = []

for Tprep in TPREPS:

    for Omega in OMEGAS:

        print(
            f"Running Omega={Omega:.1e}, "
            f"Tprep={Tprep:.1f} ..."
        )

        result = run_point(
            Omega,
            Tprep
        )

        results.append(
            result
        )


# ============================================================
# TABLE
# ============================================================

print()
print("=" * 90)
print("RESULT TABLE")
print("=" * 90)

print()

print(
    "Omega       Tprep      Omega*Tprep      "
    "residual(rad)       error(rad)        Z"
)

for r in results:

    print(
        f"{r['Omega']:<11.1e}"
        f"{r['Tprep']:<11.1f}"
        f"{r['x']:<17.4e}"
        f"{r['residual']:<20.6e}"
        f"{r['error']:<18.3e}"
        f"{r['Z']:+.3f}"
    )


# ============================================================
# FIT RESIDUAL VS Omega*Tprep
# ============================================================

x = np.array([
    r["x"]
    for r in results
])

y = np.array([
    r["residual"]
    for r in results
])

yerr = np.array([
    r["error"]
    for r in results
])

# Weighted linear fit
weights = 1.0 / (
    yerr**2
)

X = np.column_stack([
    np.ones_like(x),
    x
])

W = np.diag(
    weights
)

beta = np.linalg.inv(
    X.T @ W @ X
) @ (
    X.T @ W @ y
)

intercept = beta[0]
slope = beta[1]

yfit = (
    intercept
    + slope * x
)


# ============================================================
# CHI-SQUARE NULL MODEL
# ============================================================

chi2_null = np.sum(
    (y / yerr)**2
)

dof_null = (
    len(y)
)

chi2_linear = np.sum(
    ((y - yfit) / yerr)**2
)

dof_linear = (
    len(y) - 2
)


# ============================================================
# OUTPUT FIT
# ============================================================

print()
print("=" * 90)
print("SCALING FIT")
print("=" * 90)

print()

print(
    "Model:"
)

print(
    "residual = intercept + slope * "
    "(Omega*Tprep)"
)

print()

print(
    f"intercept = "
    f"{intercept:+.6e} rad"
)

print(
    f"slope = "
    f"{slope:+.6e} rad / (rad)"
)

print()

print(
    f"chi2(null)   = "
    f"{chi2_null:.3f}"
)

print(
    f"chi2(linear) = "
    f"{chi2_linear:.3f}"
)

print(
    f"dof(null)    = "
    f"{dof_null}"
)

print(
    f"dof(linear)  = "
    f"{dof_linear}"
)


# ============================================================
# ACCELERATION LIMIT
# ============================================================

abs_z = np.abs(
    y / yerr
)

best_index = np.argmax(
    abs_z
)

best = results[
    best_index
]

print()
print("=" * 90)
print("LARGEST ABSOLUTE RESIDUAL")
print("=" * 90)

print()

print(
    f"Omega = {best['Omega']:.3e}"
)

print(
    f"Tprep = {best['Tprep']:.3f}"
)

print(
    f"residual = "
    f"{best['residual']:+.6e} rad"
)

print(
    f"error = "
    f"{best['error']:.3e} rad"
)

print(
    f"Z = "
    f"{best['Z']:+.3f}"
)

print(
    f"equivalent acceleration = "
    f"{best['acc']:+.6e} +/- "
    f"{best['acc_error']:.3e} m/s^2"
)


# ============================================================
# SAVE CSV
# ============================================================

with open(
    "scaling_results.csv",
    "w"
) as f:

    f.write(
        "Omega,Tprep,OmegaTprep,"
        "standard,measured,residual,error,Z,"
        "acc,acc_error,rms_dr,rms_dv\n"
    )

    for r in results:

        f.write(
            f"{r['Omega']},"
            f"{r['Tprep']},"
            f"{r['x']},"
            f"{r['standard']},"
            f"{r['measured']},"
            f"{r['residual']},"
            f"{r['error']},"
            f"{r['Z']},"
            f"{r['acc']},"
            f"{r['acc_error']},"
            f"{r['rms_dr']},"
            f"{r['rms_dv']}\n"
        )


# ============================================================
# PLOT 1
# ============================================================

plt.figure(
    figsize=(10, 7)
)

plt.errorbar(
    x,
    y,
    yerr=yerr,
    fmt="o",
    capsize=4,
    label="simulation"
)

xx = np.linspace(
    0,
    np.max(x) * 1.05,
    300
)

plt.plot(
    xx,
    intercept + slope * xx,
    "--",
    label="weighted linear fit"
)

plt.axhline(
    0,
    color="black",
    linestyle=":",
    linewidth=1.5
)

plt.xlabel(
    r"$\Omega T_{\rm prep}$"
)

plt.ylabel(
    "Residual phase [rad]"
)

plt.title(
    "History-phase residual scaling"
)

plt.grid(
    alpha=0.25
)

plt.legend()

plt.tight_layout()

plt.savefig(
    "scaling_residual.png",
    dpi=180
)


# ============================================================
# PLOT 2: Z
# ============================================================

plt.figure(
    figsize=(10, 7)
)

zvalues = np.array([
    r["Z"]
    for r in results
])

plt.scatter(
    x,
    zvalues,
    s=55
)

plt.axhline(
    0,
    color="black",
    linestyle=":"
)

plt.axhline(
    3,
    color="red",
    linestyle="--",
    alpha=0.7
)

plt.axhline(
    -3,
    color="red",
    linestyle="--",
    alpha=0.7
)

plt.xlabel(
    r"$\Omega T_{\rm prep}$"
)

plt.ylabel(
    "Residual significance Z"
)

plt.title(
    "Statistical significance of residual"
)

plt.grid(
    alpha=0.25
)

plt.tight_layout()

plt.savefig(
    "scaling_Z.png",
    dpi=180
)


# ============================================================
# FINAL INTERPRETATION
# ============================================================

print()
print("=" * 90)
print("INTERPRETATION")
print("=" * 90)

print()

print(
    "1. alpha_H = 0."
)

print(
    "2. No artificial history-dependent signal "
    "was introduced."
)

print(
    "3. The standard action is calculated numerically "
    "from the trajectory."
)

print(
    "4. The measured phase is compared with that "
    "standard prediction."
)

print(
    "5. The residual is the quantity of interest."
)

print()

print(
    "A genuine effect would need to produce a reproducible "
    "nonzero residual AND a systematic scaling with the "
    "control parameter."
)

print()

print(
    "A random collection of residuals around zero is "
    "consistent with the standard model plus statistical noise."
)

print()
print("=" * 90)
print("DONE")
print("=" * 90)

