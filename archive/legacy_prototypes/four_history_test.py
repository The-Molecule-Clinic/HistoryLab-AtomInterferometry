import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# FOUR-HISTORY TEST
# ============================================================

rng = np.random.default_rng(20260915)

# ------------------------------------------------------------
# PARAMETERS
# ------------------------------------------------------------

T = 2.0
Tprep = 10.0

Omega = 1e-3

k_eff = 1.6e7

sigma_phase = 1e-4

# Number of paired measurements
N = 1_000_000

# ============================================================
# IMPORTANT
# ============================================================
#
# alpha_H = 0
#
# Здесь НЕТ искусственного history-dependent acceleration.
#
# Мы проверяем только стандартную модель + measurement noise.
#
# ============================================================

alpha_H = 0.0


# ============================================================
# HISTORY LABELS
# ============================================================

histories = [
    "+",
    "-",
    "+-",
    "-+"
]


# ============================================================
# STANDARD ROTATION HISTORY
# ============================================================

def history_integral(label):

    # --------------------------------------------------------
    # Условный интегральный показатель вращательной истории.
    #
    # Для симметричных историй стандартная механика не должна
    # оставлять независимого "памятного" параметра после reset.
    # --------------------------------------------------------

    if label == "+":
        return +Omega * Tprep

    if label == "-":
        return -Omega * Tprep

    if label == "+-":
        return 0.0

    if label == "-+":
        return 0.0

    raise ValueError(label)


# ============================================================
# COMPENSATION
# ============================================================
#
# После каждой истории:
#
# r -> common r
# v -> common v
#
# Поэтому дальнейшая стандартная динамика идентична.
# ============================================================

def standard_phase(N):

    # Общая фаза от гравитации.
    #
    # Для сравнения историй она одинакова.

    g = 9.81

    common_phase = (
        -k_eff
        * g
        * T**2
    )

    noise = rng.normal(
        0.0,
        sigma_phase,
        N
    )

    return common_phase + noise


# ============================================================
# GENERATE DATA
# ============================================================

data = {}

for h in histories:

    data[h] = standard_phase(N)


# ============================================================
# DIRECT HISTORY COMPARISONS
# ============================================================

def compare(a, b):

    d = (
        data[a]
        - data[b]
    )

    mean = np.mean(d)

    error = (
        np.std(
            d,
            ddof=1
        )
        / np.sqrt(N)
    )

    z = mean / error

    return mean, error, z


print()
print("=" * 80)
print("FOUR-HISTORY TEST")
print("=" * 80)

print()
print("N =", f"{N:,}")
print("Omega =", Omega)
print("Tprep =", Tprep)
print("alpha_H =", alpha_H)

print()
print("=" * 80)
print("PAIRWISE COMPARISONS")
print("=" * 80)

pairs = [
    ("+", "-"),
    ("+-", "-+"),
    ("+", "+-"),
    ("-", "-+")
]

results = []

for a, b in pairs:

    mean, error, z = compare(a, b)

    results.append([
        a,
        b,
        mean,
        error,
        z
    ])

    print(
        f"{a:>2} vs {b:<2}   "
        f"Delta_phi={mean:+.6e}   "
        f"error={error:.3e}   "
        f"Z={z:+.3f}"
    )


# ============================================================
# CONVERT TO EQUIVALENT ACCELERATION
# ============================================================

scale = k_eff * T**2

print()
print("=" * 80)
print("EQUIVALENT ACCELERATION")
print("=" * 80)

for a, b, mean, error, z in results:

    acc = (
        mean / scale
    )

    acc_error = (
        error / scale
    )

    print(
        f"{a:>2} vs {b:<2}   "
        f"{acc:+.6e} +/- "
        f"{acc_error:.3e} m/s^2"
    )


# ============================================================
# PERMUTATION TEST
# ============================================================
#
# Главная идея:
#
# если реальная принадлежность измерения к истории имеет
# значение, перемешивание labels должно уничтожить эффект.
#
# ============================================================

print()
print("=" * 80)
print("PERMUTATION TEST")
print("=" * 80)

# Используем сравнение + против -
real_difference = (
    np.mean(data["+"])
    - np.mean(data["-"])
)

combined = np.concatenate([
    data["+"],
    data["-"]
])

labels = np.array(
    [0] * N + [1] * N
)

n_permutations = 500

permutation_values = np.empty(
    n_permutations
)

for i in range(
    n_permutations
):

    shuffled = rng.permutation(
        labels
    )

    group0 = combined[
        shuffled == 0
    ]

    group1 = combined[
        shuffled == 1
    ]

    permutation_values[i] = (
        np.mean(group0)
        - np.mean(group1)
    )

p_value = (
    np.mean(
        np.abs(permutation_values)
        >= abs(real_difference)
    )
)

print()
print(
    f"Real difference = "
    f"{real_difference:.6e} rad"
)

print(
    f"Permutation p-value = "
    f"{p_value:.4f}"
)


# ============================================================
# ORDER / HISTORY CONTRAST
# ============================================================
#
# Проверяем:
#
# [+] - [-]
#
# против
#
# [+-] - [-+]
#
# ============================================================

mean_plus_minus = np.mean(
    data["+"]
) - np.mean(
    data["-"]
)

mean_switch = np.mean(
    data["+-"]
) - np.mean(
    data["-+"]
)

contrast = (
    mean_plus_minus
    - mean_switch
)

print()
print("=" * 80)
print("HISTORY CONTRAST")
print("=" * 80)

print(
    f"(+ - -) - (+- - -+) = "
    f"{contrast:.6e} rad"
)

print(
    f"Equivalent acceleration = "
    f"{contrast / scale:.6e} m/s^2"
)


# ============================================================
# HISTOGRAM
# ============================================================

plt.figure(
    figsize=(10, 6)
)

plt.hist(
    permutation_values,
    bins=50,
    alpha=0.75,
    label="permuted labels"
)

plt.axvline(
    real_difference,
    color="red",
    linewidth=2,
    label="real + vs -"
)

plt.axvline(
    -real_difference,
    color="red",
    linewidth=2
)

plt.xlabel(
    "Mean phase difference [rad]"
)

plt.ylabel(
    "Count"
)

plt.title(
    "Permutation test: does history label matter?"
)

plt.legend()

plt.grid(
    alpha=0.25
)

plt.tight_layout()

plt.savefig(
    "permutation_test.png",
    dpi=160
)

plt.show()


# ============================================================
# FINAL INTERPRETATION
# ============================================================

print()
print("=" * 80)
print("CONTROL INTERPRETATION")
print("=" * 80)

print()
print(
    "alpha_H = 0, therefore no artificial "
    "history-dependent signal was injected."
)

print()
print(
    "После компенсации r и v стандартная модель "
    "не содержит переменной, которая хранит знак "
    "предыдущей истории."
)

print()
print(
    "Поэтому статистически значимый устойчивый "
    "history contrast отсутствовать не должен."
)

print()
print(
    "Если результат близок к нулю, это подтверждает "
    "контрольную модель."
)

print()
print(
    "Если появится устойчивый эффект, сначала нужно "
    "исключить ошибку модели или статистический артефакт."
)

print()
print("=" * 80)
print("DONE")
print("=" * 80)

