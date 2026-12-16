import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.status import classify_status  # path bootstrap above

# ============================================================
# HISTORY EXPERIMENT — FINAL PROTOCOL v1
# ============================================================

st.set_page_config(
    page_title="History Dependence — Final Experiment",
    page_icon="⚛️",
    layout="wide"
)

st.title("⚛️ HISTORY DEPENDENCE — FINAL EXPERIMENT v1")
st.caption(
    "Финальный протокол проверки зависимости свободной динамики "
    "от истории подготовки после выравнивания текущего состояния."
)

# ============================================================
# CONSTANTS
# ============================================================

G = 9.80665
LAMBDA = 780e-9
K_EFF = 4*np.pi/LAMBDA

# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header("Experimental parameters")

N = st.sidebar.number_input(
    "Shots per condition",
    min_value=100,
    max_value=10_000_000,
    value=100_000,
    step=10_000
)

sigma_phase = st.sidebar.number_input(
    "Phase noise / shot [rad]",
    min_value=1e-12,
    max_value=1.0,
    value=1e-6,
    format="%.3e"
)

T_free = st.sidebar.number_input(
    "Free evolution T [s]",
    min_value=0.01,
    max_value=100.0,
    value=2.0
)

Omega = st.sidebar.number_input(
    "Reference |Omega| [rad/s]",
    min_value=1e-8,
    max_value=1.0,
    value=1e-3,
    format="%.3e"
)

Tprep = st.sidebar.number_input(
    "Reference Tprep [s]",
    min_value=0.01,
    max_value=1000.0,
    value=10.0
)

st.sidebar.header("State matching")

dr = st.sidebar.number_input(
    "Residual Δr RMS [m]",
    min_value=0.0,
    max_value=1e-2,
    value=1e-10,
    format="%.3e"
)

dv = st.sidebar.number_input(
    "Residual Δv RMS [m/s]",
    min_value=0.0,
    max_value=1e-2,
    value=1e-11,
    format="%.3e"
)

dg = st.sidebar.number_input(
    "Residual gravity-gradient [s^-2]",
    min_value=0.0,
    max_value=1e-3,
    value=1e-6,
    format="%.3e"
)

st.sidebar.header("Systematics")

laser_sys = st.sidebar.number_input(
    "Laser systematic [rad]",
    min_value=0.0,
    max_value=1.0,
    value=1e-7,
    format="%.3e"
)

mag_sys = st.sidebar.number_input(
    "Magnetic systematic [rad]",
    min_value=0.0,
    max_value=1.0,
    value=1e-7,
    format="%.3e"
)

rotation_sys = st.sidebar.number_input(
    "Residual rotation systematic [rad]",
    min_value=0.0,
    max_value=1.0,
    value=1e-7,
    format="%.3e"
)

run = st.sidebar.button(
    "RUN FINAL ANALYSIS",
    type="primary",
    use_container_width=True
)

# ============================================================
# PHYSICS FUNCTIONS
# ============================================================

def standard_phase_from_acceleration(a, T):
    """
    Mach-Zehnder atom interferometer:
        phi = k_eff * a * T^2
    """
    return K_EFF * a * T**2


def equivalent_acceleration(phi, T):
    return phi / (K_EFF * T**2)


def state_matching_systematic(dr, dv, dg, T):
    """
    Conservative first-order estimate of differential
    acceleration caused by initial position/velocity mismatch
    in a gravity-gradient field.

    This is a bookkeeping model, not a claim that this is
    the complete laboratory systematic.
    """
    a_r = dg * dr
    a_v = dg * dv * T

    return a_r + a_v


def combine_uncertainties(*values):
    values = np.asarray(values, dtype=float)
    return np.sqrt(np.sum(values**2))


# ============================================================
# EXPERIMENTAL DESIGN
# ============================================================

st.header("1. Experimental hypothesis")

st.markdown(
    r"""
### Null hypothesis

\[
H_0:\quad X_A(t_0)=X_B(t_0)
\Rightarrow
X_A(t)=X_B(t)
\]

при одинаковых внешних условиях.

### Alternative

\[
H_1:\quad
X_A(t_0)=X_B(t_0),
\qquad
X_A(t)\neq X_B(t)
\]

после удаления всех известных стандартных вкладов.
"""
)

st.info(
    "В финальном анализе искусственный history-сигнал НЕ вводится. "
    "Никакого alpha_H здесь нет."
)

# ============================================================
# STATE VECTOR
# ============================================================

st.header("2. Required state matching")

state_table = pd.DataFrame({
    "Quantity": [
        "Position x",
        "Position y",
        "Position z",
        "Velocity vx",
        "Velocity vy",
        "Velocity vz",
        "Temperature",
        "Internal state",
        "Residual rotation",
        "External fields"
    ],
    "Required": [
        "matched",
        "matched",
        "matched",
        "matched",
        "matched",
        "matched",
        "matched",
        "identical",
        "characterized",
        "identical"
    ]
})

st.dataframe(
    state_table,
    use_container_width=True,
    hide_index=True
)

# ============================================================
# MAIN MEASUREMENT MODEL
# ============================================================

st.header("3. Measurement model")

sigma_stat = sigma_phase / np.sqrt(N)

# Differential phase noise from two independent measurements
sigma_diff = np.sqrt(2.0) * sigma_stat

# +Omega / -Omega odd combination:
# D_odd = (phi_plus - phi_minus)/2
sigma_odd = sigma_diff / 2.0

# Systematic phase budget
gradient_acc = state_matching_systematic(
    dr, dv, dg, T_free
)

gradient_phase = standard_phase_from_acceleration(
    gradient_acc,
    T_free
)

sigma_total = combine_uncertainties(
    sigma_odd,
    laser_sys,
    mag_sys,
    rotation_sys,
    gradient_phase
)

columns = st.columns(4)

columns[0].metric(
    "Statistical phase error",
    f"{sigma_odd:.3e} rad"
)

columns[1].metric(
    "Gradient systematic",
    f"{gradient_phase:.3e} rad"
)

columns[2].metric(
    "Total phase uncertainty",
    f"{sigma_total:.3e} rad"
)

columns[3].metric(
    "Equivalent acceleration",
    f"{equivalent_acceleration(sigma_total, T_free):.3e} m/s²"
)

# ============================================================
# CONTROL CONDITIONS
# ============================================================

st.header("4. Required measurement set")

conditions = pd.DataFrame({
    "Condition": [
        "+Omega",
        "-Omega",
        "0",
        "Channel swap +Omega/-Omega",
        "Channel swap -Omega/+Omega",
        "0 / 0"
    ],
    "Purpose": [
        "history reversal",
        "history reversal",
        "null control",
        "channel systematic",
        "channel systematic",
        "zero-history control"
    ]
})

st.dataframe(
    conditions,
    use_container_width=True,
    hide_index=True
)

# ============================================================
# INPUT MEASUREMENTS
# ============================================================

st.header("5. Enter experimental phases")

st.caption(
    "После реального эксперимента сюда вводятся средние фазы. "
    "Сейчас поля можно оставить нулевыми для проверки pipeline."
)

phi_plus = st.number_input(
    "phi(+Omega) [rad]",
    value=0.0,
    format="%.12e"
)

phi_minus = st.number_input(
    "phi(-Omega) [rad]",
    value=0.0,
    format="%.12e"
)

phi_zero = st.number_input(
    "phi(0) [rad]",
    value=0.0,
    format="%.12e"
)

# Standard prediction supplied by the user/standard model.
standard_plus = st.number_input(
    "Standard prediction +Omega [rad]",
    value=0.0,
    format="%.12e"
)

standard_minus = st.number_input(
    "Standard prediction -Omega [rad]",
    value=0.0,
    format="%.12e"
)

# ============================================================
# RESIDUAL ANALYSIS
# ============================================================

st.header("6. Final residual test")

measured_odd = (
    phi_plus - phi_minus
) / 2.0

standard_odd = (
    standard_plus - standard_minus
) / 2.0

residual = (
    measured_odd -
    standard_odd
)

Z = (
    residual / sigma_total
    if sigma_total > 0
    else 0.0
)

acc_residual = equivalent_acceleration(
    residual,
    T_free
)

acc_error = equivalent_acceleration(
    sigma_total,
    T_free
)

result = pd.DataFrame({
    "quantity": [
        "Measured odd phase",
        "Standard odd phase",
        "Residual",
        "Total uncertainty",
        "Z",
        "Equivalent acceleration",
        "Acceleration uncertainty"
    ],
    "value": [
        measured_odd,
        standard_odd,
        residual,
        sigma_total,
        Z,
        acc_residual,
        acc_error
    ]
})

st.dataframe(
    result,
    use_container_width=True,
    hide_index=True
)

# ============================================================
# INTERPRETATION
# ============================================================

st.subheader("Interpretation")

# Canonical status machine (core/status.py) — single source of truth
# shared with historylab.py and core/analyze.py.
sigma_systematic = combine_uncertainties(
    laser_sys,
    mag_sys,
    rotation_sys,
    gradient_phase
)

status = classify_status(
    residual,
    sigma_total,
    sigma_systematic
)

if status == "NULL_COMPATIBLE":

    st.success(
        f"RESULT CONSISTENT WITH NULL: Z = {Z:+.3f}σ"
    )

elif status == "INTERESTING_BUT_NOT_SIGNIFICANT":

    st.warning(
        f"INTERESTING BUT NOT DISCOVERY: Z = {Z:+.3f}σ"
    )

elif status == "CANDIDATE_ANOMALY":

    st.error(
        f"ANOMALOUS RESIDUAL: Z = {Z:+.3f}σ"
    )

else:  # NULL_CONTROL / INVALID_UNCERTAINTY / SYSTEMATICS_DOMINATE

    st.info(
        f"STATUS: {status} — Z = {Z:+.3f}σ; "
        "review the uncertainty budget before any interpretation."
    )

st.markdown(
    r"""
**Важно:** даже большой \(Z\) сам по себе не является доказательством
новой физики. Необходимы воспроизводимость, reversal tests,
channel swaps и полный контроль систематик.
"""
)

# ============================================================
# ODD / EVEN
# ============================================================

st.header("7. Odd / even decomposition")

measured_even = (
    phi_plus + phi_minus
) / 2.0

standard_even = (
    standard_plus + standard_minus
) / 2.0

residual_even = (
    measured_even -
    standard_even
)

odd_even = pd.DataFrame({
    "component": [
        "Measured odd",
        "Standard odd",
        "Residual odd",
        "Measured even",
        "Standard even",
        "Residual even"
    ],
    "phase_rad": [
        measured_odd,
        standard_odd,
        residual,
        measured_even,
        standard_even,
        residual_even
    ]
})

st.dataframe(
    odd_even,
    use_container_width=True,
    hide_index=True
)

# ============================================================
# SCALING PLAN
# ============================================================

st.header("8. Scaling campaign")

scaling = []

for omega in [
    1e-4,
    3e-4,
    1e-3,
    3e-3,
    1e-2
]:
    for tp in [
        2.0,
        5.0,
        10.0,
        20.0
    ]:
        scaling.append({
            "Omega": omega,
            "Tprep": tp,
            "Omega*Tprep": omega*tp
        })

scaling_df = pd.DataFrame(
    scaling
)

st.dataframe(
    scaling_df,
    use_container_width=True,
    hide_index=True
)

st.markdown(
    """
В реальном эксперименте residual для каждой строки должен
быть рассчитан независимо. После этого сравниваются модели:

- constant
- Ω
- Ω²
- Ω·Tprep
- Ω·f(Tprep)

Никакая из них не должна быть объявлена заранее «истинной».
Выбор производится после предварительно зарегистрированного
набора моделей.
"""
)

# ============================================================
# SYSTEMATIC BUDGET
# ============================================================

st.header("9. Systematic-error budget")

budget = pd.DataFrame({
    "Source": [
        "Statistical",
        "Initial position / velocity + gravity gradient",
        "Laser",
        "Magnetic",
        "Residual rotation"
    ],
    "Phase uncertainty [rad]": [
        sigma_odd,
        gradient_phase,
        laser_sys,
        mag_sys,
        rotation_sys
    ]
})

budget["Variance fraction"] = (
    budget["Phase uncertainty [rad]"]**2
    /
    np.sum(
        budget["Phase uncertainty [rad]"]**2
    )
)

st.dataframe(
    budget,
    use_container_width=True,
    hide_index=True
)

fig = go.Figure(
    go.Bar(
        x=budget["Source"],
        y=budget["Phase uncertainty [rad]"]
    )
)

fig.update_layout(
    yaxis_type="log",
    height=450,
    yaxis_title="Phase uncertainty [rad]"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# ============================================================
# DECISION TREE
# ============================================================

st.header("10. Decision tree")

decision = [
    ("Residual compatible with zero", "Report null result / upper limit"),
    ("Residual nonzero", "Check reversal"),
    ("Reversal survives", "Check channel swap"),
    ("Channel swap survives", "Check scaling"),
    ("Scaling reproducible", "Full systematic audit"),
    ("All controls pass", "Independent replication"),
    ("Independent replication passes", "Consider extended physical model")
]

decision_df = pd.DataFrame(
    decision,
    columns=["Stage", "Required action"]
)

st.dataframe(
    decision_df,
    use_container_width=True,
    hide_index=True
)

# ============================================================
# UPPER LIMIT
# ============================================================

st.header("11. Null-result upper limit")

CL_Z = 1.96

upper_phase = (
    abs(residual)
    + CL_Z*sigma_total
)

upper_acc = equivalent_acceleration(
    upper_phase,
    T_free
)

c1, c2 = st.columns(2)

c1.metric(
    "Approx. 95% phase bound",
    f"{upper_phase:.3e} rad"
)

c2.metric(
    "Approx. 95% acceleration bound",
    f"{upper_acc:.3e} m/s²"
)

# ============================================================
# FINAL REPORT
# ============================================================

st.header("12. Final report")

now = datetime.now().isoformat()

report = f"""
HISTORY DEPENDENCE EXPERIMENT
FINAL PROTOCOL v1
===============================================

Date:
{now}

HYPOTHESIS
----------
H0:
Identical current state + identical external conditions
imply identical subsequent dynamics.

H1:
A reproducible residual remains after complete standard
prediction and systematic corrections.

EXPERIMENT
----------
Omega = {Omega:.12e} rad/s
Tprep = {Tprep:.6f} s
Tfree = {T_free:.6f} s
N = {N}

STATE MATCHING
--------------
RMS dr = {dr:.12e} m
RMS dv = {dv:.12e} m/s
gravity gradient = {dg:.12e} s^-2

PHASE MEASUREMENTS
------------------
phi(+Omega) = {phi_plus:.12e}
phi(-Omega) = {phi_minus:.12e}
phi(0)      = {phi_zero:.12e}

STANDARD MODEL
--------------
standard(+Omega) = {standard_plus:.12e}
standard(-Omega) = {standard_minus:.12e}

RESULT
------
measured odd = {measured_odd:.12e}
standard odd = {standard_odd:.12e}

RESIDUAL
--------
R = {residual:.12e} rad
sigma = {sigma_total:.12e} rad
Z = {Z:.12e}
status = {status}

Equivalent acceleration
-----------------------
a_residual = {acc_residual:.12e} m/s^2
sigma_a    = {acc_error:.12e} m/s^2

SYSTEMATICS
-----------
laser = {laser_sys:.12e} rad
magnetic = {mag_sys:.12e} rad
rotation = {rotation_sys:.12e} rad
gradient = {gradient_phase:.12e} rad

95 PERCENT UPPER LIMIT
----------------------
phase = {upper_phase:.12e} rad
acceleration = {upper_acc:.12e} m/s^2

IMPORTANT
---------
No artificial alpha_H was used.
No history signal was injected.
The null hypothesis is residual = 0.

A nonzero residual is NOT by itself evidence of new physics.
Reversal, channel-swap, scaling, systematic and independent
replication tests are required.
"""

st.text_area(
    "Copyable scientific report",
    report,
    height=500
)

st.download_button(
    "⬇️ DOWNLOAD FINAL REPORT",
    report,
    file_name="history_experiment_final_report.txt",
    mime="text/plain",
    use_container_width=True
)

st.download_button(
    "⬇️ DOWNLOAD PROTOCOL CSV",
    scaling_df.to_csv(index=False).encode(),
    file_name="history_experiment_scaling_protocol.csv",
    mime="text/csv",
    use_container_width=True
)

# ============================================================
# FINAL STATUS
# ============================================================

st.header("13. Final status")

st.success(
    "FINAL PROTOCOL READY — дальнейшее моделирование не требуется "
    "для проверки самой гипотезы. Следующий шаг — реальные "
    "экспериментальные данные или экспериментальная реализация."
)

st.warning(
    "Перед публикацией реальные значения систематических ошибок "
    "должны быть получены из конкретной экспериментальной установки, "
    "а не приняты из этого интерфейса."
)
