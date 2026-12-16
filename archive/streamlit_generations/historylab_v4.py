import math
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from scipy import stats

st.set_page_config(
    page_title="HISTORYLAB v4",
    page_icon="⚛️",
    layout="wide"
)

st.title("⚛️ HISTORYLAB v4")
st.subheader("Monte-Carlo validation of the history-dependence test")

st.markdown("""
### Главная цель v4

До поиска новой физики необходимо проверить сам статистический
pipeline.

При

\[
A_H=0
\]

распределение campaign statistic должно быть примерно

\[
Z\sim N(0,1).
\]

Только после такой проверки имеет смысл доверять значениям
вроде 2σ, 3σ и т.д.
""")


# ============================================================
# CONSTANTS
# ============================================================

LAMBDA = 780e-9
K_EFF = 4*np.pi/LAMBDA
G = 9.80665


# ============================================================
# SETTINGS
# ============================================================

st.sidebar.header("Monte-Carlo")

N_campaigns = st.sidebar.number_input(
    "Number of campaigns",
    min_value=100,
    max_value=10000,
    value=1000,
    step=100
)

N_shots = st.sidebar.number_input(
    "Shots / history",
    min_value=1000,
    max_value=2000000,
    value=100000,
    step=10000
)

seed = st.sidebar.number_input(
    "Master seed",
    min_value=0,
    max_value=999999999,
    value=7319
)

st.sidebar.header("Noise")

phase_noise = st.sidebar.number_input(
    "Phase noise / shot",
    min_value=0.0,
    max_value=1.0,
    value=1e-6,
    format="%.3e"
)

acc_noise = st.sidebar.number_input(
    "Acceleration noise / shot",
    min_value=0.0,
    max_value=1e-3,
    value=1e-8,
    format="%.3e"
)

st.sidebar.header("State matching")

dx_rms = st.sidebar.number_input(
    "RMS Δr (m)",
    min_value=0.0,
    max_value=1e-4,
    value=1e-10,
    format="%.3e"
)

dv_rms = st.sidebar.number_input(
    "RMS Δv (m/s)",
    min_value=0.0,
    max_value=1e-4,
    value=1e-11,
    format="%.3e"
)

st.sidebar.header("Systematics")

gamma = st.sidebar.number_input(
    "Gravity gradient Γ",
    min_value=0.0,
    max_value=1e-3,
    value=3e-6,
    format="%.3e"
)

omega_res = st.sidebar.number_input(
    "Residual rotation",
    min_value=-1e-2,
    max_value=1e-2,
    value=0.0,
    format="%.3e"
)

st.sidebar.header("Positive controls")

run_control = st.sidebar.checkbox(
    "Run blind positive controls",
    True
)

run = st.sidebar.button(
    "🚀 RUN v4",
    use_container_width=True
)


# ============================================================
# CAMPAIGN GRID
# ============================================================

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

TFREES = np.array([
    0.5,
    1.0,
    2.0,
    4.0
])


# ============================================================
# STANDARD MODEL
# ============================================================

def standard_phase(
    o1,
    o2,
    tp,
    tf,
    dx,
    dv
):

    phi_g = K_EFF * G * tf**2

    phi_dx = (
        K_EFF *
        gamma *
        dx *
        tf**2
    )

    phi_dv = (
        K_EFF *
        gamma *
        dv *
        tf**3
    )

    phi_rot = (
        2 *
        K_EFF *
        omega_res *
        dv *
        tf**2
    )

    phi_prep = (
        K_EFF *
        (o1 + o2) *
        tp *
        tf *
        0.5
    )

    return (
        phi_g +
        phi_dx +
        phi_dv +
        phi_rot +
        phi_prep
    )


# ============================================================
# FAST SINGLE POINT
# ============================================================

def point_contrast(
    rng,
    N,
    omega,
    tp,
    tf,
    injected_A
):

    histories = [
        (+omega, +omega, 0.0),
        (+omega, -omega, +1.0),
        (-omega, +omega, -1.0),
        (-omega, -omega, 0.0)
    ]

    residuals = []

    sigma_single = math.sqrt(
        phase_noise**2 +
        (
            K_EFF *
            acc_noise *
            tf**2
        )**2
    )

    sigma_mean = (
        sigma_single /
        math.sqrt(N)
    )

    for o1, o2, sign in histories:

        dx = rng.normal(
            0,
            dx_rms
        )

        dv = rng.normal(
            0,
            dv_rms
        )

        standard_phase(
            o1,
            o2,
            tp,
            tf,
            dx,
            dv
        )

        history_signal = (
            injected_A *
            omega *
            tp *
            sign
        )

        residual = (
            history_signal +
            rng.normal(
                0,
                sigma_mean
            )
        )

        residuals.append(
            residual
        )

    contrast = (
        residuals[1] -
        residuals[2]
    )

    error = (
        math.sqrt(2) *
        sigma_mean
    )

    z = contrast / error

    return (
        contrast,
        error,
        z
    )


# ============================================================
# ONE CAMPAIGN
# ============================================================

def run_campaign(
    rng,
    injected_A=0.0
):

    weighted_num = 0.0
    weighted_den = 0.0

    all_contrasts = []
    all_errors = []
    all_x = []

    for omega in OMEGAS:

        for tp in TPREPS:

            for tf in TFREES:

                C, E, Z = point_contrast(
                    rng,
                    N_shots,
                    omega,
                    tp,
                    tf,
                    injected_A
                )

                weight = 1/E**2

                weighted_num += (
                    C * weight
                )

                weighted_den += weight

                all_contrasts.append(C)
                all_errors.append(E)

                all_x.append(
                    omega * tp
                )

    Cmean = (
        weighted_num /
        weighted_den
    )

    Emean = (
        1 /
        math.sqrt(weighted_den)
    )

    Z = Cmean/Emean

    return (
        Cmean,
        Emean,
        Z,
        np.array(all_contrasts),
        np.array(all_errors),
        np.array(all_x)
    )


# ============================================================
# RUN
# ============================================================

if run:

    rng = np.random.default_rng(
        int(seed)
    )

    null_Z = []
    null_C = []

    progress = st.progress(0.0)

    for i in range(
        int(N_campaigns)
    ):

        C, E, Z, _, _, _ = run_campaign(
            rng,
            0.0
        )

        null_C.append(C)
        null_Z.append(Z)

        if i % 10 == 0:

            progress.progress(
                (i+1)/N_campaigns
            )

    null_Z = np.array(
        null_Z
    )

    null_C = np.array(
        null_C
    )

    st.session_state["null_Z"] = null_Z
    st.session_state["null_C"] = null_C

    # --------------------------------------------------------
    # POSITIVE CONTROL
    # --------------------------------------------------------

    controls = []

    if run_control:

        hidden_amplitudes = np.array([
            1e-7,
            3e-7,
            1e-6,
            3e-6,
            1e-5,
            3e-5,
            1e-4
        ])

        for A in hidden_amplitudes:

            vals = []

            for j in range(20):

                C, E, Z, _, _, _ = (
                    run_campaign(
                        rng,
                        A
                    )
                )

                vals.append(
                    C
                )

            vals = np.array(vals)

            # Recover A from weighted campaign mean.
            # Effective <Omega*Tprep> is calculated from grid.
            xbar = np.mean(
                [
                    o*tp
                    for o in OMEGAS
                    for tp in TPREPS
                ]
            )

            Arec = (
                np.mean(vals) /
                xbar
            )

            controls.append({
                "A_injected": A,
                "A_recovered": Arec,
                "ratio": (
                    Arec/A
                    if A != 0
                    else np.nan
                )
            })

        controls = pd.DataFrame(
            controls
        )

    else:

        controls = pd.DataFrame()

    st.session_state["controls"] = controls


# ============================================================
# RESULTS
# ============================================================

if "null_Z" not in st.session_state:

    st.info(
        "Нажми RUN v4 для запуска Monte-Carlo validation."
    )

else:

    Z = st.session_state["null_Z"]
    C = st.session_state["null_C"]
    controls = st.session_state["controls"]

    st.header(
        "1. NULL DISTRIBUTION"
    )

    mean_Z = np.mean(Z)
    std_Z = np.std(
        Z,
        ddof=1
    )

    skew_Z = stats.skew(Z)
    kurt_Z = stats.kurtosis(Z)

    p_normal = stats.normaltest(Z).pvalue

    c1,c2,c3,c4,c5 = st.columns(5)

    c1.metric(
        "Campaigns",
        len(Z)
    )

    c2.metric(
        "Mean Z",
        f"{mean_Z:+.4f}"
    )

    c3.metric(
        "RMS Z",
        f"{std_Z:.4f}"
    )

    c4.metric(
        "Skew",
        f"{skew_Z:+.4f}"
    )

    c5.metric(
        "Normality p",
        f"{p_normal:.4f}"
    )

    st.markdown("""
### Идеальный результат

Для хорошо калиброванного null pipeline ожидаем:

\[
\langle Z\rangle\approx0
\]

и

\[
{\rm RMS}(Z)\approx1.
\]
""")

    if (
        abs(mean_Z) < 0.05
        and
        0.9 < std_Z < 1.1
    ):

        st.success(
            "STATISTICAL CALIBRATION: PASS"
        )

    else:

        st.warning(
            "STATISTICAL CALIBRATION: INVESTIGATE"
        )


    # ========================================================
    # TAIL RATES
    # ========================================================

    st.header(
        "2. FALSE-POSITIVE RATES"
    )

    thresholds = [
        1,
        2,
        3
    ]

    rows = []

    expected = {
        1: 0.3173,
        2: 0.0455,
        3: 0.0027
    }

    for t in thresholds:

        observed = np.mean(
            np.abs(Z) >= t
        )

        rows.append({
            "threshold_sigma": t,
            "observed": observed,
            "Gaussian_expected": expected[t],
            "ratio": (
                observed/expected[t]
                if expected[t] > 0
                else np.nan
            )
        })

    tail_df = pd.DataFrame(
        rows
    )

    st.dataframe(
        tail_df,
        use_container_width=True,
        hide_index=True
    )


    # ========================================================
    # COVERAGE
    # ========================================================

    st.header(
        "3. COVERAGE"
    )

    coverage = []

    for t in [
        1,
        2,
        3
    ]:

        inside = np.mean(
            np.abs(Z) < t
        )

        expected_cov = (
            1 -
            expected[t]
        )

        coverage.append({
            "interval": f"±{t}σ",
            "observed_coverage": inside,
            "Gaussian_expected": expected_cov
        })

    coverage_df = pd.DataFrame(
        coverage
    )

    st.dataframe(
        coverage_df,
        use_container_width=True,
        hide_index=True
    )


    # ========================================================
    # HISTOGRAM
    # ========================================================

    st.header(
        "4. Z DISTRIBUTION"
    )

    fig = go.Figure()

    fig.add_trace(
        go.Histogram(
            x=Z,
            histnorm="probability density",
            nbinsx=35,
            name="Monte-Carlo"
        )
    )

    xx = np.linspace(
        -4,
        4,
        500
    )

    yy = (
        np.exp(
            -xx**2/2
        ) /
        math.sqrt(2*math.pi)
    )

    fig.add_trace(
        go.Scatter(
            x=xx,
            y=yy,
            mode="lines",
            name="N(0,1)",
            line=dict(
                width=3
            )
        )
    )

    fig.add_vline(
        x=0,
        line_dash="dash"
    )

    fig.add_vline(
        x=3,
        line_dash="dot",
        line_color="red"
    )

    fig.add_vline(
        x=-3,
        line_dash="dot",
        line_color="red"
    )

    fig.update_layout(
        xaxis_title="Campaign Z",
        yaxis_title="Density",
        height=550
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


    # ========================================================
    # Q-Q
    # ========================================================

    st.header(
        "5. Q-Q PLOT"
    )

    theoretical, ordered = stats.probplot(
        Z,
        dist="norm",
        fit=False
    )

    fig2 = go.Figure()

    fig2.add_trace(
        go.Scatter(
            x=theoretical,
            y=ordered,
            mode="markers",
            name="Monte-Carlo"
        )
    )

    qmin = min(
        theoretical.min(),
        ordered.min()
    )

    qmax = max(
        theoretical.max(),
        ordered.max()
    )

    fig2.add_trace(
        go.Scatter(
            x=[qmin,qmax],
            y=[qmin,qmax],
            mode="lines",
            name="ideal Gaussian"
        )
    )

    fig2.update_layout(
        xaxis_title="Theoretical normal quantile",
        yaxis_title="Observed quantile",
        height=500
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )


    # ========================================================
    # EXTREMES
    # ========================================================

    st.header(
        "6. EXTREMES"
    )

    max_abs_Z = np.max(
        np.abs(Z)
    )

    idx = np.argmax(
        np.abs(Z)
    )

    st.metric(
        "Maximum |Z|",
        f"{max_abs_Z:.4f}"
    )

    st.write(
        f"Campaign #{idx+1} produced "
        f"Z = {Z[idx]:+.4f}"
    )

    st.info("""
Важно: даже при идеальном null распределении отдельные кампании
могут давать 2σ или даже 3σ. Поэтому поиск максимального Z после
просмотра большого количества запусков является опасной процедурой.
""")


    # ========================================================
    # POSITIVE CONTROLS
    # ========================================================

    if len(controls) > 0:

        st.header(
            "7. BLIND POSITIVE CONTROLS"
        )

        st.dataframe(
            controls,
            use_container_width=True,
            hide_index=True
        )

        fig3 = go.Figure()

        fig3.add_trace(
            go.Scatter(
                x=controls.A_injected,
                y=controls.A_recovered,
                mode="markers+lines",
                name="Recovered"
            )
        )

        amin = controls.A_injected.min()
        amax = controls.A_injected.max()

        fig3.add_trace(
            go.Scatter(
                x=[amin,amax],
                y=[amin,amax],
                mode="lines",
                name="Ideal recovery",
                line=dict(
                    dash="dash"
                )
            )
        )

        fig3.update_layout(
            xaxis_title="Injected A",
            yaxis_title="Recovered A",
            xaxis_type="log",
            yaxis_type="log",
            height=500
        )

        st.plotly_chart(
            fig3,
            use_container_width=True
        )


    # ========================================================
    # SCIENTIFIC DECISION
    # ========================================================

    st.header(
        "8. DECISION"
    )

    if (
        abs(mean_Z) < 0.05
        and
        0.9 < std_Z < 1.1
        and
        np.mean(np.abs(Z)>3) < 0.01
    ):

        st.success("""
NULL PIPELINE CALIBRATED.

Статистический pipeline ведёт себя приблизительно так,
как ожидается при отсутствии history-dependent signal.

Это необходимое условие для дальнейшего физического теста.
""")

    else:

        st.warning("""
PIPELINE REQUIRES INVESTIGATION.

До физической интерпретации необходимо понять,
почему null distribution отличается от ожидаемой.
""")


    # ========================================================
    # EXPORT
    # ========================================================

    report = f"""
HISTORYLAB v4
===============================

Monte-Carlo campaigns:
{len(Z)}

Null hypothesis:
A_H = 0

Mean Z:
{mean_Z:.10e}

Std Z:
{std_Z:.10e}

Skew:
{skew_Z:.10e}

Kurtosis:
{kurt_Z:.10e}

Normality p:
{p_normal:.10e}

Fraction |Z| > 1:
{np.mean(np.abs(Z)>1):.10e}

Fraction |Z| > 2:
{np.mean(np.abs(Z)>2):.10e}

Fraction |Z| > 3:
{np.mean(np.abs(Z)>3):.10e}

Maximum |Z|:
{max_abs_Z:.10e}

INTERPRETATION:
This is a statistical validation of the numerical pipeline.
It is not evidence for or against new physics.
"""

    st.header(
        "9. EXPORT"
    )

    st.download_button(
        "⬇️ Download v4 report",
        report,
        file_name="historylab_v4_report.txt",
        mime="text/plain"
    )

    st.download_button(
        "⬇️ Download Z distribution",
        pd.DataFrame({
            "Z": Z,
            "C": C
        }).to_csv(index=False).encode(),
        file_name="historylab_v4_null_distribution.csv",
        mime="text/csv"
    )
