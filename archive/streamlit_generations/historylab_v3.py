import math, json, urllib.request
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="HISTORYLAB v3",
    page_icon="⚛️",
    layout="wide"
)

# ============================================================
# HISTORYLAB v3
# Blind campaign for history-dependent dynamics
#
# IMPORTANT:
# This is a numerical methodology model.
# It is NOT a physical prediction of a real atom interferometer.
# ============================================================

st.title("⚛️ HISTORYLAB v3")
st.caption(
    "Blind computational campaign: history dependence after state reset"
)

# ------------------------------------------------------------
# CONSTANTS
# ------------------------------------------------------------

G = 9.80665
LAMBDA = 780e-9
K_EFF = 4*np.pi/LAMBDA


# ------------------------------------------------------------
# STANDARD MODEL
# ------------------------------------------------------------

def standard_phase(
    omega1,
    omega2,
    Tprep,
    Tfree,
    dx,
    dv,
    gamma,
    omega_res
):
    """
    Deliberately explicit toy standard model.

    No history variable is present here.
    """

    phi_g = K_EFF * G * Tfree**2

    # Gravity-gradient coupling to initial mismatch.
    phi_dx = K_EFF * gamma * dx * Tfree**2
    phi_dv = K_EFF * gamma * dv * Tfree**3

    # Ordinary residual rotational coupling.
    phi_rot = (
        2*K_EFF*omega_res*dv*Tfree**2
    )

    # Ordinary preparation-dependent kinematics.
    phi_prep = (
        K_EFF *
        (omega1 + omega2) *
        Tprep *
        Tfree *
        0.5
    )

    return (
        phi_g +
        phi_dx +
        phi_dv +
        phi_rot +
        phi_prep
    )


# ------------------------------------------------------------
# ONE CAMPAIGN POINT
# ------------------------------------------------------------

def simulate_point(
    seed,
    N,
    Omega,
    Tprep,
    Tfree,
    dx_rms,
    dv_rms,
    gamma,
    omega_res,
    phase_noise,
    acc_noise,
    injected_A=0.0
):

    rng = np.random.default_rng(seed)

    histories = [
        ("++", +Omega, +Omega),
        ("+-", +Omega, -Omega),
        ("-+", -Omega, +Omega),
        ("--", -Omega, -Omega)
    ]

    rows = []

    for label, o1, o2 in histories:

        dx = rng.normal(
            0,
            dx_rms
        )

        dv = rng.normal(
            0,
            dv_rms
        )

        standard = standard_phase(
            o1,
            o2,
            Tprep,
            Tfree,
            dx,
            dv,
            gamma,
            omega_res
        )

        # Positive-control history signal.
        #
        # It is deliberately absent when injected_A = 0.
        if label == "+-":
            history_signal = (
                injected_A *
                Omega *
                Tprep
            )
        elif label == "-+":
            history_signal = (
                -injected_A *
                Omega *
                Tprep
            )
        else:
            history_signal = 0.0

        single_shot_sigma = math.sqrt(
            phase_noise**2 +
            (
                K_EFF *
                acc_noise *
                Tfree**2
            )**2
        )

        noise = rng.normal(
            0,
            single_shot_sigma / math.sqrt(N)
        )

        measured = (
            standard +
            history_signal +
            noise
        )

        residual = (
            measured -
            standard
        )

        rows.append({
            "history": label,
            "omega1": o1,
            "omega2": o2,
            "dx": dx,
            "dv": dv,
            "standard": standard,
            "measured": measured,
            "residual": residual,
            "error": single_shot_sigma/math.sqrt(N),
            "injected": history_signal
        })

    df = pd.DataFrame(rows)

    r = df.set_index("history")["residual"]
    e = df.set_index("history")["error"]

    contrast = r["+-"] - r["-+"]
    error = math.sqrt(
        e["+-"]**2 +
        e["-+"]**2
    )

    z = contrast/error

    return df, contrast, error, z


# ------------------------------------------------------------
# PERMUTATION TEST
# ------------------------------------------------------------

def permutation_pvalue(
    df,
    seed=99117,
    iterations=3000
):

    observed = (
        df.loc[df.history == "+-", "residual"].iloc[0]
        -
        df.loc[df.history == "-+", "residual"].iloc[0]
    )

    rng = np.random.default_rng(seed)

    values = df["residual"].to_numpy()

    extreme = 0

    for _ in range(iterations):

        shuffled = rng.permutation(values)

        trial = (
            shuffled[1] -
            shuffled[2]
        )

        if abs(trial) >= abs(observed):
            extreme += 1

    return (
        extreme + 1
    ) / (
        iterations + 1
    )


# ------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------

st.sidebar.header("Campaign")

N = st.sidebar.number_input(
    "N shots / history",
    min_value=1000,
    max_value=2000000,
    value=100000,
    step=10000
)

seed = st.sidebar.number_input(
    "Seed",
    min_value=0,
    max_value=999999999,
    value=7319
)

phase_noise = st.sidebar.number_input(
    "Phase noise / shot (rad)",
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
    "Gravity gradient Γ (s⁻²)",
    min_value=0.0,
    max_value=1e-3,
    value=3e-6,
    format="%.3e"
)

omega_res = st.sidebar.number_input(
    "Residual rotation (rad/s)",
    min_value=-1e-2,
    max_value=1e-2,
    value=0.0,
    format="%.3e"
)

st.sidebar.header("Positive control")

control = st.sidebar.checkbox(
    "Inject hidden history signal",
    False
)

A_injected = st.sidebar.number_input(
    "Injected A",
    min_value=0.0,
    max_value=1e-2,
    value=2e-4,
    format="%.3e"
)

st.sidebar.header("Campaign size")

run_campaign = st.sidebar.button(
    "🚀 RUN FULL CAMPAIGN",
    use_container_width=True
)


# ------------------------------------------------------------
# CAMPAIGN
# ------------------------------------------------------------

if run_campaign:

    omega_values = [
        1e-4,
        3e-4,
        1e-3,
        3e-3,
        1e-2
    ]

    Tprep_values = [
        2,
        5,
        10,
        20
    ]

    Tfree_values = [
        0.5,
        1.0,
        2.0,
        4.0
    ]

    campaign = []

    point_id = 0

    progress = st.progress(0.0)

    total = (
        len(omega_values) *
        len(Tprep_values) *
        len(Tfree_values)
    )

    for omega in omega_values:

        for tp in Tprep_values:

            for tf in Tfree_values:

                point_seed = (
                    int(seed) +
                    point_id * 173
                )

                df, C, E, Z = simulate_point(
                    point_seed,
                    N,
                    omega,
                    tp,
                    tf,
                    dx_rms,
                    dv_rms,
                    gamma,
                    omega_res,
                    phase_noise,
                    acc_noise,
                    A_injected if control else 0.0
                )

                p = permutation_pvalue(
                    df,
                    point_seed,
                    1500
                )

                campaign.append({
                    "Omega": omega,
                    "Tprep": tp,
                    "Tfree": tf,
                    "OmegaTprep": omega*tp,
                    "contrast": C,
                    "error": E,
                    "Z": Z,
                    "p": p
                })

                point_id += 1

                progress.progress(
                    point_id/total
                )

    result = pd.DataFrame(
        campaign
    )

    st.session_state["campaign"] = result
    st.session_state["control"] = control


# ------------------------------------------------------------
# DISPLAY
# ------------------------------------------------------------

if "campaign" not in st.session_state:

    st.info(
        "Нажми RUN FULL CAMPAIGN. "
        "Для первого запуска оставь positive control выключенным."
    )

    st.markdown("""
## Главная проверка

Мы больше не смотрим на одну точку.

Будет исследована поверхность

\[
D(\Omega,T_{prep},T_{free})
\]

и для каждой точки вычислен

\[
\boxed{
C_H=R_{+-}-R_{-+}
}
\]

После этого проверяем:

\[
C_H(\Omega,T_{prep},T_{free})\stackrel{?}{=}0.
\]

### Почему это сильнее предыдущего теста

Одиночный ненулевой residual может оказаться шумом.

Если же сигнал действительно существует, он должен демонстрировать
воспроизводимую структуру при изменении параметров.

Например:

\[
C_H\propto\Omega T_{prep}
\]

или другая заранее заданная зависимость.

Но модель зависимости **не должна выбираться после просмотра результата**.
""")

else:

    result = st.session_state["campaign"]

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    st.header("1. CAMPAIGN SUMMARY")

    mean_C = result["contrast"].mean()

    sem_C = (
        result["contrast"].std(ddof=1) /
        math.sqrt(len(result))
    )

    weighted = (
        1/result["error"]**2
    )

    weighted_mean = (
        (result["contrast"]*weighted).sum() /
        weighted.sum()
    )

    weighted_error = (
        1/math.sqrt(weighted.sum())
    )

    weighted_Z = (
        weighted_mean /
        weighted_error
    )

    a,b,c,d = st.columns(4)

    a.metric(
        "Points",
        len(result)
    )

    b.metric(
        "Weighted C",
        f"{weighted_mean:+.3e}"
    )

    c.metric(
        "Weighted error",
        f"{weighted_error:.3e}"
    )

    d.metric(
        "Weighted Z",
        f"{weighted_Z:+.2f}"
    )

    if abs(weighted_Z) < 3:

        st.success(
            "CAMPAIGN: NULL-COMPATIBLE"
        )

    else:

        st.warning(
            "CAMPAIGN: ANOMALY CANDIDATE — "
            "не интерпретировать как новую физику."
        )

    # --------------------------------------------------------
    # HEATMAPS
    # --------------------------------------------------------

    st.header("2. HISTORY-CONTRAST HEATMAP")

    omega_choice = st.selectbox(
        "Select Tfree",
        sorted(result.Tfree.unique()),
        index=2 if len(result.Tfree.unique()) > 2 else 0
    )

    heat = result[
        result.Tfree == omega_choice
    ].pivot(
        index="Tprep",
        columns="Omega",
        values="Z"
    )

    fig = px.imshow(
        heat,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu_r",
        origin="lower",
        labels={
            "x": "Omega (rad/s)",
            "y": "Tprep (s)",
            "color": "Z"
        }
    )

    fig.update_layout(
        height=500
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # --------------------------------------------------------
    # Z DISTRIBUTION
    # --------------------------------------------------------

    st.header("3. SIGNIFICANCE DISTRIBUTION")

    fig2 = px.histogram(
        result,
        x="Z",
        nbins=20,
        title="Distribution of history-contrast Z"
    )

    fig2.add_vline(
        x=0,
        line_dash="dash"
    )

    fig2.add_vline(
        x=3,
        line_dash="dot",
        line_color="red"
    )

    fig2.add_vline(
        x=-3,
        line_dash="dot",
        line_color="red"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    # --------------------------------------------------------
    # SCALING
    # --------------------------------------------------------

    st.header("4. SCALING TEST")

    x = result["OmegaTprep"].to_numpy()
    y = result["contrast"].to_numpy()
    w = 1/result["error"].to_numpy()**2

    X = np.column_stack([
        np.ones(len(x)),
        x
    ])

    W = np.diag(w)

    beta = np.linalg.inv(
        X.T @ W @ X
    ) @ (
        X.T @ W @ y
    )

    intercept = beta[0]
    slope = beta[1]

    yfit = (
        intercept +
        slope*x
    )

    residuals = y-yfit

    chi2_fit = np.sum(
        (
            residuals /
            result["error"].to_numpy()
        )**2
    )

    chi2_null = np.sum(
        (
            y /
            result["error"].to_numpy()
        )**2
    )

    col1,col2,col3,col4 = st.columns(4)

    col1.metric(
        "Intercept",
        f"{intercept:+.3e}"
    )

    col2.metric(
        "Slope",
        f"{slope:+.3e}"
    )

    col3.metric(
        "χ² null",
        f"{chi2_null:.3f}"
    )

    col4.metric(
        "χ² fit",
        f"{chi2_fit:.3f}"
    )

    plot_df = result.copy()

    fig3 = px.scatter(
        plot_df,
        x="OmegaTprep",
        y="contrast",
        error_y="error",
        color="Tfree",
        log_x=True,
        title="History contrast scaling"
    )

    xx = np.geomspace(
        max(x.min(),1e-12),
        x.max(),
        300
    )

    fig3.add_trace(
        go.Scatter(
            x=xx,
            y=intercept+slope*xx,
            mode="lines",
            name="weighted linear fit"
        )
    )

    st.plotly_chart(
        fig3,
        use_container_width=True
    )

    # --------------------------------------------------------
    # TABLE
    # --------------------------------------------------------

    st.header("5. FULL CAMPAIGN TABLE")

    st.dataframe(
        result.sort_values(
            ["Tfree","Tprep","Omega"]
        ),
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------------
    # EXTREME POINTS
    # --------------------------------------------------------

    st.header("6. MOST EXTREME POINTS")

    extreme = result.assign(
        absZ=result.Z.abs()
    ).sort_values(
        "absZ",
        ascending=False
    ).head(10)

    st.dataframe(
        extreme,
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------------
    # SCIENTIFIC INTERPRETATION
    # --------------------------------------------------------

    st.header("7. SCIENTIFIC INTERPRETATION")

    if st.session_state["control"]:

        st.warning("""
Positive-control campaign.

Если сигнал восстановлен с ожидаемым scaling,
это подтверждает способность computational pipeline
обнаруживать введённую history-dependent компоненту.

Это НЕ доказывает существование такой компоненты в природе.
""")

    else:

        st.info("""
Null campaign.

Главный вопрос:

можно ли объяснить распределение residuals
обычным шумом и включёнными систематическими эффектами?

Если да — это отсутствие свидетельства history dependence
в данной модели.

Это не доказательство логического невозможности эффекта.
""")

    # --------------------------------------------------------
    # BAMBINO
    # --------------------------------------------------------

    st.header("8. 🧠 BAMBINO REVIEW")

    question = st.text_area(
        "Рецензентский вопрос",
        value="""
Ты независимый научный рецензент.
Проанализируй весь HISTORYLAB campaign.

Требования:
1. Не называй результат новой физикой без строгого основания.
2. Проверь null hypothesis.
3. Проанализируй scaling.
4. Найди возможные систематические ошибки.
5. Отдели numerical artifact от физического эффекта.
6. Предложи следующий наиболее сильный эксперимент.
7. Если результат отрицательный, укажи какие модели он ограничивает.
""",
        height=180
    )

    if st.button(
        "🧠 ASK BAMBINO",
        use_container_width=True
    ):

        summary = {
            "points": len(result),
            "N": N,
            "control": st.session_state["control"],
            "weighted_C": float(weighted_mean),
            "weighted_error": float(weighted_error),
            "weighted_Z": float(weighted_Z),
            "intercept": float(intercept),
            "slope": float(slope),
            "chi2_null": float(chi2_null),
            "chi2_fit": float(chi2_fit),
            "max_abs_Z": float(
                result.Z.abs().max()
            )
        }

        prompt = (
            question +
            "\n\nCAMPAIGN SUMMARY:\n" +
            json.dumps(
                summary,
                indent=2
            )
        )

        payload = json.dumps({
            "model": "bambino:latest",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Ты строгий физический рецензент. "
                        "Не придумывай физику. "
                        "Различай статистический сигнал, "
                        "systematic bias, numerical artifact "
                        "и реальное экспериментальное свидетельство."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "stream": False
        }).encode()

        try:

            req = urllib.request.Request(
                "http://localhost:11434/api/chat",
                data=payload,
                headers={
                    "Content-Type":
                    "application/json"
                }
            )

            with urllib.request.urlopen(
                req,
                timeout=300
            ) as response:

                ans = json.loads(
                    response.read()
                )

            text = (
                ans
                .get("message", {})
                .get("content", "")
            )

            st.markdown(text)

        except Exception as e:

            st.error(
                "Bambino не ответил."
            )

            st.code(
                str(e)
            )

    # --------------------------------------------------------
    # EXPORT
    # --------------------------------------------------------

    st.header("9. EXPORT")

    report = f"""
HISTORYLAB v3
==============================

Purpose:
Blind numerical test of history-dependent dynamics
after state reset.

N per history:
{N}

Campaign points:
{len(result)}

Positive control:
{st.session_state["control"]}

Weighted history contrast:
{weighted_mean:.12e} rad

Weighted uncertainty:
{weighted_error:.12e} rad

Weighted significance:
{weighted_Z:.8f} sigma

Scaling model:
C = intercept + slope*(Omega*Tprep)

intercept:
{intercept:.12e}

slope:
{slope:.12e}

chi2(null):
{chi2_null:.8f}

chi2(fit):
{chi2_fit:.8f}

Maximum |Z|:
{result.Z.abs().max():.8f}

Interpretation:
This numerical campaign cannot establish new physics.
Any anomaly candidate requires independent repetition,
blind unblinding, complete systematic-error modeling,
and ultimately a real physical experiment.
"""

    st.download_button(
        "⬇️ Download campaign report",
        report,
        file_name="HISTORYLAB_v3_report.txt",
        mime="text/plain"
    )

    st.download_button(
        "⬇️ Download campaign CSV",
        result.to_csv(index=False).encode(),
        file_name="HISTORYLAB_v3_campaign.csv",
        mime="text/csv"
    )

    st.success(
        "Campaign complete."
    )
