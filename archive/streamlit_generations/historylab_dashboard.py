import json
import math
import urllib.request
import urllib.error
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


# ============================================================
# HISTORYLAB
# Experimental test of history-dependent free dynamics
# ============================================================

st.set_page_config(
    page_title="HISTORYLAB — Atom Interferometer",
    page_icon="⚛️",
    layout="wide"
)

st.title("⚛️ HISTORYLAB")
st.subheader("Экспериментальный тест зависимости свободной динамики от истории подготовки")

st.caption(
    "Численная лаборатория: history → state matching → free evolution → "
    "interferometer → standard subtraction → residual → statistics"
)


# ============================================================
# CONSTANTS
# ============================================================

G = 9.80665
HBAR = 1.054571817e-34

# Effective Raman wave vector for 780 nm light.
# This is an illustrative Rb-like value, not a claim about a
# particular laboratory apparatus.
LAMBDA = 780e-9
K_EFF = 4.0 * math.pi / LAMBDA

EARTH_OMEGA = 7.2921159e-5


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header("⚙️ Experiment")

N = st.sidebar.number_input(
    "N shots / point",
    min_value=100,
    max_value=2_000_000,
    value=100_000,
    step=10_000
)

seed = st.sidebar.number_input(
    "Random seed",
    min_value=0,
    max_value=999999999,
    value=20260915,
    step=1
)

st.sidebar.subheader("Preparation")

Tprep_values = st.sidebar.multiselect(
    "Tprep (s)",
    [1, 2, 5, 10, 20, 50],
    default=[2, 5, 10, 20]
)

Omega_values = st.sidebar.multiselect(
    "Omega (rad/s)",
    [1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
    default=[1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
    format_func=lambda x: f"{x:.1e}"
)

Tfree = st.sidebar.number_input(
    "Free evolution T (s)",
    min_value=0.01,
    max_value=20.0,
    value=2.0,
    step=0.1
)

st.sidebar.subheader("State matching")

dx_sigma = st.sidebar.number_input(
    "Residual dx RMS (m)",
    min_value=0.0,
    max_value=1e-3,
    value=1e-10,
    format="%.2e"
)

dv_sigma = st.sidebar.number_input(
    "Residual dv RMS (m/s)",
    min_value=0.0,
    max_value=1e-3,
    value=1e-11,
    format="%.2e"
)

st.sidebar.subheader("Environment")

gravity_gradient = st.sidebar.number_input(
    "Gravity gradient Γ (s⁻²)",
    min_value=0.0,
    max_value=1e-3,
    value=3.0e-6,
    format="%.2e"
)

platform_rotation = st.sidebar.number_input(
    "Residual platform Ω (rad/s)",
    min_value=-1e-2,
    max_value=1e-2,
    value=0.0,
    format="%.2e"
)

laser_noise = st.sidebar.number_input(
    "Laser phase noise (rad / shot)",
    min_value=0.0,
    max_value=1e-2,
    value=1e-6,
    format="%.2e"
)

technical_acc_noise = st.sidebar.number_input(
    "Technical acceleration noise (m/s²)",
    min_value=0.0,
    max_value=1e-4,
    value=1e-8,
    format="%.2e"
)

st.sidebar.subheader("Positive control")

inject = st.sidebar.checkbox(
    "Inject artificial history signal",
    value=False
)

A_inject = st.sidebar.number_input(
    "Injected A",
    min_value=-1e-2,
    max_value=1e-2,
    value=2e-4,
    format="%.3e"
)

st.sidebar.subheader("Run")

run = st.sidebar.button(
    "🚀 RUN EXPERIMENT",
    use_container_width=True
)


# ============================================================
# PHYSICS MODEL
# ============================================================

def standard_phase(
    omega,
    tprep,
    tfree,
    dx,
    dv,
    gamma,
    platform_omega
):
    """
    Simplified but explicit standard model.

    This is NOT a replacement for a real atom-interferometer
    Hamiltonian. It is a controlled numerical testbed whose
    terms are individually visible and switchable.
    """

    # Ordinary gravitational acceleration phase
    phi_g = K_EFF * G * tfree**2

    # Gravity-gradient coupling to initial position
    phi_gg_x = (
        K_EFF
        * gamma
        * dx
        * tfree**2
    )

    # Gravity-gradient coupling to initial velocity
    phi_gg_v = (
        K_EFF
        * gamma
        * dv
        * tfree**3
    )

    # Coriolis-like contribution.
    # Sign changes with rotation direction.
    phi_cor = (
        2.0
        * K_EFF
        * platform_omega
        * dv
        * tfree**2
    )

    # History preparation itself has a completely standard
    # kinematic contribution in this toy model.
    phi_rot = (
        K_EFF
        * omega
        * 0.5
        * tfree**2
    )

    return {
        "gravity": phi_g,
        "gradient_x": phi_gg_x,
        "gradient_v": phi_gg_v,
        "coriolis": phi_cor,
        "rotation": phi_rot,
        "total": (
            phi_g
            + phi_gg_x
            + phi_gg_v
            + phi_cor
            + phi_rot
        )
    }


def run_experiment(
    N,
    omegas,
    tpreps,
    tfree,
    dx_sigma,
    dv_sigma,
    gamma,
    platform_omega,
    laser_noise,
    technical_acc_noise,
    inject_signal,
    A_inject,
    seed
):

    rng = np.random.default_rng(seed)

    rows = []

    for tprep in tpreps:

        for omega_abs in omegas:

            for sign in [-1.0, 1.0]:

                omega = sign * omega_abs

                x = (
                    omega
                    * tprep
                )

                # Random residual mismatch after state matching.
                dx = rng.normal(
                    0.0,
                    dx_sigma
                )

                dv = rng.normal(
                    0.0,
                    dv_sigma
                )

                std = standard_phase(
                    omega,
                    tprep,
                    tfree,
                    dx,
                    dv,
                    gamma,
                    platform_omega
                )

                # History signal is ONLY a positive control.
                history_signal = 0.0

                if inject_signal:
                    history_signal = (
                        A_inject
                        * x
                    )

                # Phase uncertainty.
                #
                # We do not allocate N huge arrays.
                # This makes the dashboard fast.
                phase_sigma = math.sqrt(
                    laser_noise**2
                    +
                    (
                        K_EFF
                        * technical_acc_noise
                        * tfree**2
                    )**2
                )

                measured_noise = rng.normal(
                    0.0,
                    phase_sigma / math.sqrt(N)
                )

                measured = (
                    std["total"]
                    + history_signal
                    + measured_noise
                )

                residual = (
                    measured
                    - std["total"]
                )

                rows.append({
                    "sign": sign,
                    "Omega": omega,
                    "Tprep": tprep,
                    "x": x,
                    "dx": dx,
                    "dv": dv,
                    "phi_standard": std["total"],
                    "phi_measured": measured,
                    "residual": residual,
                    "error": phase_sigma / math.sqrt(N),
                    "injected": history_signal,
                    "phi_gravity": std["gravity"],
                    "phi_gradient_x": std["gradient_x"],
                    "phi_gradient_v": std["gradient_v"],
                    "phi_coriolis": std["coriolis"],
                    "phi_rotation": std["rotation"]
                })

    return pd.DataFrame(rows)


# ============================================================
# ANALYSIS
# ============================================================

def weighted_fit(df):

    x = df["x"].to_numpy()
    y = df["residual"].to_numpy()
    s = df["error"].to_numpy()

    w = 1.0 / np.maximum(s, 1e-30)**2

    X = np.column_stack([
        np.ones(len(x)),
        x
    ])

    XtW = X.T * w

    cov = np.linalg.inv(
        XtW @ X
    )

    beta = cov @ (
        XtW @ y
    )

    intercept = beta[0]
    slope = beta[1]

    errors = np.sqrt(
        np.diag(cov)
    )

    yfit = (
        intercept
        + slope * x
    )

    chi2 = np.sum(
        ((y - yfit) / s)**2
    )

    chi2_null = np.sum(
        (y / s)**2
    )

    return {
        "intercept": intercept,
        "intercept_error": errors[0],
        "A": slope,
        "A_error": errors[1],
        "Z": slope / errors[1],
        "chi2": chi2,
        "chi2_null": chi2_null,
        "dof": len(y) - 2
    }


def odd_even(df):

    grouped = (
        df
        .groupby("Tprep")
        .apply(
            lambda g: pd.Series({
                "odd": (
                    g.loc[g["sign"] > 0, "residual"].mean()
                    -
                    g.loc[g["sign"] < 0, "residual"].mean()
                ) / 2.0,
                "even": (
                    g.loc[g["sign"] > 0, "residual"].mean()
                    +
                    g.loc[g["sign"] < 0, "residual"].mean()
                ) / 2.0
            }),
            include_groups=False
        )
        .reset_index()
    )

    return grouped


def permutation_test(df, nperm=1000):

    values = df["residual"].to_numpy()
    signs = df["sign"].to_numpy()

    observed = (
        values[signs > 0].mean()
        -
        values[signs < 0].mean()
    )

    rng = np.random.default_rng(12345)

    count = 0

    for _ in range(nperm):

        shuffled = rng.permutation(signs)

        test = (
            values[shuffled > 0].mean()
            -
            values[shuffled < 0].mean()
        )

        if abs(test) >= abs(observed):
            count += 1

    return observed, (
        count + 1
    ) / (
        nperm + 1
    )


# ============================================================
# RUN
# ============================================================

if run:

    if (
        len(Tprep_values) == 0
        or len(Omega_values) == 0
    ):
        st.error(
            "Выберите хотя бы один Omega и один Tprep."
        )
        st.stop()

    df = run_experiment(
        N,
        Omega_values,
        Tprep_values,
        Tfree,
        dx_sigma,
        dv_sigma,
        gravity_gradient,
        platform_rotation,
        laser_noise,
        technical_acc_noise,
        inject,
        A_inject,
        seed
    )

    fit = weighted_fit(df)
    oe = odd_even(df)

    observed, pvalue = permutation_test(
        df
    )

    st.session_state["df"] = df
    st.session_state["fit"] = fit
    st.session_state["oe"] = oe
    st.session_state["observed"] = observed
    st.session_state["pvalue"] = pvalue
    st.session_state["inject"] = inject


# ============================================================
# DISPLAY
# ============================================================

if "df" not in st.session_state:

    st.info(
        "Настрой параметры слева и нажми RUN EXPERIMENT."
    )

    st.markdown(
        """
### Логика эксперимента

**1. Разная история**

\[
+\Omega,\quad -\Omega,\quad T_{prep}
\]

**2. State matching**

\[
\mathbf r_A\approx\mathbf r_B,
\qquad
\mathbf v_A\approx\mathbf v_B
\]

**3. Свободная эволюция**

\[
\Omega_{\rm prep}\rightarrow0
\]

**4. Интерферометр**

\[
\phi_{\rm measured}
\]

**5. Полное стандартное предсказание**

\[
\phi_{\rm standard}
\]

**6. Остаток**

\[
R=
\phi_{\rm measured}
-
\phi_{\rm standard}
\]

**7. Поиск**

\[
R=A(\Omega T_{prep})+b
\]

Здесь \(A\) — искомый коэффициент, а не заранее предполагаемая новая физическая константа.
"""
    )

else:

    df = st.session_state["df"]
    fit = st.session_state["fit"]
    oe = st.session_state["oe"]
    observed = st.session_state["observed"]
    pvalue = st.session_state["pvalue"]

    # --------------------------------------------------------
    # TOP METRICS
    # --------------------------------------------------------

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "A residual",
        f"{fit['A']:+.3e}"
    )

    c2.metric(
        "σ(A)",
        f"{fit['A_error']:.3e}"
    )

    c3.metric(
        "Z",
        f"{fit['Z']:+.3f} σ"
    )

    c4.metric(
        "Permutation p",
        f"{pvalue:.4f}"
    )

    # --------------------------------------------------------
    # STATUS
    # --------------------------------------------------------

    if abs(fit["Z"]) < 3:

        st.success(
            "NULL-COMPATIBLE: статистически значимого "
            "history-dependent residual не обнаружено."
        )

    else:

        st.warning(
            "POTENTIAL SIGNAL: residual превышает 3σ. "
            "Это НЕ доказательство новой физики — необходимо "
            "проверить систематики и повторяемость."
        )

    if st.session_state.get("inject", False):

        st.info(
            "Включён POSITIVE CONTROL: искусственный "
            "history signal был добавлен намеренно."
        )

    # --------------------------------------------------------
    # RESIDUAL SCATTER
    # --------------------------------------------------------

    st.header("1. Residual vs Ω·Tprep")

    fig = go.Figure()

    for sign, name, color in [
        (1, "+Ω", "red"),
        (-1, "-Ω", "blue")
    ]:

        sub = df[
            df["sign"] == sign
        ]

        fig.add_trace(
            go.Scatter(
                x=sub["x"],
                y=sub["residual"],
                mode="markers",
                name=name,
                error_y=dict(
                    type="data",
                    array=sub["error"],
                    visible=True
                ),
                marker=dict(
                    color=color,
                    size=9
                )
            )
        )

    xx = np.linspace(
        df["x"].min(),
        df["x"].max(),
        200
    )

    yy = (
        fit["intercept"]
        +
        fit["A"] * xx
    )

    fig.add_trace(
        go.Scatter(
            x=xx,
            y=yy,
            mode="lines",
            name="weighted fit",
            line=dict(
                color="black",
                width=3
            )
        )
    )

    fig.update_layout(
        xaxis_title="Ω · Tprep",
        yaxis_title="Residual phase (rad)",
        height=520
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # --------------------------------------------------------
    # ODD / EVEN
    # --------------------------------------------------------

    st.header("2. Odd / even history response")

    fig2 = go.Figure()

    fig2.add_trace(
        go.Scatter(
            x=oe["Tprep"],
            y=oe["odd"],
            mode="lines+markers",
            name="Odd"
        )
    )

    fig2.add_trace(
        go.Scatter(
            x=oe["Tprep"],
            y=oe["even"],
            mode="lines+markers",
            name="Even"
        )
    )

    fig2.update_layout(
        xaxis_title="Tprep (s)",
        yaxis_title="Residual phase (rad)",
        height=450
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    # --------------------------------------------------------
    # STANDARD PHASE COMPONENTS
    # --------------------------------------------------------

    st.header("3. Standard-model decomposition")

    component_cols = [
        "phi_gravity",
        "phi_gradient_x",
        "phi_gradient_v",
        "phi_coriolis",
        "phi_rotation"
    ]

    means = [
        df[c].mean()
        for c in component_cols
    ]

    labels = [
        "gravity",
        "gravity gradient / x",
        "gravity gradient / v",
        "Coriolis",
        "rotation"
    ]

    fig3 = go.Figure(
        go.Bar(
            x=labels,
            y=means
        )
    )

    fig3.update_layout(
        yaxis_title="Phase contribution (rad)",
        height=450
    )

    st.plotly_chart(
        fig3,
        use_container_width=True
    )

    # --------------------------------------------------------
    # STATE MATCHING
    # --------------------------------------------------------

    st.header("4. State matching")

    sc1, sc2 = st.columns(2)

    sc1.metric(
        "RMS Δr",
        f"{np.sqrt(np.mean(df['dx']**2)):.3e} m"
    )

    sc2.metric(
        "RMS Δv",
        f"{np.sqrt(np.mean(df['dv']**2)):.3e} m/s"
    )

    # --------------------------------------------------------
    # STATISTICS
    # --------------------------------------------------------

    st.header("5. Statistical test")

    stats = pd.DataFrame({
        "quantity": [
            "A",
            "sigma_A",
            "Z",
            "intercept",
            "chi2 null",
            "chi2 fit",
            "dof"
        ],
        "value": [
            fit["A"],
            fit["A_error"],
            fit["Z"],
            fit["intercept"],
            fit["chi2_null"],
            fit["chi2"],
            fit["dof"]
        ]
    })

    st.dataframe(
        stats,
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------------
    # DATA
    # --------------------------------------------------------

    st.header("6. Raw generated dataset")

    st.dataframe(
        df,
        use_container_width=True,
        height=300
    )

    csv = df.to_csv(
        index=False
    ).encode()

    st.download_button(
        "⬇️ Download CSV",
        csv,
        file_name="historylab_dataset.csv",
        mime="text/csv"
    )

    # --------------------------------------------------------
    # LOCAL BAMBINO
    # --------------------------------------------------------

    st.header("7. 🧠 Bambino — local scientific assistant")

    st.caption(
        "Bambino получает только агрегированный результат эксперимента. "
        "Он не участвует в расчёте физики и не может изменить численные результаты."
    )

    prompt = st.text_area(
        "Вопрос Bambino",
        value=(
            "Проанализируй этот численный эксперимент как строгий "
            "научный рецензент. Найди возможные систематические ошибки, "
            "проверь логику null test и скажи, какие следующие тесты "
            "нужно выполнить. Не называй результат новой физикой без "
            "достаточных оснований."
        ),
        height=120
    )

    if st.button(
        "🧠 Ask Bambino",
        use_container_width=True
    ):

        summary = {
            "N": N,
            "Tfree": Tfree,
            "gravity_gradient": gravity_gradient,
            "platform_rotation": platform_rotation,
            "dx_rms": float(
                np.sqrt(np.mean(df["dx"]**2))
            ),
            "dv_rms": float(
                np.sqrt(np.mean(df["dv"]**2))
            ),
            "A": fit["A"],
            "A_error": fit["A_error"],
            "Z": fit["Z"],
            "intercept": fit["intercept"],
            "chi2_null": fit["chi2_null"],
            "chi2_fit": fit["chi2"],
            "permutation_p": pvalue,
            "injection_enabled": inject,
            "A_injected": A_inject if inject else 0.0
        }

        full_prompt = (
            prompt
            + "\n\nEXPERIMENT SUMMARY:\n"
            + json.dumps(
                summary,
                indent=2,
                ensure_ascii=False
            )
        )

        payload = json.dumps({
            "model": "bambino:latest",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Ты локальный научный ассистент. "
                        "Отделяй математический результат от физической "
                        "интерпретации. Не утверждай открытие новой физики "
                        "без исключения систематик."
                    )
                },
                {
                    "role": "user",
                    "content": full_prompt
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
                timeout=180
            ) as response:

                result = json.loads(
                    response.read()
                )

            answer = (
                result
                .get("message", {})
                .get("content", "")
            )

            if answer:

                st.markdown("### Bambino")

                st.markdown(
                    answer
                )

            else:

                st.error(
                    "Ollama ответил без текста."
                )

        except Exception as e:

            st.error(
                "Не удалось подключиться к "
                "bambino:latest через Ollama."
            )

            st.code(
                str(e)
            )

            st.info(
                "Проверь в Terminal: ollama list"
            )

    # --------------------------------------------------------
    # EXPORT REPORT
    # --------------------------------------------------------

    st.header("8. Research summary")

    report = f"""
HISTORYLAB NUMERICAL EXPERIMENT
Generated: {datetime.now().isoformat()}

N = {N}
Tfree = {Tfree}
Tprep values = {Tprep_values}
Omega values = {Omega_values}

State matching:
RMS dx = {np.sqrt(np.mean(df['dx']**2)):.6e} m
RMS dv = {np.sqrt(np.mean(df['dv']**2)):.6e} m/s

Residual model:
R = A * (Omega*Tprep) + intercept

A = {fit['A']:.12e}
sigma_A = {fit['A_error']:.12e}
Z = {fit['Z']:.6f}

intercept = {fit['intercept']:.12e}
chi2_null = {fit['chi2_null']:.8f}
chi2_fit = {fit['chi2']:.8f}
permutation_p = {pvalue:.8f}

Artificial injection:
enabled = {inject}
A_injected = {A_inject if inject else 0.0:.12e}

INTERPRETATION:
This dashboard does not establish new physics.
A nonzero residual is only potentially interesting after
complete standard-model subtraction and systematic-error analysis.
"""

    st.download_button(
        "⬇️ Download research report",
        report,
        file_name="historylab_report.txt",
        mime="text/plain"
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "HISTORYLAB is a numerical research prototype. "
    "The standard model implemented here is deliberately explicit "
    "and modular; it is not a validated substitute for a laboratory "
    "atom-interferometer Hamiltonian."
)
