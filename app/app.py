"""CS587 · Regularization under Multicollinearity: interactive lab.

Run from the project folder:   streamlit run app/app.py
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import sim
from sim import FEATURES, BETA, LINEAR, COLORS, INK, INK2, ROOT
import animations as A
import gif_export as G
import realdata as R

st.set_page_config(page_title="Regularization under Multicollinearity", page_icon="📉", layout="wide")
METRICS = ROOT / "results" / "metrics"
STUDY_COND = pd.read_csv(ROOT / "results" / "correlation_reports" / "correlation_summary.csv")
ORDER = ["low", "moderate", "high"]
SEQ_BLUE = [[0, "#f4f8fd"], [0.35, "#9dc8f7"], [0.7, "#257de0"], [1, "#0e3d7e"]]


def show(fig, key=None):
    st.plotly_chart(fig, theme=None, key=key, config={"displaylogo": False})


def static(fig, title, height, bottom=50):
    A.style(fig, title, height)
    fig.update_layout(margin=dict(t=60 if title else 30, b=bottom))
    return fig


def anim_block(key, fig, data, gif_fn, filename):
    """Show an animation plus on-demand GIF / offline-HTML downloads (meeting backup)."""
    show(fig, key=f"fig_{key}")
    c1, c2, c3 = st.columns([1.2, 1.2, 4])
    if c1.button("Prepare GIF + HTML downloads", key=f"prep_{key}"):
        with st.spinner("Rendering frames…"):
            st.session_state[f"gif_{key}"] = gif_fn(data)
            st.session_state[f"html_{key}"] = fig.to_html(include_plotlyjs=True, auto_play=False)
    if f"gif_{key}" in st.session_state:
        c2.download_button("⬇ GIF (for slides)", st.session_state[f"gif_{key}"], f"{filename}.gif",
                           "image/gif", key=f"dg_{key}")
        c3.download_button("⬇ Interactive HTML (plays offline)", st.session_state[f"html_{key}"],
                           f"{filename}.html", "text/html", key=f"dh_{key}")


# ---------------------------------------------------------------- cached computations
@st.cache_data(show_spinner=False)
def c_simulate(n, rho, noise, seed):
    return sim.simulate(n, rho, noise, seed)


@st.cache_data(show_spinner=False)
def c_cv_alpha(n, rho, noise, seed, model, rule, l1):
    X, y = c_simulate(n, rho, noise, seed)
    return sim.cv_alpha(X, y, model, rule, l1)


@st.cache_data(show_spinner="Simulating…")
def c_compute(name, **kw):
    if name == "path":
        X, y = c_simulate(kw.pop("n"), kw.pop("rho"), kw.pop("noise"), kw.pop("seed"))
        return A.compute_path(X, y, **kw)
    return getattr(A, f"compute_{name}")(**kw)


@st.cache_data(show_spinner=False)
def c_load(kind):
    d = pd.read_csv(METRICS / f"{kind}.csv")
    if "dataset" in d:
        d["condition"] = d.dataset.str.split("_").str[0]
    return d


# ---------------------------------------------------------------- sidebar
sb = st.sidebar
sb.header("Simulation settings")
sb.caption("Used by tabs 1–3. Defaults reproduce the study's design.")
n = sb.slider("Sample size n", 50, 1000, 200, 50)
rho = sb.slider("Within-group correlation ρ", 0.0, 0.95, 0.90, 0.05,
                help="Study conditions: 0.10 (low), 0.50 (moderate), 0.90 (high)")
noise = sb.slider("Noise SD σ", 0.5, 3.0, 1.0, 0.25)
if "seed" not in st.session_state:
    st.session_state.seed = 42
c1, c2 = sb.columns([1, 1])
if c2.button("🎲 New dataset", width="stretch"):
    st.session_state.seed += 1
seed = c1.number_input("Seed", 0, 10_000_000, key="seed", label_visibility="collapsed")

sb.subheader("Penalty strength α")
rule = sb.radio("How to choose α", ["Manual", "CV (minimum error)", "CV (1-SE rule)"],
                help="1-SE rule: the strongest penalty whose CV error is within one standard error of the "
                     "minimum. It usually keeps fewer noise features.")
l1 = sb.slider("ElasticNet L1 ratio", 0.05, 0.95, 0.5, 0.05, help="1 = pure Lasso, 0 = pure Ridge")
ridge_opts = [0.01, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000]
lasso_opts = [0.001, 0.003, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
if rule == "Manual":
    alphas = {"Ridge": sb.select_slider("Ridge α", ridge_opts, 10),
              "Lasso": sb.select_slider("Lasso α", lasso_opts, 0.05),
              "ElasticNet": sb.select_slider("ElasticNet α", lasso_opts, 0.05)}
else:
    r = "min" if rule.startswith("CV (min") else "1se"
    with sb.spinner("Cross-validating…"):
        alphas = {m: c_cv_alpha(n, rho, noise, seed, m, r, l1)[0] for m in ["Ridge", "Lasso", "ElasticNet"]}
    sb.caption("Chosen by 5-fold CV on the current dataset: " +
               ", ".join(f"{m} α={a:.3g}" for m, a in alphas.items()))
sb.subheader("Animation")
speed = sb.select_slider("Playback speed", ["slow", "normal", "fast"], "normal")
SPEED = {"slow": 1.8, "normal": 1.0, "fast": 0.5}[speed]
sb.caption("Every animation starts paused: press ▶ Play or drag the slider to step through frames.")

# ---------------------------------------------------------------- header
st.title("Regularization under Multicollinearity")
st.markdown("How do **OLS, Ridge, Lasso, ElasticNet** (and a Random Forest) behave as the predictors "
            "become correlated with each other? True model used everywhere in tabs 1–4:")
st.latex(r"Y = 5 + 3X_1 + 2X_7 - 2X_{13} + 1.5X_{19} - 3X_{25} + \varepsilon,\quad "
         r"\text{30 features in 5 blocks of 6, corr}=\rho\text{ inside a block}")

tabs = st.tabs(["1 · The Problem", "2 · Live Lab", "3 · How Each Technique Works", "4 · Evidence", "5 · Real Data"])
X, y = c_simulate(n, rho, noise, seed)

# ================================================================= TAB 1
with tabs[0]:
    st.subheader("What multicollinearity looks like")
    st.markdown("When features move together, the data can't tell them apart: many different coefficient "
                "combinations fit almost equally well. Estimates become **unstable**, while predictions "
                "can stay fine. Move the **ρ** slider in the sidebar and watch the blocks appear.")
    C = np.corrcoef(X, rowvar=False)
    cond = sim.condition_number(X)
    vif = sim.vif(X)
    left, right = st.columns([1.1, 1])
    with left:
        fig = go.Figure(go.Heatmap(z=C, x=FEATURES, y=FEATURES, zmin=-1, zmax=1, colorscale=A.DIVERGING,
                                   colorbar=dict(thickness=10, title="r"),
                                   hovertemplate="%{x} vs %{y}: r = %{z:.2f}<extra></extra>"))
        fig.update_yaxes(autorange="reversed", tickvals=A.TRUE_TICKS)
        fig.update_xaxes(tickvals=A.TRUE_TICKS)
        show(static(fig, f"Feature correlation matrix (ρ = {rho:.2f}, n = {n})", 470))
    with right:
        m1, m2, m3 = st.columns(3)
        within = C[np.triu(np.equal.outer(np.arange(30) // 6, np.arange(30) // 6), 1)].mean()
        m1.metric("Condition number", f"{cond:.0f}", help="Of the correlation matrix. > 30 signals "
                  "trouble; > 100 is severe")
        m2.metric("Mean within-block r", f"{within:.2f}")
        m3.metric("Max VIF", f"{vif.max():.1f}", help="Variance inflation factor: how many times larger "
                  "a coefficient's variance is than with uncorrelated features")
        study = ", ".join(f"{r.condition} {r.condition_number:.0f}" for r in STUDY_COND.itertuples())
        st.caption(f"Study averages for comparison: {study}.")
        fig = go.Figure(go.Bar(x=FEATURES, y=vif, marker_color=INK2,
                               hovertemplate="%{x}: VIF %{y:.1f}<extra></extra>"))
        for t, lab in [(5, "VIF 5: moderate"), (10, "VIF 10: serious")]:
            fig.add_hline(y=t, line=dict(color=INK, width=1, dash="dot"), annotation_text=lab,
                          annotation_position="top left", annotation_font_color=INK)
        fig.update_xaxes(tickvals=A.TRUE_TICKS)
        fig.update_yaxes(title_text="VIF", rangemode="tozero")
        show(static(fig, "Variance inflation factor per feature", 330))

    st.divider()
    st.subheader("▶ Animation 1: turning up the correlation")
    st.markdown("Same random seed, ρ rising from 0 to 0.95. **Watch the OLS bars start to wobble** around "
                "the black truth markers, while Lasso and ElasticNet keep the noise features near zero.")
    d1 = c_compute("rho_sweep", n=n, noise=noise, seed=seed, alphas=alphas, l1_ratio=l1)
    anim_block("rho", A.fig_rho_sweep(d1, int(500 * SPEED)), d1, G.gif_rho_sweep, "1_correlation_sweep")

# ================================================================= TAB 2
with tabs[1]:
    st.subheader("Live lab: fit all five models on one simulated dataset")
    st.markdown("Change any setting in the sidebar, or press **🎲 New dataset** to draw fresh data. "
                "The test set is a separate 1,000-row sample from the same distribution.")
    Xte, yte = c_simulate(1000, rho, noise, seed + 10_000_000)
    res = sim.fit_all(X, y, alphas, l1, Xte, yte)
    rows = []
    for m in LINEAR + ["RandomForest"]:
        r_ = res[m]
        rows.append({"Model": m, "α": "-" if m in ("OLS", "RandomForest") else f"{alphas[m]:.3g}",
                     "Test RMSE": r_["test_RMSE"], "Coefficient RMSE": r_.get("coef_RMSE", np.nan),
                     "Features kept": r_.get("selected", np.nan), "Precision": r_.get("precision", np.nan),
                     "Recall": r_.get("recall", np.nan), "F1": r_.get("F1", np.nan)})
    tbl = pd.DataFrame(rows).set_index("Model")
    st.dataframe(tbl.style.format({c: "{:.3f}" for c in ["Test RMSE", "Coefficient RMSE", "Precision", "Recall", "F1"]}
                                  | {"Features kept": "{:.0f}"}, na_rep="-"))
    st.caption("Noise floor: the best possible test RMSE is σ = %.2f. Coefficient RMSE compares the estimates "
               "with the true coefficients. Precision/recall/F1 say whether the non-zero coefficients are "
               "exactly the 5 true features. OLS and Ridge never set anything to zero, so they 'keep' all 30." % noise)

    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.05, subplot_titles=LINEAR)
    yr = A._sym_range([res[m]["coef"] for m in LINEAR])
    for i, m in enumerate(LINEAR):
        fig.add_trace(go.Bar(x=FEATURES, y=res[m]["coef"], marker_color=COLORS[m], name=m, showlegend=False,
                             hovertemplate="%{x}: %{y:.3f}<extra>" + m + "</extra>"), i + 1, 1)
        fig.add_trace(go.Scatter(x=FEATURES, y=BETA, mode="markers", name="True coefficient", showlegend=(i == 0),
                                 marker=dict(symbol="line-ew", size=16, line=dict(width=2.5, color=INK)),
                                 hovertemplate="%{x} true: %{y}<extra></extra>"), i + 1, 1)
        fig.update_yaxes(range=yr, row=i + 1, col=1)
    for b in range(1, 5):
        fig.add_vline(x=b * 6 - 0.5, line=dict(color="#c2c2c2", width=1, dash="dot"))
    fig.update_layout(legend=dict(orientation="h", x=1, xanchor="right", y=1.06))
    show(static(fig, "Estimated coefficients (bars) vs truth (black markers). Dotted lines separate the 5 correlated blocks", 640))

    st.divider()
    st.subheader("▶ Animation 3: repeat the experiment many times")
    st.markdown("One dataset can be lucky. Here every model is refit on many fresh datasets, tracking two "
                "**correlated** features from the same block: **X1** (true 3) and **X2** (true 0). "
                "Each dot is one dataset. A wide cloud means unstable estimates. Lasso's dots piling up on "
                "the line β₂ = 0 is feature selection happening. Ridge's cloud is tight but shifted left "
                "of the star: it **shares** X1's weight with its correlated block-mates, accepting bias in "
                "exchange for lower variance.")
    reps = st.select_slider("Number of datasets", [50, 100, 200], 100, key="reps")
    d3 = c_compute("repeated", n=n, rho=rho, noise=noise, alphas=alphas, l1_ratio=l1, reps=reps)
    anim_block("rep", A.fig_repeated(d3, int(400 * SPEED)), d3, G.gif_repeated, "3_repeated_experiments")

# ================================================================= TAB 3
with tabs[2]:
    st.subheader("▶ Animation 2: turning up the penalty")
    st.markdown("Same dataset, α growing step by step (each model on its own α scale). "
                "**Lasso** coefficients hit zero one by one, so it *selects* features. **Ridge** shrinks all "
                "of them smoothly and never reaches zero. **ElasticNet** sits in between and tends to keep or "
                "drop correlated features *together*. Coefficients are on the standardized scale.")
    d2 = c_compute("path", n=n, rho=rho, noise=noise, seed=seed, l1_ratio=l1)
    anim_block("path", A.fig_path(d2, int(350 * SPEED)), d2, G.gif_path, "2_regularization_path")

    st.divider()
    st.subheader("▶ Animation 4: inside the optimizer (why Lasso gives exact zeros)")
    st.markdown("Two correlated features, true β = (2, 0.6). Grey ellipses are the least-squares loss; its "
                "minimum is the **OLS** star. The coloured shape is the **penalty budget**. The optimizer "
                "walks downhill until the loss contour (dashed) just touches the budget shape. "
                "The diamond has **corners on the axes**, so Lasso usually lands on one and sets a coefficient "
                "to exactly 0. The circle has no corners, so Ridge never does.")
    o1, o2, o3, o4 = st.columns(4)
    rho_o = o1.slider("ρ between the two features", 0.0, 0.95, 0.8, 0.05, key="rho_o")
    lr_ = o2.slider("λ (Ridge)", 0.0, 3.0, 0.5, 0.1, key="lr")
    ll_ = o3.slider("λ (Lasso)", 0.0, 2.0, 1.2, 0.05, key="ll")
    le_ = o4.slider("λ (ElasticNet)", 0.0, 3.0, 1.2, 0.05, key="le")
    d4 = c_compute("optimizer", rho=rho_o, lam_ridge=lr_, lam_lasso=ll_, lam_en=le_, l1_ratio=l1)
    anim_block("opt", A.fig_optimizer(d4, int(300 * SPEED)), d4, G.gif_optimizer, "4_inside_the_optimizer")
    st.caption("Lasso zeroes β₂ here once λ ≥ β₂(1+ρ). With the defaults that is 0.6 × 1.8 = 1.08. "
               "Lower λ (Lasso) below that and watch the corner solution disappear.")

    st.divider()
    st.subheader("▶ Animation 5: the bias–variance trade-off")
    st.markdown("Averaged over 30 simulated datasets with the sidebar settings. As α grows, **variance** "
                "(how much the estimates jump between datasets) falls and **bias** (systematic shrinkage "
                "away from the truth) rises. Test error is lowest in between. Train error only ever "
                "rises with α, which is why α is tuned on held-out data.")
    mdl = st.radio("Model", ["Lasso", "Ridge", "ElasticNet"], horizontal=True, key="trade_m")
    d5 = c_compute("tradeoff", n=n, rho=rho, noise=noise, l1_ratio=l1, model=mdl)
    anim_block("trade", A.fig_tradeoff(d5, int(300 * SPEED)), d5, G.gif_tradeoff, f"5_tradeoff_{mdl}")

# ================================================================= TAB 4
with tabs[3]:
    st.subheader("Evidence: the full study (75 datasets = 3 correlation levels × 25 repetitions)")
    st.markdown("These are the saved results of `src/run_experiments.py`: models tuned by 5-fold grid-search "
                "CV, 80/20 train/test split, n = 200. Error bars are 95% confidence intervals over the 25 datasets.")
    pred, coef = c_load("prediction_results"), c_load("coefficient_results")
    selr, freq = c_load("feature_selection_results"), c_load("selection_frequency")
    imp, tests = c_load("rf_importance_results"), c_load("paired_tests")
    coef["sq"] = (coef.estimated_coefficient - coef.true_coefficient) ** 2
    coef["grp"] = np.where(coef.true_coefficient != 0, "relevant", "irrelevant")
    ce = coef.groupby(["condition", "model", "dataset"]).sq.mean().pow(0.5).rename("coef_all")
    ce_g = coef.groupby(["condition", "model", "dataset", "grp"]).sq.mean().pow(0.5).unstack()
    per_ds = pd.concat([ce, ce_g], axis=1).reset_index()

    def mean_of(df, col, model, cond):
        return df[(df.model == model) & (df.condition == cond)][col].mean()

    k1, k2, k3, k4 = st.columns(4)
    o_lo, o_hi = mean_of(per_ds, "coef_all", "OLS", "low"), mean_of(per_ds, "coef_all", "OLS", "high")
    l_hi = mean_of(per_ds, "coef_all", "Lasso", "high")
    k1.metric("OLS coefficient error, low → high ρ", f"{o_hi / o_lo:.1f}× larger", f"{o_lo:.3f} → {o_hi:.3f}",
              delta_color="inverse")
    k2.metric("Lasso vs OLS coefficient error at high ρ", f"{(1 - l_hi / o_hi) * 100:.0f}% lower",
              f"{o_hi:.3f} → {l_hi:.3f}", delta_color="off")
    p_lo, p_hi = mean_of(pred, "test_RMSE", "OLS", "low"), mean_of(pred, "test_RMSE", "OLS", "high")
    k3.metric("OLS test RMSE, low → high ρ", f"{p_lo:.3f} → {p_hi:.3f}", "prediction barely changes",
              delta_color="off")
    top = imp.sort_values("importance_mean", ascending=False).groupby("dataset").head(5)
    share = top.feature.isin(set(sim.TRUE_COEF)).groupby(top.condition).mean()
    k4.metric("RF: true features in its top 5", f"{share['low']:.0%} → {share['high']:.0%}",
              "importance gets shared out", delta_color="off")

    metric_map = {
        "Test RMSE (prediction)": (pred, "test_RMSE", LINEAR + ["RandomForest"]),
        "Test R²": (pred, "test_R2", LINEAR + ["RandomForest"]),
        "Coefficient RMSE: all features": (per_ds, "coef_all", LINEAR),
        "Coefficient RMSE: the 5 true features": (per_ds, "relevant", LINEAR),
        "Coefficient RMSE: the 25 noise features": (per_ds, "irrelevant", LINEAR),
        "Selection F1": (selr, "F1", ["Lasso", "ElasticNet"]),
        "Selection precision": (selr, "precision", ["Lasso", "ElasticNet"]),
        "Number of features kept": (selr, "count", ["Lasso", "ElasticNet"]),
    }
    choice = st.selectbox("Metric", list(metric_map), index=2)
    df, col, models = metric_map[choice]
    hide_rf = choice.startswith("Test") and st.checkbox("Hide RandomForest (its error is ~3× larger and "
                                                        "squashes the scale)", value=True)
    fig = go.Figure()
    for m in models:
        if m == "RandomForest" and hide_rf:
            continue
        g = df[df.model == m].groupby("condition")[col].agg(["mean", "std", "count"]).reindex(ORDER)
        ci = 1.96 * g["std"] / np.sqrt(g["count"])
        fig.add_trace(go.Scatter(x=["low (0.10)", "moderate (0.50)", "high (0.90)"], y=g["mean"],
                                 error_y=dict(type="data", array=ci, thickness=1.5, width=5),
                                 mode="lines+markers", name=m, line=dict(color=COLORS[m], width=2.5),
                                 marker=dict(size=9, line=dict(width=2, color="white")),
                                 hovertemplate=m + ": %{y:.4f}<extra></extra>"))
    fig.update_xaxes(title_text="Correlation level")
    fig.update_yaxes(title_text=choice)
    fig.update_layout(legend=dict(orientation="h", x=0, y=1.1))
    show(static(fig, None, 430))
    with st.expander("Table view"):
        st.dataframe(df[df.model.isin(models)].groupby(["condition", "model"])[col].agg(["mean", "std"])
                     .reindex(ORDER, level=0).style.format("{:.4f}"))

    a, b = st.columns([1.4, 1])
    with a:
        sm = st.radio("Selection frequency for", ["Lasso", "ElasticNet"], horizontal=True, key="freq_m")
        f = freq[freq.model == sm].pivot(index="condition", columns="feature", values="frequency")
        f = f.reindex(index=ORDER, columns=FEATURES)
        fig = go.Figure(go.Heatmap(z=f.values, x=FEATURES, y=[f"{c} ρ" for c in ORDER], zmin=0, zmax=1,
                                   colorscale=SEQ_BLUE, colorbar=dict(thickness=10, title="share"),
                                   hovertemplate="%{y}, %{x}: selected in %{z:.0%} of datasets<extra></extra>"))
        fig.update_xaxes(tickvals=A.TRUE_TICKS, ticktext=[f"<b>{t}</b>" for t in A.TRUE_TICKS])
        show(static(fig, f"How often {sm} kept each feature (true features labelled)", 300))
        st.caption("The true features are kept in 100% of datasets. The other columns are noise features "
                   "kept by mistake. CV picks α to minimise prediction error, which tolerates small "
                   "spurious coefficients: try the **CV (1-SE rule)** in the sidebar's Live Lab to see "
                   "selection get cleaner.")
    with b:
        jac = c_load("summary_selection")
        fig = go.Figure()
        for m in ["Lasso", "ElasticNet"]:
            s = jac[jac.model == m].set_index("condition").reindex(ORDER)
            fig.add_trace(go.Bar(x=ORDER, y=s.jaccard, name=m, marker_color=COLORS[m],
                                 hovertemplate=m + " %{x}: %{y:.3f}<extra></extra>"))
        fig.update_yaxes(range=[0, 1], title_text="mean pairwise Jaccard")
        fig.update_layout(bargap=0.3, bargroupgap=0.08, legend=dict(orientation="h", x=0, y=1.12))
        show(static(fig, "Selection stability across datasets", 300))

    st.markdown("**Paired Wilcoxon tests on test RMSE** (same 25 datasets per condition; Holm-corrected "
                "across all 30 comparisons)")
    tc = st.radio("Condition", ORDER, horizontal=True, index=2, key="test_c")
    tt = tests[tests.condition == tc].copy()
    tt["significant (Holm < 0.05)"] = np.where(tt.p_holm < 0.05, "✔ yes", "no")
    st.dataframe(tt.drop(columns="condition").style.format(
        {"mean_difference": "{:+.4f}", "p_value": "{:.2e}", "p_holm": "{:.2e}"}), hide_index=True)
    st.info("**Takeaway:** all linear models predict almost equally well at every ρ (differences of about "
            "0.04 RMSE). The real damage from multicollinearity is to the **coefficients**: OLS error "
            "roughly triples from low to high ρ, and Lasso/ElasticNet halve it. Ridge only beats OLS "
            "significantly at high ρ.")

# ================================================================= TAB 5
with tabs[4]:
    st.subheader("Real data: does the story hold outside the simulation?")
    st.markdown("Real data has **no known true coefficients**, so the questions change: *how collinear is "
                "it?*, *who predicts best?*, *whose coefficients are stable?*. **Semi-synthetic mode** "
                "brings ground truth back by keeping the real features and inventing the target.")
    src = st.radio("Data source", ["Example: diabetes (built into scikit-learn)", "Upload a CSV"],
                   horizontal=True)
    raw = None
    if src.startswith("Example"):
        raw = R.load_example()
        st.caption("442 patients, 10 baseline measurements, target = disease progression after one year. "
                   "Blood-serum features s1 and s2 correlate at about 0.9.")
    else:
        up = st.file_uploader("CSV file (numeric regression target; up to 5,000 rows are used)", type=["csv"])
        if up is not None:
            try:
                raw = pd.read_csv(up, sep=None, engine="python")
            except Exception as e:  # noqa: BLE001 - show any parse problem to the user
                st.error(f"Could not read the file: {e}")
    if raw is not None:
        with st.expander(f"Preview: {raw.shape[0]} rows × {raw.shape[1]} columns"):
            st.dataframe(raw.head(20))
        numeric = [c for c in raw.columns if pd.api.types.is_numeric_dtype(raw[c])]
        if not numeric:
            st.error("No numeric column found to use as the target.")
            st.stop()
        default_t = "disease_progression" if "disease_progression" in numeric else numeric[-1]
        t1, t2 = st.columns([1, 3])
        target = t1.selectbox("Target (y)", numeric, index=numeric.index(default_t))
        feats = t2.multiselect("Features (X)", [c for c in raw.columns if c != target],
                               default=[c for c in raw.columns if c != target])
        try:
            Xr, yr_, notes, warns = R.prepare(raw, target, feats)
        except ValueError as e:
            st.error(str(e))
            st.stop()
        for w in warns:
            st.warning(w)
        if notes:
            with st.expander(f"Preprocessing log ({len(notes)} steps)"):
                st.markdown("\n".join(f"- {x}" for x in notes))
        cols = list(Xr.columns)

        # ---- A. diagnosis
        st.markdown("### A · Collinearity diagnosis")
        dg = R.diagnose(Xr)
        lv = dict(zip(STUDY_COND.condition, STUDY_COND.condition_number))
        if dg["cond"] < lv["low"]:
            place = "below the study's **low** condition"
        elif dg["cond"] < lv["moderate"]:
            place = "between the study's **low** and **moderate** conditions"
        elif dg["cond"] < lv["high"]:
            place = "between the study's **moderate** and **high** conditions"
        else:
            place = "**beyond** the study's high condition"
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Rows used", len(Xr)); m2.metric("Features", len(cols))
        m3.metric("Condition number", f"{dg['cond']:.0f}"); m4.metric("Max VIF", f"{dg['vif'].max():.1f}")
        st.markdown(f"On the simulation's scale this dataset sits {place} "
                    f"(study: low {lv['low']:.0f}, moderate {lv['moderate']:.0f}, high {lv['high']:.0f}).")
        a, b = st.columns([1.1, 1])
        with a:
            show_cols = list(dg["vif"].index[:40])
            Cs = Xr[show_cols].corr()
            fig = go.Figure(go.Heatmap(z=Cs.values, x=show_cols, y=show_cols, zmin=-1, zmax=1,
                                       colorscale=A.DIVERGING, colorbar=dict(thickness=10, title="r"),
                                       hovertemplate="%{x} vs %{y}: r = %{z:.2f}<extra></extra>"))
            fig.update_yaxes(autorange="reversed")
            show(static(fig, "Correlation matrix" + (" (40 highest-VIF features)" if len(cols) > 40 else ""), 460))
        with b:
            v = dg["vif"].head(20)[::-1]
            fig = go.Figure(go.Bar(x=v.values, y=v.index, orientation="h", marker_color=INK2,
                                   hovertemplate="%{y}: VIF %{x:.1f}<extra></extra>"))
            for t in (5, 10):
                fig.add_vline(x=t, line=dict(color=INK, width=1, dash="dot"),
                              annotation_text=f"VIF {t}", annotation_font_color=INK)
            show(static(fig, "Variance inflation factor (top 20)", 460))
        with st.expander("Most correlated pairs"):
            st.dataframe(dg["pairs"].style.format({"r": "{:+.3f}"}), hide_index=True)

        # ---- B. prediction
        st.markdown("### B · Who predicts best? (5-fold cross-validation)")
        with st.spinner("Cross-validating 5 models…"):
            cvp = st.cache_data(R.cv_prediction, show_spinner=False)(Xr, yr_, l1)
        fig = go.Figure(go.Bar(x=cvp.model, y=cvp.RMSE, marker_color=[COLORS[m] for m in cvp.model],
                               error_y=dict(type="data", array=cvp.RMSE_sd, thickness=1.5, width=5),
                               text=[f"{v:.3g}" for v in cvp.RMSE], textposition="outside",
                               hovertemplate="%{x}: RMSE %{y:.4g}<extra></extra>"))
        fig.update_yaxes(title_text=f"RMSE ({target})", rangemode="tozero")
        a, b = st.columns([1.3, 1])
        with a:
            show(static(fig, "Cross-validated RMSE (± SD over folds)", 360))
        with b:
            st.dataframe(cvp.set_index("model").style.format("{:.4g}"))
            st.caption("α is re-tuned inside every training fold, so these scores are honest. Similar "
                       "scores for the linear models are expected: collinearity hurts coefficients "
                       "more than predictions.")

        # ---- C. stability
        st.markdown("### C · Whose coefficients are stable? (bootstrap)")
        st.markdown("Each model is refit on many resampled copies of the data. **Long whiskers** or "
                    "**sign flips** mean the data can't pin the coefficient down, which is the "
                    "real-data symptom of multicollinearity. Coefficients are standardized "
                    "(effect of a one-SD change), so features with different units compare fairly.")
        B = st.select_slider("Bootstrap resamples", [20, 50, 100, 200], 50)
        with st.spinner("Tuning α and bootstrapping…"):
            ta = st.cache_data(R.tuned_alphas, show_spinner=False)(Xr, yr_, l1)
            boot = st.cache_data(R.bootstrap, show_spinner=False)(Xr, yr_, ta, l1, B)
        st.caption("α tuned by CV on the full data: " + ", ".join(f"{m} {a:.3g}" for m, a in ta.items()))
        stab = R.stability_table(boot, cols)
        order = list(dg["vif"].index[:20])
        fig = go.Figure()
        for i, m in enumerate(LINEAR):
            s = stab[stab.model == m].set_index("feature").reindex(order)
            fig.add_trace(go.Scatter(x=s["mean"], y=order, mode="markers", name=m,
                                     error_x=dict(type="data", array=1.96 * s["sd"], thickness=1.5, width=0),
                                     marker=dict(size=9, color=COLORS[m], line=dict(width=1.5, color="white")),
                                     offsetgroup=m, hovertemplate=m + " %{y}: %{x:.3g}<extra></extra>"))
        fig.update_layout(scattermode="group", legend=dict(orientation="h", x=0, y=1.06),
                          height=max(380, 34 * len(order) + 120))
        fig.update_yaxes(autorange="reversed")
        fig.add_vline(x=0, line=dict(color="#c2c2c2", width=1))
        fig.update_xaxes(title_text="standardized coefficient (mean ± 1.96 SD over resamples)")
        show(static(fig, "Bootstrap coefficient spread (features ordered by VIF, highest first)",
                    max(380, 34 * len(order) + 120)))
        piv = stab.pivot(index="feature", columns="model", values="sign_flips").reindex(order)[LINEAR]
        sel = stab[stab.model.isin(["Lasso", "ElasticNet"])].pivot(index="feature", columns="model",
                                                                   values="selected").reindex(order)
        tbl = pd.concat({"sign-flip rate": piv, "kept in % of resamples": sel}, axis=1)
        st.dataframe(tbl.style.format("{:.0%}"))

        # ---- D. semi-synthetic
        st.markdown("### D · Semi-synthetic mode: real features, known truth")
        st.markdown("Keep the real (standardized) features, choose which ones *truly* matter, and generate "
                    "the target as  y = 10 + Σ βⱼ·xⱼ + noise  with random β between 1 and 3 in size. Now every "
                    "metric from the study (coefficient error, selection F1) works on real correlation structure.")
        s1, s2, s3, s4 = st.columns(4)
        mode = s1.radio("True features", ["most correlated", "random", "manual"],
                        help="'most correlated' takes one feature from each of the most correlated pairs "
                             "and leaves its partner as noise: the hardest case for every method.")
        kmax = max(1, min(10, len(cols) - 1))
        k = s2.slider("How many true features", 1, kmax, min(3, kmax))
        r2 = s3.slider("Signal strength (target R²)", 0.3, 0.95, 0.8, 0.05)
        reps_s = s4.select_slider("Repetitions", [10, 20, 30, 50], 20)
        manual = st.multiselect("Pick the true features", cols, default=cols[:k]) if mode == "manual" else ()
        if mode == "manual" and not manual:
            st.info("Pick at least one feature.")
        elif st.button("▶ Run semi-synthetic study", type="primary"):
            idx = R.pick_true(Xr, k, mode, manual)
            bar = st.progress(0.0, "Running repetitions…")
            out, beta, selfreq, nsd = R.semi_synthetic(Xr, idx, r2, reps_s, l1,
                                                       progress=lambda p: bar.progress(p, "Running repetitions…"))
            bar.empty()
            st.session_state.semi = (out, beta, selfreq, nsd, cols)
        if "semi" in st.session_state and st.session_state.semi[4] == cols:
            out, beta, selfreq, nsd, _ = st.session_state.semi
            truth_names = [c for c, b_ in zip(cols, beta) if b_ != 0]
            st.markdown("True features: " + ", ".join(f"**{c}** (β = {b_:+.2f})"
                                                      for c, b_ in zip(cols, beta) if b_ != 0)
                        + f" · noise SD {nsd:.2f}")
            summ = out.groupby("model")[["coef_RMSE", "test_RMSE", "selected", "precision", "recall", "F1"]] \
                .mean().reindex(LINEAR)
            a, b = st.columns(2)
            for colm, title, ax in [("coef_RMSE", "Coefficient RMSE vs truth (lower is better)", a),
                                    ("F1", "Selection F1 (higher is better)", b)]:
                g = out.groupby("model")[colm].agg(["mean", "std", "count"]).reindex(LINEAR)
                fig = go.Figure(go.Bar(x=LINEAR, y=g["mean"], marker_color=[COLORS[m] for m in LINEAR],
                                       error_y=dict(type="data", array=1.96 * g["std"] / np.sqrt(g["count"]),
                                                    thickness=1.5, width=5),
                                       hovertemplate="%{x}: %{y:.3f}<extra></extra>"))
                fig.update_yaxes(rangemode="tozero")
                with ax:
                    show(static(fig, title, 330))
            st.dataframe(summ.style.format("{:.3f}"))
            fig = go.Figure()
            for m in ["Lasso", "ElasticNet"]:
                fig.add_trace(go.Bar(x=cols, y=selfreq[m], name=m, marker_color=COLORS[m],
                                     hovertemplate=m + " %{x}: kept %{y:.0%}<extra></extra>"))
            fig.update_xaxes(ticktext=[f"<b>{c} ★</b>" if c in truth_names else c for c in cols], tickvals=cols)
            fig.update_yaxes(range=[0, 1.05], tickformat=".0%", title_text="kept in % of repetitions")
            fig.update_layout(bargap=0.25, legend=dict(orientation="h", x=0, y=1.12))
            show(static(fig, "How often each feature was kept (★ = truly relevant)", 360, bottom=90))
            st.caption("All models here choose α by internal CV, like the study. If OLS has the lowest "
                       "coefficient error, this dataset's collinearity is mild. Check section A.")
