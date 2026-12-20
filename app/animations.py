"""The five step-by-step animations.

Each animation has a compute_* function (pure numpy, returns a dict of frame data)
and a fig_* function (builds a Plotly figure with Play/Pause, a frame slider and a
caption per frame). gif_export.py renders the same dicts to GIF.
"""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sim import (FEATURES, BETA, LINEAR, COLORS, INK, INK2, GRID, AXIS, P,
                 simulate, fit_linear, condition_number, GRIDS)

FONT = "system-ui, -apple-system, Segoe UI, sans-serif"
DIVERGING = [[0, "#1b64be"], [0.5, "#efefef"], [1, "#ec4647"]]  # blue <-> gray <-> red
TRUE_TICKS = [f for f, b in zip(FEATURES, BETA) if b != 0]
BIAS_C, VAR_C = "#6a4ce2", "#ec4647"  # violet / red: not used by any model


def style(fig, title, height):
    fig.update_layout(
        template="plotly_white", height=height, paper_bgcolor="white", plot_bgcolor="white",
        title=dict(text=title, x=0, xanchor="left", font=dict(size=14, color=INK)),
        font=dict(family=FONT, color=INK2, size=12), barcornerradius=3,
        margin=dict(l=60, r=20, t=95, b=110), hoverlabel=dict(font_family=FONT))
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zerolinecolor=AXIS)
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zerolinecolor=AXIS)
    for a in fig.layout.annotations:  # subplot titles in primary ink
        a.font = dict(size=13, color=INK, family=FONT)
    return fig


def add_player(fig, labels, duration, prefix):
    """Video-style controls: Play / Pause buttons plus a draggable frame slider."""
    names = [str(i) for i in range(len(labels))]
    play = dict(frame=dict(duration=duration, redraw=True), transition=dict(duration=0),
                fromcurrent=True, mode="immediate")
    pause = dict(frame=dict(duration=0, redraw=False), transition=dict(duration=0), mode="immediate")
    fig.update_layout(
        updatemenus=[dict(type="buttons", direction="left", showactive=False,
                          x=0, y=-0.06, xanchor="left", yanchor="top", pad=dict(t=0, r=10),
                          buttons=[dict(label="▶ Play", method="animate", args=[None, play]),
                                   dict(label="⏸ Pause", method="animate", args=[[None], pause])])],
        sliders=[dict(active=0, x=0.16, len=0.84, y=-0.03, yanchor="top", pad=dict(t=0),
                      currentvalue=dict(prefix=prefix, font=dict(color=INK, size=12)),
                      steps=[dict(method="animate", label=l,
                                  args=[[n], dict(mode="immediate", transition=dict(duration=0),
                                                  frame=dict(duration=0, redraw=True))])
                             for n, l in zip(names, labels)])])
    return fig


def _sym_range(values, pad=1.12):
    m = float(np.nanmax(np.abs(values))) * pad
    return [-m, m]


# ---------------------------------------------------------------- 1. correlation sweep
def compute_rho_sweep(n, noise, seed, alphas, l1_ratio, steps=20):
    rhos = np.linspace(0.0, 0.95, steps)
    frames = []
    for rho in rhos:
        X, y = simulate(n, rho, noise, seed)
        coefs = {m: fit_linear(X, y, m, alphas.get(m), l1_ratio)[0] for m in LINEAR}
        frames.append(dict(rho=rho, corr=np.corrcoef(X, rowvar=False), coefs=coefs,
                           cond=condition_number(X),
                           err={m: float(np.sqrt(np.mean((b - BETA) ** 2))) for m, b in coefs.items()}))
    return dict(frames=frames)


def caption_rho(f):
    errs = " · ".join(f"{m} {f['err'][m]:.2f}" for m in LINEAR)
    return (f"<b>ρ = {f['rho']:.2f}</b>  ·  condition number {f['cond']:.0f}"
            f"<br><span style='font-size:12px'>Coefficient error (RMSE vs truth): {errs}</span>")


def fig_rho_sweep(d, duration=500):
    fr = d["frames"]
    fig = make_subplots(rows=4, cols=2, column_widths=[0.36, 0.64], horizontal_spacing=0.08,
                        vertical_spacing=0.06,
                        specs=[[{"rowspan": 4}, {}], [None, {}], [None, {}], [None, {}]],
                        subplot_titles=["Correlation between the 30 features"] + LINEAR)
    f0 = fr[0]
    fig.add_trace(go.Heatmap(z=f0["corr"], x=FEATURES, y=FEATURES, zmin=-1, zmax=1,
                             colorscale=DIVERGING, colorbar=dict(len=0.5, y=0.75, x=0.33, thickness=10),
                             hovertemplate="%{x} vs %{y}: r = %{z:.2f}<extra></extra>"), 1, 1)
    for i, m in enumerate(LINEAR):
        fig.add_trace(go.Bar(x=FEATURES, y=f0["coefs"][m], marker_color=COLORS[m], name=m,
                             showlegend=False, hovertemplate="%{x}: %{y:.2f}<extra>" + m + "</extra>"),
                      i + 1, 2)
    for i, m in enumerate(LINEAR):  # truth markers (static)
        fig.add_trace(go.Scatter(x=FEATURES, y=BETA, mode="markers", name="True coefficient",
                                 marker=dict(symbol="line-ew", size=14, color=INK, line=dict(width=2.5, color=INK)),
                                 showlegend=(i == 0), hovertemplate="%{x} true: %{y}<extra></extra>"),
                      i + 1, 2)
    yr = _sym_range([f["coefs"][m] for f in fr for m in LINEAR])
    for i in range(4):
        fig.update_yaxes(range=yr, row=i + 1, col=2)
        fig.update_xaxes(tickvals=TRUE_TICKS, showticklabels=(i == 3), row=i + 1, col=2)
    fig.update_xaxes(tickvals=TRUE_TICKS, row=1, col=1)
    fig.update_yaxes(tickvals=TRUE_TICKS, autorange="reversed", row=1, col=1)
    fig.frames = [go.Frame(name=str(k), traces=[0, 1, 2, 3, 4],
                           data=[go.Heatmap(z=f["corr"])] + [go.Bar(y=f["coefs"][m]) for m in LINEAR],
                           layout=dict(title_text=caption_rho(f)))
                  for k, f in enumerate(fr)]
    fig.update_layout(legend=dict(orientation="h", x=1, xanchor="right", y=1.08))
    style(fig, caption_rho(f0), 720)
    return add_player(fig, [f"{f['rho']:.2f}" for f in fr], duration, "ρ = ")


# ---------------------------------------------------------------- 2. regularization path
def compute_path(X, y, l1_ratio, steps=40):
    Z = (X - X.mean(0)) / X.std(0)
    yc = y - y.mean()
    amax = np.max(np.abs(Z.T @ yc)) / len(y)  # smallest Lasso alpha with every coef = 0
    grids = {"Ridge": np.logspace(-2, np.log10(50 * len(y)), steps),
             "Lasso": np.geomspace(amax * 1e-3, amax * 1.05, steps),
             "ElasticNet": np.geomspace(amax * 1e-3, amax * 1.05 / l1_ratio, steps)}
    paths = {}
    for m, g in grids.items():
        # coefficients on the standardized scale: comparable across features
        paths[m] = np.array([fit_linear(Z, y, m, a, l1_ratio)[0] for a in g])
    truth_std = BETA * X.std(0)
    return dict(grids=grids, paths=paths, truth=truth_std, steps=steps)


def caption_path(d, k):
    parts = []
    for m in ["Ridge", "Lasso", "ElasticNet"]:
        b = d["paths"][m][k]
        nz = np.abs(b) > 1e-8
        txt = f"{m} α={d['grids'][m][k]:.3g}: {nz.sum()} non-zero"
        if m != "Ridge" and k > 0:
            prev = np.abs(d["paths"][m][k - 1]) > 1e-8
            gone = [FEATURES[j] for j in np.flatnonzero(prev & ~nz)]
            if gone:
                star = " (a TRUE feature!)" if any(BETA[FEATURES.index(g)] != 0 for g in gone) else ""
                txt += f", just dropped {', '.join(gone[:4])}{'…' if len(gone) > 4 else ''}{star}"
        parts.append(txt)
    return f"<b>Step {k + 1}/{d['steps']}: penalty growing →</b><br><span style='font-size:12px'>" + \
        "<br>".join(parts) + "</span>"


def fig_path(d, duration=350):
    models = ["Ridge", "Lasso", "ElasticNet"]
    fig = make_subplots(rows=3, cols=2, column_widths=[0.5, 0.5], horizontal_spacing=0.09,
                        vertical_spacing=0.1,
                        subplot_titles=[t for m in models for t in
                                        (f"{m}: coefficients now", f"{m}: path as α grows")])
    bar_idx, mark_idx = [], []
    yr = _sym_range(np.concatenate([d["paths"][m].ravel() for m in models]))
    for i, m in enumerate(models):
        r = i + 1
        bar_idx.append(len(fig.data))
        fig.add_trace(go.Bar(x=FEATURES, y=d["paths"][m][0], marker_color=COLORS[m], showlegend=False,
                             hovertemplate="%{x}: %{y:.2f}<extra>" + m + "</extra>"), r, 1)
        fig.add_trace(go.Scatter(x=FEATURES, y=d["truth"], mode="markers", name="True coefficient",
                                 marker=dict(symbol="line-ew", size=14, line=dict(width=2.5, color=INK)),
                                 showlegend=(i == 0), hoverinfo="skip"), r, 1)
        for j in range(P):
            real = BETA[j] != 0
            fig.add_trace(go.Scatter(x=d["grids"][m], y=d["paths"][m][:, j], mode="lines",
                                     line=dict(width=2 if real else 1,
                                               color=COLORS[m] if real else "#c9c9c9"),
                                     showlegend=False, name=FEATURES[j],
                                     hovertemplate=FEATURES[j] + ": %{y:.2f} at α=%{x:.3g}<extra></extra>"),
                          r, 2)
        mark_idx.append(len(fig.data))
        a0 = d["grids"][m][0]
        fig.add_trace(go.Scatter(x=[a0, a0], y=yr, mode="lines", line=dict(color=INK, width=1.5, dash="dot"),
                                 showlegend=False, hoverinfo="skip"), r, 2)
        fig.update_xaxes(type="log", title_text="α (log scale)" if r == 3 else None, row=r, col=2)
        fig.update_xaxes(tickvals=TRUE_TICKS, row=r, col=1)
        fig.update_yaxes(range=yr, row=r, col=1)
        fig.update_yaxes(range=yr, row=r, col=2)
    frames = []
    for k in range(d["steps"]):
        data = []
        for m in models:
            a = d["grids"][m][k]
            data += [go.Bar(y=d["paths"][m][k]), go.Scatter(x=[a, a], y=yr)]
        frames.append(go.Frame(name=str(k), data=data,
                               traces=[t for pair in zip(bar_idx, mark_idx) for t in pair],
                               layout=dict(title_text=caption_path(d, k))))
    fig.frames = frames
    fig.update_layout(legend=dict(orientation="h", x=1, xanchor="right", y=1.1))
    style(fig, caption_path(d, 0), 780)
    fig.update_layout(margin=dict(t=120))
    return add_player(fig, [str(k + 1) for k in range(d["steps"])], duration, "step ")


# ---------------------------------------------------------------- 3. repeated experiments
def compute_repeated(n, rho, noise, alphas, l1_ratio, reps=100, seed0=1000):
    """Fit every model on `reps` fresh datasets; track X1 (true 3) and X2 (true 0, correlated with X1)."""
    b = {m: np.zeros((reps, P)) for m in LINEAR}
    for r in range(reps):
        X, y = simulate(n, rho, noise, seed0 + r)
        for m in LINEAR:
            b[m][r] = fit_linear(X, y, m, alphas.get(m), l1_ratio)[0]
    checkpoints = list(range(5, reps + 1, 5))
    return dict(b=b, rho=rho, checkpoints=checkpoints)


def caption_repeated(d, k):
    sd = " · ".join(f"{m} {d['b'][m][:k, 0].std(ddof=1):.2f}" for m in LINEAR)
    zero = " · ".join(f"{m} {np.mean(np.abs(d['b'][m][:k, 1]) < 1e-8) * 100:.0f}%"
                      for m in ["Lasso", "ElasticNet"])
    return (f"<b>After {k} datasets (ρ = {d['rho']:.2f})</b><br><span style='font-size:12px'>"
            f"Spread of X1's estimate (SD): {sd}<br>X2 (a noise feature) set exactly to 0: {zero}</span>")


def fig_repeated(d, duration=400):
    fig = make_subplots(rows=2, cols=2, subplot_titles=LINEAR, horizontal_spacing=0.1, vertical_spacing=0.14)
    allb1 = np.concatenate([d["b"][m][:, 0] for m in LINEAR])
    allb2 = np.concatenate([d["b"][m][:, 1] for m in LINEAR])
    xr = [min(allb1.min(), 3) - 0.15, max(allb1.max(), 3) + 0.15]
    yr = [min(allb2.min(), 0) - 0.15, max(allb2.max(), 0) + 0.15]
    k0 = d["checkpoints"][0]
    for i, m in enumerate(LINEAR):
        r, c = i // 2 + 1, i % 2 + 1
        fig.add_trace(go.Scatter(x=d["b"][m][:k0, 0], y=d["b"][m][:k0, 1], mode="markers", name=m,
                                 marker=dict(size=9, color=COLORS[m], opacity=0.75, line=dict(width=1, color="white")),
                                 showlegend=False,
                                 hovertemplate="β₁=%{x:.2f}, β₂=%{y:.2f}<extra>" + m + "</extra>"), r, c)
    for i, m in enumerate(LINEAR):
        r, c = i // 2 + 1, i % 2 + 1
        fig.add_trace(go.Scatter(x=[3], y=[0], mode="markers", name="Truth (3, 0)", showlegend=(i == 0),
                                 marker=dict(symbol="star", size=16, color=INK, line=dict(width=2, color="white")),
                                 hoverinfo="skip"), r, c)
        fig.update_xaxes(range=xr, title_text="β₁ estimate (X1, true = 3)" if r == 2 else None, row=r, col=c)
        fig.update_yaxes(range=yr, title_text="β₂ estimate (X2, true = 0)" if c == 1 else None, row=r, col=c)
    fig.frames = [go.Frame(name=str(j), traces=[0, 1, 2, 3],
                           data=[go.Scatter(x=d["b"][m][:k, 0], y=d["b"][m][:k, 1]) for m in LINEAR],
                           layout=dict(title_text=caption_repeated(d, k)))
                  for j, k in enumerate(d["checkpoints"])]
    fig.update_layout(legend=dict(orientation="h", x=1, xanchor="right", y=1.1))
    style(fig, caption_repeated(d, k0), 720)
    fig.update_layout(margin=dict(t=110))
    return add_player(fig, [str(k) for k in d["checkpoints"]], duration, "datasets: ")


# ---------------------------------------------------------------- 4. inside the optimizer
def _soft(v, t):
    return np.sign(v) * np.maximum(np.abs(v) - t, 0.0)


def _en_radius(theta, a, c):
    """Distance from origin to the ElasticNet penalty level set a|b|1 + (1-a)/2 |b|² = c."""
    u1 = np.abs(np.cos(theta)) + np.abs(np.sin(theta))
    if a >= 1:
        return c / u1
    return (-a * u1 + np.sqrt((a * u1) ** 2 + 2 * (1 - a) * c)) / (1 - a)


def compute_optimizer(rho, lam_ridge, lam_lasso, lam_en, l1_ratio, beta=(2.0, 0.6),
                      start=(-0.5, 3.0), iters=60):
    """Two correlated features. Loss = ½(b-β)ᵀΣ(b-β), Σ = [[1,ρ],[ρ,1]] (population least squares).
    Ridge: gradient descent. Lasso / ElasticNet: proximal gradient (ISTA)."""
    S = np.array([[1, rho], [rho, 1.0]])
    beta = np.array(beta)
    a = l1_ratio
    L = 1 + abs(rho)
    paths = {}
    b = np.array(start, float); p = [b.copy()]
    lr = 1 / (L + lam_ridge)
    for _ in range(iters):
        b = b - lr * (S @ (b - beta) + lam_ridge * b); p.append(b.copy())
    paths["Ridge"] = np.array(p)
    b = np.array(start, float); p = [b.copy()]
    for _ in range(iters):
        b = _soft(b - (1 / L) * (S @ (b - beta)), lam_lasso / L); p.append(b.copy())
    paths["Lasso"] = np.array(p)
    b = np.array(start, float); p = [b.copy()]
    lr = 1 / (L + lam_en * (1 - a))
    for _ in range(iters):
        g = S @ (b - beta) + lam_en * (1 - a) * b
        b = _soft(b - lr * g, lr * lam_en * a); p.append(b.copy())
    paths["ElasticNet"] = np.array(p)
    # exact solutions (for region size / tangent contour)
    sol = {m: paths[m][-1] for m in paths}
    sol["Ridge"] = np.linalg.solve(S + lam_ridge * np.eye(2), S @ beta)
    th = np.linspace(0, 2 * np.pi, 361)
    regions = {
        "Ridge": np.linalg.norm(sol["Ridge"]) * np.c_[np.cos(th), np.sin(th)],
        "Lasso": np.abs(sol["Lasso"]).sum() * np.c_[np.cos(th), np.sin(th)]
                 / (np.abs(np.cos(th)) + np.abs(np.sin(th)))[:, None],
    }
    s = sol["ElasticNet"]
    c = a * np.abs(s).sum() + (1 - a) / 2 * (s @ s)
    regions["ElasticNet"] = _en_radius(th, a, c)[:, None] * np.c_[np.cos(th), np.sin(th)]
    g1 = np.linspace(-1.5, 3.5, 120)
    B1, B2 = np.meshgrid(g1, g1)
    D1, D2 = B1 - beta[0], B2 - beta[1]
    loss = 0.5 * (D1 ** 2 + 2 * rho * D1 * D2 + D2 ** 2)
    lossat = {m: 0.5 * (sol[m] - beta) @ S @ (sol[m] - beta) for m in sol}
    shown = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 22, 26, 30, 35, 40, 45, 50, 55, 60]
    return dict(paths=paths, sol=sol, regions=regions, grid=g1, loss=loss, lossat=lossat,
                beta=beta, rho=rho, shown=[k for k in shown if k <= iters])


def caption_opt(d, k, last):
    pos = " · ".join(f"{m} ({d['paths'][m][k][0]:.2f}, {d['paths'][m][k][1]:.2f})"
                     for m in ["Ridge", "Lasso", "ElasticNet"])
    txt = f"<b>Iteration {k}</b><br><span style='font-size:12px'>Position (β₁, β₂): {pos}"
    if last:
        lz = abs(d["sol"]["Lasso"][1]) < 1e-9
        txt += ("<br>Lasso stops on a <b>corner</b> of the diamond, so β₂ = 0 exactly. "
                if lz else "<br>Lasso's penalty is too weak here to zero β₂: raise λ (Lasso). ")
        txt += "Ridge meets the circle on a smooth edge, so both stay non-zero."
    return txt + "</span>"


def fig_optimizer(d, duration=300):
    models = ["Ridge", "Lasso", "ElasticNet"]
    titles = ["Ridge: L2 penalty (circle)", "Lasso: L1 penalty (diamond)", "ElasticNet: L1 + L2 (rounded diamond)"]
    fig = make_subplots(rows=1, cols=3, subplot_titles=titles, horizontal_spacing=0.06)
    g = d["grid"]
    moving = []
    for i, m in enumerate(models):
        c = i + 1
        fig.add_trace(go.Contour(x=g, y=g, z=d["loss"], showscale=False, contours_coloring="lines",
                                 colorscale=[[0, "#bdbdbd"], [1, "#bdbdbd"]], ncontours=14,
                                 line_width=1, hoverinfo="skip"), 1, c)
        lv = d["lossat"][m]
        fig.add_trace(go.Contour(x=g, y=g, z=d["loss"], showscale=False, contours_coloring="lines",
                                 contours=dict(start=lv, end=lv, size=1), colorscale=[[0, INK], [1, INK]],
                                 line=dict(width=1.5, dash="dash"), hoverinfo="skip"), 1, c)
        reg = d["regions"][m]
        fig.add_trace(go.Scatter(x=reg[:, 0], y=reg[:, 1], fill="toself", mode="lines",
                                 line=dict(color=COLORS[m], width=2), fillcolor=COLORS[m],
                                 opacity=0.35, name="Penalty budget", showlegend=(i == 0), hoverinfo="skip"), 1, c)
        fig.add_trace(go.Scatter(x=[d["beta"][0]], y=[d["beta"][1]], mode="markers+text",
                                 text=["OLS"], textposition="top right", textfont=dict(color=INK),
                                 marker=dict(symbol="star", size=14, color=INK), name="OLS solution (no penalty)",
                                 showlegend=(i == 0), hoverinfo="skip"), 1, c)
        p = d["paths"][m]
        moving.append(len(fig.data))
        fig.add_trace(go.Scatter(x=p[:1, 0], y=p[:1, 1], mode="lines", line=dict(color=INK, width=2),
                                 showlegend=False, hoverinfo="skip"), 1, c)
        moving.append(len(fig.data))
        fig.add_trace(go.Scatter(x=p[:1, 0], y=p[:1, 1], mode="markers",
                                 marker=dict(size=12, color=COLORS[m], line=dict(width=2, color="white")),
                                 showlegend=False, hovertemplate="β₁=%{x:.3f}, β₂=%{y:.3f}<extra>" + m + "</extra>"),
                      1, c)
        fig.update_xaxes(range=[g[0], g[-1]], title_text="β₁", zeroline=True, zerolinewidth=1.5, row=1, col=c)
        fig.update_yaxes(range=[g[0], g[-1]], title_text="β₂" if c == 1 else None, zeroline=True,
                         zerolinewidth=1.5, scaleanchor=f"x{'' if c == 1 else c}", row=1, col=c)
    frames = []
    for j, k in enumerate(d["shown"]):
        data = []
        for m in models:
            p = d["paths"][m]
            data += [go.Scatter(x=p[:k + 1, 0], y=p[:k + 1, 1]), go.Scatter(x=p[k:k + 1, 0], y=p[k:k + 1, 1])]
        frames.append(go.Frame(name=str(j), traces=moving, data=data,
                               layout=dict(title_text=caption_opt(d, k, j == len(d["shown"]) - 1))))
    fig.frames = frames
    fig.update_layout(legend=dict(orientation="h", x=1, xanchor="right", y=1.18))
    style(fig, caption_opt(d, 0, False), 560)
    fig.update_layout(margin=dict(t=130))
    return add_player(fig, [str(k) for k in d["shown"]], duration, "iteration ")


# ---------------------------------------------------------------- 5. bias-variance trade-off
def compute_tradeoff(n, rho, noise, l1_ratio, model, reps=30, seed0=5000):
    grid = np.geomspace(GRIDS[model][0], GRIDS[model][-1], 45)
    Xte, yte = simulate(2000, rho, noise, 99999)
    tr = np.zeros((reps, len(grid))); te = np.zeros_like(tr)
    B = np.zeros((reps, len(grid), P))
    for r in range(reps):
        X, y = simulate(n, rho, noise, seed0 + r)
        for j, a in enumerate(grid):
            b, c = fit_linear(X, y, model, a, l1_ratio)
            B[r, j] = b
            tr[r, j] = np.sqrt(np.mean((y - X @ b - c) ** 2))
            te[r, j] = np.sqrt(np.mean((yte - Xte @ b - c) ** 2))
    bias2 = ((B.mean(0) - BETA) ** 2).sum(1)
    var = B.var(0, ddof=1).sum(1)
    test = te.mean(0)
    # keep the informative range: stop once test error exceeds 1.5x its minimum
    over = np.flatnonzero(test > 1.5 * test.min())
    over = over[over > np.argmin(test)]
    end = int(over[0]) + 1 if len(over) else len(grid)
    s = slice(0, end)
    return dict(grid=grid[s], train=tr.mean(0)[s], test=test[s], bias2=bias2[s], var=var[s],
                model=model, best=int(np.argmin(test)), reps=reps)


def caption_trade(d, k):
    t = (f"<b>{d['model']} · α = {d['grid'][k]:.3g}</b><br><span style='font-size:12px'>"
         f"train RMSE {d['train'][k]:.3f} · test RMSE {d['test'][k]:.3f} · "
         f"coef bias² {d['bias2'][k]:.3f} · coef variance {d['var'][k]:.3f}  (averaged over {d['reps']} datasets)")
    if k == len(d["grid"]) - 1:
        t += f"<br>Lowest test error at α = {d['grid'][d['best']]:.3g}: the sweet spot between too little and too much penalty"
    return t + "</span>"


def fig_tradeoff(d, duration=300):
    g = d["grid"]
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1,
                        subplot_titles=["Prediction error vs penalty", "Coefficient error = bias² + variance"])
    series = [("Test RMSE", d["test"], dict(color=COLORS[d["model"]], width=2.5), 1),
              ("Train RMSE", d["train"], dict(color=INK2, width=2, dash="dash"), 1),
              ("Bias²", d["bias2"], dict(color=BIAS_C, width=2.5), 2),
              ("Variance", d["var"], dict(color=VAR_C, width=2.5, dash="dot"), 2),
              ("Total (bias² + variance)", d["bias2"] + d["var"], dict(color=INK, width=1.5), 2)]
    for name, y, line, col in series:
        fig.add_trace(go.Scatter(x=g[:1], y=y[:1], mode="lines+markers", name=name, line=line,
                                 marker=dict(size=6), hovertemplate=name + ": %{y:.3f} at α=%{x:.3g}<extra></extra>"),
                      1, col)
    fig.update_xaxes(type="log", range=[np.log10(g[0]) - 0.1, np.log10(g[-1]) + 0.1], title_text="α (log scale)")
    lo1 = min(d["test"].min(), d["train"].min()); hi1 = max(d["test"].max(), d["train"].max())
    fig.update_yaxes(range=[lo1 - 0.05 * (hi1 - lo1), hi1 + 0.08 * (hi1 - lo1)], title_text="RMSE", row=1, col=1)
    hi2 = (d["bias2"] + d["var"]).max()
    fig.update_yaxes(range=[-0.03 * hi2, hi2 * 1.08], title_text="squared error of coefficients", row=1, col=2)
    frames = []
    for k in range(len(g)):
        data = [go.Scatter(x=g[:k + 1], y=s[1][:k + 1]) for s in series]
        frames.append(go.Frame(name=str(k), traces=list(range(len(series))), data=data,
                               layout=dict(title_text=caption_trade(d, k))))
    fig.frames = frames
    b = d["best"]
    fig.add_vline(x=g[b], line=dict(color=INK, width=1, dash="dot"), row=1, col=1)
    fig.add_annotation(x=np.log10(g[b]), y=1, yref="y domain", xref="x", text="lowest test error",
                       showarrow=False, yanchor="bottom", font=dict(color=INK, size=11))
    fig.update_layout(legend=dict(orientation="h", x=1, xanchor="right", y=1.2))
    style(fig, caption_trade(d, 0), 540)
    fig.update_layout(margin=dict(t=140))
    return add_player(fig, [f"{a:.3g}" for a in g], duration, "α = ")
