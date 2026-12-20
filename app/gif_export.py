"""Render the animation dicts from animations.py to GIF (backup for slides / the meeting).

Uses matplotlib + Pillow only, so no browser or extra renderer is needed.
"""
import io
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from sim import FEATURES, BETA, LINEAR, COLORS, INK, INK2, GRID, P
import animations as A

CMAP = LinearSegmentedColormap.from_list("div", [c for _, c in A.DIVERGING])
TICKS = [FEATURES.index(f) for f in A.TRUE_TICKS]
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": "#c2c2c2",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
                     "axes.spines.top": False, "axes.spines.right": False})


def plain(caption):
    """Plotly caption HTML -> plain text with line breaks."""
    return re.sub(r"<[^>]+>", "", caption.replace("<br>", "\n"))


def _gif(draw, n, duration, figsize):
    fig = plt.figure(figsize=figsize, dpi=90)
    imgs = []
    for k in range(n):
        fig.clf()
        draw(fig, k)
        fig.canvas.draw()
        imgs.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB"))
    plt.close(fig)
    buf = io.BytesIO()
    durs = [duration] * (n - 1) + [3000]  # hold the final frame
    imgs[0].save(buf, format="GIF", save_all=True, append_images=imgs[1:], duration=durs, loop=0)
    return buf.getvalue()


def _bars(ax, b, color, yr, truth=BETA, labels=False):
    ax.bar(range(P), b, color=color, width=0.75)
    ax.scatter(range(P), truth, marker="_", s=90, color=INK, linewidths=2, zorder=3)
    ax.set_ylim(yr); ax.set_xticks(TICKS); ax.axhline(0, color="#c2c2c2", lw=0.8)
    ax.set_xticklabels([FEATURES[i] for i in TICKS] if labels else [])


def gif_rho_sweep(d, duration=500):
    fr = d["frames"]
    yr = A._sym_range([f["coefs"][m] for f in fr for m in LINEAR])

    def draw(fig, k):
        f = fr[k]
        gs = fig.add_gridspec(4, 2, width_ratios=[1, 1.7], left=0.06, right=0.98, top=0.83, bottom=0.07,
                              hspace=0.35, wspace=0.15)
        ax = fig.add_subplot(gs[:, 0])
        ax.imshow(f["corr"], cmap=CMAP, vmin=-1, vmax=1); ax.grid(False)
        ax.set_xticks(TICKS, [FEATURES[i] for i in TICKS]); ax.set_yticks(TICKS, [FEATURES[i] for i in TICKS])
        ax.set_title("Correlation between features", color=INK)
        for i, m in enumerate(LINEAR):
            a = fig.add_subplot(gs[i, 1])
            _bars(a, f["coefs"][m], COLORS[m], yr, labels=(i == 3))
            a.set_title(m, color=INK, loc="left", fontsize=9)
        fig.suptitle(plain(A.caption_rho(f)), x=0.02, ha="left", color=INK, fontsize=10)
    return _gif(draw, len(fr), duration, (11, 6.5))


def gif_path(d, duration=350):
    models = ["Ridge", "Lasso", "ElasticNet"]
    yr = A._sym_range(np.concatenate([d["paths"][m].ravel() for m in models]))

    def draw(fig, k):
        axs = fig.subplots(3, 2, gridspec_kw=dict(left=0.06, right=0.98, top=0.8, bottom=0.07, hspace=0.45))
        for i, m in enumerate(models):
            _bars(axs[i, 0], d["paths"][m][k], COLORS[m], yr, truth=d["truth"], labels=(i == 2))
            axs[i, 0].set_title(f"{m}: coefficients now", color=INK, loc="left", fontsize=9)
            ax = axs[i, 1]
            for j in range(P):
                real = BETA[j] != 0
                ax.plot(d["grids"][m], d["paths"][m][:, j], color=COLORS[m] if real else "#c9c9c9",
                        lw=1.8 if real else 0.8)
            ax.axvline(d["grids"][m][k], color=INK, ls=":", lw=1.2)
            ax.set_xscale("log"); ax.set_ylim(yr)
            ax.set_title(f"{m}: path as α grows", color=INK, loc="left", fontsize=9)
        fig.suptitle(plain(A.caption_path(d, k)), x=0.02, ha="left", color=INK, fontsize=10)
    return _gif(draw, d["steps"], duration, (11, 7))


def gif_repeated(d, duration=400):
    allb1 = np.concatenate([d["b"][m][:, 0] for m in LINEAR])
    allb2 = np.concatenate([d["b"][m][:, 1] for m in LINEAR])
    xr = [min(allb1.min(), 3) - 0.15, max(allb1.max(), 3) + 0.15]
    yr = [min(allb2.min(), 0) - 0.15, max(allb2.max(), 0) + 0.15]

    def draw(fig, j):
        k = d["checkpoints"][j]
        axs = fig.subplots(2, 2, gridspec_kw=dict(left=0.08, right=0.98, top=0.8, bottom=0.09, hspace=0.35))
        for i, m in enumerate(LINEAR):
            ax = axs.flat[i]
            ax.scatter(d["b"][m][:k, 0], d["b"][m][:k, 1], s=28, color=COLORS[m], alpha=0.75,
                       edgecolors="white", linewidths=0.6)
            ax.scatter([3], [0], marker="*", s=180, color=INK, edgecolors="white", zorder=3)
            ax.set_xlim(xr); ax.set_ylim(yr); ax.set_title(m, color=INK, loc="left")
            if i >= 2: ax.set_xlabel("β₁ estimate (X1, true = 3)")
            if i % 2 == 0: ax.set_ylabel("β₂ estimate (X2, true = 0)")
        fig.suptitle(plain(A.caption_repeated(d, k)), x=0.02, ha="left", color=INK, fontsize=10)
    return _gif(draw, len(d["checkpoints"]), duration, (9, 7))


def gif_optimizer(d, duration=300):
    models = ["Ridge", "Lasso", "ElasticNet"]
    g = d["grid"]

    def draw(fig, j):
        k = d["shown"][j]
        axs = fig.subplots(1, 3, gridspec_kw=dict(left=0.05, right=0.98, top=0.72, bottom=0.12, wspace=0.2))
        for ax, m in zip(axs, models):
            ax.contour(g, g, d["loss"], levels=14, colors="#bdbdbd", linewidths=0.8)
            ax.contour(g, g, d["loss"], levels=[d["lossat"][m]], colors=INK, linewidths=1.2, linestyles="--")
            r = d["regions"][m]
            ax.fill(r[:, 0], r[:, 1], color=COLORS[m], alpha=0.35, lw=2, ec=COLORS[m])
            ax.plot(*d["beta"], marker="*", ms=12, color=INK); ax.annotate("OLS", d["beta"], xytext=(5, 5),
                                                                          textcoords="offset points", color=INK)
            p = d["paths"][m]
            ax.plot(p[:k + 1, 0], p[:k + 1, 1], color=INK, lw=1.6)
            ax.plot(p[k, 0], p[k, 1], "o", ms=9, color=COLORS[m], mec="white", mew=1.5)
            ax.axhline(0, color="#c2c2c2", lw=1); ax.axvline(0, color="#c2c2c2", lw=1)
            ax.set_xlim(g[0], g[-1]); ax.set_ylim(g[0], g[-1]); ax.set_aspect("equal")
            ax.set_title(m, color=INK, loc="left"); ax.set_xlabel("β₁")
        axs[0].set_ylabel("β₂")
        fig.suptitle(plain(A.caption_opt(d, k, j == len(d["shown"]) - 1)), x=0.02, ha="left", color=INK, fontsize=10)
    return _gif(draw, len(d["shown"]), duration, (12, 5))


def gif_tradeoff(d, duration=300):
    g = d["grid"]
    tot = d["bias2"] + d["var"]

    def draw(fig, k):
        a1, a2 = fig.subplots(1, 2, gridspec_kw=dict(left=0.07, right=0.98, top=0.72, bottom=0.13, wspace=0.22))
        a1.plot(g[:k + 1], d["test"][:k + 1], color=COLORS[d["model"]], lw=2.2, label="Test RMSE")
        a1.plot(g[:k + 1], d["train"][:k + 1], color=INK2, lw=1.8, ls="--", label="Train RMSE")
        lo = min(d["test"].min(), d["train"].min()); hi = max(d["test"].max(), d["train"].max())
        a1.set_ylim(lo - 0.05 * (hi - lo), hi + 0.08 * (hi - lo)); a1.set_ylabel("RMSE")
        a1.set_title("Prediction error vs penalty", color=INK, loc="left")
        a2.plot(g[:k + 1], d["bias2"][:k + 1], color=A.BIAS_C, lw=2.2, label="Bias²")
        a2.plot(g[:k + 1], d["var"][:k + 1], color=A.VAR_C, lw=2.2, ls=":", label="Variance")
        a2.plot(g[:k + 1], tot[:k + 1], color=INK, lw=1.4, label="Total")
        a2.set_ylim(-0.03 * tot.max(), tot.max() * 1.08)
        a2.set_title("Coefficient error = bias² + variance", color=INK, loc="left")
        for ax, loc in ((a1, "upper left"), (a2, "upper center")):
            ax.set_xscale("log"); ax.set_xlim(g[0] / 1.3, g[-1] * 1.3); ax.set_xlabel("α (log scale)")
            ax.legend(frameon=False, loc=loc)
        fig.suptitle(plain(A.caption_trade(d, k)), x=0.02, ha="left", color=INK, fontsize=10)
    return _gif(draw, len(g), duration, (11, 4.8))
