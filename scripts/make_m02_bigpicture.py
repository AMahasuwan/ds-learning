"""Render the four cheat-sheet diagrams for the m02 page's "The big picture" expander.

Run: python scripts/make_m02_bigpicture.py
Idempotent: overwrites the PNGs in modules/b0_foundations/m02_calculus_gradients/assets/.
Numbers match the worked example in app/pages/02_calculus_gradients.py, which reuses page 01's three dies:
tests (1, 2), (0.5, -1), (-1, 0), measured answers 4, 1, -3, best weights 3 and 0.5.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dslearn.live_eq import PARAM_COLORS  # noqa: E402
from dslearn.plotting import MUTED, TEXT, use_style  # noqa: E402

OUT = ROOT / "modules" / "b0_foundations" / "m02_calculus_gradients" / "assets"
BLUE, VERM, GREEN, PURPLE, ORANGE = (PARAM_COLORS[i] for i in range(5))
GREY = "#94A3B8"
SOFT = "#F1F5F9"
DIES = ["A", "B", "C"]
X = np.array([[1.0, 2.0], [0.5, -1.0], [-1.0, 0.0]])
MEAS = np.array([4.0, 1.0, -3.0])
W_BEST = np.array([3.0, 0.5])
FS = 14


def loss(w1, w2):
    """Mean squared gap between prediction and measured answer over the three dies."""
    w1, w2 = np.asarray(w1, float), np.asarray(w2, float)
    tot = 0.0
    for (x1, x2), m in zip(X, MEAS):
        tot = tot + (m - (w1 * x1 + w2 * x2)) ** 2
    return tot / len(MEAS)


def grad(w):
    return -2 / len(MEAS) * X.T @ (MEAS - X @ w)


def _arrow(ax, p0, p1, color, lw=2.0, ls="-", style="-|>", ms=14):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, ls=ls,
                                 shrinkA=0, shrinkB=0))


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def fig_slope():
    """Step 1: nudge the knob, see how much the output moves."""
    use_style()
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    xs = np.linspace(-0.2, 2.4, 200)
    f = lambda x: 0.5 * x ** 2 + 0.3  # noqa: E731
    x0, h = 1.0, 0.6
    ax.plot(xs, f(xs), color="black", lw=2.5)
    ax.plot(xs, f(x0) + x0 * (xs - x0), color=GREEN, lw=2)
    ax.plot([x0, x0 + h], [f(x0), f(x0)], color=VERM, lw=3)
    ax.plot([x0 + h, x0 + h], [f(x0), f(x0 + h)], color=BLUE, lw=3)
    ax.plot([x0], [f(x0)], "o", color=BLUE, ms=10, zorder=5)
    ax.plot([x0 + h], [f(x0 + h)], "o", color=VERM, ms=8, zorder=5)
    ax.text(x0 + h / 2, f(x0) - 0.12, "nudge the knob", color=VERM, fontsize=FS - 2, ha="center", va="top",
            fontweight="bold")
    ax.text(x0 + h + 0.06, (f(x0) + f(x0 + h)) / 2, "output\nmoves", color=BLUE, fontsize=FS - 2, ha="left",
            va="center", fontweight="bold")
    ax.text(0.15, 2.55, "slope = how much the output moved\nfor each bit of nudge", color=GREEN, fontsize=FS - 1,
            ha="left", va="top", fontweight="bold")
    ax.set_xlim(-0.2, 2.4)
    ax.set_ylim(0, 2.8)
    ax.set_xlabel("knob setting", fontsize=FS - 2)
    ax.set_ylabel("output", fontsize=FS - 2)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("A derivative is just the slope", fontsize=FS + 1, fontweight="bold", loc="left")
    fig.tight_layout()
    _save(fig, "m02_bp1_slope.png")


def fig_loss():
    """Step 2: knobs = weights, output = loss. Table of gaps at w1 = 1, plus loss vs w1 (w2 kept at 0.5)."""
    use_style()
    fig = plt.figure(figsize=(9.0, 4.3), dpi=150)
    tab = fig.add_axes([0.0, 0.0, 0.47, 1.0])
    tab.set_xlim(0, 4.23)
    tab.set_ylim(0, 4.3)
    tab.axis("off")
    tab.text(0.15, 4.12, "Weights 1 and 0.5 on the 3 dies", fontsize=FS, fontweight="bold", va="top")
    w = np.array([1.0, 0.5])
    pred = X @ w
    cols = ["die", "predicted", "measured", "gap"]
    cw, ch, x0, top = 0.98, 0.58, 0.15, 3.2
    for j, c in enumerate(cols):
        tab.add_patch(Rectangle((x0 + j * cw, top), cw, ch, facecolor=SOFT, edgecolor=GREY, lw=1.2))
        tab.text(x0 + j * cw + cw / 2, top + ch / 2, c, ha="center", va="center", fontsize=FS - 2,
                 fontweight="bold", color=[TEXT, GREEN, TEXT, VERM][j])
    for i, d in enumerate(DIES):
        y = top - (i + 1) * ch
        vals = [d, f"{pred[i]:.1f}", f"{MEAS[i]:.1f}", f"{MEAS[i] - pred[i]:+.1f}"]
        for j, v in enumerate(vals):
            tab.add_patch(Rectangle((x0 + j * cw, y), cw, ch, facecolor="white", edgecolor=GREY, lw=1.2))
            tab.text(x0 + j * cw + cw / 2, y + ch / 2, v, ha="center", va="center", fontsize=FS - 1,
                     color=[TEXT, GREEN, TEXT, VERM][j])
    L1 = float(loss(1.0, 0.5))
    tab.text(0.15, 0.95, "loss = average of gap squared", fontsize=FS - 2, color=TEXT, va="center")
    tab.text(0.15, 0.45, f"= (4 + 1 + 4) / 3 = {L1:.1f}", fontsize=FS - 1, color=VERM, va="center",
             fontweight="bold")
    ax = fig.add_axes([0.57, 0.17, 0.40, 0.68])
    ws = np.linspace(-0.5, 6.5, 200)
    ax.plot(ws, loss(ws, 0.5), color="black", lw=2.5)
    ax.plot([1.0], [L1], "o", color=VERM, ms=10, zorder=5)
    ax.plot([3.0], [0.0], "o", color=GREEN, ms=10, zorder=5)
    ax.annotate(f"weight 1:\nloss {L1:.0f}", xy=(1.0, L1), xytext=(1.5, 6.6), fontsize=FS - 3, color=VERM,
                fontweight="bold", arrowprops=dict(arrowstyle="-", color=VERM, lw=1))
    ax.text(3.0, 0.6, "weight 3:\nloss 0", fontsize=FS - 3, color=GREEN, fontweight="bold", ha="center",
            va="bottom")
    ax.set_xlabel("weight on test 1", fontsize=FS - 2)
    ax.set_ylabel("loss", fontsize=FS - 2)
    ax.set_ylim(-0.5, 10)
    ax.tick_params(labelsize=FS - 3)
    ax.set_title("Loss for every weight setting", fontsize=FS - 1, fontweight="bold", loc="left")
    _save(fig, "m02_bp2_loss.png")


def _contours(ax):
    g1, g2 = np.meshgrid(np.linspace(-0.5, 5.5, 160), np.linspace(-2.0, 3.0, 160))
    ax.contour(g1, g2, loss(g1, g2), levels=[0.25, 0.75, 1.5, 3, 5, 8, 12], cmap="viridis", linewidths=1.4)
    ax.plot(*W_BEST, "*", color=GREEN, ms=18, zorder=6)
    ax.set_xlim(-0.5, 5.5)
    ax.set_ylim(-2.0, 3.0)
    ax.set_aspect("equal")
    ax.set_xlabel("weight on test 1", fontsize=FS - 2)
    ax.set_ylabel("weight on test 2", fontsize=FS - 2)
    ax.tick_params(labelsize=FS - 3)


def fig_gradient():
    """Step 3: the gradient = which way is downhill for every weight at once."""
    use_style()
    fig, ax = plt.subplots(figsize=(7.6, 5.0), dpi=150)
    _contours(ax)
    w = np.array([1.0, 2.0])
    step = -0.45 * grad(w)
    ax.plot(*w, "o", color=VERM, ms=10, zorder=6)
    _arrow(ax, tuple(w), tuple(w + step), ORANGE, lw=3.5, ms=20)
    _arrow(ax, tuple(w), (w[0] + step[0], w[1]), BLUE, lw=2, ls="--")
    _arrow(ax, tuple(w), (w[0], w[1] + step[1]), PURPLE, lw=2, ls="--")
    ax.text(w[0] + step[0] / 2, w[1] + 0.18, "test-1 weight: go up", color=BLUE, fontsize=FS - 3,
            ha="center", va="bottom", fontweight="bold")
    box = dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.9)
    ax.text(w[0] - 0.12, w[1] + step[1] / 2, "test-2 weight:\ngo down", color=PURPLE, fontsize=FS - 3,
            ha="right", va="center", fontweight="bold", bbox=box)
    ax.text(w[0] + step[0] - 0.1, w[1] + step[1] - 0.25, "downhill,\nboth at once", color=ORANGE,
            fontsize=FS - 2, ha="right", va="top", fontweight="bold", bbox=box)
    ax.text(W_BEST[0] + 0.25, W_BEST[1] - 0.6, "bottom: 3 and 0.5", color=GREEN, fontsize=FS - 3,
            fontweight="bold", va="top", bbox=box)
    ax.set_title("Gradient: which way is downhill, for every weight", fontsize=FS, fontweight="bold", loc="left")
    fig.tight_layout()
    _save(fig, "m02_bp3_gradient.png")


def fig_descent():
    """Step 4: training = keep stepping downhill (gradient descent)."""
    use_style()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.4), dpi=150, gridspec_kw=dict(width_ratios=[1.35, 1]))
    _contours(ax)
    w = np.array([1.0, 2.0])
    path = [w]
    for _ in range(25):
        w = w - 0.3 * grad(w)
        path.append(w)
    path = np.array(path)
    ax.plot(path[:, 0], path[:, 1], "o-", color=ORANGE, ms=4, lw=1.8, zorder=5)
    ax.plot(*path[0], "o", color=VERM, ms=10, zorder=6)
    ax.text(path[0, 0] - 0.1, path[0, 1] + 0.25, "start", color=VERM, fontsize=FS - 2, fontweight="bold",
            ha="center")
    ax.set_title("Step, step, step... to the bottom", fontsize=FS - 1, fontweight="bold", loc="left")
    ls = loss(path[:, 0], path[:, 1])
    ax2.plot(np.arange(len(ls)), ls, "o-", color=ORANGE, ms=4, lw=1.8)
    ax2.set_xlabel("step", fontsize=FS - 2)
    ax2.set_ylabel("loss", fontsize=FS - 2)
    ax2.tick_params(labelsize=FS - 3)
    ax2.set_title("Loss drops each step", fontsize=FS - 1, fontweight="bold", loc="left")
    ax2.text(len(ls) - 1, ls[0] * 0.55, "that's\ntraining", color=GREEN, fontsize=FS - 1, fontweight="bold",
             ha="right")
    fig.tight_layout()
    _save(fig, "m02_bp4_descent.png")


if __name__ == "__main__":
    fig_slope()
    fig_loss()
    fig_gradient()
    fig_descent()
