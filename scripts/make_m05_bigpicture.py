"""Render the four cheat-sheet diagrams for the m05 page's "The big picture" expander.

Run: python scripts/make_m05_bigpicture.py
Idempotent: overwrites the PNGs in modules/b0_foundations/m05_optimisation_gradient_descent/assets/.
Step 1 reuses page 01/02's three dies (tests (1, 2), (0.5, -1), (-1, 0), measured 4, 1, -3, best weights 3 and 0.5).
Steps 3-4 use the page's own bowl L = 0.5 (w1^2 + kappa w2^2), start (-1.5, 1.5), and the page's exact update rules.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dslearn.live_eq import PARAM_COLORS  # noqa: E402
from dslearn.plotting import use_style  # noqa: E402

OUT = ROOT / "modules" / "b0_foundations" / "m05_optimisation_gradient_descent" / "assets"
BLUE, VERM, GREEN, PURPLE, ORANGE = (PARAM_COLORS[i] for i in range(5))
FS = 14
X = np.array([[1.0, 2.0], [0.5, -1.0], [-1.0, 0.0]])
MEAS = np.array([4.0, 1.0, -3.0])
W_BEST = np.array([3.0, 0.5])
START = (-1.5, 1.5)
BOX = dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.9)


def dies_loss(w1, w2):
    w1, w2 = np.asarray(w1, float), np.asarray(w2, float)
    tot = 0.0
    for (x1, x2), m in zip(X, MEAS):
        tot = tot + (m - (w1 * x1 + w2 * x2)) ** 2
    return tot / len(MEAS)


def dies_grad(w):
    return -2 / len(MEAS) * X.T @ (MEAS - X @ w)


def bowl_run(kappa, eta, method, n, beta=0.9):
    """Same update rules as app/pages/05_optimisation.py (GD and Momentum)."""
    A = np.diag([1.0, float(kappa)])
    w, v = np.array(START, float), np.zeros(2)
    path = [w.copy()]
    for _ in range(n):
        g = A @ w
        if method == "gd":
            w = w - eta * g
        else:
            v = beta * v - eta * g
            w = w + v
        path.append(w.copy())
    path = np.array(path)
    return path, 0.5 * (path[:, 0] ** 2 + kappa * path[:, 1] ** 2)


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def fig_roll():
    """Step 1: page 02's loss bowl from the 3 dies; training rolls downhill on it."""
    use_style()
    fig, ax = plt.subplots(figsize=(7.6, 5.0), dpi=150)
    g1, g2 = np.meshgrid(np.linspace(-0.5, 5.5, 160), np.linspace(-2.0, 3.0, 160))
    ax.contour(g1, g2, dies_loss(g1, g2), levels=[0.25, 0.75, 1.5, 3, 5, 8, 12], cmap="viridis", linewidths=1.4)
    w = np.array([1.0, 2.0])
    path = [w]
    for _ in range(25):
        w = w - 0.3 * dies_grad(w)
        path.append(w)
    path = np.array(path)
    ax.plot(path[:, 0], path[:, 1], "o-", color=ORANGE, ms=4, lw=1.8, zorder=5)
    ax.plot(*path[0], "o", color=VERM, ms=11, zorder=6)
    ax.plot(*W_BEST, "*", color=GREEN, ms=18, zorder=6)
    l0 = float(dies_loss(*path[0]))
    ax.text(path[0, 0] + 0.15, path[0, 1] + 0.2, f"start: weights 1 and 2\nloss {l0:.2f}", color=VERM,
            fontsize=FS - 3, fontweight="bold", va="bottom", bbox=BOX)
    ax.text(W_BEST[0] + 0.25, W_BEST[1] - 0.55, "bottom: weights 3 and 0.5\nloss 0", color=GREEN,
            fontsize=FS - 3, fontweight="bold", va="top", bbox=BOX)
    ax.text(-0.35, -1.85, "every spot = run the model on the 3 dies,\naverage the squared misses",
            color="#1E293B", fontsize=FS - 4, va="bottom", bbox=BOX)
    ax.set_xlim(-0.5, 5.5)
    ax.set_ylim(-2.0, 3.0)
    ax.set_aspect("equal")
    ax.set_xlabel("weight on test 1", fontsize=FS - 2)
    ax.set_ylabel("weight on test 2", fontsize=FS - 2)
    ax.tick_params(labelsize=FS - 3)
    ax.set_title("Page 02's loss bowl: training rolls downhill", fontsize=FS, fontweight="bold", loc="left")
    fig.tight_layout()
    _save(fig, "m05_bp1_roll.png")


def fig_step_size():
    """Step 2: three learning rates on L = 0.5 w^2 (limit eta < 2), 5 steps each from w = 2."""
    use_style()
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.9), dpi=150, sharey=True)
    xs = np.linspace(-3.6, 3.6, 200)
    cases = [(0.1, "too small: crawls", BLUE), (0.8, "about right", GREEN), (2.1, "too big: blows up", VERM)]
    for ax, (eta, label, col) in zip(axes, cases):
        ws = [2.0]
        for _ in range(5):
            ws.append(ws[-1] - eta * ws[-1])
        ws = np.array(ws)
        ax.plot(xs, 0.5 * xs ** 2, color="black", lw=2)
        ax.plot(ws, 0.5 * ws ** 2, "o-", color=col, ms=6, lw=1.6, zorder=5)
        ax.plot([ws[0]], [0.5 * ws[0] ** 2], "o", color=ORANGE, ms=10, zorder=6)
        ax.set_title(f"step size {eta}: {label}", fontsize=FS - 2, fontweight="bold", color=col, loc="left")
        ax.text(0, 6.1, f"after 5 steps: w = {ws[-1]:.2f}", ha="center", fontsize=FS - 3, color=col,
                fontweight="bold", bbox=BOX)
        ax.set_xlim(-3.6, 3.6)
        ax.set_ylim(-0.3, 6.6)
        ax.set_xlabel("weight w", fontsize=FS - 3)
        ax.tick_params(labelsize=FS - 4)
    axes[0].set_ylabel("loss", fontsize=FS - 3)
    fig.suptitle("Same bowl, same start (w = 2), 5 steps each. Safe limit here: step size < 2",
                 fontsize=FS - 1, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout()
    _save(fig, "m05_bp2_step_size.png")


def _bowl_axes(ax, kappa):
    g1, g2 = np.meshgrid(np.linspace(-2, 2, 160), np.linspace(-2, 2, 160))
    z = 0.5 * (g1 ** 2 + kappa * g2 ** 2)
    ax.contour(g1, g2, z, levels=np.logspace(-2, np.log10(z.max()), 12), colors=PURPLE, linewidths=0.9, alpha=0.8)
    ax.plot(0, 0, "*", color=GREEN, ms=16, zorder=6)
    ax.set_xlim(-2, 2)
    ax.set_ylim(-2, 2)
    ax.set_aspect("equal")
    ax.set_xlabel("$w_1$", fontsize=FS - 2)
    ax.set_ylabel("$w_2$", fontsize=FS - 2)
    ax.tick_params(labelsize=FS - 4)


def fig_valley():
    """Step 3: round bowl (kappa 1) vs stretched valley (kappa 20)."""
    use_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 5.0), dpi=150)
    p1, l1 = bowl_run(1, 0.9, "gd", 5)
    p20, l20 = bowl_run(20, 10 ** -1.05, "gd", 30)
    for ax, kap, p, l, eta, n in [(axes[0], 1, p1, l1, 0.9, 5), (axes[1], 20, p20, l20, 10 ** -1.05, 30)]:
        _bowl_axes(ax, kap)
        ax.plot(p[:, 0], p[:, 1], "o-", color=ORANGE, ms=4, lw=1.6, zorder=5)
        ax.plot(*START, "o", color=VERM, ms=10, zorder=6)
        ax.text(-1.9, -1.9, f"step size {eta:.3g}, {n} steps\nloss {l[0]:.3g} -> {l[-1]:.2g}", fontsize=FS - 3,
                va="bottom", color="#1E293B", bbox=BOX)
    axes[0].set_title(r"$\kappa$ = 1: round bowl, straight in", fontsize=FS - 1, fontweight="bold", loc="left")
    axes[1].set_title(r"$\kappa$ = 20: stretched valley, zig-zag", fontsize=FS - 1, fontweight="bold", loc="left")
    fig.tight_layout()
    _save(fig, "m05_bp3_valley.png")


def _settle(losses, thr=0.01):
    """First step after which the loss never goes back above thr."""
    above = np.where(losses >= thr)[0]
    return int(above[-1] + 1)


def fig_momentum():
    """Step 4: GD vs Momentum on the kappa = 20 bowl, eta = 10^-1.5, beta = 0.7."""
    use_style()
    eta = 10 ** -1.5
    pg, lg = bowl_run(20, eta, "gd", 100)
    pm, lm = bowl_run(20, eta, "mom", 100, beta=0.7)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.6), dpi=150, gridspec_kw=dict(width_ratios=[1, 1.15]))
    _bowl_axes(ax, 20)
    ax.plot(pg[:, 0], pg[:, 1], "o-", color=BLUE, ms=3, lw=1.4, label="plain steps")
    ax.plot(pm[:, 0], pm[:, 1], "o-", color=ORANGE, ms=3, lw=1.4, label="momentum (beta 0.7)")
    ax.plot(*START, "o", color=VERM, ms=10, zorder=6)
    ax.legend(fontsize=FS - 4, loc="lower right")
    ax.set_title("Paths, 100 steps", fontsize=FS - 1, fontweight="bold", loc="left")
    ax2.semilogy(lg, color=BLUE, lw=2, label="plain steps")
    ax2.semilogy(lm, color=ORANGE, lw=2, label="momentum (beta 0.7)")
    ng, nm = _settle(lg), _settle(lm)
    ax2.axhline(0.01, color="#94A3B8", ls="--", lw=1)
    ax2.plot([nm], [lm[nm]], "o", color=ORANGE, ms=8, zorder=6)
    ax2.plot([ng], [lg[ng]], "o", color=BLUE, ms=8, zorder=6)
    ax2.text(nm + 2, 0.02, f"step {nm}", color=ORANGE, fontsize=FS - 3, fontweight="bold", ha="left")
    ax2.text(ng + 2, 0.02, f"step {ng}", color=BLUE, fontsize=FS - 3, fontweight="bold", ha="left")
    ax2.set_xlabel("step", fontsize=FS - 2)
    ax2.set_ylabel("loss (log scale)", fontsize=FS - 2)
    ax2.tick_params(labelsize=FS - 4)
    ax2.legend(fontsize=FS - 4, loc="upper right")
    ax2.set_title("Loss stays under 0.01 from step...", fontsize=FS - 1, fontweight="bold", loc="left")
    fig.tight_layout()
    _save(fig, "m05_bp4_momentum.png")


if __name__ == "__main__":
    fig_roll()
    fig_step_size()
    fig_valley()
    fig_momentum()
