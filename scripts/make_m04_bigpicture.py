"""Render the four cheat-sheet diagrams for the m04 page's "The big picture" expander.

Run: python scripts/make_m04_bigpicture.py
Idempotent: overwrites the PNGs in modules/b0_foundations/m04_statistics_estimation/assets/.
Numbers match the likelihood tab's defaults in app/pages/04_statistics_estimation.py: a lot with true offset
mean 0.35 mV and sigma 1.2 mV, and the n = 40 dies drawn with seed 0. Every number printed on a figure is
computed here, and the script prints them so the page text can be checked against them.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dslearn.live_eq import PARAM_COLORS  # noqa: E402
from dslearn.plotting import MUTED, TEXT, use_style  # noqa: E402

OUT = ROOT / "modules" / "b0_foundations" / "m04_statistics_estimation" / "assets"
BLUE, VERM, GREEN, PURPLE, ORANGE = (PARAM_COLORS[i] for i in range(5))
GREY = "#94A3B8"
SOFT = "#F1F5F9"
FS = 14
MU_T, SD_T, N = 0.35, 1.2, 40
X = np.random.default_rng(0).normal(MU_T, SD_T, N)
XBAR, S = float(X.mean()), float(X.std(ddof=1))
SE = S / np.sqrt(N)
BOX = dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.9)


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def fig_peek():
    """Step 1: your 40 dies are a small peek at the whole lot."""
    use_style()
    fig, ax = plt.subplots(figsize=(7.4, 4.3), dpi=150)
    xs = np.linspace(-3.6, 4.3, 300)
    pdf = stats.norm.pdf(xs, MU_T, SD_T)
    ax.fill_between(xs, pdf, color=SOFT)
    ax.plot(xs, pdf, color=GREY, lw=2.5)
    ax.axvline(MU_T, color=GREY, lw=2, ls="--")
    ax.plot(X, np.full(N, -0.025), "|", color=BLUE, ms=18, mew=2)
    ax.axvline(XBAR, color=BLUE, lw=2.5)
    ax.text(MU_T + 0.2, 0.43, f"whole lot (hidden)\ntrue mean {MU_T:.2f} mV", color=MUTED, fontsize=FS - 2,
            fontweight="bold", va="top", ha="left")
    ax.text(XBAR - 0.2, 0.43, f"your {N} dies\nmean {XBAR:.2f} mV", color=BLUE, fontsize=FS - 2,
            fontweight="bold", va="top", ha="right")
    ax.text(-3.5, -0.075, f"each tick = one measured die ({N} in total)", color=BLUE, fontsize=FS - 3, va="center")
    ax.set_xlim(-3.6, 4.3)
    ax.set_ylim(-0.1, 0.45)
    ax.set_yticks([])
    ax.set_xlabel("offset voltage (mV)", fontsize=FS - 2)
    ax.tick_params(labelsize=FS - 3)
    ax.set_title("Your sample is a small peek at the lot", fontsize=FS + 1, fontweight="bold", loc="left")
    fig.tight_layout()
    _save(fig, "m04_bp1_sample.png")
    return XBAR


def fig_likelihood():
    """Step 2: the best guess is the top of the likelihood hill = the bottom of the loss valley."""
    use_style()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.3), dpi=150)
    mus = np.linspace(-0.6, 1.2, 200)
    ll = np.array([stats.norm.logpdf(X, m, S).sum() for m in mus])
    ll_best = float(stats.norm.logpdf(X, XBAR, S).sum())
    ll_guess = float(stats.norm.logpdf(X, 1.0, S).sum())
    ax.plot(mus, ll, color="black", lw=2.5)
    ax.plot([XBAR], [ll_best], "*", color=GREEN, ms=18, zorder=5)
    ax.plot([1.0], [ll_guess], "o", color=VERM, ms=10, zorder=5)
    ax.text(XBAR, ll_best + 0.9, f"best guess\n{XBAR:.2f} mV", color=GREEN, fontsize=FS - 3, fontweight="bold",
            ha="center", va="bottom")
    ax.text(0.95, ll_guess - 0.3, "guess 1.0:\nexplains the\ndies worse", color=VERM, fontsize=FS - 3,
            fontweight="bold", ha="right", va="top")
    ax.set_ylim(ll.min() - 1, ll_best + 4.2)
    ax.set_xlabel("guess for the mean (mV)", fontsize=FS - 2)
    ax.set_ylabel("log-likelihood", fontsize=FS - 2)
    ax.tick_params(labelsize=FS - 3)
    ax.set_title("Likelihood: climb the hill", fontsize=FS - 1, fontweight="bold", loc="left")
    ax2.plot(mus, -ll, color="black", lw=2.5)
    ax2.plot([XBAR], [-ll_best], "*", color=GREEN, ms=18, zorder=5)
    ax2.plot([1.0], [-ll_guess], "o", color=VERM, ms=10, zorder=5)
    ax2.text(XBAR, -ll_best - 0.4, "same spot", color=GREEN, fontsize=FS - 3, fontweight="bold",
             ha="center", va="top")
    ax2.set_ylim(-ll_best - 3.2, -ll.min() + 1)
    ax2.set_xlabel("guess for the mean (mV)", fontsize=FS - 2)
    ax2.set_ylabel("loss = minus log-likelihood", fontsize=FS - 2)
    ax2.tick_params(labelsize=FS - 3)
    ax2.set_title("Flip it: that's the loss", fontsize=FS - 1, fontweight="bold", loc="left")
    fig.tight_layout()
    _save(fig, "m04_bp2_likelihood.png")
    return ll_best, ll_guess


def fig_wobble():
    """Step 3: error bars = how much the guess would wobble with a different sample of 40 dies."""
    use_style()
    fig, ax = plt.subplots(figsize=(7.8, 4.6), dpi=150)
    others = np.array([np.random.default_rng(100 + i).normal(MU_T, SD_T, N).mean() for i in range(20)])
    ys = np.arange(1, 21)
    ax.plot(others, ys, "o", color=GREY, ms=7)
    ax.plot([XBAR], [0], "o", color=BLUE, ms=11, zorder=5)
    ax.plot([XBAR - 2 * SE, XBAR + 2 * SE], [0, 0], color=BLUE, lw=4)
    ax.axvline(MU_T, color=MUTED, lw=1.5, ls="--")
    ax.text(MU_T + 0.03, 21.3, f"true mean {MU_T:.2f}", color=MUTED, fontsize=FS - 3, fontweight="bold", va="bottom")
    ax.text(1.02, 14, f"20 other samples\nof {N} dies each\n(grey dots):\nthe guess wobbles", color=MUTED,
            fontsize=FS - 3, fontweight="bold", va="center", ha="left")
    ax.text(XBAR + 2 * SE + 0.05, 0, f"yours: {XBAR:.2f} \u00b1 2 SE\n= {XBAR - 2 * SE:.2f} to {XBAR + 2 * SE:.2f}",
            color=BLUE, fontsize=FS - 3, fontweight="bold", va="center", ha="left", bbox=BOX)
    ax.set_xlim(-0.4, 1.55)
    ax.set_ylim(-1.5, 23)
    ax.set_yticks([])
    ax.set_xlabel("estimated mean (mV)", fontsize=FS - 2)
    ax.tick_params(labelsize=FS - 3)
    ax.set_title(f"Standard error: SE = s / \u221a{N} = {S:.2f} / {np.sqrt(N):.2f} = {SE:.2f} mV",
                 fontsize=FS, fontweight="bold", loc="left")
    fig.tight_layout()
    _save(fig, "m04_bp3_wobble.png")
    return others


def fig_many_tests():
    """Step 4: 300 tests that did NOT really change, each judged at alpha = 0.05."""
    use_style()
    m, alpha = 300, 0.05
    g = np.random.default_rng(4)
    a, b = g.normal(size=(m, 30)), g.normal(size=(m, 30))
    p = stats.ttest_ind(a, b, axis=1, equal_var=False).pvalue
    flag = p < alpha
    n_bh = int((stats.false_discovery_control(p) <= alpha).sum())
    fig = plt.figure(figsize=(9.6, 4.4), dpi=150)
    ax = fig.add_axes([0.02, 0.04, 0.5, 0.82])
    cols, rows = 20, 15
    for k in range(m):
        r, c = divmod(k, cols)
        ax.add_patch(Rectangle((c, rows - 1 - r), 0.86, 0.86, facecolor=VERM if flag[k] else "#E2E8F0",
                               edgecolor="none"))
    ax.set_xlim(-0.2, cols)
    ax.set_ylim(-0.2, rows)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.text(0.02, 0.93, f"{m} tests, lot A vs lot B, nothing really changed", fontsize=FS, fontweight="bold")
    tx = fig.add_axes([0.56, 0.04, 0.42, 0.82])
    tx.axis("off")
    lines = [
        (f"each square = one test", MUTED, FS - 2, "normal"),
        (f"orange = p < {alpha:g}: \"it shifted!\"", VERM, FS - 1, "bold"),
        ("", TEXT, FS - 2, "normal"),
        (f"expected by luck: {m} \u00d7 {alpha:g} = {m * alpha:.0f}", TEXT, FS - 1, "bold"),
        (f"this run: {int(flag.sum())} false alarms", VERM, FS - 1, "bold"),
        ("", TEXT, FS - 2, "normal"),
        (f"after BH (FDR) correction: {n_bh}", GREEN, FS - 1, "bold"),
    ]
    y = 0.95
    for txt, col, fs, fw in lines:
        tx.text(0.0, y, txt, color=col, fontsize=fs, fontweight=fw, va="top", transform=tx.transAxes)
        y -= 0.13
    _save(fig, "m04_bp4_many_tests.png")
    return int(flag.sum()), n_bh


if __name__ == "__main__":
    print("xbar", round(XBAR, 4), "s", round(S, 4), "sd_mle", round(float(X.std()), 4), "SE", round(SE, 4))
    fig_peek()
    print("loglik best/guess1.0", [round(v, 2) for v in fig_likelihood()])
    o = fig_wobble()
    print("other means min/max/sd", round(o.min(), 2), round(o.max(), 2), round(o.std(), 3))
    print("flagged / BH", fig_many_tests())
