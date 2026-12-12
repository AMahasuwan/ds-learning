"""Render the four cheat-sheet diagrams for the m03 page's "The big picture" expander.

Run: python scripts/make_m03_bigpicture.py
Idempotent: overwrites the PNGs in modules/b0_foundations/m03_probability/assets/.
Numbers used (all computed below, and quoted in app/pages/03_probability.py):
- step 1: 100 dies, 5 fail -> P(fail) = 0.05
- step 2: three dies with predicted fail probabilities 0.02, 0.40, 0.90 and a 0.5 threshold
- step 3: 10,000 dies, 1 % bad, sensitivity 98 %, specificity 99 % -> 98 caught, 99 false flags,
  precision 98/197 = 49.7 %, accuracy 9,899/10,000 = 99.0 %
- step 4: a model that is truly 90 % accurate, scored on 50 vs 200 test dies -> sd 4.2 vs 2.1 points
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

OUT = ROOT / "modules" / "b0_foundations" / "m03_probability" / "assets"
BLUE, VERM, GREEN, PURPLE, ORANGE = (PARAM_COLORS[i] for i in range(5))
GREY = "#94A3B8"
SOFT = "#F1F5F9"
FS = 14


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def fig_how_often():
    """Step 1: probability = how often, out of many dies. 100 dies, 5 fail."""
    use_style()
    fig = plt.figure(figsize=(7.2, 4.2), dpi=150)
    ax = fig.add_axes([0.0, 0.0, 0.56, 0.86])
    ax.set_xlim(-0.6, 9.6)
    ax.set_ylim(-0.6, 9.6)
    ax.set_aspect("equal")
    ax.axis("off")
    fails = {(1, 7), (4, 2), (6, 8), (8, 4), (3, 5)}
    for i in range(10):
        for j in range(10):
            bad = (i, j) in fails
            ax.add_patch(Rectangle((i - 0.42, j - 0.42), 0.84, 0.84, facecolor=VERM if bad else "white",
                                   edgecolor=VERM if bad else GREY, lw=1.2))
    n_fail, n_all = len(fails), 100
    fig.text(0.02, 0.95, "100 dies from one lot", fontsize=FS, fontweight="bold", va="top", color=TEXT)
    tx = fig.add_axes([0.58, 0.0, 0.42, 1.0])
    tx.axis("off")
    tx.add_patch(Rectangle((0.02, 0.62), 0.09, 0.07, facecolor=VERM, edgecolor=VERM))
    tx.text(0.15, 0.655, f"fail: {n_fail}", fontsize=FS - 1, va="center", color=VERM, fontweight="bold")
    tx.add_patch(Rectangle((0.02, 0.50), 0.09, 0.07, facecolor="white", edgecolor=GREY))
    tx.text(0.15, 0.535, f"pass: {n_all - n_fail}", fontsize=FS - 1, va="center", color=TEXT)
    tx.text(0.02, 0.36, "P(fail) = how often", fontsize=FS - 1, color=TEXT, va="center")
    tx.text(0.02, 0.24, f"= {n_fail} / {n_all} = {n_fail / n_all:.2f}", fontsize=FS, color=VERM, va="center",
            fontweight="bold")
    tx.text(0.02, 0.10, "(the more dies you count,\nthe steadier this number)", fontsize=FS - 3, color=MUTED,
            va="center")
    _save(fig, "m03_bp1_how_often.png")


def fig_prediction():
    """Step 2: a classifier outputs a probability per die, a threshold turns it into a flag."""
    use_style()
    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=150)
    dies = ["die A", "die B", "die C"]
    p = np.array([0.02, 0.40, 0.90])
    thr = 0.5
    cols = [VERM if v >= thr else BLUE for v in p]
    ax.barh(dies, p, color=cols, height=0.55)
    ax.axvline(thr, color=TEXT, ls="--", lw=1.8)
    ax.text(thr + 0.01, -0.5, "threshold 0.5", fontsize=FS - 2, color=TEXT, va="top", ha="left")
    for i, v in enumerate(p):
        lab = "flag FAIL" if v >= thr else "call PASS"
        ax.text(max(v, thr) + 0.02, i, f"{v:.2f}  ->  {lab}", fontsize=FS - 2, va="center", color=cols[i], fontweight="bold")
    ax.set_xlim(0, 1.45)
    ax.set_ylim(-0.75, 2.5)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("model's predicted chance that the die fails", fontsize=FS - 2)
    ax.tick_params(labelsize=FS - 2)
    ax.invert_yaxis()
    ax.set_title("The model's answer is a probability", fontsize=FS + 1, fontweight="bold", loc="left")
    fig.tight_layout()
    _save(fig, "m03_bp2_prediction.png")


def fig_bayes():
    """Step 3: natural frequencies (a confusion matrix) for a rare fail."""
    use_style()
    n, prior, sens, spec = 10_000, 0.01, 0.98, 0.99
    bad = round(n * prior)
    good = n - bad
    tp = round(bad * sens)
    fn = bad - tp
    fp = round(good * (1 - spec))
    tn = good - fp
    prec = tp / (tp + fp)
    acc = (tp + tn) / n
    fig = plt.figure(figsize=(9.0, 4.6), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 9.0)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    ax.text(0.2, 4.42, f"{n:,} dies, 1 % really bad. The model catches 98 % of bad ones, false-flags 1 % of good ones",
            fontsize=FS - 3, va="top", color=TEXT)
    cw, ch, x0, top = 1.75, 0.62, 0.2, 3.45
    hdr = ["", "model says FAIL", "model says PASS"]
    for j, h in enumerate(hdr):
        if h:
            ax.add_patch(Rectangle((x0 + j * cw, top), cw, ch, facecolor=SOFT, edgecolor=GREY, lw=1.2))
            ax.text(x0 + j * cw + cw / 2, top + ch / 2, h, ha="center", va="center", fontsize=FS - 3,
                    fontweight="bold", color=TEXT)
    rows = [(f"really bad ({bad})", tp, fn, GREEN, MUTED), (f"really good ({good:,})", fp, tn, VERM, MUTED)]
    for i, (lab, a, b, ca, cb) in enumerate(rows):
        y = top - (i + 1) * ch
        ax.add_patch(Rectangle((x0, y), cw, ch, facecolor=SOFT, edgecolor=GREY, lw=1.2))
        ax.text(x0 + cw / 2, y + ch / 2, lab, ha="center", va="center", fontsize=FS - 3, fontweight="bold",
                color=TEXT)
        for j, (v, c) in enumerate([(a, ca), (b, cb)]):
            ax.add_patch(Rectangle((x0 + (j + 1) * cw, y), cw, ch, facecolor="white", edgecolor=GREY, lw=1.2))
            ax.text(x0 + (j + 1) * cw + cw / 2, y + ch / 2, f"{v:,}", ha="center", va="center", fontsize=FS,
                    fontweight="bold", color=c)
    ax.text(x0, 1.55, f"FAIL pile = {tp} + {fp} = {tp + fp} dies", fontsize=FS - 2, color=TEXT, va="center")
    ax.text(x0, 1.05, f"only {tp} of them are really bad", fontsize=FS - 2, color=TEXT, va="center")
    bx = 5.75
    ax.add_patch(Rectangle((bx, 1.55), 3.05, 1.95, facecolor=SOFT, edgecolor=GREY, lw=1.2))
    ax.text(bx + 0.15, 3.3, "accuracy", fontsize=FS - 2, color=TEXT, va="top")
    ax.text(bx + 0.15, 2.95, f"{acc:.1%}  looks great", fontsize=FS, color=GREEN, va="top", fontweight="bold")
    ax.text(bx + 0.15, 2.4, "precision (FAILs really bad)", fontsize=FS - 2, color=TEXT, va="top")
    ax.text(bx + 0.15, 2.05, f"{tp}/{tp + fp} = {prec:.1%}", fontsize=FS, color=VERM, va="top",
            fontweight="bold")
    ax.text(x0, 0.45, "Half the dies it flags are good. That's the base rate at work.", fontsize=FS - 1,
            color=VERM, va="center", fontweight="bold")
    _save(fig, "m03_bp3_bayes.png")


def fig_wobble():
    """Step 4: a test-set score is an average, so it wobbles like sigma/sqrt(n)."""
    use_style()
    rng = np.random.default_rng(3)
    p_true, reps = 0.90, 4000
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), dpi=150, sharex=True, sharey=True)
    for ax, n, col in zip(axes, (50, 200), (VERM, GREEN)):
        sc = rng.binomial(n, p_true, reps) / n * 100
        sd = np.sqrt(p_true * (1 - p_true) / n) * 100
        ax.hist(sc, bins=(np.arange(69, 101.5, 2.0) if n == 50 else np.arange(69.75, 100.5, 0.5)), density=True, color=GREY, alpha=0.7)
        g = np.linspace(70, 100, 300)
        ax.plot(g, stats.norm.pdf(g, p_true * 100, sd), color=col, lw=2.5)
        ax.axvline(p_true * 100, color=TEXT, lw=1.2, ls="--")
        ax.set_title(f"scored on {n} test dies", fontsize=FS - 1, fontweight="bold", loc="left")
        ax.text(0.04, 0.93, f"wobble: \u00b1{sd:.1f} points", transform=ax.transAxes, fontsize=FS - 2,
                color=col, fontweight="bold", va="top")
        ax.set_xlabel("measured accuracy (%)", fontsize=FS - 2)
        ax.tick_params(labelsize=FS - 3)
        ax.set_yticks([])
        ax.set_xlim(76, 100)
    axes[0].set_ylabel("how often", fontsize=FS - 2)
    axes[1].text(0.04, 0.80, "4x the dies,\nhalf the wobble", transform=axes[1].transAxes, fontsize=FS - 2,
                 color=TEXT, va="top")
    fig.suptitle("Same model (truly 90 % accurate), many different test sets", fontsize=FS, fontweight="bold",
                 x=0.02, ha="left")
    fig.tight_layout()
    _save(fig, "m03_bp4_wobble.png")


if __name__ == "__main__":
    fig_how_often()
    fig_prediction()
    fig_bayes()
    fig_wobble()
