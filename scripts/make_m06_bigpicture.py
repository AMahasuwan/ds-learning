"""Render the four cheat-sheet diagrams for the m06 page's "The big picture" expander.

Run: python scripts/make_m06_bigpicture.py
Idempotent: overwrites the PNGs in modules/b0_foundations/m06_information_theory/assets/.
Numbers match app/pages/06_information_theory.py: a line at 5 % fail rate (section 1 default) and the
section 2 default bin mix p = (0.90, 0.05, 0.03, 0.02), model q = (0.70, 0.10, 0.10, 0.10).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dslearn.live_eq import PARAM_COLORS  # noqa: E402
from dslearn.plotting import TEXT, use_style  # noqa: E402

OUT = ROOT / "modules" / "b0_foundations" / "m06_information_theory" / "assets"
BLUE, VERM, GREEN, PURPLE, ORANGE = (PARAM_COLORS[i] for i in range(5))
GREY = "#94A3B8"
SOFT = "#F1F5F9"
FS = 14
BOX = dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.92)


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def binary_entropy(p):
    p = np.asarray(p, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -p * np.log2(p) - (1 - p) * np.log2(1 - p)
    return np.nan_to_num(h)


def fig_surprise():
    """Step 1: surprise = -log2(probability). On a 5 % fail line a pass is 0.07 bit, a fail 4.32 bits."""
    use_style()
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    ps = np.linspace(0.01, 1.0, 300)
    ax.plot(ps, -np.log2(ps), color="black", lw=2.5)
    s_pass, s_fail = -np.log2(0.95), -np.log2(0.05)
    ax.plot([0.95], [s_pass], "o", color=GREEN, ms=11, zorder=5)
    ax.plot([0.05], [s_fail], "o", color=VERM, ms=11, zorder=5)
    ax.text(0.93, s_pass + 0.45, f"a pass (95 %):\n{s_pass:.2f} bit, yawn", color=GREEN, fontsize=FS - 2,
            ha="right", va="bottom", fontweight="bold", bbox=BOX)
    ax.text(0.09, s_fail + 0.05, f"a fail (5 %): {s_fail:.2f} bits,\nwhoa, look at that", color=VERM,
            fontsize=FS - 2, ha="left", va="center", fontweight="bold", bbox=BOX)
    ax.text(0.45, 5.6, "rare = surprising", color=TEXT, fontsize=FS - 1, ha="left", va="top", fontweight="bold")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 6.0)
    ax.set_xlabel("how likely the outcome was", fontsize=FS - 2)
    ax.set_ylabel("surprise (bits)", fontsize=FS - 2)
    ax.tick_params(labelsize=FS - 3)
    ax.set_title("Surprise = how unexpected an outcome is", fontsize=FS + 1, fontweight="bold", loc="left")
    fig.tight_layout()
    _save(fig, "m06_bp1_surprise.png")


def fig_entropy():
    """Step 2: entropy = average surprise = how mixed a bin is. 0 % fail: 0 bit; 5 %: 0.29 bit; 50 %: 1 bit."""
    use_style()
    fig, ax = plt.subplots(figsize=(8.4, 4.6), dpi=150)
    pp = np.linspace(0, 1, 400)
    ax.plot(pp, binary_entropy(pp), color="black", lw=2.5)
    pts = [(0.0, "all pass", GREEN), (0.05, "5 % fail", ORANGE), (0.5, "half fail", VERM)]
    for p, lab, col in pts:
        h = float(binary_entropy(p))
        ax.plot([p], [h], "o", color=col, ms=11, zorder=5, clip_on=False)
    ax.text(0.02, 0.06, "pure bin: 0 bit", color=GREEN, fontsize=FS - 2, fontweight="bold", ha="left", bbox=BOX)
    h5 = float(binary_entropy(0.05))
    ax.text(0.08, h5 - 0.02, f"5 % fail: {h5:.2f} bit", color=ORANGE, fontsize=FS - 2, fontweight="bold",
            ha="left", va="top", bbox=BOX)
    ax.text(0.5, 1.04, "50/50 mix: 1 bit (max)", color=VERM, fontsize=FS - 2, fontweight="bold", ha="center",
            va="bottom")
    ax.text(0.98, 0.42, "trees split data\nto make bins\nless mixed", color=BLUE, fontsize=FS - 2,
            fontweight="bold", ha="right", va="center", bbox=BOX)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0, 1.2)
    ax.set_xlabel("fail rate in the bin", fontsize=FS - 2)
    ax.set_ylabel("entropy (bits per die)", fontsize=FS - 2)
    ax.tick_params(labelsize=FS - 3)
    ax.set_title("Entropy = average surprise = how mixed a bin is", fontsize=FS, fontweight="bold", loc="left")
    fig.tight_layout()
    _save(fig, "m06_bp2_entropy.png")


def fig_logloss():
    """Step 3: log loss on 4 dies (natural log, nats). Model's probability for what really happened."""
    use_style()
    fig = plt.figure(figsize=(9.6, 4.4), dpi=150)
    tab = fig.add_axes([0.0, 0.0, 0.52, 1.0])
    tab.set_xlim(0, 5.0)
    tab.set_ylim(0, 4.4)
    tab.axis("off")
    tab.text(0.12, 4.22, "Log loss on 4 dies", fontsize=FS, fontweight="bold", va="top")
    dies = [("A", "pass", 0.97), ("B", "fail", 0.80), ("C", "pass", 0.60), ("D", "fail", 0.02)]
    cols = ["die", "truth", "model gave\nthe truth", "loss\n-ln(...)"]
    cw = [0.7, 0.95, 1.6, 1.45]
    ch, x0, top = 0.52, 0.12, 3.05
    xs = np.cumsum([x0] + cw)
    for j, c in enumerate(cols):
        tab.add_patch(Rectangle((xs[j], top), cw[j], ch * 1.35, facecolor=SOFT, edgecolor=GREY, lw=1.2))
        tab.text(xs[j] + cw[j] / 2, top + ch * 0.675, c, ha="center", va="center", fontsize=FS - 3,
                 fontweight="bold", color=[TEXT, TEXT, BLUE, VERM][j])
    losses = []
    for i, (d, t, pr) in enumerate(dies):
        y = top - (i + 1) * ch
        loss = -np.log(pr)
        losses.append(loss)
        cells = [d, t, f"{pr:.2f}", f"{loss:.2f}"]
        for j, v in enumerate(cells):
            tab.add_patch(Rectangle((xs[j], y), cw[j], ch, facecolor="white", edgecolor=GREY, lw=1.2))
            tab.text(xs[j] + cw[j] / 2, y + ch / 2, v, ha="center", va="center", fontsize=FS - 2,
                     color=[TEXT, TEXT, BLUE, VERM][j], fontweight="bold" if i == 3 and j == 3 else "normal")
    avg = float(np.mean(losses))
    tab.text(0.12, 0.62, f"average = {avg:.2f} nats  <- the training loss", fontsize=FS - 2, color=VERM,
             fontweight="bold", va="center")
    tab.text(0.12, 0.18, "die D alone is most of it", fontsize=FS - 3, color=TEXT, va="center")
    ax = fig.add_axes([0.60, 0.16, 0.37, 0.70])
    pg = np.linspace(0.01, 1.0, 300)
    ax.plot(pg, -np.log(pg), color="black", lw=2.5)
    for _, _, pr in dies:
        ax.plot([pr], [-np.log(pr)], "o", color=BLUE if pr > 0.5 else VERM, ms=8, zorder=5)
    ax.text(0.08, 3.912, "confidently\nwrong: ouch", color=VERM, fontsize=FS - 3, fontweight="bold", va="center")
    ax.text(0.98, 0.45, "right and\nsure: ~0", color=BLUE, fontsize=FS - 3, fontweight="bold", ha="right",
            va="bottom")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 4.8)
    ax.set_xlabel("probability given to the truth", fontsize=FS - 3)
    ax.set_ylabel("loss (nats)", fontsize=FS - 3)
    ax.tick_params(labelsize=FS - 3)
    ax.set_title("-ln(probability)", fontsize=FS - 1, fontweight="bold", loc="left")
    _save(fig, "m06_bp3_logloss.png")


def fig_kl():
    """Step 4: KL = extra surprise from the wrong model. Section 2 defaults: H(p) 0.62, H(p,q) 0.80, KL 0.18 bit."""
    use_style()
    fig, ax = plt.subplots(figsize=(8.4, 4.6), dpi=150)
    labels = ["good", "open", "short", "leakage"]
    p = np.array([9.0, 0.5, 0.3, 0.2]); p /= p.sum()
    q = np.array([7.0, 1.0, 1.0, 1.0]); q /= q.sum()
    Hp = float(-(p * np.log2(p)).sum())
    Hpq = float(-(p * np.log2(q)).sum())
    xb = np.arange(4)
    ax.bar(xb - 0.2, p, 0.4, color=BLUE, label="what really happens (truth)")
    ax.bar(xb + 0.2, q, 0.4, color=ORANGE, label="what the model predicts")
    for i in range(4):
        ax.text(xb[i] - 0.2, p[i] + 0.015, f"{p[i]:.2f}", ha="center", va="bottom", fontsize=FS - 3, color=BLUE)
        ax.text(xb[i] + 0.2, q[i] + 0.015, f"{q[i]:.2f}", ha="center", va="bottom", fontsize=FS - 3, color=ORANGE)
    ax.set_xticks(xb, labels, fontsize=FS - 2)
    ax.tick_params(axis="y", labelsize=FS - 3)
    ax.set_ylabel("share of dies", fontsize=FS - 2)
    ax.set_ylim(0, 1.18)
    ax.legend(loc="upper right", fontsize=FS - 3, frameon=False)
    txt = (f"surprise you can't avoid  H(p)     = {Hp:.2f} bit\n"
           f"surprise with this model  H(p,q) = {Hpq:.2f} bit\n"
           f"extra from the wrong model  KL    = {Hpq - Hp:.2f} bit")
    ax.text(1.0, 0.62, txt, fontsize=FS - 2, color=TEXT, va="center", ha="left", family="monospace",
            bbox=dict(boxstyle="round,pad=0.4", facecolor=SOFT, edgecolor=GREY))
    ax.set_title("KL = the extra surprise from using the wrong model", fontsize=FS, fontweight="bold", loc="left")
    fig.tight_layout()
    _save(fig, "m06_bp4_kl.png")


if __name__ == "__main__":
    fig_surprise()
    fig_entropy()
    fig_logloss()
    fig_kl()
