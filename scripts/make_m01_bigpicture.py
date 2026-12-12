"""Render the four cheat-sheet diagrams for the m01 page's "The big picture" expander.

Run: python scripts/make_m01_bigpicture.py
Idempotent: overwrites the PNGs in modules/b0_foundations/m01_linear_algebra/assets/.
Numbers match the worked example in app/pages/01_linear_algebra.py (dies A-C, weights 3 and 0.5).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dslearn.live_eq import PARAM_COLORS  # noqa: E402
from dslearn.plotting import MUTED, TEXT, use_style  # noqa: E402

OUT = ROOT / "modules" / "b0_foundations" / "m01_linear_algebra" / "assets"
BLUE, VERM, GREEN, PURPLE, ORANGE = (PARAM_COLORS[i] for i in range(5))
GREY = "#94A3B8"
SOFT = "#F1F5F9"
DIES = ["A", "B", "C"]
X = np.array([[1.0, 2.0], [0.5, -1.0], [-1.0, 0.0]])
W = np.array([3.0, 0.5])
PRED = X @ W  # 4.0, 1.0, -3.0
FS = 14


def _canvas(w, h):
    use_style()
    fig = plt.figure(figsize=(w, h), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def _cell(ax, x, y, w, h, txt, face="white", color=TEXT, bold=False, fs=FS, edge=GREY):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=edge, lw=1.2))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", color=color, fontsize=fs,
            fontweight="bold" if bold else "normal")


def _arrow(ax, p0, p1, color, lw=2.0, ls="-", style="-|>", ms=14):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, ls=ls,
                                 shrinkA=0, shrinkB=0))


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def fig_table():
    fig, ax = _canvas(7.2, 4.2)
    x0, y0, cw, ch, lw_ = 1.6, 0.6, 1.3, 0.62, 1.1
    top = y0 + 3 * ch
    _cell(ax, x0 - lw_, top, lw_, ch, "die", face=SOFT, bold=True)
    for j, t in enumerate(["test 1", "test 2"]):
        _cell(ax, x0 + j * cw, top, cw, ch, t, face=SOFT, color=[BLUE, VERM][j], bold=True)
    for i, d in enumerate(DIES):
        y = top - (i + 1) * ch
        hi = i == 0
        _cell(ax, x0 - lw_, y, lw_, ch, d, face=SOFT, bold=True)
        for j in range(2):
            _cell(ax, x0 + j * cw, y, cw, ch, f"{X[i, j]:.1f}", face="#E6F0F7" if hi else "white")
    # row callout (die A = a vector)
    ax.add_patch(Rectangle((x0 - lw_, top - ch), lw_ + 2 * cw, ch, fill=False, edgecolor=GREEN, lw=3))
    rx = x0 + 2 * cw
    _arrow(ax, (rx + 1.1, top - ch / 2 + 0.55), (rx + 0.08, top - ch / 2), GREEN)
    ax.text(rx + 0.35, top - ch / 2 + 0.95, "one row = one die\n= a vector", color=GREEN, fontsize=FS - 1,
            ha="left", va="center", fontweight="bold")
    # column callout
    ax.add_patch(Rectangle((x0, y0), cw, 3 * ch, fill=False, edgecolor=BLUE, lw=3, ls="--"))
    ax.text(x0 + cw / 2, y0 - 0.12, "one column = one test", color=BLUE, fontsize=FS - 1, ha="center",
            va="top", fontweight="bold")
    ax.text(0.25, 3.95, "Your data table IS a matrix", fontsize=FS + 2, fontweight="bold", va="top")
    ax.text(rx + 0.35, y0 + 0.55, "real life:\n5000 dies x 300 tests\n= 5000 x 300 matrix",
            color=MUTED, fontsize=FS - 2, ha="left", va="center")
    _save(fig, "m01_bp1_table.png")


def _n(v):
    return f"({v:.1f})" if v < 0 else f"{v:.1f}"


def fig_predict():
    fig, ax = _canvas(8.6, 4.2)
    x0, cw, ch, lw_ = 0.9, 0.95, 0.62, 0.6
    top = 0.6 + 3 * ch
    _cell(ax, x0 - lw_, top, lw_, ch, "die", face=SOFT, bold=True, fs=FS - 1)
    for j, t in enumerate(["test 1", "test 2"]):
        _cell(ax, x0 + j * cw, top, cw, ch, t, face=SOFT, color=[BLUE, VERM][j], bold=True, fs=FS - 1)
    for i, d in enumerate(DIES):
        y = top - (i + 1) * ch
        _cell(ax, x0 - lw_, y, lw_, ch, d, face=SOFT, bold=True)
        for j in range(2):
            _cell(ax, x0 + j * cw, y, cw, ch, f"{X[i, j]:.1f}")
    # weights column
    wx = x0 + 2 * cw + 0.55
    ax.text(wx - 0.28, top - 1.5 * ch, "x", fontsize=FS + 4, ha="center", va="center", color=MUTED)
    _cell(ax, wx, top, cw, ch, "weight", face=SOFT, bold=True, fs=FS - 1)
    for j in range(2):
        _cell(ax, wx, top - (j + 1) * ch, cw, ch, f"{W[j]:g}", color=[BLUE, VERM][j], bold=True)
    ax.text(wx + cw / 2, top - 2 * ch - 0.12, "how much\neach test counts", fontsize=FS - 3, color=MUTED,
            ha="center", va="top")
    # predictions column
    px = 7.3
    _cell(ax, px, top, 1.05, ch, "prediction", face=SOFT, bold=True, fs=FS - 2)
    for i in range(3):
        y = top - (i + 1) * ch
        _cell(ax, px, y, 1.05, ch, f"{PRED[i]:.1f}", face="#DCFCE7", color=GREEN, bold=True)
        _arrow(ax, (wx + cw + 0.5, y + ch / 2), (px - 0.05, y + ch / 2), GREY, lw=1.5)
        ax.text((wx + cw + 0.5 + px) / 2, y + ch / 2 + 0.03,
                f"3 x {_n(X[i, 0])} + 0.5 x {_n(X[i, 1])}", fontsize=FS - 3, ha="center", va="bottom", color=TEXT)
    ax.text(0.25, 3.95, "Table x weights = one prediction per die", fontsize=FS + 2, fontweight="bold", va="top")
    ax.text(0.25, 0.32, "Big weight on test 1, so the model mostly listens to test 1.", fontsize=FS - 2,
            color=MUTED, va="center")
    _save(fig, "m01_bp2_predict.png")


def fig_training():
    use_style()
    meas = PRED  # pretend these are the measured answers
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.8), dpi=150, sharey=True)
    cases = [("Start: weights 1 and 1", np.array([1.0, 1.0]), VERM),
             ("After training: weights 3 and 0.5", W, GREEN)]
    xs = np.arange(3)
    for ax, (title, w, col) in zip(axes, cases):
        p = X @ w
        for k in range(3):
            ax.plot([xs[k], xs[k]], [p[k], meas[k]], color=GREY, lw=2, zorder=1)
        ax.scatter(xs, meas, marker="s", s=110, color="white", edgecolor=TEXT, lw=2, zorder=3, label="measured")
        ax.scatter(xs, p, s=90, color=col, zorder=4, label="prediction")
        ax.set_xticks(xs, [f"die {d}" for d in DIES], fontsize=FS - 2)
        ax.set_xlim(-0.5, 2.5)
        ax.set_ylim(-4, 5.2)
        ax.set_title(title, fontsize=FS - 2, color=col)
        ax.axhline(0, color=GREY, lw=0.8)
    axes[0].text(1.12, -0.25, "gap = error", fontsize=FS - 3, color=MUTED, va="center")
    axes[1].text(1.5, 3.9, "lined up", fontsize=FS - 2, color=GREEN, fontweight="bold", ha="center")
    axes[0].set_ylabel("value", fontsize=FS - 2)
    axes[0].legend(loc="upper right", fontsize=FS - 3, frameon=False)
    fig.suptitle("Training = nudging the weights until predictions match the measured answers",
                 fontsize=FS - 2, fontweight="bold", x=0.02, ha="left")
    fig.tight_layout()
    _save(fig, "m01_bp3_training.png")


def fig_machine():
    fig, ax = _canvas(9.5, 4.8)
    t = np.linspace(0, 2 * np.pi, 300)
    circ = np.vstack([np.cos(t), np.sin(t)])
    # left: inputs
    cx, cy, s = 1.45, 2.25, 0.95
    ax.plot(cx + s * circ[0], cy + s * circ[1], color=GREY, lw=2.5)
    th = np.deg2rad(105)
    xin = np.array([np.cos(th), np.sin(th)])
    _arrow(ax, (cx, cy), (cx + s * xin[0], cy + s * xin[1]), GREEN, lw=2.5, ls="--")
    ax.text(cx, cy - s - 0.18, "IN: grey circle =\nevery typical die", ha="center", va="top", fontsize=FS - 3,
            color=MUTED)
    ax.text(cx, cy + s + 0.12, "one die's 2 tests", ha="center", va="bottom", fontsize=FS - 3,
            color=GREEN, fontweight="bold")
    # middle: machine box
    bx, by = 3.0, 1.65
    ax.add_patch(FancyBboxPatch((bx, by), 1.5, 1.2, boxstyle="round,pad=0.05", facecolor="#E6F0F7",
                                edgecolor=BLUE, lw=2))
    ax.text(bx + 0.75, by + 0.88, "matrix A", ha="center", va="center", fontsize=FS, fontweight="bold",
            color=BLUE)
    ax.text(bx + 0.75, by + 0.4, "a  b\nc  d", ha="center", va="center", fontsize=FS - 2, color=TEXT,
            family="monospace")
    ax.text(bx + 0.75, by - 0.12, "the machine\n(its weights)", ha="center", va="top", fontsize=FS - 3,
            color=MUTED)
    _arrow(ax, (2.55, cy), (bx - 0.1, cy), GREY, lw=2)
    _arrow(ax, (bx + 1.6, cy), (bx + 2.05, cy), GREY, lw=2)
    # right: output ellipse, A symmetric so eigen (orange) and SVD (purple) axes coincide
    A = np.array([[1.2, 0.5], [0.5, 0.7]])
    sc = 0.85
    ox, oy = 6.35, 2.3
    el = sc * (A @ circ)
    ax.plot(ox + el[0], oy + el[1], color="black", lw=2.5)
    lam, V = np.linalg.eigh(A)
    for k, col in [(1, ORANGE), (0, PURPLE)]:
        tip = sc * lam[k] * V[:, k] * np.sign(V[0, k] if V[0, k] != 0 else 1)
        _arrow(ax, (ox, oy), (ox + tip[0], oy + tip[1]), col, lw=3)
    xout = sc * (A @ xin)
    _arrow(ax, (ox, oy), (ox + xout[0], oy + xout[1]), GREEN, lw=2.5)
    ax.text(ox + xout[0] - 0.08, oy + xout[1] + 0.1, "that die, out", fontsize=FS - 3, color=GREEN,
            fontweight="bold", ha="right", va="bottom")
    ax.text(ox - 0.2, oy - 1.0, "OUT: black ellipse =\nevery die, reshaped", ha="center", va="top", fontsize=FS - 3,
            color=MUTED)
    ax.text(ox + 1.2, oy + 0.0, "orange + purple =\nmain directions\n(PCA later)", fontsize=FS - 3, color=TEXT,
            fontweight="bold", ha="left", va="center")
    # inset: squashed flat (A = [[1, 2], [0.5, 1]], det 0)
    ix, iy = 8.05, 1.3
    ax.add_patch(FancyBboxPatch((ix - 0.72, 0.15), 1.45, 1.45, boxstyle="round,pad=0.04",
                                facecolor="#FFF7ED", edgecolor=VERM, lw=1.5))
    B = np.array([[1.0, 2.0], [0.5, 1.0]])
    fl = 0.2 * (B @ circ)
    ax.plot(ix + fl[0], iy + fl[1], color="black", lw=2.5)
    ax.text(ix, iy - 0.3, "flat: det = 0\n2 tests saying\nthe same thing", fontsize=FS - 3, color=VERM,
            ha="center", va="top", fontweight="bold")
    ax.text(0.2, 4.45, "A matrix is a machine that reshapes inputs", fontsize=FS + 2, fontweight="bold", va="top")
    _save(fig, "m01_bp4_machine.png")


if __name__ == "__main__":
    fig_table()
    fig_predict()
    fig_training()
    fig_machine()
