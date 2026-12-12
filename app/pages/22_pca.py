"""m22 PCA: 2-D correlation explorer (PC arrows, probe projection, reconstruction error) and 40-test WS multivariate SPC (scree, T^2 and Q charts)."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.data import corr_pair, ws_parametric_pca  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import new_figure, use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import module_nav, page_header  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402
page_header("m22_pca", "m22 Principal component analysis (PCA) explorer")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "**PCA** turns many correlated test readings into a few new, uncorrelated coordinates called **principal "
        "components** (PCs). PC1 is the direction in which the dies spread the most; PC2 is the direction of largest "
        "spread at right angles to PC1; and so on. Mathematically the PCs are the eigenvectors of the covariance (or "
        r"correlation) matrix $C$: maximising the variance $w^\top C w$ with $\|w\| = 1$ gives $Cw = \lambda w$, and the "
        r"variance along each PC is its eigenvalue $\lambda$.\n\n"
        "Keeping only the first $k$ PCs projects every die onto a $k$-dimensional plane. What is left over (the "
        r"**residual**) is the part of the die that does not follow the usual correlation pattern. Two statistics come "
        r"out of this: **Hotelling's $T^2$** (how far the die is *along* the normal process directions) and **SPE / $Q$** "
        "(how far it is *off* them). Both have control limits, which makes PCA the engine of multivariate SPC.\n\n"
        "**Analogy:** photographing a long flat object: from most angles it looks small; one camera angle shows its "
        "full size. PCA finds that camera angle (PC1), then the best one at right angles (PC2).\n\n"
        "**The data here.** Top: 2 WS tests (vref, iq) with a correlation you set. Bottom: `ws_parametric_pca`: 1600 "
        "dies x 40 WS tests in mixed units, driven by 3 hidden process factors plus test noise. Lots A-C are Phase I "
        "(they build the model); lot D has a gate-oxide shift. 16 planted outliers: 8 extreme along a process axis "
        "(`t2`) and 8 that break the correlation (`spe`).")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        r"1. Top part, set the correlation $\rho$ to 0.9 -> the cloud becomes a thin tilted ellipse and the long blue "
        r"arrow (PC1) carries about 95 % of the variance -> because two strongly correlated tests are really one "
        "direction of variation.\n"
        r"2. Set $\rho$ to 0 -> both arrows have about the same length and their direction jumps around with the seed "
        "-> because with equal eigenvalues there is no preferred direction.\n"
        "3. Move the **probe die** slider -> the purple die, its green projection on PC1 and the vermillion residual "
        "move; the live equation shows its score and its reconstruction error -> a die far from the PC1 line has a "
        "big error: it does not follow the vref-iq correlation.\n"
        "4. Untick **standardise** with sd ratio 3 -> PC1 swings toward the iq axis -> because covariance PCA is "
        "dominated by the test with the larger spread (units matter).\n"
        r"5. Bottom part, raise **k** from 1 to 3 -> the $Q$ chart falls and the planted `spe` dies stand out; raise "
        "k to 10 -> SPE shrinks for everybody and the noise PCs enter $T^2$ -> k is a choice, the scree plot and the "
        "parallel-analysis line tell you where the real structure ends (3).\n"
        r"6. Pick a probe die of type `spe` (e.g. from the table) -> its $T^2$ is small but its $Q$ is above the limit, "
        "and the contribution bars name the tests that broke the pattern.")
use_style()
# ---------------------------------------------------------------- part A: 2-D
st.header("A. Two correlated tests: what a principal component is")
_chart1, _ctl1, _notes1 = demo_block("22_pca_1")
a1 = a2 = a3 = _ctl1
rho = a1.slider(r"correlation $\rho$ between vref and iq", -0.95, 0.95, 0.8, step=0.05,
                help="How strongly the two WS readings move together. 0 = independent (a round cloud), +-0.95 = "
                     "almost one line. Real parametric tests that share a device parameter are often 0.6-0.95.")
sd_ratio = a1.slider("sd ratio iq / vref", 0.2, 3.0, 1.0, step=0.1,
                     help="Spread of iq relative to vref in raw units. Matters only without standardising: covariance "
                          "PCA follows the test with the larger spread.")
n2 = a2.slider("number of dies", 100, 2000, 400, step=50,
               help="More dies = more stable PC directions (a PC direction is an estimate).")
standardise = a2.checkbox("standardise (correlation PCA)", value=True,
                          help="Divide each test by its sd before PCA. Recommended whenever the tests have different "
                               "units or spreads; untick to see covariance PCA.")
seed2 = a3.number_input("Seed", value=0, step=1, help="Seed for the synthetic dies; change it to see the sampling noise.")
@st.cache_data(show_spinner=False)
def fit_2d(n_, rho_, sdr_, std_, seed_):
    X_ = corr_pair(int(n_), rho=float(rho_), sd_ratio=float(sdr_), seed=int(seed_)).to_numpy()
    m_ = X_.mean(0)
    s_ = X_.std(0, ddof=1) if std_ else np.ones(2)
    Z_ = (X_ - m_) / s_
    C_ = np.cov(Z_, rowvar=False)
    lam_, V_ = np.linalg.eigh(C_)
    lam_, V_ = lam_[::-1], V_[:, ::-1]
    V_ = V_ * np.sign(V_[np.argmax(np.abs(V_), axis=0), [0, 1]])
    return Z_, C_, lam_, V_
Z2, C2, lam2, V2 = fit_2d(n2, rho, sd_ratio, standardise, seed2)
probe = a3.slider("probe die (index)", 0, int(n2) - 1, min(7, int(n2) - 1),
                  help="One die whose projection onto PC1 and reconstruction error are computed live below.")
z = Z2[probe]
t1 = float(V2[:, 0] @ z)
t2s = float(V2[:, 1] @ z)
zhat = t1 * V2[:, 0]
err = float(np.sum((z - zhat) ** 2))
evr1 = lam2[0] / lam2.sum()
unit = "sd units" if standardise else "raw units (mV / uA)"
st.markdown(r"**Live equation: score of the probe die on PC1 and its reconstruction error with $k = 1$**")
live_equation(
    symbolic=(rf"{sym('t', 't_1', 2)} = {sym('v', r'v_1', 0)}^\top {sym('z', r'\tilde z', 3)},\qquad "
              rf"\hat z = {sym('t', 't_1', 2)}\,{sym('v', r'v_1', 0)},\qquad "
              rf"{sym('e', r'\|e\|^2', 1)} = \|{sym('z', r'\tilde z', 3)} - \hat z\|^2 = {sym('t2', 't_2^2', 1)}"),
    substituted=(rf"t_1 = ({val(V2[0, 0], '.3f', 0)})({val(z[0], '.2f', 3)}) + ({val(V2[1, 0], '.3f', 0)})({val(z[1], '.2f', 3)})"
                 rf" = {val(t1, '.3f', 2)},\qquad \|e\|^2 = {val(t2s, '.3f', 1)}^2"),
    result=(rf"\|e\|^2 = {err:.4f}\ \ ({unit}^2),\qquad \lambda_1 = {lam2[0]:.3f},\ \lambda_2 = {lam2[1]:.3f},"
            rf"\ \ \text{{EVR}}_1 = {evr1:.1%}".replace("%", r"\%")),
    title=f"Probe die {probe}: PC1 = blue arrow, projection = green, residual = vermillion",
)
param_legend([
    (r"v_1", "PC1 direction = top eigenvector of the covariance matrix (blue arrow)", f"({V2[0, 0]:.3f},\\ {V2[1, 0]:.3f})", 0),
    (r"\tilde z", "the probe die, centred (and standardised if ticked) (purple point)", f"({z[0]:.2f},\\ {z[1]:.2f})", 3),
    (r"t_1", "its score on PC1 (green point on the PC1 line)", f"{t1:.3f}", 2),
    (r"\|e\|^2", "squared reconstruction error = squared PC2 score (vermillion segment)", f"{err:.4f}", 1),
])
mean_err = float(lam2[1] * (len(Z2) - 1) / len(Z2))
if err > 4 * max(lam2[1], 1e-12):
    st.warning(f"The probe die's reconstruction error {err:.3f} is more than 4 x the typical residual variance "
               f"{lam2[1]:.3f}: it does not follow the vref-iq correlation (a candidate SPE outlier).")
else:
    st.info(f"The probe die's reconstruction error {err:.3f} is within the usual residual spread "
            rf"($\lambda_2$ = {lam2[1]:.3f}, mean error {mean_err:.3f}): it follows the correlation.")
if abs(rho) < 0.15 and standardise:
    st.warning(r"With $\rho \approx 0$ the two eigenvalues are nearly equal: the PC directions are not determined by "
               "the data and change from seed to seed. PCA has nothing to compress here.")
elif evr1 > 0.9:
    st.success(f"PC1 explains {evr1:.0%} of the variance: the two tests are essentially one measurement of one "
               "underlying parameter; one score could replace both.")
st.markdown("*In test terms: each dot is one die at its WS vref and iq reading; the blue arrow is the main direction "
            "in which dies vary together (one hidden device parameter), the orange arrow the left-over direction; "
            "the purple die is projected onto the blue line, and the vermillion segment is how much it disagrees "
            "with the usual vref-iq relation.*")
fig, ax = new_figure("", "vref (" + ("sd" if standardise else "mV, centred") + ")",
                     "iq (" + ("sd" if standardise else "uA, centred") + ")", figsize=(7, 6))
ax.scatter(Z2[:, 0], Z2[:, 1], s=6, alpha=0.4, color="grey", label="dies")
for kk, cc in [(0, PARAM_COLORS[0]), (1, PARAM_COLORS[4])]:
    v = V2[:, kk] * 2 * np.sqrt(lam2[kk])
    ax.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=cc, lw=3))
    ax.text(*(v * 1.08), rf"PC{kk + 1}: $\lambda$={lam2[kk]:.2f}", color=cc, fontsize=10, weight="bold")
lim = 3.2 * np.sqrt(lam2[0])
ax.plot([-lim * V2[0, 0], lim * V2[0, 0]], [-lim * V2[1, 0], lim * V2[1, 0]], color=PARAM_COLORS[0], lw=0.8, ls=":")
ax.plot([z[0], zhat[0]], [z[1], zhat[1]], color=PARAM_COLORS[1], lw=2.5, label=r"residual $e$")
ax.scatter([zhat[0]], [zhat[1]], s=80, color=PARAM_COLORS[2], edgecolors="k", zorder=5, label=r"projection $t_1 v_1$")
ax.scatter([z[0]], [z[1]], s=110, color=PARAM_COLORS[3], edgecolors="k", zorder=6, label=f"probe die {probe}")
ax.set_aspect("equal")
ax.set_title(rf"$\rho$ = {rho:.2f}: EVR PC1 = {evr1:.1%}, PC2 = {1 - evr1:.1%}")
ax.legend(fontsize=8, loc="lower right")
_chart1.pyplot(fig)
plt.close(fig)
_notes1.caption("How to read this chart: x and y are the two WS readings (centred, in sd units when standardised). The "
           "blue arrow is PC1 and the orange arrow PC2; each arrow is drawn 2 sd long, so its length shows how much "
           "the dies spread in that direction. The dotted blue line is the 1-PC model: every die is replaced by its "
           "green projection on it. The vermillion segment is the reconstruction error of the purple probe die. "
           "Good compression: a long blue arrow and a short orange one (strong correlation). No structure: two "
           "arrows of equal length.")
# ---------------------------------------------------------------- part B: high-D WS
st.header("B. 40 WS tests: scree plot and multivariate SPC")
_chart2, _ctl2, _notes2 = demo_block("22_pca_2")
b1 = b2 = b3 = _ctl2
k = b1.slider("k = number of PCs kept", 1, 10, 3,
              help="PCs inside the model. Too few: real process variation lands in the residual and Q alarms "
                   "everywhere. Too many: noise PCs enter the model and T^2 gets noisy. Choose with the scree plot / "
                   "parallel analysis (here 3).")
alpha = b1.slider(r"false-alarm rate $\alpha$", 0.001, 0.05, 0.01, step=0.001, format="%.3f",
                  help="Share of in-control dies allowed above each limit. 0.01 = 99 % limits; 0.0027 matches "
                       "classic 3-sigma charts.")
noise_sd = b2.slider("test noise sd (z units)", 0.1, 1.0, 0.35, step=0.05,
                     help="Repeatability noise added to every test. More noise = flatter scree plot after the real "
                          "factors and a noisier Q statistic.")
lot_shift = b2.slider("lot D gate-oxide shift (factor sd)", 0.0, 3.0, 1.5, step=0.1,
                      help="Size of the lot-D excursion on hidden factor f1. Watch the lot-D points rise on the T^2 "
                           "chart.")
std_hd = b3.checkbox("standardise tests (correlation PCA)", value=True,
                     help="Recommended: the 40 tests are in mixed units (kHz, nA, mV ...). Untick to see PC1 "
                          "captured by the test with the largest units.")
probe_d = b3.slider("probe die (index 0-1599)", 0, 1599, 0,
                    help="Die whose T^2, Q and per-test contributions are computed live. Use the table of planted "
                         "outliers below to pick interesting dies.")
@st.cache_data(show_spinner=False)
def load_hd(noise_, shift_, std_):
    df_ = ws_parametric_pca(noise_sd=float(noise_), lot_shift=float(shift_), seed=0)
    X_ = df_[df_.attrs["tests"]].to_numpy()
    tr_ = (df_["lot"] != "D").to_numpy()
    s_ = X_[tr_].std(0, ddof=1) if std_ else np.ones(X_.shape[1])
    Z_ = (X_ - X_[tr_].mean(0)) / s_
    Zc_ = Z_ - Z_[tr_].mean(0)
    _, sv_, Vt_ = np.linalg.svd(Zc_[tr_], full_matrices=False)
    lam_ = sv_ ** 2 / (tr_.sum() - 1)
    Vt_ = Vt_ * np.sign(Vt_[np.arange(len(Vt_)), np.argmax(np.abs(Vt_), axis=1)])[:, None]
    rng_ = np.random.default_rng(1)
    perm_ = []
    for _ in range(10):
        Zp_ = np.column_stack([rng_.permutation(Zc_[tr_][:, j]) for j in range(Z_.shape[1])])
        Zp_ = Zp_ - Zp_.mean(0)
        perm_.append(np.linalg.svd(Zp_, compute_uv=False) ** 2 / (tr_.sum() - 1))
    pa_ = np.percentile(np.array(perm_), 95, axis=0)
    return (df_["lot"].to_numpy(), df_["outlier"].to_numpy(), df_.attrs["tests"], tr_, Zc_, lam_, Vt_, pa_)
lot, outl, TESTS, tr, Zc, lam, Vt, pa95 = load_hd(noise_sd, lot_shift, std_hd)
P = Vt[:k].T
Tsc = Zc @ P
T2 = (Tsc ** 2 / lam[:k]).sum(1)
E = Zc - Tsc @ P.T
Q = (E ** 2).sum(1)
n1 = int(tr.sum())
T2_lim = k * (n1 - 1) * (n1 + 1) / (n1 * (n1 - k)) * stats.f.ppf(1 - alpha, k, n1 - k)
th1, th2, th3 = [float(np.sum(lam[k:] ** i)) for i in (1, 2, 3)]
h0 = 1 - 2 * th1 * th3 / (3 * th2 ** 2)
Q_lim = th1 * (stats.norm.ppf(1 - alpha) * np.sqrt(2 * th2 * h0 ** 2) / th1 + 1 + th2 * h0 * (h0 - 1) / th1 ** 2) ** (1 / h0)
k_pa = int(np.argmax(lam < pa95)) if (lam < pa95).any() else len(lam)
clean = (outl == "none") & tr
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("cumulative EVR (k PCs)", f"{lam[:k].sum() / lam.sum():.1%}")
m2.metric("parallel analysis says k =", f"{k_pa}")
m3.metric("clean-die alarm rate T2 / Q", f"{(T2[clean] > T2_lim).mean():.3f} / {(Q[clean] > Q_lim).mean():.3f}")
m4.metric("planted t2 caught by T2", f"{(T2[outl == 't2'] > T2_lim).mean():.0%}")
m5.metric("planted spe caught by Q", f"{(Q[outl == 'spe'] > Q_lim).mean():.0%}")
with st.expander("What do these numbers mean?", expanded=False):
    st.markdown(
        "- **cumulative EVR**: share of the total variance of the 40 (standardised) tests that the k PCs keep.\n"
        "- **parallel analysis**: the number of eigenvalues above the 95th percentile of eigenvalues from shuffled "
        "data (no correlation): the honest number of real directions.\n"
        rf"- **clean-die alarm rate**: share of the normal lot A-C dies above each limit; should be close to "
        rf"$\alpha$ = {alpha:.3f} if the model and the limits are right.\n"
        "- **caught**: share of the 8 planted dies of each type that the matching statistic flags.")
if k < k_pa:
    st.warning(f"k = {k} is below the {k_pa} real directions: process variation is left in the residual, so Q "
               f"alarms on {(Q[clean] > Q_lim).mean():.0%} of clean dies. Raise k.")
elif k > k_pa + 2:
    st.info(f"k = {k} keeps {k - k_pa} noise PCs: T^2 now includes test noise and the residual has little left to "
            "detect correlation breaks. Parallel analysis suggests " + f"{k_pa}.")
else:
    st.success(f"k = {k} is close to the {k_pa} directions found by parallel analysis: a sensible SPC model.")
# probe live equation
tp = Tsc[probe_d]
terms = " + ".join(rf"\frac{{{val(tp[j], '.2f', 2)}^2}}{{{val(lam[j], '.2f', 0)}}}" for j in range(min(k, 3)))
if k > 3:
    terms += r" + \dots"
st.markdown(f"**Live equation: Hotelling $T^2$ and SPE of probe die {probe_d}** (lot {lot[probe_d]}, planted type "
            f"`{outl[probe_d]}`)")
live_equation(
    symbolic=(rf"{sym('T2', 'T^2', 3)} = \sum_{{j=1}}^{{{sym('k', 'k', 6)}}} \frac{{{sym('t', 't_j', 2)}^2}}{{{sym('l', r'\lambda_j', 0)}}},"
              rf"\qquad {sym('Q', 'Q', 1)} = \|\tilde z - P_k P_k^\top \tilde z\|^2"),
    substituted=(rf"T^2 = {terms},\qquad k = {val(k, '.0f', 6)}"),
    result=(rf"T^2 = {T2[probe_d]:.2f}\ (\text{{limit }} {T2_lim:.2f}),\qquad Q = {Q[probe_d]:.2f}\ (\text{{limit }} {Q_lim:.2f})"),
    title="Distance along the process plane (T^2) and away from it (Q); limits from the F distribution and Jackson-Mudholkar",
)
param_legend([
    ("t_j", "score of the probe die on PC j", ", ".join(f"{v:.2f}" for v in tp[:min(k, 3)]), 2),
    (r"\lambda_j", "eigenvalue = variance of PC j in Phase I (scree plot bars)", ", ".join(f"{v:.2f}" for v in lam[:min(k, 3)]), 0),
    ("T^2", "Hotelling statistic of the probe die (purple marker, top chart)", f"{T2[probe_d]:.2f}", 3),
    ("Q", "squared residual of the probe die (purple marker, bottom chart)", f"{Q[probe_d]:.2f}", 1),
    ("k", "number of PCs in the model (dashed line on the scree plot)", f"{k}", 6),
])
over_t, over_q = T2[probe_d] > T2_lim, Q[probe_d] > Q_lim
if over_q and not over_t:
    st.warning("Probe die: Q above its limit, T^2 normal: the die is in the usual range but its tests disagree with "
               "each other (a correlation break: e.g. a contact problem, a local defect, a wrong trim).")
elif over_t and not over_q:
    st.warning("Probe die: T^2 above its limit, Q normal: an extreme but self-consistent die, far along a normal "
               "process direction (e.g. a corner of the process window).")
elif over_t and over_q:
    st.warning("Probe die: both statistics alarm: unusual along the process axes AND inconsistent between tests.")
else:
    st.info("Probe die: inside both limits.")
fig2, axes = plt.subplots(1, 2, figsize=(14, 4))
jj = np.arange(1, 16)
axes[0].bar(jj, lam[:15], color=[PARAM_COLORS[0] if j <= k else "#BBBBBB" for j in jj], label=r"eigenvalue $\lambda_j$")
axes[0].plot(jj, pa95[:15], "s--", color="k", ms=4, label="95 % of shuffled data (parallel analysis)")
axes[0].axvline(k + 0.5, color=PARAM_COLORS[6], ls="--", lw=2, label=f"k = {k}")
ax2b = axes[0].twinx()
ax2b.plot(jj, np.cumsum(lam)[:15] / lam.sum(), "o-", color=PARAM_COLORS[1], ms=4)
ax2b.set_ylabel("cumulative EVR", color=PARAM_COLORS[1])
ax2b.set_ylim(0, 1.05)
axes[0].set(xlabel="component j", ylabel=r"$\lambda_j$", title="Scree plot (Phase I, lots A-C)")
axes[0].legend(fontsize=8, loc="center right")
contrib = E[probe_d] ** 2
top = np.argsort(-contrib)[:10]
axes[1].barh([TESTS[t_] for t_ in top][::-1], contrib[top][::-1], color=PARAM_COLORS[1])
axes[1].set(xlabel=r"contribution $e_j^2$ to Q", title=f"Probe die {probe_d}: top-10 tests in Q")
plt.tight_layout()
_chart2.pyplot(fig2)
plt.close(fig2)
_notes2.caption("How to read these charts. **Left**: bar j = variance carried by PC j (blue = kept in the model, grey = "
           "residual); black squares = what pure chance gives (shuffled columns): real structure = bars above the "
           "squares; vermillion line = cumulative share of variance. The elbow and the crossing with the squares mark "
           "the real number of process directions. **Right**: which tests make up the probe die's Q (squared residual "
           "per test). One or a few long bars = those tests broke the usual pattern: start failure analysis there.")
st.markdown("*In test terms: each point is one die in test order (lots A, B, C, D interleaved); the top chart asks "
            "'is this die extreme along the normal process directions?', the bottom chart asks 'do this die's 40 "
            "tests still agree with each other?'. Red dashed lines are the control limits; triangles and diamonds "
            "are the planted outliers.*")
fig3, axs = plt.subplots(2, 1, figsize=(14, 6.5), sharex=True)
die = np.arange(len(T2))
lot_cols = {"A": PARAM_COLORS[5], "B": PARAM_COLORS[2], "C": PARAM_COLORS[4], "D": PARAM_COLORS[0]}
for ax_, stat_, lim_, nm, pc in [(axs[0], T2, T2_lim, r"Hotelling $T^2$", 3), (axs[1], Q, Q_lim, "SPE / Q", 1)]:
    for lt, cc in lot_cols.items():
        m = lot == lt
        ax_.scatter(die[m], stat_[m], s=4, color=cc, label=f"lot {lt}" + (" (Phase II)" if lt == "D" else ""))
    for typ, mk in [("t2", "^"), ("spe", "D")]:
        m = outl == typ
        ax_.scatter(die[m], stat_[m], s=60, facecolors="none", edgecolors="k", marker=mk, label=f"planted {typ}")
    ax_.scatter([probe_d], [stat_[probe_d]], s=160, color=PARAM_COLORS[3], edgecolors="k", zorder=6, label="probe die")
    ax_.axhline(lim_, color="r", ls="--", lw=1.5, label=f"limit ({1 - alpha:.1%})")
    ax_.set_yscale("log")
    ax_.set_ylabel(nm)
axs[0].legend(ncol=8, fontsize=7, loc="upper left")
axs[1].set_xlabel("die index")
plt.tight_layout()
st.pyplot(fig3)
plt.close(fig3)
st.caption(r"How to read this chart: x = die index, y = the statistic on a log scale. Top: $T^2$ with its F-based "
           r"limit; bottom: $Q$ with its Jackson-Mudholkar limit. In control: about a share $\alpha$ of the dots "
           r"above each line. The triangles (planted `t2`) should rise above the $T^2$ line only; the diamonds "
           r"(planted `spe`) above the $Q$ line only. Lot D (blue) sits slightly higher on $T^2$ because its mean "
           "moved along PC1: a lot-level chart (one point per lot or wafer) shows that shift much more clearly.")
lotD_mean = Tsc[~tr].mean(0)
T2_lot = (~tr).sum() * float((lotD_mean ** 2 / lam[:k]).sum())
st.info(rf"Lot-level check: the $T^2$ of the lot-D **mean** score vector is {T2_lot:.0f} "
        rf"(a $\chi^2_{{{k}}}$ 99 % limit is {stats.chi2.ppf(0.99, k):.1f}); single lot-D dies alarm at "
        f"{(T2[~tr] > T2_lim).mean():.1%}. Monitor at the level where the excursion lives.")
tab = pd.DataFrame({"die": die[outl != "none"], "lot": lot[outl != "none"], "planted type": outl[outl != "none"],
                    "T2": T2[outl != "none"].round(2), "Q": Q[outl != "none"].round(2)})
st.dataframe(tab, hide_index=True, width="stretch", height=220)
st.caption("How to read this table: the 16 planted outliers with their current T^2 and Q; copy a die index into the "
           "probe slider to see its contributions.")
st.info("Things to try: k = 1 (Q alarms everywhere), k = 10 (spe dies hide), untick standardise (PC1 = the kHz "
        r"test), lot shift 3 (lot D rises on $T^2$), noise sd 1.0 (the scree elbow blurs).")
# ---------------------------------------------------------------- trace
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m22 PCA", [
        {"concept": r"Eigenvectors of the covariance: $Cv = \lambda v$, ordered by $\lambda$",
         "formula": r"\max_{\|w\|=1} w^\top C w \;\Rightarrow\; Cw = \lambda w",
         "ds_role": "Dimension reduction / feature compression",
         "ds_detail": "Replaces hundreds of correlated columns by a few uncorrelated scores; used before clustering "
                      "(m18-m21), as inputs to regression (principal-component regression) and for plotting "
                      "high-dimensional data.",
         "elec": "Reduce hundreds of correlated WS parametric tests",
         "elec_detail": "Data: one row per die, all PTR columns of a WS program, standardised. Decision: how many "
                        "independent process directions the program really measures (often 5-15 of 300+). "
                        "Pitfall: unscaled data makes PC1 the test with the biggest units."},
        {"concept": r"Hotelling $T^2$ and SPE / $Q$ with control limits",
         "formula": r"T^2 = \sum_{j\le k} t_j^2/\lambda_j,\quad Q = \|e\|^2",
         "ds_role": "Multivariate anomaly detection / SPC",
         "ds_detail": "A distance inside the model plus a distance off it, each with a statistical limit: the "
                      "baseline that m25 anomaly detection (isolation forest, LOF) is compared with.",
         "elec": "Multivariate SPC on WS data",
         "elec_detail": "Data: Phase I lots that are known good; new dies or wafers scored against them. Decision: "
                        "alarm when T^2 or Q exceeds its limit, then read the contributions. Pitfall: an excursion "
                        "inside the Phase I data is absorbed by the model."},
        {"concept": r"Loadings, communality, biplot",
         "formula": r"\operatorname{corr}(z_j, t_k) = v_{jk}\sqrt{\lambda_k}",
         "ds_role": "Exploratory analysis / variable grouping",
         "ds_detail": "Shows which variables move together; the first step before choosing features or building "
                      "a model, and the bridge to factor analysis and ICA (m23).",
         "elec": "Find the dominant process-variation axes",
         "elec_detail": "Data: die- or wafer-level medians of all tests. Decision: which test groups share one "
                        "process cause (e.g. Vt-related, sheet-resistance-related). Pitfall: PCs are blends of "
                        "causes; confirm with split lots or ICA."},
        {"concept": r"Whitening $z = \Lambda^{-1/2}V^\top\tilde x$",
         "formula": r"\operatorname{Cov}(z) = I",
         "ds_role": "Preprocessing for distance-based and source-separation models",
         "ds_detail": "Makes Euclidean distance equal to Mahalanobis distance; required by ICA (m23) and useful "
                      "for kNN (m13), k-means (m18) and GMMs (m19).",
         "elec": "Comparable distances across mixed-unit tests",
         "elec_detail": "Data: standardised WS tests. Decision: a nearest-good-die or cluster analysis that is not "
                        "dominated by one correlated test group. Pitfall: whitening also amplifies noise PCs: whiten "
                        "only the top k."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        "1. From the STDF parquet take the WS parametric columns of known-good lots (Phase I); log-transform leakage-"
        "type tests; drop constant columns and columns with many NaNs; impute the rest with the Phase I median.\n"
        "2. Standardise with the Phase I mean and sd (`StandardScaler` fitted on Phase I only).\n"
        "3. `PCA().fit(...)`: look at the scree plot and run parallel analysis (shuffle columns) to choose k.\n"
        r"4. Compute $T^2$ and $Q$ with their limits; check that about $\alpha$ of the Phase I dies alarm, then score "
        "new lots or wafers, and read the Q contributions of every alarm.")
    st.markdown("#### When NOT to use it")
    st.markdown(
        "- The structure is curved or clustered (rings, separate populations): PCA mixes them; use kernel PCA, "
        "t-SNE / UMAP (m24) for viewing, or GMM (m19).\n"
        "- You need the independent physical causes, not just uncorrelated directions: use ICA (m23) or factor "
        "analysis.\n"
        "- You want to predict an FT outcome: PCA ignores the label; the top-variance PCs may not be the predictive "
        "ones (use m08 / m16 / m17 on the original tests).\n"
        "- Very heavy tails or many tester glitches: clean the data or use robust PCA first.")
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(
        "- **Chemical process control**: $T^2$ / SPE charts on hundreds of sensor readings (the origin of MSPC).\n"
        "- **Genomics**: PC1-PC2 plots of gene expression reveal batches and populations.\n"
        "- **Finance**: the first PC of stock returns is 'the market' (Practical Statistics, Ch. 7).\n"
        "- **Image compression**: eigenfaces, where an image is rebuilt from a few PCs.")
st.subheader("Key takeaways")
st.markdown(
    r"- PCs are the eigenvectors of the covariance (or correlation) matrix; the variance along each is its eigenvalue."
    "\n"
    r"- Same answer two ways: maximum variance, or minimum reconstruction error $\sum_{j>k}\lambda_j$; computed by SVD."
    "\n"
    "- Standardise mixed-unit tests; choose k with the scree plot and parallel analysis; signs are arbitrary.\n"
    r"- $T^2$ flags dies extreme along the process directions; $Q$ flags dies whose tests break the correlation."
    "\n"
    "- PCs decorrelate but are blends of causes: ICA (m23) separates independent sources.")
st.markdown("**Key formula**")
st.latex(r"Cv_j = \lambda_j v_j,\qquad t = V_k^\top \tilde x,\qquad T^2 = \sum_{j=1}^{k}\frac{t_j^2}{\lambda_j},\qquad "
         r"Q = \|\tilde x - V_kV_k^\top\tilde x\|^2")
st.markdown(
    r"- $C$: covariance (correlation, if standardised) matrix of the Phase I dies; $v_j$, $\lambda_j$: its "
    "eigenvectors (loadings) and eigenvalues (variances).\n"
    r"- $\tilde x$: a centred (standardised) die; $t$: its scores on the first $k$ PCs; $V_k$: the first $k$ loadings."
    "\n"
    r"- $T^2$: Hotelling's statistic; $Q$ (SPE): squared prediction error, the residual off the PC plane.")
st.markdown("**Go deeper:** `modules/b3_unsupervised/m22_pca/lesson.ipynb`")
module_nav("m22_pca")