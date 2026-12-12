"""m16 random forest: B / max_features / max_depth sliders, averaging of trees, OOB error vs B, MDI vs permutation, live variance formula."""
import sys
import warnings
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.data import ws_ft_ensemble  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import new_figure, use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import module_nav, page_header  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402
FEATS = ["vref_ws_mv", "vref_dup_mv", "ileak_ws_na", "vos_ws_uv", "idd_ws_ma", "chuck_temp_c",
         "noise_1", "noise_2", "noise_3", "noise_4"]
TRAIN_LOTS, TEST_LOTS = list("ABCD"), list("EF")
warnings.filterwarnings("ignore", message="Some inputs do not have OOB scores")
CITE_RF = "PSDS › Ch. 6 Statistical Machine Learning › Bagging and the Random Forest / Random Forest › p.279"
CITE_IMP = "PSDS › Ch. 6 Statistical Machine Learning › Bagging and the Random Forest / Variable Importance › p.283-285"
CITE_HP = "PSDS › Ch. 6 Statistical Machine Learning › Bagging and the Random Forest / Hyperparameters › p.288"
page_header("m16_random_forest", "m16 Random forest explorer")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "A **random forest** grows many deep decision trees (m15) and **averages** them. Each tree is grown on a "
        "**bootstrap** resample of the dies (drawn with replacement, m04) and, at every split, may only choose among "
        r"a **random subset of $m$ WS parameters** (`max_features`). One deep tree is a brilliant memoriser and a "
        "poor predictor: change a few dies and it changes completely (high variance). The trees of a forest make "
        "**different** mistakes, so averaging cancels the mistakes and keeps what they agree on. The variance of "
        r"the average of $B$ trees with single-tree variance $\sigma^2$ and pairwise correlation $\rho$ is "
        r"$\rho\sigma^2+\frac{1-\rho}{B}\sigma^2$: more trees remove the second term, the random feature subset "
        r"lowers $\rho$. Each tree never sees about $e^{-1}\approx 36.8\,\%$ of the dies (its **out-of-bag**, OOB, "
        "dies), which gives a free validation score. The forest also ranks the WS parameters by importance.\n\n"
        "**Analogy:** Galton's ox-weight contest: 800 villagers guess the weight of an ox; each guess is poor, the "
        "average is within 1 %. It works only because the guesses are not all wrong in the same way, which is what "
        r"the correlation $\rho$ measures. In test terms: ten correlation units, each a little different, voting.\n\n"
        "**The data here.** `ws_ft_ensemble`: six lots A-F; WS vref (two probes of the same pad, r about 0.97), "
        "leakage, offset, Idd, the chuck temperature (a lot-level tester setting) and four pure-noise columns. "
        r"The FT-fail log-odds are $b_0 + 0.9z_{\text{vref}}^2 + 1.6z_{\text{leak}}[\text{vos}>0] + "
        r"2[\text{Idd}>5.45] + u_{\text{lot}}$: a U-shaped vref window, a leakage-offset interaction and an Idd "
        "step. Lots A-D train the forest, lots E and F are never seen and are the held-out evaluation.")
    st.caption(f"Reference: {CITE_RF}; {CITE_IMP}.")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        "1. Start at the defaults (100 trees, $m = 3$, depth 10) -> the averaging chart shows three jagged trees "
        "and a smooth average close to the true curve -> because averaging cancels the disagreements.\n"
        r"2. Move the **probe vref** slider -> the live equation adds up the tree predictions at that vref -> the "
        "dots are the individual trees, the star is their average.\n"
        r"3. Set $B$ = 10 and then 300 -> the OOB curve flattens after a few dozen trees and the variance formula "
        r"falls toward its floor $\rho\sigma^2$ -> more trees never hurt, they only cost time.\n"
        r"4. Set $m$ = 10 (plain bagging) and then $m$ = 1 -> the measured $\rho$ goes up (all trees look alike) "
        r"or down (random split variable) and $\sigma^2$ moves the other way -> the forest variance is the balance.\n"
        "5. Compare **MDI** and **permutation importance** -> noise columns and the chuck temperature look useful "
        "in MDI, not in permutation on the unseen lots -> because MDI is measured on the training dies.\n"
        "6. Move the **reject threshold** -> capture, overkill and escapes on lots E and F trade against each other.")
_chart1, _ctl1, _notes1 = demo_block("16_random_forest_1")
c1 = c2 = c3 = _ctl1
B = c1.slider("n_estimators $B$ (number of trees)", 10, 300, 100, step=10,
              help=r"How many trees are averaged. More trees remove the $(1-\rho)\sigma^2/B$ part of the variance; "
                   "beyond a few hundred nothing changes except the run time. More is never worse. 300-500 is the "
                   "usual production value; this page caps it at 300 to stay fast.")
m_feat = c1.slider("max_features $m$ (parameters offered per split)", 1, len(FEATS), 3,
                   help=r"At each split, the tree may only choose among $m$ randomly drawn WS parameters out of "
                        rf"$p = {len(FEATS)}$. Small $m$ = more different trees (lower $\rho$) but each tree is worse; "
                        r"$m = p$ = plain bagging. Rule of thumb $m=\sqrt p$ (here 3) for classification.")
depth = c2.slider("max_depth (longest chain of questions per tree)", 1, 20, 10,
                  help="Depth limit of every tree. A forest wants deep, low-bias trees (the averaging removes the "
                       "variance), so 'unlimited' (here 20) is the usual choice. Small depth = biased trees that "
                       "averaging cannot fix.")
leaf = c2.slider("min_samples_leaf (smallest leaf)", 1, 30, 3,
                 help="Every leaf keeps at least this many training dies. 1 = leaf probabilities of exactly 0 or 1 "
                      "(overconfident); 3-10 gives smoother fail probabilities. Recommended 3-5.")
n = c3.slider("number of dies", 600, 3000, 1500, step=100,
              help="Dies over the six lots (about one sixth per lot). More dies = more reliable importances and "
                   "rates, but slower pages.")
seed = c3.number_input("Seed", value=0, step=1,
                       help="Random-number seed for the synthetic dies. A new seed draws new dies and new lot "
                            "effects: see which conclusions survive.")
@st.cache_data(show_spinner=False)
def load(n_, seed_):
    df_ = ws_ft_ensemble(n=int(n_), seed=int(seed_))
    X_ = df_[FEATS].to_numpy().astype(np.float32).astype(float)
    return df_, X_, df_["ft_fail"].to_numpy(), df_["lot"].to_numpy()
@st.cache_resource(show_spinner=False, max_entries=8)
def fit_forest(n_, seed_, B_, m_, d_, l_):
    _, X_, y_, lot_ = load(n_, seed_)
    tr_ = np.isin(lot_, TRAIN_LOTS)
    return RandomForestClassifier(n_estimators=int(B_), max_features=int(m_), max_depth=int(d_),
                                  min_samples_leaf=int(l_), oob_score=True, n_jobs=-1,
                                  random_state=0).fit(X_[tr_], y_[tr_])
df, X, y, lot = load(n, seed)
tr = np.isin(lot, TRAIN_LOTS)
Xtr, ytr, Xte, yte, lot_te = X[tr], y[tr], X[~tr], y[~tr], lot[~tr]
rf = fit_forest(n, seed, B, m_feat, depth, leaf)
@st.cache_data(show_spinner=False)
def forest_curves(n_, seed_, B_, m_, d_, l_):
    rf_ = fit_forest(n_, seed_, B_, m_, d_, l_)
    _, X_, y_, lot_ = load(n_, seed_)
    tr_ = np.isin(lot_, TRAIN_LOTS)
    Xa, ya, Xb = X_[tr_], y_[tr_], X_[~tr_]
    S, C = np.zeros(len(ya)), np.zeros(len(ya))
    oob_brier, P_te = [], []
    for est, samp in zip(rf_.estimators_, rf_.estimators_samples_):
        mask = np.ones(len(ya), bool)
        mask[samp] = False
        S[mask] += est.predict_proba(Xa[mask])[:, -1]
        C[mask] += 1
        have = C > 0
        oob_brier.append(float(np.mean((S[have] / C[have] - ya[have]) ** 2)))
        P_te.append(est.predict_proba(Xb)[:, -1])
    P_te = np.array(P_te)
    return np.array(oob_brier), P_te, S / np.maximum(C, 1)
oob_brier, P_te, p_oob = forest_curves(n, seed, B, m_feat, depth, leaf)
p_te = P_te.mean(0)
cum_te = np.cumsum(P_te, 0) / np.arange(1, B + 1)[:, None]
te_brier = ((cum_te - yte) ** 2).mean(1)
def safe_auc(yv, pv):
    return float(roc_auc_score(yv, pv)) if 0 < yv.sum() < len(yv) else float("nan")
auc_oob, auc_te = safe_auc(ytr, p_oob), safe_auc(yte, p_te)
m1, m2, m3, m4 = st.columns(4)
m1.metric("OOB AUC (lots A-D)", f"{auc_oob:.3f}")
m2.metric("held-out AUC (lots E-F)", f"{auc_te:.3f}")
m3.metric("OOB Brier at B", f"{oob_brier[-1]:.4f}")
m4.metric("held-out Brier at B", f"{te_brier[-1]:.4f}")
with st.expander("What do these numbers mean?", expanded=False):
    st.markdown(
        "- **OOB AUC**: each training die is scored only by the trees that never saw it, then ranked (1 = perfect, "
        "0.5 = coin flip). A free validation score, but on the **same lots** as the training.\n"
        "- **held-out AUC**: the same on lots E and F, which no tree has seen.\n"
        r"- **Brier score**: $\frac1n\sum_i(\hat p_i-y_i)^2$, the mean squared error of the fail probability "
        f"(lower is better; predicting the fail rate {ytr.mean():.3f} for every die gives about "
        f"{ytr.mean() * (1 - ytr.mean()):.4f}).")
if auc_oob - auc_te > 0.05:
    st.warning(f"OOB AUC {auc_oob:.3f} is {auc_oob - auc_te:.3f} above the held-out-lot AUC {auc_te:.3f}: the OOB dies "
               "come from the training lots, so the OOB score is optimistic when lots differ. Always confirm on "
               "whole held-out lots.")
else:
    st.success(f"OOB AUC {auc_oob:.3f} and held-out-lot AUC {auc_te:.3f} agree within 0.05: the OOB estimate is a "
               "fair guide on this sample.")
if depth <= 3:
    st.info(f"max_depth = {depth}: each tree is a shallow, biased model. Averaging removes variance, not bias, so the "
            "forest inherits the bias. Use deep trees in a forest.")
# ---------------------------------------------------------------- averaging the trees (1-D)
st.subheader("Averaging the trees: one WS parameter, many bootstrap trees")
@st.cache_resource(show_spinner=False, max_entries=8)
def fit_1d(n_, seed_, B_, d_, l_):
    df_, _, _, lot_ = load(n_, seed_)
    sub = df_[np.isin(lot_, TRAIN_LOTS)].iloc[:300]
    x1 = sub[["vref_ws_mv"]].to_numpy().astype(np.float32).astype(float)
    y1 = sub["ft_gain_ppm"].to_numpy()
    reg = RandomForestRegressor(n_estimators=int(B_), max_features=1.0, max_depth=int(d_), min_samples_leaf=int(l_),
                                n_jobs=-1, random_state=0).fit(x1, y1)
    return x1, y1, reg
x1, y1, reg = fit_1d(n, seed, B, depth, leaf)
xs = np.linspace(x1.min(), x1.max(), 300)[:, None]
tree_curves = np.array([t.predict(xs) for t in reg.estimators_])
avg_curve = tree_curves.mean(0)
truth = 40 * np.tanh((xs[:, 0] - 1250.0) / 1.5)
truth = truth + (y1.mean() - (40 * np.tanh((x1[:, 0] - 1250.0) / 1.5)).mean())
x_probe = _ctl1.slider(r"Probe vref $x$ (mV) for the worked average", float(np.round(x1.min(), 1)),
                    float(np.round(x1.max(), 1)), 1251.0, step=0.1,
                    help="The vref value at which every tree is evaluated. The live equation adds the individual "
                         "tree predictions and divides by B; the chart marks them as dots on the vermillion line.")
tp = np.array([t.predict(np.array([[x_probe]]))[0] for t in reg.estimators_])
f_hat = float(tp.mean())
show = tp[:3]
terms = " + ".join(val(v, ".1f", 0) for v in show) + (r" + \dots" if B > 3 else "")
live_equation(
    symbolic=(rf"{sym('f', r'\hat f(x)', 3)} = \frac{{1}}{{{sym('B', 'B', 2)}}}\sum_{{b=1}}^{{B}} "
              rf"{sym('T', 'T_b(x)', 0)},\qquad x = {sym('x', r'x_{\text{probe}}', 1)}"),
    substituted=rf"\hat f({val(x_probe, '.1f', 1)}) = \frac{{1}}{{{val(B, '.0f', 2)}}}\big({terms}\big)",
    result=(rf"\hat f = {val(f_hat, '.2f', 3)}\ \text{{ppm}}\qquad(\text{{trees range }}{tp.min():.1f}\text{{ to }}"
            rf"{tp.max():.1f},\ \text{{sd }}{tp.std():.1f})"),
    title=f"Forest prediction of the FT gain error at one vref: the average of {B} bootstrap trees",
)
param_legend([
    (r"x_{\text{probe}}", "probe vref (vermillion vertical line)", f"{x_probe:.1f}\\ \\text{{mV}}", 1),
    ("T_b(x)", "prediction of tree b at the probe (blue dots; first three trees drawn as blue lines)",
     f"{show[0]:.1f},\\ {show[1]:.1f},\\ {show[2]:.1f},\\dots", 0),
    ("B", "number of trees averaged", f"{B}", 2),
    (r"\hat f(x)", "forest average (purple curve and star)", f"{f_hat:.2f}", 3),
])
use_style()
st.markdown("*In test terms: each grey dot is one training die, its WS vref against its FT gain error; each thin blue "
            "staircase is one tree grown on a different bootstrap resample of these dies, the purple curve is the "
            "forest average that the screen would use.*")
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
ax = axes[0]
ax.scatter(x1[:, 0], y1, s=8, c="grey", alpha=0.5, label="dies (FT gain error)")
for k in range(3):
    ax.plot(xs[:, 0], tree_curves[k], color=PARAM_COLORS[0], lw=0.9, alpha=0.8, label="single trees" if k == 0 else None)
ax.plot(xs[:, 0], avg_curve, color=PARAM_COLORS[3], lw=2.6, label=rf"forest average of B = {B}")
ax.plot(xs[:, 0], truth, "k--", lw=1.2, label=r"true shape $40\tanh(z)$")
ax.axvline(x_probe, color=PARAM_COLORS[1], lw=2)
ax.plot(np.full(len(tp), x_probe), tp, "o", color=PARAM_COLORS[0], ms=3, alpha=0.4)
ax.plot([x_probe], [f_hat], "*", color=PARAM_COLORS[3], ms=16, mec="k")
ax.set(xlabel="WS vref (mV)", ylabel="FT gain error (ppm)", title="Three trees vs the average of all trees")
ax.legend(fontsize=8, loc="upper left")
ax = axes[1]
ax.hist(tp, bins=25, color=PARAM_COLORS[0], alpha=0.7)
ax.axvline(f_hat, color=PARAM_COLORS[3], lw=2.5, label=rf"average $\hat f$ = {f_hat:.1f}")
ax.set(xlabel=r"tree prediction $T_b(x_{\mathrm{probe}})$ (ppm)", ylabel="number of trees",
       title=f"The {B} tree votes at vref = {x_probe:.1f} mV")
ax.legend(fontsize=8)
plt.tight_layout()
_chart1.pyplot(fig)
plt.close(fig)
_notes1.caption("How to read these charts. **Left**: x = WS vref, y = FT gain error; grey dots are 300 training dies. "
           "The thin blue staircases are three single trees: they jump to follow individual dies and disagree with "
           "each other. The purple curve is the average of all trees and should follow the dashed true S-curve. "
           "**Right**: the spread of the individual tree predictions at the probe vref; the purple line is their "
           "average. Good: a smooth purple curve close to the dashed line. Bad: a staircase purple curve (too few "
           "trees or too shallow).")
spread = float(np.mean(tree_curves.std(0)))
st.info(f"At this setting a single tree's prediction scatters by about {spread:.1f} ppm (mean sd across trees), "
        f"while the average curve stays within {np.mean(np.abs(avg_curve - truth)):.1f} ppm of the true shape on "
        "average: the disagreements cancel.")
# ---------------------------------------------------------------- variance of the average
st.subheader(r"Why averaging works: $\mathrm{Var}(\hat f)=\rho\sigma^2+\frac{1-\rho}{B}\sigma^2$")
@st.cache_data(show_spinner=False)
def var_experiment(n_, seed_, m_, d_, l_, Bv=40, R=6):
    _, X_, y_, lot_ = load(n_, seed_)
    tr_ = np.isin(lot_, TRAIN_LOTS)
    Xa, ya = X_[tr_][:800], y_[tr_][:800]
    Xb = X_[~tr_][:300]
    rng = np.random.default_rng(1)
    preds = []
    for r in range(R):
        idx = rng.integers(0, len(ya), len(ya))
        f = RandomForestClassifier(n_estimators=Bv, max_features=int(m_), max_depth=int(d_), min_samples_leaf=int(l_),
                                   n_jobs=-1, random_state=r).fit(Xa[idx], ya[idx])
        preds.append(np.array([t.predict_proba(Xb)[:, -1] for t in f.estimators_]))
    P = np.array(preds)
    sigma2 = float(np.mean(P.reshape(-1, P.shape[-1]).var(0)))
    h1, h2 = P[:, : Bv // 2].mean(1), P[:, Bv // 2:].mean(1)
    rho_s2 = float(np.mean(np.mean((h1 - h1.mean(0)) * (h2 - h2.mean(0)), 0)))
    measured = float(np.mean(P.mean(1).var(0)))
    return sigma2, rho_s2, measured, Bv, R
sigma2, rho_s2, var_meas, Bv, R = var_experiment(n, seed, m_feat, depth, leaf)
rho = float(np.clip(rho_s2 / max(sigma2, 1e-12), 0.0, 1.0))
var_B = rho * sigma2 + (1 - rho) * sigma2 / B
var_Bv = rho * sigma2 + (1 - rho) * sigma2 / Bv
live_equation(
    symbolic=(rf"{sym('V', r'\mathrm{Var}(\hat f)', 3)} = {sym('rho', r'\rho', 1)}\,{sym('s2', r'\sigma^2', 0)} + "
              rf"\frac{{1-{sym('rho', r'\rho', 1)}}}{{{sym('B', 'B', 2)}}}\,{sym('s2', r'\sigma^2', 0)}"),
    substituted=(rf"\mathrm{{Var}}(\hat f) = {val(rho, '.3f', 1)}\times{val(sigma2, '.5f', 0)} + "
                 rf"\frac{{1-{val(rho, '.3f', 1)}}}{{{val(B, '.0f', 2)}}}\times{val(sigma2, '.5f', 0)}"),
    result=(rf"\mathrm{{Var}}(\hat f) = {val(var_B, '.6f', 3)}\qquad(\text{{floor }}\rho\sigma^2 = "
            rf"{rho * sigma2:.6f},\ \text{{one tree }}\sigma^2 = {sigma2:.5f})"),
    title=(f"Variance of the forest fail probability on held-out dies, with rho and sigma^2 measured from {R} "
           f"resampled training sets x {Bv} trees at the current m, depth and leaf size"),
)
param_legend([
    (r"\sigma^2", "variance of ONE tree's fail probability at a fixed die (over training sets and tree randomness)",
     f"{sigma2:.5f}", 0),
    (r"\rho", "correlation between two trees of the same forest (shared error; red dotted floor on the chart)",
     f"{rho:.3f}", 1),
    ("B", "number of trees (green vertical line)", f"{B}", 2),
    (r"\mathrm{Var}(\hat f)", "variance of the forest average (purple curve and marker)", f"{var_B:.6f}", 3),
])
st.markdown(rf"Check: the directly measured variance of {R} forests of $B = {Bv}$ trees is "
            rf"${var_meas:.6f}$; the formula with the measured $\rho$ and $\sigma^2$ gives ${var_Bv:.6f}$ at "
            rf"$B = {Bv}$. A gap of tens of % is Monte-Carlo noise from only {R} training sets.")
st.markdown("*In test terms: how much the predicted FT-fail probability of a die would move if you had probed a "
            "different set of training wafers; the floor is the part that all trees share and no extra tree removes.*")
Bs = np.arange(1, 301)
fig2, ax2 = new_figure(r"Variance of the average vs the number of trees", "number of trees B",
                       r"$\mathrm{Var}(\hat f)$", figsize=(9, 4))
ax2.plot(Bs, rho * sigma2 + (1 - rho) * sigma2 / Bs, color=PARAM_COLORS[3], lw=2.2,
         label=r"$\rho\sigma^2+(1-\rho)\sigma^2/B$")
ax2.axhline(rho * sigma2, color=PARAM_COLORS[1], ls=":", lw=2, label=rf"floor $\rho\sigma^2$ = {rho * sigma2:.5f}")
ax2.axhline(sigma2, color=PARAM_COLORS[0], ls="--", lw=1.2, label=rf"one tree $\sigma^2$ = {sigma2:.5f}")
ax2.axvline(B, color=PARAM_COLORS[2], lw=2, label=f"your B = {B}")
ax2.plot([B], [var_B], "o", color=PARAM_COLORS[3], ms=10, mec="k")
ax2.plot([Bv], [var_meas], "s", color="k", ms=8, label=f"measured, B = {Bv}")
ax2.set_xscale("log")
ax2.legend(fontsize=8)
st.pyplot(fig2)
plt.close(fig2)
st.caption(r"How to read this chart: x = number of trees $B$ (log scale), y = variance of the forest fail "
           r"probability. The purple curve falls like $1/B$ toward the red dotted floor $\rho\sigma^2$; the blue dashed "
           r"line is a single tree. Good: your $B$ (green) where the curve is already flat. Lower $m$ lowers the "
           r"floor ($\rho$) but raises $\sigma^2$. " + f"Reference: {CITE_RF}.")
if rho > 0.6:
    st.warning(rf"$\rho$ = {rho:.2f}: the trees are strongly alike (m = {m_feat} of {len(FEATS)}), so averaging "
               "removes little. Lower max_features to decorrelate them.")
elif (1 - rho) * sigma2 / B > 0.1 * var_B:
    st.info(rf"With B = {B}, the $(1-\rho)\sigma^2/B$ term is still {(1 - rho) * sigma2 / B / var_B:.0%} of the "
            "variance: more trees would still help.")
else:
    st.success(rf"With B = {B}, the variance is within 10 % of its floor $\rho\sigma^2$: more trees would not help.")
# ---------------------------------------------------------------- OOB vs B
st.subheader("Out-of-bag error vs the number of trees")
st.latex(r"P(\text{die } i \notin \text{bootstrap}) = \Big(1-\frac1n\Big)^n \to e^{-1}\approx 0.368,\qquad "
         r"\hat p_i^{\text{OOB}} = \frac{1}{|\mathcal B_i|}\sum_{b\in\mathcal B_i} T_b(x_i)")
st.markdown("*In test terms: every training die is scored only by the trees that did not see it, like a "
            "correlation unit that was kept out of the limit setting.*")
fig3, ax3 = new_figure("OOB and held-out-lot Brier score vs B", "number of trees B", "Brier score (lower = better)",
                       figsize=(9, 4))
bb = np.arange(1, B + 1)
ax3.plot(bb, oob_brier, color=PARAM_COLORS[0], lw=2, label="OOB (training lots A-D)")
ax3.plot(bb, te_brier, color=PARAM_COLORS[2], lw=2, label="held-out lots E-F")
ax3.axhline(ytr.mean() * (1 - ytr.mean()), color="grey", ls=":", label="constant fail rate (no model)")
ax3.axvline(B, color=PARAM_COLORS[2], lw=1, ls="--")
ax3.legend(fontsize=8)
st.pyplot(fig3)
plt.close(fig3)
st.caption("How to read this chart: x = number of trees so far, y = Brier score of the averaged fail probability. "
           "Both curves fall steeply over the first trees and then flatten: the forest does not overfit by adding "
           "trees. Early on the OOB curve is noisy because some dies have no OOB tree yet. A gap between the two "
           "curves is the lot effect that OOB cannot see. " + f"Reference: {CITE_RF}.")
k10 = int(np.argmax(oob_brier <= oob_brier[-1] * 1.01))
st.info(f"The OOB Brier is within 1 % of its final value after {k10 + 1} trees; the remaining {B - k10 - 1} trees "
        "only stabilise the importances.")
# ---------------------------------------------------------------- importance
st.subheader("Root cause: which WS parameters carry the FT-fail information? MDI vs permutation")
st.latex(r"\text{MDI}_j = \frac1B\sum_b\sum_{t\in T_b:\,j(t)=j}\frac{n_t}{N}\Delta I(t),\qquad "
         r"\text{PI}_j = \mathrm{AUC}(X_{\text{held-out}}) - \mathrm{AUC}(X_{\text{held-out}}\text{ with column } j "
         r"\text{ shuffled})")
@st.cache_data(show_spinner=False)
def importances(n_, seed_, B_, m_, d_, l_):
    rf_ = fit_forest(n_, seed_, B_, m_, d_, l_)
    _, X_, y_, lot_ = load(n_, seed_)
    Xb, yb = X_[~np.isin(lot_, TRAIN_LOTS)][:600], y_[~np.isin(lot_, TRAIN_LOTS)][:600]
    base = safe_auc(yb, rf_.predict_proba(Xb)[:, 1])
    rng = np.random.default_rng(0)
    reps = 3 if B_ <= 100 else (2 if B_ <= 200 else 1)
    groups = [[j] for j in range(len(FEATS))] + [[0, 1]]
    out = []
    for g in groups:
        drops = []
        for _ in range(reps):
            Xp = Xb.copy()
            perm = rng.permutation(len(Xb))
            Xp[:, g] = Xb[perm][:, g]
            drops.append(base - safe_auc(yb, rf_.predict_proba(Xp)[:, 1]))
        out.append((float(np.mean(drops)), float(np.std(drops))))
    return base, out
base_auc, pi = importances(n, seed, B, m_feat, depth, leaf)
imp = pd.DataFrame({"parameter": FEATS, "MDI (training dies)": rf.feature_importances_,
                    "permutation drop in AUC (lots E-F, up to 600 dies)": [p[0] for p in pi[:-1]],
                    "perm sd": [p[1] for p in pi[:-1]]})
imp = imp.sort_values("permutation drop in AUC (lots E-F, up to 600 dies)", ascending=True)
st.markdown("*In test terms: the left bars say which WS tests the trees chose to split on; the right bars say how "
            "much worse the screen ranks the fails of new lots when one test's column is scrambled, i.e. which "
            "tests really carry the FT-fail information.*")
fig4, axes4 = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
informative = {"vref_ws_mv", "vref_dup_mv", "ileak_ws_na", "vos_ws_uv", "idd_ws_ma"}
cols = [PARAM_COLORS[2] if f in informative else (PARAM_COLORS[4] if f == "chuck_temp_c" else PARAM_COLORS[7])
        for f in imp["parameter"]]
axes4[0].barh(imp["parameter"], imp["MDI (training dies)"], color=cols)
axes4[0].set(title="MDI: mean decrease in impurity (training dies)", xlabel="share of impurity decrease")
axes4[1].barh(imp["parameter"], imp["permutation drop in AUC (lots E-F, up to 600 dies)"], xerr=imp["perm sd"], color=cols)
axes4[1].axvline(0, color="k", lw=0.8)
axes4[1].set(title=f"Permutation importance on held-out lots E-F (base AUC {base_auc:.3f})", xlabel="drop in AUC")
plt.tight_layout()
st.pyplot(fig4)
plt.close(fig4)
st.caption("How to read this chart: one bar per WS parameter, sorted by permutation importance. Green = parameters "
           "that are in the true FT-fail rule, orange = the chuck temperature (a lot-level tester setting), grey = "
           "pure noise. **Left** (MDI) is free but measured on the training dies and favours continuous, noisy "
           "columns. **Right** (permutation, on lots the forest never saw) is the drop in AUC when the column is "
           "shuffled; error bars = sd over repeats (3 repeats up to B = 100, 2 up to 200, 1 above, to stay fast). Good: green bars on top on the right, grey bars near 0. "
           f"Reference: {CITE_IMP}.")
mdi_rank = list(pd.Series(rf.feature_importances_, index=FEATS).sort_values(ascending=False).index)
noise_in_mdi = [f for f in mdi_rank[:5] if f.startswith("noise") or f == "chuck_temp_c"]
if noise_in_mdi:
    st.warning(f"MDI puts {', '.join(noise_in_mdi)} in its top 5, although they carry no die-level FT information. "
               "Never hand an MDI-only ranking to the device engineer.")
st.info(rf"The twin vref probes: alone they drop the AUC by {pi[0][0]:.3f} and {pi[1][0]:.3f}; shuffled **together** "
        rf"by {pi[-1][0]:.3f}. Correlated tests share (and hide) their importance: permute them as a group.")
# ---------------------------------------------------------------- screen
st.subheader("By-product: a WS screen on the held-out lots")
t_rej = st.slider("reject threshold on the forest fail probability $t$", 0.01, 0.9, 0.05, step=0.01,
                  help=r"A held-out die is rejected at WS when its forest fail probability is at least $t$. With an "
                       r"escape costing 20 and an overkill costing 1 the cost rule gives $t^*=1/21\approx 0.05$.")
rows = []
for name, msk in [("lot E", lot_te == "E"), ("lot F", lot_te == "F"), ("E+F pooled", np.ones(len(yte), bool))]:
    yy, rr = yte[msk], p_te[msk] >= t_rej
    rows.append({"lots": name, "dies": int(msk.sum()), "FT fails": int(yy.sum()), "rejected": int(rr.sum()),
                 "capture": round(float(rr[yy == 1].mean()) if yy.sum() else float("nan"), 3),
                 "overkill": int((rr & (yy == 0)).sum()), "escapes": int((~rr & (yy == 1)).sum()),
                 "cost (20 x esc + ovk)": int(20 * (~rr & (yy == 1)).sum() + (rr & (yy == 0)).sum())})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
st.caption("How to read this table: per held-out lot and pooled, the dies the screen rejects at threshold t. Capture "
           "= share of FT fails rejected; overkill = good dies rejected; escapes = FT fails kept. Report both costs "
           "per lot: a pooled number can hide one bad lot.")
st.info("Things to try: m = 10 (bagging) vs m = 1; depth 2 (biased trees); leaf size 1 (overconfident leaves); "
        "B = 10 vs 300 on the OOB chart; a new seed to see which importances are stable.")
# ---------------------------------------------------------------- trace
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m16 Random forest", [
        {"concept": r"Bagging: average of $B$ bootstrap trees, $\mathrm{Var}=\rho\sigma^2+\frac{1-\rho}{B}\sigma^2$",
         "formula": r"\hat f(x) = \frac1B\sum_{b=1}^B T_b(x)",
         "ds_role": "Ensemble averaging (variance reduction)",
         "ds_detail": "Turns an unstable, low-bias learner into a stable predictor; the same idea is behind "
                      "model averaging, dropout (m32) and deep ensembles for uncertainty (m44).",
         "elec": "Stable WS-to-FT fail probability per die",
         "elec_detail": "Data: one row per die, WS parametric columns, FT pass/fail. Decision: a fail probability "
                        "that does not jump when a few wafers are added. Pitfall: shallow trees: averaging cannot "
                        "remove their bias."},
        {"concept": r"Out-of-bag score: each die scored by the trees that never saw it ($e^{-1}\approx 36.8\,\%$)",
         "formula": r"\hat p_i^{\text{OOB}} = \frac{1}{|\mathcal B_i|}\sum_{b \in \mathcal B_i} T_b(x_i)",
         "ds_role": "Model validation (over/underfitting)",
         "ds_detail": "A free internal validation; it is a random split of the training rows, so it inherits every "
                      "problem of random CV with grouped data (m41 validation and leakage).",
         "elec": "Quick check of a screen before a lot-wise test",
         "elec_detail": "Data: the training lots only. Decision: how many trees and which max_features. Pitfall: "
                        "OOB dies come from the same lots, so the OOB score is optimistic when lots differ; confirm "
                        "on whole held-out lots."},
        {"concept": "Permutation importance on held-out lots vs MDI",
         "formula": r"\text{PI}_j = s(X) - s(X_{\pi(j)})",
         "ds_role": "Sensitivity / feature importance",
         "ds_detail": "Model-agnostic importance measured on unseen data; MDI is a training-set by-product biased "
                      "toward continuous, noisy columns. Leads to partial dependence and SHAP (m43).",
         "elec": "Rank WS parameters for an FT-fail root cause",
         "elec_detail": "Data: die-level WS/FT table of the excursion lots. Decision: the short list of WS tests to "
                        "hand to failure analysis or the device engineer. Pitfall: a lot-identifying tester setting "
                        "(chuck temperature, date) ranks high under random splits; importance is not causation."},
        {"concept": "Correlated twin tests share their importance",
         "formula": r"\text{PI}_{\{j,k\}} \ge \max(\text{PI}_j, \text{PI}_k)",
         "ds_role": "Grouped selection of correlated features",
         "ds_detail": "Cluster highly correlated columns and permute them together, as the elastic net (m08) "
                      "selects correlated groups.",
         "elec": "Two probes of one pad, one test at two temperatures",
         "elec_detail": "Data: WS tests with r > 0.9. Decision: report the group (vref) not each probe. Pitfall: "
                        "each twin alone looks unimportant, so a real root cause is dropped."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        "1. From the STDF parquet (one row per die), take the WS parametric columns and the FT outcome. No scaling; "
        "keep NaN (sklearn 1.4+ forests accept it) but check whether missing values mark stop-on-fail dies.\n"
        "2. Split **by lot**: train on most lots, keep whole lots for evaluation. Drop or flag lot-level columns "
        "(tester settings, dates).\n"
        r"3. Fit `RandomForestClassifier(n_estimators=500, max_features='sqrt', min_samples_leaf=3, oob_score=True, "
        r"n_jobs=-1)`; tune `max_features` with `GroupKFold` (groups = lot). " + f"({CITE_HP})\n"
        "4. Rank with `sklearn.inspection.permutation_importance` on the held-out lots, permute correlated clusters "
        "together, and plot partial dependence of the top tests before naming a root cause.")
    st.markdown("#### When NOT to use it")
    st.markdown(
        "- You need a readable limit chain: a forest of 500 trees is not a test limit; use m15 trees or extract a "
        "rule and verify it.\n"
        "- You must predict outside the training range (a shifted lot, a new corner): the forest is flat beyond "
        "its data.\n"
        "- The best accuracy on many weak, interacting tests is needed: m17 gradient boosting is usually better.\n"
        "- Very few FT fails (under about 30): the importances are noise; use penalised logistic regression (m08, m09).")
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(
        "- **Genomics**: random-forest importance to rank genes or SNPs linked to a disease.\n"
        "- **Ecology / remote sensing**: land-cover classification from satellite bands, with OOB accuracy.\n"
        "- **Finance / credit**: robust default models and variable screening before a scorecard.")
st.subheader("Key takeaways")
st.markdown(
    "- A random forest averages deep trees grown on bootstrap samples with a random subset of $m$ parameters per "
    "split.\n"
    r"- $\mathrm{Var}(\hat f)=\rho\sigma^2+\frac{1-\rho}{B}\sigma^2$: more trees remove the second term, a smaller $m$ "
    r"lowers $\rho$; more trees never overfit.\n"
    r"- Each tree leaves out about $e^{-1}\approx 36.8\,\%$ of the dies: the OOB score is free but optimistic across lots.\n"
    "- MDI is biased toward noisy continuous columns; rank root causes with permutation importance on held-out lots, "
    "grouping correlated tests.\n"
    "- Judge any screen by capture, overkill and escapes per held-out lot.")
st.markdown("**Key formula**")
st.latex(r"\hat f(x) = \frac1B\sum_{b=1}^B T_b(x),\qquad \mathrm{Var}(\hat f) = \rho\,\sigma^2 + \frac{1-\rho}{B}\,"
         r"\sigma^2,\qquad P(i \notin \text{bootstrap}) \approx e^{-1}")
st.markdown(
    r"- $T_b(x)$: prediction of tree $b$; $B$: number of trees; $\sigma^2$: variance of one tree's prediction; "
    r"$\rho$: correlation between two trees.\n"
    r"- $m$ (`max_features`): parameters offered at each split; lower $m$ = lower $\rho$, higher $\sigma^2$.")
st.caption(f"References: {CITE_RF}; {CITE_IMP}; {CITE_HP}.")
st.markdown("**Go deeper:** `modules/b2_kernels_trees/m16_random_forest/lesson.ipynb`")
module_nav("m16_random_forest")
