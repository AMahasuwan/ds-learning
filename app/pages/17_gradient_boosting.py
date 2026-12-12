"""m17 gradient boosting: learning-rate / trees / depth sliders, residual stepper, early stopping, live XGBoost split gain."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeRegressor
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.data import ws_ft_ensemble  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import new_figure, use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import module_nav, page_header  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402
FEATS = ["vref_ws_mv", "vref_dup_mv", "ileak_ws_na", "vos_ws_uv", "idd_ws_ma", "chuck_temp_c",
         "noise_1", "noise_2", "noise_3", "noise_4"]
TRAIN_LOTS = list("ABCD")
CITE_HP = "PSDS › Ch. 6 Statistical Machine Learning › Bagging and the Random Forest / Hyperparameters › p.288"
CITE_RF = "PSDS › Ch. 6 Statistical Machine Learning › Bagging and the Random Forest / Random Forest › p.279"
CITE_IMP = "PSDS › Ch. 6 Statistical Machine Learning › Bagging and the Random Forest / Variable Importance › p.285"
page_header("m17_gradient_boosting", "m17 Gradient boosting explorer (XGBoost)")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "**Gradient boosting** builds the prediction as a **sum of many small trees added one after another**. Start "
        r"from a constant (the fail rate). Then repeat: compute what is still wrong for every die (the **residual**, "
        r"or more generally the gradient $g_i$ of the loss), fit a **small** tree to it, and add a **fraction** $\nu$ "
        r"(the learning rate) of that tree: $F_m(x) = F_{m-1}(x) + \nu f_m(x)$. Each small tree is a weak, biased "
        "model; hundreds of them that correct each other make a strong one. A random forest (m16) averages "
        "independent deep trees to cut **variance**; boosting adds dependent shallow trees to cut **bias**, so it "
        "**can overfit** if you keep adding trees: the number of trees is chosen by **early stopping** on a "
        r"validation lot. XGBoost uses the gradient $g_i$ **and** the curvature $h_i$ of the loss and a penalty "
        r"$\lambda$ on the leaf values: the best value of a leaf is $w^* = -\frac{G}{H+\lambda}$ and a split is kept only "
        r"if its gain beats $\gamma$.\n\n"
        "**Analogy:** trimming a reference voltage in steps: measure the error, apply a partial correction, "
        "measure again. Small steps (low learning rate) are slower but do not overshoot; too many trim steps on one "
        "noisy measurement chase the noise.\n\n"
        "**The data here.** `ws_ft_ensemble` (as in m16): six lots A-F, WS vref (two probes), leakage, offset, Idd, "
        r"chuck temperature and four noise columns. The FT-fail log-odds are $b_0 + 0.9z_{\text{vref}}^2 + "
        r"1.6z_{\text{leak}}[\text{vos}>0] + 2[\text{Idd}>5.45] + u_{\text{lot}}$. **Train** = lots A-D, **valid** "
        "(early stopping, threshold choice) = lot E, **test** (reported once) = lot F.")
    st.caption(f"Reference: {CITE_HP} (tune with cross-validation; boosting needs more care than bagging).")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        r"1. Start at the defaults ($\nu$ = 0.1, 200 trees, depth 3) -> the loss chart shows the train loss falling "
        "and the lot-E loss reaching a minimum (the star = early stopping) -> trees after the star only fit noise.\n"
        r"2. Set $\nu$ = 1.0 -> the lot-E minimum comes after a few trees and the curve turns up quickly -> big steps "
        r"overfit fast. Set $\nu$ = 0.01 -> 400 trees may not even be enough.\n"
        r"3. Use the **iteration stepper** -> at step $m$ the right panel shows the residuals left by $F_{m-1}$ and "
        "the small tree fitted to them; the left panel shows how adding it moves the prediction.\n"
        r"4. Move the **probe split** threshold and the $\lambda$, $\gamma$ sliders -> the live equation shows "
        r"$G_L, H_L, G_R, H_R$, the gain and the two leaf weights; $\gamma$ shifts the gain curve down and can make "
        "every split unprofitable.\n"
        "5. Set depth 1 (stumps) -> the model becomes additive and cannot learn the leakage x offset interaction.\n"
        "6. Move the **reject threshold** -> capture, overkill and escapes on lot F trade against each other; the "
        "threshold chosen on lot E from the 20:1 cost is marked.")
_chart1, _ctl1, _notes1 = demo_block("17_gradient_boosting_1")
c1 = c2 = c3 = _ctl1
nu = c1.slider(r"learning_rate $\nu$ (shrinkage per tree)", 0.01, 1.0, 0.1, step=0.01,
               help=r"Fraction of each new tree added to the model. Small $\nu$ (0.03-0.1) = small, careful steps "
                    "that generalise better but need more trees; large = fast fitting and fast overfitting. "
                    "Recommended 0.05 with early stopping.")
n_trees = c1.slider("n_estimators (maximum number of trees)", 10, 400, 200, step=10,
                    help="Upper limit on the number of trees. The useful number is chosen by early stopping on lot E "
                         "(the star on the loss chart); in production use 1000-3000 with early_stopping_rounds = 50.")
depth = c2.slider("max_depth (size of each tree = order of interaction)", 1, 6, 3,
                  help="Depth 1 = stumps = an additive model (no interactions); depth 2 = two-way interactions, and "
                       "so on. Test data usually need 2-6. Deeper trees fit faster and overfit faster.")
lam = c2.slider(r"reg_lambda $\lambda$ (L2 penalty on leaf values)", 0.0, 10.0, 1.0, step=0.1,
                help=r"Added to the curvature $H$ in the leaf weight $-G/(H+\lambda)$ and in the gain: shrinks leaves "
                     r"built on few dies toward 0. Default 1; raise it if leaves of a handful of dies dominate.")
gam = c3.slider(r"gamma $\gamma$ (minimum gain per split)", 0.0, 5.0, 0.0, step=0.05,
                help=r"A split is kept only if its gain exceeds $\gamma$ (pre-pruning). 0 to start; 0.1-1 if the trees "
                     r"are noisy. Note: the xgboost parameter `gamma` is compared with the gain WITHOUT the $\frac12$, "
                     r"so this page passes `gamma` $= 2\gamma$ to xgboost.")
n = c3.slider("number of dies", 600, 3000, 1500, step=100,
              help="Dies over the six lots (about one sixth per lot). More dies = more reliable curves.")
seed = c3.number_input("Seed", value=0, step=1,
                       help="Random-number seed for the synthetic dies; a new seed draws new dies and lot effects.")
@st.cache_data(show_spinner=False)
def load(n_, seed_):
    df_ = ws_ft_ensemble(n=int(n_), seed=int(seed_))
    X_ = df_[FEATS].to_numpy().astype(np.float32).astype(float)
    return df_, X_, df_["ft_fail"].to_numpy(), df_["lot"].to_numpy()
@st.cache_resource(show_spinner=False, max_entries=8)
def fit_xgb(n_, seed_, nu_, T_, d_, lam_, gam_):
    _, X_, y_, lot_ = load(n_, seed_)
    tr_, va_ = np.isin(lot_, TRAIN_LOTS), lot_ == "E"
    mdl = xgb.XGBClassifier(n_estimators=int(T_), learning_rate=float(nu_), max_depth=int(d_), reg_lambda=float(lam_),
                            gamma=2.0 * float(gam_), tree_method="hist", n_jobs=4, eval_metric="logloss",
                            base_score=float(y_[tr_].mean()), random_state=0)
    mdl.fit(X_[tr_], y_[tr_], eval_set=[(X_[tr_], y_[tr_]), (X_[va_], y_[va_])], verbose=False)
    ev = mdl.evals_result()
    return mdl, np.array(ev["validation_0"]["logloss"]), np.array(ev["validation_1"]["logloss"])
df, X, y, lot = load(n, seed)
tr, va, te = np.isin(lot, TRAIN_LOTS), lot == "E", lot == "F"
model, loss_tr, loss_va = fit_xgb(n, seed, nu, n_trees, depth, lam, gam)
best = int(np.argmin(loss_va))
def safe_auc(yv, pv):
    return float(roc_auc_score(yv, pv)) if 0 < yv.sum() < len(yv) else float("nan")
p_va = model.predict_proba(X[va], iteration_range=(0, best + 1))[:, 1]
p_te = model.predict_proba(X[te], iteration_range=(0, best + 1))[:, 1]
p_te_all = model.predict_proba(X[te])[:, 1]
auc_va, auc_te, auc_te_all = safe_auc(y[va], p_va), safe_auc(y[te], p_te), safe_auc(y[te], p_te_all)
m1, m2, m3, m4 = st.columns(4)
m1.metric("early-stopping tree count", f"{best + 1} of {n_trees}")
m2.metric("lot E log-loss (min)", f"{loss_va[best]:.4f}")
m3.metric("lot F AUC (early-stopped)", f"{auc_te:.3f}")
m4.metric("lot F AUC (all trees)", f"{auc_te_all:.3f}")
with st.expander("What do these numbers mean?", expanded=False):
    st.markdown(
        r"- **log-loss**: $-\frac1n\sum_i[y_i\log\hat p_i + (1-y_i)\log(1-\hat p_i)]$ (m06), the loss boosting minimises; "
        "lower is better, and it also punishes badly calibrated probabilities.\n"
        "- **early-stopping tree count**: the number of trees with the lowest lot-E log-loss.\n"
        "- **lot F AUC**: how well the fail probability ranks the FT fails of the test lot above the passes "
        "(1 = perfect, 0.5 = coin flip), with the early-stopped model and with all trees.")
if best + 1 == n_trees:
    st.warning(f"The lot-E loss is still falling at the last tree ({n_trees}): the learning rate {nu:.2f} is too small "
               "for this many trees. Allow more trees or raise the learning rate.")
elif loss_va[-1] > loss_va[best] * 1.05:
    st.warning(f"With all {n_trees} trees the lot-E loss is {loss_va[-1] / loss_va[best] - 1:.0%} above its minimum at "
               f"tree {best + 1}: the extra trees overfit. This is why boosting needs early stopping.")
else:
    st.success(f"Early stopping picks {best + 1} trees; the lot-E loss with all trees is within 5 % of the minimum.")
if depth == 1:
    st.info("Depth 1 (stumps): the model is a sum of one-parameter functions and cannot represent the leakage x "
            "offset interaction of the true rule.")
# ---------------------------------------------------------------- iteration stepper (1-D)
st.subheader("Iteration stepper: fit the residuals, add a small correction, repeat")
st.latex(r"r_i^{(m)} = y_i - F_{m-1}(x_i) = -g_i,\qquad F_m(x) = F_{m-1}(x) + \nu\, f_m(x),\qquad F_0 = \bar y")
@st.cache_data(show_spinner=False)
def boost_1d(n_, seed_, nu_, d_, M=30):
    df_, _, _, lot_ = load(n_, seed_)
    sub = df_[np.isin(lot_, TRAIN_LOTS)].iloc[:300]
    x1 = sub[["vref_ws_mv"]].to_numpy().astype(np.float32).astype(float)
    y1 = sub["ft_gain_ppm"].to_numpy()
    xs_ = np.linspace(x1.min(), x1.max(), 300)[:, None]
    F, Fg = np.full(len(y1), y1.mean()), np.full(len(xs_), y1.mean())
    hist_F, hist_res, hist_tree, mse = [Fg.copy()], [], [], [float(np.mean((y1 - F) ** 2))]
    for _ in range(M):
        res = y1 - F
        t = DecisionTreeRegressor(max_depth=int(d_), random_state=0).fit(x1, res)
        hist_res.append(res)
        hist_tree.append(t.predict(xs_))
        F = F + nu_ * t.predict(x1)
        Fg = Fg + nu_ * t.predict(xs_)
        hist_F.append(Fg.copy())
        mse.append(float(np.mean((y1 - F) ** 2)))
    return x1, y1, xs_, hist_F, hist_res, hist_tree, mse
x1, y1, xs, hist_F, hist_res, hist_tree, mse1 = boost_1d(n, seed, nu, depth)
step = _ctl1.slider("Iteration $m$ (which tree is being added)", 1, 30, 5,
                 help=r"Shows the residuals $r^{(m)}$ left by the first $m-1$ trees and the $m$-th small tree fitted to "
                      r"them (depth = max_depth, learning rate = $\nu$ above). Step through to watch the fit improve.")
st.markdown("*In test terms: each grey dot is one training die, WS vref against its FT gain error; the model is "
            "trimmed step by step, every step a small tree that corrects what the previous steps still got wrong.*")
use_style()
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
ax = axes[0]
ax.scatter(x1[:, 0], y1, s=8, c="grey", alpha=0.5, label="dies")
ax.plot(xs[:, 0], hist_F[step - 1], color=PARAM_COLORS[0], lw=1.8, ls="--", label=rf"$F_{{{step - 1}}}$ (before)")
ax.plot(xs[:, 0], hist_F[step], color=PARAM_COLORS[3], lw=2.4, label=rf"$F_{{{step}}} = F_{{{step - 1}}} + \nu f_{{{step}}}$")
ax.set(xlabel="WS vref (mV)", ylabel="FT gain error (ppm)", title=f"Model after {step} trees (MSE {mse1[step]:.1f})")
ax.legend(fontsize=8, loc="upper left")
ax = axes[1]
ax.scatter(x1[:, 0], hist_res[step - 1], s=8, c=PARAM_COLORS[1], alpha=0.5, label=rf"residuals $r^{{({step})}}$")
ax.plot(xs[:, 0], hist_tree[step - 1], color=PARAM_COLORS[2], lw=2.4, label=rf"tree $f_{{{step}}}$ fitted to them")
ax.axhline(0, color="k", lw=0.8)
ax.set(xlabel="WS vref (mV)", ylabel="residual (ppm)", title=f"Step {step}: what is still unexplained")
ax.legend(fontsize=8, loc="upper left")
plt.tight_layout()
_chart1.pyplot(fig)
plt.close(fig)
_notes1.caption("How to read these charts. **Left**: grey dots = 300 training dies; the blue dashed curve is the model "
           r"before step $m$, the purple curve after adding $\nu$ times the new tree. **Right**: vermillion dots = the "
           r"residuals the new tree must explain, green staircase = the small tree fitted to them. Good: residuals "
           "shrink toward a structureless cloud around 0 as $m$ grows. Bad: the green tree chasing single dies "
           "(too deep, or too many steps).")
st.info(f"MSE: {mse1[0]:.1f} at the start (constant), {mse1[step]:.1f} after {step} trees, {mse1[-1]:.1f} after 30 "
        rf"with $\nu$ = {nu:.2f}. With a small $\nu$ each step removes only a fraction of the residual.")
# ---------------------------------------------------------------- loss curves
st.subheader("Train and validation loss: early stopping")
st.markdown("*In test terms: the train lots keep improving with every tree, but what matters is the next lot (E): "
            "the star is where adding trees stops helping a lot the model has not seen.*")
fig2, ax2 = new_figure("Log-loss after every tree", "number of trees", "log-loss", figsize=(9, 4))
tt = np.arange(1, len(loss_tr) + 1)
ax2.plot(tt, loss_tr, color=PARAM_COLORS[0], lw=2, label="train lots A-D")
ax2.plot(tt, loss_va, color=PARAM_COLORS[1], lw=2, label="valid lot E")
ax2.plot([best + 1], [loss_va[best]], "*", color="gold", ms=18, mec="k", label=f"early stop: {best + 1} trees")
ax2.axvline(best + 1, color="gold", ls="--", lw=1)
ax2.legend(fontsize=8)
st.pyplot(fig2)
plt.close(fig2)
st.caption("How to read this chart: x = number of trees, y = log-loss. The blue train curve can only go down; the "
           "vermillion lot-E curve goes down, reaches a minimum (gold star) and then rises when the new trees fit "
           r"noise. Good: a wide, flat minimum. Bad: an early, sharp minimum ($\nu$ too large) or no minimum at all "
           r"($\nu$ too small). Report the score on lot F, never on the lot used for stopping. " + f"({CITE_HP})")
# ---------------------------------------------------------------- live split gain
st.subheader("Live equation: XGBoost split gain and leaf weights at a probe root split")
PROBE = {"idd_ws_ma": (4.4, 5.8, 5.45, 0.01, "mA"), "vref_ws_mv": (1246.0, 1254.0, 1252.5, 0.05, "mV"),
         "ileak_ws_na": (0.3, 3.0, 1.0, 0.01, "nA"), "vos_ws_uv": (-100.0, 100.0, 0.0, 1.0, "µV")}
_chart2, _ctl2, _notes2 = demo_block("17_gradient_boosting_2")
pc1 = pc2 = _ctl2
pf = pc1.selectbox("Probe feature", list(PROBE), index=0,
                   help="WS parameter of the candidate split of the first tree's root node (training lots A-D). At "
                        r"the start every die has $\hat p = $ the training fail rate, so $g_i = \hat p - y_i$ and "
                        r"$h_i = \hat p(1-\hat p)$.")
lo, hi, d0, stp, unit = PROBE[pf]
theta = pc2.slider(rf"Probe threshold $\theta$ ({unit})", lo, hi, d0, step=stp,
                   help=r"Dies with the reading $< \theta$ go left (L), the others right (R). Move it to find the "
                        "largest gain; XGBoost's exact split search does this for every midpoint and every parameter.")
jf = FEATS.index(pf)
Xtr, ytr = X[tr], y[tr]
p0 = float(ytr.mean())
g, h = p0 - ytr, np.full(len(ytr), p0 * (1 - p0))
L = Xtr[:, jf] < theta
GL, HL, GR, HR = float(g[L].sum()), float(h[L].sum()), float(g[~L].sum()), float(h[~L].sum())
def gain_of(gl, hl, gr, hr):
    return 0.5 * (gl ** 2 / (hl + lam) + gr ** 2 / (hr + lam) - (gl + gr) ** 2 / (hl + hr + lam)) - gam
gain = gain_of(GL, HL, GR, HR)
wL, wR = -GL / (HL + lam), -GR / (HR + lam)
live_equation(
    symbolic=(rf"{sym('G', r'\text{Gain}', 3)} = \frac12\Big[\frac{{{sym('GL', 'G_L', 0)}^2}}{{{sym('HL', 'H_L', 0)} + "
              rf"{sym('l', r'\lambda', 4)}}} + \frac{{{sym('GR', 'G_R', 2)}^2}}{{{sym('HR', 'H_R', 2)} + {sym('l', r'\lambda', 4)}}}"
              rf" - \frac{{({sym('GL', 'G_L', 0)}+{sym('GR', 'G_R', 2)})^2}}{{{sym('HL', 'H_L', 0)}+{sym('HR', 'H_R', 2)}+"
              rf"{sym('l', r'\lambda', 4)}}}\Big] - {sym('g', r'\gamma', 5)},\qquad "
              rf"{sym('w', r'w^*', 6)} = -\frac{{G}}{{H + {sym('l', r'\lambda', 4)}}}"),
    substituted=(rf"\text{{Gain}} = \frac12\Big[\frac{{{val(GL, '.2f', 0)}^2}}{{{val(HL, '.2f', 0)} + {val(lam, '.1f', 4)}}}"
                 rf" + \frac{{{val(GR, '.2f', 2)}^2}}{{{val(HR, '.2f', 2)} + {val(lam, '.1f', 4)}}} - "
                 rf"\frac{{({val(GL + GR, '.2f')})^2}}{{{val(HL + HR, '.2f')} + {val(lam, '.1f', 4)}}}\Big] - "
                 rf"{val(gam, '.2f', 5)},\qquad \theta = {val(theta, '.2f', 1)}"),
    result=(rf"\text{{Gain}} = {val(gain, '.4f', 3)}\ \ ({'split kept' if gain > 0 else 'split rejected'}),\qquad "
            rf"w_L^* = {val(wL, '.4f', 6)},\ \ w_R^* = {val(wR, '.4f', 6)}\ \text{{(log-odds)}}"),
    title=(f"Root split of the first tree on {pf}: {int(L.sum())} dies left ({int(ytr[L].sum())} fails), "
           f"{int((~L).sum())} right ({int(ytr[~L].sum())} fails); start probability p = {p0:.4f}"),
)
param_legend([
    (r"\theta", f"probe threshold on {pf} (vermillion line)", f"{theta:.2f}", 1),
    (r"G_L,\ H_L", r"sum of gradients $g_i=\hat p-y_i$ and curvatures $h_i=\hat p(1-\hat p)$ of the left dies",
     f"{GL:.2f},\\ {HL:.2f}", 0),
    (r"G_R,\ H_R", "the same for the right dies", f"{GR:.2f},\\ {HR:.2f}", 2),
    (r"\lambda", "L2 penalty on leaf values (reg_lambda)", f"{lam:.1f}", 4),
    (r"\gamma", "minimum gain per split (sky-blue line on the gain chart)", f"{gam:.2f}", 5),
    (r"\text{Gain}", "objective decrease of the split (purple marker)", f"{gain:.4f}", 3),
    (r"w_L^*,\ w_R^*", "leaf values added to the log-odds (times the learning rate)", f"{wL:.4f},\\ {wR:.4f}", 6),
])
xo = np.argsort(Xtr[:, jf], kind="stable")
xsrt, gs, hs = Xtr[xo, jf], g[xo], h[xo]
cg, ch = np.cumsum(gs)[:-1], np.cumsum(hs)[:-1]
okv = xsrt[:-1] < xsrt[1:]
G_all, H_all = float(g.sum()), float(h.sum())
th_c = 0.5 * (xsrt[:-1] + xsrt[1:])[okv]
gc = (0.5 * (cg ** 2 / (ch + lam) + (G_all - cg) ** 2 / (H_all - ch + lam) - G_all ** 2 / (H_all + lam)) - gam)[okv]
kb = int(np.argmax(gc))
st.markdown("*In test terms: how much one WS limit on this parameter would improve the fail prediction in the first "
            "boosting step; positive = worth a split, below 0 = the limit is not worth its extra leaf.*")
fig3, ax3 = new_figure(f"Gain of every candidate root split on {pf}", rf"threshold $\theta$ ({unit})", "Gain",
                       figsize=(9, 4))
ax3.plot(th_c, gc, color="k", lw=1.2, label=r"Gain$(\theta)$")
ax3.axhline(0, color=PARAM_COLORS[5], lw=2, label=rf"0 line (curve already shifted by $-\gamma$ = {-gam:.2f})")
ax3.axvline(theta, color=PARAM_COLORS[1], lw=2)
ax3.plot([theta], [gain], "o", color=PARAM_COLORS[3], ms=11, mec="k", label=f"probe: Gain = {gain:.4f}")
ax3.plot([th_c[kb]], [gc[kb]], "*", color="gold", ms=15, mec="k", label=rf"best $\theta^*$ = {th_c[kb]:.2f}")
ax3.legend(fontsize=8)
_chart2.pyplot(fig3)
plt.close(fig3)
_notes2.caption(r"How to read this chart: x = candidate threshold, y = XGBoost gain of splitting the root there, after "
           r"subtracting $\gamma$. The purple dot is your probe, the gold star the best threshold for this parameter. "
           r"Points below the sky-blue 0 line would be rejected. Raising $\gamma$ moves the whole curve down; raising "
           r"$\lambda$ flattens it, most where one side has few dies. Good: a clear peak well above 0.")
if gc[kb] <= 0:
    st.warning(rf"No threshold on {pf} beats $\gamma$ = {gam:.2f}: the root would not split on this parameter at all.")
elif gain >= 0.98 * gc[kb]:
    st.success("Your probe is at (or within 2 % of) the best threshold for this parameter.")
else:
    st.info(rf"Your probe gain is {gain / gc[kb]:.0%} of the best; move $\theta$ toward {th_c[kb]:.2f}.")
# ---------------------------------------------------------------- application
st.subheader("Application: WS → FT fail prediction with lot-wise validation and the threshold trade-off")
def costs(yy, pp, t):
    rr = pp >= t
    esc, ovk = int((~rr & (yy == 1)).sum()), int((rr & (yy == 0)).sum())
    return {"rejected": int(rr.sum()), "capture": round(float(rr[yy == 1].mean()) if yy.sum() else float("nan"), 3),
            "overkill": ovk, "escapes": esc, "cost (20 x esc + ovk)": 20 * esc + ovk}
grid = np.linspace(0.005, 0.95, 190)
cost_E = np.array([costs(y[va], p_va, t)["cost (20 x esc + ovk)"] for t in grid])
t_E = float(grid[int(np.argmin(cost_E))])
_chart3, _ctl3, _notes3 = demo_block("17_gradient_boosting_3")
t_user = _ctl3.slider("reject threshold on the boosted fail probability $t$", 0.01, 0.9, 0.05, step=0.01,
                   help=r"A lot-F die is rejected at WS when its fail probability is at least $t$. The cost rule with "
                        r"escape 20 and overkill 1 gives $t^* = 1/21 \approx 0.05$; the page also picks the cheapest "
                        "threshold on lot E (never on lot F).")
rows = []
for name, t in [("your t", t_user), ("chosen on lot E (20:1 cost)", t_E), ("1/21 cost rule", 1 / 21), ("0.5 default", 0.5)]:
    for ln, msk in [("E", va), ("F", te)]:
        pp = p_va if ln == "E" else p_te
        rows.append({"threshold": f"{name} = {t:.3f}", "lot": ln, "dies": int(msk.sum()), "FT fails": int(y[msk].sum()),
                     **costs(y[msk], pp, t)})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
st.caption("How to read this table: for each threshold, the screen on the validation lot E and on the test lot F. "
           "Capture = share of FT fails rejected; overkill = good dies rejected; escapes = FT fails kept. Choose the "
           "threshold on lot E, read the honest result on lot F.")
st.markdown("*In test terms: moving the reject limit on the predicted fail probability trades good dies thrown away "
            "(overkill) against FT fails shipped to final test (escapes).*")
capF = np.array([costs(y[te], p_te, t)["capture"] for t in grid])
ovkF = np.array([costs(y[te], p_te, t)["overkill"] for t in grid]) / max(int((y[te] == 0).sum()), 1)
fig4, ax4 = new_figure(f"Lot F trade-off (AUC {auc_te:.3f}, early-stopped model)", "reject threshold t", "fraction",
                       figsize=(9, 4))
ax4.plot(grid, capF, color=PARAM_COLORS[2], lw=2, label="capture (share of FT fails rejected)")
ax4.plot(grid, ovkF, color=PARAM_COLORS[1], lw=2, label="overkill rate (share of good dies rejected)")
ax4.axvline(t_user, color="k", lw=1.5, label=f"your t = {t_user:.2f}")
ax4.axvline(t_E, color="gold", lw=2, ls="--", label=f"chosen on lot E = {t_E:.3f}")
ax4.set_xscale("log")
ax4.legend(fontsize=8)
_chart3.pyplot(fig4)
plt.close(fig4)
_notes3.caption("How to read this chart: x = reject threshold (log scale), y = fraction of lot-F dies. Green = capture, "
           "vermillion = overkill rate; both fall as the threshold rises. Good: a threshold where capture is still "
           "high and overkill already low. The gold line was chosen on lot E, so its lot-F values are an honest estimate.")
fF = costs(y[te], p_te, t_E)
st.info(f"At the lot-E threshold {t_E:.3f}, lot F: capture {fF['capture']:.2f}, overkill {fF['overkill']}, escapes "
        f"{fF['escapes']}. The default 0.5 rejects {costs(y[te], p_te, 0.5)['rejected']} dies: with rare fails the "
        "default threshold is almost never the right one.")
st.info("Things to try: learning rate 1.0 vs 0.01; depth 1 vs 6; gamma 2 (whole trees pruned away); lambda 10; a new seed.")
# ---------------------------------------------------------------- trace
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m17 Gradient boosting", [
        {"concept": r"Boosting = gradient descent in function space, $F_m = F_{m-1} + \nu f_m$",
         "formula": r"g_i = \frac{\partial \ell(y_i, F)}{\partial F}\Big|_{F_{m-1}(x_i)},\quad F_m = F_{m-1} + \nu f_m",
         "ds_role": "Model fitting (optimisation)",
         "ds_detail": "The m05 gradient-descent step applied to the predictions themselves; any differentiable "
                      "loss (log-loss, squared error, quantile) gives a boosting algorithm.",
         "elec": "Most accurate WS-to-FT fail model on tabular test data",
         "elec_detail": "Data: one row per die, hundreds of WS columns, FT pass/fail. Decision: a fail probability "
                        "per die for a WS screen or for test-time reduction. Pitfall: a large learning rate without "
                        "early stopping fits noise."},
        {"concept": r"XGBoost split gain and leaf weight $w^* = -G/(H+\lambda)$",
         "formula": r"\text{Gain} = \tfrac12\Big[\tfrac{G_L^2}{H_L+\lambda}+\tfrac{G_R^2}{H_R+\lambda}-\tfrac{(G_L+G_R)^2}{H_L+H_R+\lambda}\Big]-\gamma",
         "ds_role": "Regularisation & shrinkage",
         "ds_detail": "A second-order (Newton) step with an L2 penalty, the ridge idea of m08 applied to leaf "
                      "values; gamma is a price per leaf like ccp_alpha in m15.",
         "elec": "Robust screens when some leaves rest on a few dies",
         "elec_detail": "Data: rare FT fails, small excursion pockets. Decision: lambda and gamma that stop leaves "
                        "built on a handful of dies. Pitfall: xgboost compares gamma with the gain without the 1/2."},
        {"concept": "Early stopping on a validation lot",
         "formula": r"M^* = \arg\min_m \ell_{\text{valid}}(F_m)",
         "ds_role": "Model selection by cross-validation",
         "ds_detail": "Chooses the number of trees on held-out data; with a third lot for the final report it "
                      "avoids reusing the test data for a decision (m41, m45).",
         "elec": "Lot-wise validation of a WS screen",
         "elec_detail": "Data: lots A-D train, lot E stop and choose the threshold, lot F report. Decision: the "
                        "tree count and the reject threshold. Pitfall: random splits let lot-level settings (chuck "
                        "temperature, date) look predictive."},
        {"concept": r"Reject if $\hat p \ge t$, $t$ chosen from escape and overkill costs",
         "formula": r"t^* = \arg\min_t \big[c_{\text{esc}}\,\text{esc}(t) + c_{\text{ovk}}\,\text{ovk}(t)\big]",
         "ds_role": "Decision threshold / cost-sensitive decisions",
         "ds_detail": "Separates the model (a ranking and probability) from the decision (a threshold from costs), "
                      "as in m09 and m15.",
         "elec": "WS reject threshold for FT fails",
         "elec_detail": "Data: early-stopped probabilities on the validation lot. Decision: the threshold with the "
                        "lowest 20:1 cost, then capture, overkill and escapes per lot on the test lot. Pitfall: "
                        "the default 0.5 rejects almost nothing when fails are rare."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        "1. From the STDF parquet (one row per die), take the WS parametric columns and the FT outcome. No scaling; "
        "XGBoost handles NaN natively (check whether missing values mark stop-on-fail dies).\n"
        "2. Split **by lot**: training lots, one validation lot (early stopping, threshold), one or more test lots.\n"
        r"3. Fit `xgboost.XGBClassifier(n_estimators=2000, learning_rate=0.05, max_depth=3-5, "
        r"early_stopping_rounds=50, eval_metric='logloss')` with `eval_set` = the validation lot; tune the depth by "
        "leave-one-lot-out CV.\n"
        "4. Choose the threshold on the validation lot from your escape and overkill costs and report capture, "
        "overkill and escapes per test lot; compare with the m16 random forest on the same split.")
    st.markdown("#### When NOT to use it")
    st.markdown(
        "- You need a readable limit chain for the test program: use an m15 tree or a rule verified separately.\n"
        "- Very few lots or fails: early stopping and tuning become noisy; a random forest (m16) needs less tuning "
        "or a penalised logistic model (m08, m09) is safer.\n"
        "- Prediction outside the training range (new corner, shifted lot): boosted trees are flat beyond the data.\n"
        "- You have no separate validation lot: without early stopping boosting overfits.")
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(
        "- **Web search and advertising**: click-through prediction and ranking (LambdaMART, LightGBM).\n"
        "- **Insurance and credit**: claim and default models on tabular customer data.\n"
        "- **Kaggle / tabular ML in general**: the default strong baseline for structured data.")
st.subheader("Key takeaways")
st.markdown(
    r"- Boosting adds small trees one at a time, each fitted to the gradient of the loss: $F_m = F_{m-1} + \nu f_m$.\n"
    r"- Small learning rate $\nu$ + many trees + **early stopping on a validation lot**; report on a third lot.\n"
    "- Depth = order of interaction: stumps are additive; 2-6 is typical for test data.\n"
    r"- XGBoost: leaf weight $w^* = -G/(H+\lambda)$, split gain with penalty $\lambda$ and price per leaf $\gamma$.\n"
    "- Choose the reject threshold from escape and overkill costs on the validation lot, never 0.5 by default.")
st.markdown("**Key formula**")
st.latex(r"\text{Gain} = \frac12\Big[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-"
         r"\frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\Big]-\gamma,\qquad w^* = -\frac{G}{H+\lambda},\qquad "
         r"F_m = F_{m-1} + \nu f_m")
st.markdown(
    r"- $G = \sum_i g_i$, $H = \sum_i h_i$: sums of the loss gradient and curvature over the dies of a node; for "
    r"log-loss $g_i = \hat p_i - y_i$, $h_i = \hat p_i(1-\hat p_i)$.\n"
    r"- $\lambda$: L2 penalty on leaf values; $\gamma$: minimum gain per split; $\nu$: learning rate; $f_m$: the $m$-th tree.")
st.caption(f"References: {CITE_HP}; {CITE_RF}; {CITE_IMP} (the library returned no boosting-specific section).")
st.markdown("**Go deeper:** `modules/b2_kernels_trees/m17_gradient_boosting/lesson.ipynb`")
module_nav("m17_gradient_boosting")
