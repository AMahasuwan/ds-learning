"""m43 Explainability (SHAP): global vs local explanations, exact Shapley enumeration, KernelSHAP, the correlated proxy
trap (interventional vs observational) and per-die / per-lot explanations of a WS -> FT fail screen."""
import sys
from math import comb, factorial
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.data_m43 import (FEATS_M43, all_masks, features_m43, kernel_shap_from_values, kernel_weight,  # noqa: E402
                              shapley_from_values, shapley_weight, true_logit_m43, values_conditional_gauss,
                              values_interventional, ws_ft_shap)
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import new_figure, use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import module_nav, page_header  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402
page_header("m43_explainability_shap", "m43 Explainability (SHAP) explorer")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "A WS -> FT fail model is only usable as a screen if you can say **why** it rejects a die. Two kinds of "
        "answer exist. **Global** explanations rank the WS parameters over all dies (permutation importance, mean "
        r"$|$SHAP$|$, partial dependence). **Local** explanations split one die's score into per-parameter pieces. "
        "**SHAP** does the local split with the Shapley value from cooperative game theory: each parameter gets its "
        "average marginal contribution over all orders in which parameters could be 'revealed', and the pieces add "
        r"up exactly to $f(x) - E[f]$ (this die's log-odds minus the average die's).\n\n"
        "**Analogy:** three engineers fix a yield problem together; the Shapley value pays each one the average extra "
        "yield they bring when they join the team, averaged over every order of joining.\n\n"
        "**The data here.** `ws_ft_shap`: 10 time-ordered lots x 4 wafers x 500 dies, FT fail rate 2 %. The truth uses "
        "vth (threshold voltage), leakage x offset and an rdson step; `idd_ws_ua` is only a **proxy** correlated with "
        "vth; `noise_1` carries nothing; lot L07 has a vth excursion. Model: XGBoost (150 trees, depth 3) trained on "
        "L01-L06, threshold chosen on L07-L08, tested on L09-L10. The page fits on the CPU (small and fast); the lesson "
        "trains on the GPU when it is available.")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        "1. Part A: compare permutation importance, mean |SHAP| and gain -> all three put vth first and noise last -> "
        "the model learned the right causes when the cause is measured.\n"
        "2. Part B: move the **die** slider -> the bars (one per WS parameter) always add up to the die's log-odds "
        "minus the average (efficiency); pick a feature to see its Shapley sum with live numbers.\n"
        "3. Part C: raise the **number of sampled coalitions** -> the KernelSHAP error falls; at 62 it is exact.\n"
        "4. Part D: set **inputs = proxy only** -> SHAP crowns idd, yet lowering idd changes nothing in reality. Then "
        "set inputs = both and switch **value function** to observational -> idd gets credit although the model barely "
        "uses it. Raise the correlation to 0.98 to make it worse.\n"
        "5. Part E: pick lot L07 -> its risk is pushed up by vth only; change the escape cost to see the screen move.")
use_style()
@st.cache_data(show_spinner=False)
def get_data(rho_, seed_):
    return ws_ft_shap(dies_per_wafer=500, proxy_rho=float(rho_), seed=int(seed_))
@st.cache_resource(show_spinner=False)
def get_model(rho_, seed_, proxy_only_):
    import xgboost as xgb
    df_ = get_data(rho_, seed_)
    feats_ = [c for c in FEATS_M43 if not (proxy_only_ and c == "vth_ws_mv")]
    X_ = features_m43(df_, feats_)
    tr_ = (df_["lot_seq"] <= 6).to_numpy()
    m_ = xgb.XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, min_child_weight=20,
                           reg_lambda=5.0, random_state=0, n_jobs=4, device="cpu").fit(X_[tr_], df_["ft_fail"].to_numpy()[tr_])
    return m_, feats_
def margin_fn(m_):
    return lambda Z: m_.predict(np.asarray(Z, float), output_margin=True)
@st.cache_data(show_spinner=False)
def tree_shap(rho_, seed_, proxy_only_):
    import xgboost as xgb
    m_, feats_ = get_model(rho_, seed_, proxy_only_)
    X_ = features_m43(get_data(rho_, seed_), feats_)
    c_ = m_.get_booster().predict(xgb.DMatrix(X_), pred_contribs=True)
    return c_[:, :-1], float(c_[0, -1])
SEED = 0
df = get_data(0.9, SEED)
X = features_m43(df)
y = df["ft_fail"].to_numpy()
lots = df["lot"].to_numpy()
tr = (df["lot_seq"] <= 6).to_numpy()
va = df["lot_seq"].between(7, 8).to_numpy()
te = (df["lot_seq"] >= 9).to_numpy()
model, _ = get_model(0.9, SEED, False)
f = margin_fn(model)
prob = lambda Z: model.predict_proba(np.asarray(Z, float))[:, 1]  # noqa: E731
SH, BIAS = tree_shap(0.9, SEED, False)
# ---------------------------------------------------------------- part A
st.header("A. Global explanations: permutation importance, mean |SHAP|, partial dependence and ICE")
@st.cache_data(show_spinner=False)
def global_tab():
    from sklearn.metrics import roc_auc_score
    Xt, yt = X[te], y[te]
    base = roc_auc_score(yt, prob(Xt))
    rs = np.random.RandomState(0)
    pi = []
    for j in range(len(FEATS_M43)):
        Xp = Xt.copy()
        Xp[:, j] = Xp[rs.permutation(len(Xt)), j]
        pi.append(base - roc_auc_score(yt, prob(Xp)))
    gain = model.get_booster().get_score(importance_type="total_gain")
    g = np.array([gain.get(f"f{j}", 0.0) for j in range(len(FEATS_M43))])
    return pd.DataFrame({"permutation AUC drop (test lots)": pi, "mean |SHAP| (log-odds)": np.abs(SH[te]).mean(0),
                         "xgb total-gain share": g / g.sum()}, index=FEATS_M43)
gt = global_tab()
_chart1, _ctl1, _notes1 = demo_block("43_explainability_shap_1")
c1 = c2 = _ctl1
pd_feat = c2.selectbox("feature for PD / ICE", FEATS_M43, index=0,
                       help="Partial dependence (red) = average model output when this feature is set to the grid value "
                            "for every die; grey ICE lines = individual dies. Non-parallel ICE lines = interaction.")
n_ice = c2.slider("number of ICE curves", 10, 200, 50, step=10,
                  help="How many individual dies to draw. 50 is enough to see interactions without clutter.")
j_pd = FEATS_M43.index(pd_feat)
@st.cache_data(show_spinner=False)
def pd_ice(j_):
    Xs = X[te][:400]
    grid = np.linspace(*np.quantile(Xs[:, j_], [0.05, 0.95]), 20)
    ice = np.empty((len(Xs), grid.size))
    for k, t in enumerate(grid):
        Xc = Xs.copy()
        Xc[:, j_] = t
        ice[:, k] = prob(Xc)
    return grid, ice, Xs[:, 3] > 0
grid, ice, vpos = pd_ice(j_pd)
with c1:
    fig, ax = new_figure("Three global rankings (normalised to their maximum)", "", "relative importance", figsize=(7, 3.6))
    norm = gt.clip(lower=0) / gt.clip(lower=0).max()
    xs = np.arange(len(FEATS_M43))
    for k, col in enumerate(norm.columns):
        ax.bar(xs + (k - 1) * 0.27, norm[col], width=0.27, color=PARAM_COLORS[k], label=col)
    ax.set_xticks(xs, FEATS_M43, rotation=20, fontsize=8)
    ax.legend(fontsize=7)
    plt.tight_layout()
    _chart1.pyplot(fig)
    plt.close(fig)
st.caption("How to read this chart: one group per WS parameter; each colour is one global importance measure scaled so "
           "its largest bar is 1. Agreement = trust the ranking. idd (the proxy) and noise stay near 0 because the "
           "model can read vth directly.")
st.markdown(r"**Live equation: partial dependence** at the middle of the grid")
kmid = len(grid) // 2
live_equation(
    symbolic=rf"PD_{{j}}({sym('t', 't', 0)}) = \frac{{1}}{{{sym('n', 'n', 2)}}}\sum_{{i=1}}^{{n}} f\big({sym('t', 't', 0)},\ x_{{i,-j}}\big)",
    substituted=rf"PD_{{\text{{{pd_feat.replace('_', ' ')}}}}}({val(grid[kmid], '.3g', 0)}) = \frac{{1}}{{{val(400, '.0f', 2)}}}\sum_i f(\dots)",
    result=rf"PD = {ice[:, kmid].mean():.4f}\ \ (\text{{P(FT fail)}})",
    title="Average predicted fail probability with the feature forced to t",
)
param_legend([(r"t", "grid value the feature is set to (x position on the chart)", f"{grid[kmid]:.3g}", 0),
              (r"n", "number of test dies averaged", "400", 2)])
fig, ax = new_figure(f"ICE (grey: vos <= 0, orange: vos > 0) and PD (red) for {pd_feat}", pd_feat, "P(FT fail)",
                     figsize=(9, 3.6))
sel = np.arange(min(n_ice, len(ice)))
ax.plot(grid, ice[sel][~vpos[sel]].T, color="grey", lw=0.6, alpha=0.6)
ax.plot(grid, ice[sel][vpos[sel]].T, color=PARAM_COLORS[4], lw=0.6, alpha=0.6)
ax.plot(grid, ice.mean(0), color=PARAM_COLORS[1], lw=3)
ax.axvline(grid[kmid], color=PARAM_COLORS[0], ls=":")
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)
st.caption("How to read this chart: x = forced value of the feature, y = predicted fail probability. Each thin line is "
           "one die, the thick red line their average. For log_ileak, orange lines (vos > 0) rise and grey ones stay "
           "flat: the leakage effect exists only for positive offset, an interaction the PD alone averages away.")
st.markdown("*In test terms: the PD answers 'if every die had this vth, what share would fail FT?'; ICE answers it "
            "die by die.*")
# ---------------------------------------------------------------- part B
st.header("B. Local explanation: exact Shapley values by enumerating all 64 coalitions")
_chart2, _ctl2, _notes2 = demo_block("43_explainability_shap_2")
b1 = b2 = b3 = _ctl2
fail_te = np.where((y == 1) & (te | (lots == "L07")))[0]
die_k = b1.slider("die (k-th FT fail of lots L07, L09, L10)", 0, len(fail_te) - 1, 0,
                  help="Pick one failing die to explain. Its SHAP bars show which WS parameters raised its risk.")
n_bg = b2.slider("background size |B|", 20, 100, 100, step=20,
                 help="How many training-lot dies form the reference 'average die'. 100 is the usual choice: stable "
                      "and fast (and shap's interventional default maximum). Smaller = noisier phi_0.")
feat_b = b3.selectbox("feature whose Shapley sum is shown", FEATS_M43, index=0,
                      help="The live equation below writes out the Shapley formula for this feature.")
i_die = int(fail_te[die_k])
x0 = X[i_die]
B = X[tr][np.random.default_rng(0).choice(tr.sum(), int(n_bg), replace=False)]
masks = all_masks(6)
@st.cache_data(show_spinner=False)
def exact_local(i_, nbg_):
    Bq = X[tr][np.random.default_rng(0).choice(tr.sum(), int(nbg_), replace=False)]
    v_ = values_interventional(f, X[i_], Bq, masks)
    return v_, shapley_from_values(v_, masks)
v0, phi0 = exact_local(i_die, n_bg)
jb = FEATS_M43.index(feat_b)
pos = {tuple(m): i for i, m in enumerate(masks)}
terms = []
for i, m in enumerate(masks):
    if not m[jb]:
        m2 = m.copy()
        m2[jb] = True
        terms.append((int(m.sum()), shapley_weight(int(m.sum()), 6), v0[pos[tuple(m2)]] - v0[i]))
by_size = pd.DataFrame(terms, columns=["s", "w", "d"]).groupby("s").agg(w=("w", "first"), n=("d", "size"), d=("d", "mean"))
live_equation(
    symbolic=(rf"\phi_j = \sum_{{S \not\ni j}} {sym('w', r'\frac{|S|!(M-|S|-1)!}{M!}', 0)}\,"
              rf"\big[{sym('d', r'v(S\cup j) - v(S)', 1)}\big],\qquad \sum_j \phi_j = f(x) - {sym('e', 'E[f]', 2)}"),
    substituted=(r"\phi_{\text{" + feat_b.replace("_", " ") + "}} = " + " + ".join(
        rf"{int(r.n)}\cdot{val(r.w, '.4f', 0)}\cdot{val(r.d, '.3f', 1)}" for r in by_size.itertuples())),
    result=(rf"\phi = {phi0[jb]:.4f};\quad \textstyle\sum\phi = {phi0.sum():.4f} = f(x) - E[f] = "
            rf"{v0[-1]:.4f} - ({v0[0]:.4f})"),
    title=f"Die {i_die} (lot {lots[i_die]}): one term per coalition size s (n coalitions x weight x mean marginal gain)",
)
param_legend([(r"w(s)", "Shapley weight of one coalition of size s (sums to 1 over all coalitions)", "see row 2", 0),
              (r"v(S\cup j) - v(S)", "mean log-odds gain when this feature joins coalitions of size s", "see row 2", 1),
              (r"E[f]", "average log-odds over the background dies (phi_0)", f"{v0[0]:.3f}", 2)])
@st.cache_data(show_spinner=False)
def lib_check(i_, nbg_):
    import importlib.util
    if importlib.util.find_spec("shap") is None:
        return None
    import shap
    Bq = X[tr][np.random.default_rng(0).choice(tr.sum(), int(nbg_), replace=False)]
    return shap.TreeExplainer(model, data=Bq, feature_perturbation="interventional").shap_values(X[i_][None])[0]
ref_phi = lib_check(i_die, n_bg)
if ref_phi is not None:
    diff = float(np.abs(ref_phi - phi0).max())
    st.success(f"From-scratch enumeration vs shap.TreeExplainer (interventional, same background): max difference "
               f"{diff:.1e} log-odds.")
else:
    st.info("`shap` is not installed in this environment; showing exact from-scratch Shapley enumeration.")
fig, ax = new_figure(f"Waterfall of die {i_die}: from E[f] to f(x) in log-odds", "log-odds", "", figsize=(9, 3.4))
order = np.argsort(-np.abs(phi0))
cum = v0[0]
for r_, j in enumerate(order):
    ax.barh(r_, phi0[j], left=cum, color=PARAM_COLORS[1] if phi0[j] > 0 else PARAM_COLORS[0])
    ax.text(cum + phi0[j], r_, f" {phi0[j]:+.2f}", va="center", fontsize=8)
    cum += phi0[j]
ax.set_yticks(range(6), [FEATS_M43[j] for j in order], fontsize=8)
ax.axvline(v0[0], color="grey", ls=":")
ax.axvline(v0[-1], color="k", ls="--")
ax.invert_yaxis()
plt.tight_layout()
_chart2.pyplot(fig)
plt.close(fig)
_notes2.caption("How to read this chart: start at the dotted line (average die, E[f]); each bar adds one parameter's SHAP "
           "value (vermillion raises the fail risk, blue lowers it); the dashed line is this die's log-odds f(x). "
           "The top bar is the die's 'reason code' for failure analysis.")
# ---------------------------------------------------------------- part C
st.header("C. KernelSHAP: Shapley values as a weighted linear regression")
_chart3, _ctl3, _notes3 = demo_block("43_explainability_shap_3")
k1 = k2 = _ctl3
n_coal = k1.slider("number of sampled coalitions", 8, 62, 20, step=2,
                   help="KernelSHAP fits phi by weighted least squares on sampled coalitions. 62 = all middle "
                        "coalitions for M = 6 (exact). For M = 300 WS tests you can only sample: 2M + 2048 is shap's default.")
M_k = k2.slider("number of features M (kernel picture)", 3, 12, 6,
                help="Only changes the kernel-weight picture and formula: the weight is largest for very small and "
                     "very large coalitions, which carry the most information about single features.")
s_mid = M_k // 2
live_equation(
    symbolic=(rf"{sym('pi', r'\pi(s)', 0)} = \frac{{{sym('M', 'M', 2)} - 1}}{{\binom{{M}}{{s}}\,s\,(M - s)}},\qquad "
              r"\min_\phi \sum_z \pi(|z|)\big[v(z) - \phi_0 - \textstyle\sum_j \phi_j z_j\big]^2"),
    substituted=rf"\pi({val(s_mid, '.0f', 1)}) = \frac{{{val(M_k, '.0f', 2)} - 1}}{{{comb(M_k, s_mid)}\cdot{s_mid}\cdot{M_k - s_mid}}}",
    result=rf"\pi({s_mid}) = {kernel_weight(s_mid, M_k):.5f},\quad \pi(1) = {kernel_weight(1, M_k):.5f}",
    title="Shapley kernel (infinite at s = 0 and s = M: those pin phi_0 and efficiency)",
)
param_legend([(r"\pi(s)", "weight of one coalition of size s in the regression", f"{kernel_weight(s_mid, M_k):.4f}", 0),
              (r"s", "coalition size shown in row 2", f"{s_mid}", 1), (r"M", "number of features", f"{M_k}", 2)])
@st.cache_data(show_spinner=False)
def kernel_err(i_, nbg_, n_c):
    v_, ph_ = exact_local(i_, nbg_)
    mid = masks[1:-1]
    rng_ = np.random.default_rng(1)
    errs = []
    for _ in range(20):
        pick = np.sort(rng_.choice(len(mid), int(n_c), replace=False))
        Z = mid[pick]
        w = np.array([kernel_weight(int(z.sum()), 6) for z in Z])
        try:
            errs.append(float(np.abs(kernel_shap_from_values(v_[1:-1][pick], Z, v_[0], v_[-1], w) - ph_).max()))
        except np.linalg.LinAlgError:
            errs.append(np.nan)
    return np.array(errs)
ke = kernel_err(i_die, n_bg, n_coal)
fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
ss = np.arange(1, M_k)
axs[0].bar(ss, [kernel_weight(s, M_k) for s in ss], color=PARAM_COLORS[0])
axs[0].bar([s_mid], [kernel_weight(s_mid, M_k)], color=PARAM_COLORS[1])
axs[0].set_xlabel("coalition size s")
axs[0].set_ylabel(r"$\pi(s)$")
axs[0].set_title(f"Shapley kernel, M = {M_k}")
axs[1].hist(ke[np.isfinite(ke)], bins=12, color=PARAM_COLORS[2])
axs[1].set_xlabel("max |KernelSHAP - exact| (log-odds)")
axs[1].set_title(f"20 random subsets of {n_coal} coalitions")
plt.tight_layout()
_chart3.pyplot(fig)
plt.close(fig)
_notes3.caption("How to read these charts. Left: weight per coalition by size (U-shaped). Right: error of KernelSHAP on the "
           "Part B die for 20 random coalition subsets; at 62 every subset is the full set and the error is ~0.")
st.info(f"Median max error with {n_coal} of 62 coalitions: {np.nanmedian(ke):.2e} log-odds "
        f"({np.isnan(ke).sum()} singular draws).")
# ---------------------------------------------------------------- part D
st.header("D. The correlated proxy: interventional vs observational SHAP, and why SHAP is not causal")
_chart4, _ctl4, _notes4 = demo_block("43_explainability_shap_4")
d1 = d2 = d3 = _ctl4
rho = d1.select_slider("corr(idd, vth) in the data", options=[0.0, 0.5, 0.7, 0.9, 0.95, 0.98], value=0.9,
                       help="How strongly the supply current idd follows vth across dies. idd never affects FT.")
inputs = d2.radio("model inputs", ["both vth and idd", "proxy only (vth not tested)"],
                  help="'proxy only' mimics a WS program where vth was removed to save test time.")
vf = d3.radio("value function", ["interventional", "observational"],
              help="Interventional: unknown features drawn from the background independently (explains the model). "
                   "Observational: unknown features drawn from their conditional distribution given the known ones.")
proxy_only = inputs.startswith("proxy")
@st.cache_data(show_spinner=False)
def proxy_case(rho_, proxy_only_, vf_):
    dfr = get_data(rho_, SEED)
    m_, feats_ = get_model(rho_, SEED, proxy_only_)
    f_ = margin_fn(m_)
    Xr = features_m43(dfr, feats_)
    trr = (dfr["lot_seq"] <= 6).to_numpy()
    ter = (dfr["lot_seq"] >= 9).to_numpy()
    yr = dfr["ft_fail"].to_numpy()
    mk = all_masks(len(feats_))
    idx = np.where((yr == 1) & ter)[0][:30]
    Bq = Xr[trr][np.random.default_rng(0).choice(trr.sum(), 64, replace=False)]
    mu_, C_ = Xr[trr].mean(0), np.cov(Xr[trr], rowvar=False)
    if vf_ == "interventional":
        PH = np.array([shapley_from_values(values_interventional(f_, Xr[i], Bq, mk), mk) for i in idx])
    else:
        PH = np.array([shapley_from_values(values_conditional_gauss(f_, Xr[i], mu_, C_, mk, 150, 0), mk) for i in idx])
    jd = feats_.index("idd_ws_ua")
    Xd = Xr[ter].copy()
    Xd[:, jd] -= 40.0
    mch = float(m_.predict_proba(Xd)[:, 1].mean() - m_.predict_proba(Xr[ter])[:, 1].mean())
    dte = dfr[ter]
    b0 = dfr.attrs["b0"]
    sg = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
    vch = float(sg(true_logit_m43(dte.vth_ws_mv - 12, dte.log_ileak, dte.vos_ws_uv, dte.rdson_ws_mohm, b0)).mean()
                - sg(true_logit_m43(dte.vth_ws_mv, dte.log_ileak, dte.vos_ws_uv, dte.rdson_ws_mohm, b0)).mean())
    return feats_, np.abs(PH).mean(0), mch, vch
feats_d, mabs, model_ch, vth_ch = proxy_case(rho, proxy_only, vf)
share = mabs[feats_d.index("idd_ws_ua")] / mabs.sum()
fig, ax = new_figure(f"Mean |SHAP| over 30 FT fails of the test lots ({vf}, {inputs})", "", "mean |SHAP| (log-odds)",
                     figsize=(9, 3.4))
ax.bar(feats_d, mabs, color=[PARAM_COLORS[1] if c == "idd_ws_ua" else PARAM_COLORS[0] for c in feats_d])
ax.tick_params(axis="x", labelsize=8)
plt.tight_layout()
_chart4.pyplot(fig)
plt.close(fig)
_notes4.caption("How to read this chart: bar height = average size of each WS parameter's SHAP value on failing dies; the "
           "vermillion bar is the proxy idd, which has no physical effect on FT.")
c_a, c_b = st.columns(2)
c_a.metric("share of SHAP credit given to the proxy idd", f"{share:.0%}")
c_b.metric("lower idd by 1 sd: model's predicted fail-rate change", f"{model_ch:+.2%}", delta="truth: +0.00 %",
           delta_color="off")
if proxy_only:
    st.error(f"SHAP crowns idd because the model must use it as a stand-in for vth. Acting on it (lowering idd) would "
             f"change nothing in reality; lowering the real cause vth by 1 sd would cut the fail rate by {-vth_ch:.2%}.")
elif vf == "observational":
    st.warning("Observational SHAP gives idd credit because knowing idd reveals vth, even though the model barely uses "
               "idd. This answers 'what does the measurement tell me', not 'what should I change'.")
else:
    st.success("With vth measured, interventional SHAP puts the credit on vth: it explains what the model uses. Still "
               "not causal: it would equally credit a proxy if the model relied on one.")
# ---------------------------------------------------------------- part E
st.header("E. Explain the screen: per-die reason codes and per-lot drivers")
_chart5, _ctl5, _notes5 = demo_block("43_explainability_shap_5")
e1 = e2 = _ctl5
lot_sel = e1.selectbox("lot", sorted(set(lots)), index=6, help="L07 is the vth excursion lot.")
cost_ratio = e2.slider("cost of one escape / cost of one overkill", 5, 50, 20, step=5,
                       help="An FT escape (a bad die shipped) costs this many scrapped good dies. 20 is the course "
                            "default (m17, m19, m40).")
pv = prob(X[va])
ths = np.unique(np.quantile(pv, np.linspace(0.5, 0.999, 400)))
costs = np.array([cost_ratio * ((pv < t) & (y[va] == 1)).sum() + ((pv >= t) & (y[va] == 0)).sum() for t in ths])
thr = float(ths[costs.argmin()])
pt = prob(X[te])
rej = pt >= thr
yt = y[te]
esc = int((~rej & (yt == 1)).sum())
ovk = int((rej & (yt == 0)).sum())
cap = (rej & (yt == 1)).sum() / max(yt.sum(), 1)
live_equation(
    symbolic=rf"\text{{cost}} = {sym('c', 'c', 1)}\times{sym('E', r'\text{escapes}', 0)} + {sym('O', r'\text{overkill}', 2)}",
    substituted=rf"\text{{cost}} = {val(cost_ratio, '.0f', 1)}\times{val(esc, '.0f', 0)} + {val(ovk, '.0f', 2)}",
    result=rf"\text{{cost}} = {cost_ratio * esc + ovk}\ \ (\text{{no screen: }}{cost_ratio * int(yt.sum())}),\ \ "
           rf"\text{{capture}} = {cap:.1%},\ \ t = {thr:.4f}".replace("%", r"\%"),
    title="Screen on the test lots L09-L10, threshold t chosen on L07-L08",
)
param_legend([(r"c", "cost of one escape in units of one overkilled die", f"{cost_ratio}", 1),
              (r"\text{escapes}", "FT fails the screen let through", f"{esc}", 0),
              (r"\text{overkill}", "good dies the screen rejects", f"{ovk}", 2)])
reason = pd.Series(np.array(FEATS_M43)[SH[te][rej].argmax(1)]).value_counts()
lot_tab = pd.DataFrame(SH, columns=FEATS_M43).groupby(lots).mean()
fig, axs = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1, 2]})
axs[0].barh(reason.index, reason.values, color=PARAM_COLORS[1])
axs[0].set_title(f"reason codes of the {int(rej.sum())} rejected test dies")
axs[0].tick_params(axis="y", labelsize=8)
bp = np.zeros(len(lot_tab))
bn = np.zeros(len(lot_tab))
for j, c in enumerate(FEATS_M43):
    vv = lot_tab[c].to_numpy()
    axs[1].bar(lot_tab.index, np.clip(vv, 0, None), bottom=bp, color=PARAM_COLORS[j], label=c)
    axs[1].bar(lot_tab.index, np.clip(vv, None, 0), bottom=bn, color=PARAM_COLORS[j])
    bp += np.clip(vv, 0, None)
    bn += np.clip(vv, None, 0)
axs[1].axvspan(list(lot_tab.index).index(lot_sel) - 0.45, list(lot_tab.index).index(lot_sel) + 0.45, color="k", alpha=0.08)
axs[1].axhline(0, color="k", lw=0.8)
axs[1].legend(fontsize=7, ncol=3)
axs[1].set_title("per-lot mean SHAP (log-odds)")
plt.tight_layout()
_chart5.pyplot(fig)
plt.close(fig)
_notes5.caption("How to read these charts. Left: for each rejected die, the WS parameter with the largest positive SHAP "
           "value. Right: one stacked bar per lot; segments above 0 push the lot's risk up, below 0 down; their sum is "
           "the lot's mean log-odds minus the training average. The shaded lot is the one selected.")
row = lot_tab.loc[lot_sel]
st.info(f"Lot {lot_sel}: FT fail rate {df.loc[lots == lot_sel, 'ft_fail'].mean():.1%}; largest upward driver "
        f"**{row.idxmax()}** ({row.max():+.2f} log-odds), mean SHAP sum {row.sum():+.2f}.")
st.markdown("*In test terms: the reason code tells the FA engineer which WS reading to pull first for each killed die; "
            "the per-lot bar tells the product engineer which process parameter moved in an excursion lot.*")
# ---------------------------------------------------------------- trace
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m43 Explainability (SHAP)", [
        {"concept": r"Shapley value $\phi_j$ with the 4 axioms (efficiency, symmetry, dummy, additivity)",
         "formula": r"\phi_j=\sum_{S\not\ni j}\frac{|S|!(M-|S|-1)!}{M!}[v(S\cup j)-v(S)]",
         "ds_role": "Local, additive model explanation",
         "ds_detail": "Splits each prediction into per-feature pieces that sum to f(x) - E[f]; mean |phi| gives a "
                      "global ranking; TreeSHAP makes it exact and fast for tree ensembles (m15-m17).",
         "elec": "Reason code per rejected die",
         "elec_detail": "Data: WS parametrics of each die, WS -> FT model. Decision: which WS reading FA checks first "
                        "for a killed die. Pitfall: explain in log-odds against a stated background."},
        {"concept": r"Per-group mean SHAP (efficiency on averages)",
         "formula": r"\bar\phi_{j,\text{lot}}:\ \sum_j\bar\phi_j=\overline{f}_{\text{lot}}-E[f]",
         "ds_role": "Segment / cohort explanation",
         "ds_detail": "Decomposes why a subgroup's average score differs from the reference.",
         "elec": "Explain an excursion lot",
         "elec_detail": "Data: all dies of the lot. Decision: which process parameter moved (vth implant vs leakage). "
                        "Pitfall: a lot-identifying feature (chuck temperature) can soak up credit."},
        {"concept": r"Interventional vs observational value function",
         "formula": r"E_{X_{\bar S}}[f(x_S,X_{\bar S})]\ \text{vs}\ E[f(X)\mid X_S=x_S]",
         "ds_role": "Choosing what an explanation means",
         "ds_detail": "Interventional explains the model; observational explains what features reveal; correlated "
                      "features split credit; neither is causal.",
         "elec": "Correlated WS parameters and proxies",
         "elec_detail": "Data: correlated tests (vth and idd, twin probes). Decision: group them before ranking, "
                        "confirm a cause with a split lot. Pitfall: acting on a proxy changes nothing."},
    ])
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(
        "- **Credit scoring**: adverse-action reason codes required by regulation are often SHAP-based.\n"
        "- **Medicine**: per-patient risk explanations of a clinical model (with the same proxy caveat: a symptom is "
        "not a cause).\n"
        "- **Predictive maintenance**: which sensor drove an anomaly score on a machine.\n"
        "- **Marketing**: attribution of conversions across channels (the original Shapley game setting).")
st.subheader("Key takeaways")
st.markdown(
    "- Global (rank over all dies) and local (one die) explanations answer different questions; SHAP gives both.\n"
    r"- Shapley values are the unique split satisfying efficiency, symmetry, dummy and additivity; exact cost $2^M$." "\n"
    r"- KernelSHAP = weighted least squares with $\pi(s) = (M-1)/[\binom{M}{s}s(M-s)]$; TreeSHAP is polynomial." "\n"
    "- Correlated WS parameters split credit; a proxy can take all the credit of its cause. SHAP is not causal.\n"
    "- Per-lot mean SHAP decomposes an excursion lot's extra risk; always state the background and use log-odds.")
st.markdown("**Key formula**")
st.latex(r"\phi_j = \sum_{S \subseteq F\setminus\{j\}} \frac{|S|!\,(M-|S|-1)!}{M!}\big[v(S\cup\{j\}) - v(S)\big],\qquad "
         r"\sum_{j=1}^{M}\phi_j = f(x) - E[f(X)]")
st.markdown(
    r"- $F$: the $M$ WS parameters; $S$: a coalition of known parameters; $v(S)$: expected model log-odds when only "
    r"$x_S$ is known (interventional: other features from the background; observational: from their conditional)." "\n"
    r"- $\phi_j$: SHAP value of parameter $j$ for this die; $E[f(X)]$: average log-odds over the background.")
st.markdown("**Go deeper:** `modules/b6_trustworthy/m43_explainability_shap/lesson.ipynb`")
module_nav("m43_explainability_shap")
