"""m25 anomaly detection: method selector, contamination / n_estimators / n_neighbors sliders, wafer score heatmap with a probe die's live score, comparison vs injected outliers."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from sklearn.covariance import EmpiricalCovariance, MinCovDet
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.data import ws_anomaly_wafer  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import assignment_panel, demo_block, module_nav  # noqa: E402
use_style()
TYPES = ["tail", "corr", "local"]
TYPE_MARK = {"tail": "^", "corr": "s", "local": "o"}
METHODS = ["Robust z (PAT)", "Mahalanobis (MCD)", "Isolation forest", "LOF", "One-class SVM", "NNR (spatial)"]
st.title("m25 Anomaly detection explorer")
assignment_panel("m25_anomaly_detection")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "**Anomaly detection** gives every die a score that says *how unlike the rest of its wafer it is*, "
        "**without any labels**. The bulk of the dies defines 'normal'; the few far from it are suspects, even if they "
        "pass every spec limit. That is the idea behind **Part Average Testing (PAT)** and its relatives: a die far "
        "from its own population is more likely to fail later (FT, burn-in, or at the customer). Six scores are "
        r"compared: the robust z-score $(x - \tilde x)/(1.4826\,\mathrm{MAD})$ behind PAT, the Mahalanobis distance "
        r"$d^2 = (x-\mu)^\top\Sigma^{-1}(x-\mu)$, the isolation forest $s = 2^{-E[h(x)]/c(\psi)}$, the local outlier "
        "factor (LOF), the one-class SVM (m14) and a spatial nearest-neighbour residual (NNR).\n\n"
        "**Analogy:** the odd one out in a class photo. A child twice as tall (a *tail* outlier), a child of normal "
        "height and weight but very heavy *for that height* (a *correlation* outlier), a child of normal height "
        "standing in the row of the youngest (a *local* outlier). Each method sees some kinds, none sees all.\n\n"
        "**The data here.** `ws_anomaly_wafer`: one wafer, about 960 WS-passing dies with 4 tests (vref, iq, "
        "log10 leakage, vos), a radial wafer signature, a scratch of hard fails, and 24 injected outliers: 8 *tail*, "
        "8 *corr* (vref and iq each normal but their correlation broken) and 8 *local* (normal for the wafer, "
        "abnormal for the neighbours). The page knows which they are, so it can grade each method; in production you "
        "would not.")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        "1. Start with **Robust z (PAT)** -> the wafer heatmap lights up the tail outliers only, and the comparison "
        "table shows a capture of 0 for corr and local -> PAT looks at one test at a time.\n"
        "2. Switch to **Mahalanobis (MCD)** -> the corr outliers (squares) light up too -> it scores all tests at once "
        "with their correlation. Move the probe to a square to see its $d^2$ computed live.\n"
        "3. Switch to **NNR (spatial)** -> only the local outliers (circles) light up -> they are normal in test space "
        "but differ from their wafer neighbours.\n"
        "4. **Isolation forest**: move n_estimators from 10 to 300 -> the score map becomes less noisy (average of more "
        "random trees) but the ranking quality barely changes.\n"
        "5. **LOF**: move n_neighbors from 5 to 60 -> small k gives noisy scores; large k compares each die with a "
        "wider neighbourhood.\n"
        "6. Move **contamination** -> only the number of flagged dies changes, never the scores: it is the threshold, "
        "i.e. your overkill budget. Watch overkill and escapes trade in the table and in the cost curve.\n"
        "7. Move the **probe die** slider -> the live equation evaluates the current method for that die.")
_chart1, _ctl1, _notes1 = demo_block("25_anomaly_detection_1")
c1 = c2 = c3 = _ctl1
method = c1.selectbox("method", METHODS, index=1,
                      help="Which anomaly score to show on the wafer map and evaluate live for the probe die. The "
                           "comparison table below always shows all methods.")
contamination = c1.slider("contamination (share of dies flagged)", 0.005, 0.10, 0.025, step=0.005, format="%.3f",
                          help="The share of WS-passing dies the screen flags: the dies with the highest scores. It is "
                               "only the threshold, it does not change any score. Set it from your overkill budget; "
                               "the true share of injected outliers here is about 0.025. Also used as nu for the "
                               "one-class SVM.")
n_est = c2.slider("n_estimators (isolation trees)", 10, 300, 100, step=10,
                  help="Number of random isolation trees averaged in the isolation forest. More trees = a less random "
                       "score; 100-300 is enough. Only used by the isolation forest.")
k_nb = c2.slider("n_neighbors k (LOF)", 5, 60, 20, step=1,
                 help="Neighbourhood size for LOF: each die's density is compared with that of its k nearest "
                      "neighbours (in standardised test space). Small = noisy; large = local outliers merge into the "
                      "bulk. k must exceed the size of a clump of similar outliers. 20 is a good default.")
seed = c3.slider("wafer seed", 0, 9, 0, help="A different random wafer (different lot) with the same kinds of outliers.")
c_esc = c3.slider("cost of one escape (x cost of one overkill)", 1, 100, 20,
                  help="How much worse it is to ship a latent-defect die (a possible customer return) than to scrap a "
                       "good die. Used for the cost curve: cost = c_esc x escapes + overkill.")
@st.cache_data(show_spinner=False)
def load(seed_: int):
    wf = ws_anomaly_wafer(seed=seed_)
    full = wf.copy()
    wf = wf[wf["ws_fail"] == 0].reset_index(drop=True)
    return full, wf
def robust_z(X):
    med = np.median(X, axis=0)
    return (X - med) / (1.4826 * np.median(np.abs(X - med), axis=0))
def c_n(n):
    n = float(n)
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * (np.log(n - 1.0) + np.euler_gamma) - 2.0 * (n - 1.0) / n
@st.cache_data(show_spinner=False)
def neighbours(seed_: int, radius: int = 2):
    _, wf = load(seed_)
    pos = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(wf["x"], wf["y"]))}
    return [[pos[(a + dx, b + dy)] for dx in range(-radius, radius + 1) for dy in range(-radius, radius + 1)
             if (dx or dy) and (a + dx, b + dy) in pos] for a, b in zip(wf["x"], wf["y"])]
@st.cache_data(show_spinner=False)
def static_scores(seed_: int):
    _, wf = load(seed_)
    T = wf.attrs["tests"]
    Xr = wf[T].to_numpy()
    Xs = StandardScaler().fit_transform(Xr)
    zr = robust_z(Xr)
    mcd = MinCovDet(random_state=0).fit(Xr)
    d2 = mcd.mahalanobis(Xr)
    nb = neighbours(seed_)
    v = wf["vref_mv"].to_numpy()
    res = np.array([v[i] - np.median(v[nb[i]]) for i in range(len(v))])
    zn = robust_z(res[:, None])[:, 0]
    return Xr, Xs, zr, mcd.location_, mcd.covariance_, d2, res, zn
@st.cache_data(show_spinner=False)
def iforest(seed_: int, n_estimators: int):
    _, Xs, *_ = static_scores(seed_)
    iso = IsolationForest(n_estimators=n_estimators, random_state=0).fit(Xs)
    Eh = np.zeros(len(Xs))
    for est, f in zip(iso.estimators_, iso.estimators_features_):
        Xf = Xs[:, f]
        leaf = est.apply(Xf)
        depth = np.asarray(est.decision_path(Xf).sum(1)).ravel() - 1
        Eh += depth + np.array([c_n(m) for m in est.tree_.n_node_samples[leaf]])
    Eh /= n_estimators
    return -iso.score_samples(Xs), Eh, int(iso.max_samples_)
@st.cache_data(show_spinner=False)
def lof_scores(seed_: int, k: int):
    _, Xs, *_ = static_scores(seed_)
    m = LocalOutlierFactor(n_neighbors=k).fit(Xs)
    from sklearn.neighbors import NearestNeighbors
    dist, idx = NearestNeighbors(n_neighbors=k + 1).fit(Xs).kneighbors(Xs)
    dist, idx = dist[:, 1:], idx[:, 1:]
    reach = np.maximum(dist[:, -1][idx], dist)
    lrd = 1.0 / reach.mean(1)
    return -m.negative_outlier_factor_, lrd, idx, dist[:, -1]
@st.cache_data(show_spinner=False)
def ocsvm(seed_: int, nu: float):
    _, Xs, *_ = static_scores(seed_)
    m = OneClassSVM(nu=nu, gamma="scale").fit(Xs)
    return -m.decision_function(Xs), float(m.intercept_[0]), int(len(m.support_))
full, wf = load(int(seed))
T = wf.attrs["tests"]
y = wf["is_outlier"].to_numpy()
typ = wf["outlier_type"].to_numpy()
Xr, Xs, zr, mu, S, d2, res, zn = static_scores(int(seed))
s_iso, Eh, psi = iforest(int(seed), int(n_est))
lof, lrd, lof_idx, kdist = lof_scores(int(seed), int(k_nb))
s_oc, rho_oc, n_sv = ocsvm(int(seed), float(contamination))
SCORES = {"Robust z (PAT)": np.abs(zr).max(1), "Mahalanobis (MCD)": d2, "Isolation forest": s_iso, "LOF": lof,
          "One-class SVM": s_oc, "NNR (spatial)": np.abs(zn)}
n_flag = max(1, int(round(contamination * len(y))))
def flags_of(s):
    f = np.zeros(len(s), bool)
    f[np.argsort(-s)[:n_flag]] = True
    return f
score = SCORES[method]
flag = flags_of(score)
thr = float(np.sort(score)[::-1][n_flag - 1])
cap = flag[y == 1].mean()
ovk = int((flag & (y == 0)).sum())
esc = int((~flag & (y == 1)).sum())
m1, m2, m3, m4 = st.columns(4)
m1.metric("flagged dies", f"{n_flag} of {len(y)}")
m2.metric("capture of injected outliers", f"{cap:.2f}")
m3.metric("overkill (normal dies flagged)", f"{ovk}")
m4.metric("escapes (outliers kept)", f"{esc}")
with st.expander("What do these numbers mean?", expanded=False):
    st.markdown(
        f"- **flagged**: the {n_flag} WS-passing dies with the highest {method} score (= contamination x dies).\n"
        f"- **capture**: share of the {int(y.sum())} injected outliers among the flagged dies (recall).\n"
        "- **overkill**: normal dies flagged, i.e. good dies you would scrap.\n"
        "- **escapes**: injected outliers not flagged, i.e. latent-defect dies you would ship.")
caught = {t: int(flag[typ == t].sum()) for t in TYPES}
missed = [t for t in TYPES if caught[t] == 0]
if missed:
    st.warning(f"{method} catches none of the '{', '.join(missed)}' outliers at this threshold "
               f"(caught: {caught}). That kind of anomaly is invisible to this score: combine it with another method.")
else:
    st.success(f"{method} catches at least one outlier of every kind at this threshold: {caught}.")
if contamination < y.mean() * 0.8:
    st.info(f"Contamination {contamination:.3f} is below the true outlier share {y.mean():.3f}: some escapes are "
            "unavoidable even for a perfect score.")
# ---------------------------------------------------------------- probe die
default_probe = int(np.flatnonzero(typ == "corr")[0])
probe = _ctl1.slider("probe die (index among WS-passing dies)", 0, len(y) - 1, default_probe,
                  help="The die whose score is computed step by step in the live equation below and marked with a gold "
                       "star on the wafer map. The default is a 'corr' outlier.")
i = int(probe)
st.markdown(f"**Live equation: the {method} score of die {i}** (x = {int(wf['x'][i])}, y = {int(wf['y'][i])}, "
            f"injected type: **{typ[i]}**)")
if method == "Robust z (PAT)":
    j = int(np.argmax(np.abs(zr[i])))
    med = float(np.median(Xr[:, j]))
    mad = float(np.median(np.abs(Xr[:, j] - med)))
    live_equation(
        rf"z^{{\mathrm{{rob}}}} = \frac{{{sym('x', 'x', 0)} - {sym('m', r'\tilde x', 1)}}}{{1.4826\cdot{sym('M', r'\mathrm{MAD}', 2)}}}",
        rf"z^{{\mathrm{{rob}}}} = \frac{{{val(Xr[i, j], '.3f', 0)} - {val(med, '.3f', 1)}}}{{1.4826\cdot{val(mad, '.4f', 2)}}}",
        result=rf"z^{{\mathrm{{rob}}}} = {zr[i, j]:.2f}\ \Rightarrow\ \text{{{'outside' if abs(zr[i, j]) > 6 else 'inside'} PAT }}(\pm 6)",
        title=f"largest |robust z| of the die: test {T[j]}")
    param_legend([("x", f"reading of die {i} on {T[j]}", f"{Xr[i, j]:.3f}", 0),
                  (r"\tilde x", "wafer median of the test", f"{med:.3f}", 1),
                  (r"\mathrm{MAD}", "median absolute deviation (1.4826 MAD = robust sigma)", f"{mad:.4f}", 2)])
elif method == "Mahalanobis (MCD)":
    lam, V = np.linalg.eigh(S)
    u = (Xr[i] - mu) @ V
    terms = u ** 2 / lam
    pval = float(stats.chi2.sf(d2[i], len(T)))
    live_equation(
        rf"d^2 = (x-\mu)^\top\Sigma^{{-1}}(x-\mu) = \sum_k \frac{{{sym('u', 'u_k', 0)}^2}}{{{sym('l', r'\lambda_k', 1)}}}",
        r"d^2 = " + " + ".join(rf"\frac{{{val(u[k], '.3f', 0)}^2}}{{{val(lam[k], '.4f', 1)}}}" for k in range(len(T))),
        result=rf"d^2 = {d2[i]:.2f},\qquad P(\chi^2_{{{len(T)}}} > d^2) = {val(pval, '.2e', 2)}",
        title="robust (MCD) Mahalanobis distance, written on the principal axes of the covariance")
    param_legend([("u_k", "die's offset from the robust centre along principal axis k", ", ".join(f"{v_:.2f}" for v_ in u), 0),
                  (r"\lambda_k", "variance of the wafer along axis k (small = a narrow direction, e.g. across the vref-iq ellipse)",
                   ", ".join(f"{v_:.3f}" for v_ in lam), 1),
                  ("p", "chance a normal die is this far (chi-square law); 0.001 = the usual cut", f"{pval:.2e}", 2)])
    st.info(f"The largest term is on axis {int(np.argmax(terms)) + 1} with variance {lam[int(np.argmax(terms))]:.3f}: "
            + ("a narrow axis, so the die breaks the correlation between tests." if np.argmax(terms) == 0 else
               "a wide axis, so the die is simply far out along the main spread."))
elif method == "Isolation forest":
    cpsi = c_n(psi)
    live_equation(
        rf"s = 2^{{-{sym('E', 'E[h(x)]', 0)}/{sym('c', r'c(\psi)', 1)}}},\qquad c(\psi) = 2\left(\ln(\psi-1)+\gamma\right) - \frac{{2(\psi-1)}}{{\psi}}",
        rf"s = 2^{{-{val(Eh[i], '.3f', 0)}/{val(cpsi, '.3f', 1)}}},\qquad c({psi}) = 2(\ln {psi - 1} + 0.5772) - \frac{{2\cdot{psi - 1}}}{{{psi}}}",
        result=rf"s = {s_iso[i]:.4f}\quad(0.5 = \text{{average die}},\ \to 1 = \text{{isolated at once}})",
        title=f"isolation forest with {n_est} trees, psi = {psi} dies per tree")
    param_legend([("E[h(x)]", "average number of random splits needed to isolate the die", f"{Eh[i]:.3f}", 0),
                  (r"c(\psi)", "average path length of a random tree on psi dies (the normaliser)", f"{cpsi:.3f}", 1)])
elif method == "LOF":
    nb = lof_idx[i]
    live_equation(
        rf"\mathrm{{LOF}}_k(a) = \frac{{1}}{{k}}\sum_{{b\in N_k(a)}}\frac{{{sym('lb', r'\mathrm{lrd}(b)', 0)}}}{{{sym('la', r'\mathrm{lrd}(a)', 1)}}},"
        rf"\quad \mathrm{{lrd}}(a) = \Big(\tfrac1k\sum_b \max\{{{sym('kd', r'k\text{-dist}(b)', 2)}, d(a,b)\}}\Big)^{{-1}}",
        rf"\mathrm{{LOF}} = \frac{{\overline{{\mathrm{{lrd}}(b)}} = {val(lrd[nb].mean(), '.3f', 0)}}}{{{val(lrd[i], '.3f', 1)}}},"
        rf"\quad k\text{{-dist(a)}} = {val(kdist[i], '.3f', 2)}",
        result=rf"\mathrm{{LOF}} = {lof[i]:.3f}\quad(\approx 1\ \text{{as dense as its neighbours}},\ \gg 1\ \text{{sparser}})",
        title=f"local outlier factor with k = {k_nb}")
    param_legend([(r"\mathrm{lrd}(b)", "mean local reachability density of the die's k neighbours", f"{lrd[nb].mean():.3f}", 0),
                  (r"\mathrm{lrd}(a)", "local reachability density of the probe die", f"{lrd[i]:.3f}", 1),
                  (r"k\text{-dist}", "distance from the probe to its k-th neighbour (standardised units)", f"{kdist[i]:.3f}", 2)])
elif method == "One-class SVM":
    fval = -s_oc[i]
    live_equation(
        rf"f(x) = \sum_i \alpha_i K(x_i, x) - {sym('r', r'\rho', 0)},\qquad \text{{flag if }} f(x) < 0",
        rf"f(x) = {val(fval + rho_oc, '.4f', 1)} - {val(rho_oc, '.4f', 0)}",
        result=rf"f(x) = {fval:.4f}\ \Rightarrow\ \text{{{'outside' if fval < 0 else 'inside'} the learned boundary}}",
        title=rf"one-class SVM, RBF kernel, nu = {contamination:.3f}, {n_sv} support vectors")
    param_legend([(r"\rho", "offset of the boundary (the intercept)", f"{rho_oc:.4f}", 0),
                  (r"\sum\alpha_i K", "kernel similarity of the die to the support vectors", f"{fval + rho_oc:.4f}", 1)])
else:
    nbi = neighbours(int(seed))[i]
    medn = float(np.median(wf["vref_mv"].to_numpy()[nbi]))
    mres = float(np.median(res))
    madr = float(np.median(np.abs(res - mres)))
    live_equation(
        rf"r = {sym('x', 'x_{vref}', 0)} - {sym('m', r'\mathrm{median}(\text{neighbours})', 1)},\qquad z = \frac{{r - \tilde r}}{{1.4826\,{sym('M', r'\mathrm{MAD}_r', 2)}}}",
        rf"r = {val(wf['vref_mv'][i], '.3f', 0)} - {val(medn, '.3f', 1)} = {val(res[i], '.3f')},\qquad z = \frac{{{val(res[i], '.3f')} - {val(mres, '.3f')}}}{{1.4826\cdot{val(madr, '.4f', 2)}}}",
        result=rf"z = {zn[i]:.2f}\quad({len(nbi)}\ \text{{neighbours within}}\ \pm 2\ \text{{dies}})",
        title="nearest-neighbour residual (NNR) of vref on the wafer map")
    param_legend([("x_{vref}", f"vref of die {i} (mV)", f"{wf['vref_mv'][i]:.3f}", 0),
                  (r"\mathrm{median}", "median vref of its wafer neighbours: the local 'expected' value", f"{medn:.3f}", 1),
                  (r"\mathrm{MAD}_r", "spread of the residuals over the wafer", f"{madr:.4f}", 2)])
rank = int((score > score[i]).sum()) + 1
st.info(f"Die {i} ranks {rank} of {len(y)} on {method}; the threshold for the top {n_flag} is {thr:.3g}, so it is "
        + ("**flagged**." if flag[i] else "**not flagged**."))
# ---------------------------------------------------------------- heatmap + ranked scores
st.markdown("*In test terms: each square is one WS-passing die at its wafer position, coloured by how anomalous the "
            "selected method finds it (bright = more anomalous); black squares are hard WS fails (already rejected), red "
            "outlines are the dies the screen flags, the markers show the injected outliers, and the gold star is the "
            "probe die.*")
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
ax = axes[0]
hf = full[full["ws_fail"] == 1]
ax.scatter(hf["x"], hf["y"], color="black", s=22, marker="s")
rk = stats.rankdata(score) / len(score)
sc = ax.scatter(wf["x"], wf["y"], c=rk, cmap="magma", s=22, marker="s", vmin=0, vmax=1)
plt.colorbar(sc, ax=ax, label=f"score percentile ({method})")
ax.scatter(wf["x"][flag], wf["y"][flag], facecolors="none", edgecolors="red", s=60, marker="s", lw=1.4, label="flagged")
for t in TYPES:
    m = typ == t
    ax.scatter(wf["x"][m], wf["y"][m], marker=TYPE_MARK[t], facecolors="none", edgecolors=PARAM_COLORS[5], s=110, lw=1.4,
               label=f"injected {t}")
ax.scatter(wf["x"][i], wf["y"][i], marker="*", s=300, color=PARAM_COLORS[6], edgecolors="k", zorder=5)
ax.set(title=f"wafer heatmap: {method}", aspect="equal", xticks=[], yticks=[])
ax.legend(fontsize=7, loc="lower left")
ax = axes[1]
ordr = np.argsort(-score)
top_n = min(80, len(score))
cols = [PARAM_COLORS[{"tail": 1, "corr": 0, "local": 2}[typ[j]]] if y[j] else "lightgrey" for j in ordr[:top_n]]
ax.bar(np.arange(top_n), score[ordr[:top_n]], color=cols)
ax.axhline(thr, ls="--", color="red", label=f"threshold (top {n_flag})")
for t, c_ in [("tail", 1), ("corr", 0), ("local", 2)]:
    ax.bar([0], [0], color=PARAM_COLORS[c_], label=t)
ax.set(title="the 80 highest scores, ranked", xlabel="rank", ylabel=f"{method} score")
ax.legend(fontsize=8)
plt.tight_layout()
_chart1.pyplot(fig)
plt.close(fig)
_notes1.caption("How to read these charts. **Left**: the wafer map. Colour = percentile of the score (so all methods share "
           "one scale): bright yellow = the most anomalous dies. Red square outlines = flagged at the current "
           "contamination. Sky-blue markers = injected outliers (triangle tail, square corr, circle local). Good: every "
           "sky-blue marker sits on a bright, red-outlined die. Bad: bright dies with no marker (overkill) or markers on "
           "dark dies (escapes). A bright ring at the edge means the method is reading the radial wafer signature as "
           "anomaly. **Right**: the 80 highest scores in decreasing order, coloured by injected type (grey = normal die). "
           "Bars above the red line are flagged; coloured bars below it are escapes.")
# ---------------------------------------------------------------- comparison table
st.subheader("All methods vs the injected outliers (same threshold: top contamination share)")
rows = []
for name, s_ in SCORES.items():
    f_ = flags_of(s_)
    rows.append({"method": name, "precision@24": float(y[np.argsort(-s_)[:24]].mean()),
                 "PR-AUC": average_precision_score(y, s_),
                 **{f"caught {t} (of {int((typ == t).sum())})": int(f_[typ == t].sum()) for t in TYPES},
                 "overkill": int((f_ & (y == 0)).sum()), "escapes": int((~f_ & (y == 1)).sum())})
union = np.zeros(len(y), bool)
for name in ["Robust z (PAT)", "Mahalanobis (MCD)", "NNR (spatial)"]:
    union |= flags_of(SCORES[name])
rows.append({"method": "PAT or Mahalanobis or NNR", "precision@24": np.nan, "PR-AUC": np.nan,
             **{f"caught {t} (of {int((typ == t).sum())})": int(union[typ == t].sum()) for t in TYPES},
             "overkill": int((union & (y == 0)).sum()), "escapes": int((~union & (y == 1)).sum())})
tab = pd.DataFrame(rows)
st.dataframe(tab.round(3), hide_index=True, width="stretch")
st.caption(f"How to read this table: precision@24 = share of injected outliers among the 24 highest scores (24 = the "
           f"number injected); PR-AUC = average precision of the ranking, whose random baseline is the outlier share "
           f"{y.mean():.3f}, not 0.5. The 'caught' columns, overkill and escapes use the current threshold (top {n_flag} "
           "dies per method). The last row flags a die if any of the three rules flags it: more capture, at the sum of "
           "their overkill.")
best = tab.iloc[:-1].sort_values("PR-AUC", ascending=False).iloc[0]
st.info(f"Best single ranking here: {best['method']} (PR-AUC {best['PR-AUC']:.3f}). No single method catches all three "
        f"kinds; the combined rule catches {int(union[y == 1].sum())} of {int(y.sum())} with {int((union & (y == 0)).sum())} overkill.")
# ---------------------------------------------------------------- threshold trade-off
st.subheader("Choosing the threshold: overkill vs escapes")
th = np.unique(score)
th = th[np.linspace(0, len(th) - 1, min(400, len(th))).astype(int)]
esc_c = np.array([int(((score < t) & (y == 1)).sum()) for t in th])
ovk_c = np.array([int(((score >= t) & (y == 0)).sum()) for t in th])
cost = c_esc * esc_c + ovk_c
b = int(np.argmin(cost))
live_equation(
    rf"\text{{cost}}(t) = {sym('c', 'c_{esc}', 1)}\cdot{sym('e', r'\text{escapes}(t)', 0)} + {sym('o', r'\text{overkill}(t)', 2)}",
    rf"\text{{cost}}({th[b]:.3g}) = {val(c_esc, '.0f', 1)}\cdot{val(esc_c[b], '.0f', 0)} + {val(ovk_c[b], '.0f', 2)}",
    result=rf"\text{{minimum cost}} = {cost[b]}\ \text{{at}}\ t^* = {th[b]:.3g}\ \ (\text{{current threshold}}\ {thr:.3g}:\ "
           rf"{c_esc * esc + ovk})",
    title=f"cost-optimal threshold for {method}")
fig2, ax2 = plt.subplots(figsize=(8, 3.4))
ax2.plot(th, esc_c, color=PARAM_COLORS[0], label="escapes (outliers kept)")
ax2.plot(th, ovk_c, color=PARAM_COLORS[2], label="overkill (normal dies flagged)")
ax2.plot(th, cost / max(c_esc, 1), color=PARAM_COLORS[1], ls=":", label=f"cost / {c_esc}")
ax2.axvline(thr, color="red", ls="--", label="current threshold")
ax2.axvline(th[b], color=PARAM_COLORS[6], ls="-.", label="cost-optimal")
ax2.set(xlabel=f"threshold on the {method} score (flag if score >= t)", ylabel="dies", ylim=(0, 40))
if method == "Mahalanobis (MCD)":
    ax2.set_xscale("log")
ax2.legend(fontsize=7)
plt.tight_layout()
st.pyplot(fig2)
plt.close(fig2)
st.caption("How to read this chart: moving the threshold to the right flags fewer dies, so overkill (green) falls "
           "and escapes (blue) rise. The vermillion dotted line is the total cost divided by the escape cost; its "
           "minimum (gold) is the economically best threshold for this wafer. Escapes that never reach 0 are outliers "
           "this method cannot see at any threshold.")
zero_esc = th[esc_c == 0]
need = int((score >= zero_esc.max()).sum()) if zero_esc.size else len(score)
st.info(f"To have zero escapes with {method} you must flag {need} of {len(score)} dies "
        f"({need - int(y.sum())} of them good): the price of catching the outliers this score ranks lowest.")
# ---------------------------------------------------------------- trace
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m25 Anomaly detection", [
        {"concept": "Robust z with median and MAD",
         "formula": r"z = \frac{x - \tilde x}{1.4826\,\mathrm{MAD}}",
         "ds_role": "Robust statistics / outlier labelling",
         "ds_detail": "Location and scale that up to half the data cannot break; the basis of every univariate "
                      "outlier rule (NIST modified z > 3.5).",
         "elec": "PAT / DPAT limits",
         "elec_detail": "Data: one test per wafer or lot. Decision: bin out dies outside median +- 6 robust sigma "
                        "although inside spec. Pitfall: pooling lots inflates sigma and hides outliers; skewed tests "
                        "need a log first."},
        {"concept": "Mahalanobis distance",
         "formula": r"d^2 = (x-\mu)^\top\Sigma^{-1}(x-\mu) \sim \chi^2_p",
         "ds_role": "Multivariate anomaly scoring",
         "ds_detail": "Uses the covariance (m12, m22); robust MCD fit avoids masking. Same distance as in LDA/QDA.",
         "elec": "Correlation-breaking dies",
         "elec_detail": "Data: a few physically related tests (vref and iq). Decision: flag dies whose combination "
                        "is abnormal. Pitfall: a non-robust covariance is inflated by the outliers it should find."},
        {"concept": "Isolation forest path length",
         "formula": r"s = 2^{-E[h(x)]/c(\psi)}",
         "ds_role": "Unsupervised ensemble scoring",
         "ds_detail": "Random trees (m15-m16) without labels; fast on many tests and dies.",
         "elec": "Screening many tests at once",
         "elec_detail": "Data: tens of WS tests per die. Decision: a ranked list for review or failure analysis. "
                        "Pitfall: axis-parallel cuts miss correlation outliers; contamination is only the threshold."},
        {"concept": "Neighbourhood residual (NNR) and LOF",
         "formula": r"\mathrm{LOF}_k(a) = \frac1k\sum_{b\in N_k(a)}\frac{\mathrm{lrd}(b)}{\mathrm{lrd}(a)}",
         "ds_role": "Local / contextual anomaly detection",
         "ds_detail": "Compares each point with its neighbours, in feature space (LOF, kNN m13) or in physical "
                      "space (spatial residual).",
         "elec": "NNR and good die in bad neighbourhood",
         "elec_detail": "Data: x/y wafer position plus the test. Decision: flag a die that differs from its wafer "
                        "neighbours or sits among failing dies. Pitfall: edge dies have fewer neighbours."},
        {"concept": "Precision@k, PR-AUC and cost threshold",
         "formula": r"\text{cost}(t) = c_{esc}\,\text{escapes}(t) + \text{overkill}(t)",
         "ds_role": "Evaluation with rare labels / decision threshold",
         "ds_detail": "Ranking metrics with the prevalence as baseline (m09, m42); the threshold is an economic "
                      "choice.",
         "elec": "Flag potential customer returns",
         "elec_detail": "Data: scores plus later returns or burn-in fails. Decision: the threshold that minimises "
                        "the cost, reported per lot. Pitfall: tuning the threshold on the same lot you report."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        "1. From the STDF parquet keep WS-passing dies of one wafer (x, y and the parametric tests); log10 leakage "
        "and current tests.\n"
        "2. Per wafer: robust z per test (PAT, |z| > 6), MCD Mahalanobis on a few related tests "
        "(`MinCovDet().fit(X).mahalanobis(X) > chi2.ppf(0.999, p)`), and the residual vs the median of the 5x5 "
        "neighbours (NNR, robust |z| > 4).\n"
        "3. Optional: `IsolationForest(n_estimators=200, random_state=0)` and `LocalOutlierFactor(n_neighbors=20)` "
        "on the standardised tests for a ranked review list.\n"
        "4. Validate on lots with known outcomes (FT fails, burn-in, returns): precision@k, PR-AUC, and the "
        "escape / overkill table per lot with your own costs, before releasing any limit.")
    st.markdown("#### When NOT to use it")
    st.markdown(
        "- You have enough labelled failures (hundreds of FT fails): a supervised model (m09, m15-m17) uses them better.\n"
        "- The 'anomalies' are a whole sub-population (an excursion lot): use clustering (m18-m21) or SPC.\n"
        "- The bulk is far from normal and you use z / Mahalanobis cuts: transform first, or use LOF / isolation forest.\n"
        "- As automatic rejection without review: outliers carry information (NIST: automatic rejection becomes "
        "automatic information rejection).")
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(
        "- **Banking**: card-fraud detection, where frauds are rare and new patterns appear constantly.\n"
        "- **IT operations**: anomaly alerts on server metrics and network traffic (intrusion detection).\n"
        "- **Predictive maintenance**: vibration and temperature signatures of machines drifting away from normal.")
st.subheader("Key takeaways")
st.markdown(
    "- No labels: the bulk defines normal; contamination is the share you flag, i.e. only the threshold.\n"
    "- PAT = robust z per test (median, MAD or IQR/1.35), per wafer (DPAT); Mahalanobis adds the correlations (fit it "
    "robustly); NNR adds the wafer neighbourhood.\n"
    r"- Isolation forest: few random splits isolate an anomaly, $s = 2^{-E[h]/c(\psi)}$; LOF: density relative to the "
    "neighbours.\n"
    "- Evaluate with precision@k and PR-AUC against the prevalence; choose the threshold from escape and overkill costs.\n"
    "- No single method sees tail, correlation and local outliers: combine rules.")
st.markdown("**Key formula**")
st.latex(r"z = \frac{x-\tilde x}{1.4826\,\mathrm{MAD}},\quad d^2 = (x-\mu)^\top\Sigma^{-1}(x-\mu),\quad "
         r"s = 2^{-E[h(x)]/c(\psi)},\ c(n) = 2H(n-1) - \frac{2(n-1)}{n}")
st.markdown(
    r"- $\tilde x$: median; MAD: median absolute deviation; $\mu, \Sigma$: (robust) mean and covariance of the tests.\n"
    r"- $E[h(x)]$: average path length of the die over the isolation trees; $\psi$: dies per tree; $H$: harmonic number "
    r"$\approx \ln i + 0.5772$.")
module_nav("m25_anomaly_detection")
