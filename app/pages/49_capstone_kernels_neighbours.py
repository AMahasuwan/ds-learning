"""m49 Capstone: SVM & kNN on the shared WS->FT screening problem (dslearn/capstone.py).
RBF kernel and its O(n^2) cost, the RBF SVM on cached small fits, Platt calibration, kNN with k and metric,
the wafer-spatial neighbour view, and the threshold on the validation lots with the saved m49 models."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn import capstone as C  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import callout, key_formula, module_nav, page_header, step_card  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402
MOD = "m49_capstone_kernels_neighbours"
page_header(MOD, "m49 Capstone: SVM & kNN on the screening problem")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "The shared Block 7 question: *using only the wafer-sort readings, which dies should be rejected at WS?* "
        "(an escape costs 20, an overkilled good die costs 1). This capstone answers it with the two **similarity** "
        "families: **kNN** (m13: a die is as risky as the train dies that measure most like it) and the **RBF SVM** "
        "(m14: a weighted vote of support dies with a Gaussian similarity), made a probability by **Platt** "
        "calibration (m44), tuned by lot-grouped CV on the train lots, thresholded on the validation lots.\n\n"
        "**Analogy:** judging a new part by the parts on the shelf that look most like it. Everything depends on "
        "what 'look alike' means: which measurements you compare and in which units.")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        "1. Step 1: move **gamma**, the **distance** and the **number of dies** -> the kernel value and the O(n^2) memory.\n"
        "2. Step 2: pick **gamma** and **C** -> validation AP of small cached SVM fits.\n"
        "3. Step 3: read the **Platt** calibration of the saved SVM.\n"
        "4. Step 4: move **k** and the **metric** -> kNN AP for every k at once.\n"
        "5. Step 5: pick a **wafer** and the **smoothing weight a** -> the wafer-spatial neighbour view.\n"
        "6. Step 6: pick a **model** and a **threshold** -> cost, DPPM and the comparison with the m46 baselines.")
use_style()
SIG = [c for c in C.WS_TESTS if "no FT signal" not in C.DATA_DICTIONARY[c][2] and c not in ("vref_trim_mv", "ring_osc_mhz")]
@st.cache_data
def data():
    return C.get_train(), C.get_val()
tr, va = data()
y, yv = tr[C.TARGET].to_numpy(), va[C.TARGET].to_numpy()
@st.cache_data
def registry():
    r = C.load_results(with_predictions=True)
    return r if len(r) else pd.DataFrame(columns=["module_id", "model_name", "ap", "cost", "val_predictions", "extra"])
reg = registry()
mine = reg[reg["module_id"] == MOD].set_index("model_name") if len(reg) else pd.DataFrame()
m46 = reg[reg["module_id"] == "m46_capstone_problem_data"]
BAR = float(m46["ap"].max()) if len(m46) else 0.118
NO_SCREEN = C.COST_ESCAPE * int(yv.sum())
if mine.empty:
    callout("warning", "The m49 models are not in the registry yet: run the m49 lesson notebook once. "
                       "Steps 3 and 6 use a small fallback SVM until then.")
@st.cache_data
def small_svm_grid():
    rng = np.random.default_rng(0)
    idx = np.r_[np.flatnonzero(y == 1), rng.choice(np.flatnonzero(y == 0), 3000, replace=False)]
    pre = C.make_preprocessor(SIG).fit(tr.iloc[idx][SIG])
    Zs, Zv = pre.transform(tr.iloc[idx][SIG]), pre.transform(va[SIG])
    out = {}
    for gam in [0.01, 0.03, 0.1, 0.3]:
        for Cc in [0.1, 0.3, 1.0, 3.0]:
            m = SVC(C=Cc, gamma=gam, class_weight="balanced").fit(Zs, y[idx])
            d = m.decision_function(Zv)
            out[(gam, Cc)] = (average_precision_score(yv, d), int(m.n_support_.sum()))
    return out
@st.cache_data
def fallback_svm():
    rng = np.random.default_rng(0)
    idx = np.r_[np.flatnonzero(y == 1), rng.choice(np.flatnonzero(y == 0), 3000, replace=False)]
    sub = tr.iloc[idx].reset_index(drop=True)
    cal = CalibratedClassifierCV(make_pipeline(C.make_preprocessor(SIG), SVC(C=0.3, gamma=0.03, class_weight="balanced")),
                                 method="sigmoid", cv=C.lot_cv_splits(sub), ensemble=False).fit(sub[SIG], y[idx])
    return cal.predict_proba(va[SIG])[:, 1]
def model_preds() -> dict:
    if not mine.empty:
        return {n: np.asarray(r["val_predictions"], float) for n, r in mine.iterrows()}
    return {"svm rbf platt (fallback, subsample)": fallback_svm()}
preds = model_preds()
svm_name = "svm rbf platt" if "svm rbf platt" in preds else list(preds)[0]
# ---------------------------------------------------------------- step 1
with step_card("The RBF kernel and its O(n^2) cost", 1):
    _chart1, _ctl1, _notes1 = demo_block("49_capstone_kernels_neighbours_1")
    c1 = c2 = c3 = _ctl1
    gam = c1.slider("gamma (kernel width)", 0.005, 1.0, 0.03, step=0.005, format="%.3f",
                    help="Large gamma: only very close dies are similar. The lesson's lot-CV picks about 0.03.")
    dist = c2.slider("distance ||x - x'|| between two dies (scaled units)", 0.0, 10.0, 3.0, step=0.1,
                     help="On 11 standardised columns two random dies are about sqrt(2 x 11) = 4.7 apart.")
    n = c3.slider("number of train dies n", 1000, 1_000_000, 19_020, step=1000,
                  help="19 020 = the capstone train lots. Production: millions of dies a month.")
    kval = np.exp(-gam * dist ** 2)
    live_equation(
        symbolic=rf"k(x,x') = \exp\!\big(-{sym('g', r'\gamma', 0)}\,{sym('d', r'\lVert x-x^\prime\rVert', 1)}^2\big),"
                 rf"\qquad \text{{memory}}(K) = 8\,{sym('n', 'n', 2)}^2\ \text{{bytes}}",
        substituted=rf"k = \exp\!\big(-{val(gam, '.3f', 0)}\cdot{val(dist, '.1f', 1)}^2\big),\qquad 8\cdot{val(n, '.0f', 2)}^2",
        result=rf"k = {kval:.4f},\qquad K = {8 * n * n / 1e9:,.1f}\ \text{{GB}}\ \ \text{{vs Nystroem }}(m=300)\ {8 * n * 300 / 1e9:.2f}\ \text{{GB}}",
        title="Similarity of two dies and the size of the exact kernel matrix")
    param_legend([("\\gamma", "kernel width: how fast similarity falls with distance", f"{gam:.3f}", 0),
                  ("\\lVert x-x'\\rVert", "distance between two scaled dies", f"{dist:.1f}", 1),
                  ("n", "number of train dies", f"{n:,}", 2)])
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.8))
    dd = np.linspace(0, 10, 200)
    axes[0].plot(dd, np.exp(-gam * dd ** 2), color=PARAM_COLORS[0])
    axes[0].axvline(dist, color=PARAM_COLORS[1], ls=":")
    axes[0].set(xlabel="distance", ylabel="k(x, x')", title="RBF similarity")
    nn_ = np.logspace(3, 6, 50)
    axes[1].loglog(nn_, 8 * nn_ ** 2 / 1e9, color=PARAM_COLORS[2], label="exact kernel matrix")
    axes[1].loglog(nn_, 8 * nn_ * 300 / 1e9, color=PARAM_COLORS[3], label="Nystroem m=300")
    axes[1].axvline(n, color="k", lw=0.8)
    axes[1].set(xlabel="n dies", ylabel="GB")
    axes[1].legend(fontsize=8)
    _chart1.pyplot(fig)
    plt.close(fig)
    _notes1.caption("How to read this chart: left, how similar two dies are at each distance; right, memory of the full "
               "kernel matrix (grows like n^2) vs the Nystroem features (grows like n).")
# ---------------------------------------------------------------- step 2
with step_card("The RBF SVM: gamma and C (cached small fits)", 2):
    grid = small_svm_grid()
    _chart2, _ctl2, _notes2 = demo_block("49_capstone_kernels_neighbours_2")
    c1 = c2 = _ctl2
    g_sel = c1.select_slider("gamma", options=[0.01, 0.03, 0.1, 0.3], value=0.03,
                             help="Wider (small) to narrower (large) similarity. Too large memorises single dies.")
    c_sel = c2.select_slider("C (price of a margin violation)", options=[0.1, 0.3, 1.0, 3.0], value=0.3,
                             help="Large C fits the train dies hard; FT fails are noisy, so 0.3-1 is safer.")
    ap_sel, nsv = grid[(g_sel, c_sel)]
    M = np.array([[grid[(g_, c_)][0] for c_ in [0.1, 0.3, 1.0, 3.0]] for g_ in [0.01, 0.03, 0.1, 0.3]])
    fig, ax = plt.subplots(figsize=(5, 3.4))
    im = ax.imshow(M, cmap="viridis")
    ax.set_xticks(range(4))
    ax.set_xticklabels([0.1, 0.3, 1.0, 3.0])
    ax.set_yticks(range(4))
    ax.set_yticklabels([0.01, 0.03, 0.1, 0.3])
    ax.set(xlabel="C", ylabel="gamma", title="validation AP, small fits")
    ax.scatter([[0.1, 0.3, 1.0, 3.0].index(c_sel)], [[0.01, 0.03, 0.1, 0.3].index(g_sel)], marker="s", s=300,
               facecolors="none", edgecolors="white", linewidths=2)
    plt.colorbar(im, ax=ax, shrink=0.8)
    _chart2.pyplot(fig)
    plt.close(fig)
    _notes2.caption(f"How to read this chart: each cell is an SVM trained on every train fail plus 3000 good dies (a "
               f"subsample: the O(n^2) answer). Selected cell: AP {ap_sel:.3f} with {nsv} support vectors. "
               "The lesson tunes the same grid by lot-grouped CV on the train lots; here the validation AP is only shown.")
    callout("success" if ap_sel > BAR else "warning",
            f"Validation AP {ap_sel:.3f} vs the m46 bar {BAR:.3f}: "
            + ("the kernel draws the vth ring a linear score cannot." if ap_sel > BAR else "this cell is too wiggly or too stiff."))
# ---------------------------------------------------------------- step 3
with step_card("Platt calibration: from margin to probability", 3):
    p = preds[svm_name]
    ex = mine.loc[svm_name, "extra"] if (not mine.empty and svm_name in mine.index) else {}
    _chart3, _ctl3, _notes3 = demo_block("49_capstone_kernels_neighbours_3")
    if ex.get("platt_A") is not None:
        A_, B_ = ex["platt_A"], ex["platt_B"]
        fval = _ctl3.slider("SVM margin f", -3.0, 3.0, 1.0, step=0.1, help="Distance from the boundary, in margin units.")
        live_equation(
            symbolic=rf"p = \frac{{1}}{{1 + \exp({sym('A', 'A', 0)}\,{sym('f', 'f', 1)} + {sym('B', 'B', 2)})}}",
            substituted=rf"p = \frac{{1}}{{1 + \exp({val(A_, '.3f', 0)}\cdot{val(fval, '.1f', 1)} + {val(B_, '.3f', 2)})}}",
            result=rf"p = {1 / (1 + np.exp(A_ * fval + B_)):.4f}",
            title="Platt sigmoid fitted on out-of-fold lot-CV margins (saved by the lesson)")
    bins = _ctl3.radio("reliability bins", [5, 10], horizontal=True, help="With 75 validation fails, 5 bins is less noisy.")
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    rel = pd.DataFrame({"mean p": pd.Series(p).groupby(q).mean(), "observed": pd.Series(yv).groupby(q).mean()})
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.plot(rel["mean p"], rel["observed"], "o-", color=PARAM_COLORS[0], label="SVM + Platt")
    lim = max(rel.max().max(), 0.01) * 1.1
    ax.plot([0, lim], [0, lim], ":", color=PARAM_COLORS[7], label="perfect")
    ax.set(xlabel="predicted FT-fail probability", ylabel="observed fail rate", title="validation lots")
    ax.legend(fontsize=8)
    _chart3.pyplot(fig)
    plt.close(fig)
    _notes3.caption(f"How to read this chart: points on the dotted line mean 'p = 5 %' really fails 5 % of the time. "
               f"Mean predicted {p.mean():.4f} vs observed {yv.mean():.4f}.")
# ---------------------------------------------------------------- step 4
@st.cache_data
def knn_running(metric: str, kmax: int = 800):
    pre = C.make_preprocessor(SIG).fit(tr[SIG])
    nn = NearestNeighbors(n_neighbors=kmax, metric=metric).fit(pre.transform(tr[SIG]))
    _, ind = nn.kneighbors(pre.transform(va[SIG]))
    return np.cumsum(y[ind], axis=1) / np.arange(1, kmax + 1)
with step_card("kNN: k and the distance metric", 4):
    _chart4, _ctl4, _notes4 = demo_block("49_capstone_kernels_neighbours_4")
    c1 = c2 = _ctl4
    k = c1.slider("k (neighbours that vote)", 5, 800, 400, step=5,
                  help="With 1.5 % fails, k=50 holds less than one fail on average: rare noisy data needs a large k.")
    metric = c2.radio("metric", ["euclidean", "manhattan"], horizontal=True,
                      help="Euclidean balls match the round fail regions (ring, Gaussian corner).")
    run = knn_running(metric)
    pk = run[:, k - 1]
    ks = np.unique(np.r_[np.geomspace(5, 800, 25).astype(int), k])
    aps = [average_precision_score(yv, run[:, kk - 1]) for kk in ks]
    live_equation(
        symbolic=rf"\hat p(x) = \frac{{1}}{{{sym('k', 'k', 0)}}}\sum_{{j \in N_k(x)}} y_j",
        substituted=rf"\hat p(x) = \frac{{1}}{{{val(k, '.0f', 0)}}}\sum_{{j \in N_{{{k}}}(x)}} y_j",
        result=rf"\text{{validation AP}} = {average_precision_score(yv, pk):.3f}\quad(\text{{bar }}{BAR:.3f})",
        title=f"kNN on the 11 mechanism tests, {metric} distance")
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.plot(ks, aps, "o-", color=PARAM_COLORS[0], ms=3)
    ax.axvline(k, color=PARAM_COLORS[1], ls=":")
    ax.axhline(BAR, color=PARAM_COLORS[7], ls="--", label="m46 bar")
    ax.set(xscale="log", xlabel="k", ylabel="validation AP")
    ax.legend(fontsize=8)
    _chart4.pyplot(fig)
    plt.close(fig)
    _notes4.caption("How to read this chart: one neighbour search with k=800 gives the score for every smaller k (running "
               "mean of the sorted neighbours' labels). The lesson chooses k and the metric by lot-grouped CV, not here.")
# ---------------------------------------------------------------- step 5
with step_card("The wafer-spatial neighbour view", 5):
    wafers = sorted(va["wafer"].unique())
    default_w = va.groupby("wafer")[C.TARGET].sum().idxmax()
    _chart5, _ctl5, _notes5 = demo_block("49_capstone_kernels_neighbours_5")
    c1 = c2 = _ctl5
    wafer = c1.selectbox("validation wafer", wafers, index=wafers.index(default_w))
    a = c2.slider("smoothing weight a", 0.0, 1.0, 0.0, step=0.05,
                  help="q = (1-a) p + a x mean of the 8 neighbours' p. The lesson picks a on out-of-fold train scores.")
    f = va[["wafer", "x", "y"]].copy()
    f["p"] = preds[svm_name]
    nb = C.neighbour_features(f, ["p"], log_cols=[])["p_nb"].to_numpy()
    nb = np.where(np.isnan(nb), f["p"].to_numpy(), nb)
    qs = (1 - a) * f["p"].to_numpy() + a * nb
    w = (va["wafer"] == wafer).to_numpy()
    def gridmap(v):
        G = np.full((21, 21), np.nan)
        G[va["y"].to_numpy()[w] + 10, va["x"].to_numpy()[w] + 10] = np.asarray(v)[w]
        return G
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, (v, title, cmap) in zip(axes, [(yv, f"FT fails ({int(yv[w].sum())})", "Reds"),
                                           (f["p"], "SVM + Platt p", "magma"), (qs, f"smoothed, a = {a:.2f}", "magma")]):
        im = ax.imshow(gridmap(v), origin="lower", cmap=cmap)
        ax.set(title=title, xticks=[], yticks=[])
        plt.colorbar(im, ax=ax, shrink=0.8)
    _chart5.pyplot(fig)
    plt.close(fig)
    _notes5.caption(f"How to read this chart: one tile per die of {wafer}. Validation AP with this a: "
               f"{average_precision_score(yv, qs):.3f} (a = 0: {average_precision_score(yv, f['p']):.3f}). "
               "Only WS-based scores of the neighbours are used, never their FT results.")
# ---------------------------------------------------------------- step 6
with step_card("Threshold on the validation lots and the comparison", 6):
    c1, c2 = st.columns(2)
    name = c1.selectbox("model", list(preds), index=list(preds).index(svm_name))
    pm = preds[name]
    t_best = C.choose_threshold(yv, pm)
    lo, hi = float(np.quantile(pm, 0.5)), float(np.quantile(pm, 0.999))
    t = c2.slider("threshold t (reject when p >= t)", lo, hi, float(np.clip(t_best, lo, hi)), format="%.4f",
                  help="Starts at choose_threshold on the validation lots (minimum 20 x escapes + overkill).")
    s = C.score(yv, pm, t)
    live_equation(
        symbolic=rf"\text{{cost}} = 20\,{sym('e', 'n_{esc}', 0)} + {sym('o', 'n_{ovk}', 1)}",
        substituted=rf"\text{{cost}} = 20\cdot{val(s['escapes'], '.0f', 0)} + {val(s['overkill'], '.0f', 1)}",
        result=rf"\text{{cost}} = {s['cost']}\ (\text{{no screen }}{NO_SCREEN})\quad \text{{DPPM}} = {s['dppm']:.0f}\quad \text{{capture}} = {s['capture']:.0%}",
        title=f"{name} at t = {t:.4f}")
    rows = []
    for n_, r in (mine.iterrows() if not mine.empty else []):
        e = r["extra"] or {}
        ci_ = e.get("ap_ci_lot") or [np.nan, np.nan]
        rows.append({"model": f"m49 {n_}", "AP": r["ap"], "AP 95% CI (lots)": f"{ci_[0]:.3f}-{ci_[1]:.3f}",
                     "cost": r["cost"], "DPPM": r["dppm"]})
    for _, r in m46.iterrows():
        rows.append({"model": f"m46 {r['model_name']}", "AP": r["ap"], "AP 95% CI (lots)": "-", "cost": r["cost"], "DPPM": r["dppm"]})
    if rows:
        st.dataframe(pd.DataFrame(rows).sort_values("AP", ascending=False).round(4), width="stretch", hide_index=True)
    st.caption("Saved thresholds = choose_threshold on the validation lots. The lot CI resamples the 3 validation lots "
               "(coarse: only 10 distinct resamples); the lesson also reports a wafer-cluster CI.")
    good = s["cost"] < NO_SCREEN and C.score(yv, pm, t_best)["ap"] > BAR
    callout("success" if good else "warning",
            f"{name}: AP {s['ap']:.3f} (bar {BAR:.3f}), cost {s['cost']} at this threshold, "
            f"{C.score(yv, pm, t_best)['cost']} at the cost-optimal one (no screen {NO_SCREEN}).")
key_formula(r"f(x) = \sum_{i \in SV} \alpha_i y_i \exp(-\gamma\lVert x_i - x\rVert^2) + b,\qquad p = \frac{1}{1 + e^{A f + B}}",
            "The RBF SVM is a weighted vote of Gaussian similarities to the support dies; Platt turns the margin into a probability.")
# ---------------------------------------------------------------- trace
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m49 Capstone: SVM & kNN", [
        {"concept": "RBF kernel SVM", "formula": r"k(x,x') = e^{-\gamma\lVert x-x'\rVert^2}",
         "ds_role": "Non-linear classifier with a smooth boundary", "ds_detail": "Tuned (gamma, C) by lot-grouped CV; O(n^2) -> subsample or Nystroem.",
         "elec": "Vth corner / ring screen", "elec_detail": "Data: WS vth_n, vth_p, Idd, leakage. Decision: ink dies far out on "
         "the process corners. Pitfall: an unscaled distance dominated by the mV columns."},
        {"concept": "Platt calibration", "formula": r"p = 1/(1+e^{Af+B})",
         "ds_role": "Probability from a margin", "ds_detail": "Fitted on out-of-fold lot-CV margins.",
         "elec": "Risk-based ink-out", "elec_detail": "Data: SVM margin per die. Decision: a threshold that means a fail "
         "probability. Pitfall: sklearn's probability=True uses random die folds."},
        {"concept": "kNN with k by lot-CV", "formula": r"\hat p = \tfrac1k\sum_{N_k} y_j",
         "ds_role": "Local average classifier", "ds_detail": "Large k for rare noisy fails; Euclidean on 11 mechanism tests.",
         "elec": "Look-alike dies from past lots", "elec_detail": "Data: scaled WS tests of past lots. Decision: reject dies whose "
         "look-alikes failed. Pitfall: noise columns blur every distance."},
        {"concept": "Wafer neighbours", "formula": r"q = (1-a)p + a\,\bar p_{N(i)}",
         "ds_role": "Spatial smoothing / features", "ds_detail": "Label-free; a chosen on out-of-fold train scores.",
         "elec": "Good die in a bad neighbourhood", "elec_detail": "Data: die x/y per wafer. Decision: ink dies inside a "
         "risky patch. Pitfall: using the neighbours' FT results."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        "1. Build the die table (WS tests, x/y, lot, wafer, FT result); freeze a lot split in time order.\n"
        "2. Keep only WS tests with a physical link to the FT fail mechanism; drop nuisance and FT-measured columns.\n"
        "3. Log the leakages, impute, robust-clip and scale inside each lot fold.\n"
        "4. Tune kNN (k, metric) and the RBF SVM (gamma, C; subsample or Nystroem when n is large) by lot-grouped CV.\n"
        "5. Platt-calibrate on out-of-fold lot margins, choose the threshold on the validation lots by cost, report a lot-bootstrap CI.")
module_nav(MOD)
