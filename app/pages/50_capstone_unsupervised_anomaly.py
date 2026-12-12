"""m50 Capstone: the unsupervised / anomaly view of the shared WS->FT screening problem (dslearn/capstone.py).
Label-free screens (PAT, robust Mahalanobis, isolation forest, LOF, PCA SPE/T2, autoencoder) fitted on the
train lots without labels, judged with the validation labels; the anomaly score as a supervised feature;
excursion and cluster detection for lot L06. Expensive results (autoencoder, hybrid CV) come from the lesson
(modules/b7_capstones/m50_capstone_unsupervised_anomaly/assets/m50_page.json); cheap ones are live."""
import json
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn import anomaly_m50 as A  # noqa: E402
from dslearn import capstone as C  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import callout, key_formula, module_nav, page_header, step_card  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402
MODULE = "m50_capstone_unsupervised_anomaly"
ASSETS = Path(__file__).resolve().parents[2] / "modules" / "b7_capstones" / MODULE / "assets" / "m50_page.json"
page_header(MODULE, "m50 Capstone: the unsupervised / anomaly view")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "The shared capstone problem (m46) asked again **without labels**: which wafer-sort dies look unlike the "
        "population of their peers, and are those the dies that later fail final test? Every screen here is fitted "
        "on the WS tests of the train lots L01-L10 **without the FT label**; the validation labels (L11-L13) are "
        "used only to judge it. Then the anomaly score is fed to a supervised model, and the excursion lot L06 is "
        "found with lot-level and spatial views.\n\n"
        "**Analogy:** a customs officer who has never seen a smuggler. He cannot learn what smugglers look like, "
        "but he can stop every traveller who looks unlike the usual crowd. He catches the odd ones, and misses "
        "the smuggler who looks ordinary.")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        "1. Step 1: pick a **label-free screen** and a **reject budget** -> cost, capture and the score histograms.\n"
        "2. Step 2: pick a **test**, the **PAT k** and **dynamic vs static** -> the robust z formula updates.\n"
        "3. Step 3: move **q** (PCA components) -> SPE and T² and their validation AP.\n"
        "4. Step 4: compare every screen with its lot-bootstrap CI against the supervised bar.\n"
        "5. Step 5: the anomaly score as a feature of XGBoost (lot-CV per fold).\n"
        "6. Step 6: lot L06: the lot fingerprint, static vs dynamic PAT, spatial clusters on a wafer.")
use_style()
@st.cache_data
def data():
    return C.get_train(), C.get_val()
tr, va = data()
yv = va[C.TARGET].to_numpy()
COST_NO = C.COST_ESCAPE * int(yv.sum())
@st.cache_resource
def prep():
    pre = A.ws_scaler(tr)
    return A.ws_matrix(pre, tr), A.ws_matrix(pre, va)
Ztr, Zva = prep()
@st.cache_data
def assets():
    return json.loads(ASSETS.read_text(encoding="utf-8")) if ASSETS.exists() else None
AS = assets()
@st.cache_data
def ap_bar():
    reg = C.load_results()
    if len(reg) == 0:
        return 0.118
    b = reg[(reg["module_id"] == "m46_capstone_problem_data") & (reg["model_name"] != "no screen")]
    return float(b["ap"].max()) if len(b) else 0.118
AP_BAR = ap_bar()
@st.cache_data
def live_scores():
    from sklearn.covariance import MinCovDet
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor
    mcd = MinCovDet(support_fraction=0.75, random_state=0).fit(Ztr[::3])
    iso = IsolationForest(n_estimators=300, max_samples=256, random_state=0).fit(Ztr)
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(Ztr)
    spe, t2, _ = A.pca_spe_t2(Ztr, Zva, 12)
    lim = A.static_pat_limits(tr, 6.0)
    return {"PAT dynamic (per lot)": A.pat_score(va), "PAT static (train limits)": A.static_pat_score(va, lim),
            "robust Mahalanobis": mcd.mahalanobis(Zva), "isolation forest": -iso.score_samples(Zva),
            "LOF": -lof.score_samples(Zva), "PCA SPE": spe, "PCA T2": t2}
def all_scores():
    if AS is not None:
        return {k: np.asarray(v) for k, v in AS["val_scores"].items()}
    return live_scores()
SC = all_scores()
LABEL_FREE = [k for k in SC if k != "xgboost + anomaly scores"]
# ---------------------------------------------------------------- step 1
with step_card("A label-free screen, judged with the validation labels", 1):
    _chart1, _ctl1, _notes1 = demo_block("50_capstone_unsupervised_anomaly_1")
    c1 = c2 = _ctl1
    meth = c1.selectbox("label-free screen", LABEL_FREE, help="Each was fitted on the train lots without the FT label.")
    budget = c2.slider("reject budget (% of dies rejected)", 0.2, 10.0, 1.0, 0.1,
                       help="Without labels a screen is run with a reject budget fixed in advance.")
    s = SC[meth]
    t = float(np.quantile(s, 1 - budget / 100))
    m = C.score(yv, s, t)
    t_opt = C.choose_threshold(yv, s)
    m_opt = C.score(yv, s, t_opt)
    live_equation(
        symbolic=rf"\text{{reject if }} {sym('s', r's(\mathbf z)', 0)} \ge {sym('t', 't', 1)},\qquad"
                 rf"\text{{cost}} = 20\,{sym('e', 'n_{esc}', 2)} + {sym('o', 'n_{ovk}', 3)}",
        substituted=rf"\text{{reject if }} s \ge {val(t, '.4g', 1)},\qquad \text{{cost}} = 20\cdot{val(m['escapes'], '.0f', 2)}"
                    rf" + {val(m['overkill'], '.0f', 3)}",
        result=rf"\text{{cost}} = {m['cost']}\ \ (\text{{no screen }} {COST_NO},\ \text{{cost-optimal }} {m_opt['cost']})",
        title=f"{meth} on the validation lots at a {budget:.1f} % reject budget")
    param_legend([("s(\\mathbf z)", "anomaly score of a die (higher = more unusual)", meth, 0),
                  ("t", "threshold set by the reject budget", f"{t:.4g}", 1),
                  ("n_{esc}", "FT fails shipped", f"{m['escapes']}", 2),
                  ("n_{ovk}", "good dies rejected", f"{m['overkill']}", 3)])
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ls = np.log10(s - s.min() + 1e-3)
    bins = np.linspace(ls.min(), ls.max(), 70)
    ax.hist(ls[yv == 0], bins=bins, density=True, alpha=0.6, color=PARAM_COLORS[0], label="FT good")
    ax.hist(ls[yv == 1], bins=bins, density=True, alpha=0.6, color=PARAM_COLORS[1], label="FT fail")
    ax.axvline(np.log10(t - s.min() + 1e-3), color="k", lw=0.8, label="threshold")
    ax.set(xlabel="log10 (score - min)", ylabel="density")
    ax.legend(fontsize=8)
    _chart1.pyplot(fig)
    plt.close(fig)
    _notes1.caption("How to read this chart: the score distribution of good and failing validation dies. Fails sit "
               "further right on average, but the two overlap heavily: unusual is only loosely the same as failing.")
    callout("info", f"AP {m['ap']:.3f} (bar {AP_BAR:.3f}), AUC {m['auc']:.3f}; capture {m['capture']:.0%} at this budget; "
                    f"the cost-optimal threshold rejects {m_opt['reject_rate']:.1%} of the dies.")
# ---------------------------------------------------------------- step 2
with step_card("Part average testing: dynamic (per lot) vs static limits", 2):
    _chart2, _ctl2, _notes2 = demo_block("50_capstone_unsupervised_anomaly_2")
    c1 = c2 = c3 = _ctl2
    test = c1.selectbox("WS test", C.WS_TESTS, index=C.WS_TESTS.index("vth_n_mv"))
    k = c2.slider("PAT limit k (robust sd)", 2.0, 8.0, 6.0, 0.5, help="6 is the automotive (AEC-Q001-style) default.")
    mode = c3.radio("population", ["dynamic (per lot)", "static (train lots)"], horizontal=True)
    lot = "L11"
    x = va.loc[va["lot"] == lot, test].to_numpy(float)
    if test in C.LOG_FEATURES:
        x = np.log10(x)
    if mode.startswith("dynamic"):
        med = float(np.nanmedian(x))
        rsd = float(1.4826 * np.nanmedian(np.abs(x - med)))
    else:
        lim = A.static_pat_limits(tr, k, [test])
        med, rsd = float(lim["median"].iloc[0]), float(lim["robust_sd"].iloc[0])
    z = (x - med) / rsd
    i = int(np.nanargmax(np.abs(z)))
    live_equation(
        symbolic=rf"{sym('z', 'z', 0)} = \frac{{{sym('x', 'x', 1)} - {sym('m', r'\tilde x', 2)}}}{{1.4826\,{sym('d', r'\mathrm{MAD}', 3)}}}"
                 rf",\qquad \text{{reject if }} |z| \ge {sym('k', 'k', 4)}",
        substituted=rf"{val(z[i], '.2f', 0)} = \frac{{{val(x[i], '.4g', 1)} - {val(med, '.4g', 2)}}}{{{val(rsd, '.3g', 3)}}}"
                    rf",\qquad |z| \ge {val(k, '.1f', 4)}",
        result=rf"\text{{{lot}: }} {int(np.sum(np.abs(z) >= k))} \text{{ of }} {len(z)} \text{{ dies flagged on {test.replace('_', ' ')}}}",
        title=f"most extreme die of lot {lot} on {test}")
    param_legend([("z", "robust z of the die", f"{z[i]:.2f}", 0), ("x", "test value (log10 for leakages)", f"{x[i]:.4g}", 1),
                  ("\\tilde x", "median of the population", f"{med:.4g}", 2),
                  ("\\mathrm{MAD}", "1.4826 MAD = robust sd", f"{rsd:.3g}", 3), ("k", "PAT limit", f"{k:.1f}", 4)])
    sall = A.pat_score(va) if mode.startswith("dynamic") else A.static_pat_score(va, A.static_pat_limits(tr, k))
    mp = C.score(yv, sall, k)
    st.markdown(f"**Any of the 19 tests at |z| >= {k:.1f}:** reject rate {mp['reject_rate']:.2%}, capture {mp['capture']:.0%}, "
                f"escapes {mp['escapes']}, overkill {mp['overkill']}, cost {mp['cost']} (no screen {COST_NO}).")
    fig, ax = plt.subplots(figsize=(8, 2.6))
    ax.hist(np.clip(z, -15, 15), bins=100, color=PARAM_COLORS[0])
    ax.axvline(k, color="k", ls="--", lw=0.8)
    ax.axvline(-k, color="k", ls="--", lw=0.8)
    ax.set(yscale="log", xlabel="robust z (clipped at +-15)", title=f"{test}, lot {lot}")
    _chart2.pyplot(fig)
    plt.close(fig)
    _notes2.caption("How to read this chart: the robust z of every die of lot L11 on one test; dashed lines are the PAT "
               "limits. Median and MAD ignore the outliers, so the glitches do not widen their own limits.")
# ---------------------------------------------------------------- step 3
@st.cache_data
def pca_ap(q: int):
    from sklearn.metrics import average_precision_score
    spe, t2, evr = A.pca_spe_t2(Ztr, Zva, q)
    return float(average_precision_score(yv, spe)), float(average_precision_score(yv, t2)), evr, spe, t2
with step_card("Multivariate: PCA SPE and Hotelling T²", 3):
    _chart3, _ctl3, _notes3 = demo_block("50_capstone_unsupervised_anomaly_3")
    q = _ctl3.slider("q = principal components kept as 'normal'", 1, 18, 12,
                  help="12 explains 80 % of the variance (the label-free rule of the lesson).")
    ap_spe, ap_t2, evr, spe, t2 = pca_ap(q)
    j = int(np.argmax(spe))
    live_equation(
        symbolic=rf"\mathrm{{SPE}} = \|\mathbf z - \mathbf P_{{{sym('q', 'q', 0)}}}\mathbf P_q^\top\mathbf z\|^2,\qquad"
                 rf"T^2 = \sum_{{j=1}}^{{q}} t_j^2/\lambda_j",
        substituted=rf"q = {val(q, '.0f', 0)}:\ \text{{explained }} {val(100 * np.cumsum(evr)[q - 1], '.1f', 1)}\,\%,\quad"
                    rf"\max \mathrm{{SPE}} = {val(spe[j], '.3g', 2)}",
        result=rf"\text{{validation AP: SPE }} {ap_spe:.3f},\ \ T^2\ {ap_t2:.3f}\ \ (\text{{bar }} {AP_BAR:.3f})",
        title="off-model distance (SPE) and in-model distance (T²)")
    param_legend([("q", "components kept", f"{q}", 0), ("\\%", "variance inside the model", f"{100 * np.cumsum(evr)[q - 1]:.1f}", 1),
                  ("\\mathrm{SPE}", "largest residual of a validation die", f"{spe[j]:.3g}", 2)])
    fig, ax = plt.subplots(figsize=(8, 2.6))
    ax.bar(range(1, 20), evr, color=[PARAM_COLORS[0] if i < q else PARAM_COLORS[7] for i in range(19)])
    ax.set(xlabel="component", ylabel="variance share")
    _chart3.pyplot(fig)
    plt.close(fig)
    _notes3.caption("How to read this chart: blue = kept in the model (T²), grey = residual (SPE). The three tiny last "
               "components are the twin pairs: a die whose twins disagree has a large SPE.")
# ---------------------------------------------------------------- step 4
with step_card("All screens on the validation lots, with lot-bootstrap CIs", 4):
    if AS is None:
        callout("warning", "Run the m50 lesson once to create the assets (autoencoder, CIs, hybrid). Showing the live screens only.")
        rows = {n: C.score(yv, v, C.choose_threshold(yv, v)) for n, v in SC.items()}
        tab = pd.DataFrame(rows).T[["auc", "ap", "cost", "capture"]].astype(float)
        tab["ap_lo"] = tab["ap_hi"] = tab["ap"]
    else:
        tab = pd.DataFrame(AS["summary"]).T.astype(float)
    _chart4, _ctl4, _notes4 = demo_block("50_capstone_unsupervised_anomaly_4")
    show = _ctl4.radio("show", ["AP with 90 % CI", "cost with 90 % CI"], horizontal=True)
    order = tab.sort_values("ap").index
    fig, ax = plt.subplots(figsize=(8, 3.4))
    if show.startswith("AP"):
        ax.barh(order, tab.loc[order, "ap"], xerr=[tab.loc[order, "ap"] - tab.loc[order, "ap_lo"],
                tab.loc[order, "ap_hi"] - tab.loc[order, "ap"]], color=PARAM_COLORS[0], capsize=3)
        ax.axvline(AP_BAR, color=PARAM_COLORS[1], ls="--", label=f"m46 bar {AP_BAR:.3f}")
        ax.set(xlabel="validation AP")
    else:
        lo = tab.get("cost_lo", tab["cost"])
        hi = tab.get("cost_hi", tab["cost"])
        ax.barh(order, tab.loc[order, "cost"], xerr=[tab.loc[order, "cost"] - lo[order], hi[order] - tab.loc[order, "cost"]],
                color=PARAM_COLORS[0], capsize=3)
        ax.axvline(COST_NO, color=PARAM_COLORS[1], ls="--", label=f"no screen {COST_NO}")
        ax.set(xlabel="validation cost (20 x escapes + overkill)")
    ax.legend(fontsize=8)
    _chart4.pyplot(fig)
    plt.close(fig)
    _notes4.caption("How to read this chart: each bar is one model; the whiskers are a 90 % hierarchical bootstrap "
               "(lots, then wafers inside a lot) of the 3 validation lots (~75 fails), so overlapping bars are not "
               "really different.")
    st.dataframe(tab[[c for c in ["auc", "ap", "ap_lo", "ap_hi", "cost", "capture"] if c in tab]].round(3), width="stretch")
    if AS is not None:
        st.markdown("From-scratch vs library (max |diff|): " + ", ".join(f"{k} {v:.1e}" for k, v in AS["matches"].items()))
# ---------------------------------------------------------------- step 5
with step_card("The anomaly score as a feature of a supervised model", 5):
    if AS is None:
        callout("warning", "Run the m50 lesson to see the lot-CV of the hybrid model.")
    else:
        cv = pd.DataFrame(AS["cv_table"]).T
        cv.columns = [f"fold {i + 1}" for i in range(cv.shape[1])]
        _chart5, _ctl5, _notes5 = demo_block("50_capstone_unsupervised_anomaly_5")
        view = _ctl5.selectbox("view", ["per fold", "mean"])
        fig, ax = plt.subplots(figsize=(8, 3))
        if view == "per fold":
            for i, (name, row) in enumerate(cv.iterrows()):
                ax.plot(range(1, 6), row.values, "o-", color=PARAM_COLORS[i], label=name)
            ax.set(xlabel="lot fold (2 train lots held out)", ylabel="AP", xticks=range(1, 6))
        else:
            ax.barh(cv.index, cv.mean(axis=1), color=PARAM_COLORS[0])
            ax.set(xlabel="mean lot-CV AP")
        ax.legend(fontsize=7) if view == "per fold" else None
        _chart5.pyplot(fig)
        plt.close(fig)
        _notes5.caption("How to read this chart: XGBoost (GPU) with and without the label-free scores (robust Mahalanobis, "
                   "isolation forest, PCA SPE) fitted inside every training fold. Chosen by lot-CV: " + AS["best_variant"] + ".")
        h = AS["summary"]["xgboost + anomaly scores"]
        callout("success" if h["ap"] > AP_BAR and h["cost"] < COST_NO else "warning",
                f"Hybrid on the validation lots: AP {h['ap']:.3f} [{h['ap_lo']:.3f}, {h['ap_hi']:.3f}], cost {h['cost']:.0f} "
                f"[{h['cost_lo']:.0f}, {h['cost_hi']:.0f}] vs bar AP {AP_BAR:.3f} and no-screen cost {COST_NO}.")
# ---------------------------------------------------------------- step 6
@st.cache_data
def excursion():
    fp = A.lot_fingerprint_t2(tr)
    d = tr[["wafer", "lot", "x", "y", C.TARGET]].copy()
    d["z_io"] = A.robust_z_by_lot(tr, ["ileak_io_na"], by="wafer")[:, 0]
    d["z_io_nb"] = C.neighbour_features(pd.concat([d, tr[["ileak_io_na"]]], axis=1), ["z_io"], log_cols=[])["z_io_nb"]
    return fp, d
EXC_COLS = ["ileak_vdd_na", "ileak_io_na", "vth_n_mv"]
@st.cache_data
def pat_by_lot(k: float):
    lots = tr["lot"].to_numpy()
    st_f = A.static_pat_score(tr, A.static_pat_limits(tr, k, EXC_COLS)) >= k
    dy_f = A.pat_score(tr, EXC_COLS) >= k
    return pd.DataFrame({"static PAT": [st_f[lots == l].mean() for l in C.SPLIT["train"]],
                         "dynamic PAT": [dy_f[lots == l].mean() for l in C.SPLIT["train"]]}, index=C.SPLIT["train"])
with step_card("Excursion and cluster detection: lot L06", 6):
    from sklearn.cluster import DBSCAN
    fp, d = excursion()
    _chart6, _ctl6, _notes6 = demo_block("50_capstone_unsupervised_anomaly_6")
    c1 = c2 = _ctl6
    k6 = c1.slider("PAT k on leakage + vth_n", 2.0, 6.0, 3.0, 0.5, key="k6")
    wafer = c2.selectbox("L06 wafer", sorted(d.loc[d["lot"] == C.EXCURSION_LOT, "wafer"].unique()))
    pl = pat_by_lot(k6)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3))
    axes[0].bar(fp.index, np.log10(fp.values), color=[PARAM_COLORS[1] if l == C.EXCURSION_LOT else PARAM_COLORS[0] for l in fp.index])
    axes[0].set(ylabel="log10 fingerprint T2", title="lot medians vs the other lots")
    axes[0].tick_params(axis="x", rotation=90, labelsize=7)
    pl.mul(100).plot.bar(ax=axes[1], color=[PARAM_COLORS[1], PARAM_COLORS[0]])
    axes[1].set(ylabel="% dies flagged", title=f"PAT at k = {k6:.1f}")
    axes[1].tick_params(axis="x", rotation=90, labelsize=7)
    _chart6.pyplot(fig)
    plt.close(fig)
    _notes6.caption("How to read this chart: left, the lot fingerprint (no labels) singles out L06 by orders of magnitude; "
               "right, static limits flag the shifted L06 dies, dynamic PAT re-centres on the lot and does not.")
    g = d[d["wafer"] == wafer]
    flag = g[g["z_io_nb"] >= g["z_io_nb"].quantile(0.90)]
    lab = DBSCAN(eps=1.5, min_samples=5).fit_predict(flag[["x", "y"]])
    G1 = np.full((21, 21), np.nan)
    G1[g["y"] + 10, g["x"] + 10] = g["z_io_nb"]
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    im = ax.imshow(G1, origin="lower", cmap="magma")
    plt.colorbar(im, ax=ax, shrink=0.8)
    cl = flag[lab >= 0]
    ax.plot(cl["x"] + 10, cl["y"] + 10, "s", mfc="none", mec="#56B4E9", ms=6, label="DBSCAN cluster")
    f = g[g[C.TARGET] == 1]
    ax.plot(f["x"] + 10, f["y"] + 10, "x", color="#D55E00", label="FT fail")
    ax.set(xticks=[], yticks=[], title=f"{wafer}: neighbour-mean leakage z")
    ax.legend(fontsize=7, loc="lower right")
    st.pyplot(fig)
    plt.close(fig)
    st.caption(f"How to read this chart: {len(set(lab[lab >= 0]))} spatial cluster(s), {len(cl)} dies; FT fail rate in the "
               f"clusters {cl[C.TARGET].mean() if len(cl) else 0:.1%} vs {g[C.TARGET].mean():.1%} on the wafer. Labels only describe the result.")
# ---------------------------------------------------------------- step 7
with step_card("When is label-free screening the right tool?", 7):
    st.markdown(
        "| Situation | Label-free? | Why |\n|---|---|---|\n"
        "| New product, no FT history | **yes** | no labels to learn from; PAT and distances protect from day one |\n"
        "| Reliability / latent defects | **yes, as a complement** | the field-fail label is rare and years late; multi-parameter outliers are the known risk population |\n"
        "| Excursions, new failure modes, drift | **yes** | a supervised model knows only the fails it has seen |\n"
        "| Plenty of FT labels, stable process (this capstone) | **no, as the screen** | supervised AP is 5-7x higher; use the scores as features |\n"
        "| Ordinary-looking fails (lot effects, small shifts) | no | an anomaly detector cannot find a die that is not anomalous |")
key_formula(r"d^2 = (\mathbf z-\boldsymbol\mu)^\top\mathbf S^{-1}(\mathbf z-\boldsymbol\mu),\qquad z_{PAT} = \frac{x-\tilde x}{1.4826\,\mathrm{MAD}}",
            "Distance from the robust centre of the good population, in units of its own spread; fitted without labels.")
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m50 Capstone: unsupervised / anomaly", [
        {"concept": "Part average testing (robust z)", "formula": r"|x-\tilde x| \ge 6\cdot 1.4826\,\mathrm{MAD}",
         "ds_role": "Univariate robust outlier labeling", "ds_detail": "Median and MAD are not inflated by the outliers.",
         "elec": "DPAT / SPAT at wafer sort", "elec_detail": "Data: WS parametrics per lot. Decision: ink dies beyond "
         "the PAT limits. Pitfall: dynamic PAT cannot see a whole-lot shift."},
        {"concept": "Robust Mahalanobis, isolation forest, LOF, PCA SPE, autoencoder",
         "formula": r"s(\mathbf z)\ \text{fitted on train lots without } y",
         "ds_role": "Multivariate novelty detection", "ds_detail": "Scores combine all tests; judged later with labels.",
         "elec": "Multi-parameter outlier screen (NNR / MV-PAT)", "elec_detail": "Data: 19 WS tests. Decision: reject at a "
         "fixed budget. Pitfall: unusual is not the same as failing; nuisance columns make whole lots 'unusual'."},
        {"concept": "Anomaly score as a feature", "formula": r"\text{XGBoost}(\mathbf x, d^2, s_{iso}, \mathrm{SPE})",
         "ds_role": "Semi-supervised feature engineering", "ds_detail": "Label-free models refitted inside each lot fold.",
         "elec": "WS -> FT ink-out model", "elec_detail": "Data: WS + FT history. Decision: cost-optimal threshold on new "
         "lots. Pitfall: fitting the anomaly model on the held-out lots."},
        {"concept": "Lot fingerprint and spatial clusters", "formula": r"\sum_j \big((m_{lot,j}-\tilde m_j)/\hat\sigma_j\big)^2",
         "ds_role": "Group-level and spatial anomaly detection", "ds_detail": "Leave-one-lot-out robust z; DBSCAN on x/y.",
         "elec": "Excursion lot hold, GDBN", "elec_detail": "Data: lot medians, wafer maps. Decision: hold the lot / ink "
         "the cluster. Pitfall: per-lot normalisation hides lot shifts."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        "1. Build the die table (WS tests, x/y, lot, wafer) with stdf-to-raw-parquet; keep nuisance columns out.\n"
        "2. Run dynamic PAT per lot (median, 1.4826 MAD, k = 6) and static limits from a clean baseline.\n"
        "3. Fit a robust Mahalanobis (MCD) and an isolation forest on baseline lots, without labels.\n"
        "4. Chart the lot fingerprint of every new lot; hold lots far above the others.\n"
        "5. When FT labels exist, add the anomaly scores as features of the supervised screen and compare by lot-CV.")
module_nav(MODULE)
