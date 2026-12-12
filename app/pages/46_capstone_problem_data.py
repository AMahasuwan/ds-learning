"""m46 Capstone: problem framing & test data. The shared WS->FT screening problem of Block 7
(dslearn/capstone.py): cost of escapes vs overkill and DPPM, data explorer with wafer maps, twins and the
leak-trap column, the preparation pipeline, the lot-grouped validation scheme and the three baselines."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn import capstone as C  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import callout, key_formula, module_nav, page_header, step_card  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402
page_header("m46_capstone_problem_data", "m46 Capstone: the shared screening problem")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "Block 7 is **one project solved with every model family**. A die is probed at wafer sort (WS, about 20 "
        "parametric tests) and tested again at final test (FT), where about 1.5 % fail. The question: *using only "
        "the WS readings, which dies should be rejected at WS?* Rejecting a good die is **overkill** (cost 1); "
        "shipping a die that fails is an **escape** (cost 20). This page frames that problem, explores the shared "
        "data (`dslearn/capstone.py`: 16 lots x 6 wafers x 317 dies), shows the preparation and validation "
        "rules every capstone follows, and sets the three baselines m47-m51 must beat.\n\n"
        "**Analogy:** an incoming inspection at a factory gate. Inspect too strictly and you scrap good parts; "
        "too loosely and bad parts reach the customer, where each one costs twenty times more.")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        "1. Step 1: move the **threshold** and the **escape cost** -> the cost curve and DPPM respond.\n"
        "2. Step 2: pick a **lot, wafer and column** -> the wafer map shows edge rings, blobs and the excursion lot.\n"
        "3. Step 3: read the **twins** and the **leak scan** -> the one column that must be dropped.\n"
        "4. Step 4: move the **clip k** -> how contact glitches are tamed inside the pipeline.\n"
        "5. Step 5: compare **random vs lot folds**.\n"
        "6. Step 6: pick a **baseline** and a threshold -> the numbers every capstone must beat.")
use_style()
@st.cache_data
def data():
    return C.get_train(), C.get_val()
tr, va = data()
LR = lambda cols, Cc=0.1: make_pipeline(C.make_preprocessor(cols), LogisticRegression(C=Cc, max_iter=3000))  # noqa: E731
@st.cache_data
def baselines():
    y, g = tr[C.TARGET], tr["lot"]
    single = pd.Series({c: cross_val_score(LR([c], 1.0), tr[[c]], y, groups=g, cv=C.LotGroupKFold(5),
                                           scoring="average_precision").mean() for c in C.WS_TESTS}).sort_values(ascending=False)
    out = {"no screen": np.zeros(len(va))}
    best = single.index[0]
    out[f"single limit ({best})"] = LR([best], 1.0).fit(tr[[best]], y).predict_proba(va[[best]])[:, 1]
    for k in (2, 4, 8, 19):
        cols = list(single.index[:k])
        out[f"logistic top-{k}"] = LR(cols).fit(tr[cols], y).predict_proba(va[cols])[:, 1]
    return single, out
single_ap, preds = baselines()
yv = va[C.TARGET].to_numpy()
# ---------------------------------------------------------------- step 1
with step_card("Framing: the cost of escapes vs overkill, and DPPM", 1):
    _chart1, _ctl1, _notes1 = demo_block("46_capstone_problem_data_1")
    c1 = c2 = c3 = _ctl1
    base1 = c1.selectbox("screen score", ["logistic top-2", "logistic top-8", list(preds)[1]],
                         help="Which baseline score is thresholded (validation lots).")
    ce = c2.slider("cost of one escape (in overkilled dies)", 1, 100, C.COST_ESCAPE,
                   help="20 is the course default: package + FT time + field-return risk of a shipped fail.")
    p = preds[base1]
    qs = np.quantile(p, [0.5, 0.999])
    t = c3.slider("threshold t (reject when p >= t)", float(qs[0]), float(qs[1]), float(np.quantile(p, 0.975)),
                  format="%.4f", help="Lower = reject more dies: fewer escapes, more overkill.")
    s = C.score(yv, p, t)
    cost = ce * s["escapes"] + s["overkill"]
    live_equation(
        symbolic=rf"\text{{cost}} = {sym('c', 'c_{esc}', 1)}\,{sym('e', 'n_{esc}', 0)} + {sym('o', 'n_{ovk}', 2)}"
                 rf",\qquad \text{{DPPM}} = 10^6\,\frac{{{sym('e', 'n_{esc}', 0)}}}{{{sym('s', 'n_{ship}', 3)}}}",
        substituted=rf"\text{{cost}} = {val(ce, '.0f', 1)}\cdot{val(s['escapes'], '.0f', 0)} + {val(s['overkill'], '.0f', 2)}"
                    rf",\qquad \text{{DPPM}} = 10^6\,\frac{{{val(s['escapes'], '.0f', 0)}}}{{{val(s['n'] - round(s['reject_rate'] * s['n']), '.0f', 3)}}}",
        result=rf"\text{{cost}} = {cost}\quad \text{{DPPM}} = {s['dppm']:.0f}\quad(\text{{target }}{C.DPPM_TARGET})",
        title="Screen cost and outgoing quality on the 3 validation lots")
    param_legend([("c_{esc}", "cost of one escape relative to one overkilled die", f"{ce}", 1),
                  ("n_{esc}", "FT fails shipped", f"{s['escapes']}", 0),
                  ("n_{ovk}", "good dies rejected", f"{s['overkill']}", 2),
                  ("n_{ship}", "dies shipped", f"{s['n'] - round(s['reject_rate'] * s['n'])}", 3)])
    grid = np.quantile(p, np.linspace(0.5, 0.999, 120))
    costs = [ce * C.score(yv, p, g)["escapes"] + C.score(yv, p, g)["overkill"] for g in grid]
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(grid, costs, color=PARAM_COLORS[0], label="cost(t)")
    ax.axhline(ce * yv.sum(), color=PARAM_COLORS[7], ls=":", label="no screen")
    ax.axvline(t, color="k", lw=0.8)
    ax.set(xlabel="threshold t", ylabel="cost", xscale="log")
    ax.legend(fontsize=8)
    _chart1.pyplot(fig)
    plt.close(fig)
    _notes1.caption("How to read this chart: the cost of the screen for every threshold; the dotted line is shipping "
               "everything. The capstones choose t at the minimum, on the validation lots only.")
    callout("success" if s["dppm"] <= C.DPPM_TARGET else "warning",
            f"Capture {s['capture']:.0%}, reject rate {s['reject_rate']:.1%}, DPPM {s['dppm']:.0f}: "
            + ("target met." if s["dppm"] <= C.DPPM_TARGET else "the baselines do not reach the 4000 DPPM target; that is the capstone's job."))
# ---------------------------------------------------------------- step 2
@st.cache_data
def lot_rates():
    return tr.groupby("lot")[C.TARGET].mean()
with step_card("Data explorer: lots, wafers and wafer maps", 2):
    rates = lot_rates()
    c1, c2 = st.columns([2, 3])
    with c1:
        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        ax.bar(rates.index, 100 * rates.values,
               color=[PARAM_COLORS[1] if l == C.EXCURSION_LOT else PARAM_COLORS[0] for l in rates.index])
        ax.set(ylabel="FT fail rate (%)", title="train lots")
        ax.tick_params(axis="x", rotation=90, labelsize=7)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(f"How to read this chart: {C.EXCURSION_LOT} (orange) is the excursion lot, shifted leakage and vth_n.")
    with c2:
        _chart2, _ctl2, _notes2 = demo_block("46_capstone_problem_data_2")
        d1 = d2 = d3 = _ctl2
        lot = d1.selectbox("lot", C.SPLIT["train"], index=C.SPLIT["train"].index(C.EXCURSION_LOT))
        wafer = d2.selectbox("wafer", sorted(tr.loc[tr["lot"] == lot, "wafer"].unique()))
        col = d3.selectbox("column", [C.TARGET, "ileak_io_na (neighbour mean)"] + C.FEATURES,
                           help="The neighbour mean averages the 8 adjacent dies: it reveals local blobs.")
        w = tr[tr["wafer"] == wafer].reset_index(drop=True)
        if col.startswith("ileak_io_na (n"):
            v = C.neighbour_features(w, ["ileak_io_na"])["ileak_io_na_nb"].to_numpy()
        else:
            v = w[col].to_numpy(float)
            if col in C.LOG_FEATURES:
                v = np.log10(v)
        G = np.full((21, 21), np.nan)
        G[w["y"] + 10, w["x"] + 10] = v
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        im = ax.imshow(G, origin="lower", cmap="Reds" if col == C.TARGET else "magma")
        plt.colorbar(im, ax=ax, shrink=0.8)
        ax.set(xticks=[], yticks=[], title=f"{wafer}: {col}")
        _chart2.pyplot(fig)
        plt.close(fig)
        _notes2.caption(f"How to read this chart: one tile per die; {int(w[C.TARGET].sum())} FT fails on this wafer. "
                   "Leakage columns are shown in log10.")
# ---------------------------------------------------------------- step 3
@st.cache_data
def twins_and_scan():
    X = tr[C.FEATURES].copy()
    for c in C.LOG_FEATURES:
        X[c] = np.log10(X[c])
    R = X.corr()
    scan = {}
    for c in C.FEATURES + C.LEAK_COLUMNS:
        a = roc_auc_score(tr[C.TARGET], tr[c].fillna(tr[c].median()))
        scan[c] = max(a, 1 - a)
    return R, pd.Series(scan).sort_values(ascending=False)
with step_card("Correlated twins and the leak-trap column", 3):
    R, scan = twins_and_scan()
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(5, 4.3))
        ax.imshow(R, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(R)))
        ax.set_xticklabels(R.columns, rotation=90, fontsize=6)
        ax.set_yticks(range(len(R)))
        ax.set_yticklabels(R.columns, fontsize=6)
        st.pyplot(fig)
        plt.close(fig)
        st.caption("How to read this chart: red/blue squares off the diagonal are the twins: "
                   + ", ".join(f"{a} ~ {b}" for a, b in C.TWINS) + ".")
    with c2:
        top = scan.head(8)
        fig, ax = plt.subplots(figsize=(5, 4.3))
        ax.barh(top.index, top.values, color=[PARAM_COLORS[1] if c in C.LEAK_COLUMNS else PARAM_COLORS[0] for c in top.index])
        ax.axvline(0.95, color="k", ls=":")
        ax.set(xlim=(0.5, 1.0), xlabel="single-column AUC")
        ax.invert_yaxis()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("How to read this chart: each bar is one column alone. Above 0.95 (dotted) is suspect.")
    callout("error", "ft_idd_ma is measured AT FINAL TEST: it is partly the outcome. It scores almost perfectly "
                     "and does not exist when the WS screen decides. Drop it. Every real WS test alone is weak "
                     "(AUC 0.5-0.6): the signal is in combinations.")
# ---------------------------------------------------------------- step 4
with step_card("Data preparation: robust clipping of outliers (inside the fold)", 4):
    _chart3, _ctl3, _notes3 = demo_block("46_capstone_problem_data_3")
    k = _ctl3.slider("clip k (robust sd)", 2.0, 10.0, 5.0, step=0.5,
                  help="RobustClipper clips to median +- k x 1.4826 MAD. 5 keeps real tails and pulls in glitches.")
    x = tr["rcont_ohm"].to_numpy()
    med = np.median(x)
    rsd = 1.4826 * np.median(np.abs(x - med))
    xc = C.RobustClipper(k).fit(x[:, None]).transform(x[:, None])[:, 0]
    live_equation(
        symbolic=rf"x' = \operatorname{{clip}}\big(x,\ \tilde x - {sym('k', 'k', 0)}\,{sym('s', r'\hat\sigma', 1)},\ \tilde x + {sym('k', 'k', 0)}\,{sym('s', r'\hat\sigma', 1)}\big),\quad \hat\sigma = 1.4826\,\text{{MAD}}",
        substituted=rf"x' = \operatorname{{clip}}\big(x,\ {med:.3f} - {val(k, '.1f', 0)}\cdot{val(rsd, '.4f', 1)},\ {med:.3f} + {val(k, '.1f', 0)}\cdot{val(rsd, '.4f', 1)}\big)",
        result=rf"\text{{clipped dies: }}{int(np.sum(x != xc))}\ \text{{of}}\ {len(x)}",
        title="rcont_ohm (contact chain) on the train lots")
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.8))
    axes[0].hist(x, bins=150, color=PARAM_COLORS[0])
    axes[0].set(yscale="log", title="raw", xlabel="ohm")
    axes[1].hist(xc, bins=80, color=PARAM_COLORS[2])
    axes[1].set(yscale="log", title="clipped", xlabel="ohm")
    _chart3.pyplot(fig)
    plt.close(fig)
    _notes3.caption("How to read this chart: about 0.3 % of dies have contact glitches (x5-x40). The pipeline "
               "(log of leakages -> median impute + missing flags -> clip -> scale) is refitted in every CV fold.")
# ---------------------------------------------------------------- step 5
@st.cache_data
def folds_demo():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import StratifiedKFold
    m = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_leaf_nodes=15, random_state=0)
    X, y = tr[C.FEATURES], tr[C.TARGET]
    r = cross_val_score(m, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring="average_precision")
    g = cross_val_score(m, X, y, groups=tr["lot"], cv=C.LotGroupKFold(5), scoring="average_precision")
    return r, g
with step_card("Validation scheme: frozen lot split and lot-grouped CV", 5):
    st.markdown(f"**Train** {', '.join(C.SPLIT['train'])} (tune with `LotGroupKFold(5)`, 2 lots per fold) | "
                f"**Validation** {', '.join(C.SPLIT['val'])} (threshold and comparison) | "
                f"**Test** {', '.join(C.SPLIT['test'])} (m52 only; `get_test()` is guarded and logged).")
    _chart4, _ctl4, _notes4 = demo_block("46_capstone_problem_data_4")
    show = _ctl4.radio("show", ["AP per fold", "mean AP"], horizontal=True)
    r, g = folds_demo()
    fig, ax = plt.subplots(figsize=(7, 2.8))
    if show == "AP per fold":
        ax.plot(range(1, 6), r, "o-", color=PARAM_COLORS[1], label="random die folds")
        ax.plot(range(1, 6), g, "o-", color=PARAM_COLORS[0], label="lot folds")
        ax.set(xlabel="fold", ylabel="AP", xticks=range(1, 6))
    else:
        ax.barh(["random die folds", "lot folds"], [r.mean(), g.mean()], color=[PARAM_COLORS[1], PARAM_COLORS[0]])
        ax.set(xlabel="mean AP")
    ax.legend(fontsize=8) if show == "AP per fold" else None
    _chart4.pyplot(fig)
    plt.close(fig)
    _notes4.caption("How to read this chart: gradient boosting with the lot fingerprint (chuck temperature). Random "
               "folds put every lot in both train and test and look better; lot folds imitate new lots (m41).")
# ---------------------------------------------------------------- step 6
with step_card("Baselines every capstone must beat (validation lots)", 6):
    rows = {}
    for name, pv in preds.items():
        rows[name] = C.score(yv, pv, C.choose_threshold(yv, pv))
    tab = pd.DataFrame(rows).T[["auc", "ap", "capture", "overkill", "escapes", "cost", "dppm", "reject_rate"]]
    st.dataframe(tab.astype(float).round(4), width="stretch")
    st.caption("Threshold of each row = choose_threshold on the validation lots (minimum 20 x escapes + overkill). "
               "Saved in the registry by the m46 lesson: no screen, single limit, logistic top-k.")
    st.markdown("Best single tests by lot-CV AP: " + ", ".join(f"{c} ({v:.3f})" for c, v in single_ap.head(4).items()))
    callout("info", "Done for a capstone = tuned by LotGroupKFold on the train lots, threshold from the validation "
                    "lots, AP above the best baseline here, cost below no screen, saved with save_result, test "
                    "lots untouched.")
key_formula(r"\text{cost} = 20\,n_{esc} + n_{ovk},\qquad \text{DPPM} = 10^6\,n_{esc}/n_{ship}",
            "One escape costs as much as twenty overkilled dies; DPPM is the quality the customer sees.")
# ---------------------------------------------------------------- trace
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m46 Capstone: problem & data", [
        {"concept": "Cost-based decision threshold", "formula": r"t^* = \arg\min_t 20\,n_{esc}(t) + n_{ovk}(t)",
         "ds_role": "Decision analysis on a classifier score",
         "ds_detail": "The model ranks; the threshold turns a score into an action with business costs.",
         "elec": "WS ink-out screen", "elec_detail": "Data: WS parametrics + FT outcome. Decision: ink dies with "
         "p >= t. Pitfall: choosing t on the lots you report."},
        {"concept": "Leakage scan and data dictionary", "formula": r"\max(\text{AUC}, 1-\text{AUC}) > 0.95",
         "ds_role": "Feature hygiene", "ds_detail": "Every column checked for its time of measurement.",
         "elec": "FT columns in merged datalogs", "elec_detail": "Data: merged WS/FT STDF tables. Decision: drop "
         "FT-measured columns. Pitfall: a perfect screen that cannot run at WS."},
        {"concept": "Lot-grouped CV and a frozen split", "formula": r"\text{train lots} \to \text{val lots} \to \text{test lots}",
         "ds_role": "Honest generalisation estimate", "ds_detail": "Groups never split; the test set is used once.",
         "elec": "Screen qualification on new lots", "elec_detail": "Data: lots in time order. Decision: release "
         "the screen on the held-out lot result. Pitfall: random die folds."},
        {"concept": "Wafer maps and neighbour features", "formula": r"\bar x_{nb} = \tfrac18\sum_{j\in N(i)} x_j",
         "ds_role": "Spatial feature engineering", "ds_detail": "Label-free averages over adjacent dies.",
         "elec": "Blob and edge-ring defects", "elec_detail": "Data: die x/y per wafer. Decision: ink dies in a "
         "bad neighbourhood (GDBN-style). Pitfall: using neighbours' FT results (leakage)."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        "1. Build the die table (WS tests, x/y, lot, wafer, FT result) with stdf-to-raw-parquet.\n"
        "2. Write the data dictionary: unit, meaning, and the test step where each column is measured.\n"
        "3. Run the single-column AUC scan; drop every column measured after WS.\n"
        "4. Freeze a lot split (train / validation / test in time order) before any modelling.\n"
        "5. Set the escape-to-overkill cost ratio with the product owner, then score the no-screen and single-limit baselines.")
module_nav("m46_capstone_problem_data")
