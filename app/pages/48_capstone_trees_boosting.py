"""m48 Capstone: trees & boosting on the shared WS->FT screening problem (dslearn/capstone.py).
Live decision-tree rules with a survivor view on the validation dies, a random forest, XGBoost (GPU) with a
trees slider, the cost threshold with lot-bootstrap intervals, and SHAP reason codes of the escapes."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn import capstone as C  # noqa: E402
from dslearn import data_m48 as M  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import callout, key_formula, module_nav, page_header, step_card  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402
page_header("m48_capstone_trees_boosting", "m48 Capstone: trees & boosting")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "The shared capstone problem (m46): decide at wafer sort which dies to reject, so that the cost "
        "**20 x escapes + overkill** on new lots is as low as possible. This page solves it with the tree family: "
        "a **decision tree** you can read as a screening rule (m15), a **random forest** (m16) and **XGBoost** "
        "gradient boosting (m17), each with and without the label-free **neighbour features**, then shows the "
        "**SHAP reason codes** (m43) of the dies the screen still ships.\n\n"
        "**Analogy:** a tree is one inspector with a checklist; a forest is a panel of inspectors who each saw a "
        "different sample and vote; boosting is a chain of inspectors, each trained on what the previous ones missed.")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        "1. Step 1: move **max depth** and **min leaf** -> the rules and the survivor view of a rule on the validation dies.\n"
        "2. Step 2: pick the forest's **min leaf** -> importance and validation AP.\n"
        "3. Step 3: move the **number of trees** of XGBoost -> the boosting sum grows, the AP curve responds.\n"
        "4. Step 4: pick a model and move the **threshold** -> cost, capture, DPPM and the lot-bootstrap interval.\n"
        "5. Step 5: read the **reason codes** of the escapes.\n"
        "6. Step 6: compare all models with the m46 baselines.")
use_style()
FS = M.feature_sets()
@st.cache_data
def data():
    return M.add_neighbours(C.get_train()), M.add_neighbours(C.get_val())
tr, va = data()
y, yv = tr[C.TARGET].to_numpy(), va[C.TARGET].to_numpy()
COST_BAR = C.COST_ESCAPE * int(yv.sum())
@st.cache_data
def ap_bar():
    r = C.load_results()
    if len(r):
        b = r[(r["module_id"] == "m46_capstone_problem_data") & (r["model_name"] != "no screen")]
        if len(b):
            return float(b["ap"].max())
    return 0.118
AP_BAR = ap_bar()
@st.cache_resource
def device():
    return M.pick_device()
DEVICE = device()
@st.cache_resource
def fit_dt(fs: str, depth: int, msl: int):
    F = FS[fs]
    m = make_pipeline(M.tree_preprocessor(F), DecisionTreeClassifier(max_depth=depth, min_samples_leaf=msl,
                                                                     random_state=0)).fit(tr[F], y)
    names = M.output_names(m[0], F)
    return m, names, M.tree_rules(m[-1], names), m[0].transform(va[F]), m.predict_proba(va[F])[:, 1]
@st.cache_resource
def fit_rf(fs: str, msl: int):
    F = FS[fs]
    m = make_pipeline(M.tree_preprocessor(F), RandomForestClassifier(n_estimators=100, min_samples_leaf=msl, max_features=0.33,
                                                                     max_samples=0.5, n_jobs=-1, random_state=0)).fit(tr[F], y)
    return m, M.output_names(m[0], F), m.predict_proba(va[F])[:, 1]
N_TREES = 400
@st.cache_resource
def fit_xgb(fs: str, depth: int):
    F = FS[fs]
    m = make_pipeline(M.tree_preprocessor(F), xgb.XGBClassifier(
        n_estimators=N_TREES, learning_rate=0.05, max_depth=depth, min_child_weight=5, subsample=0.8,
        colsample_bytree=0.8, tree_method="hist", device=DEVICE, random_state=0)).fit(tr[F], y)
    used = m[-1].get_params()["device"]
    m[-1].set_params(device="cpu")
    Z = m[0].transform(va[F])
    steps = list(range(25, N_TREES + 1, 25))
    margins = {k: m[-1].predict(Z, output_margin=True, iteration_range=(0, k)) for k in steps}
    return m, M.output_names(m[0], F), Z, margins, used
@st.cache_data
def ap_curve(fs: str, depth: int):
    _, _, _, margins, _ = fit_xgb(fs, depth)
    return {k: average_precision_score(yv, v) for k, v in margins.items()}
@st.cache_data
def shap_values(fs: str, depth: int):
    import importlib.util
    m, _, Z, _, _ = fit_xgb(fs, depth)
    if importlib.util.find_spec("shap") is not None:
        import shap
        ex = shap.TreeExplainer(m[-1])
        return ex.shap_values(Z), float(np.ravel(ex.expected_value)[0])
    c = m[-1].get_booster().predict(xgb.DMatrix(Z), pred_contribs=True)
    return c[:, :-1], float(c[0, -1])
def sigmoid(z):
    return 1 / (1 + np.exp(-z))
# ---------------------------------------------------------------- step 1
with step_card("Decision tree: readable screening rules and the survivor view", 1):
    _chart1, _ctl1, _notes1 = demo_block("48_capstone_trees_boosting_1")
    c1 = c2 = c3 = _ctl1
    depth = c1.slider("max depth (questions per rule)", 1, 6, 4,
                      help="Each level adds one AND to a rule. Recommended 3-6: lot-CV improves up to 6 here.")
    msl = c2.select_slider("min samples per leaf", [10, 50, 200], value=50,
                           help="Smallest group a rule may end in. 50 holds about 1 fail at 1.5 %: smaller leaves are noise.")
    fs_dt = c3.radio("features", list(FS), key="fs_dt", help="WS only, or WS plus the 8-neighbour means.")
    dtm, names_dt, rules, Zv_dt, p_dt = fit_dt(fs_dt, depth, msl)
    show = rules.head(6)
    labels = [f"leaf {r.leaf}: rate {r.fail_rate:.0%}, n={r.n}" for r in show.itertuples()]
    pick = _ctl1.selectbox("rule to inspect (sorted by training fail rate)", range(len(labels)), format_func=lambda i: labels[i])
    r = show.iloc[pick]
    pl = r["fail_rate"]
    live_equation(
        symbolic=rf"G = 1 - {sym('p', 'p', 1)}^2 - (1-{sym('p', 'p', 1)})^2",
        substituted=rf"G = 1 - {val(pl, '.3f', 1)}^2 - (1-{val(pl, '.3f', 1)})^2",
        result=rf"G = {1 - pl ** 2 - (1 - pl) ** 2:.3f}\quad(\text{{leaf of }}{r['n']}\text{{ train dies}})",
        title="Gini impurity of the chosen leaf (0 = pure, 0.5 = half fails)")
    st.code(r["text"], language=None)
    if len(r["rule"]):
        fig = M.plot_survivor(Zv_dt, yv, names_dt, r["rule"], lots=va["lot"].to_numpy())
        _chart1.pyplot(fig)
        plt.close(fig)
        _notes1.caption("How to read this chart: the rule applied step by step to the 5 706 validation dies (never seen in "
                   "training). x = die index in lot order (dotted lines = lot boundaries), y = the step's parameter, "
                   "dashed = split threshold, shaded = side the rule keeps; titles give what is left after each step.")
    s = C.score(yv, p_dt, C.choose_threshold(yv, p_dt))
    callout("info", f"Whole tree on the validation lots: AP {s['ap']:.3f} (baseline {AP_BAR:.3f}), cost {s['cost']} "
                    f"(no screen {COST_BAR}). One rule is one box of WS space; a tree is a handful of boxes.")
# ---------------------------------------------------------------- step 2
with step_card("Random forest: many decorrelated deep trees, averaged", 2):
    _chart2, _ctl2, _notes2 = demo_block("48_capstone_trees_boosting_2")
    c1 = c2 = _ctl2
    msl_rf = c1.select_slider("min samples per leaf (forest)", [5, 20, 50], value=5,
                              help="The key forest knob: small leaves reach the rare AND corner; averaging removes their noise.")
    fs_rf = c2.radio("features", list(FS), key="fs_rf")
    rfm, names_rf, p_rf = fit_rf(fs_rf, msl_rf)
    imp = pd.Series(rfm[-1].feature_importances_, index=names_rf).sort_values().tail(10)
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.barh(imp.index, imp.values, color=[PARAM_COLORS[1] if n.endswith("_nb") else PARAM_COLORS[0] for n in imp.index])
    ax.set(xlabel="impurity importance", title="top 10 inputs (orange = neighbour means)")
    ax.tick_params(labelsize=7)
    _chart2.pyplot(fig)
    plt.close(fig)
    key_formula(r"\hat p(x) = \frac{1}{B}\sum_{b=1}^{B} T_b(x)", "B = 100 trees, each on half of the dies, a third of the tests per split.")
    st.caption(f"Validation AP {average_precision_score(yv, p_rf):.3f}. How to read this chart: impurity importance is "
               "biased toward continuous noisy columns (m16); step 5 uses SHAP instead.")
# ---------------------------------------------------------------- step 3
with step_card(f"XGBoost: adding trees one at a time (trained on {DEVICE})", 3):
    _chart3, _ctl3, _notes3 = demo_block("48_capstone_trees_boosting_3")
    c1 = c2 = c3 = _ctl3
    k = c1.slider("number of trees M", 25, N_TREES, 300, step=25,
                  help="Rounds of boosting. With learning rate 0.05, 300 rounds was the tuned choice.")
    depth_x = c2.select_slider("max depth per tree", [2, 3, 4], value=2,
                               help="Order of interactions each tree can model. Lot-CV picked 2: shallow trees resist spurious interactions.")
    fs_x = c3.radio("features", list(FS), key="fs_x")
    xm, names_x, Zx, margins, used = fit_xgb(fs_x, depth_x)
    curve = ap_curve(fs_x, depth_x)
    i0 = int(np.flatnonzero((yv == 1))[0])
    mk = margins[k][i0]
    live_equation(
        symbolic=rf"F_{{{sym('M', 'M', 0)}}}(x) = F_0 + {sym('eta', r'\eta', 1)}\sum_{{m=1}}^{{{sym('M', 'M', 0)}}} f_m(x),\quad \hat p = \sigma(F_M)",
        substituted=rf"F_{{{val(k, '.0f', 0)}}}(x_{{fail}}) = {val(mk, '.3f', 2)},\quad \hat p = \sigma({val(mk, '.3f', 2)})",
        result=rf"\hat p = {sigmoid(mk):.4f}\quad\text{{(first FT fail of the validation lots)}}",
        title="the boosting sum for one die")
    param_legend([("M", "number of trees added so far", f"{k}", 0), (r"\eta", "learning rate (fraction of each tree added)", "0.05", 1),
                  ("F_M", "log-odds of an FT fail after M trees", f"{mk:.3f}", 2)])
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    ax.plot(list(curve), list(curve.values()), "o-", color=PARAM_COLORS[0])
    ax.axvline(k, color=PARAM_COLORS[1], ls="--")
    ax.axhline(AP_BAR, color="k", ls=":", label="best m46 baseline")
    ax.set(xlabel="number of trees", ylabel="validation AP")
    ax.legend(fontsize=8)
    _chart3.pyplot(fig)
    plt.close(fig)
    _notes3.caption(f"Model trained on device: {used} (GPU-first; predictions here on the CPU). How to read this chart: AP "
               "rises as trees correct each other, then flattens; tuning was done by lot-CV on the train lots, not on this curve.")
# ---------------------------------------------------------------- step 4
@st.cache_data
def boot(name: str, t: float):
    p = model_scores()[name]
    return M.lot_bootstrap(yv, p, va["lot"], t, n_boot=300, seed=0), M.wafer_bootstrap(yv, p, va["lot"], va["wafer"], t, n_boot=300, seed=0)
def model_scores():
    out = {"decision tree (depth 6)": fit_dt("WS only", 6, 50)[4],
           "random forest + neighbours": fit_rf("WS + neighbours", 5)[2]}
    for fs, tag in [("WS only", "xgboost"), ("WS + neighbours", "xgboost + neighbours")]:
        out[tag] = sigmoid(fit_xgb(fs, 2)[3][300])
    return out
_chart4, _ctl4, _notes4 = demo_block("48_capstone_trees_boosting_4")
with step_card("Threshold on the validation lots, with lot-bootstrap intervals", 4):
    scores = model_scores()
    c1, c2 = st.columns(2)
    name = c1.selectbox("model", list(scores), index=2)
    p = scores[name]
    t_opt = C.choose_threshold(yv, p)
    qs = np.quantile(p, [0.80, 0.999])
    t = c2.slider("threshold t (reject when p >= t)", float(qs[0]), float(qs[1]), float(np.clip(t_opt, qs[0], qs[1])),
                  format="%.4f", help="The saved threshold is the cost optimum on the validation lots (choose_threshold).")
    s = C.score(yv, p, t)
    live_equation(
        symbolic=rf"\text{{cost}} = 20\,{sym('e', 'n_{esc}', 0)} + {sym('o', 'n_{ovk}', 1)}",
        substituted=rf"\text{{cost}} = 20\cdot{val(s['escapes'], '.0f', 0)} + {val(s['overkill'], '.0f', 1)}",
        result=rf"\text{{cost}} = {s['cost']}\ (\text{{no screen }}{COST_BAR}),\ \text{{DPPM}} = {s['dppm']:.0f}",
        title=f"{name} at t = {t:.4f} (cost optimum {t_opt:.4f})")
    lb, wb = boot(name, round(t, 6))
    st.dataframe(pd.DataFrame({"AP": [s["ap"], f"{lb['ap_ci'][0]:.3f} - {lb['ap_ci'][1]:.3f}", f"{wb['ap_ci'][0]:.3f} - {wb['ap_ci'][1]:.3f}"],
                               "cost": [s["cost"], f"{lb['cost_ci'][0]:.0f} - {lb['cost_ci'][1]:.0f}", f"{wb['cost_ci'][0]:.0f} - {wb['cost_ci'][1]:.0f}"]},
                              index=["value", "90 % lot bootstrap", "90 % lot-then-wafer bootstrap"]).astype(str), width="stretch")
    st.caption(f"Capture {s['capture']:.0%}, reject rate {s['reject_rate']:.1%}, escapes {s['escapes']}, overkill {s['overkill']}. "
               "With 75 validation fails one number is noisy: read the interval.")
    callout("success" if s["ap"] > AP_BAR and s["cost"] < COST_BAR else "warning",
            f"Pass bar: AP {s['ap']:.3f} vs {AP_BAR:.3f}, cost {s['cost']} vs {COST_BAR} (at this threshold).")
# ---------------------------------------------------------------- step 5
with step_card("Escapes: SHAP reason codes", 5):
    fs_s = _ctl4.radio("XGBoost model", list(FS), key="fs_s")
    xm, names_s, Zs, margins_s, _ = fit_xgb(fs_s, 2)
    ps = sigmoid(margins_s[300])
    ts = C.choose_threshold(yv, ps)
    phi, base = shap_values(fs_s, 2)
    esc = np.flatnonzero((yv == 1) & (ps < ts))
    cap = np.flatnonzero((yv == 1) & (ps >= ts))
    codes = M.reason_codes(phi[esc], names_s, k=3)
    codes.insert(0, "die_id", va["die_id"].to_numpy()[esc])
    codes.insert(1, "p", ps[esc].round(4))
    st.dataframe(codes.sort_values("p", ascending=False), width="stretch", height=240)
    d = pd.DataFrame({"captured": phi[cap].mean(0), "escapes": phi[esc].mean(0)}, index=names_s)
    top = (d["captured"] - d["escapes"]).sort_values(ascending=False).head(8).index
    fig, ax = plt.subplots(figsize=(7, 3))
    xx = np.arange(len(top))
    ax.bar(xx - 0.2, d.loc[top, "captured"], 0.4, color=PARAM_COLORS[1], label=f"captured fails ({len(cap)})")
    ax.bar(xx + 0.2, d.loc[top, "escapes"], 0.4, color=PARAM_COLORS[0], label=f"escapes ({len(esc)})")
    ax.set_xticks(xx)
    ax.set_xticklabels(top, rotation=30, ha="right", fontsize=7)
    ax.axhline(0, color="k", lw=0.8)
    ax.set(ylabel="mean SHAP (log-odds)")
    ax.legend(fontsize=8)
    _chart4.pyplot(fig)
    plt.close(fig)
    key_formula(r"F(x) = \phi_0 + \sum_j \phi_j(x)", f"phi_0 = {base:.3f}; 'down' codes = what made an escape look good.")
    st.caption("How to read this chart: escapes get the same signs as captured fails, only smaller: the same mechanisms "
               "with weaker readings. SHAP explains the model, not the physics (m43).")
# ---------------------------------------------------------------- step 6
with step_card("All models vs the m46 baselines (registry)", 6):
    reg = C.load_results()
    if len(reg):
        sub = reg[reg["module_id"].isin(["m46_capstone_problem_data", "m48_capstone_trees_boosting"])]
        st.dataframe(sub[["module_id", "model_name", "ap", "auc", "cost", "dppm", "reject_rate"]].round(4), width="stretch")
        st.caption("Saved by the m46 and m48 lessons with save_result (threshold = validation cost optimum). m52 scores "
                   "the held-out test lots once.")
    else:
        st.info("The registry is empty: run the m46 and m48 lessons to fill it.")
# ---------------------------------------------------------------- trace
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m48 Capstone: trees & boosting", [
        {"concept": "Decision-tree rules", "formula": r"\min_{j,a}\ \tfrac{n_L}{n}G_L + \tfrac{n_R}{n}G_R",
         "ds_role": "Interpretable classifier", "ds_detail": "Each leaf is an AND of limits with a fail rate.",
         "elec": "WS screening rule", "elec_detail": "Data: WS parametrics + FT outcome. Decision: ink dies inside a "
         "high-risk box. Pitfall: judging the rule on the training dies."},
        {"concept": "Gradient boosting", "formula": r"F_m = F_{m-1} + \eta f_m",
         "ds_role": "High-accuracy tabular model", "ds_detail": "Shallow trees fitted to the gradient, tuned by lot-CV.",
         "elec": "Multi-parameter ink-out score", "elec_detail": "Data: 22 WS tests + neighbour means. Decision: reject "
         "when p >= t from the validation lots. Pitfall: random die folds."},
        {"concept": "SHAP reason codes", "formula": r"F(x) = \phi_0 + \sum_j \phi_j",
         "ds_role": "Local explanation", "ds_detail": "Additive per-input share of each die's log-odds.",
         "elec": "Escape failure analysis", "elec_detail": "Data: escapes at FT. Decision: new feature or lower t. "
         "Pitfall: reading a code as the physical root cause."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        "1. Build the die table (WS tests, x/y, lot, wafer, FT result) and drop every column measured after WS.\n"
        "2. Add neighbour means of the leakage and contact tests per wafer (WS readings only).\n"
        "3. Tune a depth-limited tree and XGBoost with lot-grouped CV; read the tree's top rules.\n"
        "4. Choose the threshold by cost on held-out validation lots and report a lot-bootstrap interval.\n"
        "5. Run SHAP on the escapes before adding features or lowering the threshold.")
module_nav("m48_capstone_trees_boosting")
