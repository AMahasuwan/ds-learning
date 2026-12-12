"""m51 Capstone: deep learning on the shared WS->FT screening problem (dslearn/capstone.py).
Lot-CV grid of the Keras tabular MLP, the prior correction live, the seed ensemble, MC-dropout uncertainty,
wafer maps of the residual CNN, the cost threshold with a lot-bootstrap interval, and the comparison with XGBoost.
The page never trains TensorFlow: the GPU fits ran once in scripts/tune_m51.py and scripts/train_m51.py (assets/)."""
import json
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import average_precision_score
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn import capstone as C  # noqa: E402
from dslearn import dl_m51 as D  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import callout, key_formula, module_nav, page_header, step_card  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402
MOD = "m51_capstone_deep_learning"
page_header(MOD, "m51 Capstone: deep learning")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "The shared capstone problem (m46): decide at wafer sort which dies to reject, so that the cost "
        "**20 x escapes + overkill** on new lots is as low as possible. This page solves it with a **Keras tabular MLP** "
        "(m40) with a probe-card embedding, batch normalisation and dropout, **class weights with prior correction** (m42), "
        "early stopping on **lot-grouped folds** (m41), a **seed ensemble** and **MC dropout** (m44), and a small "
        "**wafer-map CNN** (m33, the grid version of the GNN of m39).\n\n"
        "**Analogy:** five engineers trained on the same data but with different first impressions vote (ensemble); "
        "asking one engineer the same question 30 times while they forget random details shows how sure they are (MC dropout).")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        "1. Step 1: read the lot-CV grid: which settings matter, and how big the fold noise is.\n"
        "2. Step 2: move the **class weight r** -> the weighted score and its prior correction.\n"
        "3. Step 3: move the **number of seeds** -> ensemble AP.\n"
        "4. Step 4: move **T** and the uncertainty quantile -> MC-dropout spread and the fail rate of uncertain dies.\n"
        "5. Step 5: pick a validation **wafer** -> FT fails, MLP and residual-CNN maps.\n"
        "6. Step 6: pick a model and move the **threshold** -> cost, capture and the lot-bootstrap interval.\n"
        "7. Step 7: compare with XGBoost (m48) in the registry.")
use_style()
ASSETS = Path(C.REPO_ROOT) / "modules" / "b7_capstones" / MOD / "assets"
@st.cache_data
def load():
    a = dict(np.load(ASSETS / "m51_assets.npz"))
    summ = json.loads((ASSETS / "m51_summary.json").read_text(encoding="utf-8"))
    grid = pd.DataFrame(json.loads((ASSETS / "m51_cv_grid.json").read_text(encoding="utf-8"))["grid"])
    va = C.get_val()
    return a, summ, grid, va
A, SUMM, GRID, va = load()
yv = va[C.TARGET].to_numpy()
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
R = float(SUMM["r"])
MODELS = {"MLP seed ensemble": A["p_ens"], "MLP + wafer CNN residual": A["cnn_residual"], "plain wafer CNN": A["cnn_plain"],
          "MLP single seed (seed 0)": A["seeds_pc"][0]}
st.caption(f"Assets trained once on {SUMM['device']} (TF {SUMM['tf']}, {SUMM['seconds']} s); NumPy vs Keras forward pass "
           f"max difference {SUMM['numpy_vs_keras_max_abs']:.1e}. Validation lots {sorted(va['lot'].unique())}, {int(yv.sum())} fails.")
# ---------------------------------------------------------------- step 1
with step_card("Lot-grouped CV grid (train lots only)", 1):
    st.markdown("Each row: 5 lot folds of the 10 train lots; preprocessing refitted inside each fold; early stopping on the "
                "PR-AUC of the held-out lots. The final models are refitted on all train lots for the median best epoch.")
    g = GRID[["name", "cv_ap", "cv_ap_sd", "best_epochs"]].copy()
    g["best_epochs"] = g["best_epochs"].astype(str)
    st.dataframe(g.sort_values("cv_ap", ascending=False).round(3), width="stretch")
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.barh(GRID["name"], GRID["cv_ap"], xerr=GRID["cv_ap_sd"], color=PARAM_COLORS[2])
    ax.axvline(SUMM["best"]["cv_ap"], color=PARAM_COLORS[0], ls="--", lw=1)
    ax.set(xlabel="lot-CV AP (mean +- sd)")
    ax.tick_params(axis="y", labelsize=7)
    st.pyplot(fig)
    plt.close(fig)
    st.caption(f"How to read this chart: bars = mean AP over 5 lot folds, whiskers = fold sd. Chosen (dashed): "
               f"{SUMM['best']['name']}, {SUMM['epochs']} epochs. All rows lie within one fold sd: the CV cannot rank them.")
# ---------------------------------------------------------------- step 2
_chart1, _ctl1, _notes1 = demo_block("51_capstone_deep_learning_1")
with step_card("Class weight and prior correction", 2):
    r_ = _ctl1.slider("class weight r = w1 / w0", 1.0, 60.0, float(round(R, 1)), 0.5, key="r")
    p_true = _ctl1.slider("true fail probability p of a die", 0.001, 0.2, 0.015, 0.001, format="%.3f", key="p")
    odds_w = r_ * p_true / (1 - p_true)
    p_w = odds_w / (1 + odds_w)
    p_back = float(D.prior_correct(p_w, r_))
    live_equation(rf"{sym('p', 'p', 1)} = \frac{{{sym('pw', 'p_w', 2)}}}{{{sym('pw', 'p_w', 2)} + {sym('r', 'r', 0)}(1 - {sym('pw', 'p_w', 2)})}}",
                  rf"{val(p_back, '.4f', 1)} = \frac{{{val(p_w, '.4f', 2)}}}{{{val(p_w, '.4f', 2)} + {val(r_, '.1f', 0)}(1 - {val(p_w, '.4f', 2)})}}",
                  f"a weighted network that learned the die perfectly outputs p_w = {p_w:.4f}; the correction returns p = {p_back:.4f}",
                  title="Prior correction (m42)")
    param_legend([("r", "class weight of a fail (sqrt(n0/n1) = %.2f used)" % R, f"{r_:.1f}", 0),
                  ("p", "true FT-fail probability", f"{p_true:.3f}", 1), ("p_w", "score under the weighted loss", f"{p_w:.4f}", 2)])
    raw = A["seeds_raw"][0]
    st.caption(f"On the validation dies (seed 0, trained with r = {R:.2f}): mean weighted score {raw.mean():.4f}, corrected "
               f"{D.prior_correct(raw, R).mean():.4f}, observed fail rate {yv.mean():.4f}. AP is identical (the correction is monotone).")
# ---------------------------------------------------------------- step 3
with step_card("Seed ensemble", 3):
    k = _ctl1.slider("number of seeds averaged", 1, int(SUMM["n_seeds"]), int(SUMM["n_seeds"]), key="k")
    aps = [average_precision_score(yv, s) for s in A["seeds_pc"]]
    pk = A["seeds_pc"][:k].mean(0)
    apk = average_precision_score(yv, pk)
    key_formula(r"\bar p_i = \frac{1}{K}\sum_{k=1}^{K} p_i^{(k)}", f"K = {k}: validation AP {apk:.3f}; single seeds "
                f"{min(aps):.3f} - {max(aps):.3f}.")
    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.plot(range(1, len(aps) + 1), [average_precision_score(yv, A["seeds_pc"][:j].mean(0)) for j in range(1, len(aps) + 1)],
            "o-", color=PARAM_COLORS[2], label="ensemble of the first K")
    ax.plot(range(1, len(aps) + 1), aps, "s", color=PARAM_COLORS[0], alpha=0.6, label="seed K alone")
    ax.axvline(k, color="k", lw=0.8, ls=":")
    ax.set(xlabel="K", ylabel="validation AP")
    ax.legend(fontsize=8)
    _chart1.pyplot(fig)
    plt.close(fig)
    _notes1.caption("How to read this chart: single networks scatter by about 0.08 AP only through their random start; the "
               "average is steadier than any one seed you might have picked.")
# ---------------------------------------------------------------- step 4
with step_card("MC dropout: uncertainty per die", 4):
    _chart2, _ctl2, _notes2 = demo_block("51_capstone_deep_learning_2")
    T = _ctl2.slider("passes T with dropout on", 2, int(SUMM["T_mc"]), int(SUMM["T_mc"]), key="T")
    qq = _ctl2.slider("'uncertain' = top share of dies by MC sd", 0.02, 0.5, 0.10, 0.02, key="q")
    mc = A["mc"][:T]
    pm, sd = mc.mean(0), mc.std(0, ddof=1)
    hi = sd >= np.quantile(sd, 1 - qq)
    live_equation(rf"{sym('s', 's_i', 1)} = \sqrt{{\tfrac{{1}}{{{sym('T', 'T', 0)} - 1}}\sum_t (p_i^{{(t)}} - \bar p_i)^2}}",
                  rf"\overline{{{sym('s', 's', 1)}}} = {val(sd.mean(), '.4f', 1)},\ {sym('T', 'T', 0)} = {val(T, '.0f', 0)}",
                  f"fail rate of the top {qq:.0%} most uncertain dies {yv[hi].mean():.3f} vs the rest {yv[~hi].mean():.3f}",
                  title="MC-dropout spread (m44)")
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.scatter(pm[yv == 0], sd[yv == 0], s=3, alpha=0.3, color="#999999", label="FT pass")
    ax.scatter(pm[yv == 1], sd[yv == 1], s=12, color=PARAM_COLORS[0], label="FT fail")
    ax.set(xscale="log", yscale="log", xlabel="MC mean p", ylabel="MC sd")
    ax.legend(fontsize=8)
    _chart2.pyplot(fig)
    plt.close(fig)
    _notes2.caption("How to read this chart: each dot is a validation die; the spread grows with the risk, so the network is "
               "least sure near the decision threshold. MC dropout is model uncertainty only, not the FT randomness.")
# ---------------------------------------------------------------- step 5
with step_card("Wafer maps: MLP vs residual CNN", 5):
    wafers = list(pd.unique(va["wafer"]))
    nf = va.groupby("wafer")[C.TARGET].sum()
    _chart3, _ctl3, _notes3 = demo_block("51_capstone_deep_learning_3")
    w = _ctl3.selectbox("validation wafer", wafers, index=wafers.index(nf.idxmax()), key="w")
    sel = (va["wafer"] == w).to_numpy()
    xs, ys = va["x"].to_numpy()[sel] + C.GRID_R, va["y"].to_numpy()[sel] + C.GRID_R
    lg = lambda p: np.log(p / (1 - p))  # noqa: E731
    layers = [("FT fails", yv[sel], "viridis"), ("MLP ensemble p", A["p_ens"][sel], "viridis"),
              ("residual CNN p", A["cnn_residual"][sel], "viridis"),
              ("CNN - MLP (logit)", lg(A["cnn_residual"][sel]) - lg(A["p_ens"][sel]), "coolwarm")]
    fig, axs = plt.subplots(1, 4, figsize=(11, 2.9))
    for ax, (t, v, cm) in zip(axs, layers):
        G = np.full((2 * C.GRID_R + 1,) * 2, np.nan)
        G[ys, xs] = v
        im = ax.imshow(G, cmap=cm, origin="lower")
        ax.set_title(t, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        plt.colorbar(im, ax=ax, fraction=0.046)
    _chart3.pyplot(fig)
    plt.close(fig)
    _notes3.caption(f"How to read this chart: {int(yv[sel].sum())} FT fails on {w}. The last map is what the 3x3 convolutions "
               "add to the MLP logit from the neighbourhood; red = the neighbours raised the risk.")
# ---------------------------------------------------------------- step 6
@st.cache_data
def boot(name: str, t: float):
    return D.lot_bootstrap_ci(yv, MODELS[name], va["lot"], va["wafer"], t, n_boot=200, seed=0)
with step_card("Threshold by cost on the validation lots", 6):
    name = st.radio("model", list(MODELS), key="m", horizontal=True)
    p = MODELS[name]
    t_opt = C.choose_threshold(yv, p)
    lo, hi_ = float(np.quantile(p, 0.80)), float(np.quantile(p, 0.999))
    t = st.slider("threshold t (reject if p >= t)", lo, hi_, float(np.clip(t_opt, lo, hi_)), (hi_ - lo) / 200, format="%.4f", key="t")
    s = C.score(yv, p, t)
    live_equation(r"\text{cost} = 20\,n_{esc} + n_{ovk}", rf"{val(s['cost'], '.0f', 0)} = 20 \cdot {val(s['escapes'], '.0f', 1)} + {val(s['overkill'], '.0f', 2)}",
                  f"t = {t:.4f} (cost optimum {t_opt:.4f}); capture {s['capture']:.0%}, DPPM {s['dppm']:.0f}", title="Screening cost")
    ci = boot(name, round(t, 6))
    st.dataframe(pd.DataFrame({"AP": [f"{s['ap']:.3f}", f"{ci['ap_lo']:.3f} - {ci['ap_hi']:.3f}"],
                               "cost": [f"{s['cost']}", f"{ci['cost_lo']:.0f} - {ci['cost_hi']:.0f}"]},
                              index=["value", "90 % lot-then-wafer bootstrap"]), width="stretch")
    callout("success" if s["ap"] > AP_BAR and s["cost"] < COST_BAR else "warning",
            f"Pass bar: AP {s['ap']:.3f} vs {AP_BAR:.3f}, cost {s['cost']} vs {COST_BAR} (at this threshold).")
# ---------------------------------------------------------------- step 7
with step_card("Compare with XGBoost (m48) in the registry", 7):
    reg = C.load_results()
    if len(reg):
        sub = reg[(reg["module_id"] == MOD) | reg["model_name"].str.startswith("xgboost")]
        st.dataframe(sub[["module_id", "model_name", "ap", "auc", "cost", "escapes", "overkill", "dppm"]].sort_values("cost").round(4),
                     width="stretch")
        st.caption("Saved with save_result (threshold = validation cost optimum). With 75 validation fails the bootstrap "
                   "intervals of the families overlap: m52 scores the untouched test lots once.")
    else:
        st.info("The registry is empty: run the m48 and m51 lessons to fill it.")
# ---------------------------------------------------------------- trace
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m51 Capstone: deep learning", [
        {"concept": "Tabular MLP + embedding", "formula": r"p = \sigma(w^\top h_2),\ h_k = \mathrm{Drop}(\mathrm{ReLU}(\mathrm{BN}(W_k h_{k-1})))",
         "ds_role": "Non-linear classifier", "ds_detail": "Scaled WS tests + a learned vector per probe card.",
         "elec": "Multi-parameter ink-out score", "elec_detail": "Data: 19 WS tests, probe card. Decision: reject when "
         "p >= t. Pitfall: feeding a card id as a number."},
        {"concept": "Class weight + prior correction", "formula": r"p = p_w / (p_w + r(1-p_w))",
         "ds_role": "Imbalanced learning", "ds_detail": "Weighted loss for learning, corrected probability for decisions.",
         "elec": "DPPM estimate", "elec_detail": "Data: 1.5 % FT fails. Decision: DPPM from calibrated p. Pitfall: "
         "reading the weighted score as a fail rate."},
        {"concept": "Seed ensemble, MC dropout", "formula": r"s_i = \mathrm{sd}_t\, p_i^{(t)}",
         "ds_role": "Uncertainty", "ds_detail": "Spread of the score per die.",
         "elec": "Retest queue", "elec_detail": "Data: dies near t with large s_i. Decision: retest instead of ink/ship. "
         "Pitfall: taking s_i as the total risk."},
        {"concept": "Wafer-map CNN", "formula": r"\text{logit}_i = \text{MLP}_i + \sum_{j \in N(i)} w^\top x_j",
         "ds_role": "Spatial model", "ds_detail": "3x3 convolutions = messages from the wafer neighbours.",
         "elec": "Local defect clusters", "elec_detail": "Data: die x/y per wafer. Decision: ink dies inside a blob. "
         "Pitfall: too few wafers to train a CNN from scratch."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        "1. Build the die table (WS tests, probe card, x/y, lot, wafer, FT result); drop every column measured after WS.\n"
        "2. Scale inside each lot fold; embed categorical tester/card ids.\n"
        "3. Find the epoch count by early stopping on held-out lots, then refit 5 seeds on all training lots.\n"
        "4. Correct the probabilities for the class weight, choose t by cost on validation lots, report a lot-bootstrap interval.\n"
        "5. Use the MC-dropout spread to route borderline dies to a retest.")
module_nav(MOD)
