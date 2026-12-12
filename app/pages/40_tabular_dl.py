"""m40 Deep learning for tabular data: tree vs smooth fit on a step, batch normalisation live equation and running
statistics, embedding size and parameter count, and the honest WS->FT benchmark (Keras MLP vs XGBoost, m17 split)
with a live threshold for overkill and escapes. Benchmark probabilities are precomputed by scripts/make_m40.py."""
import json
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeRegressor
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.course_map import module_folder  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import callout, key_formula, module_nav, page_header, step_card  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402
ASSET = Path(__file__).resolve().parents[2] / module_folder("m40_tabular_dl") / "assets" / "benchmark.json"
page_header("m40_tabular_dl", "m40 Deep learning for tabular data explorer")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "WS->FT data is a **table**: one row per die, numeric tests and a few categorical columns (tester, probe "
        "card, site). On such tables **gradient-boosted trees (m17) usually win or tie** against neural networks: "
        "a tree's building block is a *step* on one column, which suits test limits, noise columns and columns with "
        "their own physical meaning; an MLP's building block is a smooth ramp of a mix of all columns.\n\n"
        "A tabular MLP still needs care to be competitive: **standardised inputs** (training statistics), "
        r"**batch normalisation** $y = \gamma\frac{x-\mu_B}{\sqrt{\sigma_B^2+\varepsilon}} + \beta$, **dropout**, "
        "**early stopping**, and **embeddings** for categorical columns: a learned table with one short vector per "
        "level, which is the same as one-hot followed by a linear layer.\n\n"
        "**Analogy:** a tree is a checklist of limits ('Idd above 5.45 mA? then ...'); an MLP is a weighted vote of "
        "smooth scores. Checklists suit tables of limits.\n\n"
        "**The data here.** The m17 WS->FT table (`ws_ft_ensemble`, 3000 dies, lots A-F: train A-D, threshold and "
        "early stopping on E, report on F). The benchmark models were trained once on the GPU by `scripts/make_m40.py`.")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        "1. Step 1: raise the **step sharpness** -> the tree keeps a crisp edge, the smooth fit blurs it -> trees "
        "fit thresholds with one split.\n"
        "2. Step 1: add **noise columns** -> the smooth model (which mixes all columns) degrades more than the tree.\n"
        r"3. Step 2: move the **batch mean** $\mu_B$ and **batch sd** $\sigma_B$ -> the normalised value $\hat x$ "
        r"stays put for a die at the same relative position -> BN removes shifts and scaling; $\gamma, \beta$ put them back.\n"
        r"4. Step 2: set **momentum** to 0.99 and few batches -> the running mean is still far from the batch mean "
        "-> short trainings need momentum 0.9.\n"
        "5. Step 3: raise the number of **levels k** to 500 -> the one-hot layer grows linearly, the embedding much less.\n"
        "6. Step 4: move the **threshold** and the **cost ratio** -> overkill and escapes for every model on lot F; "
        "press 'threshold from lot E' to see the honest operating point.")
use_style()
# ---------------------------------------------------------------- step 1
@st.cache_data
def step_fit(sharp: float, n_noise: int, depth: int, n: int):
    rng = np.random.default_rng(0)
    x = rng.uniform(-3, 3, n)
    N = rng.normal(size=(n, n_noise))
    f = 1 / (1 + np.exp(-sharp * (x - 0.8)))
    yv = f + rng.normal(0, 0.15, n)
    X = np.c_[x, N]
    tree = DecisionTreeRegressor(max_depth=depth, random_state=0).fit(X, yv)
    # smooth model: ridge on 200 random ReLU features of ALL columns (a fixed-first-layer MLP)
    W = rng.normal(0, 1, (X.shape[1], 200))
    b = rng.uniform(-3, 3, 200)
    Phi = np.maximum(X @ W + b, 0)
    mu, sd = Phi.mean(0), Phi.std(0) + 1e-9
    P = (Phi - mu) / sd
    coef = np.linalg.solve(P.T @ P + 5.0 * np.eye(200), P.T @ (yv - yv.mean()))
    xg = np.linspace(-3, 3, 400)
    Xg = np.c_[xg, np.zeros((400, n_noise))]
    p_tree = tree.predict(Xg)
    p_sm = ((np.maximum(Xg @ W + b, 0) - mu) / sd) @ coef + yv.mean()
    fg = 1 / (1 + np.exp(-sharp * (xg - 0.8)))
    Xt = np.c_[rng.uniform(-3, 3, 2000), rng.normal(size=(2000, n_noise))]
    ft = 1 / (1 + np.exp(-sharp * (Xt[:, 0] - 0.8)))
    rmse_tree = float(np.sqrt(np.mean((tree.predict(Xt) - ft) ** 2)))
    rmse_sm = float(np.sqrt(np.mean((((np.maximum(Xt @ W + b, 0) - mu) / sd) @ coef + yv.mean() - ft) ** 2)))
    return x, yv, xg, fg, p_tree, p_sm, rmse_tree, rmse_sm
with step_card("Why trees often beat neural networks on tables: a step in the target", 1):
    _chart1, _ctl1, _notes1 = demo_block("40_tabular_dl_1")
    c1 = c2 = c3 = c4 = _ctl1
    sharp = c1.slider("step sharpness", 1.0, 40.0, 20.0, step=1.0,
                      help="How abruptly the FT fail rate jumps at the vref limit. 40 = a hard test limit, 1 = a "
                           "gentle trend. Hard limits are typical in test data.")
    n_noise = c2.slider("noise columns", 0, 20, 4,
                        help="Columns with no signal (like noise_1..4 in m17). A tree ignores them; a model that "
                             "mixes all columns into every unit pays for them.")
    depth = c3.slider("tree depth", 1, 8, 3, help="Number of yes/no questions per path. 3 is enough for one step.")
    n_pts = c4.slider("number of dies", 100, 2000, 400, step=100, help="More data helps the smooth model most.")
    x, yv, xg, fg, p_tree, p_sm, r_tree, r_sm = step_fit(sharp, n_noise, depth, n_pts)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.scatter(x, yv, s=4, alpha=0.25, color="grey", label="dies (noise columns at their own values)")
    ax.plot(xg, fg, "k--", lw=1, label="truth")
    ax.plot(xg, p_tree, color=PARAM_COLORS[0], lw=2, label=f"tree depth {depth} (RMSE {r_tree:.3f})")
    ax.plot(xg, p_sm, color=PARAM_COLORS[1], lw=2, label=f"smooth ReLU model (RMSE {r_sm:.3f})")
    ax.set(xlabel="vref (sd units)", ylabel="FT fail tendency")
    ax.legend(fontsize=8)
    _chart1.pyplot(fig)
    plt.close(fig)
    _notes1.caption("How to read this chart: grey dots are dies, the dashed line is the true fail tendency. Blue = a "
               "regression tree, vermillion = a smooth model built from 200 ReLU units of all columns (the shape "
               "family of an MLP; the lesson trains a real Keras MLP and sees the same). The RMSE in the legend is "
               "measured on 2000 new dies, noise columns included. Sharp steps and many noise columns favour the tree.")
# ---------------------------------------------------------------- step 2
with step_card("Batch normalisation: the live formula and the running statistics", 2):
    _chart2, _ctl2, _notes2 = demo_block("40_tabular_dl_2")
    c1 = c2 = c3 = _ctl2
    xin = c1.slider("pre-activation x of one die", -5.0, 15.0, 6.0, step=0.5,
                    help="The value of one hidden unit for one die, before normalisation.")
    mu_b = c1.slider("batch mean mu_B", -5.0, 10.0, 4.0, step=0.5, help="Mean of this unit over the mini-batch.")
    sd_b = c2.slider("batch sd sigma_B", 0.1, 5.0, 2.0, step=0.1, help="Biased sd of this unit over the batch.")
    gam = c2.slider("gamma (learned scale)", 0.1, 3.0, 1.0, step=0.1,
                    help="Learned scale. Starts at 1. Lets the network undo the normalisation if useful.")
    bet = c3.slider("beta (learned shift)", -3.0, 3.0, 0.0, step=0.1,
                    help="Learned shift; replaces the bias of the preceding Dense layer (use_bias=False).")
    eps = c3.select_slider("epsilon", options=[1e-5, 1e-4, 1e-3, 1e-2, 1e-1], value=1e-3,
                           help="Small number added to the variance against division by zero. Keras default 1e-3.")
    xh = (xin - mu_b) / np.sqrt(sd_b ** 2 + eps)
    yo = gam * xh + bet
    live_equation(
        symbolic=rf"y = {sym('g', r'\gamma', 2)}\,\frac{{x - {sym('mu', r'\mu_B', 0)}}}{{\sqrt{{{sym('s', r'\sigma_B', 1)}^2 + "
                 rf"{sym('e', r'\varepsilon', 4)}}}}} + {sym('b', r'\beta', 3)}",
        substituted=rf"y = {val(gam, '.2f', 2)}\,\frac{{{val(xin, '.2f')} - {val(mu_b, '.2f', 0)}}}{{\sqrt{{{val(sd_b, '.2f', 1)}^2 + "
                    rf"{val(eps, '.0e', 4)}}}}} + {val(bet, '.2f', 3)}",
        result=rf"\hat x = {xh:.3f},\qquad y = {yo:.3f}",
        title="Batch normalisation of one unit, training mode")
    param_legend([(r"\mu_B", "batch mean of the unit", f"{mu_b:.2f}", 0),
                  (r"\sigma_B", "batch standard deviation (1/m)", f"{sd_b:.2f}", 1),
                  (r"\gamma", "learned scale", f"{gam:.2f}", 2),
                  (r"\beta", "learned shift", f"{bet:.2f}", 3),
                  (r"\varepsilon", "numerical safety term", f"{eps:.0e}", 4)])
    c4 = c5 = _ctl2
    rho = c4.select_slider("momentum rho", options=[0.5, 0.8, 0.9, 0.95, 0.99, 0.999], value=0.99,
                           help="Speed of the running mean used at inference. Keras default 0.99; use 0.9 when "
                                "training has only a few hundred batches.")
    n_b = c5.slider("training batches seen", 10, 2000, 300, step=10,
                    help="About (dies / batch size) x epochs. 2000 dies, batch 512, 60 epochs = 240 batches.")
    t = np.arange(n_b + 1)
    run = mu_b * (1 - rho ** t)
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(t, run, color=PARAM_COLORS[0], label=r"running mean $\hat\mu$ (starts at 0)")
    ax.axhline(mu_b, color="k", ls="--", lw=1, label=r"true batch mean $\mu_B$")
    ax.set(xlabel="training batches", ylabel="value")
    ax.legend(fontsize=8)
    _chart2.pyplot(fig)
    plt.close(fig)
    left = rho ** n_b
    st.caption(f"How to read this chart: the running mean after each batch, from its start value 0. After {n_b} "
               f"batches the start value still carries weight rho^t = {left:.3f}. Good: the curve has reached the "
               "dashed line before training ends; otherwise inference uses wrong statistics.")
    if left > 0.05:
        callout("warning", f"The running mean has not converged ({left:.1%} of the start value remains): inference "
                           "will normalise with the wrong statistics. Lower the momentum or train longer.")
# ---------------------------------------------------------------- step 3
_chart3, _ctl3, _notes3 = demo_block("40_tabular_dl_3")
with step_card("Categorical columns: one-hot vs embedding", 3):
    c1, c2, c3 = st.columns(3)
    k = c1.slider("levels k (e.g. probe cards)", 2, 1000, 24, help="Distinct values of the categorical column.")
    rule = min(50, int(np.ceil((k + 1) / 2)))
    d = c2.slider("embedding size d", 1, 64, min(rule, 64),
                  help=f"Length of the vector learned per level. Rule of thumb min(50, ceil((k+1)/2)) = {rule}.")
    h = c3.slider("first hidden layer width h", 8, 256, 64, step=8, help="Units of the first Dense layer.")
    n_oh = (k + 1) * h + h
    n_em = (k + 1) * d + d * h + h
    live_equation(
        symbolic=rf"\text{{one-hot: }}({sym('k', 'k', 0)}+1)\,{sym('h', 'h', 2)} + {sym('h', 'h', 2)}\qquad"
                 rf"\text{{embedding: }}({sym('k', 'k', 0)}+1)\,{sym('d', 'd', 1)} + {sym('d', 'd', 1)}\,{sym('h', 'h', 2)} + {sym('h', 'h', 2)}",
        substituted=rf"({val(k, '.0f', 0)}+1)\cdot{val(h, '.0f', 2)} + {val(h, '.0f', 2)}\qquad"
                    rf"({val(k, '.0f', 0)}+1)\cdot{val(d, '.0f', 1)} + {val(d, '.0f', 1)}\cdot{val(h, '.0f', 2)} + {val(h, '.0f', 2)}",
        result=rf"{n_oh:,}\ \text{{weights}}\quad\text{{vs}}\quad {n_em:,}\ \text{{weights}}".replace(",", r"{,}"),
        title="Weights needed to feed one categorical column into the first layer")
    key_formula(r"\operatorname{Embedding}(c) = E_{c,:} = e_c^\top E,\qquad E \in \mathbb{R}^{(k+1)\times d}",
                "An embedding is a one-hot vector times a learned matrix, computed as a table lookup; row 0 is "
                "reserved for levels never seen in training.")
    st.markdown(f"With $k$ = {k} levels the bottleneck $d$ = {d} forces similar levels close together (in the lesson "
                "the probe-card embedding recovers the true card effects with r about 0.85). "
                + ("At this size one-hot is fine too." if k <= 30 else "At this size the embedding saves most of the weights."))
# ---------------------------------------------------------------- step 4
@st.cache_data
def load_bench():
    if not ASSET.exists():
        return None
    return json.loads(ASSET.read_text())
def screen(p, y_, t):
    rej = p >= t
    return float(rej[y_ == 1].mean()), int((rej & (y_ == 0)).sum()), int((~rej & (y_ == 1)).sum())
with step_card("Honest benchmark: Keras MLP vs gradient boosting on the m17 split (lot F)", 4):
    B = load_bench()
    if B is None:
        callout("warning", "Benchmark asset not found. Run `python scripts/make_m40.py` once (about 1 minute on the GPU).")
    else:
        yE, yF = np.array(B["y_E"]), np.array(B["y_F"])
        names = list(B["models"])
        c1, c2, c3 = st.columns(3)
        ratio = c1.slider("cost ratio escape : overkill", 1, 50, 20,
                          help="How many good dies scrapped (overkill) one shipped bad die (escape) is worth. m17 uses 20.")
        use_E = c2.checkbox("threshold from lot E (honest)", value=True,
                            help="Choose each model's threshold where its cost on lot E is lowest, then judge it on "
                                 "lot F. Untick to set one threshold by hand.")
        t_hand = c3.slider("threshold (when not from lot E)", 0.01, 0.6, 0.1, step=0.01,
                           help="Dies with predicted FT-fail probability at or above it are rejected.")
        grid = np.linspace(0.01, 0.6, 120)
        rows = []
        for nm in names:
            pE, pF = np.array(B["models"][nm]["p_E"]), np.array(B["models"][nm]["p_F"])
            if use_E:
                cost = [ratio * screen(pE, yE, t_)[2] + screen(pE, yE, t_)[1] for t_ in grid]
                t_m = float(grid[int(np.argmin(cost))])
            else:
                t_m = t_hand
            cap, ovk, esc = screen(pF, yF, t_m)
            rows.append({"model": nm, "lot-F AUC": roc_auc_score(yF, pF), "threshold": t_m, "capture": cap,
                         "overkill": ovk, "escapes": esc, f"cost {ratio}*esc + ovk": ratio * esc + ovk})
        tab = pd.DataFrame(rows).set_index("model")
        st.dataframe(tab.round(3), width="stretch")
        st.caption(f"How to read this table: lot F has {len(yF)} dies and {int(yF.sum())} FT fails; rejecting "
                   f"nothing costs {ratio * int(yF.sum())}. AUC judges the whole ranking, the cost one operating "
                   "point. Lower cost is better. Differences of a few dies on one lot are within chance.")
        fig, ax = plt.subplots(figsize=(6.5, 5))
        for i, nm in enumerate(names):
            pF = np.array(B["models"][nm]["p_F"])
            order = np.argsort(-pF)
            tp = np.r_[0, np.cumsum(yF[order]) / yF.sum()]
            fp = np.r_[0, np.cumsum(1 - yF[order]) / (1 - yF).sum()]
            ax.plot(fp, tp, color=PARAM_COLORS[i], label=f"{nm} (AUC {roc_auc_score(yF, pF):.3f})")
            r = tab.loc[nm]
            ax.scatter((r["overkill"]) / (1 - yF).sum(), r["capture"], color=PARAM_COLORS[i], s=60, edgecolors="k", zorder=3)
        ax.plot([0, 1], [0, 1], "k:", lw=1)
        ax.set(xlabel="overkill share (false-positive rate)", ylabel="capture (true-positive rate)")
        ax.legend(fontsize=7, loc="lower right")
        _chart3.pyplot(fig)
        plt.close(fig)
        _notes3.caption("How to read this chart: one ROC curve per model on lot F; the dot marks each model's operating "
                   "point at its threshold. Up and to the left is better. XGBoost has the highest curve; the MLP "
                   "ensemble is close, and at one operating point the costs can tie.")
        callout("info", "Conclusion supported by this benchmark: on about 2000 training dies with 10 columns, "
                        "gradient boosting is at least as good as a regularised Keras MLP, with less tuning and no "
                        "seed variance. It does not show that neural networks never help on test data.")
# ---------------------------------------------------------------- trace
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m40 Deep learning for tabular data", [
        {"concept": r"Inductive bias: steps (trees) vs smooth ramps (MLP)",
         "formula": r"\hat f_{\text{tree}} = \sum_m c_m \mathbb 1[x \in R_m]",
         "ds_role": "Model-family selection",
         "ds_detail": "Decides which family to try first on a table: boosting as the default, the MLP as a "
                      "challenger, judged on the same split.",
         "elec": "Choose the WS->FT screening model",
         "elec_detail": "Data: die-level WS tests with FT pass/fail. Decision: deploy boosting unless the MLP is "
                        "clearly better over several held-out lots. Pitfall: one lot and one seed decide nothing."},
        {"concept": r"Standardisation and batch normalisation",
         "formula": r"y = \gamma\frac{x-\mu_B}{\sqrt{\sigma_B^2+\varepsilon}}+\beta",
         "ds_role": "Feature scaling / trainable neural networks",
         "ds_detail": "Makes gradient descent well conditioned; required for every NN on mixed-unit tables.",
         "elec": "Mixed-unit parametric tests (mV, nA, uV, mA)",
         "elec_detail": "Data: raw PTR columns. Decision: log leakage-type tests, standardise with training lots, "
                        "store the statistics with the model. Pitfall: unscaled inputs give an AUC near 0.5."},
        {"concept": r"Entity embeddings $E_{c,:} = e_c^\top E$",
         "formula": r"d = \min(50, \lceil (k+1)/2\rceil)",
         "ds_role": "Categorical encoding",
         "ds_detail": "Learns a dense vector per level; shares strength across levels; handles high cardinality "
                      "with an 'unknown' row.",
         "elec": "Probe card, tester, site and handler socket effects",
         "elec_detail": "Data: equipment ids per die. Decision: flag cards whose learned effect is high for "
                        "maintenance. Pitfall: rare cards get unreliable rows; group them into 'rare'."},
        {"concept": r"Cost-based threshold and screening metrics",
         "formula": r"\min_t\; c_e\,n_{\text{esc}}(t) + n_{\text{ovk}}(t)",
         "ds_role": "Decision making under asymmetric costs",
         "ds_detail": "Turns probabilities into reject / ship decisions; AUC alone does not say what a screen costs.",
         "elec": "WS reject screen: overkill vs escapes",
         "elec_detail": "Data: model scores on a validation lot. Decision: the threshold, chosen on lot E and "
                        "reported on lot F. Pitfall: choosing it on the test lot is optimistic."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        "1. Build the die-level table (stdf-to-raw-parquet): WS tests + FT target, plus equipment columns.\n"
        "2. Split by lot: train, validation lot (early stopping, threshold), test lot (report once).\n"
        "3. Fit gradient boosting first (m17). Then a Keras MLP 64-32 with BN, dropout 0.2, standardised inputs, "
        "embeddings for high-cardinality columns, early stopping on the validation lot; 3 seeds.\n"
        "4. Compare AUC, capture, overkill and escapes at the validation-lot threshold, over several held-out lots.\n"
        "5. Keep the simpler model unless the MLP wins consistently.")
module_nav("m40_tabular_dl")
