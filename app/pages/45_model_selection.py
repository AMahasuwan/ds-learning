"""m45 Model selection: bias-variance on polynomial degree, AIC / BIC live, grid vs random search, the one-SE rule,
and the WS->FT screen choice (logistic, tree, boosting, MLP) on lot-grouped CV with a live cost ratio, corrected
resampled t-test, McNemar and the paired lot bootstrap. CV scores are precomputed by scripts/make_m45.py."""
import json
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.course_map import module_folder  # noqa: E402
from dslearn.data_m44_m45 import trim_curve, trim_truth  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import callout, key_formula, module_nav, page_header, step_card  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402
ASSET = Path(__file__).resolve().parents[2] / module_folder("m45_model_selection") / "assets" / "cv_benchmark.json"
page_header("m45_model_selection", "m45 Model selection explorer")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "Model selection answers three questions: **how complex** should the model be, **how to search** its knobs, "
        "and **is model A really better than model B**, judged by what the screen costs, not by AUC alone.\n\n"
        r"Complexity: a simple model is **biased**, a flexible one has **variance**. **AIC** $= -2\ell + 2k$ estimates "
        r"the out-of-sample log-likelihood; **BIC** $= -2\ell + k\log n$ approximates the Bayesian evidence and picks "
        "smaller models. For models without a likelihood (trees, boosting), use lot-grouped cross-validation with the "
        "**one-standard-error rule**.\n\n"
        "Search: **random search** beats a grid when only a few knobs matter; **successive halving** and **Bayesian "
        "optimisation** spend the budget on promising settings.\n\n"
        "Comparison: CV folds share training data, so a plain t-test is too confident; the **Nadeau-Bengio corrected "
        "t-test**, **McNemar** and a **paired lot bootstrap** are honest.\n\n"
        "**Analogy:** choosing a supplier by one lucky delivery is the winner's curse; you want several lots, a fair "
        "comparison on the same lots, and the total cost, not one quality number.\n\n"
        "**The data here.** `trim_curve` (a 1-D trim-error curve) and `ws_ft_lots(seed=1)`: 24 lots x 400 dies, 2.3 % "
        "FT fails with a nonlinear rule. The four screens were scored once on 6 lot-grouped folds by `scripts/make_m45.py`.")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        "1. Step 1: move the **degree** from 1 to 12 -> bias falls, variance rises; the test error is lowest in between.\n"
        "2. Step 2: raise **n** -> the BIC penalty log n grows, so BIC stays at a small degree while AIC may wander up.\n"
        "3. Step 3: add **unimportant knobs** -> the grid wastes trials on them, random search does not.\n"
        "4. Step 4: change the **cost ratio** -> the cost ranking of the four screens; compare two models with the "
        "naive and the corrected t-test, McNemar and the lot bootstrap.\n"
        "5. Step 4: tick **one-SE tie-break** -> the simplest model within one SE of the best is recommended.")
use_style()
# ---------------------------------------------------------------- step 1
@st.cache_data
def bias_variance(n: int, noise: float):
    xg = np.linspace(-0.95, 0.95, 60)
    P = {d: [] for d in range(1, 13)}
    for s in range(150):
        x, y = trim_curve(n=n, noise_sd=noise, seed=100 + s)
        for d in P:
            P[d].append(np.polyval(np.polyfit(x, y, d), xg))
    rows = []
    for d, v in P.items():
        v = np.array(v)
        rows.append((d, np.mean((v.mean(0) - trim_truth(xg)) ** 2), np.mean(v.var(0))))
    return pd.DataFrame(rows, columns=["degree", "bias2", "variance"])
with step_card("Occam and the bias-variance trade-off (150 simulated datasets)", 1):
    _chart1, _ctl1, _notes1 = demo_block("45_model_selection_1")
    c1 = c2 = c3 = _ctl1
    n_bv = c1.slider("dies per dataset", 15, 200, 30, step=5, help="More dies lower the variance, so a higher degree pays off.")
    noise = c2.slider("noise sd (ppm)", 1.0, 15.0, 6.0, step=0.5, help="Die noise; also the floor of the test error.")
    deg = c3.slider("degree to inspect", 1, 12, 3, help="Model complexity: number of coefficients minus one.")
    bv = bias_variance(n_bv, noise)
    bv["test"] = noise ** 2 + bv.bias2 + bv.variance
    r = bv[bv.degree == deg].iloc[0]
    live_equation(
        symbolic=rf"\mathbb E(y_0-\hat f)^2 = {sym('s', r'\sigma^2', 7)} + {sym('b', r'\mathrm{{bias}}^2', 0)} + {sym('v', r'\mathrm{{Var}}', 1)}",
        substituted=rf"{r.test:.2f} = {val(noise ** 2, '.2f', 7)} + {val(r.bias2, '.3g', 0)} + {val(r.variance, '.3g', 1)}",
        result=rf"\text{{best degree}} = {int(bv.degree[bv.test.idxmin()])}",
        title=f"Expected test error at degree {deg}")
    fig, ax = plt.subplots(figsize=(8, 3.3))
    ax.semilogy(bv.degree, bv.bias2, "o-", color=PARAM_COLORS[0], label="bias$^2$")
    ax.semilogy(bv.degree, bv.variance, "o-", color=PARAM_COLORS[1], label="variance")
    ax.semilogy(bv.degree, bv.test, "ko-", label="expected test MSE")
    ax.axvline(deg, color="grey", ls=":")
    ax.set(xlabel="polynomial degree", ylabel="squared error (log)")
    ax.legend(fontsize=8)
    _chart1.pyplot(fig)
    plt.close(fig)
    _notes1.caption("How to read this chart: bias falls and variance rises with the degree; their sum plus the noise is the "
               "error on new dies. Good choice: the bottom of the black curve.")
# ---------------------------------------------------------------- step 2
with step_card("AIC and BIC on one sample (the Gaussian likelihood of m04)", 2):
    _chart2, _ctl2, _notes2 = demo_block("45_model_selection_2")
    c1 = c2 = _ctl2
    n_ic = c1.slider("sample size n", 12, 400, 40, step=4, help="BIC's penalty per parameter is log n; AIC's is 2.")
    seed_ic = c2.slider("sample seed", 0, 20, 0, help="A different random sample of dies.")
    x, y = trim_curve(n=n_ic, noise_sd=6.0, seed=seed_ic)
    rows = []
    for d in range(1, min(11, n_ic - 3)):
        rss = np.sum((y - np.polyval(np.polyfit(x, y, d), x)) ** 2)
        ll = -n_ic / 2 * (np.log(2 * np.pi * rss / n_ic) + 1)
        rows.append((d, -2 * ll + 2 * (d + 1), -2 * ll + (d + 1) * np.log(n_ic), ll))
    ic = pd.DataFrame(rows, columns=["degree", "AIC", "BIC", "loglik"])
    da, db = int(ic.degree[ic.AIC.idxmin()]), int(ic.degree[ic.BIC.idxmin()])
    ra = ic[ic.degree == da].iloc[0]
    live_equation(
        symbolic=rf"\mathrm{{AIC}} = -2{sym('l', r'\ell', 0)} + 2{sym('k', 'k', 1)},\qquad \mathrm{{BIC}} = -2{sym('l', r'\ell', 0)} + {sym('k', 'k', 1)}\log {sym('n', 'n', 2)}",
        substituted=rf"\mathrm{{AIC}}_{{d={da}}} = -2\,{val(ra.loglik, '.2f', 0)} + 2\cdot{val(da + 1, '.0f', 1)} = {ra.AIC:.2f},\quad "
                    rf"\log {val(n_ic, '.0f', 2)} = {np.log(n_ic):.2f}",
        result=rf"\text{{AIC picks degree }}{da},\quad\text{{BIC picks degree }}{db}",
        title="Information criteria (smaller is better)")
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(ic.degree, ic.AIC - ic.AIC.min(), "o-", color=PARAM_COLORS[0], label="AIC - min")
    ax.plot(ic.degree, ic.BIC - ic.BIC.min(), "s-", color=PARAM_COLORS[1], label="BIC - min")
    ax.set(xlabel="polynomial degree", ylabel="criterion minus its minimum")
    ax.legend(fontsize=8)
    _chart2.pyplot(fig)
    plt.close(fig)
    _notes2.caption("How to read this chart: each curve's minimum is that criterion's choice. Differences below about 2 "
               "are not meaningful. BIC punishes extra coefficients harder once n > 7.")
# ---------------------------------------------------------------- step 3
_chart3, _ctl3, _notes3 = demo_block("45_model_selection_3")
with step_card("Grid vs random search (Bergstra & Bengio): only one knob really matters", 3):
    c1, c2 = st.columns(2)
    side = c1.slider("trials per knob axis (grid side)", 2, 8, 3,
                     help="A 2-knob grid with side s costs s^2 trials but tries only s values of each knob.")
    n_dims = c2.slider("number of knobs searched", 2, 6, 2,
                       help="With more knobs a grid of the same budget tries even fewer values of the important one.")
    N = side ** 2
    g_side = max(1, int(np.floor(N ** (1 / n_dims) + 1e-9)))
    rng = np.random.default_rng(0)
    bg, br = [], []
    for _ in range(1500):
        a0 = rng.uniform()
        g = (np.arange(g_side) + 0.5) / g_side
        bg.append(np.min(50 * (g - a0) ** 2)); br.append(np.min(50 * (rng.uniform(0, 1, N) - a0) ** 2))
    q = 0.05
    live_equation(
        symbolic=rf"P(\text{{a trial in the best }}{sym('q', 'q', 0)}) = 1 - (1-{sym('q', 'q', 0)})^{{{sym('N', 'N', 1)}}}",
        substituted=rf"1 - (1-{val(q, '.2f', 0)})^{{{val(N, '.0f', 1)}}} = {1 - (1 - q) ** N:.3f}",
        result=rf"\text{{grid tries }}{g_side}\text{{ values of the important knob, random tries }}{N}",
        title=f"Budget {N} trials over {n_dims} knobs")
    st.dataframe(pd.DataFrame({"search": ["grid", "random"], "distinct values of the important knob": [g_side, N],
                               "mean best loss (1500 repeats)": [np.mean(bg), np.mean(br)]}).round(4), width="stretch", hide_index=True)
    st.caption("How to read this table: lower loss is better. The grid's loss depends only on how many distinct values "
               "of the important knob it tries; random search tries a new value with every trial.")
# ---------------------------------------------------------------- step 4
@st.cache_data
def load_bench():
    return json.loads(ASSET.read_text()) if ASSET.exists() else None
def cost_at(p, y, t, ratio):
    rej = p >= t
    return ratio * np.sum(~rej & (y == 1)) + np.sum(rej & (y == 0))
with step_card("Pick the WS->FT screen: lot-grouped CV, cost, and honest comparison tests", 4):
    B = load_bench()
    if B is None:
        callout("warning", "Asset not found. Run `python scripts/make_m45.py` once (about 1 minute).")
    else:
        y, lot = np.array(B["y"]), np.array(B["lot"])
        fold = lot % 6
        names = list(B["oof"])
        c1, c2, c3 = st.columns(3)
        ratio = c1.slider("cost ratio escape : overkill", 1, 100, 20,
                          help="Cost of one shipped bad die in scrapped good dies. 20 is the course default.")
        mA = c2.selectbox("model A", names, index=names.index("boosting"), help="First model of the paired comparison.")
        mB = c3.selectbox("model B", names, index=names.index("mlp"), help="Second model of the paired comparison.")
        one_se = _ctl3.checkbox("one-SE tie-break (prefer the simpler model)", value=True,
                             help="Simplicity order: logistic < tree < boosting < mlp. Pick the simplest within one SE of the best.")
        rows, per_fold, dec = [], {}, {}
        for k in names:
            p = np.array(B["oof"][k])
            costs, d_all = [], np.zeros(len(y), bool)
            for f in range(6):
                trn = fold != f
                thr_lots = np.unique(lot[trn])[-4:]
                th = np.isin(lot, thr_lots)
                grid = np.unique(np.quantile(p[th], np.linspace(0.5, 0.999, 80)))
                t = grid[int(np.argmin([cost_at(p[th], y[th], g, ratio) for g in grid]))]
                te = fold == f
                costs.append(cost_at(p[te], y[te], t, ratio)); d_all[te] = p[te] >= t
            per_fold[k], dec[k] = np.array(costs, float), d_all
            r_auc = np.mean([stats.mannwhitneyu(p[(fold == f) & (y == 1)], p[(fold == f) & (y == 0)]).statistic
                             / ((y[fold == f] == 1).sum() * (y[fold == f] == 0).sum()) for f in range(6)])
            rows.append({"model": k, "mean fold AUC": r_auc, "mean fold cost": np.mean(costs),
                         "SE": np.std(costs, ddof=1) / np.sqrt(6)})
        tab = pd.DataFrame(rows).set_index("model").sort_values("mean fold cost")
        st.dataframe(tab.round(3), width="stretch")
        best = tab.index[0]
        order = ["logistic", "tree", "boosting", "mlp"]
        lim = tab.loc[best, "mean fold cost"] + tab.loc[best, "SE"]
        pick = next(m for m in order if m in tab.index and tab.loc[m, "mean fold cost"] <= lim) if one_se else best
        st.caption(f"How to read this table: cost per held-out fold (about 1600 dies, threshold chosen on the 4 newest "
                   f"training lots). Lowest cost: **{best}**. Recommended: **{pick}**"
                   + (" (simplest within one SE)." if one_se else "."))
        d = per_fold[mA] - per_fold[mB]
        J, rho = 6, 1600 / 8000
        sd_ = d.std(ddof=1) if d.std(ddof=1) > 0 else 1e-9
        t_n = d.mean() / (sd_ / np.sqrt(J))
        t_c = d.mean() / np.sqrt((1 / J + rho) * sd_ ** 2)
        live_equation(
            symbolic=rf"t = \frac{{\bar d}}{{\sqrt{{\left(\frac1{{{sym('J', 'J', 0)}}} + {sym('r', r'\frac{n_{test}}{n_{train}}', 1)}\right)s_d^2}}}}",
            substituted=rf"t = \frac{{{val(d.mean(), '.1f')}}}{{\sqrt{{\left(\frac1{{{val(J, '.0f', 0)}}} + {val(rho, '.2f', 1)}\right){val(sd_, '.1f')}^2}}}}",
            result=rf"t_{{\text{{corrected}}}} = {t_c:.2f}\ (p = {2 * stats.t.sf(abs(t_c), J - 1):.3f}),\qquad "
                   rf"t_{{\text{{naive}}}} = {t_n:.2f}\ (p = {2 * stats.t.sf(abs(t_n), J - 1):.3f})",
            title=f"Nadeau-Bengio corrected resampled t-test, cost of {mA} minus {mB} per fold")
        param_legend([("J", "number of train/test splits (folds)", f"{J}", 0),
                      (r"n_{test}/n_{train}", "overlap correction: test size over training size", f"{rho:.2f}", 1)])
        okA, okB = dec[mA] == (y == 1), dec[mB] == (y == 1)
        b_, c_ = int(np.sum(okA & ~okB)), int(np.sum(~okA & okB))
        p_mc = min(1.0, 2 * stats.binom.cdf(min(b_, c_), b_ + c_, 0.5)) if b_ + c_ > 0 else 1.0
        key_formula(rf"p_{{\text{{McNemar}}}} = \min\{{1,\ 2P(\mathrm{{Bin}}(b+c, \tfrac12) \le \min(b,c))\}},\quad b={b_},\ c={c_},\ p={p_mc:.3g}",
                    f"b = dies {mA} decides correctly and {mB} wrongly; c = the reverse (out-of-fold decisions). "
                    "It counts every die equally, so it ignores that an escape costs more than an overkill.")
        lots_u = np.unique(lot)
        cl = {m: np.array([ratio * np.sum(~dec[m][lot == L] & (y[lot == L] == 1)) + np.sum(dec[m][lot == L] & (y[lot == L] == 0))
                           for L in lots_u]) for m in (mA, mB)}
        rng = np.random.default_rng(0)
        diff = cl[mA] - cl[mB]
        boot = np.array([diff[rng.integers(0, len(lots_u), len(lots_u))].sum() for _ in range(2000)])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.hist(boot, bins=40, color=PARAM_COLORS[2], alpha=0.8)
        ax.axvline(0, color="k", ls="--", lw=1)
        ax.axvline(diff.sum(), color=PARAM_COLORS[1], label=f"observed {diff.sum():.0f}")
        ax.set(xlabel=f"total cost {mA} minus {mB} (lots resampled)", ylabel="bootstrap resamples")
        ax.legend(fontsize=8)
        _chart3.pyplot(fig)
        plt.close(fig)
        _notes3.caption(f"How to read this chart: 2000 resamples of the 24 lots. 95 % CI [{lo:.0f}, {hi:.0f}]. If it "
                   "contains 0 (dashed line), the two screens are not distinguishable on these lots.")
        if lo <= 0 <= hi:
            callout("info", f"{mA} and {mB} are statistically tied here: choose by simplicity, run time and maintenance.")
        else:
            callout("success", f"{'B = ' + mB if diff.sum() > 0 else 'A = ' + mA} is cheaper on these lots, robustly over lot resamples.")
# ---------------------------------------------------------------- trace
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m45 Model selection", [
        {"concept": "AIC / BIC", "formula": r"-2\ell + 2k,\ -2\ell + k\log n",
         "ds_role": "Complexity control for likelihood models",
         "ds_detail": "Chooses the number of terms without a hold-out; AIC for prediction, BIC for the true model.",
         "elec": "Number of terms in a trim / temperature fit",
         "elec_detail": "Data: per-die trim curve. Decision: polynomial degree used in the trim algorithm. Pitfall: "
                        "AIC on non-likelihood models (trees)."},
        {"concept": "Random search, halving, BO", "formula": r"1-(1-q)^N",
         "ds_role": "Hyperparameter search",
         "ds_detail": "Spends the tuning budget where it matters; always inside lot-grouped CV.",
         "elec": "Tune the WS->FT boosting screen",
         "elec_detail": "Data: WS tests with FT outcome by lot. Decision: depth / learning rate. Pitfall: reporting "
                        "the best search score (winner's curse)."},
        {"concept": "Corrected t, McNemar, lot bootstrap",
         "formula": r"t = \bar d / \sqrt{(1/J + n_{te}/n_{tr}) s_d^2}",
         "ds_role": "Statistical model comparison",
         "ds_detail": "Says whether an advantage survives fold overlap and lot-to-lot variation.",
         "elec": "Replace the production screen?",
         "elec_detail": "Data: per-fold and per-lot costs of both screens. Decision: switch only if the gain is robust. "
                        "Pitfall: a naive t-test on CV folds."},
        {"concept": "Cost-based selection", "formula": r"20\,n_{esc} + n_{ovk}",
         "ds_role": "Decision under asymmetric costs",
         "ds_detail": "Ranks models at their operating threshold, not by AUC.",
         "elec": "Overkill vs escapes of a WS reject screen",
         "elec_detail": "Data: held-out lot scores. Decision: model and threshold. Pitfall: choosing the threshold on "
                        "the test lots."},
    ])
module_nav("m45_model_selection")
