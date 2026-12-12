"""m44 Uncertainty: aleatoric vs epistemic (bootstrap cubics), calibration (reliability diagram, ECE, Brier
decomposition, Platt / isotonic), split conformal with the (n+1) quantile and coverage under lot shift, guard-banding
and the DPPM upper bound, and the deep-ensemble / MC-dropout spread precomputed by scripts/make_m44.py."""
import json
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression, LogisticRegression
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.course_map import module_folder  # noqa: E402
from dslearn.data_m44_m45 import FEATS, trim_curve, trim_truth, ws_ft_lots  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import callout, key_formula, module_nav, page_header, step_card  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402
ASSET = Path(__file__).resolve().parents[2] / module_folder("m44_uncertainty") / "assets" / "ensemble.json"
page_header("m44_uncertainty", "m44 Uncertainty explorer")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "A prediction is only half an answer; the other half is **how sure** it is. Two kinds of uncertainty: "
        "**aleatoric** (the die itself is noisy; more data does not remove it) and **epistemic** (the model does not "
        "know enough, especially far from its training data; more data removes it).\n\n"
        "Tools on this page: **calibration** (does a predicted 3 % FT fail really fail 3 % of the time?), "
        r"**split conformal prediction** (an interval $\hat\mu \pm \hat q$ with a guaranteed coverage "
        r"$\ge 1-\alpha$ when calibration and new dies are exchangeable), its failure under **lot shift**, a "
        "**guard-band** that skips an FT test only when the interval sits inside the spec, and the **upper bound of "
        "a DPPM** figure.\n\n"
        "**Analogy:** a weather forecast of '30 % rain' is calibrated if it rains on 30 % of such days; a conformal "
        "interval is a promise like 'the bus arrives within 5 minutes of the timetable 9 days out of 10', which holds "
        "only while the route does not change.\n\n"
        "**The data here.** `ws_ft_lots`: 24 time-ordered lots x 400 dies, WS tests, a rare FT fail (about 2 %) and "
        "a continuous FT vref (mV) whose noise grows with leakage. Train on old lots, calibrate on middle lots, "
        "test on the newest lots.")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        "1. Step 1: shrink the **data range** -> the epistemic band explodes outside it, the aleatoric noise stays -> "
        "extrapolation is where the model is ignorant.\n"
        r"2. Step 2: raise the **temperature** $T$ above 1 -> the reliability curve flattens and ECE grows; pick "
        "**Platt** -> the curve returns to the diagonal and the AUC does not change.\n"
        r"3. Step 3: set **n_cal** to 9 with $\alpha$ = 0.1 -> $k > n$ and the interval is infinite; raise n_cal -> "
        "coverage concentrates just above 0.9.\n"
        "4. Step 3: add a **lot shift** -> coverage of the old calibration collapses; the per-lot recalibration on the "
        "first wafer restores it.\n"
        "5. Step 4: move **escapes** and **shipped dies** -> the DPPM upper bound; with 0 escapes it is about 3/n.\n"
        "6. Step 5: compare the ensemble and MC-dropout spread as dies move away from the training data.")
use_style()
# ---------------------------------------------------------------- step 1
@st.cache_data
def boot_curves(n: int, noise: float, half_range: float, degree: int):
    rng = np.random.default_rng(0)
    x = np.sort(rng.uniform(-half_range, half_range, n))
    y = trim_truth(x) + rng.normal(0, noise, n)
    xg = np.linspace(-1.6, 1.6, 161)
    C = []
    for _ in range(150):
        i = rng.integers(0, n, n)
        C.append(np.polyval(np.polyfit(x[i], y[i], degree), xg))
    C = np.array(C)
    resid = np.std(y - np.polyval(np.polyfit(x, y, degree), x), ddof=degree + 1)
    return x, y, xg, C.mean(0), C.std(0), resid
with step_card("Aleatoric vs epistemic uncertainty (bootstrap of polynomial fits)", 1):
    _chart1, _ctl1, _notes1 = demo_block("44_uncertainty_1")
    c1 = c2 = c3 = c4 = _ctl1
    n1 = c1.slider("number of dies", 15, 300, 40, step=5, help="More dies shrink the epistemic band, not the noise.")
    noise = c2.slider("noise sd (ppm)", 1.0, 15.0, 6.0, step=0.5, help="Aleatoric noise of each die's trim error.")
    rng_half = c3.slider("data range +-", 0.3, 1.6, 1.0, step=0.1,
                         help="Dies exist only for |x| below this. Outside it the model extrapolates.")
    deg = c4.slider("polynomial degree", 1, 6, 3, help="Model flexibility. 3 fits the true curve; 6 extrapolates wildly.")
    x, y, xg, mu, epi, alea = boot_curves(n1, noise, rng_half, deg)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.scatter(x, y, s=10, color="k", label="dies")
    ax.plot(xg, trim_truth(xg), "k--", lw=1, label="truth")
    ax.fill_between(xg, mu - 2 * epi, mu + 2 * epi, color=PARAM_COLORS[0], alpha=0.35, label="epistemic +-2 sd")
    tot = np.hypot(epi, alea)
    ax.fill_between(xg, mu - 2 * tot, mu + 2 * tot, color=PARAM_COLORS[1], alpha=0.15, label="total +-2 sd")
    ax.set_ylim(trim_truth(xg).min() - 40, trim_truth(xg).max() + 40)
    ax.set(xlabel="trim position x", ylabel="trim error (ppm)")
    ax.legend(fontsize=8)
    _chart1.pyplot(fig)
    plt.close(fig)
    i0, iend = np.argmin(np.abs(xg)), len(xg) - 1
    live_equation(
        symbolic=rf"\sigma^2_{{\text{{total}}}}(x) = {sym('a', r'\sigma^2_{\text{alea}}', 1)} + {sym('e', r'\sigma^2_{\text{epi}}(x)', 0)}",
        substituted=rf"\sigma^2_{{\text{{total}}}}(0) = {val(alea ** 2, '.2f', 1)} + {val(epi[i0] ** 2, '.2f', 0)},\quad"
                    rf"\sigma^2_{{\text{{total}}}}(1.6) = {val(alea ** 2, '.2f', 1)} + {val(epi[iend] ** 2, '.3g', 0)}",
        title="Total predictive variance = noise + model ignorance")
    st.caption("How to read this chart: blue = spread of 150 bootstrap fits (what the model does not know), light "
               "vermillion = that plus the die noise (what a prediction interval must cover). Good: blue is thin where "
               "the dies are; it fans out where there are none.")
# ---------------------------------------------------------------- step 2
@st.cache_resource
def calib_setup():
    df = ws_ft_lots(seed=0)
    X = df[FEATS].to_numpy(float).copy(); X[:, 1] = np.log(X[:, 1])
    lot = df.lot.to_numpy(); y = df.ft_fail.to_numpy()
    tr, ca, te = lot < 12, (lot >= 12) & (lot < 18), lot >= 18
    Z = (X - X[tr].mean(0)) / X[tr].std(0)
    Xf = np.c_[Z, Z[:, 0] ** 2, (df.idd_ws_ma.to_numpy() > 5.45).astype(float)]
    clf = LogisticRegression(max_iter=5000).fit(Xf[tr], y[tr])
    return clf.decision_function(Xf[ca]), y[ca], clf.decision_function(Xf[te]), y[te]
def ece_bins(p, y, bins):
    k = np.clip(np.digitize(p, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)
    rows = [((k == b).sum(), p[k == b].mean(), y[k == b].mean()) for b in range(bins) if (k == b).any()]
    r = pd.DataFrame(rows, columns=["n", "mean_p", "fail_rate"])
    return r, float(np.sum(r.n / len(p) * np.abs(r.fail_rate - r.mean_p)))
def platt(s, y):
    n1 = y.sum(); n0 = len(y) - n1
    T = np.where(y == 1, (n1 + 1) / (n1 + 2), 1 / (n0 + 2))
    A, B = 0.0, np.log((n1 + 1) / (n0 + 1))
    nll = lambda a, b: np.sum(np.logaddexp(0, a * s + b) - T * (a * s + b))
    for _ in range(50):
        p = 1 / (1 + np.exp(-(A * s + B)))
        g = np.array([np.sum((p - T) * s), np.sum(p - T)]); w = p * (1 - p)
        d = np.linalg.solve(np.array([[np.sum(w * s * s), np.sum(w * s)], [np.sum(w * s), np.sum(w)]]), g)
        stp = 1.0
        while nll(A - stp * d[0], B - stp * d[1]) > nll(A, B) and stp > 1e-8:
            stp /= 2
        A, B = A - stp * d[0], B - stp * d[1]
    return A, B
def auc(s, y):
    r = stats.rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
with step_card("Calibration: reliability diagram, ECE, Brier decomposition, Platt and isotonic", 2):
    s_ca, y_ca, s_te, y_te = calib_setup()
    _chart2, _ctl2, _notes2 = demo_block("44_uncertainty_2")
    c1 = c2 = c3 = c4 = _ctl2
    temp = c1.slider("temperature T", 0.3, 4.0, 2.0, step=0.1,
                     help="Divides the model's logit: T > 1 squeezes probabilities toward the middle (under-confident), "
                          "T < 1 pushes them to 0/1 (over-confident). T = 1 is the fitted model.")
    shift = c2.slider("logit shift (prior error)", -3.0, 3.0, 1.5, step=0.25,
                      help="Adds to the logit, like training with class_weight='balanced' (inflates every probability).")
    bins = c3.slider("ECE bins", 3, 20, 10, help="Number of equal-width bins. With rare fails use 5-10 and show the counts.")
    method = c4.radio("recalibration", ["none", "Platt", "isotonic"], index=0,
                      help="Fitted on the calibration lots 12-17, applied to the test lots 18-23.")
    sc_ca, sc_te = s_ca / temp + shift, s_te / temp + shift
    if method == "Platt":
        A, B = platt(sc_ca, y_ca)
        p_te = 1 / (1 + np.exp(-(A * sc_te + B)))
    elif method == "isotonic":
        p_te = IsotonicRegression(out_of_bounds="clip").fit(sc_ca, y_ca).predict(sc_te)
    else:
        p_te = 1 / (1 + np.exp(-sc_te))
    rel_tab, e = ece_bins(p_te, y_te, bins)
    ybar = y_te.mean()
    k = np.clip(np.digitize(p_te, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)
    rel = sum((k == b).sum() * (p_te[k == b].mean() - y_te[k == b].mean()) ** 2 for b in range(bins) if (k == b).any()) / len(y_te)
    res = sum((k == b).sum() * (y_te[k == b].mean() - ybar) ** 2 for b in range(bins) if (k == b).any()) / len(y_te)
    unc = ybar * (1 - ybar)
    bs = float(np.mean((p_te - y_te) ** 2))
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot([0, 1], [0, 1], "k:", lw=1, label="perfect calibration")
    ax.plot(rel_tab.mean_p, rel_tab.fail_rate, "o-", color=PARAM_COLORS[0], label=f"{method}, ECE {e:.3f}")
    for _, r in rel_tab.iterrows():
        ax.annotate(f"n={int(r.n)}", (r.mean_p, r.fail_rate), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set(xlabel="mean predicted FT-fail probability (bin)", ylabel="observed FT fail rate (bin)", xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=8)
    _chart2.pyplot(fig)
    plt.close(fig)
    _notes2.caption("How to read this chart: each dot is one probability bin of the test lots (n = dies in it). Good: dots "
               "on the dotted diagonal. Above it = the model under-states the risk, below it = over-states it.")
    live_equation(
        symbolic=rf"\mathrm{{BS}} = {sym('r', r'\mathrm{{REL}}', 1)} - {sym('s', r'\mathrm{{RES}}', 2)} + {sym('u', r'\mathrm{{UNC}}', 0)}"
                 rf"\;(+\ \text{{within-bin}})",
        substituted=rf"{bs:.5f} \approx {val(rel, '.5f', 1)} - {val(res, '.5f', 2)} + {val(unc, '.5f', 0)} = {rel - res + unc:.5f}",
        result=rf"\mathrm{{ECE}}_{{{bins}}} = {e:.4f},\qquad \mathrm{{AUC}} = {auc(p_te, y_te):.4f}",
        title="Brier score decomposition on the test lots (Murphy 1973)")
    param_legend([(r"\mathrm{REL}", "reliability: distance from the diagonal (calibration fixes it)", f"{rel:.5f}", 1),
                  (r"\mathrm{RES}", "resolution: how well bins separate fail rates (ranking)", f"{res:.5f}", 2),
                  (r"\mathrm{UNC}", r"uncertainty $\bar y(1-\bar y)$, fixed by the data", f"{unc:.5f}", 0)])
    if method == "none" and e > 0.02:
        callout("warning", "Large ECE: these probabilities cannot be used as fail rates (DPPM forecasts, expected cost). "
                           "Recalibrate on held-out lots; the AUC stays the same with Platt.")
# ---------------------------------------------------------------- step 3
@st.cache_data
def conformal_sim(n_cal: int, alpha: float):
    rng = np.random.default_rng(1)
    S = np.abs(rng.standard_t(3, size=(4000, n_cal + 1)))
    k = int(np.ceil((n_cal + 1) * (1 - alpha)))
    if k > n_cal:
        return k, np.ones(4000), np.full(4000, np.inf)
    q = np.sort(S[:, :n_cal], axis=1)[:, k - 1]
    rng2 = np.random.default_rng(2)
    T = np.abs(rng2.standard_t(3, size=(300, 4000)))     # coverage of 300 future dies per calibration draw
    cov = (T <= q[None, :]).mean(0)
    return k, cov, q
@st.cache_data
def shift_cov(shift_mv: float, shift_scale: float, alpha: float):
    d = ws_ft_lots(seed=0, shift_from=18, shift_mv=shift_mv, shift_scale=shift_scale)
    X = d[FEATS].to_numpy(float).copy(); X[:, 1] = np.log(X[:, 1])
    ls, wf, y = d.lot.to_numpy(), d.wafer.to_numpy(), d.ft_vref_mv.to_numpy()
    m = LinearRegression().fit(X[ls < 12], y[ls < 12])
    r = np.abs(y - m.predict(X))
    def q_of(sc):
        n = len(sc); k = int(np.ceil((n + 1) * (1 - alpha)))
        return np.inf if k > n else float(np.sort(sc)[k - 1])
    q_old = q_of(r[(ls >= 12) & (ls < 18)])
    rows = []
    for L in range(12, 24):
        il = ls == L
        fw = il & (wf == wf[il].min())
        rest = il & ~fw
        rows.append((L, float(np.mean(r[rest] <= q_old)), float(np.mean(r[rest] <= q_of(r[fw])))))
    return pd.DataFrame(rows, columns=["lot", "old calibration", "recalibrated on wafer 1"]), q_old
with step_card("Split conformal: the (n+1) quantile, the guarantee, and lot shift", 3):
    _chart3, _ctl3, _notes3 = demo_block("44_uncertainty_3")
    c1 = c2 = _ctl3
    alpha = c1.slider("miscoverage alpha", 0.01, 0.30, 0.10, step=0.01,
                      help="Allowed fraction of dies outside the interval. 0.1 = 90 % intervals; 0.01 for a guard-band.")
    n_cal = c2.slider("calibration dies n_cal", 5, 500, 19,
                      help="Dies held out to compute the residual quantile. Needs n >= 1/alpha - 1; > 500 is comfortable.")
    k, cov, q = conformal_sim(n_cal, alpha)
    live_equation(
        symbolic=rf"k = \left\lceil ({sym('n', 'n', 0)} + 1)(1 - {sym('a', r'\alpha', 1)})\right\rceil,\qquad "
                 rf"\hat q = R_{{(k)}},\qquad P(Y\in C) = \frac{{k}}{{{sym('n', 'n', 0)}+1}}",
        substituted=rf"k = \left\lceil ({val(n_cal, '.0f', 0)} + 1)(1 - {val(alpha, '.2f', 1)})\right\rceil = {k},\qquad "
                    rf"\frac{{{k}}}{{{n_cal + 1}}} = {k / (n_cal + 1):.4f}",
        result=(r"k > n:\ \hat q = \infty\ \text{(too few calibration dies)}" if k > n_cal else
                rf"\text{{simulated mean coverage}} = {cov.mean():.4f}\ \ge 1-\alpha = {1 - alpha:.2f}"),
        title="Finite-sample conformal quantile")
    if k > n_cal:
        callout("warning", f"With {n_cal} calibration dies a {1 - alpha:.0%} interval cannot be guaranteed: the interval "
                           f"is infinite. You need at least {int(np.ceil(1 / alpha - 1))} dies.")
    else:
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.hist(cov, bins=40, color=PARAM_COLORS[0], alpha=0.8)
        ax.axvline(1 - alpha, color=PARAM_COLORS[1], ls="--", label=r"target $1-\alpha$")
        ax.axvline(cov.mean(), color="k", label="mean coverage")
        ax.set(xlabel="coverage of 300 future dies, per calibration draw", ylabel="draws")
        ax.legend(fontsize=8)
        _chart3.pyplot(fig)
        plt.close(fig)
        _notes3.caption("How to read this chart: 4000 independent calibration sets; for each, the share of 300 new dies "
                   "inside the interval. The mean sits at k/(n+1); the spread shrinks as n_cal grows (the guarantee is "
                   "on average over calibration sets).")
    _chart4, _ctl4, _notes4 = demo_block("44_uncertainty_4")
    c3 = c4 = _ctl4
    sh = c3.slider("lot shift after lot 17: FT vref offset (mV)", 0.0, 2.0, 0.8, step=0.1,
                   help="A process change: new lots read higher at FT. Breaks exchangeability with the calibration lots.")
    sc = c4.slider("lot shift: noise growth (x)", 0.0, 1.0, 0.3, step=0.1, help="Extra relative noise in the new lots.")
    tab, q_old = shift_cov(sh, sc, alpha)
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(tab.lot, tab["old calibration"], "o-", color=PARAM_COLORS[1], label="calibrated once on lots 12-17")
    ax.plot(tab.lot, tab["recalibrated on wafer 1"], "s-", color=PARAM_COLORS[2], label="recalibrated on each lot's wafer 1")
    ax.axhline(1 - alpha, color="k", ls="--", lw=1, label=r"target $1-\alpha$")
    ax.axvspan(17.5, 23.5, color="grey", alpha=0.12)
    ax.set(xlabel="lot (time order; grey = after the shift)", ylabel="coverage (wafers 2-4)", ylim=(0, 1.02))
    ax.legend(fontsize=8)
    _chart4.pyplot(fig)
    plt.close(fig)
    _notes4.caption("How to read this chart: coverage of the FT-vref conformal interval per lot. Before the shift both "
               "lines sit near the target (lot-to-lot scatter is normal). After it, the old calibration collapses; "
               "recalibrating on the fully tested first wafer of each lot restores it.")
# ---------------------------------------------------------------- step 4
with step_card("Guard-band and the uncertainty of a DPPM claim", 4):
    _chart5, _ctl5, _notes5 = demo_block("44_uncertainty_5")
    c1 = c2 = c3 = _ctl5
    usl = c1.slider("USL (mV)", 1251.0, 1256.0, 1253.5, step=0.1, help="Upper spec limit of FT vref.")
    sig_m = c1.slider("measurement sd (mV)", 0.05, 1.0, 0.3, step=0.05, help="Repeatability of the FT measurement.")
    beta_ = c1.select_slider("allowed pass prob. at USL", options=[0.001, 0.005, 0.01, 0.05, 0.1], value=0.01,
                             help="Probability that a die exactly at USL still passes the tightened limit.")
    esc = c2.slider("escapes k", 0, 20, 2, help="Bad dies found among the shipped ones (returns, audit).")
    n_ship = c2.select_slider("shipped dies n", options=[1000, 3000, 10000, 30000, 100000, 300000, 1000000], value=30000,
                              help="Dies the DPPM claim is about.")
    conf = c3.select_slider("confidence", options=[0.8, 0.9, 0.95, 0.99], value=0.95,
                            help="One-sided confidence of the upper bound. 95 % is the usual customer requirement.")
    z = stats.norm.ppf(1 - beta_)
    lim = usl - z * sig_m
    key_formula(rf"\text{{test limit}} = \mathrm{{USL}} - z_{{1-\beta}}\,\sigma_m = {usl:.2f} - {z:.3f}\times{sig_m:.2f} = {lim:.3f}\ \text{{mV}}",
                "Tightening the limit by z sigma makes a die exactly at the spec limit pass with probability beta.")
    pu = 1.0 if esc >= n_ship else float(stats.beta.ppf(conf, esc + 1, n_ship - esc))
    live_equation(
        symbolic=rf"p_U = \mathrm{{Beta}}^{{-1}}\!\left({sym('c', r'1-\gamma', 2)};\ {sym('k', 'k', 1)}+1,\ {sym('n', 'n', 0)}-{sym('k', 'k', 1)}\right)",
        substituted=rf"p_U = \mathrm{{Beta}}^{{-1}}\!\left({val(conf, '.2f', 2)};\ {val(esc, '.0f', 1)}+1,\ {val(n_ship, '.0f', 0)}-{val(esc, '.0f', 1)}\right)",
        result=rf"\hat p = {1e6 * esc / n_ship:.1f}\ \text{{DPPM}},\qquad p_U = {1e6 * pu:.1f}\ \text{{DPPM}}",
        title="Exact (Clopper-Pearson) one-sided upper bound of the defect rate")
    target = c3.select_slider("DPPM target", options=[1, 10, 50, 100, 500, 1000], value=100,
                              help="The claim you want to prove with zero escapes.")
    n_need = int(np.ceil(np.log(1 - conf) / np.log(1 - target * 1e-6)))
    st.markdown(f"To claim **< {target} DPPM** at {conf:.0%} confidence with **zero** escapes you need **{n_need:,}** "
                f"dies (rule of three: about {-np.log(1 - conf) / (target * 1e-6):,.0f}).")
    ns = np.unique(np.logspace(3, 6.3, 60).astype(int))
    fig, ax = plt.subplots(figsize=(8, 3))
    for kk, ci_ in zip([0, 2, 5], [0, 1, 3]):
        ax.loglog(ns, [1e6 * stats.beta.ppf(conf, kk + 1, n - kk) for n in ns], color=PARAM_COLORS[ci_], label=f"k = {kk}")
    ax.axhline(target, color="k", ls=":", lw=1, label="target")
    ax.scatter([n_ship], [1e6 * pu], color="k", zorder=3, label="your point")
    ax.set(xlabel="shipped dies n", ylabel="DPPM upper bound")
    ax.legend(fontsize=8)
    _chart5.pyplot(fig)
    plt.close(fig)
    _notes5.caption("How to read this chart: the upper bound of the defect rate vs the number of shipped dies, for 0, 2 "
               "and 5 escapes. A DPPM claim is proven when the bound is below the target line.")
# ---------------------------------------------------------------- step 5
@st.cache_data
def load_ens():
    return json.loads(ASSET.read_text()) if ASSET.exists() else None
with step_card("Deep ensemble vs MC dropout: spread away from the training data (Keras, precomputed)", 5):
    E = load_ens()
    if E is None:
        callout("warning", "Asset not found. Run `python scripts/make_m44.py` once (about 1 minute on the GPU).")
    else:
        _chart6, _ctl6, _notes6 = demo_block("44_uncertainty_6")
        rate = _ctl6.radio("dropout rate", list(E["rates"]), index=1, horizontal=True,
                        help="Dropout rate of both the ensemble members and the MC-dropout passes. MC spread grows with it.")
        R = E["rates"][rate]
        fig, ax = plt.subplots(figsize=(8, 3.2))
        ax.plot(E["shifts"], R["ens_sd"], "o-", color=PARAM_COLORS[0], label="5-seed deep ensemble sd")
        ax.plot(E["shifts"], R["mc_sd"], "s-", color=PARAM_COLORS[1], label="MC dropout sd (30 passes)")
        ax.axhline(R["aleatoric"], color="k", ls="--", lw=1, label="aleatoric sd (residual)")
        ax.set(xlabel="distance from the training data (vref and Idd shifted by this many sd)", ylabel="sd of the prediction (mV)")
        ax.legend(fontsize=8)
        _chart6.pyplot(fig)
        plt.close(fig)
        _notes6.caption(f"How to read this chart: at distance 0 (normal dies) both spreads are far below the die noise; far "
                   f"from the data they grow. They flag unusual dies, but are not calibrated intervals. Trained on: "
                   f"{E['device']}.")
# ---------------------------------------------------------------- trace
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m44 Uncertainty", [
        {"concept": "Calibration (Platt, isotonic, ECE)",
         "formula": r"\tilde p = \sigma(A s + B)",
         "ds_role": "Probability calibration",
         "ds_detail": "Makes predicted probabilities usable as frequencies for cost, expected-fail and DPPM forecasts.",
         "elec": "Expected FT fallout per lot from WS scores",
         "elec_detail": "Data: WS screen scores + FT outcome on held-out lots. Decision: lot-level fallout forecast and "
                        "cost threshold. Pitfall: calibrating on training lots or after class balancing without recalibration."},
        {"concept": "Split conformal / CQR",
         "formula": r"\hat q = R_{(\lceil (n+1)(1-\alpha)\rceil)}",
         "ds_role": "Distribution-free prediction intervals",
         "ds_detail": "Wraps any regressor in an interval with guaranteed marginal coverage under exchangeability.",
         "elec": "Guard-band / skip an FT test from WS",
         "elec_detail": "Data: WS tests and the FT parameter on a calibration set. Decision: skip FT when the interval "
                        "is inside the spec. Pitfall: process change; recalibrate on the first wafer of each lot."},
        {"concept": "Cluster bootstrap",
         "formula": r"\text{resample lots}",
         "ds_role": "Honest confidence intervals of metrics",
         "ds_detail": "Uses the lot as the independent unit, since dies of a lot share its effect.",
         "elec": "CI of capture / AUC of a screen",
         "elec_detail": "Data: per-die scores grouped by lot. Decision: whether a screen's capture is good enough. "
                        "Pitfall: a die-level bootstrap is too narrow."},
        {"concept": "Clopper-Pearson upper bound",
         "formula": r"p_U = \mathrm{Beta}^{-1}(1-\gamma; k+1, n-k)",
         "ds_role": "Uncertainty of a rare-event rate",
         "ds_detail": "Exact binomial bound; the rule of three for zero events.",
         "elec": "DPPM claim to the customer",
         "elec_detail": "Data: escapes and shipped dies. Decision: whether a DPPM target is proven. Pitfall: quoting "
                        "the point estimate 0 DPPM."},
    ])
module_nav("m44_uncertainty")
