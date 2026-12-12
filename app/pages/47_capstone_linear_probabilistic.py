"""m47 Capstone: linear & probabilistic models on the shared WS->FT screening problem (dslearn/capstone.py).
Why plain logistic regression fails (the vth ring and the leakage-AND-contact corner), how engineered features,
splines and products fix it, elastic net, the GLM view, naive Bayes / LDA / QDA, a Bayesian (Laplace) logistic,
and the cost threshold with calibration, per-lot metrics and a lot bootstrap. All fits are cached."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, PolynomialFeatures, SplineTransformer, StandardScaler
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn import capstone as C  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import callout, key_formula, module_nav, page_header, step_card  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402
MID = "m47_capstone_linear_probabilistic"
page_header(MID, "m47 Capstone: linear & probabilistic models")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "The shared screening problem of m46 (reject dies at wafer sort so that 20 x escapes + overkill is "
        "lowest on new lots), solved with the **linear and probabilistic family**: logistic regression (m09), "
        "elastic net (m08), the GLM view (m10), naive Bayes (m11), LDA/QDA (m12) and a Bayesian logistic (m26). "
        "The lesson: plain logistic regression fails here, not because the algorithm is weak but because its "
        "inputs are wrong. FT fails sit in a **ring** of the two threshold voltages and in an **AND corner** of "
        "leakage and contact resistance; four engineered columns turn the same model from AP 0.08 into AP 0.48.\n\n"
        "**Analogy:** a straight ruler cannot trace a circle, but a ruler on graph paper with a squared scale can. "
        "The model stays a ruler; we change the paper.")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        "1. Step 1: switch between **linear** and **ring** inputs on the vth plane -> see why the line fails.\n"
        "2. Step 2: change the **spline knots** and the test -> the fitted curve of one test.\n"
        "3. Step 3: move the **elastic-net strength** -> which tests survive.\n"
        "4. Step 4: read the **GLM table** (odds ratios, z values).\n"
        "5. Step 5: compare **naive Bayes, LDA, QDA**.\n"
        "6. Step 6: move the **prior sd** of the Bayesian logistic -> credible intervals and per-die uncertainty.\n"
        "7. Step 7: pick a model and a **threshold** -> cost, DPPM, calibration, per lot, lot-bootstrap interval.\n"
        "8. Step 8: the leaderboard against the m46 baselines.")
use_style()
F = list(C.WS_TESTS)
IDX = {c: i for i, c in enumerate(F)}
PRE_NAMES = F + ["miss_gain_db", "miss_psrr_db", "miss_inl_lsb"]
ENG_NAMES = PRE_NAMES + ["vth_n^2", "vth_p^2", "leak*rcont", "AND hinge"]
def physics_features(Z):
    Z = np.asarray(Z, float)
    n, p = Z[:, IDX["vth_n_mv"]], Z[:, IDX["vth_p_mv"]]
    l, r = Z[:, IDX["ileak_vdd_na"]], Z[:, IDX["rcont_ohm"]]
    return np.c_[Z, n ** 2, p ** 2, l * r, np.maximum(l - 1.0, 0) * np.maximum(r - 0.5, 0)]
class LaplaceLogit(ClassifierMixin, BaseEstimator):
    """Bayesian logistic regression, Laplace approximation, probit predictive (same as the lesson)."""
    def __init__(self, prior_sd=1.0, n_iter=50):
        self.prior_sd = prior_sd
        self.n_iter = n_iter
    def fit(self, X, y):
        A = np.c_[np.ones(len(X)), np.asarray(X, float)]
        y = np.asarray(y, float)
        prec = np.r_[0.0, np.full(A.shape[1] - 1, 1 / self.prior_sd ** 2)]
        w = np.zeros(A.shape[1])
        for _ in range(self.n_iter):
            q = 1 / (1 + np.exp(-A @ w))
            H = (A * (q * (1 - q))[:, None]).T @ A + np.diag(prec)
            step = np.linalg.solve(H, A.T @ (y - q) - prec * w)
            w = w + step
            if np.abs(step).max() < 1e-10:
                break
        q = 1 / (1 + np.exp(-A @ w))
        self.w_, self.cov_ = w, np.linalg.inv((A * (q * (1 - q))[:, None]).T @ A + np.diag(prec))
        self.classes_ = np.array([0, 1])
        return self
    def predict_proba(self, X):
        A = np.c_[np.ones(len(X)), np.asarray(X, float)]
        s2 = np.einsum("ij,jk,ik->i", A, self.cov_, A)
        q = 1 / (1 + np.exp(-(A @ self.w_) / np.sqrt(1 + np.pi * s2 / 8)))
        return np.c_[1 - q, q]
def lot_bootstrap(y, p, t, lots, wafers, n_boot=200, seed=47):
    rng = np.random.default_rng(seed)
    ul = np.unique(lots)
    ws = {l: [np.flatnonzero(wafers == w) for w in np.unique(wafers[lots == l])] for l in ul}
    aps, costs = [], []
    for _ in range(n_boot):
        idx = np.concatenate([ws[l][k] for l in rng.choice(ul, len(ul)) for k in rng.integers(0, len(ws[l]), len(ws[l]))])
        yy, pp = y[idx], p[idx]
        aps.append(average_precision_score(yy, pp) if 0 < yy.sum() < len(yy) else np.nan)
        rej = pp >= t
        costs.append(C.COST_ESCAPE * np.sum(~rej & (yy == 1)) + np.sum(rej & (yy == 0)))
    return np.array(aps), np.array(costs, float)
@st.cache_data
def data():
    return C.get_train(), C.get_val()
tr, va = data()
ytr, yv = tr[C.TARGET].to_numpy(), va[C.TARGET].to_numpy()
PRE = lambda: C.make_preprocessor(F)  # noqa: E731
# hyperparameters = the lot-CV choices of the lesson (tuned on the train lots only)
MODELS = {
    "plain logistic": lambda: make_pipeline(PRE(), LogisticRegression(C=0.01, max_iter=3000)),
    "logistic + physics features": lambda: make_pipeline(PRE(), FunctionTransformer(physics_features), LogisticRegression(C=0.03, max_iter=3000)),
    "spline logistic (GAM-style)": lambda: make_pipeline(PRE(), SplineTransformer(n_knots=4, degree=3), LogisticRegression(C=1.0, max_iter=3000)),
    "logistic poly2 (all pairs)": lambda: make_pipeline(PRE(), PolynomialFeatures(2, include_bias=False), LogisticRegression(C=0.01, max_iter=3000)),
    "elastic-net logistic": lambda: make_pipeline(PRE(), FunctionTransformer(physics_features), StandardScaler(),
                                                  LogisticRegression(C=0.1, l1_ratio=0.5, solver="saga", max_iter=2000, tol=1e-4)),
    "GLM binomial (physics)": lambda: make_pipeline(PRE(), FunctionTransformer(physics_features), StandardScaler(),
                                                    LogisticRegression(penalty=None, max_iter=20000, tol=1e-8)),
    "Gaussian naive Bayes": lambda: make_pipeline(PRE(), GaussianNB()),
    "LDA": lambda: make_pipeline(PRE(), LinearDiscriminantAnalysis()),
    "QDA": lambda: make_pipeline(PRE(), QuadraticDiscriminantAnalysis(reg_param=0.1)),
    "Bayesian logistic (Laplace)": lambda: make_pipeline(PRE(), FunctionTransformer(physics_features), StandardScaler(), LaplaceLogit(prior_sd=0.3)),
}
@st.cache_resource
def fitted():
    out = {}
    for name, mk in MODELS.items():
        m = mk().fit(tr[F], ytr)
        p = m.predict_proba(va[F])[:, 1]
        out[name] = (m, p, C.choose_threshold(yv, p))
    return out
FIT = fitted()
@st.cache_data
def preprocessed():
    pre = PRE().fit(tr[F])
    return pre.transform(tr[F]), pre.transform(va[F])
Ztr, Zva = preprocessed()
# ---------------------------------------------------------------- step 1
@st.cache_resource
def vth_models():
    j = [IDX["vth_n_mv"], IDX["vth_p_mv"]]
    X = Ztr[:, j]
    lin = LogisticRegression(max_iter=2000).fit(X, ytr)
    ring = LogisticRegression(max_iter=2000).fit(np.c_[X, X ** 2], ytr)
    return lin, ring
with step_card("Why plain logistic fails: the vth ring", 1):
    _chart1, _ctl1, _notes1 = demo_block("47_capstone_linear_probabilistic_1")
    mode = _ctl1.radio("inputs of a 2-test logistic model", ["linear: z_n, z_p", "ring: z_n, z_p, z_n^2, z_p^2"], horizontal=True,
                    help="Same algorithm; the second version also receives the squared values.")
    lin, ring = vth_models()
    g = np.linspace(-3.5, 3.5, 120)
    G1, G2 = np.meshgrid(g, g)
    Xg = np.c_[G1.ravel(), G2.ravel()]
    if mode.startswith("linear"):
        w0, (w1, w2) = lin.intercept_[0], lin.coef_[0]
        P = lin.predict_proba(Xg)[:, 1]
        live_equation(rf"\log\frac{{p}}{{1-p}} = {sym('a', 'w_0', 0)} + {sym('b', 'w_n', 1)} z_n + {sym('c', 'w_p', 2)} z_p",
                      rf"\log\frac{{p}}{{1-p}} = {val(w0, '.2f', 0)} + {val(w1, '.3f', 1)} z_n + {val(w2, '.3f', 2)} z_p",
                      result=r"\text{a plane: the risk can only rise in one direction}", title="2-test logistic on the train lots")
        param_legend([("w_0", "intercept (log-odds at the centre)", f"{w0:.2f}", 0), ("w_n", "slope of z vth_n", f"{w1:.3f}", 1),
                      ("w_p", "slope of z vth_p", f"{w2:.3f}", 2)])
    else:
        w0, (w1, w2, a1, a2) = ring.intercept_[0], ring.coef_[0]
        P = ring.predict_proba(np.c_[Xg, Xg ** 2])[:, 1]
        live_equation(rf"\log\frac{{p}}{{1-p}} = {sym('a', 'w_0', 0)} + {sym('b', 'w_n', 1)} z_n + {sym('c', 'w_p', 2)} z_p + {sym('d', 'a_n', 3)} z_n^2 + {sym('e', 'a_p', 4)} z_p^2",
                      rf"\log\frac{{p}}{{1-p}} = {val(w0, '.2f', 0)} + {val(w1, '.3f', 1)} z_n + {val(w2, '.3f', 2)} z_p + {val(a1, '.3f', 3)} z_n^2 + {val(a2, '.3f', 4)} z_p^2",
                      result=r"a_n \approx a_p > 0:\ \text{a circle (the generator uses } 0.75\text{)}", title="2-test logistic on the train lots")
        param_legend([("w_0", "intercept", f"{w0:.2f}", 0), ("w_n", "slope of z vth_n", f"{w1:.3f}", 1), ("w_p", "slope of z vth_p", f"{w2:.3f}", 2),
                      ("a_n", "curvature in vth_n (the U)", f"{a1:.3f}", 3), ("a_p", "curvature in vth_p", f"{a2:.3f}", 4)])
    fig, ax = plt.subplots(figsize=(6, 4.6))
    cs = ax.contourf(G1, G2, P.reshape(G1.shape), levels=12, cmap="Blues")
    plt.colorbar(cs, ax=ax, shrink=0.8, label="predicted FT-fail p")
    f = ytr == 1
    ax.scatter(Ztr[f, IDX["vth_n_mv"]], Ztr[f, IDX["vth_p_mv"]], s=6, color=PARAM_COLORS[1], label="FT fail (train)")
    ax.set(xlabel="z vth_n", ylabel="z vth_p", xlim=(-3.5, 3.5), ylim=(-3.5, 3.5), aspect="equal")
    ax.legend(fontsize=8, loc="upper right")
    _chart1.pyplot(fig)
    plt.close(fig)
    _notes1.caption("How to read this chart: blue = predicted risk, orange = real FT fails. The linear model can only tilt a "
               "plane; the fails surround the centre, so the plane stays almost flat. With the squares the risk rises "
               "in every direction away from nominal.")
    callout("info", "The second effect a line cannot draw: leakage AND contact resistance both high. The physics model adds "
                    "the product z_leak z_rc and the hinge (z_leak-1)+ (z_rc-0.5)+ for it.")
# ---------------------------------------------------------------- step 2
@st.cache_resource
def spline_fit(k):
    m = make_pipeline(PRE(), SplineTransformer(n_knots=k, degree=3), LogisticRegression(C=1.0, max_iter=3000)).fit(tr[F], ytr)
    p = m.predict_proba(va[F])[:, 1]
    return m, average_precision_score(yv, p)
with step_card("Splines: let the data draw each test's curve (additive model)", 2):
    _chart2, _ctl2, _notes2 = demo_block("47_capstone_linear_probabilistic_2")
    c1 = c2 = _ctl2
    k = c1.select_slider("knots per test", [3, 4, 6, 8], value=4, help="More knots = wigglier curves. 4-6 is enough for a U.")
    test = c2.selectbox("test", ["vth_n_mv", "vth_p_mv", "idd_q_ma", "vbg_mv", "psrr_db", "ileak_vdd_na", "rcont_ohm", "vos_uv"])
    m, ap_k = spline_fit(k)
    grid = np.linspace(-3, 3, 61)
    Zg = np.zeros((len(grid), len(PRE_NAMES)))
    Zg[:, IDX[test]] = grid
    curve = m[-1].decision_function(m[1].transform(Zg))
    curve -= curve[30]
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(grid, curve, color=PARAM_COLORS[2], label=f"spline, {k} knots")
    if test in ("vth_n_mv", "vth_p_mv"):
        ax.plot(grid, 0.75 * grid ** 2, "k:", label="true 0.75 z^2")
    ax.set(xlabel=f"z {test} (others at the median)", ylabel="change in log-odds")
    ax.legend(fontsize=8)
    _chart2.pyplot(fig)
    plt.close(fig)
    _notes2.caption(f"How to read this chart: the fitted partial effect f_j(z) of one test. Validation AP of this spline model: {ap_k:.3f}. "
               "Splines find the U of vth on their own, but a sum of one-test curves cannot express the AND corner, so "
               "they stay below the physics model (AP about 0.48).")
# ---------------------------------------------------------------- step 3
@st.cache_resource
def enet_fit(Cc, l1):
    m = make_pipeline(PRE(), FunctionTransformer(physics_features), StandardScaler(),
                      LogisticRegression(C=Cc, l1_ratio=l1, solver="saga", max_iter=2000, tol=1e-4)).fit(tr[F], ytr)
    return m[-1].coef_[0], average_precision_score(yv, m.predict_proba(va[F])[:, 1])
with step_card("Elastic net (m08): which tests survive the penalty", 3):
    _chart3, _ctl3, _notes3 = demo_block("47_capstone_linear_probabilistic_3")
    c1 = c2 = _ctl3
    Cc = c1.select_slider("C (inverse penalty strength)", [0.003, 0.01, 0.03, 0.1, 1.0], value=0.03,
                          help="Small C = strong penalty = few non-zero weights.")
    l1 = c2.radio("l1_ratio", [1.0, 0.5], horizontal=True, help="1 = lasso (sparsest); 0.5 = elastic net (keeps twins together).")
    w, ap_e = enet_fit(Cc, l1)
    nz = int((np.abs(w) > 1e-8).sum())
    live_equation(rf"\min_w\ \frac{{1}}{{{sym('C', 'C', 0)}}}\Big({sym('a', r'\alpha', 1)}\lVert w\rVert_1 + \frac{{1-{sym('a', r'\alpha', 1)}}}{{2}}\lVert w\rVert_2^2\Big) + \sum_i \ell_i",
                  rf"\min_w\ \frac{{1}}{{{val(Cc, '.3g', 0)}}}\Big({val(l1, '.1f', 1)}\lVert w\rVert_1 + \frac{{1-{val(l1, '.1f', 1)}}}{{2}}\lVert w\rVert_2^2\Big) + \sum_i \ell_i",
                  result=rf"\text{{non-zero weights: }}{nz}\ \text{{of}}\ {len(w)},\quad \text{{validation AP}} = {ap_e:.3f}",
                  title="Elastic-net logistic on the physics features")
    s = pd.Series(w, index=ENG_NAMES)
    s = s.reindex(s.abs().sort_values(ascending=False).index)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(s.index, s.values, color=[PARAM_COLORS[1] if n in ENG_NAMES[-4:] else PARAM_COLORS[0] for n in s.index])
    ax.invert_yaxis()
    ax.tick_params(axis="y", labelsize=7)
    ax.set(xlabel="weight (per sd of the scaled column)")
    _chart3.pyplot(fig)
    plt.close(fig)
    _notes3.caption("How to read this chart: orange = engineered columns (ring, AND), blue = raw WS tests; zero bars were "
               "removed by the L1 part. The ring and AND terms enter first; vos, ibias, rpoly, gain, inl, dnl (no FT physics) last.")
# ---------------------------------------------------------------- step 4
@st.cache_data
def glm_table():
    import statsmodels.api as sm
    pre = make_pipeline(PRE(), FunctionTransformer(physics_features), StandardScaler()).fit(tr[F])
    A = np.c_[np.ones(len(tr)), pre.transform(tr[F])]
    r = sm.GLM(ytr, A, family=sm.families.Binomial()).fit()
    tab = pd.DataFrame({"weight": r.params, "se": r.bse, "z": r.tvalues, "odds ratio per sd": np.exp(r.params)},
                       index=["intercept"] + ENG_NAMES)
    return tab, float(r.null_deviance), float(r.deviance), float(r.aic)
_chart4, _ctl4, _notes4 = demo_block("47_capstone_linear_probabilistic_4")
with step_card("The GLM view (m10): odds ratios, z values, deviance", 4):
    tab, d0, d1, aic = glm_table()
    sort = _ctl4.radio("sort by", ["|z|", "name"], horizontal=True)
    show = tab.drop(index="intercept")
    show = show.reindex(show["z"].abs().sort_values(ascending=False).index) if sort == "|z|" else show.sort_index()
    st.dataframe(show.round(4), width="stretch", height=300)
    live_equation(r"D = -2\,\ell(\hat w),\qquad \Delta D = D_0 - D \sim \chi^2_{k}",
                  rf"\Delta D = {d0:.1f} - {d1:.1f}", result=rf"\Delta D = {d0 - d1:.1f}\ \text{{on}}\ {len(ENG_NAMES)}\ \text{{df}},\quad AIC = {aic:.1f}",
                  title="Binomial GLM (logit link), unpenalised, fitted by IRLS")
    callout("warning", "The z values assume independent dies. Dies of one lot share a lot effect, so the real uncertainty "
                       "is larger: validate by lot, not by p-value.")
# ---------------------------------------------------------------- step 5
@st.cache_resource
def qda_fit(r):
    m = make_pipeline(PRE(), QuadraticDiscriminantAnalysis(reg_param=r)).fit(tr[F], ytr)
    return m.predict_proba(va[F])[:, 1]
with step_card("Generative models: naive Bayes, LDA, QDA (m11, m12)", 5):
    c1, c2 = st.columns(2)
    gen = c1.selectbox("model", ["Gaussian naive Bayes", "LDA", "QDA"])
    r = c2.select_slider("QDA reg_param (shrink covariance toward identity)", [0.0, 0.01, 0.1, 0.5, 0.9], value=0.1,
                         help="Only used by QDA. The fail class has ~240 dies for 253 covariance numbers: shrink it.")
    p = qda_fit(r) if gen == "QDA" else FIT[gen][1]
    sc = C.score(yv, p, C.choose_threshold(yv, p))
    nbm = FIT["Gaussian naive Bayes"][0][-1]
    vr = nbm.var_[1, IDX["vth_n_mv"]] / nbm.var_[0, IDX["vth_n_mv"]]
    live_equation(r"\log\frac{p(y=1|x)}{p(y=0|x)} \ni \Big(\frac{1}{2\sigma_{0}^2} - \frac{1}{2\sigma_{1}^2}\Big)x^2",
                  rf"\sigma_1^2/\sigma_0^2\ (\text{{vth\_n}}) = {val(vr, '.2f', 1)}",
                  result=rf"\text{{{gen}: val AP}} = {sc['ap']:.3f},\ \text{{cost}} = {sc['cost']}",
                  title="Own class variances give a squared term (NB, QDA); a shared covariance (LDA) does not")
    fig, ax = plt.subplots(figsize=(7, 2.8))
    lp = np.log10(np.clip(p, 1e-8, 1))
    ax.hist(lp[yv == 0], bins=60, density=True, alpha=0.6, color=PARAM_COLORS[0], label="FT good")
    ax.hist(lp[yv == 1], bins=30, density=True, alpha=0.6, color=PARAM_COLORS[1], label="FT fail")
    ax.set(xlabel="log10 predicted p", ylabel="density")
    ax.legend(fontsize=8)
    _chart4.pyplot(fig)
    plt.close(fig)
    _notes4.caption("How to read this chart: the further apart the two histograms, the better the ranking. LDA is linear "
               "(like plain logistic) and barely separates; NB and QDA see the wider vth spread of the fails.")
# ---------------------------------------------------------------- step 6
@st.cache_resource
def bayes_fit(s):
    m = make_pipeline(PRE(), FunctionTransformer(physics_features), StandardScaler(), LaplaceLogit(prior_sd=s)).fit(tr[F], ytr)
    Av = np.c_[np.ones(len(va)), m[:-1].transform(va[F])]
    sx = np.sqrt(np.einsum("ij,jk,ik->i", Av, m[-1].cov_, Av))
    return m[-1].w_, np.sqrt(np.diag(m[-1].cov_)), sx, average_precision_score(yv, m.predict_proba(va[F])[:, 1])
with step_card("Bayesian logistic (m26): Laplace posterior and per-die uncertainty", 6):
    _chart5, _ctl5, _notes5 = demo_block("47_capstone_linear_probabilistic_5")
    s = _ctl5.select_slider("prior sd s of every slope", [0.1, 0.3, 1.0, 3.0, 10.0], value=0.3,
                         help="How large a weight (per sd) is believable before the data. Lot-CV chose 0.3.")
    w, sd, sx, ap_b = bayes_fit(s)
    live_equation(rf"w\mid D \approx \mathcal N(\hat w, H^{{-1}}),\ H = A^\top W A + {sym('s', 's', 0)}^{{-2}} I,\quad p \approx \sigma\Big(\frac{{\mu_x}}{{\sqrt{{1+\pi s_x^2/8}}}}\Big)",
                  rf"{sym('s', 's', 0)} = {val(s, '.1f', 0)}\ \Rightarrow\ \text{{MAP = L2 logistic with }} C = {val(s ** 2, '.2f', 0)}",
                  result=rf"\text{{validation AP}} = {ap_b:.3f},\quad \text{{median }} s_x = {np.median(sx):.3f}",
                  title="Laplace approximation with the probit predictive")
    sel = ["vth_n^2", "vth_p^2", "AND hinge", "leak*rcont", "idd_q_ma", "vbg_mv", "psrr_db", "vos_uv", "rpoly_ohm"]
    ii = [ENG_NAMES.index(n) + 1 for n in sel]
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(5, 3.6))
        ax.errorbar(w[ii], range(len(sel)), xerr=1.96 * sd[ii], fmt="o", color=PARAM_COLORS[0])
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(range(len(sel)))
        ax.set_yticklabels(sel, fontsize=8)
        ax.invert_yaxis()
        ax.set(xlabel="posterior mean +- 1.96 sd")
        _chart5.pyplot(fig)
        plt.close(fig)
        _notes5.caption("How to read this chart: 95 % credible intervals; crossing 0 = no evidence of an effect (vos, rpoly).")
    with c2:
        fig, ax = plt.subplots(figsize=(5, 3.6))
        ax.hist(sx, bins=60, color=PARAM_COLORS[2])
        ax.set(yscale="log", xlabel="posterior sd of the log-odds s_x", ylabel="validation dies")
        st.pyplot(fig)
        plt.close(fig)
        st.caption("How to read this chart: the long right tail = unusual dies the train lots hardly covered: review them by hand.")
# ---------------------------------------------------------------- step 7
@st.cache_data
def boot(name, t):
    return lot_bootstrap(yv, FIT[name][1], t, va["lot"].to_numpy(), va["wafer"].to_numpy())
with step_card("Threshold on the validation lots, calibration, per lot, lot bootstrap", 7):
    _chart6, _ctl6, _notes6 = demo_block("47_capstone_linear_probabilistic_6")
    c1 = c2 = _ctl6
    name = c1.selectbox("model", list(MODELS), index=1)
    _, p, t_opt = FIT[name]
    qs = np.quantile(p, [0.5, 0.999])
    t = c2.slider("threshold t (reject when p >= t)", float(qs[0]), float(qs[1]), float(np.clip(t_opt, qs[0], qs[1])),
                  format="%.4f", help="Starts at choose_threshold on the validation lots (minimum cost).")
    sc = C.score(yv, p, t)
    live_equation(rf"\text{{cost}} = 20\,{sym('e', 'n_{esc}', 1)} + {sym('o', 'n_{ovk}', 2)}",
                  rf"\text{{cost}} = 20\cdot{val(sc['escapes'], '.0f', 1)} + {val(sc['overkill'], '.0f', 2)}",
                  result=rf"\text{{cost}} = {sc['cost']}\ (\text{{no screen }} {20 * int(yv.sum())}),\ \text{{DPPM}} = {sc['dppm']:.0f},\ \text{{capture}} = {sc['capture']:.0%}",
                  title=f"{name} on L11-L13 (cost-optimal t = {t_opt:.4f})")
    param_legend([("n_{esc}", "FT fails shipped", f"{sc['escapes']}", 1), ("n_{ovk}", "good dies rejected", f"{sc['overkill']}", 2)])
    a, cst = boot(name, t)
    c1 = c2 = c3 = _ctl6
    with c1:
        order = np.argsort(p)
        ch = np.array_split(order, 10)
        mp, fr = [p[c].mean() for c in ch], [yv[c].mean() for c in ch]
        fig, ax = plt.subplots(figsize=(3.6, 3.2))
        mx = max(max(mp), max(fr)) * 1.1
        ax.plot([0, mx], [0, mx], "k:")
        ax.plot(mp, fr, "o-", color=PARAM_COLORS[0])
        ax.set(xlabel="mean predicted p", ylabel="observed fail rate", title="calibration (deciles)")
        _chart6.pyplot(fig)
        plt.close(fig)
    with c2:
        lots = C.SPLIT["val"]
        caps = [C.score(yv[va["lot"] == l], p[va["lot"] == l], t)["capture"] for l in lots]
        fig, ax = plt.subplots(figsize=(3.6, 3.2))
        ax.bar(lots, caps, color=PARAM_COLORS[2])
        ax.set(ylim=(0, 1), ylabel="capture", title="per validation lot")
        st.pyplot(fig)
        plt.close(fig)
    with c3:
        fig, ax = plt.subplots(figsize=(3.6, 3.2))
        ax.hist(a[np.isfinite(a)], bins=30, color=PARAM_COLORS[3])
        ax.axvline(0.118, color="k", ls=":", label="m46 best")
        ax.set(xlabel="AP (lot bootstrap)", title="200 replicates")
        ax.legend(fontsize=7)
        st.pyplot(fig)
        plt.close(fig)
    st.caption(f"How to read these charts: calibration on the diagonal = honest probabilities; capture per lot shows "
               f"the lot-to-lot spread; the lot bootstrap (lots, then wafers, resampled) gives AP 95 % interval "
               f"[{np.nanpercentile(a, 2.5):.3f}, {np.nanpercentile(a, 97.5):.3f}] and cost [{np.percentile(cst, 2.5):.0f}, "
               f"{np.percentile(cst, 97.5):.0f}] at this threshold. Only ~75 fails: the intervals are wide.")
# ---------------------------------------------------------------- step 8
with step_card("Leaderboard: m47 against the m46 baselines (validation lots)", 8):
    rows = {n: C.score(yv, pp, tt) for n, (_, pp, tt) in FIT.items()}
    tab = pd.DataFrame(rows).T[["auc", "ap", "capture", "overkill", "escapes", "cost", "dppm", "reject_rate"]].astype(float)
    reg = C.load_results()
    base = reg[reg["module_id"] == "m46_capstone_problem_data"]
    if len(base):
        b = base.set_index("model_name")[["auc", "ap", "capture", "overkill", "escapes", "cost", "dppm", "reject_rate"]].astype(float)
        b.index = ["m46: " + i for i in b.index]
        tab = pd.concat([tab, b])
    sort_by = st.radio("sort by", ["ap", "cost"], horizontal=True)
    tab = tab.sort_values(sort_by, ascending=(sort_by == "cost"))
    best_base = float(base["ap"].max()) if len(base) else 0.118
    tab["passes"] = (tab["ap"] > best_base) & (tab["cost"] < 20 * int(yv.sum()))
    st.dataframe(tab.round(4), width="stretch")
    st.caption("Pass bar: AP above the best m46 baseline and cost below no screen. Thresholds = choose_threshold on "
               "the validation lots. The lesson saves every m47 model with save_result for m52.")
    callout("info", "The escapes left by the best linear model look normal on every die-level test but sit in bad "
                    "neighbourhoods (blob defects, edge ring): neighbour features (m49) and deep models (m51) target them.")
key_formula(r"\log\frac{p}{1-p} = w_0 + w^\top z + a_n z_n^2 + a_p z_p^2 + h\,(z_{leak}-1)_+(z_{rc}-0.5)_+",
            "Logistic regression is linear in its weights, not in the tests: feed it the ring and the AND and it draws them.")
# ---------------------------------------------------------------- trace
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m47 Capstone: linear & probabilistic", [
        {"concept": "Basis expansion (squares, splines, products)", "formula": r"\phi(x) = (x, x^2, x_ix_j, B_k(x))",
         "ds_role": "Non-linear boundaries with a linear model", "ds_detail": "Convex fit, readable weights, works on small fail counts.",
         "elec": "Process-window screen", "elec_detail": "Data: WS vth, leakage, contact. Decision: ink dies far from nominal in "
         "any direction. Pitfall: a one-sided limit catches only half the ring."},
        {"concept": "L1 / elastic net", "formula": r"\alpha\lVert w\rVert_1 + \tfrac{1-\alpha}{2}\lVert w\rVert_2^2",
         "ds_role": "Feature selection", "ds_detail": "Zero weights for tests without signal; twins shared.",
         "elec": "Test-list reduction", "elec_detail": "Data: all WS tests. Decision: which tests feed the screen. Pitfall: "
         "dropping a twin that is the more robust reading."},
        {"concept": "GLM / IRLS", "formula": r"w \leftarrow w + (A^\top WA)^{-1}A^\top(y-p)",
         "ds_role": "Inference: odds ratios, deviance", "ds_detail": "Standard errors from the Fisher information.",
         "elec": "Explaining a screen to the fab", "elec_detail": "Data: WS + FT. Decision: report odds ratio per sd of a "
         "parameter. Pitfall: p-values ignore the lot effect."},
        {"concept": "Generative classifiers (NB, LDA, QDA)", "formula": r"p(y|x) \propto \pi_y\,\mathcal N(x;\mu_y,\Sigma_y)",
         "ds_role": "Fast baselines from class distributions", "ds_detail": "Class variances reveal two-sided effects.",
         "elec": "Bin-signature models", "elec_detail": "Data: per-bin WS distributions. Decision: assign dies to the closest "
         "bin model. Pitfall: Gaussian class shapes for a ring."},
        {"concept": "Bayesian logistic (Laplace)", "formula": r"w|D \approx \mathcal N(\hat w, H^{-1})",
         "ds_role": "Per-prediction uncertainty", "ds_detail": "Wide posterior predictive = unfamiliar die.",
         "elec": "Manual-review queue", "elec_detail": "Data: WS of a new lot. Decision: auto-ink confident dies, review "
         "uncertain ones. Pitfall: uncertainty ignores lot shift unless modelled."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        "1. Build the die table (WS tests, x/y, lot, wafer, FT result); drop every column measured after WS.\n"
        "2. Plot the FT fail rate in bins of each scaled WS test: a U means add z^2 (or splines); a hot corner in a "
        "2-D heat map means add a product or hinge.\n"
        "3. Fit preprocessor + features + logistic inside lot-grouped CV; tune C (and l1_ratio for elastic net).\n"
        "4. Choose the threshold on held-out validation lots by your escape/overkill cost.\n"
        "5. Report AP and cost with a lot bootstrap interval, and look at the escapes before trusting the screen.")
module_nav(MID)
