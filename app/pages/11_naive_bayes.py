"""m11 naive Bayes explorer: class-conditional densities, posterior, decision boundary, and the cost of ignoring correlation."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.naive_bayes import GaussianNB

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import module_nav, page_header  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import new_figure, use_style  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402

page_header("m11_naive_bayes", "m11 Naive Bayes explorer")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "**Naive Bayes** is a classifier built from Bayes' rule. For each bin (here PASS and LEAK) it learns two "
        "things from the training devices: how common the bin is (the **prior**) and what the test readings look "
        "like inside that bin (a bell curve for each test). For a new device it asks: 'how likely are these "
        "readings if it were a LEAK, and if it were a PASS?', weights each answer by the prior, and turns the "
        r"two into a probability $P(\text{LEAK} \mid x)$. The **naive** part: it assumes the tests are independent "
        "inside each bin, so it just multiplies one bell curve per test and ignores any correlation between "
        "them. That makes it fast, simple and good with little data, but its probabilities can become "
        "overconfident when the tests really are correlated.\n\n"
        "**Analogy:** two witnesses who copied each other's notes. If you treat them as independent, you count "
        "the same evidence twice and become far too sure.\n\n"
        r"**The data here.** Two standardised test results, feature 1 $x_1 = \log_{10} I_{DDQ}$ and feature 2 "
        r"$x_2 = V_{ref}$. Inside each bin the two readings are Gaussian with correlation $\rho$. The page compares "
        r"naive Bayes with the **true Bayes rule** (which knows the real $\rho$, the best any model can do) and with **logistic "
        "regression**. All scores are on 4000 fresh test devices.")
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m11 Naive Bayes", [
        {"concept": "Bayes rule with independence $P(c\\mid x) \\propto \\pi_c \\prod_j p(x_j\\mid c)$",
         "formula": r"P(c \mid x) = \frac{\pi_c \prod_{j} p(x_j \mid c)}{\sum_k \pi_k \prod_{j} p(x_j \mid k)}",
         "ds_role": "Generative classification (fast baseline)",
         "ds_detail": "Models each class's distribution then inverts with Bayes; the correlated version is LDA/QDA (m12), the discriminative rival is logistic regression (m09), mixtures in GMM (m19).",
         "elec": "Bin classification from categorical history",
         "elec_detail": "Data: one row per die, mostly categorical columns (tester, probe card, handler site, WS soft bin, lot split). Decision: which equipment history raises the fail probability. Pitfall: a category never seen in a bin gives probability 0 without Laplace smoothing."},
        {"concept": "Per-class mean and variance $\\mu_{jc}$, $\\sigma^2_{jc}$ only",
         "formula": r"p(x_j \mid c) = \mathcal{N}(x_j;\, \mu_{jc}, \sigma^2_{jc})",
         "ds_role": "Low-data modelling (few parameters)",
         "ds_detail": "Few parameters means low variance when $n$ is small (bias-variance trade-off); model selection in m45, uncertainty in m44.",
         "elec": "New-product ramp screening",
         "elec_detail": "Data: a few hundred dies, a handful of fails. Decision: a first screening score before there is enough data for trees. Pitfall: a rare bin with e.g. 5 parts gives unreliable $\\sigma_{jc}$; validate lot-wise."},
        {"concept": "Log-likelihood ratio per feature $\\log\\frac{p(x_j\\mid 1)}{p(x_j\\mid 0)}$",
         "formula": r"\log\frac{P(1\mid x)}{P(0\mid x)} = \log\frac{\pi_1}{\pi_0} + \sum_j \log\frac{p(x_j\mid 1)}{p(x_j\mid 0)}",
         "ds_role": "Text / token classification (multinomial NB)",
         "ds_detail": "Additive evidence from word or code counts: the classic text classifier, later replaced by embeddings and transformers (m35).",
         "elec": "FA ticket and tester-alarm triage",
         "elec_detail": "Data: FA tickets, alarm logs or datalog comments as word / alarm-code counts. Decision: route the case to a failure category (EOS, ESD, contamination, design). Pitfall: wording differs between sites; retrain per source."},
        {"concept": "Prior $\\pi_c$ shifts the boundary",
         "formula": r"\pi_{\text{LEAK}} \rightarrow \pi'_{\text{LEAK}} \;\Rightarrow\; P'(c\mid x) \propto \pi'_c \prod_j p(x_j\mid c)",
         "ds_role": "Prior shift / recalibration",
         "ds_detail": "Re-using likelihoods when class balance changes; linked to class imbalance (m42), Bayesian inference (m26) and calibration (m44).",
         "elec": "Changing yield mix between lots",
         "elec_detail": "Data: same tests, lot with a known excursion rate. Decision: correct the posterior by updating only $\\pi_{\\text{LEAK}}$. Pitfall: if the failure mechanism itself changes, the likelihoods are wrong too."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        r"1. From the STDF parquet (one row per die), pick 5-20 WS parametric columns and the FT label (pass vs one "
        r"fail bin); log-transform current tests such as $I_{DDQ}$ so each looks closer to a bell curve.\n"
        "2. Drop columns with many missing values and impute the rest with the median of the training lots; check "
        "the correlation matrix and keep only one test from each highly correlated group (|r| > 0.8).\n"
        "3. Split **by lot** (train on some lots, test on others) so lot-level shifts do not leak into the score.\n"
        r"4. Fit `GaussianNB()`; compare its accuracy, log loss and reliability curve with logistic regression on the "
        r"test lots, and read which tests have the largest log-likelihood ratio $\log\frac{p(x_j \mid 1)}{p(x_j \mid 0)}$.")
    st.markdown("#### When NOT to use it")
    st.markdown(
        "- Strongly correlated WS tests, or when you need calibrated probabilities for a screen limit: use "
        "logistic regression (m09) or LDA / QDA (m12), which model the correlation.\n"
        "- Non-linear interactions between many tests: use trees / boosting (m15 Decision trees, m17 Gradient boosting).\n"
        "- Very rare fails (e.g. ppm escapes): the class balance needs dedicated handling (m42 Class imbalance).")
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(
        "- **Email / web**: spam filtering from word counts (the classic naive Bayes use).\n"
        "- **Medicine**: combining independent test results with a disease prevalence (prior) into a diagnosis probability.\n"
        "- **Document tagging**: sorting support tickets or news articles into topics.")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        r"1. Keep $\rho = 0$ -> look at the right chart -> the black NB boundary sits on the green dashed Bayes "
        "boundary -> because with no correlation, the naive assumption is exactly true.\n"
        r"2. Set $\rho = 0.9$ -> look at the left chart -> the solid ellipses (truth) are tilted but the dashed ones "
        "(what NB believes) stay upright -> in the reliability chart the blue NB line leaves the diagonal -> "
        "because NB ignores the correlation, so its probabilities are too extreme.\n"
        r"3. Set $\rho = -0.9$ -> the NB boundary now tilts the wrong way compared with the true boundary -> because "
        "with negative correlation, the shape NB ignores matters even more for this mean shift.\n"
        "4. Set the copies of feature 1 to 5 -> accuracy barely moves, but **NB log loss** rises and the share of "
        "extreme probabilities grows -> because NB counts the same Iddq evidence five times.\n"
        r"5. Set $n = 20$ -> compare NB accuracy with logistic accuracy -> NB is often as good or better -> because "
        "it has fewer things to learn. Then move the LEAK prior to 0.05 -> the boundary moves toward the LEAK "
        "cloud -> because a rare bin needs stronger evidence.")

_chart1, _ctl1, _notes1 = demo_block("11_naive_bayes_1")
c1 = c2 = c3 = _ctl1
rho = c1.slider(r"Correlation inside each bin $\rho$", -0.95, 0.95, 0.0, step=0.05,
                help="How strongly the two tests move together inside each bin. 0 = independent (NB's assumption is "
                     r"true). Towards $\rho = \pm 0.95$ = strongly correlated: the true clouds tilt, NB cannot follow, and its "
                     "probabilities become overconfident.")
sep = c1.slider("Separation of the bin means", 0.5, 4.0, 2.0, step=0.1,
                help=r"How far apart the PASS and LEAK clouds are. The LEAK mean is $(s,\ 0.5\,s)$ with $s$ = separation, in standard "
                     "deviations. Small = heavy overlap, so every model makes many errors. Large = easy to separate, "
                     "so every model scores near 100 %.")
prior1 = c2.slider(r"Prior of the LEAK bin $\pi_{\text{LEAK}}$", 0.05, 0.95, 0.3, step=0.05,
                   help="The share of devices that are LEAK, in both training and test data. Lower = LEAK is rare, "
                        "so the boundary moves toward the LEAK cloud and a device needs stronger evidence to be called "
                        "LEAK.")
n = c2.slider("Training devices $n$", 20, 2000, 400, step=20,
              help="How many devices are used to fit the models. Small n = noisy estimates; naive Bayes often "
                   "copes better than logistic regression here. Large n = both converge to their best possible fit.")
dup = c3.slider("Copies of feature 1 given to NB (double counting)", 1, 5, 1,
                help="Gives NB the same Iddq column several times, as if you had logged the same measurement twice. "
                     "1 = no duplicates. Higher = NB counts the Iddq evidence repeatedly, so its probabilities become "
                     "more extreme and its log loss worse. Logistic regression and the Bayes rule always see 1 copy.")
seed = c3.number_input("Seed", value=0, step=1,
                       help="Random-number seed. Change it to draw a new training and test set with the same "
                            "settings and see how much the results move by chance.")

mean0 = np.array([0.0, 0.0])
mean1 = np.array([sep, 0.5 * sep])
cov = np.array([[1.0, rho], [rho, 1.0]])
rng = np.random.default_rng(int(seed))


def draw(m):
    yy = (rng.uniform(size=m) < prior1).astype(int)
    if yy.min() == yy.max():
        yy[0] = 1 - yy[0]
    xx = np.where(yy[:, None] == 1, rng.multivariate_normal(mean1, cov, m), rng.multivariate_normal(mean0, cov, m))
    return xx, yy


X, y = draw(int(n))
X_te, y_te = draw(4000)


def expand(A):
    return np.column_stack([np.repeat(A[:, :1], dup, axis=1), A[:, 1:]])


nb = GaussianNB().fit(expand(X), y)
lr = LogisticRegression(max_iter=2000).fit(X, y)


def bayes_proba(A):
    l1 = np.log(prior1) + stats.multivariate_normal(mean1, cov).logpdf(A)
    l0 = np.log(1 - prior1) + stats.multivariate_normal(mean0, cov).logpdf(A)
    return 1 / (1 + np.exp(np.clip(l0 - l1, -700, 700)))


p_nb = nb.predict_proba(expand(X_te))[:, 1]
p_lr = lr.predict_proba(X_te)[:, 1]
p_by = bayes_proba(X_te)
rows = []
for name, p in [("naive Bayes", p_nb), ("logistic regression", p_lr), ("true Bayes rule (knows rho)", p_by)]:
    pc = np.clip(p, 1e-12, 1 - 1e-12)
    rows.append({"model": name, "test accuracy": accuracy_score(y_te, p > 0.5), "test log loss": log_loss(y_te, pc, labels=[0, 1]),
                 "share of P > 0.99 or < 0.01": float(np.mean((p > 0.99) | (p < 0.01)))})
tab = pd.DataFrame(rows).set_index("model")
m1, m2, m3 = st.columns(3)
m1.metric("NB accuracy", f"{tab.iloc[0, 0]:.3f}", f"{tab.iloc[0, 0] - tab.iloc[2, 0]:+.3f} vs Bayes")
m2.metric("NB log loss", f"{tab.iloc[0, 1]:.3f}", f"{tab.iloc[0, 1] - tab.iloc[2, 1]:+.3f} vs Bayes", delta_color="inverse")
m3.metric("Logistic accuracy", f"{tab.iloc[1, 0]:.3f}")
st.dataframe(tab.style.format("{:.4f}"))
with st.expander("What do these numbers mean?", expanded=False):
    st.markdown(
        r"- **Test accuracy**: the share of the 4000 test devices put in the right bin ($P(\text{LEAK} \mid x) > 0.5$ = LEAK). "
        "Higher is better. The true Bayes rule is the ceiling: no model can beat it on average.\n"
        "- **Test log loss**: how good the *probabilities* are. A confident wrong answer is punished heavily. Lower "
        r"is better: $-\frac{1}{N}\sum_i \log \hat p_i(y_i)$. $\ln 2 = 0.693$ is what you get by always saying 50 / 50.\n"
        r"- **Share of $P > 0.99$ or $P < 0.01$**: how often the model is extremely sure. If NB's share is much higher "
        "than the Bayes rule's, NB is overconfident.\n"
        "- The small numbers under NB's metrics are the difference from the Bayes rule. For accuracy, close to 0 "
        "is good; for log loss, a positive (red) value means worse probabilities.")
acc_gap = float(tab.iloc[2, 0] - tab.iloc[0, 0])
ll_gap = float(tab.iloc[0, 1] - tab.iloc[2, 1])
ext_nb, ext_by = float(tab.iloc[0, 2]), float(tab.iloc[2, 2])
if acc_gap < 0.01 and ll_gap < 0.02:
    st.success(f"NB is within {acc_gap:.3f} accuracy and {ll_gap:.3f} log loss of the best possible rule: the "
               "independence assumption costs almost nothing here.")
elif acc_gap < 0.01:
    st.warning(f"NB's accuracy is almost optimal (gap {acc_gap:.3f}), but its log loss is {ll_gap:.3f} worse: it "
               "ranks devices well, but its probabilities are off. Do not use NB's P(LEAK) as a real risk number.")
else:
    st.warning(rf"NB loses {acc_gap:.3f} accuracy against the Bayes rule: ignoring $\rho = {rho:.2f}$ moves its "
               "boundary to the wrong place.")
if ext_nb > ext_by + 0.05:
    st.info(rf"NB says $P > 0.99$ or $P < 0.01$ for {ext_nb:.1%} of devices, against {ext_by:.1%} for the true rule: it is "
            "overconfident" + (f" (feature 1 is counted {dup} times)." if dup > 1 else " (correlated evidence is "
            "counted as if it were independent)."))
if float(tab.iloc[1, 0]) < float(tab.iloc[0, 0]) - 0.01:
    st.info(rf"With $n = {int(n)}$, naive Bayes beats logistic regression on accuracy: a simple model with fewer "
            "things to learn can win when data is limited.")

st.markdown("**Live equation: naive Bayes posterior for one probe device**")
pc1 = pc2 = _ctl1
xp1 = pc1.slider("Probe device: feature 1 $x_1$", -3.0, 6.0, float(round(0.5 * sep, 1)), step=0.1,
                 help="Pick the readings of one imaginary device. The page plugs them into the naive Bayes formula "
                      "below and marks the device with a purple star on both charts.")
xp2 = pc2.slider("Probe device: feature 2 $x_2$", -3.0, 5.0, float(round(0.25 * sep, 1)), step=0.1,
                 help="Second reading of the probe device (feature 2).")
pri = nb.class_prior_
th, vr = nb.theta_, nb.var_


def gpdf(xv, m, v):
    return float(np.exp(-0.5 * (xv - m) ** 2 / v) / np.sqrt(2 * np.pi * v))


f1 = [gpdf(xp1, th[c][0], vr[c][0]) for c in (0, 1)]
f2 = [gpdf(xp2, th[c][dup], vr[c][dup]) for c in (0, 1)]
num = [pri[c] * f1[c] ** dup * f2[c] for c in (0, 1)]
p_probe = float(num[1] / (num[0] + num[1])) if (num[0] + num[1]) > 0 else float("nan")
p_check = float(nb.predict_proba(expand(np.array([[xp1, xp2]])))[0, 1])
pw = "" if dup == 1 else rf"^{{{dup}}}"
P1 = sym("pi1", r"\pi_1", 4)
P0 = sym("pi0", r"\pi_0", 4)
L11 = sym("f11", r"p(x_1 \mid 1)", 1)
L10 = sym("f10", r"p(x_1 \mid 0)", 1)
L21 = sym("f21", r"p(x_2 \mid 1)", 2)
L20 = sym("f20", r"p(x_2 \mid 0)", 2)
live_equation(
    symbolic=rf"P(\text{{LEAK}} \mid x) = \frac{{{P1}\,{L11}{pw}\,{L21}}}{{{P1}\,{L11}{pw}\,{L21} + {P0}\,{L10}{pw}\,{L20}}},"
             rf"\qquad p(x_j \mid c) = \frac{{1}}{{\sqrt{{2\pi\sigma_{{jc}}^2}}}}e^{{-\frac{{(x_j-\mu_{{jc}})^2}}{{2\sigma_{{jc}}^2}}}}",
    substituted=rf"P(\text{{LEAK}} \mid x) = \frac{{{val(pri[1], '.3f', 4)}\cdot{val(f1[1], '.3g', 1)}{pw}\cdot{val(f2[1], '.3g', 2)}}}"
                rf"{{{val(pri[1], '.3f', 4)}\cdot{val(f1[1], '.3g', 1)}{pw}\cdot{val(f2[1], '.3g', 2)} + "
                rf"{val(pri[0], '.3f', 4)}\cdot{val(f1[0], '.3g', 1)}{pw}\cdot{val(f2[0], '.3g', 2)}}}",
    result=rf"P(\text{{LEAK}} \mid x_1 = {xp1:.1f},\ x_2 = {xp2:.1f}) = {p_probe:.4f}"
           + (r"\ \Rightarrow\ \text{LEAK}" if p_probe > 0.5 else r"\ \Rightarrow\ \text{PASS}"),
    title=f"Bayes' rule with the independence assumption (feature 1 counted {dup} time{'s' if dup > 1 else ''}); "
          "numbers are the means, variances and priors naive Bayes learned from the training devices",
)
param_legend([
    (r"\pi_1,\ \pi_0", "learned priors (share of LEAK and PASS in the training devices)", f"{pri[1]:.3f},\\ {pri[0]:.3f}", 4),
    (r"\mu_{11},\ \sigma_{11}", "NB mean and sd of feature 1 inside LEAK (vertical vermillion line, left chart)",
     f"{th[1][0]:.2f},\\ {np.sqrt(vr[1][0]):.2f}", 1),
    (r"\mu_{10},\ \sigma_{10}", "NB mean and sd of feature 1 inside PASS", f"{th[0][0]:.2f},\\ {np.sqrt(vr[0][0]):.2f}", 1),
    (r"\mu_{21},\ \sigma_{21}", "NB mean and sd of feature 2 inside LEAK (horizontal green line)",
     f"{th[1][dup]:.2f},\\ {np.sqrt(vr[1][dup]):.2f}", 2),
    (r"\mu_{20},\ \sigma_{20}", "NB mean and sd of feature 2 inside PASS", f"{th[0][dup]:.2f},\\ {np.sqrt(vr[0][dup]):.2f}", 2),
    (r"x_1,\ x_2", "readings of the probe device (purple star)", f"{xp1:.1f},\\ {xp2:.1f}", 3),
])
lo1 = np.log(f1[1] / f1[0]) if min(f1) > 0 else float("nan")
lo2 = np.log(f2[1] / f2[0]) if min(f2) > 0 else float("nan")
lpr = float(np.log(pri[1] / pri[0]))
live_equation(
    symbolic=rf"\log\frac{{P(1 \mid x)}}{{P(0 \mid x)}} = \log\frac{{{P1}}}{{{P0}}} + {dup}\,\log\frac{{{L11}}}{{{L10}}}"
             rf" + \log\frac{{{L21}}}{{{L20}}}",
    substituted=rf"\log\text{{-odds}} = {val(lpr, '.3f', 4)} + {dup}\cdot{val(lo1, '.3f', 1)} + {val(lo2, '.3f', 2)}"
                rf" = {lpr + dup * lo1 + lo2:.3f}",
    result=rf"P = \frac{{1}}{{1 + e^{{-({lpr + dup * lo1 + lo2:.3f})}}}} = {p_probe:.4f}"
           rf"\qquad (\text{{sklearn}}: {p_check:.4f})",
    title="The same posterior as a sum of evidence: each test adds its own log-likelihood ratio (copies add it again)",
)
st.caption(r"Move the probe sliders and watch the vermillion $p(x_1 \mid c)$ and green $p(x_2 \mid c)$ terms change "
           r"in the equation and the purple star move in the charts; move the LEAK prior and watch the orange "
           r"$\pi_1$ change and the black boundary shift; raise the copies of feature 1 and watch its log-ratio "
           r"get multiplied.")
use_style()
g = np.linspace(-3.5, sep + 3.5, 160)
h = np.linspace(-3.5, 0.5 * sep + 3.5, 160)
G, H = np.meshgrid(g, h)
grid = np.column_stack([G.ravel(), H.ravel()])
P_nb = nb.predict_proba(expand(grid))[:, 1].reshape(G.shape)
P_by = bayes_proba(grid).reshape(G.shape)
P_lr = lr.predict_proba(grid)[:, 1].reshape(G.shape)

st.markdown(r"*In test terms: each dot is one die, the x-axis is its standardised $\log_{10} I_{DDQ}$ reading, "
            r"the y-axis its standardised $V_{ref}$ reading, the colour its FT bin (PASS or LEAK); the right chart "
            r"is the leakage-risk score $P(\text{LEAK} \mid x)$ an engineer would threshold at wafer sort.*")
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
ax = axes[0]
ax.scatter(X[y == 0, 0], X[y == 0, 1], s=8, alpha=0.4, label="PASS")
ax.scatter(X[y == 1, 0], X[y == 1, 1], s=8, alpha=0.4, label="LEAK")
for k, m in enumerate([mean0, mean1]):
    ax.contour(G, H, stats.multivariate_normal(m, cov).pdf(grid).reshape(G.shape), levels=3, colors=f"C{k}", linewidths=1)
    var_k = nb.var_[k][[0, dup]]
    mu_k = nb.theta_[k][[0, dup]]
    ax.contour(G, H, stats.multivariate_normal(mu_k, np.diag(var_k)).pdf(grid).reshape(G.shape), levels=3,
               colors=f"C{k}", linestyles="--", linewidths=1)
ax.set(title=r"Class densities: true (solid) vs naive $\prod_j p(x_j \mid c)$ (dashed)", xlabel=r"feature 1 $x_1$ ($\log_{10} I_{DDQ}$, std.)", ylabel=r"feature 2 $x_2$ ($V_{ref}$, std.)")
for k in (0, 1):
    ax.axvline(th[k][0], color=PARAM_COLORS[1], lw=1.2, ls="-." if k == 0 else "-", alpha=0.9)
    ax.axhline(th[k][dup], color=PARAM_COLORS[2], lw=1.2, ls="-." if k == 0 else "-", alpha=0.9)
ax.annotate(r"$\mu_{11}$", (th[1][0], ax.get_ylim()[1]), xytext=(3, -14), textcoords="offset points", color=PARAM_COLORS[1])
ax.annotate(r"$\mu_{10}$", (th[0][0], ax.get_ylim()[1]), xytext=(3, -14), textcoords="offset points", color=PARAM_COLORS[1])
ax.annotate(r"$\mu_{21}$", (ax.get_xlim()[1], th[1][dup]), xytext=(-28, 3), textcoords="offset points", color=PARAM_COLORS[2])
ax.annotate(r"$\mu_{20}$", (ax.get_xlim()[1], th[0][dup]), xytext=(-28, 3), textcoords="offset points", color=PARAM_COLORS[2])
ax.plot([xp1], [xp2], "*", color=PARAM_COLORS[3], ms=16, mec="k", zorder=6, label=r"probe $x$")
ax.legend(loc="upper left")
ax = axes[1]
ax.plot([xp1], [xp2], "*", color=PARAM_COLORS[3], ms=16, mec="k", zorder=6)
ax.annotate(rf"$P = {p_probe:.3f}$", (xp1, xp2), xytext=(8, 8), textcoords="offset points", color=PARAM_COLORS[3],
            fontsize=11, bbox=dict(boxstyle="round", fc="white", alpha=0.8))
im = ax.contourf(G, H, P_nb, levels=np.linspace(0, 1, 11), cmap="RdBu_r", alpha=0.75)
fig.colorbar(im, ax=ax, label=r"NB posterior $P(\mathrm{LEAK} \mid x)$")
ax.contour(G, H, P_nb, levels=[0.5], colors="k", linewidths=2)
ax.contour(G, H, P_by, levels=[0.5], colors="C2", linewidths=2, linestyles="--")
ax.contour(G, H, P_lr, levels=[0.5], colors="C4", linewidths=1.5, linestyles=":")
ax.plot([], [], "k-", label="NB boundary")
ax.plot([], [], "C2--", label="true Bayes boundary")
ax.plot([], [], "C4:", label="logistic boundary")
ax.legend(loc="upper left", fontsize=8)
ax.set(title=r"Posterior $P(\mathrm{LEAK} \mid x)$ and decision boundaries $P = 0.5$", xlabel=r"feature 1 $x_1$", ylabel=r"feature 2 $x_2$")
plt.tight_layout()
_chart1.pyplot(fig)
plt.close(fig)
_notes1.caption("How to read these charts. **Left**: each dot is a training device (PASS and LEAK colours as in the "
           "legend). Solid ellipses = the true density contours of each bin; dashed ellipses = what naive Bayes "
           r"learned (always upright, because it ignores correlation). Vermillion lines = NB's feature-1 means "
           r"$\mu_{1c}$, green lines = feature-2 means $\mu_{2c}$ (solid LEAK, dash-dot PASS); purple star = your probe "
           "device. Good: solid and dashed shapes match. Bad: "
           r"solid tilted, dashed upright. **Right**: colour = NB's $P(\text{LEAK} \mid x)$, from blue (PASS) to red (LEAK). "
           "Black line = NB's 50 % boundary, green dashed = the best possible boundary, purple dotted = logistic "
           "regression. Good: the black line lies on the green one.")

fig2, ax2 = new_figure(r"Reliability: predicted vs observed $P(\mathrm{LEAK})$ on test devices", r"mean predicted $\hat P(\mathrm{LEAK})$", "observed share LEAK")
ax2.plot([0, 1], [0, 1], "k:")
bins = np.linspace(0, 1, 11)
for name, p, col in [("naive Bayes", p_nb, "C0"), ("logistic", p_lr, "C4"), ("true Bayes", p_by, "C2")]:
    idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
    keep = [b for b in range(10) if np.any(idx == b)]
    ax2.plot([p[idx == b].mean() for b in keep], [y_te[idx == b].mean() for b in keep], "o-", color=col, label=name)
ax2.legend()
st.pyplot(fig2)
plt.close(fig2)
st.caption(r"How to read this chart: the test devices are grouped by predicted $\hat P(\text{LEAK})$ into 10 bins. x = the mean "
           "predicted probability in a bin, y = the share of those devices that really are LEAK. The dotted diagonal "
           "is perfect calibration ('when it says 70 %, 70 % are LEAK'). Good: the line follows the diagonal. Bad: an "
           "S-shape that is flatter than the diagonal (below it on the right, above it on the left) means the model "
           "is overconfident.")

st.info(r"Things to try: $\rho = 0$ (NB is the true model: boundaries coincide); $\rho = 0.9$ or $-0.9$ (NB's boundary tilts the "
        "wrong way, its probabilities become overconfident: points leave the diagonal); 2-5 copies of feature 1 (double "
        "counting: accuracy barely moves, log loss grows); small n (NB often beats logistic regression); a rare LEAK prior "
        "(the boundary moves towards the LEAK cloud).")

st.subheader("Key takeaways")
st.markdown(
    "- Naive Bayes = Bayes' rule + the assumption that features are independent inside each class. It fits one "
    "mean and one variance per feature and class.\n"
    "- When features are correlated, the **accuracy** often stays good, but the **probabilities** become "
    "overconfident. Check the log loss and a reliability chart, not only the accuracy.\n"
    r"- Duplicated or strongly related tests (the same $I_{DDQ}$ at two conditions) are double-counted evidence.\n"
    "- It needs little data and is very fast, so it is a strong baseline, especially for small n.\n"
    "- The prior matters: a rare fail bin moves the boundary toward that bin.")
st.markdown("**Key formula**")
st.latex(r"P(c \mid x) = \frac{\pi_c \prod_{j=1}^{p} p(x_j \mid c)}{\sum_{k} \pi_k \prod_{j=1}^{p} p(x_j \mid k)}")
st.markdown(
    "- $P(c \\mid x)$: the probability that a device with readings $x$ belongs to bin $c$ (for example LEAK).\n"
    "- $\\pi_c$: the prior, the share of bin $c$ among all devices.\n"
    "- $p(x_j \\mid c)$: the bell curve of test $j$ inside bin $c$ (mean and variance learned from training data).\n"
    "- $x = (x_1, \\dots, x_p)$: the readings of one device; $x_j$: the reading of test $j$.\n"
    "- $\\prod_j$: multiply over all $p$ tests; this product is the 'naive' independence assumption.\n"
    "- The sum in the denominator runs over all bins $k$, so the probabilities add up to 1.")
st.markdown("**Go deeper:** `modules/b1_linear/m11_naive_bayes/lesson.ipynb`")
module_nav("m11_naive_bayes")
