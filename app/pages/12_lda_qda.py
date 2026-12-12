"""m12 LDA / QDA: class covariance sliders, LDA vs QDA boundaries, Fisher projection."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import new_figure, use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import module_nav, page_header  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402

page_header("m12_lda_qda", "m12 LDA / QDA explorer")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "**LDA** (linear discriminant analysis) and **QDA** (quadratic discriminant analysis) classify a die by "
        "first describing each class as a cloud of points. Each cloud is a 2-D bell curve with a centre (the mean "
        "of each test) and a shape (the spread of each test and how strongly they are correlated, together called "
        "the **covariance**). A new die goes to the class whose cloud makes its readings most likely, after "
        "weighting by how common each class is (the **prior**). **LDA** assumes both clouds have the *same* shape, "
        "which gives a straight-line boundary. **QDA** lets each class have its *own* shape, which gives a curved "
        "boundary. QDA is more flexible, but it has more numbers to estimate, so it can overfit when data is "
        "scarce.\n\n"
        "**Analogy:** two populations of dies drawn as tolerance ellipses on a scatter plot of two tests. LDA "
        "assumes the two ellipses are copies of the same template, just moved; QDA lets each ellipse be "
        "stretched and rotated on its own.\n\n"
        r"**The data here.** Class 0 (blue) is centred at $\mu_0 = (0, 0)$ and class 1 (orange) at $\mu_1 = (\Delta_1, \Delta_2)$, set by the shift sliders. "
        "Half the points train the models and half test them. The black dashed curve is the **true Bayes "
        "boundary**, computed from your settings: the best boundary possible.")
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m12 LDA / QDA", [
        {"concept": r"LDA discriminant direction $w = \Sigma^{-1}(\mu_1 - \mu_0)$ (shared covariance)",
         "formula": r"\delta_1(x) - \delta_0(x) = w^\top x + b",
         "ds_role": "Linear multivariate classifier",
         "ds_detail": "A generative linear classifier; compare with m09 logistic regression (same linear boundary, "
                      "fitted discriminatively) and m11 naive Bayes (diagonal $\\Sigma$).",
         "elec": "Composite WS screen for FT fails",
         "elec_detail": "Data: one row per die, a few correlated WS parametrics (e.g. $V_{TH}$, $I_{DSAT}$), FT "
                        "pass/fail. Decision: one weighted composite parameter and a single cut. Pitfall: a fail "
                        "population that is wider, not shifted, is missed by LDA."},
        {"concept": r"Fisher ratio $J$ on the 1-D projection $w^\top x$",
         "formula": r"J(w) = \frac{(w^\top(\mu_1 - \mu_0))^2}{w^\top \Sigma_W w}",
         "ds_role": "Supervised dimensionality reduction",
         "ds_detail": "Projects many features onto the most class-separating axis; the supervised cousin of m22 PCA.",
         "elec": "Test reduction and tester/site checks",
         "elec_detail": "Data: one row per die, many correlated tests, label = bin (or tester/site). Decision: which "
                        "tests to keep; high separation of sites means testers differ. Pitfall: more tests than "
                        "dies makes $\\hat\\Sigma$ singular (use shrinkage or PCA); lot-to-site confounding."},
        {"concept": r"QDA per-class covariance $\Sigma_k$ and quadratic score",
         "formula": r"(x - \mu_k)^\top \Sigma_k^{-1} (x - \mu_k)",
         "ds_role": "Mahalanobis distance / anomaly detection",
         "ds_detail": "The same distance behind m25 Anomaly detection and m19 Gaussian mixtures & EM clustering.",
         "elec": "Multivariate PAT outlier screen",
         "elec_detail": "Data: clean dies of one lot/wafer. Decision: reject dies that pass every limit but sit far "
                        "from the population ellipse. Pitfall: excursion dies in the fit inflate $\\Sigma$ and hide "
                        "themselves; use robust estimates."},
        {"concept": r"Regularised covariance (reg_param $\lambda$) and prior $\pi_k$",
         "formula": r"\hat\Sigma_k(\lambda) = (1-\lambda)\hat\Sigma_k + \lambda I",
         "ds_role": "Bias-variance control (shrinkage)",
         "ds_detail": "Same idea as m08 ridge: shrink estimates when data per class is scarce; priors handle class "
                      "imbalance.",
         "elec": "Device grading and process-split ID",
         "elec_detail": "Data: one row per device, characterisation results (e.g. INL, drift), grade or split label. "
                        "Decision: predicted grade with posterior. Pitfall: small grades need $\\lambda > 0$; set "
                        "$\\pi_k$ to the true share."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        "1. From the STDF parquet (one row per die), choose 2-10 continuous WS parametric columns and the FT label; "
        "remove extreme tester artefacts (e.g. clamp values like 9.9e37) and impute or drop missing values.\n"
        "2. Standardise each column and log-transform current tests so the class clouds look closer to ellipses; "
        "plot each pair coloured by label first.\n"
        "3. Split **by lot** into training and test lots so the covariance is not learned from the same lots it is judged on.\n"
        r"4. Fit `LinearDiscriminantAnalysis()` and `QuadraticDiscriminantAnalysis(reg_param=0.1)`; compare test-lot "
        r"accuracy, look at the LDA coefficients $w$ (which tests drive the screen) and the Fisher histogram.")
    st.markdown("#### When NOT to use it")
    st.markdown(
        "- Clouds that are clearly not elliptical (two lobes, arcs) or many interacting tests: use kNN (m13), SVM "
        "(m14 SVM & kernels) or trees (m15, m17).\n"
        "- Hundreds of WS columns and few failures: regularised logistic regression (m08 Ridge / lasso, m09) or "
        "PCA first (m22 PCA).\n"
        "- No fail labels at all, only 'find odd dies': use anomaly detection (m25 Anomaly detection).")
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(
        "- **Medicine**: separating patient groups from several lab values (Fisher's original use was iris species).\n"
        "- **Finance**: credit scoring and bankruptcy prediction from financial ratios (Altman Z-score is an LDA).\n"
        "- **Face / speech recognition**: Fisher projection (Fisherfaces) to reduce features before classifying.")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        r"1. Keep the defaults (both classes with $\sigma_1 = \sigma_2 = 1$ and correlation $r = 0.6$) -> the purple LDA line, orange QDA "
        "curve and black dashed truth almost coincide, and the three accuracy metrics match -> because the shapes "
        "really are equal, which is LDA's assumption.\n"
        r"2. Set class 1 sd of test 1 and test 2 to $\sigma = 3.0$ -> QDA's curve closes around the blue class, LDA stays a "
        "straight line, and QDA accuracy beats LDA -> because the classes now have very different spreads.\n"
        r"3. Set both correlations to $r = 0.9$, and the shifts to $\Delta_1 = 1.0$ and $\Delta_2 = -1.0$ -> in the Fisher charts "
        r"the right histograms separate much better than the left ones (higher $J$) -> because the best direction "
        "takes the narrow axis of the tilted clouds into account.\n"
        r"4. Keep different shapes and set points per class to $n = 20$ -> QDA test accuracy can fall below LDA -> because "
        "QDA is fitting its own shape to only a few points. Raise QDA reg_param to 0.3-0.5 and watch it recover.\n"
        r"5. Set the share of class 1 to $\pi_1 = 0.05$ -> all boundaries move toward the orange class -> because a rare class "
        "needs stronger evidence before a die is called class 1.")

_chart1, _ctl1, _notes1 = demo_block("12_lda_qda_1")
c0 = c1 = c2 = _ctl1
c0.markdown("**Class 0 (blue)**")
sd0x = c0.slider(r"class 0: sd of test 1, $\sigma_{1}$", 0.2, 3.0, 1.0, step=0.1,
                 help="Standard deviation (spread) of class 0 along test 1. Higher = the blue cloud is wider "
                      "horizontally.")
sd0y = c0.slider(r"class 0: sd of test 2, $\sigma_{2}$", 0.2, 3.0, 1.0, step=0.1,
                 help="Standard deviation of class 0 along test 2. Higher = the blue cloud is taller.")
r0 = c0.slider(r"class 0: correlation $r$", -0.95, 0.95, 0.6, step=0.05,
               help="How strongly test 1 and test 2 move together inside class 0. 0 = an upright ellipse; positive "
                    r"= tilted up to the right; negative = tilted down. Near $\pm 1$ = a thin, cigar-shaped cloud.")
c1.markdown("**Class 1 (orange)**")
sd1x = c1.slider(r"class 1: sd of test 1, $\sigma_{1}$", 0.2, 3.0, 1.0, step=0.1,
                 help="Spread of class 1 along test 1. If it differs from class 0, the shapes are unequal and QDA "
                      "should beat LDA.")
sd1y = c1.slider(r"class 1: sd of test 2, $\sigma_{2}$", 0.2, 3.0, 1.0, step=0.1,
                 help="Spread of class 1 along test 2. Unequal to class 0 = the true boundary curves.")
r1 = c1.slider(r"class 1: correlation $r$", -0.95, 0.95, 0.6, step=0.05,
               help="Correlation of the two tests inside class 1. If it equals class 0's (and the sds match), LDA's "
                    "shared-shape assumption is exactly true.")
c2.markdown("**Shift, size, prior**")
dx = c2.slider(r"class 1 mean shift, test 1, $\Delta_1$", -4.0, 4.0, 1.5, step=0.1,
               help=r"How far the centre of class 1 sits from class 0 along test 1. A bigger $|\Delta_1|$ = classes further "
                    "apart = higher accuracy for every method.")
dy = c2.slider(r"class 1 mean shift, test 2, $\Delta_2$", -4.0, 4.0, -1.0, step=0.1,
               help="How far the centre of class 1 sits from class 0 along test 2.")
n = c2.slider("points per class (before the 50/50 split)", 20, 1000, 300, step=10,
              help=r"Points are $2\times$ this number in total, split according to the share of class 1, then half train "
                   "and half test. Small = noisy estimates (QDA suffers most). Large = the fitted boundaries approach "
                   "the true one.")
prior1 = c2.slider(r"share of class 1, $\pi_1$", 0.05, 0.95, 0.5, step=0.05,
                   help="The prior: the fraction of all points that belong to class 1. Lower = class 1 is rare, so "
                        "the boundaries move toward class 1 and fewer points are called class 1.")
seed = c2.number_input("Seed", value=0, step=1,
                       help="Random-number seed. Change it to draw new data with the same settings and see how much "
                            "the results move by chance.")
reg = _ctl1.slider(r"QDA reg\_param $\lambda$: $\hat\Sigma_k \to (1-\lambda)\hat\Sigma_k + \lambda I$", 0.0, 1.0, 0.0, step=0.05,
                help="Regularisation for QDA. 0 = each class uses its own estimated covariance. Higher = each "
                     "covariance is blended with a round identity shape (no correlation, unit spread), which makes "
                     "QDA more stable with little data but less able to follow the true shapes. 1 = fully round.")


def cov(sx, sy, r):
    return np.array([[sx * sx, r * sx * sy], [r * sx * sy, sy * sy]])


def logpdf(X, mu, S):
    D = X - mu
    return -0.5 * (np.linalg.slogdet(S)[1] + np.einsum("ij,jk,ik->i", D, np.linalg.inv(S), D))


def ellipse(mu, S, nsig=2.0):
    vals, vecs = np.linalg.eigh(S)
    t = np.linspace(0, 2 * np.pi, 200)
    return (mu[:, None] + vecs @ (nsig * np.sqrt(vals)[:, None] * np.stack([np.cos(t), np.sin(t)]))).T


S0, S1 = cov(sd0x, sd0y, r0), cov(sd1x, sd1y, r1)
mu0, mu1 = np.zeros(2), np.array([dx, dy])
rng = np.random.default_rng(int(seed))
n_tot = 2 * int(n)
n1 = int(np.clip(round(prior1 * n_tot), 4, n_tot - 4))
n0 = n_tot - n1
X = np.vstack([rng.multivariate_normal(mu0, S0, n0), rng.multivariate_normal(mu1, S1, n1)])
y = np.r_[np.zeros(n0), np.ones(n1)].astype(int)
perm = rng.permutation(n_tot)
tr, te = perm[: n_tot // 2], perm[n_tot // 2:]
if np.bincount(y[tr], minlength=2).min() < 3:            # keep at least 3 of each class in training
    tr, te = perm, perm

lda = LinearDiscriminantAnalysis(store_covariance=True).fit(X[tr], y[tr])
qda = QuadraticDiscriminantAnalysis(reg_param=reg, store_covariance=True).fit(X[tr], y[tr])
Xbig = np.vstack([rng.multivariate_normal(mu0, S0, 20000), rng.multivariate_normal(mu1, S1, 20000)])
ybig = np.r_[np.zeros(20000), np.ones(20000)].astype(int)
w_big = np.where(ybig == 1, prior1 / 0.5, (1 - prior1) / 0.5)         # reweight to the chosen prior
bayes_pred = (logpdf(Xbig, mu1, S1) + np.log(prior1) > logpdf(Xbig, mu0, S0) + np.log(1 - prior1)).astype(int)
bayes_acc = float(np.average(bayes_pred == ybig, weights=w_big))

lda_acc, qda_acc = float(lda.score(X[te], y[te])), float(qda.score(X[te], y[te]))
qda_tr = float(qda.score(X[tr], y[tr]))
m1, m2, m3, m4 = st.columns(4)
m1.metric("LDA test accuracy", f"{lda.score(X[te], y[te]):.3f}")
m2.metric("QDA test accuracy", f"{qda.score(X[te], y[te]):.3f}")
m3.metric("Bayes (best possible)", f"{bayes_acc:.3f}")
m4.metric("train rows", f"{tr.size}")
with st.expander("What do these numbers mean?", expanded=False):
    st.markdown(
        "- **LDA / QDA test accuracy**: the share of the held-out half of the points classified correctly. Higher "
        "is better.\n"
        "- **Bayes (best possible)**: the accuracy of the true boundary on 40 000 fresh points, weighted to your "
        "class share. It is the ceiling set by how much the clouds overlap. A model within about 0.01 of it is "
        "essentially perfect. A small test set can even land slightly above it by luck.\n"
        "- **train rows**: how many points were used to fit the models (about half of the total).")
best = max(lda_acc, qda_acc)
if bayes_acc - best < 0.01:
    st.success(f"The best model ({'QDA' if qda_acc >= lda_acc else 'LDA'}, {best:.3f}) is within 0.01 of the Bayes "
               f"ceiling {bayes_acc:.3f}: nothing more can be gained on these data.")
if qda_acc - lda_acc > 0.02:
    st.info(f"QDA beats LDA by {qda_acc - lda_acc:.3f}: the two classes have different shapes, so the curved "
            "boundary pays off.")
elif lda_acc - qda_acc > 0.02:
    st.warning(f"LDA beats QDA by {lda_acc - qda_acc:.3f} on the test half (QDA train accuracy {qda_tr:.3f}). QDA is "
               "overfitting its extra shape parameters: get more points or raise reg_param.")
else:
    st.info(f"LDA and QDA are within 0.02 of each other ({lda_acc:.3f} vs {qda_acc:.3f}): choose the simpler LDA "
            "unless the shapes clearly differ.")
if bayes_acc < 0.75:
    st.warning(f"Even the best possible rule only reaches {bayes_acc:.3f}: the clouds overlap heavily. Increase the "
               "mean shift to separate the classes.")

st.markdown(r"**Live equation: the class scores $\delta_k(x)$ for one probe die**")
pq1 = pq2 = _ctl1
xq1 = pq1.slider("Probe die: test 1 $x_1$", -6.0, 6.0, float(round(dx / 2, 1)), step=0.1,
                 help="Pick the readings of one imaginary die. The page computes both class scores for it with the "
                      "numbers QDA and LDA learned, and marks it with a gold star on the chart.")
xq2 = pq2.slider("Probe die: test 2 $x_2$", -6.0, 6.0, float(round(dy / 2, 1)), step=0.1,
                 help="Second reading of the probe die (test 2).")
xq = np.array([xq1, xq2])
q_terms = []
for k in (0, 1):
    Sk = np.asarray(qda.covariance_[k])
    Dk = xq - qda.means_[k]
    q_terms.append((float(np.log(qda.priors_[k])), float(-0.5 * np.linalg.slogdet(Sk)[1]),
                    float(-0.5 * Dk @ np.linalg.solve(Sk, Dk))))
d_q = [sum(t) for t in q_terms]
d_check = float(qda.decision_function(xq[None, :])[0])
win = int(d_q[1] > d_q[0])
PI = sym("pi", r"\log\pi_k", 4)
DET = sym("det", r"\tfrac12\log|\Sigma_k|", 3)
MAH = sym("mah", r"\tfrac12 (x-\mu_k)^\top\Sigma_k^{-1}(x-\mu_k)", 1)
subs = r",\qquad ".join(
    rf"\delta_{k} = {val(q_terms[k][0], '.3f', 4)} - {val(-q_terms[k][1], '.3f', 3)} - {val(-q_terms[k][2], '.3f', 1)}"
    rf" = {d_q[k]:.3f}" for k in (0, 1))
live_equation(
    symbolic=rf"\text{{QDA:}}\quad \delta_k(x) = {PI} - {DET} - {MAH}",
    substituted=subs,
    result=rf"\delta_1 - \delta_0 = {d_q[1] - d_q[0]:.3f}\ (\text{{sklearn: }}{d_check:.3f})\ \Rightarrow\ \text{{class {win}}}",
    title=rf"QDA class score at $x = ({xq1:.1f}, {xq2:.1f})$ with the fitted priors, means and covariances "
          f"(reg_param = {reg:.2f}); the die goes to the larger score",
)
w_l = lda.coef_[0]
b_l = float(lda.intercept_[0])
s_l = float(w_l @ xq + b_l)
live_equation(
    symbolic=rf"\text{{LDA line:}}\quad {sym('w1', 'w_1', 5)}\,x_1 + {sym('w2', 'w_2', 5)}\,x_2 + {sym('b', 'b', 7)} = 0,"
             rf"\qquad w = \Sigma^{{-1}}(\mu_1 - \mu_0),\ \ b = -\tfrac12 (\mu_1 + \mu_0)^\top w + \log\frac{{\pi_1}}{{\pi_0}}",
    substituted=rf"{val(w_l[0], '.3f', 5)}\cdot{val(xq1, '.1f', 6)} + {val(w_l[1], '.3f', 5)}\cdot{val(xq2, '.1f', 6)}"
                rf" + {val(b_l, '.3f', 7)} = {s_l:.3f}",
    result=rf"\delta_1 - \delta_0 = {s_l:.3f}\ \Rightarrow\ \text{{class {int(s_l > 0)}}}\ (\text{{LDA}})",
    title="LDA: with one shared covariance the quadratic terms cancel, so the score is a straight line in x",
)
param_legend([
    (r"\log\pi_k", "prior term (larger for the common class)",
     f"{q_terms[0][0]:.3f},\\ {q_terms[1][0]:.3f}", 4),
    (r"\tfrac12\log|\Sigma_k|", "size-of-cloud penalty (a wider cloud gets a lower score)",
     f"{-q_terms[0][1]:.3f},\\ {-q_terms[1][1]:.3f}", 3),
    (r"\tfrac12 d_M^2", "half the squared Mahalanobis distance to the class centre (thick ellipses)",
     f"{-q_terms[0][2]:.3f},\\ {-q_terms[1][2]:.3f}", 1),
    (r"\mu_k", "fitted class centres (green crosses)",
     f"({qda.means_[0][0]:.2f}, {qda.means_[0][1]:.2f}),\\ ({qda.means_[1][0]:.2f}, {qda.means_[1][1]:.2f})", 2),
    (r"w,\ b", "LDA weights (sky-blue arrow, normal to the purple line) and offset",
     f"({w_l[0]:.3f}, {w_l[1]:.3f}),\\ {b_l:.3f}", 5),
    (r"x", "probe die (gold star)", f"({xq1:.1f}, {xq2:.1f})", 6),
])
st.caption(r"Move the probe sliders and watch the vermillion Mahalanobis term change in the equation and the gold "
           r"star move in the chart; move the class-1 share $\pi_1$ and watch the orange $\log\pi_k$ terms and the "
           r"grey $b$ change while the boundaries shift.")
use_style()
pad = 1.5
lo = np.minimum(X.min(0), [-3, -3]) - pad
hi = np.maximum(X.max(0), [3, 3]) + pad
gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 250), np.linspace(lo[1], hi[1], 250))
G = np.column_stack([gx.ravel(), gy.ravel()])
st.markdown("*In test terms: each dot is one test die, the x-axis is its test 1 reading and the y-axis its test "
            "2 reading, blue = class 0 (e.g. good dies) and orange = class 1 (e.g. dies that fail FT); the "
            "ellipses are the tolerance ellipses of each population and the lines are the screen boundaries.*")
fig, ax = new_figure(r"Boundaries $\delta_1(x) = \delta_0(x)$: LDA (purple), QDA (orange), true Bayes (dashed)", "test 1", "test 2", figsize=(8, 6))
ax.contourf(gx, gy, qda.predict_proba(G)[:, 1].reshape(gx.shape), levels=20, cmap="RdBu_r", alpha=0.25)
ax.scatter(*X[te][y[te] == 0].T, s=8, color="C0", alpha=0.6)
ax.scatter(*X[te][y[te] == 1].T, s=8, color="C1", alpha=0.6)
ax.plot(*ellipse(mu0, S0).T, color="C0", lw=2)
ax.plot(*ellipse(mu1, S1).T, color="C1", lw=2)
truth = (logpdf(G, mu1, S1) + np.log(prior1) - logpdf(G, mu0, S0) - np.log(1 - prior1)).reshape(gx.shape)
for field, col, ls in [(lda.decision_function(G).reshape(gx.shape), "C4", "-"),
                       (qda.decision_function(G).reshape(gx.shape), "C1", "-"), (truth, "k", "--")]:
    if field.min() < 0 < field.max():
        ax.contour(gx, gy, field, levels=[0.0], colors=col, linewidths=2, linestyles=ls)
for k in (0, 1):
    ax.plot(*qda.means_[k], "X", color=PARAM_COLORS[2], ms=12, mec="k", zorder=6)
    ax.annotate(rf"$\mu_{k}$", qda.means_[k], xytext=(8, -14), textcoords="offset points", color=PARAM_COLORS[2],
                fontsize=13, fontweight="bold")
mid = 0.5 * (qda.means_[0] + qda.means_[1])
w_dir = w_l / max(np.linalg.norm(w_l), 1e-12)
ax.annotate("", xy=mid + 1.5 * w_dir, xytext=mid, arrowprops=dict(arrowstyle="->", color=PARAM_COLORS[5], lw=2.5))
ax.annotate(r"$w$", mid + 1.6 * w_dir, color=PARAM_COLORS[5], fontsize=14)
ax.plot([xq1], [xq2], "*", color=PARAM_COLORS[6], ms=18, mec="k", zorder=7)
ax.annotate(rf"$\delta_1 - \delta_0 = {d_q[1] - d_q[0]:.2f}$", (xq1, xq2), xytext=(10, 10), textcoords="offset points",
            color=PARAM_COLORS[6], fontsize=10, bbox=dict(boxstyle="round", fc="white", alpha=0.8))
ax.set_xlim(lo[0], hi[0])
ax.set_ylim(lo[1], hi[1])
_chart1.pyplot(fig)
plt.close(fig)
_notes1.caption("How to read this chart: x = test 1, y = test 2. Dots = the test half of the points (blue = class 0, "
           r"orange = class 1). Thick ellipses = the true $2\sigma$ shape of each class. Background colour = QDA's "
           r"$P(\text{class 1} \mid x)$, from blue to red. Purple line = LDA boundary, orange curve = QDA boundary, black dashed = the "
           r"true best boundary (a line is missing if it falls outside the plotted area). Green crosses = fitted "
           r"class means $\mu_k$, sky-blue arrow = LDA weight vector $w$, gold star = your probe die. Good: the fitted boundary "
           "lies on the dashed one. Bad: QDA wiggles away from it (overfitting) or LDA's straight line cannot follow "
           "a curved truth.")

st.subheader("Fisher projection: the best single direction")
Sw = sum((X[tr][y[tr] == k] - X[tr][y[tr] == k].mean(0)).T @ (X[tr][y[tr] == k] - X[tr][y[tr] == k].mean(0)) for k in (0, 1))
dm = X[tr][y[tr] == 1].mean(0) - X[tr][y[tr] == 0].mean(0)
w_f = np.linalg.solve(Sw, dm)
w_f /= np.linalg.norm(w_f)
w_m = dm / max(np.linalg.norm(dm), 1e-12)


def ratio(w):
    return float((w @ dm) ** 2 / (w @ Sw @ w))


fig2, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for a, w, name in [(axes[0], w_m, "onto the mean difference"), (axes[1], w_f, "onto the Fisher direction")]:
    a.hist(X[te][y[te] == 0] @ w, bins=40, alpha=0.6, color="C0")
    a.hist(X[te][y[te] == 1] @ w, bins=40, alpha=0.6, color="C1")
    a.set(title=rf"{name}: $J = {ratio(w):.4f}$", xlabel=r"projected value $w^\top x$")
plt.tight_layout()
st.pyplot(fig2)
plt.close(fig2)
st.write(rf"Fisher direction $w = S_W^{{-1}}\Delta\mu$, normalised: $w = ({w_f[0]:.3f},\ {w_f[1]:.3f})$; "
         r"$J(w) = \dfrac{(w^\top \Delta\mu)^2}{w^\top S_W w}$ = between-class / within-class spread of the "
         r"projection ($\Delta\mu = \bar x_1 - \bar x_0$, $S_W$ = within-class scatter matrix). Fisher's direction "
         r"maximises $J$; it equals the LDA weight direction.")
st.caption("How to read these charts: every test point is squashed onto one line (a single combined score), and "
           "the histograms show that score for class 0 (blue) and class 1 (orange). Left: the line joining the two "
           r"class means. Right: Fisher's direction, which also accounts for the shape of the clouds. "
           r"$J = (\text{gap between the class means})^2 / (\text{spread within the classes})$, measured on training "
           r"data. Good: two well-separated humps and a high $J$. Bad: heavily overlapping humps.")
j_m, j_f = ratio(w_m), ratio(w_f)
if j_m > 0 and j_f > 1.2 * j_m:
    st.info(rf"Fisher's direction separates the classes {j_f / j_m:.1f} times better ($J$) than the plain mean "
            "difference: the correlation inside the classes matters, so combine the two tests rather than "
            "looking at each alone.")
else:
    st.info(r"Fisher's direction and the mean difference give almost the same $J$: the clouds are close to round "
            "or the shift lies along their long axis, so the plain mean difference is already a good direction.")

st.info(r"Things to try: equal shapes (LDA, QDA and Bayes agree); make class 1 much wider (QDA's curve closes around class 0, "
        r"LDA cannot follow); correlation $r = +0.9$ vs $r = -0.9$ with a shift across the narrow axis (Fisher beats the mean "
        "difference); 20 points per class with very different shapes (QDA overfits, try reg_param); share of class 1 "
        r"$\pi_1 = 0.05$ (the boundary moves toward the rare class).")

st.subheader("Key takeaways")
st.markdown(
    "- LDA and QDA model each class as a Gaussian cloud and classify a point by Bayes' rule.\n"
    r"- LDA = one shared shape $\Sigma$ -> straight boundary $w^\top x + b = 0$, few parameters, stable with little data.\n"
    r"- QDA = one shape $\Sigma_k$ per class -> curved boundary, more flexible, but it overfits on small samples; "
    r"reg\_param $\lambda$ helps.\n"
    "- Fisher's direction (the same as the LDA weights) is the single combination of tests that best separates "
    "the classes. It is useful as one 'combined score' for screening.\n"
    "- The prior shifts the boundary: a rare class needs stronger evidence.")
st.markdown("**Key formula**")
st.latex(r"\delta_k(x) = \log\pi_k - \tfrac12\log|\Sigma_k| - \tfrac12 (x-\mu_k)^\top\Sigma_k^{-1}(x-\mu_k)")
st.markdown(
    "- $\\delta_k(x)$: the score of class $k$ for a point $x$; the point goes to the class with the highest score.\n"
    "- $\\pi_k$: the prior (share) of class $k$; $x = (x_1, x_2)$: the two test readings of a die.\n"
    "- $\\mu_k$: the class mean (centre of the cloud); $\\Sigma_k$: the class covariance (spread and correlation).\n"
    "- $|\\Sigma_k|$: its determinant (the size of the cloud); $(x-\\mu_k)^\\top\\Sigma_k^{-1}(x-\\mu_k)$: the "
    "squared Mahalanobis distance, the distance from the centre measured in the cloud's own units.\n"
    "- QDA uses a separate $\\Sigma_k$ per class. LDA uses one shared $\\Sigma$, so the quadratic terms cancel and "
    "the boundary is a straight line.")
st.markdown("**Go deeper:** `modules/b1_linear/m12_lda_qda/lesson.ipynb`")
module_nav("m12_lda_qda")
