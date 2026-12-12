"""m14 SVM & kernels explorer: kernel, C and gamma sliders, margin and support vectors, hinge loss of a probe die."""
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import pairwise_kernels
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.data import ws_ring_screen  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import new_figure, use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import module_nav, page_header  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402

page_header("m14_svm_kernels", "m14 Support vector machine & kernels explorer")
st.write("Dies with two wafer-sort readings in very different units (vref in mV, IDD in mA). A die fails final test "
         "when it sits far from nominal in either direction, so the fail region is a ring around a good core: no "
         "straight line can separate it. Lots A-C train the SVM, lot D tests it.")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "A **support vector machine (SVM)** draws the boundary between pass and fail dies that leaves the **widest "
        "empty street** (the *margin*) between the two classes. Only the dies on the edge of the street or inside it "
        "decide where the boundary goes: they are the **support vectors**; every other die could be deleted without "
        "changing the answer. Real data overlap, so the SVM lets some dies sit inside the street or on the wrong side "
        r"and pays a penalty for each one, the **hinge loss** $\max(0,\ 1 - y\,f(x))$. The knob $C$ sets the price: large $C$ = "
        "few violations allowed (narrow street, flexible boundary), small $C$ = many allowed (wide street, smooth boundary).\n\n"
        r"For curved boundaries the SVM uses the **kernel trick**: it compares dies with a similarity $K(x, x')$ instead "
        r"of a plain dot product. The **RBF kernel** $K = e^{-\gamma\lVert x - x'\rVert^2}$ says 'two dies are similar when their "
        r"readings are close'; $\gamma$ sets how close is close. Large $\gamma$ = each support vector only influences its "
        "immediate neighbourhood (wiggly islands); small $\\gamma$ = broad influence (smooth boundary). Because the kernel "
        "uses distances, the readings must be **standardised** first, as in kNN (m13).\n\n"
        "**Analogy:** laying a road between two villages (pass dies and fail dies) as wide as possible; only the "
        "houses at the road edge (support vectors) fix where the road runs.")
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m14 SVM & kernels", [
        {"concept": r"Soft-margin SVM: maximise the margin $2/\lVert w\rVert$ with hinge-loss penalty $C$",
         "formula": r"\min_{w,b}\ \tfrac12\lVert w\rVert^2 + C\sum_i \max\big(0,\ 1 - y_i(w^\top x_i + b)\big)",
         "ds_role": "Non-parametric (local) classifier",
         "ds_detail": "A margin-based classifier compared with m09 logistic regression (same linear score, log-loss instead of "
                      "hinge), m13 kNN and the trees / boosting of m15-m17; the hinge loss reappears in m31 neural nets.",
         "elec": "Nonlinear WS screen boundary for FT fails",
         "elec_detail": "Data: one row per die, 2-10 standardised WS parametrics, FT pass/fail. Decision: reject at WS "
                        r"when $f(x) > \theta$, with $\theta$ chosen on training lots from overkill vs escape cost. "
                        "Pitfall: tuning $C$ and $\\gamma$ on the same lots you report on; tune with lot-grouped CV."},
        {"concept": r"Kernel trick: replace $x^\top x'$ by $K(x, x')$ (RBF, polynomial)",
         "formula": r"f(x) = \sum_{i \in SV} \alpha_i y_i K(x_i, x) + b,\qquad K(x,x') = e^{-\gamma\lVert x - x'\rVert^2}",
         "ds_role": "Feature engineering",
         "ds_detail": "An implicit, infinite set of nonlinear features without building them; the same kernels drive m27 "
                      "Gaussian processes and the kernel PCA idea of m22.",
         "elec": "Two-sided / ring-shaped spec windows",
         "elec_detail": "Data: parametrics whose fail region surrounds a good core (marginal dies high OR low). Decision: "
                        "a closed screen region instead of one-sided limits. Pitfall: unscaled units (mV vs mA) let one "
                        "test dominate the distance; always standardise on training lots."},
        {"concept": r"Platt scaling: a sigmoid on the SVM score",
         "formula": r"P(\text{fail}\mid x) = \frac{1}{1 + e^{A f(x) + B}}",
         "ds_role": "Decision threshold / cost-sensitive decisions",
         "ds_detail": "Turns the uncalibrated SVM score into a probability, so the cost threshold of m09 applies; "
                      "calibration is treated in depth in m44.",
         "elec": "Cost-based kill rule from an SVM score",
         "elec_detail": "Data: cross-validated SVM scores and FT labels from training lots. Decision: reject when "
                        r"$P \ge 1/(1 + c_{\text{esc}}/c_{\text{ovk}})$. Pitfall: fitting $A, B$ on the same dies the SVM "
                        "was trained on gives over-confident probabilities; use cross-validated scores."},
        {"concept": r"One-class SVM: a boundary around normal dies only",
         "formula": r"\min_{w,\rho,\xi}\ \tfrac12\lVert w\rVert^2 + \frac{1}{\nu n}\sum_i \xi_i - \rho",
         "ds_role": "Outlier / anomaly rule",
         "ds_detail": "Learns the support of the passing population without fail labels; previewed here, treated in "
                      "m25 anomaly detection next to isolation forest and LOF.",
         "elec": "Unsupervised outlier screen (new product, no FT fails yet)",
         "elec_detail": "Data: WS parametrics of good dies from qualification lots. Decision: flag dies outside the "
                        r"learnt region; $\nu$ is roughly the share flagged. Pitfall: required PAT limits come from "
                        "ADI0941 and the customer; the model proposes, it does not replace them."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        "1. From the die-level parquet (one row per die), pick 2-10 informative WS columns and the FT label; impute or "
        "drop missing values using training lots only.\n"
        "2. Put `StandardScaler()` and `SVC(kernel='rbf')` in one `make_pipeline`, so the scaling is learnt on the "
        "training lots only.\n"
        r"3. Tune $C \in 10^{-2..3}$ and $\gamma \in 10^{-2..1}$ with `GridSearchCV(cv=GroupKFold(...), groups=lot)`, "
        "scoring average precision (fails are rare).\n"
        "4. Choose the reject threshold on the cross-validated training scores, then report capture, overkill and "
        "escapes once, on the held-out lot.")
    st.markdown("#### When NOT to use it")
    st.markdown(
        "- More than about 20 000 dies: kernel SVM training grows like $n^2$ to $n^3$; use `LinearSVC`, "
        "gradient boosting (m17) or a kernel approximation (`Nystroem`).\n"
        "- You need readable test limits: use a decision tree (m15).\n"
        "- You need calibrated probabilities out of the box: use logistic regression (m09) or boosting (m17).\n"
        "- Many irrelevant WS columns: distances lose meaning (m13); select features first.")
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(
        "- **Text classification** (spam, topic): linear SVMs on word counts were the standard for years.\n"
        "- **Bioinformatics**: string kernels on DNA / protein sequences.\n"
        "- **Image recognition** (before deep learning): RBF SVMs on hand-made features such as HOG.")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        "1. Choose kernel **linear** -> test accuracy falls to about the fail-free share and the support-vector count "
        "explodes -> because no straight line can cut a ring; the SVM gives up and calls almost everything one class.\n"
        r"2. Choose **rbf**, $C = 1$, $\gamma = 1$ -> a closed boundary around the good core appears -> because the RBF "
        "kernel measures closeness, so 'far from the core' becomes learnable.\n"
        r"3. Set $\gamma = 100$ -> islands around single dies, train accuracy near 1, test accuracy drops -> each support "
        "vector now only reaches its immediate neighbours (overfitting).\n"
        r"4. Set $C = 0.01$ -> the street (dashed lines) widens, about half the dies become support vectors and the "
        "SVM predicts 'pass' almost everywhere -> violations are cheap, so it prefers a wide margin over fitting the data.\n"
        "5. Untick **standardise** -> the boundary turns into vertical bands -> vref (mV) varies about 30 times more "
        "than IDD (mA), so the distance only sees vref.\n"
        "6. Move the probe sliders and switch its label -> watch its score $f(x)$, its margin $y f(x)$ and its hinge "
        "loss in the equation and on the right-hand chart.")

_chart1, _ctl1, _notes1 = demo_block("14_svm_kernels_1")
c1 = c2 = c3 = _ctl1
kernel = c1.selectbox("kernel", ["rbf", "poly", "linear"], index=0,
                      help="How two dies are compared. linear: plain dot product, straight boundary. poly: "
                           r"$(\gamma x^\top x' + 1)^d$, curved boundary of degree $d$. rbf: $e^{-\gamma\lVert x - x'\rVert^2}$, "
                           "similarity by closeness, any closed shape. Recommended start: rbf.")
C = c1.select_slider("$C$ (price of a margin violation)", options=[0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0],
                     value=1.0, help="How much each die inside the street or on the wrong side costs. Small C = wide "
                                     "street, smooth boundary, many support vectors (underfit risk). Large C = narrow "
                                     "street, boundary bends around single dies (overfit risk). Tune by CV; start at 1.")
gamma = c2.select_slider(r"$\gamma$ (kernel width, rbf / poly)", options=[0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0],
                         value=1.0, help=r"rbf: how fast similarity decays with distance; the reach of one support vector "
                                         r"is about $1/\sqrt{\gamma}$ standard deviations. Small = smooth, large = islands. "
                                         "sklearn's default 'scale' equals 1/(n_features * variance) = 0.5 here after "
                                         "standardising. Ignored by the linear kernel.")
degree = c2.slider("degree $d$ (poly only)", 1, 6, 2,
                   help="Polynomial degree of the poly kernel. 2 can already draw an ellipse (a ring boundary); higher "
                        "degrees bend more and become numerically unstable. Ignored by rbf and linear.")
n = c3.slider("number of dies", 60, 800, 300, step=20,
              help="Total dies drawn (lots A-C train, lot D tests). Kernel SVM cost grows quickly with n.")
flip = c3.slider("label noise (share of flipped FT results)", 0.0, 0.3, 0.03, step=0.01,
                 help="Share of dies whose FT result is flipped at random (tester noise, marginal dies). More noise = "
                      "more overlap, more support vectors, and large C overfits more.")
standardise = c3.checkbox("standardise features (StandardScaler)", value=True,
                          help=r"Rescale each reading to $z_j = (x_j - \bar x_j)/s_j$ with training-lot mean and sd. "
                               "Mandatory for rbf / poly kernels: they use distances, so units matter.")
seed = c3.number_input("Seed", value=0, step=1, help="Random seed of the synthetic dies. Change it to see how much the "
                                                     "boundary and the support vectors vary by chance.")

df = ws_ring_screen(int(n), flip=float(flip), seed=int(seed))
Xraw = df[["vref_ws_mv", "idd_ws_ma"]].to_numpy()
y01 = df["ft_fail"].to_numpy()
ypm = np.where(y01 == 1, 1.0, -1.0)
tr = (df["lot"] != "D").to_numpy()
if tr.all() or (~tr).all() or len(np.unique(y01[tr])) < 2:
    st.error("This seed / size gives a lot split without both classes. Change the seed or add dies.")
    st.stop()
scaler = StandardScaler().fit(Xraw[tr]) if standardise else None
X = scaler.transform(Xraw) if standardise else Xraw.copy()
svc = SVC(kernel=kernel, C=float(C), gamma=float(gamma), degree=int(degree), coef0=1.0, max_iter=200000)
with warnings.catch_warnings(record=True) as wlist:
    warnings.simplefilter("always", ConvergenceWarning)
    svc.fit(X[tr], ypm[tr])
converged = not any(issubclass(w_.category, ConvergenceWarning) for w_ in wlist)
acc_tr = float(np.mean(svc.predict(X[tr]) == ypm[tr]))
acc_te = float(np.mean(svc.predict(X[~tr]) == ypm[~tr]))
n_sv = int(svc.n_support_.sum())
alpha = np.abs(svc.dual_coef_[0])
bounded = alpha >= float(C) * (1 - 1e-6)
logit_acc = float(LogisticRegression().fit(X[tr], ypm[tr]).score(X[~tr], ypm[~tr]))
m1, m2, m3, m4 = st.columns(4)
m1.metric("test accuracy (lot D)", f"{acc_te:.3f}")
m2.metric("train accuracy (lots A-C)", f"{acc_tr:.3f}")
m3.metric("support vectors", f"{n_sv} of {int(tr.sum())}")
m4.metric("logistic regression, lot D", f"{logit_acc:.3f}")
with st.expander("What do these numbers mean?", expanded=False):
    st.markdown(
        "- **test accuracy (lot D)**: share of lot-D dies classified correctly by the SVM; lot D was never seen in training.\n"
        "- **train accuracy**: the same on lots A-C. Much higher than test = overfitting.\n"
        r"- **support vectors**: training dies with $\alpha_i > 0$ (on or inside the street). Only these enter $f(x)$. "
        "A very high share means violations are cheap (small C) or the kernel cannot fit the shape.\n"
        "- **logistic regression, lot D**: a straight-line baseline (m09) on the same inputs, to show what the "
        "kernel adds.")
if not converged:
    st.warning("libsvm hit its iteration limit (200 000): the solution is approximate. This happens with very large "
               "C and unscaled data; standardise or lower C.")
if kernel == "linear" and acc_te < 0.8:
    st.warning(f"Linear kernel: test accuracy {acc_te:.3f}. The fail region is a ring around the good core; no straight "
               "line can cut it, so the SVM defaults toward one class. Choose rbf or poly.")
elif acc_tr - acc_te > 0.08:
    st.warning(f"Train {acc_tr:.3f} vs test {acc_te:.3f}: the boundary is fitted to single dies (C = {C:g}, "
               f"gamma = {gamma:g}). Lower gamma or C.")
elif n_sv > 0.7 * tr.sum():
    st.info(f"{n_sv} of {int(tr.sum())} training dies are support vectors: the street is very wide (small C) or very "
            "soft. Predictions are still possible, but slower and smoother than needed.")
else:
    st.success(f"Train {acc_tr:.3f} vs test {acc_te:.3f} with {n_sv} support vectors: a sensible balance.")
if not standardise and kernel != "linear":
    st.warning("Standardising is off: vref (sd about 1.5 mV) dwarfs IDD (sd about 0.05 mA) in every distance, so the "
               "kernel effectively sees vref only. Tick 'standardise'.")

st.markdown(r"**Live equation: the SVM score and the hinge loss of one probe die**")
p1 = p2 = p3 = _ctl1
pv = p1.slider("Probe die: vref_ws (mV)", 1245.0, 1255.0, 1252.5, step=0.1,
               help="WS vref reading of one imaginary die. The page computes its kernel similarity to every support "
                    "vector, its score f(x) and its hinge loss.")
pi = p2.slider("Probe die: idd_ws (mA)", 3.05, 3.35, 3.22, step=0.005,
               help="WS supply current of the probe die, in mA.")
plab = p3.radio("Probe die FT result (its label y)", ["fail (y = +1)", "pass (y = -1)"], index=0, horizontal=True,
                help="The hinge loss needs a true label. Pick what the probe die really did at FT.")
yp = 1.0 if plab.startswith("fail") else -1.0
q = np.array([[pv, pi]])
qs = scaler.transform(q) if standardise else q
kvals = pairwise_kernels(svc.support_vectors_, qs, metric=kernel,
                         **({"gamma": float(gamma)} if kernel == "rbf" else
                            {"gamma": float(gamma), "degree": int(degree), "coef0": 1.0} if kernel == "poly" else {}))[:, 0]
terms = svc.dual_coef_[0] * kvals
b = float(svc.intercept_[0])
f_q = float(terms.sum() + b)
f_skl = float(svc.decision_function(qs)[0])
margin_q = yp * f_q
hinge_q = max(0.0, 1.0 - margin_q)
order = np.argsort(-np.abs(terms))[:3]
kern_tex = {"rbf": rf"K(x_i, x) = e^{{-{sym('g', r'\gamma', 1)}\lVert x_i - x\rVert^2}}",
            "poly": rf"K(x_i, x) = ({sym('g', r'\gamma', 1)}\,x_i^\top x + 1)^{{{int(degree)}}}",
            "linear": r"K(x_i, x) = x_i^\top x"}[kernel]
sub_terms = " + ".join(rf"{val(svc.dual_coef_[0][k], '.3g', 4)}\cdot{val(kvals[k], '.3g', 5)}" for k in order)
rest = float(terms.sum() - terms[order].sum())
live_equation(
    symbolic=(rf"f(x) = \sum_{{i \in SV}} {sym('a', r'\alpha_i y_i', 4)}\,{sym('K', r'K(x_i, x)', 5)} + {sym('b', 'b', 2)},"
              rf"\quad {kern_tex},\quad \ell_{{\text{{hinge}}}} = \max\big(0,\ 1 - {sym('y', 'y', 3)}\,f(x)\big),"
              rf"\quad 0 \le \alpha_i \le {sym('C', 'C', 0)}"),
    substituted=(rf"f(x) = {sub_terms} + {val(rest, '.3g', 4)}\ (\text{{{max(n_sv - len(order), 0)} more SVs}}) + {val(b, '.3g', 2)},"
                 rf"\quad \ell = \max\big(0,\ 1 - {val(yp, '.0f', 3)}\cdot{val(f_q, '.3f')}\big)"),
    result=(rf"f(x) = {f_q:.3f}\ (\text{{sklearn: }}{f_skl:.3f})\ \Rightarrow\ "
            + (r"\text{predict fail}" if f_q > 0 else r"\text{predict pass}")
            + rf",\qquad y f(x) = {margin_q:.3f},\qquad \ell_{{\text{{hinge}}}} = {hinge_q:.3f}"),
    title="Score of the probe die = weighted similarity to the support vectors (3 largest terms shown) plus the "
          "intercept; hinge loss of that score for the label you chose",
)
param_legend([
    ("C", "upper bound of every $\\alpha_i$; dies at the bound (squares) are margin violators", f"{C:g}", 0),
    (r"\gamma", "kernel width (rbf / poly); larger = shorter reach", f"{gamma:g}" if kernel != "linear" else r"\text{unused}", 1),
    ("b", "intercept: shifts the solid boundary f(x) = 0", f"{b:.3f}", 2),
    ("y", "label of the probe die (purple star)", f"{yp:+.0f}", 3),
    (r"\alpha_i y_i", "dual weight of a support vector (circled dies); largest shown", f"{svc.dual_coef_[0][order[0]]:.3g}", 4),
    (r"K(x_i, x)", "similarity of the probe to that support vector (sky-blue lines)", f"{kvals[order[0]]:.3g}", 5),
])
st.caption(r"Move $C$ and watch the squares (dies with $\alpha_i = C$) appear or vanish; move $\gamma$ and watch the "
           r"similarities $K$ in the equation shrink as the reach falls; move the probe and watch $f(x)$, the purple star "
           "and the point on the hinge-loss curve move together.")

use_style()
pad = 0.15
lo, hi = Xraw.min(0), Xraw.max(0)
span = hi - lo
gx, gy = np.meshgrid(np.linspace(min(lo[0], pv) - pad * span[0], max(hi[0], pv) + pad * span[0], 160),
                     np.linspace(min(lo[1], pi) - pad * span[1], max(hi[1], pi) + pad * span[1], 160))
G = np.column_stack([gx.ravel(), gy.ravel()])
F = svc.decision_function(scaler.transform(G) if standardise else G).reshape(gx.shape)
sv_raw = scaler.inverse_transform(svc.support_vectors_) if standardise else svc.support_vectors_
st.markdown("*In test terms: each dot is one die, x = its WS vref reading (mV), y = its WS supply current (mA); red = "
            "failed FT, blue = passed. The solid line is the SVM screen limit, the dashed lines are the edges of the "
            "'safety street', and the circled dies are the only ones that set the limit.*")
fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.6, 1]})
ax = axes[0]
vmax = max(float(np.percentile(np.abs(F), 98)), 1.0)
ax.contourf(gx, gy, np.clip(F, -vmax, vmax), levels=21, cmap="RdBu_r", alpha=0.35)
ax.contour(gx, gy, F, levels=[0.0], colors="k", linewidths=2.0)
ax.contour(gx, gy, F, levels=[-1.0, 1.0], colors=[PARAM_COLORS[0]], linestyles="--", linewidths=1.4)
ax.scatter(*Xraw[tr].T, c=y01[tr], cmap="RdBu_r", s=12, edgecolors="k", linewidths=0.2)
ax.scatter(*Xraw[~tr].T, c=y01[~tr], cmap="RdBu_r", s=22, marker="^", edgecolors="k", linewidths=0.4)
ax.scatter(*sv_raw[~bounded].T, s=70, facecolors="none", edgecolors=PARAM_COLORS[4], linewidths=1.4,
           label=r"support vector, $0 < \alpha_i < C$ (on the margin)")
ax.scatter(*sv_raw[bounded].T, s=70, marker="s", facecolors="none", edgecolors=PARAM_COLORS[0], linewidths=1.2,
           label=r"support vector, $\alpha_i = C$ (violator)")
for k in order:
    ax.plot([pv, sv_raw[k, 0]], [pi, sv_raw[k, 1]], color=PARAM_COLORS[5], lw=1.5)
ax.plot([pv], [pi], "*", color=PARAM_COLORS[3], ms=18, mec="k", zorder=7, label="probe die $x$")
ax.annotate(rf"$f(x) = {f_q:.2f}$", (pv, pi), xytext=(10, 10), textcoords="offset points", color=PARAM_COLORS[3],
            bbox=dict(boxstyle="round", fc="white", alpha=0.85))
ax.plot([], [], "k-", label=r"boundary $f(x) = 0$")
ax.plot([], [], "--", color=PARAM_COLORS[0], label=r"margin $f(x) = \pm 1$")
ax.set(xlabel=r"vref$_{ws}$ (mV)", ylabel=r"IDD$_{ws}$ (mA)",
       title=rf"{kernel} SVM, $C = {C:g}$" + (rf", $\gamma = {gamma:g}$" if kernel != "linear" else ""))
ax.legend(fontsize=7, loc="upper left")
ax2 = axes[1]
mgrid = np.linspace(-3, 3, 400)
ax2.plot(mgrid, np.maximum(0, 1 - mgrid), color=PARAM_COLORS[1], lw=2.4, label=r"hinge $\max(0, 1 - yf)$")
ax2.plot(mgrid, (mgrid <= 0).astype(float), color=PARAM_COLORS[7], lw=1.5, label="0-1 loss (misclassified)")
ax2.plot(mgrid, np.logaddexp(0, -mgrid) / np.log(2), color=PARAM_COLORS[2], lw=1.5, ls=":",
         label=r"log-loss $\log_2(1 + e^{-yf})$ (m09)")
mq = float(np.clip(margin_q, -3, 3))
ax2.plot([mq], [max(0.0, 1 - mq)], "*", color=PARAM_COLORS[3], ms=18, mec="k", zorder=5)
ax2.axvline(1.0, color=PARAM_COLORS[0], ls="--", lw=1)
ax2.axvline(0.0, color="k", lw=0.8)
ax2.set(xlabel=r"margin $y\,f(x)$", ylabel="loss", title="loss of the probe die", ylim=(-0.1, 4.2))
ax2.legend(fontsize=8)
plt.tight_layout()
_chart1.pyplot(fig)
plt.close(fig)
_notes1.caption("How to read this chart. **Left:** background colour = SVM score $f(x)$ (red = fail side, blue = pass "
           "side); solid black line = the screen boundary $f(x) = 0$; dashed blue lines = the margin $f(x) = \\pm 1$. "
           "Dots = training dies (lots A-C), triangles = lot-D test dies, coloured by their true FT result. Green "
           "circles = support vectors on the margin, blue squares = support vectors at the bound $C$ (inside the street "
           "or misclassified). Sky-blue lines join the probe (purple star) to the three support vectors that contribute "
           "most to its score. Good: a closed boundary around the blue core with most triangles on their own colour. "
           "Bad: vertical bands (no scaling), small islands (gamma too large) or no boundary at all (linear kernel). "
           "**Right:** loss against the margin $y f(x)$: the hinge loss is 0 once a die is beyond its margin "
           "($y f \\ge 1$), grows linearly otherwise, and is a convex upper bound on the 0-1 loss, like the log-loss of "
           "m09. The star is the probe die.")
if hinge_q == 0:
    st.info(rf"The probe die is beyond its margin ($y f = {margin_q:.2f} \ge 1$): hinge loss 0. In training such a die "
            r"would have $\alpha_i = 0$, i.e. not be a support vector.")
elif margin_q > 0:
    st.info(rf"The probe die is classified correctly but sits inside the street ($0 < y f = {margin_q:.2f} < 1$): it "
            rf"pays a hinge loss of {hinge_q:.2f} and would be a support vector.")
else:
    st.warning(rf"The probe die is on the wrong side ($y f = {margin_q:.2f} \le 0$): misclassified, hinge loss "
               rf"{hinge_q:.2f}; in training it would sit at $\alpha_i = C$.")

st.subheader("Validation curve: train vs test accuracy as $C$ grows")
Cs = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
acc_c = []
for c_ in Cs:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        m_ = SVC(kernel=kernel, C=c_, gamma=float(gamma), degree=int(degree), coef0=1.0, max_iter=50000).fit(X[tr], ypm[tr])
    acc_c.append((m_.score(X[tr], ypm[tr]), m_.score(X[~tr], ypm[~tr]), int(m_.n_support_.sum())))
acc_c = np.array(acc_c)
fig3, ax3 = new_figure(rf"{kernel} kernel" + (rf", $\gamma = {gamma:g}$" if kernel != "linear" else ""),
                       r"$C$ (log scale)", "accuracy", figsize=(8, 3.6))
ax3.semilogx(Cs, acc_c[:, 0], "o-", label="train (lots A-C)")
ax3.semilogx(Cs, acc_c[:, 1], "s-", label="test (lot D)")
ax3.axvline(float(C), color=PARAM_COLORS[0], ls=":", label=rf"your $C = {C:g}$")
ax3b = ax3.twinx()
ax3b.semilogx(Cs, acc_c[:, 2], "^--", color=PARAM_COLORS[4], alpha=0.7)
ax3b.set_ylabel("number of support vectors", color=PARAM_COLORS[4])
ax3b.grid(False)
ax3.legend(fontsize=8, loc="lower right")
st.pyplot(fig3)
plt.close(fig3)
st.caption("How to read this chart: x = the penalty $C$ on a log scale, left axis = accuracy on the training lots and "
           "on lot D, right axis (green triangles) = number of support vectors. Small $C$ (left) = wide margin, many "
           "support vectors, possible underfit. Large $C$ (right) = training accuracy keeps rising while lot-D "
           "accuracy flattens or falls: overfitting. Good choice: where the lot-D curve peaks. The dotted line is "
           "your current $C$.")
best_c = Cs[int(np.argmax(acc_c[:, 1]))]
st.info(f"On this draw, lot-D accuracy peaks at C = {best_c:g} ({acc_c[:, 1].max():.3f}). In practice choose C by "
        "cross-validation grouped by lot, never on the lot you report.")

st.subheader("Key takeaways")
st.markdown(
    r"- The SVM maximises the margin $2/\lVert w\rVert$; the soft margin adds a hinge-loss penalty $C\sum_i \max(0, 1 - y_i f(x_i))$.\n"
    r"- Only support vectors ($\alpha_i > 0$) define the boundary: $f(x) = \sum_{i \in SV}\alpha_i y_i K(x_i, x) + b$.\n"
    r"- The kernel trick gives curved boundaries without building features; RBF $\gamma$ sets the reach of each support vector.\n"
    r"- $C$ and $\gamma$ together control over- and underfitting: tune them jointly by lot-grouped CV.\n"
    "- Standardising is mandatory, and the score is not a probability: use Platt scaling for a cost-based threshold.")
st.markdown("**Key formula**")
st.latex(r"\min_{w,b}\ \frac12\lVert w\rVert^2 + C\sum_{i=1}^{n}\max\big(0,\ 1 - y_i f(x_i)\big),\qquad "
         r"f(x) = \sum_{i \in SV}\alpha_i y_i K(x_i, x) + b,\qquad 0 \le \alpha_i \le C")
st.markdown(
    r"- $w$, $b$: the boundary's normal vector and intercept; the margin width is $2/\lVert w\rVert$.\n"
    r"- $y_i \in \{-1, +1\}$: the FT label (fail = +1); $f(x_i)$: the SVM score of die $i$.\n"
    r"- $C$: price per unit of hinge loss; $\alpha_i$: the dual weight of die $i$, nonzero only for support vectors.\n"
    r"- $K(x_i, x)$: the kernel similarity, e.g. $e^{-\gamma\lVert x_i - x\rVert^2}$ for RBF.")
st.markdown("**Go deeper:** `modules/b2_kernels_trees/m14_svm_kernels/lesson.ipynb`")
module_nav("m14_svm_kernels")