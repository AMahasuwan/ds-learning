"""Generate the m14 SVM & kernels notebooks (lesson, assignment, solution) with nbformat.
Run: conda run -n ds_learning python scripts/make_m14.py
Idempotent: overwrites the three notebooks in modules/b2_kernels_trees/m14_svm_kernels/.
Follows the full 8-part model template (course/module_template.md), same structure as make_m09.py.
"""
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
OUT = Path(__file__).resolve().parent.parent / "modules" / "b2_kernels_trees" / "m14_svm_kernels"
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}
def md(text: str):
    return new_markdown_cell(text.strip("\n"))
def code(text: str):
    return new_code_cell(text.strip("\n"))
SETUP_LESSON = r"""
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import optimize
from scipy.special import expit
from sklearn.svm import SVC, SVR, LinearSVC, OneClassSVM
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import (GridSearchCV, GroupKFold, LeaveOneOut, StratifiedKFold, cross_val_predict,
                                     cross_val_score)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss
from sklearn.metrics.pairwise import rbf_kernel, polynomial_kernel, sigmoid_kernel
from sklearn.exceptions import ConvergenceWarning
from dslearn.data import ws_ring_screen
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m14_svm_kernels")
use_style()
np.set_printoptions(precision=4, suppress=True)
pd.set_option("display.precision", 4)
"""
LESSON = []
# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m14 Support vector machines & kernels: lesson
**Question the model answers:** *"Where is the boundary between pass and fail dies that keeps the **widest safety margin** to both groups, and on which side of it does this new die fall?"* The answer is a **score** $f(x)$ (signed distance-like number) and a class from its sign. It is not a probability; Part 3.4 shows how to get one.
The SVM is the reference **margin-based** classifier and the reference **kernel method** of the course. Its hinge loss is the third classification loss after the 0-1 loss and the log-loss of m09; its kernels come back in Gaussian processes (m27) and in the one-class SVM of anomaly detection (m25).
| Part | Content |
|---|---|
| 1 | How it thinks: many lines separate the data, the SVM picks the one with the widest street; support vectors |
| 2 | The math: margin geometry, hard and soft margin, hinge loss, Lagrangian and KKT (m05), the dual, the kernel trick, Mercer's condition |
| 3 | Build it from scratch: subgradient descent on the primal, SMO on the dual, Platt scaling; all matched to sklearn |
| 4 | Statistics: what explains the output (support vectors, $\alpha_i$), the leave-one-out bound, the $C$-$\gamma$ trade-off, assumptions |
| 5 | Data: scaling is mandatory, categories, imbalance, size and run time |
| 6 | Library: `SVC`, `LinearSVC`, `SVR` (epsilon tube), `OneClassSVM`, every parameter |
| 7 | Failure modes, each with a check you can run |
| 8 | Apply to test data: a nonlinear WS screen for FT fails on a held-out lot (capture / overkill / escapes); one-class SVM preview of m25 |
**Prerequisites:** m01 (dot products, norms, positive semi-definite matrices), m05 (constrained optimisation, Lagrange multipliers, KKT), m09 (log-loss, thresholds, overkill vs escapes), m13 (distances need scaling).
**References used in this module**
- Goodfellow, Bengio & Courville, *Deep Learning* › Machine Learning Basics › Supervised Learning Algorithms › p.156 (SVM score $w^\top x + b$, kernel trick, eq. 5.82-5.83) and p.158 (Gaussian kernel as template matching, support vectors, cost linear in the number of training examples).
- Practical Statistics for Data Scientists (Bruce, Bruce & Gedeck, 2nd ed.) › Chapter 6. Statistical Machine Learning (Ch. 6 introduction: model-free methods, tuning by cross-validation); the scaling argument is the one of › K-Nearest Neighbors › Standardization.
"""),
code(SETUP_LESSON)]
# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks
Forty dies of a qualified product (pass, $y = -1$) and forty dies of an excursion (fail, $y = +1$), two standardised WS readings each. The two clouds do not overlap, so **infinitely many straight lines** separate them. Which one should a screen use?
Logistic regression (m09) would push its line until the likelihood stops improving, which with perfect separation never happens (m09 Part 2.6). The SVM has a geometric answer: **pick the line that is as far as possible from the nearest die of either class**. The distance from the line to the closest dies is the **margin**; the band of width $2\times$margin is the *street*. The dies that touch the edge of the street are the **support vectors**. Move any other die (without crossing the street) and the line does not move.
"""),
code(r"""
rng = np.random.default_rng(0)
Xs = np.vstack([rng.normal([-1.3, -1.0], 0.5, (40, 2)), rng.normal([1.3, 1.0], 0.5, (40, 2))])
ys = np.r_[-np.ones(40), np.ones(40)]
hard = SVC(kernel="linear", C=1e6).fit(Xs, ys)                 # C huge = hard margin (no violation allowed)
w_h, b_h = hard.coef_[0], hard.intercept_[0]
xs_line = np.linspace(-3, 3, 50)
fig, ax = new_figure("Many separating lines; the SVM keeps the widest street", "WS reading 1 (z)", "WS reading 2 (z)", figsize=(7, 6))
ax.scatter(*Xs[ys < 0].T, c="C0", s=18, label="pass (y = -1)")
ax.scatter(*Xs[ys > 0].T, c="C3", s=18, label="fail (y = +1)")
for slope, icpt in [(-0.3, 0.1), (-2.5, 0.2), (-1.0, -0.3)]:
    ax.plot(xs_line, slope * xs_line + icpt, color="grey", lw=1, ls=":")
for lev, ls in [(0, "-"), (1, "--"), (-1, "--")]:
    ax.plot(xs_line, (lev - b_h - w_h[0] * xs_line) / w_h[1], "k", ls=ls, lw=2 if lev == 0 else 1)
ax.scatter(*hard.support_vectors_.T, s=120, facecolors="none", edgecolors="k", linewidths=1.5, label="support vectors")
ax.set(xlim=(-3, 3), ylim=(-3, 3))
ax.legend(fontsize=8)
plt.show()
print(f"w = {w_h.round(3)}, b = {b_h:.3f}, margin width 2/||w|| = {2 / np.linalg.norm(w_h):.3f}, support vectors: {hard.n_support_.sum()} of {len(ys)}")
"""),
md(r"""
**Key idea to keep:** the SVM boundary depends only on the few dies nearest to it. That makes it robust to dies far from the boundary (a die with an extreme but clearly passing reading does not tilt it, unlike least squares), and it makes it sensitive to the dies near the boundary (a mislabelled marginal die *is* a support vector). With overlapping classes (always, in real test data) the street becomes *soft* (Part 2.3) and the kernel trick (Part 2.6) bends it.
""")]
# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math, step by step
**Notation.** Dies $x_i \in \mathbb R^p$, labels $y_i \in \{-1, +1\}$ (fail = +1; the $\pm1$ coding makes "correct side" the single condition $y_i f(x_i) > 0$). Linear score $f(x) = w^\top x + b$; boundary $\{x : f(x) = 0\}$, a hyperplane with normal vector $w$.
### 2.1 Distance from a die to the boundary
Take any point $x_0$ on the hyperplane ($w^\top x_0 + b = 0$). The distance of $x$ to the hyperplane is the length of the projection of $x - x_0$ on the unit normal $w/\lVert w\rVert$:
$$d(x) = \frac{w^\top (x - x_0)}{\lVert w\rVert} = \frac{w^\top x + b}{\lVert w\rVert} = \frac{f(x)}{\lVert w\rVert}.$$
So $y_i f(x_i)$ (the **functional margin**) is positive when die $i$ is on its correct side, and $y_i f(x_i)/\lVert w\rVert$ (the **geometric margin**) is its signed distance in input units.
### 2.2 Hard margin
We want the largest $M$ with $y_i(w^\top x_i + b)/\lVert w\rVert \ge M$ for all $i$. The scale of $(w, b)$ is free (multiplying both by 2 changes nothing), so fix it by asking the closest dies to have functional margin exactly 1: $\min_i y_i f(x_i) = 1$. Then $M = 1/\lVert w\rVert$, the street has width $2/\lVert w\rVert$, and maximising $M$ is minimising $\lVert w\rVert$ (squared, for a smooth objective):
$$\boxed{\min_{w,b}\ \tfrac12\lVert w\rVert^2\quad\text{subject to}\quad y_i(w^\top x_i + b) \ge 1,\ i = 1..n.}$$
A convex quadratic programme (QP) with linear constraints: one global optimum, if the data are separable at all.
### 2.3 Soft margin: slack variables and $C$
Real dies overlap. Allow die $i$ a **slack** $\xi_i \ge 0$: $y_i f(x_i) \ge 1 - \xi_i$. $0 < \xi_i \le 1$ = inside the street but correct; $\xi_i > 1$ = misclassified. Pay $C$ per unit of slack:
$$\min_{w,b,\xi}\ \tfrac12\lVert w\rVert^2 + C\sum_i \xi_i\quad\text{s.t.}\quad y_i f(x_i) \ge 1 - \xi_i,\ \ \xi_i \ge 0.$$
$C \to \infty$ gives back the hard margin; small $C$ tolerates many violations for a wider street. $C$ is a **regularisation** knob, the inverse of a penalty strength, exactly like `C` in sklearn's `LogisticRegression` (m09 Part 6).
### 2.4 The same problem as a loss: the hinge loss
At the optimum each slack is as small as allowed: $\xi_i = \max(0, 1 - y_i f(x_i))$. Substituting removes the constraints:
$$\boxed{\min_{w,b}\ \tfrac12\lVert w\rVert^2 + C\sum_i \underbrace{\max\big(0,\ 1 - y_i f(x_i)\big)}_{\text{hinge loss }\ell_h(y_i f(x_i))}}$$
Divide by $Cn$: "mean hinge loss + $\lambda\lVert w\rVert^2$" with $\lambda = 1/(2Cn)$, i.e. **ridge-penalised hinge regression** (m08). Compare the losses as functions of the margin $m = y f$: 0-1 loss $\mathbf 1[m \le 0]$ (what we care about, not convex); log-loss $\log(1 + e^{-m})$ (m09; never exactly 0, so every die pulls on the boundary); hinge $\max(0, 1 - m)$ (exactly 0 for $m \ge 1$, so dies beyond the margin have **no influence**: this is where sparsity comes from). Hinge and log-loss are both convex upper bounds of the 0-1 loss (scaled log-loss $\log_2$).
The hinge loss is not differentiable at $m = 1$; its **subgradient** (m05) is $-y_i x_i$ (for $w$) and $-y_i$ (for $b$) when $m_i < 1$, and 0 when $m_i > 1$ (any value between at $m_i = 1$). Hence
$$\partial_w J = w - C\sum_{i:\,y_i f(x_i) < 1} y_i x_i,\qquad \partial_b J = -C\sum_{i:\,y_i f(x_i) < 1} y_i.$$
### 2.5 Lagrangian, KKT and the dual (links to m05)
Attach multipliers $\alpha_i \ge 0$ to the margin constraints and $\mu_i \ge 0$ to $\xi_i \ge 0$:
$$\mathcal L = \tfrac12\lVert w\rVert^2 + C\sum_i\xi_i - \sum_i\alpha_i\big[y_i(w^\top x_i + b) - 1 + \xi_i\big] - \sum_i\mu_i\xi_i.$$
**Stationarity** (set the derivatives to zero):
$$\frac{\partial\mathcal L}{\partial w} = 0 \Rightarrow w = \sum_i\alpha_i y_i x_i,\qquad \frac{\partial\mathcal L}{\partial b} = 0 \Rightarrow \sum_i\alpha_i y_i = 0,\qquad \frac{\partial\mathcal L}{\partial\xi_i} = 0 \Rightarrow \alpha_i = C - \mu_i \le C.$$
Substitute back: the $\xi$ terms cancel ($C - \alpha_i - \mu_i = 0$), the $b$ term vanishes ($\sum\alpha_i y_i = 0$), and $\tfrac12\lVert w\rVert^2 - \sum_i\alpha_i y_i w^\top x_i = -\tfrac12\sum_{i,j}\alpha_i\alpha_j y_i y_j x_i^\top x_j$. The **dual problem** is
$$\boxed{\max_{\alpha}\ \sum_i\alpha_i - \tfrac12\sum_{i,j}\alpha_i\alpha_j y_iy_j\,x_i^\top x_j\quad\text{s.t.}\quad 0 \le \alpha_i \le C,\ \ \sum_i\alpha_iy_i = 0.}$$
The problem is convex with linear constraints, so strong duality holds: the dual optimum equals the primal optimum. **Complementary slackness** $\alpha_i[y_if(x_i) - 1 + \xi_i] = 0$ and $\mu_i\xi_i = 0$ give three kinds of dies:
| $\alpha_i$ | condition | the die is |
|---|---|---|
| $0$ | $y_if(x_i) \ge 1$ | beyond the margin: **not** a support vector, no influence |
| $0 < \alpha_i < C$ | $y_if(x_i) = 1$ ($\xi_i = 0$) | exactly on the margin: a *free* support vector |
| $C$ | $y_if(x_i) \le 1$ ($\xi_i \ge 0$) | inside the street or misclassified: a *bounded* support vector |
The intercept follows from any free support vector: $b = y_i - \sum_j\alpha_jy_j\,x_j^\top x_i$ (average over all of them for stability). The score of a new die is
$$f(x) = \sum_{i \in SV}\alpha_iy_i\,x_i^\top x + b\qquad(\text{Goodfellow › Ch. 5 › eq. 5.82}).$$
### 2.6 The kernel trick
The data enter the dual and the score **only through dot products** $x_i^\top x_j$. Map every die to features $\phi(x)$ and the dot product becomes $\phi(x_i)^\top\phi(x_j)$. If a function $K(x, x') = \phi(x)^\top\phi(x')$ computes it directly, we never need $\phi$:
$$f(x) = \sum_{i\in SV}\alpha_iy_iK(x_i, x) + b\qquad(\text{Goodfellow › Ch. 5 › eq. 5.83}).$$
**Polynomial kernel**, degree 2, in 2-D: $(x^\top x' + 1)^2 = (x_1x_1' + x_2x_2' + 1)^2$. Expand:
$$= 1 + 2x_1x_1' + 2x_2x_2' + x_1^2x_1'^2 + x_2^2x_2'^2 + 2x_1x_2x_1'x_2' = \phi(x)^\top\phi(x'),\quad \phi(x) = (1, \sqrt2x_1, \sqrt2x_2, x_1^2, x_2^2, \sqrt2x_1x_2).$$
Six features for the price of one dot product; degree $d$ in $p$ dimensions gives $\binom{p+d}{d}$ features at the same price. A linear boundary in $\phi$-space is a quadric (circle, ellipse, hyperbola) in $x$-space: enough for a ring.
**RBF (Gaussian) kernel** $K(x, x') = e^{-\gamma\lVert x - x'\rVert^2}$. In 1-D with $\gamma = \tfrac12$: $e^{-(x - x')^2/2} = e^{-x^2/2}e^{-x'^2/2}e^{xx'}$ and $e^{xx'} = \sum_{k\ge0}\frac{x^kx'^k}{k!}$, so $\phi_k(x) = e^{-x^2/2}x^k/\sqrt{k!}$, $k = 0, 1, 2, \dots$: **infinitely many** features. Read it as *template matching* (Goodfellow › Ch. 5 › p.158): every support vector is a template; a new die near a fail template gets a large positive contribution. $\gamma$ sets the template width: the similarity falls to $e^{-1}$ at distance $1/\sqrt\gamma$. Large $\gamma$ = narrow templates = islands around single dies (overfit); small $\gamma$ = wide templates = nearly linear boundary.
### 2.7 Mercer's condition: which functions are valid kernels?
$K$ is a dot product in *some* feature space if and only if, for every finite set of dies, the **Gram matrix** $G_{ij} = K(x_i, x_j)$ is symmetric positive semi-definite (all eigenvalues $\ge 0$; m01). Then the dual is still a concave maximisation (its quadratic term is $-\tfrac12\alpha^\top(yy^\top\odot G)\alpha$) with a unique optimum value. Linear, polynomial ($r \ge 0$) and RBF kernels qualify; the popular "sigmoid kernel" $\tanh(\gamma x^\top x' + r)$ does **not** in general. Sums, positive multiples and products of valid kernels are valid.
"""),
code(r"""
def phi2(X):
    x1, x2 = X[:, 0], X[:, 1]
    return np.column_stack([np.ones(len(X)), np.sqrt(2) * x1, np.sqrt(2) * x2, x1 ** 2, x2 ** 2, np.sqrt(2) * x1 * x2])


A = rng.normal(size=(5, 2))
B = rng.normal(size=(4, 2))
print("poly kernel (x'x + 1)^2 == phi(x)'phi(x'):", np.allclose((A @ B.T + 1) ** 2, phi2(A) @ phi2(B).T),
      "  == sklearn polynomial_kernel:", np.allclose(polynomial_kernel(A, B, degree=2, gamma=1, coef0=1), (A @ B.T + 1) ** 2))
Z = StandardScaler().fit_transform(ws_ring_screen(200, seed=1)[["vref_ws_mv", "idd_ws_ma"]])
for name, G in [("linear", Z @ Z.T), ("poly d=2", polynomial_kernel(Z, degree=2, gamma=1, coef0=1)),
                ("rbf gamma=1", rbf_kernel(Z, gamma=1.0)), ("sigmoid tanh(x'x' + 1)", sigmoid_kernel(Z, gamma=1.0, coef0=1.0))]:
    ev = np.linalg.eigvalsh(G)
    print(f"{name:24s} smallest eigenvalue {ev.min():10.4f}  -> {'PSD (valid kernel)' if ev.min() > -1e-8 else 'NOT PSD: violates Mercer'}")
mgrid = np.linspace(-2.5, 2.5, 400)
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].plot(mgrid, (mgrid <= 0).astype(float), label="0-1 loss")
axes[0].plot(mgrid, np.maximum(0, 1 - mgrid), lw=2.5, label="hinge max(0, 1 - m)")
axes[0].plot(mgrid, np.logaddexp(0, -mgrid) / np.log(2), ls=":", lw=2, label="log-loss / log 2 (m09)")
axes[0].set(xlabel="margin m = y f(x)", ylabel="loss", title="three losses of the margin")
axes[0].legend()
dgrid = np.linspace(0, 3, 300)
for g_ in [0.1, 1, 10]:
    axes[1].plot(dgrid, np.exp(-g_ * dgrid ** 2), label=f"gamma = {g_}: reach 1/sqrt(gamma) = {1 / np.sqrt(g_):.2f}")
axes[1].set(xlabel="distance ||x - x'|| (standardised units)", ylabel="K(x, x')", title="RBF similarity vs distance")
axes[1].legend()
plt.tight_layout()
plt.show()
""")]# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy only)
Three pieces, each matched to sklearn: (3.1) the linear soft-margin SVM by **subgradient descent on the primal** (Part 2.4); (3.2) the kernel SVM by **SMO on the dual** (Part 2.5), the algorithm inside libsvm and therefore inside `sklearn.svm.SVC`; (3.3) a KKT check of the solution; (3.4) **Platt scaling** for probabilities.
### 3.1 Primal subgradient descent (linear kernel)
Objective $J(w, b) = \tfrac12\lVert w\rVert^2 + C\sum_i\max(0, 1 - y_i(w^\top x_i + b))$, subgradient from Part 2.4. The step size must shrink ($\eta_t = 1/(t + t_0)$, the Pegasos schedule) because a subgradient does not vanish at a kink; we average the second half of the iterates, which removes most of the zig-zag.
"""),
code(r"""
rng = np.random.default_rng(1)
Xo = np.vstack([rng.normal([-0.8, -0.6], 0.9, (100, 2)), rng.normal([0.8, 0.6], 0.9, (100, 2))])   # overlapping
yo = np.r_[-np.ones(100), np.ones(100)]
C_lin = 1.0


def svm_objective(w, b, X, y, C):
    return 0.5 * w @ w + C * np.maximum(0.0, 1.0 - y * (X @ w + b)).sum()


def svm_primal_subgradient(X, y, C, n_iter=20000, t0=100):
    w, b = np.zeros(X.shape[1]), 0.0
    w_avg, b_avg, n_avg = np.zeros(X.shape[1]), 0.0, 0
    hist = []
    for t in range(1, n_iter + 1):
        viol = y * (X @ w + b) < 1                                     # dies with nonzero hinge loss
        gw = w - C * (y[viol, None] * X[viol]).sum(0)
        gb = -C * y[viol].sum()
        lr = 1.0 / (t + t0)
        w, b = w - lr * gw, b - lr * gb
        if t > n_iter // 2:
            w_avg, b_avg, n_avg = w_avg + w, b_avg + b, n_avg + 1
        if t % 200 == 0:
            hist.append(svm_objective(w, b, X, y, C))
    return w_avg / n_avg, b_avg / n_avg, np.array(hist)


w_sg, b_sg, hist_sg = svm_primal_subgradient(Xo, yo, C_lin)
sk_lin = SVC(kernel="linear", C=C_lin, tol=1e-8).fit(Xo, yo)
w_sk, b_sk = sk_lin.coef_[0], sk_lin.intercept_[0]
J_sg, J_sk = svm_objective(w_sg, b_sg, Xo, yo, C_lin), svm_objective(w_sk, b_sk, Xo, yo, C_lin)
print(f"subgradient: w = {w_sg.round(4)}, b = {b_sg:.4f}, J = {J_sg:.4f}")
print(f"sklearn SVC: w = {w_sk.round(4)}, b = {b_sk:.4f}, J = {J_sk:.4f}")
print(f"relative objective gap {(J_sg - J_sk) / J_sk:.2e}; same predictions on {np.mean(np.sign(Xo @ w_sg + b_sg) == sk_lin.predict(Xo)):.3f} of dies")
fig, ax = new_figure("Primal subgradient descent: objective every 200 steps", "step / 200", "J(w, b)")
ax.plot(hist_sg, label="subgradient (raw iterate)")
ax.axhline(J_sk, color="k", ls="--", label="sklearn optimum")
ax.legend()
plt.show()
"""),
md(r"""
### 3.2 SMO on the dual (any kernel)
The dual (Part 2.5) in minimisation form: $\min_\alpha\ \tfrac12\alpha^\top Q\alpha - \mathbf 1^\top\alpha$ with $Q_{ij} = y_iy_jK_{ij}$, $0 \le \alpha_i \le C$, $y^\top\alpha = 0$. The equality constraint means one $\alpha_i$ cannot move alone; **Sequential Minimal Optimisation** (Platt, 1998) moves **two at a time**, which has a closed-form solution:
1. Keep $f'_k = \sum_j\alpha_jy_jK_{kj}$ (the score without $b$) for all dies, and $g_k = y_k - f'_k$.
2. **Pick the most violating pair** (the libsvm rule): $i = \arg\max g_k$ over dies whose $\alpha_k y_k$ can still increase ($I_{up}$: $\alpha_k < C, y_k = +1$ or $\alpha_k > 0, y_k = -1$), $j = \arg\min g_k$ over dies whose $\alpha_ky_k$ can still decrease ($I_{low}$). At the optimum $\max_{I_{up}} g \le \min_{I_{low}} g$ (this is the KKT condition, with $b$ in between); stop when the gap $g_i - g_j < \text{tol}$.
3. Along the line $\alpha_iy_i + \alpha_jy_j = \text{const}$ the objective is a 1-D parabola with curvature $\eta = K_{ii} + K_{jj} - 2K_{ij}$ ($\ge 0$ by Mercer). Its minimum is $\alpha_j^{new} = \alpha_j + y_j\frac{E_i - E_j}{\eta}$ with $E_k = f'_k - y_k$, clipped to the box $[L, H]$ that keeps both in $[0, C]$; then $\alpha_i^{new} = \alpha_i + y_iy_j(\alpha_j - \alpha_j^{new})$.
4. Update $f'$ with the two changed columns of $K$ (cost $O(n)$ per step) and repeat.
5. $b$ = average of $y_k - f'_k$ over free support vectors ($0 < \alpha_k < C$).
"""),
code(r"""
def smo(K, y, C, tol=1e-6, max_iter=500000):
    n_ = len(y)
    a = np.zeros(n_)
    f = np.zeros(n_)                                   # f'_k = sum_j a_j y_j K_kj
    for it in range(max_iter):
        g = y - f
        up = ((a < C) & (y > 0)) | ((a > 0) & (y < 0))
        low = ((a < C) & (y < 0)) | ((a > 0) & (y > 0))
        i = np.flatnonzero(up)[np.argmax(g[up])]
        j = np.flatnonzero(low)[np.argmin(g[low])]
        if g[i] - g[j] < tol:                          # KKT satisfied to tol
            break
        eta = max(K[i, i] + K[j, j] - 2 * K[i, j], 1e-12)
        if y[i] != y[j]:
            L, H = max(0.0, a[j] - a[i]), min(C, C + a[j] - a[i])
        else:
            L, H = max(0.0, a[i] + a[j] - C), min(C, a[i] + a[j])
        aj = np.clip(a[j] + y[j] * ((f[i] - y[i]) - (f[j] - y[j])) / eta, L, H)
        ai = a[i] + y[i] * y[j] * (a[j] - aj)
        f += (ai - a[i]) * y[i] * K[:, i] + (aj - a[j]) * y[j] * K[:, j]
        a[i], a[j] = ai, aj
    free = (a > 1e-8) & (a < C - 1e-8)
    b = np.mean((y - f)[free]) if free.any() else 0.5 * (g[i] + g[j])
    return a, b, it


dr = ws_ring_screen(200, seed=1)
Xr = StandardScaler().fit_transform(dr[["vref_ws_mv", "idd_ws_ma"]])
yr = np.where(dr["ft_fail"] == 1, 1.0, -1.0)
C_r, g_r = 1.0, 1.0
Kr = rbf_kernel(Xr, gamma=g_r)
t_ = time.time()
a_smo, b_smo, it_smo = smo(Kr, yr, C_r)
t_smo = time.time() - t_
sk_rbf = SVC(kernel="rbf", C=C_r, gamma=g_r, tol=1e-6).fit(Xr, yr)
dec_smo = Kr @ (a_smo * yr) + b_smo
alpha_sk = np.zeros(len(yr))
alpha_sk[sk_rbf.support_] = np.abs(sk_rbf.dual_coef_[0])
print(f"SMO: {it_smo} pair updates in {t_smo:.2f} s; support vectors ours {np.sum(a_smo > 1e-8)}, sklearn {sk_rbf.n_support_.sum()}")
print(f"max |alpha ours - sklearn| = {np.abs(a_smo - alpha_sk).max():.2e};  b ours {b_smo:.5f} vs sklearn {sk_rbf.intercept_[0]:.5f}")
print(f"max |f(x) ours - sklearn decision_function| = {np.abs(dec_smo - sk_rbf.decision_function(Xr)).max():.2e}")
print("sum alpha_i y_i =", round(float(a_smo @ yr), 10), "(dual equality constraint)")
"""),
md(r"""
### 3.3 Check the KKT conditions of the solution
The table of Part 2.5 must hold for every die (to the tolerance): $\alpha_i = 0 \Rightarrow y_if_i \ge 1$, $0 < \alpha_i < C \Rightarrow y_if_i = 1$, $\alpha_i = C \Rightarrow y_if_i \le 1$. The primal and dual objectives must also meet (strong duality).
"""),
code(r"""
mf = yr * dec_smo
cls = np.where(a_smo < 1e-8, "alpha = 0", np.where(a_smo > C_r - 1e-8, "alpha = C", "0 < alpha < C"))
display(pd.DataFrame({"kind": cls, "y f(x)": mf}).groupby("kind")["y f(x)"].agg(["count", "min", "max"]))
dual_obj = a_smo.sum() - 0.5 * (a_smo * yr) @ Kr @ (a_smo * yr)
primal_obj = 0.5 * (a_smo * yr) @ Kr @ (a_smo * yr) + C_r * np.maximum(0, 1 - mf).sum()    # ||w||^2 = alpha'Q alpha in feature space
print(f"primal {primal_obj:.5f}  dual {dual_obj:.5f}  duality gap {primal_obj - dual_obj:.2e}")
"""),
md(r"""
### 3.4 Platt scaling: turning the score into a probability
$f(x)$ is a distance-like score, not a probability. Platt (1999) fits a 1-D logistic regression on it:
$$P(y = 1 \mid x) = \frac{1}{1 + e^{A f(x) + B}},$$
with $A < 0$. Two details matter:
1. The scores must come from dies the SVM did **not** train on (cross-validated scores), otherwise the training dies sit beyond their margins and the sigmoid becomes over-confident.
2. Platt replaces the 0/1 targets by $t_+ = \frac{N_+ + 1}{N_+ + 2}$ and $t_- = \frac{1}{N_- + 2}$ (a small Bayesian prior), which keeps $A$ finite when the scores separate the classes.
$A, B$ minimise the cross-entropy $-\sum_i[t_i\log p_i + (1 - t_i)\log(1 - p_i)]$ (m06, m09). `CalibratedClassifierCV(method="sigmoid", ensemble=False)` is exactly this recipe; we rebuild it.
"""),
code(r"""
def platt_fit(f, y01):
    n_pos, n_neg = y01.sum(), len(y01) - y01.sum()
    t = np.where(y01 == 1, (n_pos + 1) / (n_pos + 2), 1 / (n_neg + 2))

    def nll(ab):
        z = -(ab[0] * f + ab[1])                       # p = sigmoid(z) = 1 / (1 + exp(A f + B))
        return np.sum(np.logaddexp(0, z) - t * z)

    def grad(ab):
        r = expit(-(ab[0] * f + ab[1])) - t
        return np.array([-(r * f).sum(), -r.sum()])

    return optimize.minimize(nll, np.array([0.0, np.log((n_neg + 1) / (n_pos + 1))]), jac=grad, method="L-BFGS-B",
                             options={"gtol": 1e-10, "ftol": 1e-14}).x


yr01 = (yr > 0).astype(int)
skf = StratifiedKFold(5, shuffle=True, random_state=0)
base = SVC(kernel="rbf", C=C_r, gamma=g_r)
f_cv = cross_val_predict(base, Xr, yr01, cv=skf, method="decision_function")
A_p, B_p = platt_fit(f_cv, yr01)
p_ours = expit(-(A_p * base.fit(Xr, yr01).decision_function(Xr) + B_p))
cal = CalibratedClassifierCV(SVC(kernel="rbf", C=C_r, gamma=g_r), method="sigmoid", cv=skf, ensemble=False).fit(Xr, yr01)
p_sk = cal.predict_proba(Xr)[:, 1]
print(f"Platt A = {A_p:.4f}, B = {B_p:.4f};  max |P ours - CalibratedClassifierCV| = {np.abs(p_ours - p_sk).max():.2e}")
fs = np.linspace(-3, 3, 200)
fig, ax = new_figure("Platt scaling: P(fail) as a function of the SVM score", "SVM score f(x)", "P(fail)")
ax.scatter(f_cv, yr01 + np.random.default_rng(0).uniform(-0.03, 0.03, len(yr01)), s=8, alpha=0.5, label="dies (CV score, jittered 0/1)")
ax.plot(fs, expit(-(A_p * fs + B_p)), lw=2.5, label=f"1 / (1 + exp({A_p:.2f} f + {B_p:.2f}))")
ax.axvline(0, color="k", lw=0.8)
ax.legend(fontsize=8)
plt.show()
""")]
# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. The statistics behind it
### 4.1 What explains the output
- **Support vectors and their $\alpha_i$.** The fitted model *is* the list of support vectors, their weights $\alpha_iy_i$ and $b$. Inspect them like you would inspect coefficients: which dies are bounded ($\alpha_i = C$, violators) and are they marginal dies, retests or mislabelled bins?
- **Linear kernel only:** $w = \sum_i\alpha_iy_ix_i$ is a coefficient vector on standardised inputs, readable like m09 (but with no standard errors: the SVM is not a likelihood model, so no p-values or confidence intervals).
- **RBF kernel:** there is no coefficient per input. Use permutation importance or partial dependence (m43) to explain it.
### 4.2 Assumptions (few, but real)
| # | Assumption | In words | If it fails |
|---|---|---|---|
| S1 | Comparable scales | each input contributes to the distance in proportion to its spread | one input dominates (Part 5.1) |
| S2 | Informative inputs | irrelevant inputs add noise to every kernel value | accuracy falls as in m13 (curse of dimensionality) |
| S3 | Independent, identically distributed dies | train and test dies come from the same process | tuned $C, \gamma$ do not transfer to a shifted lot |
| S4 | A valid kernel | Gram matrix PSD (Mercer, 2.7) | no unique optimum, solver may not converge |
No distributional assumption about the inputs (no normality, no linear log-odds): the SVM is a distribution-free, *model-free* method in the sense of PSDS Ch. 6.
### 4.3 Sparsity and the leave-one-out bound
If you delete a die that is not a support vector, the solution does not change, so it is still classified correctly. Only support vectors can be misclassified when left out, hence
$$\text{LOO error} \le \frac{\#\text{SV}}{n}.$$
Many support vectors = little compression = weak guarantee. The bound is loose but free (no refitting), and useful to flag a degenerate fit.
"""),
code(r"""
loo = 1 - cross_val_score(SVC(kernel="rbf", C=C_r, gamma=g_r), Xr[:120], yr[:120], cv=LeaveOneOut()).mean()
nsv = SVC(kernel="rbf", C=C_r, gamma=g_r).fit(Xr[:120], yr[:120]).n_support_.sum()
print(f"120 dies: leave-one-out error {loo:.3f} <= #SV / n = {nsv}/120 = {nsv / 120:.3f}")
"""),
md(r"""
### 4.4 The $C$-$\gamma$ trade-off (bias and variance)
$C$ and $\gamma$ act together: large $C$ *and* large $\gamma$ = a boundary drawn around single dies (low bias, high variance); small values = a nearly linear, over-smoothed boundary (high bias). The cross-validated accuracy surface has a diagonal ridge: a larger $\gamma$ can be partly compensated by a smaller $C$. Always tune them **jointly** on a log grid.
"""),
code(r"""
d4 = ws_ring_screen(600, seed=2)
X4 = d4[["vref_ws_mv", "idd_ws_ma"]].to_numpy()
y4 = d4["ft_fail"].to_numpy()
grid = {"svc__C": np.logspace(-2, 3, 6), "svc__gamma": np.logspace(-2, 2, 5)}
gs = GridSearchCV(make_pipeline(StandardScaler(), SVC(kernel="rbf")), grid, cv=StratifiedKFold(5, shuffle=True, random_state=0)).fit(X4, y4)
acc = gs.cv_results_["mean_test_score"].reshape(len(grid["svc__C"]), len(grid["svc__gamma"]))
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
im = axes[0].imshow(acc, origin="lower", cmap="viridis", aspect="auto")
axes[0].set(xticks=range(5), xticklabels=[f"{g:g}" for g in grid["svc__gamma"]], yticks=range(6),
            yticklabels=[f"{c:g}" for c in grid["svc__C"]], xlabel="gamma", ylabel="C", title="5-fold CV accuracy")
plt.colorbar(im, ax=axes[0])
for ax, (c_, g_) in zip(axes[1:], [(1.0, 1.0), (1000.0, 100.0)]):
    m_ = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=c_, gamma=g_)).fit(X4, y4)
    gx, gy = np.meshgrid(np.linspace(X4[:, 0].min(), X4[:, 0].max(), 150), np.linspace(X4[:, 1].min(), X4[:, 1].max(), 150))
    F = m_.decision_function(np.column_stack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    ax.contourf(gx, gy, F > 0, alpha=0.3, cmap="RdBu_r")
    ax.scatter(X4[:, 0], X4[:, 1], c=y4, cmap="RdBu_r", s=6)
    ax.set(title=f"C = {c_:g}, gamma = {g_:g}: {m_[-1].n_support_.sum()} SVs", xlabel="vref_ws (mV)", ylabel="idd_ws (mA)")
plt.tight_layout()
plt.show()
print("best:", gs.best_params_, f"CV accuracy {gs.best_score_:.3f}")
""")]
# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data: what the SVM needs
| Need | Why | What to do |
|---|---|---|
| Numeric inputs on comparable scales | kernels use dot products / distances (2.6) | `StandardScaler` (or `RobustScaler` with tester outliers) **inside a pipeline**, fitted on training lots |
| No missing values | libsvm cannot skip a coordinate | impute on training lots (m13), add a "was missing" flag if stop-on-fail caused it |
| Categories (tester, site, probe card) | no order between categories | one-hot encode; scale like the other columns |
| Few irrelevant columns | each one adds noise to every kernel value | select features first (m08 lasso, m15 tree importance) |
| Moderate $n$ | training cost between $O(n^2)$ and $O(n^3)$, memory for the kernel cache | $n \lesssim 20\,000$ for `SVC`; above that `LinearSVC`, `SGDClassifier(loss="hinge")` or `Nystroem` + linear |
| Imbalance handled consciously | with 2 % fails the street is pushed into the fail cloud | `class_weight="balanced"` (multiplies $C$ for fails by $n/(2n_1)$) or move the threshold on the Platt probability |
### 5.1 Scaling is mandatory: demonstration
`vref_ws_mv` varies with sd 1.5 mV, `idd_ws_ma` with sd 0.05 mA, so in raw units the RBF distance is about $\left(\frac{1.5}{0.05}\right)^2 = 900$ times more sensitive to vref than to IDD.
"""),
code(r"""
tr4 = (d4["lot"] != "D").to_numpy()
raw = SVC(kernel="rbf", C=1, gamma="scale").fit(X4[tr4], y4[tr4])
scl = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1, gamma="scale")).fit(X4[tr4], y4[tr4])
print(f"lot D accuracy: raw units {raw.score(X4[~tr4], y4[~tr4]):.3f}, standardised {scl.score(X4[~tr4], y4[~tr4]):.3f}")
print("sd of the raw inputs:", X4.std(0).round(4), "-> the IDD column is invisible to the raw kernel")
times = []
for n_ in [500, 1000, 2000, 4000]:
    dd = ws_ring_screen(n_, seed=3)
    Xt = StandardScaler().fit_transform(dd[["vref_ws_mv", "idd_ws_ma"]])
    t_ = time.time()
    SVC(kernel="rbf").fit(Xt, dd["ft_fail"])
    times.append((n_, time.time() - t_))
print("training time grows faster than n:", [(n_, round(s, 3)) for n_, s in times])
""")]
# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library versions (scikit-learn 1.9)
### 6.1 `sklearn.svm.SVC` (libsvm, the dual of Part 2.5 solved by SMO)
| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `C` | price of each unit of hinge loss (inverse penalty) | `1.0` to start; tune on `np.logspace(-2, 3, 6)` | small = wide street, smooth; large = fits single dies |
| `kernel` | similarity used between dies | `"rbf"` | handles any closed shape; `"linear"` when $p$ is large or you need $w$; `"poly"` for known quadric shapes |
| `gamma` | kernel width (rbf, poly, sigmoid) | `"scale"` $= 1/(p\cdot\mathrm{Var}(X))$ to start, then tune on `np.logspace(-2, 2, 5)` jointly with `C` | reach of a support vector is about $1/\sqrt\gamma$ |
| `degree` | polynomial degree (poly only) | `2` or `3` | higher degrees are unstable on unscaled data |
| `coef0` | the $r$ in $(\gamma x^\top x' + r)^d$ | `1.0` for poly | `0` (default) keeps only the top-degree terms |
| `class_weight` | multiply `C` per class | `None`, or `"balanced"` with rare fails | moves the boundary toward the majority; scores no longer comparable to an unweighted model |
| `probability` | fit Platt scaling with an internal 5-fold CV (**deprecated in sklearn 1.9**, removed in 1.11) | `False`; use `CalibratedClassifierCV(SVC(), method="sigmoid", ensemble=False)` instead | `True` is slow, random (needs `random_state`) and its `predict_proba` can disagree with `predict` |
| `tol` | KKT gap at which SMO stops (3.2) | `1e-3` default; `1e-6` to compare with your own solver | |
| `max_iter` | limit on SMO steps | `-1` (none) in production; finite limit in interactive apps | a `ConvergenceWarning` means the solution is approximate |
| `cache_size` | kernel cache in MB | `500`-`2000` for large $n$ | fewer kernel recomputations, faster fits |
| `shrinking` | temporarily drop dies that are clearly at a bound | `True` | faster, same answer |
| `decision_function_shape` | multiclass score layout | `"ovr"` | multiclass is trained one-vs-one internally anyway |
| `break_ties`, `random_state`, `verbose` | rarely needed | defaults | `random_state` only matters with `probability=True` |
Fitted attributes: `support_` (indices), `support_vectors_`, `n_support_` (per class), `dual_coef_` ($\alpha_iy_i$, with the sign convention of `classes_[1]` = +1), `intercept_` ($b$), `coef_` (only for the linear kernel). Methods: `decision_function` (the score $f$), `predict` (its sign).
### 6.2 `LinearSVC` (liblinear, primal)
Linear kernel only, much faster for large $n$. Differences from `SVC(kernel="linear")`: default `loss="squared_hinge"` (use `loss="hinge"` to match Part 2.4), it **penalises the intercept** unless `intercept_scaling` is large, and `dual="auto"` picks primal or dual. Recommended: `LinearSVC(C=1.0, loss="hinge", dual=True, max_iter=20000)` when you want the textbook SVM; `penalty="l1", loss="squared_hinge", dual=False` for a sparse (feature-selecting) linear SVM.
### 6.3 `SVR`: support vector regression and the epsilon tube
Replace the hinge loss by the **epsilon-insensitive loss** $\ell_\varepsilon(r) = \max(0, |r| - \varepsilon)$ with residual $r = y - f(x)$:
$$\min_{w,b}\ \tfrac12\lVert w\rVert^2 + C\sum_i\max\big(0,\ |y_i - f(x_i)| - \varepsilon\big).$$
Errors smaller than $\varepsilon$ are free: the fit is a **tube** of half-width $\varepsilon$, and only dies on or outside the tube are support vectors (dual weights $\alpha_i - \alpha_i^*$, both in $[0, C]$). Parameters: `epsilon` (tube half-width in **target units**; set it near the measurement repeatability of the target, e.g. 1 tester sigma), `C`, `kernel`, `gamma` as for `SVC`. Scale the inputs; the target can stay in its units (then `epsilon` is in those units).
"""),
code(r"""
rng = np.random.default_rng(4)
xw = np.sort(rng.uniform(-3, 3, 150))                          # standardised WS reading
yf = 2.0 * np.sin(xw) + 0.3 * xw ** 2 + rng.normal(0, 0.3, xw.size)   # FT parameter (e.g. trimmed offset, mV)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for ax, eps in zip(axes, [0.1, 0.6]):
    svr = SVR(kernel="rbf", C=10, gamma=0.5, epsilon=eps, tol=1e-6).fit(xw[:, None], yf)
    pred = svr.predict(xw[:, None])
    inside = np.abs(yf - pred) < eps - 1e-3                    # strictly inside (beyond the solver tolerance)
    ax.scatter(xw, yf, s=10, c=np.where(inside, "C0", "C3"))
    ax.plot(xw, pred, "k", lw=2)
    ax.fill_between(xw, pred - eps, pred + eps, alpha=0.2, color="k")
    is_sv = np.zeros(xw.size, bool)
    is_sv[svr.support_] = True
    print(f"epsilon = {eps}: {is_sv.sum()} support vectors of {xw.size}; dies strictly inside the tube that are SVs: {np.sum(inside & is_sv)}")
    ax.set(title=f"SVR, epsilon = {eps}: {is_sv.sum()} SVs (red = on/outside the tube)", xlabel="WS reading (z)", ylabel="FT parameter")
plt.tight_layout()
plt.show()
"""),
md(r"""
### 6.4 `OneClassSVM` (preview of m25)
Trained on **one class only** (e.g. passing dies), it separates the data from the origin in feature space with maximum margin; with an RBF kernel this draws a closed boundary around the bulk. `nu` $\in (0, 1]$ is an upper bound on the share of training dies left outside and a lower bound on the share of support vectors: set it to the outlier share you are willing to flag (e.g. `0.02`). `gamma` as above; scale first. Part 8 uses it.
"""),
code(r"""
show = pd.DataFrame([
    ("SVC", "C, kernel, gamma, class_weight", "classification, n up to ~20k"),
    ("LinearSVC", "C, loss='hinge', penalty", "linear, large n or many columns"),
    ("SVR", "C, epsilon, kernel, gamma", "regression with an error tolerance"),
    ("OneClassSVM", "nu, kernel, gamma", "novelty / outlier detection without labels"),
], columns=["estimator", "main knobs", "use for"])
display(show)
""")]
# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes, each with a check you can run
| Failure | Symptom | Check |
|---|---|---|
| No scaling | boundary in bands parallel to one axis; one input ignored | compare raw vs standardised CV score (5.1) |
| $\gamma$ (and $C$) too large | train accuracy near 1, test much lower, most dies are SVs | validation curve over $\gamma$ (7.1); $\#SV/n$ |
| Tuned on the reported lot | optimistic accuracy | tune with `GroupKFold` by lot; report once on a held-out lot (Part 8) |
| Score read as probability | thresholds like "0.5" on $f(x)$ make no sense | Platt scaling on CV scores (3.4) |
| `probability=True` inconsistency | `predict` and `predict_proba >= 0.5` disagree on some dies | count the disagreements (7.2) |
| Imbalance | the SVM misses many of the rare fails while accuracy looks fine | recall and average precision, not accuracy; `class_weight` or threshold (7.3) |
| Too many dies | hours of training | timing vs $n$ (5.1); `LinearSVC` / `Nystroem` |
### 7.1 Validation curve over $\gamma$
"""),
code(r"""
gam = np.logspace(-2, 2.5, 10)
tr_acc, te_acc, nsv_g = [], [], []
for g_ in gam:
    m_ = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, gamma=g_)).fit(X4[tr4], y4[tr4])
    tr_acc.append(m_.score(X4[tr4], y4[tr4]))
    te_acc.append(m_.score(X4[~tr4], y4[~tr4]))
    nsv_g.append(m_[-1].n_support_.sum() / tr4.sum())
fig, ax = new_figure("C = 10: accuracy vs gamma", "gamma (log)", "accuracy / share of SVs")
ax.semilogx(gam, tr_acc, "o-", label="train (lots A-C)")
ax.semilogx(gam, te_acc, "s-", label="test (lot D)")
ax.semilogx(gam, nsv_g, "^--", label="#SV / n")
ax.legend()
plt.show()
"""),
md(r"""
### 7.2 `probability=True` can contradict `predict`
"""),
code(r"""
pp = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1, probability=True, random_state=0)).fit(X4[tr4], y4[tr4])
disagree = np.sum(pp.predict(X4) != (pp.predict_proba(X4)[:, 1] >= 0.5).astype(int))
print(f"dies where predict() and predict_proba >= 0.5 disagree: {disagree} of {len(y4)} (Platt is fitted on internal CV scores)")
"""),
md(r"""
### 7.3 Imbalance: 3 % fails
"""),
code(r"""
d7 = ws_ring_screen(1500, radius=2.6, flip=0.0, seed=5)
X7, y7 = d7[["vref_ws_mv", "idd_ws_ma"]].to_numpy(), d7["ft_fail"].to_numpy()
tr7 = (d7["lot"] != "D").to_numpy()
print(f"fail rate {y7.mean():.3f}")
for cw in [None, "balanced"]:
    m_ = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1, class_weight=cw)).fit(X7[tr7], y7[tr7])
    pr = m_.predict(X7[~tr7])
    print(f"class_weight={cw!s:9s}: lot D accuracy {np.mean(pr == y7[~tr7]):.3f}, recall {pr[y7[~tr7] == 1].mean():.3f}, "
          f"dies rejected {pr.sum()}, AP {average_precision_score(y7[~tr7], m_.decision_function(X7[~tr7])):.3f}")
""")]
# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to test data: a nonlinear WS screen for FT fails
**Engineering question.** FT fails come from dies whose WS vref *or* IDD is far from nominal in either direction (a two-sided, combined window). Single one-sided limits on each test cut corners off the window; a straight-line combined score (m09) cannot draw a closed region. Does an RBF SVM give a better WS screen on a lot it never saw?
Protocol (same as m09 Part 8):
1. train on lots A-C; lot D (vref shifted by +0.4 sd) is the held-out test;
2. tune $C, \gamma$ with `GroupKFold` by lot on the training lots, scoring average precision;
3. compare with logistic regression on the raw inputs and on hand-made quadratic features;
4. Platt-scale the cross-validated SVM scores and reject when $P \ge t^* = 1/(1 + r)$, with escape:overkill cost ratio $r = 10$;
5. report capture, overkill, escapes on lot D and per lot.
"""),
code(r"""
d8 = ws_ring_screen(2000, flip=0.03, seed=11)
X8, y8, lot8 = d8[["vref_ws_mv", "idd_ws_ma"]].to_numpy(), d8["ft_fail"].to_numpy(), d8["lot"].to_numpy()
tr8 = lot8 != "D"
gkf = GroupKFold(n_splits=3)
pipe = make_pipeline(StandardScaler(), SVC(kernel="rbf"))
gs8 = GridSearchCV(pipe, {"svc__C": [0.1, 1, 10, 100], "svc__gamma": [0.1, 0.3, 1, 3]}, cv=gkf, scoring="average_precision")
gs8.fit(X8[tr8], y8[tr8], groups=lot8[tr8])
best = gs8.best_estimator_
print("best by lot-grouped CV:", gs8.best_params_, f"CV AP {gs8.best_score_:.3f}")
lin = make_pipeline(StandardScaler(), LogisticRegression()).fit(X8[tr8], y8[tr8])
quad = make_pipeline(StandardScaler(), PolynomialFeatures(2), LogisticRegression(max_iter=1000)).fit(X8[tr8], y8[tr8])
s_svm = best.decision_function(X8[~tr8])
res = pd.DataFrame({
    "model": ["logistic (linear)", "logistic + quadratic features", "RBF SVM (tuned)"],
    "lot D AUC": [roc_auc_score(y8[~tr8], lin.decision_function(X8[~tr8])), roc_auc_score(y8[~tr8], quad.decision_function(X8[~tr8])),
                  roc_auc_score(y8[~tr8], s_svm)],
    "lot D AP": [average_precision_score(y8[~tr8], lin.decision_function(X8[~tr8])),
                 average_precision_score(y8[~tr8], quad.decision_function(X8[~tr8])), average_precision_score(y8[~tr8], s_svm)]})
display(res.set_index("model").round(3))
"""),
code(r"""
f_cv8 = cross_val_predict(best, X8[tr8], y8[tr8], cv=gkf, groups=lot8[tr8], method="decision_function")
A8, B8 = platt_fit(f_cv8, y8[tr8])
p8 = expit(-(A8 * best.decision_function(X8) + B8))
t_star = 1 / (1 + 10)


def screen_table(reject, y_):
    return {"rejected": int(reject.sum()), "capture (recall)": reject[y_ == 1].mean(),
            "overkill (good dies rejected)": int((reject & (y_ == 0)).sum()), "escapes (bad dies kept)": int((~reject & (y_ == 1)).sum()),
            "cost (10*esc + 1*ovk)": int(10 * (~reject & (y_ == 1)).sum() + (reject & (y_ == 0)).sum())}


yD = y8[~tr8]
rows = {"SVM sign f(x) > 0": screen_table(best.decision_function(X8[~tr8]) > 0, yD),
        "Platt P >= 0.5": screen_table(p8[~tr8] >= 0.5, yD),
        "Platt P >= 1/11 (cost)": screen_table(p8[~tr8] >= t_star, yD),
        "reject nothing": screen_table(np.zeros(yD.size, bool), yD)}
print(f"lot D: {yD.size} dies, {yD.sum()} FT fails; Platt A = {A8:.3f}, B = {B8:.3f}")
display(pd.DataFrame(rows).T.round(3))
per_lot = pd.DataFrame([{"lot": g, "dies": int((lot8 == g).sum()), "fails": int(y8[lot8 == g].sum()),
                         "mean P(fail)": p8[lot8 == g].mean(), "observed fail rate": y8[lot8 == g].mean(),
                         **screen_table(p8[lot8 == g] >= t_star, y8[lot8 == g])} for g in "ABCD"]).set_index("lot")
display(per_lot.round(3))
"""),
md(r"""
### 8.1 Preview of m25: a one-class SVM trained on passing dies only
For a new product there may be no FT fails yet. Fit a `OneClassSVM` on the **passing** training dies and flag everything outside its boundary.
"""),
code(r"""
sc8 = StandardScaler().fit(X8[tr8])
oc = OneClassSVM(kernel="rbf", gamma=0.5, nu=0.05).fit(sc8.transform(X8[tr8 & (y8 == 0)]))
flag = oc.predict(sc8.transform(X8[~tr8])) == -1
print(f"one-class SVM (nu = 0.05) on lot D: flags {flag.sum()} dies; catches {flag[yD == 1].mean():.3f} of FT fails, "
      f"flags {flag[yD == 0].mean():.3f} of FT passes")
gx, gy = np.meshgrid(np.linspace(X8[:, 0].min(), X8[:, 0].max(), 150), np.linspace(X8[:, 1].min(), X8[:, 1].max(), 150))
G8 = np.column_stack([gx.ravel(), gy.ravel()])
fig, ax = new_figure("Lot D: supervised SVM boundary (black) vs one-class boundary (green)", "vref_ws (mV)", "idd_ws (mA)", figsize=(7.5, 5.5))
ax.scatter(*X8[~tr8].T, c=yD, cmap="RdBu_r", s=10)
ax.contour(gx, gy, best.decision_function(G8).reshape(gx.shape), levels=[0], colors="k", linewidths=2)
ax.contour(gx, gy, oc.decision_function(sc8.transform(G8)).reshape(gx.shape), levels=[0], colors="C2", linewidths=2)
plt.show()
"""),
md(r"""
**How to read it.**
- The linear logistic model cannot rank ring-shaped fails (AUC near 0.5): the fail risk is not monotone in either reading. The RBF SVM finds the closed window from the data alone. Logistic regression on quadratic features does as well **because we knew the shape** (a circle is a quadric); with an unknown shape the kernel saves that guesswork.
- The SVM sign ($f > 0$) is one particular threshold, not a cost-based one. Platt scaling is monotone, so $P \ge 0.5$ rejects (almost) the same dies as $f > 0$. The cost threshold $t^* = 1/11$ rejects more dies: fewer escapes, many more overkills. Read the cost column honestly: $t^*$ is optimal only for perfectly calibrated, sharp probabilities, and with 3 % label noise at the window edge many passing dies sit at moderate $P$, so on this lot the lower threshold need not lower the total cost. The table states every count; the threshold is a business decision made on training lots, never re-tuned on lot D.
- Per lot: lot D is shifted, yet capture stays similar, because the window is learnt in the (vref, IDD) plane and the shift moves dies *within* that plane. A shift in an unmeasured cause would not be tracked.
- The one-class SVM, with no fail labels at all, flags the dies outside the dense core: it catches many FT fails at a higher overkill. It is a screening *proposal* for new products; m25 compares it with isolation forest and LOF.
**What this result does and does not support.** It supports "on this synthetic product, an RBF SVM on two standardised WS readings, tuned by lot-grouped CV, ranks FT-fail risk on a new lot far better than a linear score, and its Platt probability gives a cost-based reject rule with the overkill and escapes shown". It does **not** support using the raw SVM score as a probability, tuning $C$ and $\gamma$ on lot D, applying the screen to lots shifted beyond the training range, or replacing required PAT / ADI0941 screens.
### Summary
- SVM = maximum-margin hyperplane; soft margin = $\tfrac12\lVert w\rVert^2 + C\sum$ hinge loss; dies beyond the margin have no influence.
- Dual: $\max\sum\alpha_i - \tfrac12\sum\alpha_i\alpha_jy_iy_jK_{ij}$, $0 \le \alpha_i \le C$, $\sum\alpha_iy_i = 0$; support vectors are the dies with $\alpha_i > 0$; SMO solves it two multipliers at a time.
- The kernel trick replaces dot products by $K$; RBF $\gamma$ sets the reach; Mercer: the Gram matrix must be PSD.
- Scale the inputs, tune $C$ and $\gamma$ jointly by grouped CV, and use Platt scaling for probabilities and cost-based thresholds.
Now open `assignment.ipynb`.
""")]
# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = r"""
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import rbf_kernel, sigmoid_kernel
from dslearn.data import ws_ring_screen
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m14_svm_kernels")
df = ws_ring_screen(600, flip=0.03, seed=7)
Xraw = df[["vref_ws_mv", "idd_ws_ma"]].to_numpy()
y = np.where(df["ft_fail"].to_numpy() == 1, 1.0, -1.0)
train_mask = (df["lot"] != "D").to_numpy()
rng = np.random.default_rng(3)
Xb = np.vstack([rng.normal([-0.8, -0.6], 0.9, (100, 2)), rng.normal([0.8, 0.6], 0.9, (100, 2))])
yb = np.r_[-np.ones(100), np.ones(100)]
print(df.head(), "\nfail share", (y > 0).mean())
"""
TASKS = [
    (r"""**Task 1 (signed distance to a hyperplane).** Write `geometric_distance(w, b, X)` returning $\frac{Xw + b}{\lVert w\rVert}$ for every row of `X` (Part 2.1).""",
     "def geometric_distance(w, b, X):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def geometric_distance(w, b, X):\n    w = np.asarray(w, dtype=float)\n    return (np.asarray(X, dtype=float) @ w + b) / np.linalg.norm(w)",
     r"""check_function("T1 geometric_distance", geometric_distance, [((np.array([3.0, 4.0]), -5.0, np.array([[0.0, 0.0], [3.0, 4.0]])), np.array([-1.0, 4.0])),
    ((np.array([0.0, 2.0]), 0.0, np.array([[1.0, -1.5]])), np.array([-1.5]))])"""),
    (r"""**Task 2 (hinge loss).** Write `hinge(y, f)` $= \max(0, 1 - yf)$ element-wise (Part 2.4).""",
     "def hinge(y, f):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def hinge(y, f):\n    return np.maximum(0.0, 1.0 - np.asarray(y, dtype=float) * np.asarray(f, dtype=float))",
     r"""check_function("T2 hinge", hinge, [((np.array([1.0, 1.0, -1.0, -1.0]), np.array([2.0, 0.5, 0.5, -3.0])), np.array([0.0, 0.5, 1.5, 0.0]))])"""),
    (r"""**Task 3 (primal objective).** Write `svm_objective(w, b, X, y, C)` $= \tfrac12\lVert w\rVert^2 + C\sum_i\max(0, 1 - y_i(x_i^\top w + b))$.""",
     "def svm_objective(w, b, X, y, C):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def svm_objective(w, b, X, y, C):\n    return 0.5 * w @ w + C * hinge(y, X @ w + b).sum()",
     r"""_w, _b = np.array([0.7, -0.2]), 0.1
check("T3 svm_objective", svm_objective(_w, _b, Xb, yb, 2.0), 0.5 * _w @ _w + 2.0 * np.maximum(0, 1 - yb * (Xb @ _w + _b)).sum())"""),
    (r"""**Task 4 (subgradient).** Write `svm_subgradient(w, b, X, y, C)` returning one array `np.r_[g_w, g_b]` with $g_w = w - C\sum_{i: y_if_i < 1}y_ix_i$ and $g_b = -C\sum_{i: y_if_i < 1}y_i$ (Part 2.4). Away from kinks it equals the numerical derivative.""",
     "def svm_subgradient(w, b, X, y, C):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def svm_subgradient(w, b, X, y, C):\n    viol = y * (X @ w + b) < 1\n    gw = w - C * (y[viol, None] * X[viol]).sum(0)\n    gb = -C * y[viol].sum()\n    return np.r_[gw, gb]",
     r"""_th = np.array([0.6, 0.35, -0.05])
_J = lambda t: 0.5 * t[:2] @ t[:2] + 1.5 * np.maximum(0, 1 - yb * (Xb @ t[:2] + t[2])).sum()
_num = np.array([(_J(_th + 1e-7 * e) - _J(_th - 1e-7 * e)) / 2e-7 for e in np.eye(3)])
check_array("T4 svm_subgradient vs numerical derivative", svm_subgradient(_th[:2], _th[2], Xb, yb, 1.5), _num, tol=1e-4)"""),
    (r"""**Task 5 (fit the linear SVM from scratch).** Write `fit_primal(X, y, C, n_iter=20000, t0=100)`: subgradient steps with $\eta_t = 1/(t + t_0)$, returning the **average** of $(w, b)$ over the second half of the iterations (Part 3.1). Then `w_sg, b_sg = fit_primal(Xb, yb, 1.0)`. The check compares your objective with sklearn's optimum (within 1 %).""",
     "def fit_primal(X, y, C, n_iter=20000, t0=100):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nw_sg, b_sg = None, None",
     "def fit_primal(X, y, C, n_iter=20000, t0=100):\n    w, b = np.zeros(X.shape[1]), 0.0\n    ws, bs, k = np.zeros(X.shape[1]), 0.0, 0\n    for t in range(1, n_iter + 1):\n        g = svm_subgradient(w, b, X, y, C)\n        lr = 1.0 / (t + t0)\n        w, b = w - lr * g[:-1], b - lr * g[-1]\n        if t > n_iter // 2:\n            ws, bs, k = ws + w, bs + b, k + 1\n    return ws / k, bs / k\n\n\nw_sg, b_sg = fit_primal(Xb, yb, 1.0)",
     r"""_sk = SVC(kernel="linear", C=1.0, tol=1e-8).fit(Xb, yb)
_Jsk = 0.5 * _sk.coef_[0] @ _sk.coef_[0] + np.maximum(0, 1 - yb * (Xb @ _sk.coef_[0] + _sk.intercept_[0])).sum()
_Jme = 0.5 * w_sg @ w_sg + np.maximum(0, 1 - yb * (Xb @ w_sg + b_sg)).sum()
check("T5 objective within 1 % of sklearn", bool(_Jme <= 1.01 * _Jsk), True)
check("T5 direction of w (cosine with sklearn)", float(w_sg @ _sk.coef_[0] / np.linalg.norm(w_sg) / np.linalg.norm(_sk.coef_[0])), 1.0, tol=1e-3)"""),
    (r"""**Task 6 (RBF Gram matrix).** Write `rbf_gram(A, B, gamma)` returning the matrix $K_{ij} = e^{-\gamma\lVert a_i - b_j\rVert^2}$ without loops (hint: $\lVert a - b\rVert^2 = \lVert a\rVert^2 + \lVert b\rVert^2 - 2a^\top b$).""",
     "def rbf_gram(A, B, gamma):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def rbf_gram(A, B, gamma):\n    d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T\n    return np.exp(-gamma * np.maximum(d2, 0.0))",
     r"""_A, _B = Xb[:7], Xb[50:61]
check_array("T6 rbf_gram", rbf_gram(_A, _B, 0.7), rbf_kernel(_A, _B, gamma=0.7), tol=1e-10)"""),
    (r"""**Task 7 (explicit feature map of the degree-2 polynomial kernel).** Write `poly2_features(X)` for 2-column `X` such that `poly2_features(A) @ poly2_features(B).T` equals $(AB^\top + 1)^2$ (Part 2.6: six features).""",
     "def poly2_features(X):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def poly2_features(X):\n    x1, x2 = X[:, 0], X[:, 1]\n    return np.column_stack([np.ones(len(X)), np.sqrt(2) * x1, np.sqrt(2) * x2, x1 ** 2, x2 ** 2, np.sqrt(2) * x1 * x2])",
     r"""_A, _B = Xb[:6], Xb[100:105]
check_array("T7 phi(A) phi(B)' == (AB' + 1)^2", poly2_features(_A) @ poly2_features(_B).T, (_A @ _B.T + 1) ** 2, tol=1e-10)"""),
    (r"""**Task 8 (Mercer's condition).** Standardise the **training** dies (`StandardScaler` fitted on `Xraw[train_mask]`) into `Ztr`. Compute `min_eig_rbf` = the smallest eigenvalue of the RBF Gram matrix of `Ztr` with $\gamma = 1$, and `min_eig_sig` = the smallest eigenvalue of the sigmoid-kernel Gram matrix `sigmoid_kernel(Ztr, gamma=1.0, coef0=1.0)`. Set `rbf_is_valid` and `sigmoid_is_valid` (valid = smallest eigenvalue $> -10^{-8}$). Use `np.linalg.eigvalsh`.""",
     "Ztr = None          # YOUR CODE HERE\nmin_eig_rbf = None\nmin_eig_sig = None\nrbf_is_valid = None\nsigmoid_is_valid = None",
     "scaler = StandardScaler().fit(Xraw[train_mask])\nZtr = scaler.transform(Xraw[train_mask])\nmin_eig_rbf = np.linalg.eigvalsh(rbf_gram(Ztr, Ztr, 1.0)).min()\nmin_eig_sig = np.linalg.eigvalsh(sigmoid_kernel(Ztr, gamma=1.0, coef0=1.0)).min()\nrbf_is_valid = bool(min_eig_rbf > -1e-8)\nsigmoid_is_valid = bool(min_eig_sig > -1e-8)",
     r"""_Z = StandardScaler().fit(Xraw[train_mask]).transform(Xraw[train_mask])
check_array("T8 Ztr", Ztr, _Z)
check("T8 min_eig_sig", min_eig_sig, np.linalg.eigvalsh(sigmoid_kernel(_Z, gamma=1.0, coef0=1.0)).min(), tol=1e-6)
check("T8 rbf_is_valid", rbf_is_valid, True)
check("T8 sigmoid_is_valid", sigmoid_is_valid, False)"""),
    (r"""**Task 9 (the score from the support vectors).** Fit `svc = SVC(kernel="rbf", C=1.0, gamma=1.0)` on the standardised training dies (`scaler` from Task 8, labels `y[train_mask]`). For the standardised lot-D dies `Zte`, compute `f_manual` $= \sum_{i\in SV}(\alpha_iy_i)K(x_i, x) + b$ yourself from `svc.dual_coef_`, `svc.support_vectors_`, `svc.intercept_` and your `rbf_gram` (Part 2.6).""",
     "svc = None          # YOUR CODE HERE\nZte = None\nf_manual = None",
     "svc = SVC(kernel='rbf', C=1.0, gamma=1.0).fit(Ztr, y[train_mask])\nZte = scaler.transform(Xraw[~train_mask])\nf_manual = rbf_gram(Zte, svc.support_vectors_, 1.0) @ svc.dual_coef_[0] + svc.intercept_[0]",
     r"""_sc = StandardScaler().fit(Xraw[train_mask])
_svc = SVC(kernel="rbf", C=1.0, gamma=1.0).fit(_sc.transform(Xraw[train_mask]), y[train_mask])
check_array("T9 f_manual", f_manual, _svc.decision_function(_sc.transform(Xraw[~train_mask])), tol=1e-6)"""),
    (r"""**Task 10 (support vectors and the leave-one-out bound).** From `svc`: `n_sv` = number of support vectors, `n_bounded` = number with $|\alpha_iy_i| = C$ (use `np.isclose(np.abs(svc.dual_coef_[0]), 1.0)`), and `loo_bound` = `n_sv / n_train` (Part 4.3).""",
     "n_sv = None         # YOUR CODE HERE\nn_bounded = None\nloo_bound = None",
     "n_sv = int(svc.n_support_.sum())\nn_bounded = int(np.isclose(np.abs(svc.dual_coef_[0]), 1.0).sum())\nloo_bound = n_sv / train_mask.sum()",
     r"""check("T10 n_sv", n_sv, int(_svc.n_support_.sum()))
check("T10 n_bounded", n_bounded, int(np.isclose(np.abs(_svc.dual_coef_[0]), 1.0).sum()))
check("T10 loo_bound", loo_bound, _svc.n_support_.sum() / train_mask.sum())"""),
    (r"""**Task 11 (scaling is mandatory).** Fit `SVC(kernel="rbf", C=1.0, gamma=1.0)` on the **raw** training dies and store its lot-D accuracy `acc_raw`; store the lot-D accuracy of your standardised `svc` as `acc_scaled`.""",
     "acc_raw = None      # YOUR CODE HERE\nacc_scaled = None",
     "acc_raw = SVC(kernel='rbf', C=1.0, gamma=1.0).fit(Xraw[train_mask], y[train_mask]).score(Xraw[~train_mask], y[~train_mask])\nacc_scaled = svc.score(Zte, y[~train_mask])",
     r"""_ar = SVC(kernel="rbf", C=1.0, gamma=1.0).fit(Xraw[train_mask], y[train_mask]).score(Xraw[~train_mask], y[~train_mask])
check("T11 acc_raw", acc_raw, _ar)
check("T11 acc_scaled", acc_scaled, _svc.score(_sc.transform(Xraw[~train_mask]), y[~train_mask]))
check("T11 scaling helps", bool(acc_scaled > acc_raw), True)"""),
    (r"""**Task 12 (screen metrics on lot D).** Reject a lot-D die when `f_manual > 0`. Compute `capture` (share of lot-D fails rejected), `overkill` (number of lot-D passes rejected) and `escapes` (number of lot-D fails kept).""",
     "capture = None      # YOUR CODE HERE\noverkill = None\nescapes = None",
     "rej = f_manual > 0\nyD = y[~train_mask]\ncapture = rej[yD > 0].mean()\noverkill = int(np.sum(rej & (yD < 0)))\nescapes = int(np.sum(~rej & (yD > 0)))",
     r"""_rej = _svc.decision_function(_sc.transform(Xraw[~train_mask])) > 0
_yD = y[~train_mask]
check("T12 capture", capture, _rej[_yD > 0].mean())
check("T12 overkill", overkill, int(np.sum(_rej & (_yD < 0))))
check("T12 escapes", escapes, int(np.sum(~_rej & (_yD > 0))))"""),
    (r"""**Task 13 (interpretation).** Answer with `True` / `False`:
- `only_svs_matter`: does deleting a training die with $\alpha_i = 0$ change the fitted SVM?
- `score_is_probability`: is `decision_function` a probability of failing?
- `larger_gamma_smoother`: does a larger RBF $\gamma$ give a smoother boundary?
- `scaling_optional_rbf`: is standardising optional for an RBF SVM on readings in different units?""",
     "only_svs_matter = None   # YOUR CODE HERE\nscore_is_probability = None\nlarger_gamma_smoother = None\nscaling_optional_rbf = None",
     "only_svs_matter = False\nscore_is_probability = False\nlarger_gamma_smoother = False\nscaling_optional_rbf = False",
     r"""check("T13 deleting a non-SV changes the model", only_svs_matter, False)
check("T13 score_is_probability", score_is_probability, False)
check("T13 larger_gamma_smoother", larger_gamma_smoother, False)
check("T13 scaling_optional_rbf", scaling_optional_rbf, False)"""),
]
def build(kind: str):
    head = (f"# m14 SVM & kernels: {kind}\n\n"
            "Data: 600 dies with two WS readings (`vref_ws_mv`, `idd_ws_ma`, very different units) and an FT outcome "
            "`y` coded +1 = fail, -1 = pass, lots A-D (`df`). Lot D is held out (`train_mask` selects lots A-C). "
            "`Xb`, `yb` are 200 overlapping 2-D dies for the linear tasks. Write your code in the cells marked "
            "`# YOUR CODE HERE`, then run the check cell below it. Tasks build on each other: run them in order.")
    cells = [md(head), code(SETUP_ASSIGN)]
    for text, blank, answer, chk in TASKS:
        cells += [md(text), code(answer if kind == "solution" else blank), code(chk)]
    cells.append(code("summary()"))
    return new_notebook(cells=cells, metadata=KERNEL)
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    nbformat.write(new_notebook(cells=LESSON, metadata=KERNEL), OUT / "lesson.ipynb")
    nbformat.write(build("assignment"), OUT / "assignment.ipynb")
    nbformat.write(build("solution"), OUT / "solution.ipynb")
    print("wrote", sorted(p.name for p in OUT.glob("*.ipynb")))
if __name__ == "__main__":
    main()
