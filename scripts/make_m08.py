"""Generate the m08 ridge / lasso / elastic net notebooks (lesson, assignment, solution) with nbformat.

Run: conda run -n ds_learning python scripts/make_m08.py
Idempotent: overwrites the three notebooks in modules/b1_linear/m08_ridge_lasso_elastic_net/.
Follows the full 8-part model template (course/module_template.md), same structure as make_m07.py.
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

OUT = Path(__file__).resolve().parent.parent / "modules" / "b1_linear" / "m08_ridge_lasso_elastic_net"
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}


def md(text: str):
    return new_markdown_cell(text.strip("\n"))


def code(text: str):
    return new_code_cell(text.strip("\n"))


SETUP_LESSON = r"""
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import optimize, stats
from sklearn.linear_model import (LinearRegression, Ridge, RidgeCV, Lasso, LassoCV, ElasticNet, ElasticNetCV,
                                  lasso_path, enet_path)
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error
from sklearn.exceptions import ConvergenceWarning
from dslearn.data import ws_ft_wide
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m08_ridge_lasso_elastic_net")
use_style()
warnings.filterwarnings("ignore", category=ConvergenceWarning)
np.set_printoptions(precision=4, suppress=True)
pd.set_option("display.precision", 4)
"""

LESSON = []

# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m08 Ridge, lasso and elastic net: lesson

**Question the model answers:** *"Same question as linear regression (what output do I expect from these inputs?), but I have many inputs, several of them measure nearly the same thing, and I would rather have a slightly biased answer that is stable than an unbiased one that jumps around."*

Regularisation is the first time in this course that we **deliberately add bias to reduce variance**. The idea comes back in every later model: weight decay in neural networks, `reg_lambda` / `reg_alpha` in gradient boosting, the `C` of SVMs and logistic regression (m09).

| Part | Content |
|---|---|
| 1 | How it thinks: OLS is unstable with correlated inputs; a penalty on the coefficient size calms it down |
| 2 | The math: ridge closed form, SVD shrinkage, constraint geometry, lasso soft-thresholding, coordinate descent, elastic net, the Bayesian (MAP) view |
| 3 | Build it from scratch in NumPy: ridge (3 ways), lasso and elastic net by coordinate descent, matched to sklearn |
| 4 | Statistics: bias and variance of ridge, effective degrees of freedom, the regularisation path, why lasso has no ordinary p-values |
| 5 | Data: why scaling is mandatory, the intercept, categorical columns, leakage inside cross-validation |
| 6 | Library: `Ridge`, `RidgeCV`, `Lasso`, `LassoCV`, `ElasticNet`, `ElasticNetCV`, every parameter explained; choosing lambda by CV and the 1-SE rule |
| 7 | Failure modes, each with a check you can run |
| 8 | Apply to test data: pick a few wafer-sort parameters, out of 30 correlated ones, that predict a final-test value |

**Prerequisites:** m07 (OLS, normal equations, VIF, bias-variance), m01 (SVD, eigenvalues), m04 (likelihood, priors, MAP), m05 (gradient / coordinate descent).

**References used in this module**
- Practical Statistics for Data Scientists (Bruce, Bruce & Gedeck, 2nd ed.) › Chapter 6. Statistical Machine Learning › Boosting / Regularization: Avoiding Overfitting › p.296 (ridge and lasso penalties, L2 vs L1).
- Practical Statistics for Data Scientists › Chapter 4. Regression and Prediction › Interpreting the Regression Equation / Multicollinearity › p.190 (why correlated predictors make coefficients unstable).
"""),
code(SETUP_LESSON)]

# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks

Imagine the reference voltage of a die measured at two pads, `vref_pad1` and `vref_pad2`. They agree to within a few microvolts, so they are almost the same column. The final-test value really depends on *the* reference voltage, with slope 1.

OLS has to split the effect between the two columns. The data can tell that $b_1 + b_2 \approx 1$, but it cannot tell how to split it: $(1, 0)$, $(0, 1)$, $(5, -4)$ all fit almost equally well. A slightly different sample of dies gives a wildly different split (m07 Part 7.3). The *predictions* are fine; the *coefficients* are noise.

**Ridge's answer:** among all the coefficient vectors that fit about equally well, prefer the one with the smallest size $\|b\|^2 = b_1^2 + b_2^2$. On the line $b_1 + b_2 = 1$ the smallest one is $(0.5, 0.5)$: share the effect equally. One extra term in the objective,
$$\text{minimise}\quad \underbrace{\sum_i (y_i - x_i^\top b)^2}_{\text{fit the data}} + \underbrace{\lambda \sum_j b_j^2}_{\text{stay small}},$$
and the coefficients become stable. $\lambda \ge 0$ is the knob: $\lambda = 0$ is OLS, $\lambda \to \infty$ forces every slope to 0.

**Lasso's answer:** use $\lambda\sum_j |b_j|$ instead. The absolute value has a corner at 0, and (Part 2) that corner makes many coefficients *exactly* zero: lasso **selects** columns as well as shrinking them (PSDS › Ch. 6 › Regularization: Avoiding Overfitting › p.296).

The picture below fits 300 bootstrap samples of 60 dies and plots the fitted $(b_1, b_2)$ pairs.
"""),
code(r"""
rng = np.random.default_rng(0)
n1 = 60
vref1 = rng.normal(0, 1, n1)
vref2 = vref1 + rng.normal(0, 0.05, n1)                  # second pad: nearly a copy
y1 = 1.0 * vref1 + rng.normal(0, 0.5, n1)
X2 = np.column_stack([vref1, vref2])
X2c, y1c = X2 - X2.mean(0), y1 - y1.mean()               # centre: the intercept is then 0 (Part 2)
pairs_ols, pairs_ridge = [], []
for _ in range(300):
    i = rng.integers(0, n1, n1)
    Xi, yi = X2c[i] - X2c[i].mean(0), y1c[i] - y1c[i].mean()
    pairs_ols.append(np.linalg.lstsq(Xi, yi, rcond=None)[0])
    pairs_ridge.append(np.linalg.solve(Xi.T @ Xi + 5.0 * np.eye(2), Xi.T @ yi))
pairs_ols, pairs_ridge = np.array(pairs_ols), np.array(pairs_ridge)
fig, ax = new_figure("300 bootstrap fits of (b1, b2) for two near-copy inputs", "b1 (pad 1)", "b2 (pad 2)")
ax.scatter(*pairs_ols.T, s=8, alpha=0.5, label="OLS")
ax.scatter(*pairs_ridge.T, s=8, alpha=0.7, label="ridge, lambda = 5")
ax.plot([-3, 4], [4, -3], "k:", lw=1, label="b1 + b2 = 1")
ax.set_aspect("equal")
ax.legend()
plt.show()
print("OLS   sd of b1, b2:", pairs_ols.std(0), "  sd of b1+b2:", pairs_ols.sum(1).std().round(4))
print("ridge sd of b1, b2:", pairs_ridge.std(0), "  sd of b1+b2:", pairs_ridge.sum(1).std().round(4))
"""),
md(r"""
OLS scatters along the line $b_1 + b_2 = 1$ (the data pin down the sum, not the split); ridge sits near $(0.5, 0.5)$ with a far smaller spread. Ridge's sum is slightly below 1: that is the **bias** we pay. Part 4 shows when the trade is worth it.

**The second problem: $p$ close to $n$.** With 40 dies and 35 columns, OLS has only 5 residual degrees of freedom; it fits the noise almost perfectly and predicts new dies badly. A penalty restores sane test error.
"""),
code(r"""
rng = np.random.default_rng(1)
n_tr, p_big = 40, 35
beta_true = np.r_[np.array([2.0, -1.5, 1.0]), np.zeros(p_big - 3)]
Xb_tr = rng.normal(size=(n_tr, p_big))
Xb_te = rng.normal(size=(2000, p_big))
yb_tr = Xb_tr @ beta_true + rng.normal(0, 1.0, n_tr)
yb_te = Xb_te @ beta_true + rng.normal(0, 1.0, 2000)
rows = []
for name, m in [("OLS", LinearRegression()), ("ridge alpha=10", Ridge(alpha=10.0)), ("lasso alpha=0.1", Lasso(alpha=0.1))]:
    m.fit(Xb_tr, yb_tr)
    rows.append({"model": name, "train MSE": mean_squared_error(yb_tr, m.predict(Xb_tr)),
                 "test MSE": mean_squared_error(yb_te, m.predict(Xb_te)), "non-zero coefs": int(np.sum(np.abs(m.coef_) > 1e-10))})
display(pd.DataFrame(rows))
print("noise floor (best possible test MSE) = 1.0")
"""),
md(r"""
**Key idea to keep:** a penalty on the size of the coefficients trades a little bias for a large drop in variance. Ridge (L2) shrinks everything smoothly and shares effects among correlated columns; lasso (L1) shrinks and sets some coefficients exactly to zero; elastic net mixes the two.
""")]

# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math, step by step

**Notation.** As in m07, but with two changes that make the algebra clean:
1. **Centre** $y$ and every input column, and **standardise** the inputs: $z_{ij} = (x_{ij} - \bar x_j)/s_j$. After centring, the intercept is simply $\bar y$ and is **never penalised** (penalising it would make the model depend on where you put the zero of the y axis).
2. $X$ below is the $n \times p$ matrix of standardised inputs **without** a ones column; $y$ is centred.

### 2.1 Ridge regression: the closed form

**Step 1 (objective).** $J(\beta) = \|y - X\beta\|^2 + \lambda\|\beta\|^2 = (y - X\beta)^\top(y - X\beta) + \lambda\beta^\top\beta$.

**Step 2 (gradient).** From m07 Step 3, $\nabla\|y - X\beta\|^2 = -2X^\top y + 2X^\top X\beta$, and $\nabla(\lambda\beta^\top\beta) = 2\lambda\beta$. So
$$\nabla J = -2X^\top y + 2X^\top X\beta + 2\lambda\beta = -2X^\top y + 2(X^\top X + \lambda I)\beta.$$

**Step 3 (set to zero).**
$$\boxed{\hat\beta_{\text{ridge}} = (X^\top X + \lambda I)^{-1}X^\top y}$$

**Step 4 (it always exists).** The Hessian is $2(X^\top X + \lambda I)$. For any $v \ne 0$: $v^\top(X^\top X + \lambda I)v = \|Xv\|^2 + \lambda\|v\|^2 > 0$ when $\lambda > 0$. So the matrix is positive definite and invertible **even if $X$ has duplicate columns or $p > n$**. Ridge was invented for exactly this (Hoerl and Kennard, 1970): adding $\lambda$ to the diagonal "lifts" the near-zero eigenvalues that made $X^\top X$ nearly singular.

**Step 5 (the data-augmentation view).** Append $p$ fake rows $\sqrt\lambda\,I$ to $X$ and $p$ zeros to $y$. The OLS RSS of the augmented data is $\|y - X\beta\|^2 + \|0 - \sqrt\lambda I\beta\|^2 = J(\beta)$. **Ridge = OLS plus $p$ fake observations that say "each coefficient is 0"**, each with weight $\lambda$. Useful: any OLS solver becomes a ridge solver.

### 2.2 Ridge through the SVD: shrinkage along principal directions

Write the thin SVD $X = UDV^\top$ (m01): $U$ is $n\times p$ with orthonormal columns, $D = \mathrm{diag}(d_1 \ge \dots \ge d_p \ge 0)$, $V$ is $p \times p$ orthogonal. Then $X^\top X = VD^2V^\top$ and $X^\top X + \lambda I = V(D^2 + \lambda I)V^\top$, so
$$\hat\beta_{\text{ridge}} = V(D^2 + \lambda I)^{-1}V^\top\,VDU^\top y = V\,\mathrm{diag}\!\left(\frac{d_j}{d_j^2 + \lambda}\right)U^\top y.$$
The fitted values are
$$\hat y = X\hat\beta = \sum_{j=1}^{p} u_j\,\underbrace{\frac{d_j^2}{d_j^2 + \lambda}}_{\text{shrinkage factor } \in (0,1]}\,u_j^\top y.$$
Read it: OLS ($\lambda = 0$) projects $y$ onto every principal direction $u_j$ with factor 1. Ridge multiplies the projection by $d_j^2/(d_j^2+\lambda)$: directions with **large** $d_j$ (strong, well-measured patterns in the inputs, e.g. "the vref block as a whole") are kept almost intact; directions with **small** $d_j$ (tiny differences between near-copies, which is where OLS amplified the noise) are shrunk hard. Ridge is a *soft* version of principal-component regression (m22), which keeps the top components with factor 1 and drops the rest.

**Effective degrees of freedom.** The fit is linear in $y$: $\hat y = H_\lambda y$ with $H_\lambda = X(X^\top X + \lambda I)^{-1}X^\top$. Define, as for OLS where $\mathrm{tr}(H) = p$,
$$\mathrm{df}(\lambda) = \mathrm{tr}(H_\lambda) = \sum_j \frac{d_j^2}{d_j^2+\lambda},$$
which falls smoothly from $p$ (at $\lambda = 0$) to 0 (at $\lambda \to \infty$). It is the honest "number of parameters" of a ridge fit.

### 2.3 The constraint form and its geometry

By Lagrange duality, minimising $\mathrm{RSS} + \lambda\|\beta\|^2$ is the same as
$$\min_\beta\ \mathrm{RSS}(\beta)\quad\text{subject to}\quad \|\beta\|_2^2 \le t,$$
for some budget $t$ that shrinks as $\lambda$ grows (one-to-one). Similarly lasso is $\min \mathrm{RSS}$ subject to $\|\beta\|_1 = \sum|\beta_j| \le t$.

Picture in 2-D: the RSS contours are ellipses centred at the OLS solution (m07 Part 1 bowl). The constrained solution is where the smallest ellipse first touches the constraint region.
- L2 region = a **disc**. Its boundary is smooth, so the touching point is generally off the axes: both coefficients non-zero, both shrunk.
- L1 region = a **diamond** with corners **on the axes**. An ellipse coming from a generic direction very often touches a corner first, and at a corner one coefficient is **exactly 0**. In $p$ dimensions the L1 ball has $2p$ corners and many edges and faces lying in coordinate subspaces, so sparsity becomes even more likely.
"""),
code(r"""
A_ell = np.array([[1.0, 0.75], [0.75, 1.0]])              # X^T X of two correlated inputs
b_ols2 = np.array([1.6, 0.5])
g1, g2 = np.meshgrid(np.linspace(-1, 2.2, 300), np.linspace(-1, 2.2, 300))
D1, D2 = g1 - b_ols2[0], g2 - b_ols2[1]
rss_grid = A_ell[0, 0] * D1 ** 2 + 2 * A_ell[0, 1] * D1 * D2 + A_ell[1, 1] * D2 ** 2   # RSS - RSS_min
t_budget = 1.0


def constrained(norm_fn):
    cons = {"type": "ineq", "fun": lambda b: t_budget - norm_fn(b)}
    f = lambda b: (b - b_ols2) @ A_ell @ (b - b_ols2)
    return optimize.minimize(f, x0=np.array([0.1, 0.1]), constraints=[cons], method="SLSQP").x


b_l2 = constrained(lambda b: np.sqrt(b @ b))               # ||b||_2 <= 1
b_l1 = constrained(lambda b: np.abs(b).sum())              # ||b||_1 <= 1
fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
for ax, sol, name in [(axes[0], b_l2, "L2 (ridge): disc"), (axes[1], b_l1, "L1 (lasso): diamond")]:
    level = (sol - b_ols2) @ A_ell @ (sol - b_ols2)
    ax.contour(g1, g2, rss_grid, levels=[0.05, 0.2, 0.5, level, 2.0, 3.5], colors="grey", linewidths=0.8)
    ax.contour(g1, g2, rss_grid, levels=[level], colors="C1", linewidths=2)
    th = np.linspace(0, 2 * np.pi, 400)
    if "L2" in name:
        ax.fill(np.cos(th), np.sin(th), alpha=0.3, color="C0")
    else:
        ax.fill([1, 0, -1, 0], [0, 1, 0, -1], alpha=0.3, color="C0")
    ax.plot(*b_ols2, "k*", ms=12, label="OLS solution")
    ax.plot(*sol, "ro", ms=8, label=f"constrained solution {np.round(sol, 3)}")
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.set(title=name, xlabel="b1", ylabel="b2", aspect="equal")
    ax.legend(loc="lower left", fontsize=8)
plt.tight_layout()
plt.show()
print("L2 solution:", b_l2.round(4), "  L1 solution:", b_l1.round(4), " <- b2 is exactly 0 at the diamond corner")
"""),
md(r"""
### 2.4 Lasso in one dimension: soft-thresholding, derived

The lasso has no closed form in general, because $|b|$ has no derivative at 0. Solve the one-coefficient problem first; it is the building block of everything else.

**Problem.** $\min_b\ f(b) = \tfrac12(b - z)^2 + \gamma|b|$, with $\gamma \ge 0$ and $z$ a number (think: $z$ = the OLS estimate of a standardised input).

**Subgradient.** For a convex function with a corner, the *subdifferential* at the corner is the set of all slopes of lines that touch from below: $\partial|b| = \{\mathrm{sign}(b)\}$ for $b \ne 0$, and $\partial|b| = [-1, 1]$ at $b = 0$. The minimum is where $0 \in \partial f(b) = b - z + \gamma\,\partial|b|$.

**Case $b > 0$:** $0 = b - z + \gamma \Rightarrow b = z - \gamma$, consistent only if $z > \gamma$.
**Case $b < 0$:** $0 = b - z - \gamma \Rightarrow b = z + \gamma$, consistent only if $z < -\gamma$.
**Case $b = 0$:** need $0 \in -z + \gamma[-1,1]$, i.e. $|z| \le \gamma$.

Together:
$$\boxed{\hat b = S(z, \gamma) = \mathrm{sign}(z)\,\max(|z| - \gamma,\ 0)}\qquad\text{(soft-thresholding)}$$
Every estimate smaller than $\gamma$ in size becomes **exactly 0**; larger ones are pulled toward 0 by $\gamma$. Compare ridge in one dimension: $\min \tfrac12(b-z)^2 + \tfrac\lambda2 b^2$ gives $\hat b = z/(1+\lambda)$: proportional shrinkage, never exactly 0. And "best subset" (keep or drop) gives hard-thresholding: $z$ if $|z| > \gamma$, else 0.
"""),
code(r"""
def soft_threshold(z, g):
    return np.sign(z) * np.maximum(np.abs(z) - g, 0.0)


zz = np.linspace(-3, 3, 601)
fig, ax = new_figure("One coefficient: three ways to shrink an estimate z", "OLS estimate z", "penalised estimate")
ax.plot(zz, zz, "k:", lw=1, label="OLS (no penalty)")
ax.plot(zz, soft_threshold(zz, 1.0), label="lasso: soft threshold, gamma = 1")
ax.plot(zz, zz / (1 + 1.0), label="ridge: z / (1 + lambda), lambda = 1")
ax.plot(zz, np.where(np.abs(zz) > 1.0, zz, 0.0), "--", label="best subset: hard threshold")
ax.legend()
plt.show()
f_obj = lambda b, z, g: 0.5 * (b - z) ** 2 + g * abs(b)
for z0 in [2.5, 0.4, -1.7]:
    brute = optimize.minimize_scalar(f_obj, args=(z0, 1.0), bounds=(-5, 5), method="bounded", options={"xatol": 1e-10}).x
    print(f"z = {z0:5.2f}: soft threshold {soft_threshold(z0, 1.0):7.4f}   numerical minimum {brute:7.4f}")
"""),
md(r"""
### 2.5 Coordinate descent for the lasso, derived

sklearn's lasso objective (note the $\frac{1}{2n}$, which makes `alpha` independent of the sample size):
$$J(\beta) = \frac{1}{2n}\|y - X\beta\|^2 + \alpha\|\beta\|_1.$$
**Idea:** optimise one coefficient at a time with the others frozen, cycle through all $p$, repeat until nothing moves. Because $J$ is convex and the non-smooth part is a sum of one-coordinate terms, this converges to the global minimum (Tseng, 2001).

**Step 1 (isolate $\beta_j$).** Let $r^{(j)} = y - \sum_{k\ne j}x_k\beta_k$ be the *partial residual* (what is left for column $j$ to explain). Then
$$J = \frac{1}{2n}\|r^{(j)} - x_j\beta_j\|^2 + \alpha|\beta_j| + \text{const} = \frac{1}{2n}\big(x_j^\top x_j\,\beta_j^2 - 2\beta_j\,x_j^\top r^{(j)}\big) + \alpha|\beta_j| + \text{const}.$$
**Step 2 (complete the square).** With $a_j = x_j^\top x_j/n$ and $\rho_j = x_j^\top r^{(j)}/n$:
$$J = \frac{a_j}{2}\Big(\beta_j - \frac{\rho_j}{a_j}\Big)^2 + \alpha|\beta_j| + \text{const} = a_j\Big[\tfrac12\Big(\beta_j - \frac{\rho_j}{a_j}\Big)^2 + \frac{\alpha}{a_j}|\beta_j|\Big] + \text{const}.$$
**Step 3 (use 2.4).** The bracket is the one-dimensional problem with $z = \rho_j/a_j$ and $\gamma = \alpha/a_j$, so $\beta_j \leftarrow S(\rho_j/a_j, \alpha/a_j) = S(\rho_j, \alpha)/a_j$:
$$\boxed{\beta_j \leftarrow \frac{S\!\left(\tfrac1n x_j^\top r^{(j)},\ \alpha\right)}{\tfrac1n x_j^\top x_j}}$$
For standardised columns $a_j = 1$. In code keep the full residual $r = y - X\beta$ and use $x_j^\top r^{(j)} = x_j^\top r + x_j^\top x_j\,\beta_j$; after the update, correct $r$ by $-x_j\,\Delta\beta_j$. One sweep costs $O(np)$.

**The largest useful alpha.** At $\beta = 0$, $r^{(j)} = y$; all coefficients stay 0 if $|x_j^\top y|/n \le \alpha$ for every $j$. So
$$\alpha_{\max} = \max_j \frac{|x_j^\top y|}{n}$$
is where the lasso path starts (everything 0). sklearn builds its grid of `alphas` downward from $\alpha_{\max}$ to `eps` $\times\,\alpha_{\max}$.

### 2.6 Elastic net

sklearn's objective, with mixing parameter `l1_ratio` $= \rho \in [0,1]$:
$$J(\beta) = \frac{1}{2n}\|y - X\beta\|^2 + \alpha\rho\|\beta\|_1 + \frac{\alpha(1-\rho)}{2}\|\beta\|_2^2.$$
The extra quadratic term adds $\frac{\alpha(1-\rho)}{2}\beta_j^2$ to Step 2, i.e. $a_j \to a_j + \alpha(1-\rho)$, so
$$\beta_j \leftarrow \frac{S\!\left(\tfrac1n x_j^\top r^{(j)},\ \alpha\rho\right)}{\tfrac1n x_j^\top x_j + \alpha(1-\rho)}.$$
$\rho = 1$ is the lasso; $\rho = 0$ is ridge with $\lambda_{\text{ridge}} = n\alpha$ (because sklearn's `Ridge` uses $\|y-X\beta\|^2 + \lambda\|\beta\|^2$ without the $\frac{1}{2n}$). **Why mix?** With a group of highly correlated columns, the lasso tends to pick one at random and drop the others (Part 7.2); the L2 part makes the objective strictly convex and pulls correlated columns toward a shared value (the *grouping effect*), while the L1 part still zeroes the irrelevant ones.

### 2.7 The Bayesian view: penalties are priors (link to m04)

Model: $y \mid \beta \sim \mathcal N(X\beta, \sigma^2 I)$. Put a prior on each coefficient and find the **maximum a posteriori (MAP)** estimate, $\arg\max\,p(\beta\mid y) = \arg\min\,[-\log p(y\mid\beta) - \log p(\beta)]$.

**Gaussian prior** $\beta_j \sim \mathcal N(0, \tau^2)$:
$$-\log p(\beta\mid y) = \frac{\|y - X\beta\|^2}{2\sigma^2} + \frac{\|\beta\|^2}{2\tau^2} + \text{const}.$$
Multiply by $2\sigma^2$ (does not move the minimum): $\|y - X\beta\|^2 + \frac{\sigma^2}{\tau^2}\|\beta\|^2$. **Ridge with $\lambda = \sigma^2/\tau^2$.** A tight prior (small $\tau$: "I believe the effects are small") or noisy data (large $\sigma$) means strong shrinkage. Because the posterior is Gaussian, the MAP is also the posterior mean.

**Laplace prior** $p(\beta_j) = \frac{1}{2b}e^{-|\beta_j|/b}$:
$$-\log p(\beta\mid y) = \frac{\|y - X\beta\|^2}{2\sigma^2} + \frac{\|\beta\|_1}{b} + \text{const}.$$
Multiply by $\sigma^2/n$: $\frac{1}{2n}\|y-X\beta\|^2 + \frac{\sigma^2}{nb}\|\beta\|_1$. **Lasso with $\alpha = \sigma^2/(nb)$.** The Laplace density has a sharp peak at 0, the probabilistic twin of the diamond's corner. One subtlety: only the MAP (the mode) has exact zeros; the posterior *mean* of a Laplace-prior model is never exactly 0. Sparsity is a property of the point estimate, not a belief that the effect is exactly zero.

This closes a loop with m04: OLS = MLE with a flat prior; ridge and lasso = MAP with Gaussian and Laplace priors.
"""),
code(r"""
rng = np.random.default_rng(2)
Xm = rng.normal(size=(50, 4))
Xm -= Xm.mean(0)
ym = Xm @ np.array([1.0, 0.0, -0.5, 0.2]) + rng.normal(0, 0.8, 50)
ym -= ym.mean()
sigma, tau, b_lap = 0.8, 0.3, 0.05
neg_post_gauss = lambda b: np.sum((ym - Xm @ b) ** 2) / (2 * sigma ** 2) + np.sum(b ** 2) / (2 * tau ** 2)
map_g = optimize.minimize(neg_post_gauss, np.zeros(4), method="BFGS", options={"gtol": 1e-10}).x
ridge_g = np.linalg.solve(Xm.T @ Xm + sigma ** 2 / tau ** 2 * np.eye(4), Xm.T @ ym)
print("Gaussian-prior MAP (numerical):", map_g, "\nridge with lambda = sigma^2/tau^2:", ridge_g)
neg_post_lap = lambda b: np.sum((ym - Xm @ b) ** 2) / (2 * sigma ** 2) + np.sum(np.abs(b)) / b_lap
map_l = optimize.minimize(neg_post_lap, np.zeros(4), method="Powell", options={"xtol": 1e-10, "ftol": 1e-14}).x
lasso_l = Lasso(alpha=sigma ** 2 / (50 * b_lap), fit_intercept=False, tol=1e-12, max_iter=100000).fit(Xm, ym).coef_
print("Laplace-prior MAP (numerical):", map_l.round(4), "\nlasso with alpha = sigma^2/(n b):", lasso_l.round(4))
""")]

# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy only)

Dataset for the rest of the lesson: 240 dies, 30 wafer-sort (WS) columns in six blocks of five strongly correlated readings (one block = one circuit measured at five test conditions), and one final-test target `ft_gain_err_ppm`. Only three columns truly matter (generator docstring: `vref_mv_c1`, `vos_uv_c3`, `fosc_khz_c2`). This is the realistic WS situation: many correlated parameters, few real drivers, and very different units.

Recipe for every penalised fit below:
1. standardise $X$ (mean 0, sd 1, using `ddof=0` like `StandardScaler`) and centre $y$;
2. solve the penalised problem without an intercept;
3. intercept $= \bar y - \sum_j \hat\beta_j^{\text{raw}}\bar x_j$ with $\hat\beta_j^{\text{raw}} = \hat\beta_j/s_j$ (m07 Part 3).
"""),
code(r"""
df = ws_ft_wide(n=240, seed=0)
ws_cols = [c for c in df.columns if c not in ("lot", "ft_gain_err_ppm")]
Xraw = df[ws_cols].to_numpy()
yraw = df["ft_gain_err_ppm"].to_numpy()
mu, sd = Xraw.mean(0), Xraw.std(0)
Z = (Xraw - mu) / sd
yc = yraw - yraw.mean()
n, p = Z.shape
print(f"n = {n} dies, p = {p} WS columns")
display(df[ws_cols[:5]].corr().round(2))
print("condition number of the standardised X:", round(np.linalg.cond(Z), 1))


def ridge_closed(X, y, lam):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)


def ridge_svd(X, y, lam):
    U, d, Vt = np.linalg.svd(X, full_matrices=False)
    return Vt.T @ (d / (d ** 2 + lam) * (U.T @ y))


def ridge_augmented(X, y, lam):
    Xa = np.vstack([X, np.sqrt(lam) * np.eye(X.shape[1])])
    ya = np.r_[y, np.zeros(X.shape[1])]
    return np.linalg.lstsq(Xa, ya, rcond=None)[0]


lam = 25.0
b_c, b_s, b_a = ridge_closed(Z, yc, lam), ridge_svd(Z, yc, lam), ridge_augmented(Z, yc, lam)
sk_r = Ridge(alpha=lam, fit_intercept=True).fit(Z, yraw)
print("closed form == SVD == augmented OLS:", np.allclose(b_c, b_s), np.allclose(b_c, b_a))
print("== sklearn Ridge(alpha=25):", np.allclose(b_c, sk_r.coef_), "  intercept", round(sk_r.intercept_, 6), "= mean(y)", round(yraw.mean(), 6))
d_sv = np.linalg.svd(Z, compute_uv=False)
print("effective df at lambda=25:", round(np.sum(d_sv ** 2 / (d_sv ** 2 + lam)), 3), "of", p,
      "  trace of hat matrix:", round(np.trace(Z @ np.linalg.solve(Z.T @ Z + lam * np.eye(p), Z.T)), 3))
"""),
md(r"""
Now coordinate descent for the lasso and elastic net (Part 2.5 and 2.6). The stopping rule is the largest coefficient change in a full sweep.
"""),
code(r"""
def enet_cd(X, y, alpha, l1_ratio=1.0, n_iter=10000, tol=1e-12, beta0=None):
    # minimise 1/(2n)||y - X b||^2 + alpha*l1_ratio*||b||_1 + alpha*(1-l1_ratio)/2*||b||^2
    n_obs, n_feat = X.shape
    beta = np.zeros(n_feat) if beta0 is None else beta0.copy()
    r = y - X @ beta                                   # full residual, kept up to date
    a = (X ** 2).sum(0) / n_obs                        # x_j^T x_j / n  (1 for standardised columns)
    for sweep in range(n_iter):
        max_step = 0.0
        for j in range(n_feat):
            rho = X[:, j] @ r / n_obs + a[j] * beta[j]     # x_j^T r^(j) / n
            new = soft_threshold(rho, alpha * l1_ratio) / (a[j] + alpha * (1 - l1_ratio))
            step = new - beta[j]
            if step != 0.0:
                r -= X[:, j] * step
                beta[j] = new
                max_step = max(max_step, abs(step))
        if max_step < tol:
            break
    return beta, sweep + 1


def lasso_cd(X, y, alpha, **kw):
    return enet_cd(X, y, alpha, l1_ratio=1.0, **kw)


alpha = 0.2
b_lasso, sweeps = lasso_cd(Z, yc, alpha)
sk_l = Lasso(alpha=alpha, tol=1e-14, max_iter=100000).fit(Z, yraw)
print(f"lasso CD converged in {sweeps} sweeps; max |ours - sklearn| = {np.abs(b_lasso - sk_l.coef_).max():.2e}")
b_en, _ = enet_cd(Z, yc, alpha, l1_ratio=0.5)
sk_e = ElasticNet(alpha=alpha, l1_ratio=0.5, tol=1e-14, max_iter=100000).fit(Z, yraw)
print(f"elastic net CD: max |ours - sklearn| = {np.abs(b_en - sk_e.coef_).max():.2e}")
b_r0, _ = enet_cd(Z, yc, alpha, l1_ratio=0.0)
print("l1_ratio = 0 equals Ridge with lambda = n*alpha:", np.allclose(b_r0, ridge_closed(Z, yc, n * alpha), atol=1e-8))
alpha_max = np.max(np.abs(Z.T @ yc)) / n
print(f"alpha_max = {alpha_max:.4f}: non-zeros just above it = {np.sum(lasso_cd(Z, yc, 1.0001 * alpha_max)[0] != 0)},"
      f" at 0.9*alpha_max = {np.sum(lasso_cd(Z, yc, 0.9 * alpha_max)[0] != 0)}")
tab = pd.DataFrame({"lasso": b_lasso, "elastic net 0.5": b_en, "ridge (n*alpha)": b_r0}, index=ws_cols)
display(tab[(tab.abs() > 1e-8).any(axis=1)].round(4))
"""),
md(r"""
**The regularisation path.** Solve on a grid of alphas from $\alpha_{\max}$ downward, starting each fit from the previous solution (*warm start*: neighbouring solutions are close, so each fit takes only a few sweeps). Plot every coefficient against $\log\alpha$.
"""),
code(r"""
alphas = alpha_max * np.logspace(0, -3, 60)
path, beta_ws = [], np.zeros(p)
for a_ in alphas:
    beta_ws, _ = lasso_cd(Z, yc, a_, beta0=beta_ws, tol=1e-10)
    path.append(beta_ws)
path = np.array(path)
alphas_sk, coefs_sk, _ = lasso_path(Z, yc, alphas=alphas, tol=1e-12, max_iter=100000)
print("our path == sklearn lasso_path:", np.allclose(path, coefs_sk.T, atol=1e-6))
ridge_lams = np.logspace(-2, 5, 60)
rpath = np.array([ridge_svd(Z, yc, l_) for l_ in ridge_lams])
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
truth_cols = ["vref_mv_c1", "vos_uv_c3", "fosc_khz_c2"]
for j, c in enumerate(ws_cols):
    kw = dict(lw=2.2, label=c) if c in truth_cols else dict(lw=0.7, color="grey", alpha=0.6)
    axes[0].plot(alphas, path[:, j], **kw)
    axes[1].plot(ridge_lams, rpath[:, j], **kw)
axes[0].set(xscale="log", xlabel="alpha (log)", ylabel="coefficient (per 1 sd)", title="lasso path: one column enters at a time")
axes[1].set(xscale="log", xlabel="lambda (log)", ylabel="coefficient (per 1 sd)", title="ridge path: everything shrinks smoothly, nothing is 0")
axes[0].invert_xaxis()
axes[1].invert_xaxis()
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.show()
first = [ws_cols[j] for j in np.argsort([np.argmax(path[:, j] != 0) if np.any(path[:, j] != 0) else 999 for j in range(p)])[:5]]
print("first five columns to enter the lasso path:", first)
""")]

# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. The statistics behind it

### 4.1 Bias and variance of ridge, derived

Under the m07 model $y = X\beta + \varepsilon$, $\mathrm{Var}(\varepsilon) = \sigma^2 I$, and with $W_\lambda = (X^\top X + \lambda I)^{-1}$:
- **Mean:** $E[\hat\beta_\lambda] = W_\lambda X^\top X\beta = \beta - \lambda W_\lambda\beta$. So the **bias** is $-\lambda W_\lambda\beta$: always toward 0, larger for larger $\lambda$. Ridge is biased for every $\lambda > 0$.
- **Variance:** $\mathrm{Var}(\hat\beta_\lambda) = W_\lambda X^\top\,\sigma^2 I\,X W_\lambda = \sigma^2 W_\lambda X^\top X W_\lambda$. In SVD coordinates the variance along direction $v_j$ is $\sigma^2 d_j^2/(d_j^2+\lambda)^2$, compared with $\sigma^2/d_j^2$ for OLS. For a tiny $d_j$ (near-collinear direction) OLS variance explodes; ridge caps it at most $\sigma^2/(4\lambda)$.

**Mean squared error of the coefficients:** $\mathrm{MSE}(\lambda) = \|\text{bias}\|^2 + \mathrm{tr}\,\mathrm{Var}$. At $\lambda = 0$ the bias term has zero slope while the variance term falls steeply, so **there is always some $\lambda > 0$ with lower MSE than OLS** (Hoerl and Kennard's existence theorem). The simulation checks the formulas and shows the U-shape.
"""),
code(r"""
rng = np.random.default_rng(4)
Zs = Z[:, :10]                                          # two correlated blocks: vref (5 cols), iq (5 cols)
beta_s = np.r_[0.8, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0]
sigma_s = 1.0
lams = np.r_[0.0, np.logspace(-1, 3, 25)]
rows = []
for l_ in lams:
    W = np.linalg.inv(Zs.T @ Zs + l_ * np.eye(10))
    bias = -l_ * W @ beta_s
    var = sigma_s ** 2 * W @ Zs.T @ Zs @ W
    sims = np.array([W @ Zs.T @ (Zs @ beta_s + rng.normal(0, sigma_s, n)) for _ in range(300)])
    rows.append({"lambda": l_, "bias^2 (formula)": bias @ bias, "variance (formula)": np.trace(var),
                 "MSE (formula)": bias @ bias + np.trace(var), "MSE (simulated)": np.mean(np.sum((sims - beta_s) ** 2, 1))})
bv = pd.DataFrame(rows)
fig, ax = new_figure("Ridge: bias^2 rises, variance falls, MSE of the coefficients is U-shaped", "lambda", "squared error")
ax.plot(bv["lambda"][1:], bv["bias^2 (formula)"][1:], label="bias^2")
ax.plot(bv["lambda"][1:], bv["variance (formula)"][1:], label="variance")
ax.plot(bv["lambda"][1:], bv["MSE (formula)"][1:], lw=2.5, label="MSE = bias^2 + variance")
ax.plot(bv["lambda"][1:], bv["MSE (simulated)"][1:], "k.", label="MSE simulated (300 samples)")
ax.axhline(bv["MSE (formula)"][0], color="C3", ls="--", label="OLS (lambda = 0)")
ax.set(xscale="log", yscale="log")
ax.legend(fontsize=8)
plt.show()
best = bv.iloc[bv["MSE (formula)"].idxmin()]
print(f"OLS coefficient MSE {bv['MSE (formula)'][0]:.4f}; best lambda {best['lambda']:.2f} gives {best['MSE (formula)']:.4f}")
"""),
md(r"""
### 4.2 What the coefficients mean now

- A penalised coefficient is **not** "the effect of $x_j$ holding the others fixed". It is a *shrunken, shared* estimate: with correlated inputs ridge spreads the effect over the group, lasso often gives all of it to one member.
- Coefficients are in **standardised units** (change of $y$ per 1 sd of $x_j$) until you divide by $s_j$. Compare sizes only in standardised units.
- The **sign and rough size** of a ridge coefficient on a well-identified column are usually trustworthy; the exact value is biased by construction.

### 4.3 Degrees of freedom and model complexity

- Ridge: $\mathrm{df}(\lambda) = \sum_j d_j^2/(d_j^2+\lambda)$ (Part 2.2), a smooth knob between 0 and $p$.
- Lasso: a remarkable result (Zou, Hastie and Tibshirani, 2007) is that the number of non-zero coefficients is an unbiased estimate of its degrees of freedom. Use it in $C_p$/AIC-style formulas, e.g. $\mathrm{AIC} \approx n\log(\mathrm{RSS}/n) + 2\,\mathrm{df}$.

### 4.4 Why lasso has no ordinary standard errors or p-values

The m07 SE formula $s\sqrt{[(X^\top X)^{-1}]_{jj}}$ assumes the set of columns was fixed **before** looking at $y$. Lasso chooses the columns *using* $y$, so:
1. a coefficient that is exactly 0 has a sampling distribution with a spike at 0: no Gaussian, no $t$-test;
2. if you refit OLS on the selected columns and read its p-values, they are **too small** (the columns were selected because they looked strong in this sample; Part 7.3 shows the size of the error).

Honest options: (a) **sample splitting**: select on one half, run OLS inference on the other half; (b) **bootstrap the whole procedure** (including the CV choice of alpha) and report how often each column is selected (*stability selection*, Part 8); (c) dedicated post-selection inference methods (beyond this course).

### 4.5 Prediction error vs lambda: the reason we use cross-validation

Training error always rises with $\lambda$ (we deliberately fit worse); test error is U-shaped, as for the polynomial degree in m07 Part 4.10. The *flexibility* knob is now continuous.
"""),
code(r"""
Ztr, Zte, ytr, yte = train_test_split(Xraw, yraw, test_size=0.5, random_state=0)
grid_a = np.logspace(-3, 1, 40)
tr_e, te_e = [], []
for a_ in grid_a:
    m = make_pipeline(StandardScaler(), Lasso(alpha=a_, max_iter=50000)).fit(Ztr, ytr)
    tr_e.append(mean_squared_error(ytr, m.predict(Ztr)))
    te_e.append(mean_squared_error(yte, m.predict(Zte)))
fig, ax = new_figure("Lasso: train error rises with alpha, test error is U-shaped", "alpha (log)", "MSE (ppm^2)")
ax.plot(grid_a, tr_e, "o-", ms=3, label="train")
ax.plot(grid_a, te_e, "o-", ms=3, label="test")
ax.axhline(1.5 ** 2, color="k", ls=":", label="noise floor (sd 1.5 ppm)")
ax.set_xscale("log")
ax.legend()
plt.show()
print("best test alpha:", round(grid_a[int(np.argmin(te_e))], 4), "  OLS test MSE:",
      round(mean_squared_error(yte, LinearRegression().fit(Ztr, ytr).predict(Zte)), 3))
""")]

# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data: what penalised regression needs and how to prepare it

| Need | Why | What to do |
|---|---|---|
| **Standardised inputs** | the penalty $\sum\beta_j^2$ or $\sum|\beta_j|$ treats every coefficient alike, but a coefficient's size depends on the unit of its column | `StandardScaler` inside a `Pipeline` (5.1) |
| Unpenalised intercept | the zero of the y axis is arbitrary | `fit_intercept=True` (sklearn centres for you and never penalises the intercept) |
| Numeric inputs | $X\beta$ is arithmetic | one-hot encode categories (5.2) |
| No missing values | the solvers need every cell | impute inside the pipeline (median), add a missing flag if informative |
| Enough rows for CV | lambda is chosen by CV; each fold must contain enough dies | $n \gtrsim$ 50-100; with lots, use grouped folds (Part 8) |
| $p$ can exceed $n$ | the penalty makes the problem well posed | fine for ridge; lasso then selects at most $n$ columns |

### 5.1 Why scaling is mandatory (not optional, as it was for OLS)

For OLS, changing the unit of $x_j$ from mV to V multiplies its coefficient by 1000 and changes nothing else (m07 Part 5.1). For a penalised model, the same change makes the coefficient 1000 times larger, so the penalty on it becomes $10^6$ times (ridge) or 1000 times (lasso) heavier, and the column gets shrunk away. **The selection would depend on the units you happened to log in.** Below: the same data, lasso on raw units vs standardised.
"""),
code(r"""
raw_fit = Lasso(alpha=0.2, max_iter=100000).fit(Xraw, yraw)
std_fit = make_pipeline(StandardScaler(), Lasso(alpha=0.2, max_iter=100000)).fit(Xraw, yraw)
sel = pd.DataFrame({"sd of column": sd, "raw-unit lasso coef": raw_fit.coef_,
                    "standardised lasso coef": std_fit[-1].coef_}, index=ws_cols)
display(sel[(sel.iloc[:, 1:].abs() > 1e-8).any(axis=1)].round(4))
print("selected on raw units  :", [c for c, b in zip(ws_cols, raw_fit.coef_) if b != 0])
print("selected standardised  :", [c for c, b in zip(ws_cols, std_fit[-1].coef_) if b != 0])
print("truth                  :", truth_cols)
"""),
md(r"""
On raw units the lasso favours the columns with a **large spread in their own unit** (vos in uV, sd about 50; fosc in kHz, sd about 8): they need only a tiny coefficient, so they are nearly free under the penalty, and it keeps all five vos readings and three fosc readings. Columns with a small spread (ileak, sd 0.3 nA) would need large coefficients and are punished hardest. Standardising puts every column on the same footing, and the selection moves much closer to the three true drivers.

### 5.2 Categorical columns and the intercept
- One-hot encode with `drop="first"` (or keep all levels: with a penalty the dummy trap is no longer singular, and keeping all levels makes the result independent of which level is the reference).
- Whether to standardise 0/1 dummies is a judgement call: standardising lets rare levels be penalised less per unit of effect. State the choice. Here we keep `lot` out of the WS selection problem and use it for the honest split (Part 8).

### 5.3 Leakage: the scaler must live inside the cross-validation
If you standardise with the mean and sd of *all* rows and then cross-validate, the validation folds have influenced the scaling. With penalised models this also leaks into which alpha looks best. Put the scaler in a `Pipeline` so `cross_val_score` / `LassoCV` refit it on each training fold. The effect is usually small for scaling and large for anything that uses $y$ (feature screening on all rows before CV is the classic big leak, Part 7.4).
"""),
code(r"""
cv5 = KFold(5, shuffle=True, random_state=0)
inside = -cross_val_score(make_pipeline(StandardScaler(), Ridge(alpha=10.0)), Xraw, yraw, cv=cv5, scoring="neg_mean_squared_error").mean()
outside = -cross_val_score(Ridge(alpha=10.0), StandardScaler().fit_transform(Xraw), yraw, cv=cv5, scoring="neg_mean_squared_error").mean()
print(f"CV MSE with the scaler inside the pipeline {inside:.4f}, scaler fitted on all rows {outside:.4f} (small difference, wrong habit)")
""")]

# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library versions: scikit-learn

**Watch the names.** sklearn calls the penalty strength `alpha` everywhere (our $\lambda$), and the objectives are scaled differently:

| Class | Objective minimised | Link to our formulas |
|---|---|---|
| `Ridge(alpha)` | $\|y - X\beta\|^2 + \alpha\|\beta\|^2$ | $\lambda = $ `alpha` |
| `Lasso(alpha)` | $\frac{1}{2n}\|y - X\beta\|^2 + \alpha\|\beta\|_1$ | Part 2.5 |
| `ElasticNet(alpha, l1_ratio)` | $\frac{1}{2n}\|y - X\beta\|^2 + \alpha\rho\|\beta\|_1 + \frac{\alpha(1-\rho)}{2}\|\beta\|^2$ | Part 2.6; `l1_ratio=0` = `Ridge(alpha = n*alpha)` |

Consequence: a "good" `alpha` for `Ridge` is typically hundreds of times larger than for `Lasso` on the same data. Never copy an alpha between the two.

### 6.1 `Ridge` and `RidgeCV`

| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `alpha` | penalty strength $\lambda$ | choose by CV (`RidgeCV`) over `np.logspace(-3, 4, 50)` | there is no universal value; it depends on $n$, noise and collinearity |
| `fit_intercept` | add an unpenalised intercept (sklearn centres $X$ and $y$) | `True` | the intercept must never be shrunk |
| `solver` | linear-algebra route | `"auto"` | picks Cholesky / SVD / sparse solvers sensibly; `"svd"` is the most robust for tiny problems |
| `positive` | force coefficients $\ge 0$ | `False` | only with a physical reason |
| `max_iter`, `tol` | for the iterative solvers only | defaults | the direct solvers ignore them |
| `copy_X`, `random_state` | copy the input; seed for the `"sag"` solvers | defaults | |
| `RidgeCV(alphas=...)` | grid of candidate alphas | `np.logspace(-3, 4, 50)` | covers "almost OLS" to "almost constant" |
| `RidgeCV(cv=None)` | `None` = exact, very fast leave-one-out (generalised CV) from one SVD | `None` for random-like rows; `GroupKFold` by lot if dies cluster by lot | efficient LOO uses the hat-matrix trick $e_i/(1-h_{ii})$ (m07 Part 2.4) |
| `RidgeCV(scoring=None)` | criterion | `None` (= squared error) | matches the objective |
| `RidgeCV(store_cv_results=True)` | keep the LOO errors for every alpha | `True` when you want to plot the CV curve | |

Fitted: `coef_`, `intercept_`, `alpha_` (chosen alpha), `best_score_`, `cv_results_`.
"""),
code(r"""
r_alphas = np.logspace(-3, 4, 50)
rcv = make_pipeline(StandardScaler(), RidgeCV(alphas=r_alphas, store_cv_results=True)).fit(Xraw, yraw)
loo_sk = rcv[-1].cv_results_.mean(axis=0)
# exact leave-one-out by hand: e_i / (1 - h_ii) with an unpenalised intercept column
Z1 = np.column_stack([np.ones(n), Z])
loo_hand = []
for a_ in r_alphas:
    P = np.diag(np.r_[0.0, np.full(p, a_)])
    H = Z1 @ np.linalg.solve(Z1.T @ Z1 + P, Z1.T)
    e_loo = (yraw - H @ yraw) / (1 - np.diag(H))
    loo_hand.append(np.mean(e_loo ** 2))
loo_hand = np.array(loo_hand)
print("RidgeCV LOO curve == hand LOO formula:", np.allclose(loo_sk, loo_hand, rtol=1e-6))
print("chosen alpha_:", round(rcv[-1].alpha_, 4), " by hand:", round(r_alphas[np.argmin(loo_hand)], 4))
"""),
md(r"""
### 6.2 `Lasso` / `ElasticNet` and their CV versions

| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `alpha` | penalty strength | choose by `LassoCV` / `ElasticNetCV` | |
| `l1_ratio` (EN) | mix: 1 = lasso, 0 = ridge | CV over `[0.1, 0.5, 0.7, 0.9, 0.95, 0.99, 1]` | most of the interesting range is near 1; values near 0 behave like ridge and need a different alpha grid |
| `fit_intercept` | unpenalised intercept | `True` | |
| `max_iter` | maximum coordinate-descent sweeps | `10_000` (default 1000 is often too small on correlated data) | a `ConvergenceWarning` means the answer is not the minimum yet; raise it rather than ignore the warning |
| `tol` | stop when the duality gap is below `tol` times the scale of $y$ | `1e-4` default; `1e-8` when comparing to a hand-written solver | smaller = more accurate, slower |
| `selection` | sweep order: `"cyclic"` (0,1,2,...) or `"random"` | `"cyclic"` | deterministic; `"random"` (with `random_state`) can be faster when $p$ is large |
| `warm_start` | start from the previous `coef_` | `False` (the CV classes already warm-start along the path) | |
| `positive` | non-negative coefficients | `False` | |
| `precompute` | reuse the Gram matrix $X^\top X$ | `"auto"` / `False` | speed only |
| `LassoCV(alphas=100)` | an integer = number of alphas on a log grid from $\alpha_{\max}$ down to `eps`$\cdot\alpha_{\max}$; or an explicit array | `100` | the grid starts exactly where everything is 0 (Part 2.5) |
| `LassoCV(eps=1e-3)` | ratio of smallest to largest alpha | `1e-3` | goes close enough to OLS |
| `LassoCV(cv=...)` | folds | `KFold(5, shuffle=True, random_state=0)`, or `GroupKFold` by lot | an integer `cv=5` does **not** shuffle; if the rows are sorted (by lot, by time) that matters |
| `n_jobs` | parallel folds | `None` or `-1` | speed only |

Fitted (CV classes): `alpha_`, `l1_ratio_` (EN), `alphas_`, `mse_path_` (shape alphas x folds), `coef_`, `intercept_`, `n_iter_`, `dual_gap_`.

**The 1-SE rule.** The CV curve is itself noisy. Instead of the alpha with the smallest mean CV error, take the **largest** alpha whose mean error is within one standard error of that minimum: a simpler model that is statistically indistinguishable from the best. sklearn does not do this for you; it is three lines.
"""),
code(r"""
lcv = make_pipeline(StandardScaler(), LassoCV(alphas=100, eps=1e-3, cv=KFold(5, shuffle=True, random_state=0),
                                              max_iter=50000)).fit(Xraw, yraw)
L = lcv[-1]
cv_mean = L.mse_path_.mean(axis=1)
cv_se = L.mse_path_.std(axis=1, ddof=1) / np.sqrt(L.mse_path_.shape[1])
i_min = int(np.argmin(cv_mean))
alpha_1se = L.alphas_[np.where(cv_mean <= cv_mean[i_min] + cv_se[i_min])[0].min()]   # alphas_ are decreasing
print(f"alpha_max from the data {np.max(np.abs(Z.T @ yc)) / n:.4f} == first grid value {L.alphas_[0]:.4f}")
print(f"alpha at CV minimum {L.alpha_:.4f} ({np.sum(L.coef_ != 0)} non-zero)   1-SE alpha {alpha_1se:.4f}", end="")
m1se = make_pipeline(StandardScaler(), Lasso(alpha=alpha_1se, max_iter=50000)).fit(Xraw, yraw)
print(f" ({np.sum(m1se[-1].coef_ != 0)} non-zero)")
fig, ax = new_figure("LassoCV: 5-fold CV error vs alpha", "alpha (log)", "CV MSE (ppm^2)")
ax.plot(L.alphas_, L.mse_path_, color="grey", lw=0.6, alpha=0.6)
ax.errorbar(L.alphas_, cv_mean, yerr=cv_se, color="C0", lw=2, capsize=2, label="mean +/- 1 SE over folds")
ax.axvline(L.alpha_, color="C3", ls="--", label="minimum")
ax.axvline(alpha_1se, color="C2", ls="--", label="1-SE rule")
ax.set(xscale="log", ylim=(0, cv_mean.max() * 1.1))
ax.legend()
plt.show()
print("selected at the 1-SE alpha:", [c for c, b in zip(ws_cols, m1se[-1].coef_) if b != 0])
"""),
code(r"""
ecv = make_pipeline(StandardScaler(), ElasticNetCV(l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.95, 0.99, 1.0], alphas=100,
                                                   cv=KFold(5, shuffle=True, random_state=0), max_iter=50000)).fit(Xraw, yraw)
E = ecv[-1]
print(f"ElasticNetCV chose l1_ratio = {E.l1_ratio_}, alpha = {E.alpha_:.4f}, non-zero = {np.sum(E.coef_ != 0)}")
print("best CV MSE per l1_ratio:", dict(zip(E.l1_ratio, E.mse_path_.mean(axis=2).min(axis=1).round(3))))
""")]

# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes, each with a check you can run

| Failure | Symptom | Check |
|---|---|---|
| Unscaled inputs | selection follows the units, not the physics | compare the selection with and without `StandardScaler` (Part 5.1) |
| Correlated group, arbitrary pick | lasso keeps `vref_c1` on one sample and `vref_c4` on the next | bootstrap selection frequencies; compare with elastic net (7.2) |
| Inference after selection | OLS p-values on lasso-selected columns look very significant even for noise | null simulation (7.3); use sample splitting |
| Screening leak | "select the top-k correlated columns on all rows, then cross-validate" gives fantastic CV scores | put every $y$-dependent step inside the CV loop (7.4) |
| Alpha from the test set | test score is optimistic | choose alpha by CV on training data only; touch the test set once |
| Not converged | `ConvergenceWarning`, coefficients change with `max_iter` | raise `max_iter`, check `dual_gap_`, standardise |
| Penalised dummies / intercept | intercept depends on the y origin | `fit_intercept=True`; decide and state how dummies are scaled |

### 7.2 Correlated groups: lasso picks one member, more or less at random
"""),
code(r"""
rng = np.random.default_rng(7)
freq_l, freq_e = np.zeros(p), np.zeros(p)
n_boot = 60
for _ in range(n_boot):
    i = rng.integers(0, n, n)
    zl = make_pipeline(StandardScaler(), Lasso(alpha=0.15, max_iter=50000)).fit(Xraw[i], yraw[i])[-1].coef_
    ze = make_pipeline(StandardScaler(), ElasticNet(alpha=0.15, l1_ratio=0.3, max_iter=50000)).fit(Xraw[i], yraw[i])[-1].coef_
    freq_l += zl != 0
    freq_e += ze != 0
stab = pd.DataFrame({"lasso selected (%)": 100 * freq_l / n_boot, "elastic net 0.3 (%)": 100 * freq_e / n_boot}, index=ws_cols)
display(stab.loc[[c for c in ws_cols if c.startswith(("vref", "vos", "fosc"))]].round(0))
"""),
md(r"""
Read the vref block: the truth uses `vref_mv_c1`, but the five vref readings are nearly interchangeable (r about 0.92), so lasso hands the effect to whichever member looks best in that bootstrap sample. Elastic net keeps the whole block in more often (the grouping effect). **Engineering reading:** a lasso selection tells you *which block* matters much more reliably than *which test condition* inside the block. Report the block, and check the frequencies before claiming "condition c1 is the one".

### 7.3 Inference after selection: p-values that lie
Pure noise target, 50 noise columns, 100 dies. Select with LassoCV, then refit OLS on the selected columns and count how often a p-value is below 0.05.
"""),
code(r"""
rng = np.random.default_rng(8)
naive_hits, split_hits, n_sel_tot, n_split_tot = 0, 0, 0, 0
for rep in range(40):
    Xn = rng.normal(size=(100, 50))
    yn = rng.normal(size=100)                               # y is unrelated to every column
    sel_n = np.flatnonzero(LassoCV(cv=KFold(5, shuffle=True, random_state=rep), max_iter=20000).fit(Xn, yn).coef_)
    if sel_n.size:
        pv = sm.OLS(yn, sm.add_constant(Xn[:, sel_n])).fit().pvalues[1:]
        naive_hits += np.sum(pv < 0.05)
        n_sel_tot += sel_n.size
    sel_a = np.flatnonzero(LassoCV(cv=KFold(5, shuffle=True, random_state=rep), max_iter=20000).fit(Xn[:50], yn[:50]).coef_)
    if sel_a.size:                                          # sample splitting: select on half A, test on half B
        pv_b = sm.OLS(yn[50:], sm.add_constant(Xn[50:, sel_a])).fit().pvalues[1:]
        split_hits += np.sum(pv_b < 0.05)
        n_split_tot += sel_a.size
print(f"naive: {n_sel_tot} noise columns selected, {100 * naive_hits / max(n_sel_tot, 1):.0f} % have p < 0.05 (should be 5 %)")
print(f"sample splitting: {n_split_tot} selected, {100 * split_hits / max(n_split_tot, 1):.0f} % have p < 0.05")
"""),
md(r"""
### 7.4 The screening leak
"Keep the 5 columns most correlated with $y$, then cross-validate a model on them" uses $y$ from the validation folds to choose the columns. On pure noise it reports a positive $R^2$.
"""),
code(r"""
rng = np.random.default_rng(9)
Xs_ = rng.normal(size=(60, 500))
ys_ = rng.normal(size=60)                                   # pure noise again
top5 = np.argsort(-np.abs(np.corrcoef(Xs_.T, ys_)[-1, :-1]))[:5]
leaky = cross_val_score(LinearRegression(), Xs_[:, top5], ys_, cv=KFold(5, shuffle=True, random_state=0), scoring="r2").mean()
honest = cross_val_score(LassoCV(cv=5, max_iter=20000), Xs_, ys_, cv=KFold(5, shuffle=True, random_state=0), scoring="r2").mean()
print(f"screen-then-CV R2 = {leaky:.3f} (looks useful, is a leak);  honest nested CV R2 = {honest:.3f} (about 0 or below)")
""")]

# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to test data: which wafer-sort parameters predict the final-test gain error?

**Engineering question.** 30 WS parameters are logged per die. Which few of them predict the FT gain error well enough to (a) explain the FT spread to the design team, and (b) maybe screen at WS? Honest protocol:
1. train on lots A and B only, test once on lot C (a lot the model never saw);
2. choose alpha by 5-fold CV **inside** the training lots, with the scaler inside the pipeline;
3. compare OLS, ridge, lasso and elastic net on lot C;
4. bootstrap the whole lasso procedure to see how stable the selection is, and report it per **block**.
"""),
code(r"""
tr_m, te_m = df["lot"] != "C", df["lot"] == "C"
Xa, ya, Xc_, yc_ = Xraw[tr_m.to_numpy()], yraw[tr_m.to_numpy()], Xraw[te_m.to_numpy()], yraw[te_m.to_numpy()]
cvk = KFold(5, shuffle=True, random_state=0)
models = {
    "OLS": make_pipeline(StandardScaler(), LinearRegression()),
    "RidgeCV": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 50))),
    "LassoCV": make_pipeline(StandardScaler(), LassoCV(alphas=100, cv=cvk, max_iter=50000)),
    "ElasticNetCV": make_pipeline(StandardScaler(), ElasticNetCV(l1_ratio=[0.3, 0.5, 0.7, 0.9, 1.0], alphas=100, cv=cvk, max_iter=50000)),
}
Lt = models["LassoCV"].fit(Xa, ya)[-1]
m_cv, s_cv = Lt.mse_path_.mean(1), Lt.mse_path_.std(1, ddof=1) / np.sqrt(Lt.mse_path_.shape[1])
alpha_1se_tr = Lt.alphas_[np.where(m_cv <= m_cv.min() + s_cv[np.argmin(m_cv)])[0].min()]
models["Lasso 1-SE"] = make_pipeline(StandardScaler(), Lasso(alpha=alpha_1se_tr, max_iter=50000))
rows = []
for name, m in models.items():
    m.fit(Xa, ya)
    coef = m[-1].coef_
    chosen = [c for c, b in zip(ws_cols, coef) if abs(b) > 1e-10]
    rows.append({"model": name, "lot C RMSE (ppm)": np.sqrt(mean_squared_error(yc_, m.predict(Xc_))),
                 "train RMSE": np.sqrt(mean_squared_error(ya, m.predict(Xa))), "non-zero": len(chosen),
                 "true columns kept": sum(c in chosen for c in truth_cols)})
display(pd.DataFrame(rows).set_index("model").round(3))
print("LassoCV kept   :", [c for c, b in zip(ws_cols, models["LassoCV"][-1].coef_) if b != 0])
print(f"Lasso 1-SE kept (alpha = {alpha_1se_tr:.4f}):", [c for c, b in zip(ws_cols, models["Lasso 1-SE"][-1].coef_) if b != 0])
print("noise sd of the generator: 1.5 ppm (the best possible RMSE)")
"""),
code(r"""
rng = np.random.default_rng(10)
blocks = sorted({c.rsplit("_c", 1)[0] for c in ws_cols})
col_freq, block_freq = np.zeros(p), {b: 0 for b in blocks}
n_boot = 100
for _ in range(n_boot):                                # bootstrap the 1-SE lasso chosen above
    i = rng.integers(0, len(ya), len(ya))
    cf = make_pipeline(StandardScaler(), Lasso(alpha=alpha_1se_tr, max_iter=50000)).fit(Xa[i], ya[i])[-1].coef_
    col_freq += cf != 0
    for b in blocks:
        block_freq[b] += any(cf[j] != 0 for j, c in enumerate(ws_cols) if c.startswith(b + "_c"))
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
axes[0].bar(range(p), 100 * col_freq / n_boot, color=["C1" if c in truth_cols else "C0" for c in ws_cols])
axes[0].set_xticks(range(p), ws_cols, rotation=90, fontsize=7)
axes[0].set(ylabel="% of bootstraps selected", title="per column (orange = true driver)")
axes[1].bar(blocks, [100 * block_freq[b] / n_boot for b in blocks])
axes[1].set(ylabel="% of bootstraps with any member selected", title="per block (circuit)")
plt.tight_layout()
plt.show()
display(pd.Series({b: 100 * block_freq[b] / n_boot for b in blocks}, name="block selected (%)").round(0))
"""),
md(r"""
**How to read it.**
- On the unseen lot all penalised models beat OLS; the sparse ones do it with a handful of columns instead of 30, and their lot-C RMSE is close to the 1.5 ppm noise floor.
- The CV-minimum lasso keeps about a dozen columns, including members of the noise blocks: the CV-optimal alpha errs on the side of keeping too much. The 1-SE alpha trims it to a few columns at almost the same lot-C error.
- In the bootstrap of the 1-SE lasso, the **blocks** vref, vos and fosc are selected (almost) every time, while the iq and rdson noise blocks appear only occasionally: that is the robust finding. The ileak block is a warning sign: it is pure noise in the generator, yet one of its readings slips in in most bootstraps. A block that is selected often but with a small coefficient is a *candidate* to confirm on another lot, not a finding. Which *condition* inside a block is selected is less stable still (Part 7.2).
- For a WS screen you would next convert the predicted FT value into a pass/fail probability and count overkill and escapes per lot (m07 Part 8.2 and m09).

**What this result does and does not support.** It supports "the FT gain error is mostly explained by the vref, vos and fosc blocks, and a 3-10 column linear model predicts it on a new lot to near the noise floor". It does **not** support p-values or confidence intervals for the selected coefficients (selection used the same data, Part 7.3), nor a causal claim about any single test condition inside a correlated block (Part 7.2), nor that the model will hold for a lot with a process shift outside the training range.

### Summary
- Ridge: $\hat\beta = (X^\top X + \lambda I)^{-1}X^\top y$; shrinks along small singular directions by $d_j^2/(d_j^2+\lambda)$; never exactly zero; Gaussian-prior MAP.
- Lasso: soft-thresholding inside coordinate descent; exact zeros from the L1 corner; Laplace-prior MAP; arbitrary within correlated groups.
- Elastic net: both penalties; sparse and grouped.
- Always standardise inside a pipeline, choose alpha by CV (consider the 1-SE rule), and never read OLS p-values after selection.

Now open `assignment.ipynb`.
""")]

# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = r"""
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, RidgeCV, Lasso, LassoCV, ElasticNet
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error
from sklearn.exceptions import ConvergenceWarning
from dslearn.data import ws_ft_wide
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m08_ridge_lasso_elastic_net")
warnings.filterwarnings("ignore", category=ConvergenceWarning)
df = ws_ft_wide(n=200, seed=3)
ws_cols = [c for c in df.columns if c not in ("lot", "ft_gain_err_ppm")]
Xraw = df[ws_cols].to_numpy()
yraw = df["ft_gain_err_ppm"].to_numpy()
print(df.shape, ws_cols[:6])
"""

TASKS = [
    (r"""**Task 1 (ridge from scratch).** Write `ridge_fit(X, y, lam)` that returns $\hat\beta = (X^\top X + \lambda I)^{-1}X^\top y$ (Part 2.1). No intercept: `X` and `y` are assumed already centred. Use `np.linalg.solve`, not `inv`.""",
     "def ridge_fit(X, y, lam):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def ridge_fit(X, y, lam):\n    X = np.asarray(X, dtype=float)\n    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ np.asarray(y, dtype=float))",
     r"""_rng = np.random.default_rng(0)
_A = _rng.normal(size=(40, 5))
_b = _A @ np.array([1.0, -1.0, 0.5, 0.0, 2.0]) + _rng.normal(0, 0.3, 40)
check_function("T1 ridge_fit", ridge_fit, [
    ((_A, _b, 0.0), np.linalg.lstsq(_A, _b, rcond=None)[0]),
    ((_A, _b, 7.5), Ridge(alpha=7.5, fit_intercept=False).fit(_A, _b).coef_),
    ((np.column_stack([_A[:, 0], _A[:, 0]]), _b, 1.0), Ridge(alpha=1.0, fit_intercept=False).fit(np.column_stack([_A[:, 0], _A[:, 0]]), _b).coef_),
])"""),
    (r"""**Task 2 (standardise).** Compute the column means `mu`, the standard deviations `sd` (**ddof = 0**, like `StandardScaler`), the standardised matrix `Z` and the centred target `yc` = `yraw - yraw.mean()`.""",
     "mu = None          # YOUR CODE HERE\nsd = None\nZ = None\nyc = None",
     "mu = Xraw.mean(axis=0)\nsd = Xraw.std(axis=0)\nZ = (Xraw - mu) / sd\nyc = yraw - yraw.mean()",
     r"""_sc = StandardScaler().fit(Xraw)
check_array("T2 mu", mu, _sc.mean_)
check_array("T2 sd", sd, _sc.scale_)
check_array("T2 Z", Z, _sc.transform(Xraw))
check_array("T2 yc", yc, yraw - yraw.mean())"""),
    (r"""**Task 3 (SVD shrinkage).** For $\lambda = 50$ compute the singular values `d` of `Z` (descending), the shrinkage factors `shrink` $= d_j^2/(d_j^2+\lambda)$ and the effective degrees of freedom `df_eff` $= \sum_j$ `shrink` (Part 2.2).""",
     "d = None           # YOUR CODE HERE\nshrink = None\ndf_eff = None",
     "d = np.linalg.svd(Z, compute_uv=False)\nshrink = d ** 2 / (d ** 2 + 50.0)\ndf_eff = shrink.sum()",
     r"""_Zc = StandardScaler().fit_transform(Xraw)
_H = _Zc @ np.linalg.solve(_Zc.T @ _Zc + 50.0 * np.eye(_Zc.shape[1]), _Zc.T)
_d = np.linalg.svd(_Zc, compute_uv=False)
check_array("T3 shrink", shrink, _d ** 2 / (_d ** 2 + 50.0))
check("T3 df_eff", df_eff, np.trace(_H))"""),
    (r"""**Task 4 (soft-thresholding).** Write `soft_threshold(z, g)` $= \mathrm{sign}(z)\max(|z| - g, 0)$ (Part 2.4). It must work element-wise on arrays.""",
     "def soft_threshold(z, g):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def soft_threshold(z, g):\n    return np.sign(z) * np.maximum(np.abs(z) - g, 0.0)",
     r"""check_function("T4 soft_threshold", soft_threshold, [
    ((2.5, 1.0), 1.5), ((-2.5, 1.0), -1.5), ((0.4, 1.0), 0.0), ((-1.0, 1.0), 0.0), ((3.0, 0.0), 3.0),
    ((np.array([-3.0, -0.5, 0.0, 0.5, 3.0]), 1.0), np.array([-2.0, 0.0, 0.0, 0.0, 2.0])),
])"""),
    (r"""**Task 5 (lasso by coordinate descent).** Write `lasso_cd(X, y, alpha, n_iter=5000, tol=1e-12)` minimising $\frac{1}{2n}\|y - X\beta\|^2 + \alpha\|\beta\|_1$ (sklearn's scaling, Part 2.5). Return only `beta`. Update: $\beta_j \leftarrow S(\frac1n x_j^\top r^{(j)}, \alpha)/(\frac1n x_j^\top x_j)$; stop when the largest change in a sweep is below `tol`.""",
     "def lasso_cd(X, y, alpha, n_iter=5000, tol=1e-12):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def lasso_cd(X, y, alpha, n_iter=5000, tol=1e-12):\n    return enet_cd_core(X, y, alpha, 1.0, n_iter, tol)\n\n\ndef enet_cd_core(X, y, alpha, l1_ratio, n_iter=5000, tol=1e-12):\n    X = np.asarray(X, dtype=float)\n    n_obs, n_feat = X.shape\n    beta = np.zeros(n_feat)\n    r = np.asarray(y, dtype=float).copy()\n    a = (X ** 2).sum(0) / n_obs\n    for _ in range(n_iter):\n        max_step = 0.0\n        for j in range(n_feat):\n            rho = X[:, j] @ r / n_obs + a[j] * beta[j]\n            new = soft_threshold(rho, alpha * l1_ratio) / (a[j] + alpha * (1 - l1_ratio))\n            step = new - beta[j]\n            if step != 0.0:\n                r -= X[:, j] * step\n                beta[j] = new\n                max_step = max(max_step, abs(step))\n        if max_step < tol:\n            break\n    return beta",
     r"""_Zc = StandardScaler().fit_transform(Xraw)
_yc = yraw - yraw.mean()
for _a in (0.05, 0.3):
    _ref = Lasso(alpha=_a, fit_intercept=False, tol=1e-14, max_iter=200000).fit(_Zc, _yc).coef_
    check_array(f"T5 lasso_cd alpha={_a}", lasso_cd(_Zc, _yc, _a), _ref, tol=1e-6)"""),
    (r"""**Task 6 (elastic net by coordinate descent).** Write `enet_cd(X, y, alpha, l1_ratio)` minimising $\frac{1}{2n}\|y - X\beta\|^2 + \alpha\rho\|\beta\|_1 + \frac{\alpha(1-\rho)}{2}\|\beta\|^2$ (Part 2.6). Only the threshold and the denominator change compared with Task 5.""",
     "def enet_cd(X, y, alpha, l1_ratio, n_iter=5000, tol=1e-12):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def enet_cd(X, y, alpha, l1_ratio, n_iter=5000, tol=1e-12):\n    return enet_cd_core(X, y, alpha, l1_ratio, n_iter, tol)",
     r"""_Zc = StandardScaler().fit_transform(Xraw)
_yc = yraw - yraw.mean()
_ref = ElasticNet(alpha=0.2, l1_ratio=0.4, fit_intercept=False, tol=1e-14, max_iter=200000).fit(_Zc, _yc).coef_
check_array("T6 enet_cd", enet_cd(_Zc, _yc, 0.2, 0.4), _ref, tol=1e-6)
check_array("T6 enet_cd l1_ratio=0 is ridge", enet_cd(_Zc, _yc, 0.2, 0.0),
            Ridge(alpha=0.2 * len(_yc), fit_intercept=False).fit(_Zc, _yc).coef_, tol=1e-6)"""),
    (r"""**Task 7 (where the lasso path starts).** Compute `alpha_max` $= \max_j |z_j^\top y_c|/n$, the smallest alpha at which every lasso coefficient is 0 (Part 2.5), and `n_nonzero_half` = the number of non-zero coefficients of `lasso_cd(Z, yc, alpha_max / 2)`.""",
     "alpha_max = None   # YOUR CODE HERE\nn_nonzero_half = None",
     "alpha_max = np.max(np.abs(Z.T @ yc)) / len(yc)\nn_nonzero_half = int(np.sum(lasso_cd(Z, yc, alpha_max / 2) != 0))",
     r"""_Zc = StandardScaler().fit_transform(Xraw)
_yc = yraw - yraw.mean()
_am = np.max(np.abs(_Zc.T @ _yc)) / len(_yc)
check("T7 alpha_max", alpha_max, _am)
check("T7 all zero at alpha_max", bool(np.all(Lasso(alpha=_am * 1.0001, fit_intercept=False).fit(_Zc, _yc).coef_ == 0)), True)
check("T7 n_nonzero_half", n_nonzero_half, int(np.sum(Lasso(alpha=_am / 2, fit_intercept=False, tol=1e-12, max_iter=100000).fit(_Zc, _yc).coef_ != 0)))"""),
    (r"""**Task 8 (choose the ridge lambda by cross-validation).** For each alpha in `grid = [0.1, 1, 10, 100, 1000]` compute the 5-fold CV mean squared error of `make_pipeline(StandardScaler(), Ridge(alpha))` on `(Xraw, yraw)` with folds `KFold(5, shuffle=True, random_state=0)`. Store the array `cv_mse` (same order as `grid`) and `best_alpha`. (`cross_val_score` with `scoring="neg_mean_squared_error"` returns minus the MSE.)""",
     "grid = [0.1, 1, 10, 100, 1000]\ncv_mse = None      # YOUR CODE HERE\nbest_alpha = None",
     "grid = [0.1, 1, 10, 100, 1000]\n_kf = KFold(5, shuffle=True, random_state=0)\ncv_mse = np.array([-cross_val_score(make_pipeline(StandardScaler(), Ridge(alpha=a)), Xraw, yraw, cv=_kf,\n                                    scoring='neg_mean_squared_error').mean() for a in grid])\nbest_alpha = grid[int(np.argmin(cv_mse))]",
     r"""_kf = KFold(5, shuffle=True, random_state=0)
_ref = []
for _a in [0.1, 1, 10, 100, 1000]:
    _e = []
    for _tr, _te in _kf.split(Xraw):
        _m = make_pipeline(StandardScaler(), Ridge(alpha=_a)).fit(Xraw[_tr], yraw[_tr])
        _e.append(np.mean((yraw[_te] - _m.predict(Xraw[_te])) ** 2))
    _ref.append(np.mean(_e))
check_array("T8 cv_mse", cv_mse, np.array(_ref), tol=1e-6)
check("T8 best_alpha", best_alpha, [0.1, 1, 10, 100, 1000][int(np.argmin(_ref))])"""),
    (r"""**Task 9 (lasso selection with LassoCV).** Fit `make_pipeline(StandardScaler(), LassoCV(alphas=100, cv=KFold(5, shuffle=True, random_state=0), max_iter=50000))` on `(Xraw, yraw)`. Store `alpha_cv` (the chosen alpha), `selected` = the list of column names with a non-zero coefficient (in the order of `ws_cols`) and `n_selected`.""",
     "alpha_cv = None    # YOUR CODE HERE\nselected = None\nn_selected = None",
     "_lcv = make_pipeline(StandardScaler(), LassoCV(alphas=100, cv=KFold(5, shuffle=True, random_state=0), max_iter=50000)).fit(Xraw, yraw)\nalpha_cv = _lcv[-1].alpha_\nselected = [c for c, b in zip(ws_cols, _lcv[-1].coef_) if b != 0]\nn_selected = len(selected)",
     r"""_ref = make_pipeline(StandardScaler(), LassoCV(alphas=100, cv=KFold(5, shuffle=True, random_state=0), max_iter=50000)).fit(Xraw, yraw)[-1]
_sel = [c for c, b in zip(ws_cols, _ref.coef_) if b != 0]
check("T9 alpha_cv", alpha_cv, _ref.alpha_, tol=1e-6)
check("T9 n_selected", n_selected, len(_sel))
check_array("T9 selected", np.array(selected), np.array(_sel))
check("T9 vref_mv_c1 selected", "vref_mv_c1" in selected, True)"""),
    (r"""**Task 10 (Bayesian view).** Suppose the FT noise sd is $\sigma = 1.5$ ppm and your prior belief is $\beta_j \sim \mathcal N(0, \tau^2)$ with $\tau = 0.5$ ppm per sd of each WS column. Compute the ridge penalty that gives the MAP estimate, `lam_map` $= \sigma^2/\tau^2$, and `beta_map` = the MAP coefficients on `(Z, yc)` (Part 2.7).""",
     "lam_map = None     # YOUR CODE HERE\nbeta_map = None",
     "lam_map = 1.5 ** 2 / 0.5 ** 2\nbeta_map = ridge_fit(Z, yc, lam_map)",
     r"""from scipy import optimize as _opt
_Zc = StandardScaler().fit_transform(Xraw)
_yc = yraw - yraw.mean()
_f = lambda b: np.sum((_yc - _Zc @ b) ** 2) / (2 * 1.5 ** 2) + np.sum(b ** 2) / (2 * 0.5 ** 2)
_g = lambda b: -_Zc.T @ (_yc - _Zc @ b) / 1.5 ** 2 + b / 0.5 ** 2
_map = _opt.minimize(_f, np.zeros(_Zc.shape[1]), jac=_g, method="BFGS", options={"gtol": 1e-10}).x
check("T10 lam_map", lam_map, 9.0)
check_array("T10 beta_map", beta_map, _map, tol=1e-5)"""),
    (r"""**Task 11 (new-lot test).** Train on lots A and B only and test on lot C. Fit `make_pipeline(StandardScaler(), LinearRegression())` and `make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 50)))` on the training lots and store the lot-C RMSEs `rmse_ols_c` and `rmse_ridge_c`.""",
     "rmse_ols_c = None  # YOUR CODE HERE\nrmse_ridge_c = None",
     "_tr = (df['lot'] != 'C').to_numpy()\n_te = ~_tr\n_ols = make_pipeline(StandardScaler(), LinearRegression()).fit(Xraw[_tr], yraw[_tr])\n_rcv = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 50))).fit(Xraw[_tr], yraw[_tr])\nrmse_ols_c = np.sqrt(mean_squared_error(yraw[_te], _ols.predict(Xraw[_te])))\nrmse_ridge_c = np.sqrt(mean_squared_error(yraw[_te], _rcv.predict(Xraw[_te])))",
     r"""_tr = (df["lot"] != "C").to_numpy()
_o = LinearRegression().fit(Xraw[_tr], yraw[_tr])
_s = StandardScaler().fit(Xraw[_tr])
_r = RidgeCV(alphas=np.logspace(-3, 4, 50)).fit(_s.transform(Xraw[_tr]), yraw[_tr])
check("T11 rmse_ols_c", rmse_ols_c, np.sqrt(np.mean((yraw[~_tr] - _o.predict(Xraw[~_tr])) ** 2)), tol=1e-6)
check("T11 rmse_ridge_c", rmse_ridge_c, np.sqrt(np.mean((yraw[~_tr] - _r.predict(_s.transform(Xraw[~_tr]))) ** 2)), tol=1e-6)
check("T11 ridge beats OLS on the new lot", bool(rmse_ridge_c < rmse_ols_c), True)"""),
    (r"""**Task 12 (interpretation).** Answer with `True` / `False`:
- `must_scale`: must the WS columns be standardised before a lasso, even though OLS predictions do not depend on units?
- `ridge_gives_exact_zeros`: can ridge with a finite $\lambda$ set a coefficient exactly to 0 (generically)?
- `condition_inside_block_reliable`: is the lasso's choice of *which test condition* inside a block of r = 0.92 readings a reliable finding?
- `naive_pvalues_valid`: are OLS p-values computed on the lasso-selected columns, using the same dies, valid?""",
     "must_scale = None  # YOUR CODE HERE\nridge_gives_exact_zeros = None\ncondition_inside_block_reliable = None\nnaive_pvalues_valid = None",
     "must_scale = True\nridge_gives_exact_zeros = False\ncondition_inside_block_reliable = False\nnaive_pvalues_valid = False",
     r"""check("T12 must_scale", must_scale, True)
check("T12 ridge_gives_exact_zeros", ridge_gives_exact_zeros, False)
check("T12 condition_inside_block_reliable", condition_inside_block_reliable, False)
check("T12 naive_pvalues_valid", naive_pvalues_valid, False)"""),
]


def build(kind: str):
    head = (f"# m08 Ridge, lasso and elastic net: {kind}\n\n"
            "Data: 200 dies with 30 correlated wafer-sort parameters (six circuit blocks x five test conditions) and a "
            "final-test gain error `ft_gain_err_ppm` (`df`, `Xraw`, `yraw`, `ws_cols`). Write your code in the cells "
            "marked `# YOUR CODE HERE`, then run the check cell below it. Tasks build on each other: run them in order.")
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
