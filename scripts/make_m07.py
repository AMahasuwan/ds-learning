"""Generate the m07 linear regression notebooks (lesson, assignment, solution) with nbformat.

Run: conda run -n ds_learning python scripts/make_m07.py
Idempotent: overwrites the three notebooks in modules/b1_linear/m07_linear_regression/.
This module is the reference example of the full 8-part model template (course/module_template.md).
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

OUT = Path(__file__).resolve().parent.parent / "modules" / "b1_linear" / "m07_linear_regression"
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}


def md(text: str):
    return new_markdown_cell(text.strip("\n"))


def code(text: str):
    return new_code_cell(text.strip("\n"))


SETUP_LESSON = r"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats, optimize
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error
from statsmodels.stats.outliers_influence import variance_inflation_factor, OLSInfluence
from statsmodels.stats.diagnostic import het_breuschpagan
from dslearn.data import dac_transfer, ws_ft_params
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m07_linear_regression")
use_style()
np.set_printoptions(precision=4, suppress=True)
pd.set_option("display.precision", 4)
"""

LESSON = []

# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m07 Linear regression: lesson

**Question the model answers:** *"If I know these inputs (a DAC code, a temperature, a wafer-sort reading), what numeric output should I expect, and how sure am I?"*

Linear regression is the reference model of this course. Every later model reuses its ideas: a loss to minimise, a fit, residuals, standard errors, train vs test error, leakage. Take your time here.

| Part | Content |
|---|---|
| 1 | How it thinks: a line that minimises squared vertical distances; a projection |
| 2 | The math: normal equations, gradient descent, maximum likelihood, the hat matrix |
| 3 | Build it from scratch in NumPy (normal equations, `lstsq`, QR, gradient descent) |
| 4 | Statistics: Gauss-Markov, standard errors, t-tests, CI vs PI, $R^2$, F-test, diagnostics, VIF, leverage, Cook's distance, bias-variance |
| 5 | Data: scaling, categorical encoding, interactions, polynomials, outliers, missing values, split, leakage |
| 6 | Library: `sklearn` `LinearRegression` and `statsmodels` OLS summary read line by line |
| 7 | Failure modes, each with a check you can run |
| 8 | Apply to test data: DAC gain/offset error and INL; predicting a final-test parameter from wafer-sort data |

**Prerequisites:** m01 (matrices, transpose, inverse, rank), m02 (gradients), m04 (likelihood), m05 (gradient descent).

**References used in this module**
- Practical Statistics for Data Scientists (Bruce, Bruce & Gedeck, 2nd ed.) › Chapter 4. Regression and Prediction › Simple Linear Regression / Least Squares › p.166; › Multiple Linear Regression › p.168; › Interpreting the Regression Equation / Multicollinearity › p.190; › Regression Diagnostics / Heteroskedasticity, Non-Normality, and Correlated Errors › p.200.
- Think Stats (Allen B. Downey) › Linear least squares › Least squares fit › p.157-158.
"""),
code(SETUP_LESSON)]

# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks

You measure a 1 kohm resistor at 25 temperatures between -40 C and 125 C. You believe that $R$ changes linearly with temperature: $R \approx b_0 + b_1 T$. Which line is the *best* one?

Linear regression's answer: for every candidate line, measure the **vertical** distance from each point to the line (the *residual* $e_i = y_i - \hat y_i$), square it, and add up the squares. That total is the **residual sum of squares (RSS)**. The best line is the one with the smallest RSS (ordinary least squares, OLS; Practical Statistics for Data Scientists › Ch. 4 › Least Squares › p.166).

Why vertical? Because we predict $y$ *from* $x$: the error we care about is in the output. Why squared? (Think Stats › Linear least squares › p.157)
1. positive and negative misses count the same;
2. big misses count more, but not so much that one point always dominates;
3. if the noise is Gaussian, least squares is exactly the maximum-likelihood answer (Part 2);
4. the answer has a closed form and is cheap to compute.

The price: squares make OLS sensitive to outliers, just like the mean (Part 7).
"""),
code(r"""
rng = np.random.default_rng(1)
temp = np.sort(rng.uniform(-40, 125, 25))
r_meas = 1000 + 0.10 * (temp - 25) + rng.normal(0, 2.0, temp.size)   # 100 ppm/C on 1 kohm, 2 ohm noise
X1 = np.column_stack([np.ones_like(temp), temp])                       # column of 1s -> intercept
beta_ls, *_ = np.linalg.lstsq(X1, r_meas, rcond=None)


def rss(b):
    return np.sum((r_meas - X1 @ b) ** 2)


beta_bad = np.array([999.0, 0.12])
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
xs = np.array([-40.0, 125.0])
for ax, b, name in zip(axes[:2], [beta_ls, beta_bad], ["least-squares line", "a worse line"]):
    ax.scatter(temp, r_meas, s=18)
    ax.plot(xs, b[0] + b[1] * xs, color="C1")
    ax.vlines(temp, r_meas, X1 @ b, color="C3", lw=0.8, label="residuals")
    ax.set_title(f"{name}: RSS = {rss(b):.1f}")
    ax.set_xlabel("temperature (C)")
    ax.set_ylabel("R (ohm)")
    ax.legend()
b0g, b1g = np.meshgrid(np.linspace(beta_ls[0] - 4, beta_ls[0] + 4, 150), np.linspace(beta_ls[1] - 0.05, beta_ls[1] + 0.05, 150))
surface = ((r_meas[None, None, :] - b0g[..., None] - b1g[..., None] * temp[None, None, :]) ** 2).sum(-1)
cs = axes[2].contour(b0g, b1g, surface, levels=15)
axes[2].plot(*beta_ls, "r*", ms=12, label="minimum = OLS")
axes[2].set_xlabel("intercept b0")
axes[2].set_ylabel("slope b1")
axes[2].set_title("RSS is a bowl over (b0, b1)")
axes[2].legend()
plt.tight_layout()
plt.show()
print(f"intercept = {beta_ls[0]:.3f} ohm, slope = {beta_ls[1]:.5f} ohm/C  (true 1000 - 2.5 = 997.5 and 0.1)")
"""),
md(r"""
**The geometric picture: a projection.** Stack the $n$ measurements into one vector $y \in \mathbb{R}^n$. Every possible prediction $X\beta$ is a combination of the columns of $X$ (here: the column of ones and the temperature column). All such combinations form a flat subspace, the **column space** of $X$ (a plane when $X$ has 2 columns). Least squares picks the point $\hat y$ in that plane that is closest to $y$. The closest point is the **orthogonal projection**: the residual $e = y - \hat y$ is perpendicular to the plane, so $X^\top e = 0$.

With only 3 measurements we can draw it: $y$ is a point in 3-D, the plane is spanned by $(1,1,1)$ and $(0,1,2)$.
"""),
code(r"""
Xg = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
yg = np.array([0.2, 1.4, 1.7])
bg = np.linalg.solve(Xg.T @ Xg, Xg.T @ yg)
yhat_g = Xg @ bg
e_g = yg - yhat_g
print("fitted yhat =", yhat_g, "  residual e =", e_g)
print("X^T e =", Xg.T @ e_g, " (zero: the residual is perpendicular to every column of X)")
fig = plt.figure(figsize=(6, 5))
ax = fig.add_subplot(projection="3d")
s, t = np.meshgrid(np.linspace(-0.5, 1.5, 10), np.linspace(-0.2, 1.2, 10))
plane = s[..., None] * Xg[:, 0] + t[..., None] * Xg[:, 1]
ax.plot_surface(plane[..., 0], plane[..., 1], plane[..., 2], alpha=0.25, color="C0")
ax.scatter(*yg, color="C3", s=40, label="y (data)")
ax.scatter(*yhat_g, color="C1", s=40, label="yhat = projection")
ax.plot(*np.column_stack([yg, yhat_g]), color="k", lw=2, label="residual e")
ax.set_xlabel("measurement 1")
ax.set_ylabel("measurement 2")
ax.set_zlabel("measurement 3")
ax.set_title("OLS projects y onto the column space of X")
ax.legend()
plt.show()
"""),
md(r"""
**Key idea to keep:** OLS answers *"which combination of my input columns is closest to the measured output?"* The coefficients are the recipe of that combination; the residuals are the part of $y$ that the inputs cannot explain.
""")]

# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math, step by step

**Notation.** $n$ observations (dies, codes, measurements), $p$ columns in the design matrix including the column of ones.

$$X = \begin{pmatrix} 1 & x_{11} & \cdots & x_{1,p-1} \\ \vdots & & & \vdots \\ 1 & x_{n1} & \cdots & x_{n,p-1}\end{pmatrix} \in \mathbb{R}^{n\times p},\qquad y \in \mathbb{R}^{n},\qquad \beta \in \mathbb{R}^{p}.$$

Model: $y = X\beta + \varepsilon$, where $\varepsilon$ is the noise we cannot predict. Fitted values $\hat y = X\hat\beta$, residuals $e = y - \hat y$.

### 2.1 Ordinary least squares: the normal equations

**Step 1 (objective).** $\mathrm{RSS}(\beta) = \sum_{i=1}^{n}(y_i - x_i^\top\beta)^2 = (y - X\beta)^\top(y - X\beta)$.

**Step 2 (expand).** $\mathrm{RSS}(\beta) = y^\top y - y^\top X\beta - \beta^\top X^\top y + \beta^\top X^\top X\beta = y^\top y - 2\beta^\top X^\top y + \beta^\top X^\top X\beta$.
The two middle terms are equal because $y^\top X\beta$ is a single number, and a number equals its own transpose $\beta^\top X^\top y$.

**Step 3 (gradient).** Two rules from m02: $\nabla_\beta(\beta^\top a) = a$ and, for a symmetric matrix $A$, $\nabla_\beta(\beta^\top A\beta) = 2A\beta$. With $a = X^\top y$ and $A = X^\top X$ (symmetric):
$$\nabla_\beta \mathrm{RSS} = -2X^\top y + 2X^\top X\beta.$$

**Step 4 (set the gradient to zero).**
$$\boxed{X^\top X\,\hat\beta = X^\top y}\qquad\text{(the normal equations)}$$
Rewrite as $X^\top(y - X\hat\beta) = X^\top e = 0$: the residual is *normal* (perpendicular) to every column of $X$, which is the projection of Part 1 and the origin of the name.

**Step 5 (solve).** If the columns of $X$ are linearly independent (rank $p$), $X^\top X$ is invertible and
$$\hat\beta = (X^\top X)^{-1}X^\top y.$$
If they are not (for example two copies of the same column, or all dummies plus an intercept), there are infinitely many solutions: see multicollinearity in Parts 4 and 7.

**Step 6 (is it a minimum?).** The Hessian is $2X^\top X$. For any vector $v$: $v^\top X^\top X v = \|Xv\|^2 \ge 0$, so the RSS is a convex bowl (Part 1 picture) and the stationary point is the global minimum.

**Special case: one input.** $X = [\mathbf{1}, x]$ gives
$$X^\top X = \begin{pmatrix} n & \sum x_i \\ \sum x_i & \sum x_i^2\end{pmatrix},\qquad X^\top y = \begin{pmatrix}\sum y_i \\ \sum x_i y_i\end{pmatrix}.$$
First equation: $n\hat\beta_0 + \hat\beta_1\sum x_i = \sum y_i \Rightarrow \hat\beta_0 = \bar y - \hat\beta_1\bar x$.
Second equation: $\hat\beta_0\sum x_i + \hat\beta_1\sum x_i^2 = \sum x_i y_i$. Substitute $\hat\beta_0$: $n\bar x\bar y - \hat\beta_1 n\bar x^2 + \hat\beta_1\sum x_i^2 = \sum x_iy_i$, so
$$\hat\beta_1 = \frac{\sum x_iy_i - n\bar x\bar y}{\sum x_i^2 - n\bar x^2} = \frac{\sum (x_i-\bar x)(y_i-\bar y)}{\sum (x_i-\bar x)^2} = \frac{S_{xy}}{S_{xx}}.$$
The slope is the covariance of $x$ and $y$ divided by the variance of $x$; the line always passes through $(\bar x, \bar y)$.
"""),
code(r"""
n = temp.size
xbar, ybar = temp.mean(), r_meas.mean()
Sxy = np.sum((temp - xbar) * (r_meas - ybar))
Sxx = np.sum((temp - xbar) ** 2)
b1 = Sxy / Sxx
b0 = ybar - b1 * xbar
beta_ne = np.linalg.solve(X1.T @ X1, X1.T @ r_meas)
print("Sxy/Sxx formula :", np.array([b0, b1]))
print("normal equations:", beta_ne)
print("np.linalg.lstsq :", beta_ls)
# numerical gradient check of Step 3 at a random beta
b_try = np.array([990.0, 0.3])
grad_formula = -2 * X1.T @ r_meas + 2 * X1.T @ X1 @ b_try
eps = 1e-6
grad_numeric = np.array([(rss(b_try + eps * np.eye(2)[j]) - rss(b_try - eps * np.eye(2)[j])) / (2 * eps) for j in range(2)])
print("gradient formula:", grad_formula, " numeric:", grad_numeric)
print("X^T e at the optimum:", X1.T @ (r_meas - X1 @ beta_ne))
"""),
md(r"""
### 2.2 The gradient-descent route (m05)

Instead of solving the equations, walk downhill. Use the mean squared error $L(\beta) = \frac{1}{n}\mathrm{RSS}(\beta)$, whose gradient is $\nabla L = \frac{2}{n}X^\top(X\beta - y)$, and repeat
$$\beta_{k+1} = \beta_k - \eta\,\nabla L(\beta_k).$$

**When does it converge?** Let $A = \frac{2}{n}X^\top X$. Because $A\hat\beta = \frac{2}{n}X^\top y$ (normal equations), $\nabla L(\beta_k) = A(\beta_k - \hat\beta)$. So the error obeys
$$\beta_{k+1} - \hat\beta = (I - \eta A)(\beta_k - \hat\beta).$$
Along each eigenvector of $A$ (eigenvalue $\lambda$) the error is multiplied by $(1 - \eta\lambda)$ per step. It shrinks only if $|1-\eta\lambda| < 1$ for every $\lambda$, that is $0 < \eta < 2/\lambda_{\max}$. The slowest direction shrinks by $(1 - \eta\lambda_{\min})$, so the number of steps grows with the **condition number** $\kappa = \lambda_{\max}/\lambda_{\min}$. Columns on very different scales (a voltage near 1250 mV next to a column of ones) give a huge $\kappa$: this is why we standardise inputs before gradient descent (Parts 3 and 5).

Why bother, when a closed form exists? Because the closed form costs about $np^2$ operations and memory for $X^\top X$; with millions of rows or online data, gradient descent (and its stochastic version) is the only option, and it is exactly how neural networks are trained (Block 5).

### 2.3 Least squares = maximum likelihood under Gaussian noise (m04)

Assume $y_i = x_i^\top\beta + \varepsilon_i$ with $\varepsilon_i \sim \mathcal{N}(0,\sigma^2)$, independent. The likelihood of the data is
$$\mathcal{L}(\beta,\sigma^2) = \prod_{i=1}^{n}\frac{1}{\sqrt{2\pi\sigma^2}}\exp\left(-\frac{(y_i - x_i^\top\beta)^2}{2\sigma^2}\right),$$
and the log-likelihood is
$$\ell(\beta,\sigma^2) = -\frac{n}{2}\log(2\pi\sigma^2) - \frac{1}{2\sigma^2}\mathrm{RSS}(\beta).$$
For any fixed $\sigma^2$, only the last term depends on $\beta$, and it is *minus* the RSS. So maximising the likelihood over $\beta$ is minimising the RSS: $\hat\beta_{\mathrm{MLE}} = \hat\beta_{\mathrm{OLS}}$.

For the noise level: $\frac{\partial\ell}{\partial\sigma^2} = -\frac{n}{2\sigma^2} + \frac{\mathrm{RSS}}{2\sigma^4} = 0 \Rightarrow \hat\sigma^2_{\mathrm{MLE}} = \mathrm{RSS}/n$. This is biased low because the fit used up $p$ degrees of freedom; one can show $E[\mathrm{RSS}] = (n-p)\sigma^2$, so the unbiased estimate used by every regression table is
$$s^2 = \frac{\mathrm{RSS}}{n-p}\qquad(\text{its square root } s \text{ is the residual standard error}).$$
(The same $n$ vs $n-1$ story as the sample variance in m00/m04, with $p$ fitted parameters instead of 1.)
"""),
code(r"""
def neg_log_lik(params):
    b, log_s2 = params[:2], params[2]
    s2 = np.exp(log_s2)                      # optimise log(sigma^2) so sigma^2 stays positive
    return 0.5 * n * np.log(2 * np.pi * s2) + rss(b) / (2 * s2)


opt = optimize.minimize(neg_log_lik, x0=np.array([r_meas.mean(), 0.0, 0.0]), method="BFGS",
                        options={"gtol": 1e-8})
print("MLE beta      :", opt.x[:2], "  OLS beta:", beta_ls)
print("MLE sigma^2   :", np.exp(opt.x[2]), "  RSS/n =", rss(beta_ls) / n, "  s^2 = RSS/(n-p) =", rss(beta_ls) / (n - 2))
"""),
md(r"""
### 2.4 The hat matrix

Substitute $\hat\beta$ into the fitted values:
$$\hat y = X\hat\beta = \underbrace{X(X^\top X)^{-1}X^\top}_{H}\,y = Hy.$$
$H$ "puts the hat on $y$". It is the projection matrix onto the column space of $X$. Its properties, each one line:
- **Symmetric:** $H^\top = X(X^\top X)^{-1}X^\top = H$ (the inverse of a symmetric matrix is symmetric).
- **Idempotent:** $H^2 = X(X^\top X)^{-1}\underbrace{X^\top X(X^\top X)^{-1}}_{I}X^\top = H$: projecting twice changes nothing.
- **Trace = p:** $\mathrm{tr}(H) = \mathrm{tr}\big((X^\top X)^{-1}X^\top X\big) = \mathrm{tr}(I_p) = p$ (the trace is invariant to cyclic swaps). The fit "uses" $p$ degrees of freedom, leaving $n-p$ for the residuals.
- **Residual maker:** $e = (I - H)y$ and $(I-H)X = 0$.
- **Leverage:** the diagonal $h_{ii} = \partial\hat y_i/\partial y_i$ says how strongly point $i$ pulls the fit towards itself. With an intercept, $1/n \le h_{ii} \le 1$, average $p/n$. Points far from the centre of the inputs have high leverage (Part 4).
"""),
code(r"""
H = X1 @ np.linalg.inv(X1.T @ X1) @ X1.T
h = np.diag(H)
print("symmetric :", np.allclose(H, H.T))
print("idempotent:", np.allclose(H @ H, H))
print("trace(H)  :", round(np.trace(H), 10), " = p = 2")
print("H y == fitted values:", np.allclose(H @ r_meas, X1 @ beta_ls))
print(f"leverage: min {h.min():.4f} (1/n = {1 / n:.4f}), mean {h.mean():.4f} (p/n = {2 / n:.4f}), max {h.max():.4f}")
fig, ax = new_figure("Leverage grows with distance from the mean temperature", "temperature (C)", "leverage h_ii")
ax.plot(temp, h, "o-")
ax.axvline(xbar, color="k", ls="--", label="mean temperature")
ax.legend()
plt.show()
""")]

# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy only)

Four ways to get $\hat\beta$, all from Part 2:

| Method | Idea | Use when |
|---|---|---|
| Normal equations `solve(X.T@X, X.T@y)` | Step 5 directly | teaching; small, well-scaled problems |
| `np.linalg.lstsq` | SVD of $X$; never forms $X^\top X$ | default choice; also handles rank deficiency |
| QR | $X = QR$, $Q^\top Q = I$, $R$ upper triangular; normal equations become $R\hat\beta = Q^\top y$ | what statsmodels/R do internally; numerically stable |
| Gradient descent | Section 2.2 | huge data; the gateway to neural networks |

Why QR works: $X^\top X\hat\beta = X^\top y \Rightarrow R^\top Q^\top Q R\hat\beta = R^\top Q^\top y \Rightarrow R^\top R\hat\beta = R^\top Q^\top y \Rightarrow R\hat\beta = Q^\top y$ (cancel the invertible $R^\top$).

Why not always the normal equations? Forming $X^\top X$ **squares the condition number**: $\kappa(X^\top X) = \kappa(X)^2$. With $\kappa(X) = 10^8$ you would lose all 16 digits of double precision.

Dataset: 600 dies with wafer-sort (WS) readings and a final-test (FT) reference voltage, from `dslearn.data.ws_ft_params` (ground truth in its docstring).
"""),
code(r"""
df = ws_ft_params(n=600, seed=0)
display(df.head())
Xr = np.column_stack([np.ones(len(df)), df["vref_ws_mv"], df["iq_ws_ua"], df["temp_c"]])
yr = df["vref_ft_mv"].to_numpy()


def ols_normal_eq(X, y):
    return np.linalg.solve(X.T @ X, X.T @ y)


def ols_lstsq(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def ols_qr(X, y):
    Q, R = np.linalg.qr(X)                      # reduced QR: Q is n x p, R is p x p
    return np.linalg.solve(R, Q.T @ y)          # R is triangular; scipy.linalg.solve_triangular is faster


def ols_gd(X, y, lr=0.1, n_iter=20000, tol=1e-10):
    n_obs, p = X.shape
    beta = np.zeros(p)
    history = []
    for _ in range(n_iter):
        resid = X @ beta - y
        grad = 2.0 / n_obs * X.T @ resid
        beta -= lr * grad
        history.append(np.mean(resid ** 2))
        if np.linalg.norm(grad) < tol:
            break
    return beta, np.array(history)


print(f"condition number of X: {np.linalg.cond(Xr):.3g},  of X^T X: {np.linalg.cond(Xr.T @ Xr):.3g}")
for name, f in [("normal equations", ols_normal_eq), ("lstsq (SVD)", ols_lstsq), ("QR", ols_qr)]:
    print(f"{name:17s}", f(Xr, yr))
"""),
md(r"""
Gradient descent on the raw columns would need a tiny step (the 1250 mV column dominates $\lambda_{\max}$) and millions of steps. Standardise the inputs first ($z = (x - \bar x)/s_x$), run gradient descent, then convert the coefficients back to the original units:
$$\hat y = \beta^{z}_0 + \sum_j \beta^{z}_j\frac{x_j - \bar x_j}{s_j}\;\Rightarrow\;\beta_j = \frac{\beta^{z}_j}{s_j},\qquad \beta_0 = \beta^{z}_0 - \sum_j \beta_j\bar x_j.$$
"""),
code(r"""
mu, sd = Xr[:, 1:].mean(0), Xr[:, 1:].std(0)
Z = np.column_stack([np.ones(len(df)), (Xr[:, 1:] - mu) / sd])
A = 2 / len(df) * Z.T @ Z
lam = np.linalg.eigvalsh(A)
print(f"eigenvalues of A (standardised): {lam},  stable if lr < 2/lambda_max = {2 / lam.max():.3f}")
print(f"condition number raw X^T X: {np.linalg.cond(Xr.T @ Xr):.3g}  vs standardised: {np.linalg.cond(Z.T @ Z):.3g}")
beta_z, hist = ols_gd(Z, yr, lr=0.1)
beta_gd = np.r_[beta_z[0] - np.sum(beta_z[1:] / sd * mu), beta_z[1:] / sd]
print(f"gradient descent stopped after {hist.size} steps")
print("GD (back in original units):", beta_gd)
print("lstsq                      :", ols_lstsq(Xr, yr))
print("sklearn LinearRegression   :", np.r_[LinearRegression().fit(Xr[:, 1:], yr).intercept_, LinearRegression().fit(Xr[:, 1:], yr).coef_])
fig, ax = new_figure("Gradient descent: training MSE per step", "step", "MSE (mV^2)")
ax.semilogy(hist - hist.min() + 1e-12)
ax.set_ylabel("MSE - final MSE (log)")
plt.show()
assert np.allclose(beta_gd, ols_lstsq(Xr, yr), rtol=1e-6, atol=1e-6)
"""),
md(r"""
All four routes agree. **The generator's truth is** $2 + 0.98\,v_{WS} + 0.15\,i_q - 0.012\,(T-25)$ plus a lot shift we have not modelled yet; the fitted slopes are close to 0.98, 0.15 and -0.012. Part 4 asks: *how close is close, and could it be chance?*
""")]

# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. The statistics behind it

### 4.1 Assumptions (Gauss-Markov) and what each one buys

| # | Assumption | In words | If it fails |
|---|---|---|---|
| A1 | Linearity | $E[y \mid X] = X\beta$: the mean of $y$ is linear **in the coefficients** (you may use $x^2$, $\log x$, ...) | biased coefficients and predictions; residuals show a pattern |
| A2 | Full rank | no column is a linear combination of the others | no unique solution; huge standard errors when nearly so |
| A3 | Exogeneity | $E[\varepsilon \mid X] = 0$: the noise does not depend on the inputs; no important variable omitted | biased coefficients (omitted-variable bias, Part 7) |
| A4 | Spherical errors | $\mathrm{Var}(\varepsilon\mid X) = \sigma^2 I$: constant variance (homoscedastic) and uncorrelated errors | coefficients still unbiased, but the standard errors, t-tests and intervals are wrong |
| A5 | Normal errors (optional) | $\varepsilon \sim \mathcal{N}(0,\sigma^2 I)$ | t, F and intervals are only approximate (fine for large $n$ by the CLT) |

**Gauss-Markov theorem:** under A1-A4, OLS is **BLUE**, the Best (lowest variance) Linear Unbiased Estimator. Normality (A5) is *not* needed for that; it is only needed for exact small-sample t and F tests. As Practical Statistics for Data Scientists puts it (› Ch. 4 › Regression Diagnostics / Heteroskedasticity, Non-Normality, and Correlated Errors › p.200), the residual distribution matters mainly for formal inference and for the confidence/prediction intervals, not for the predictions themselves.

### 4.2 Standard errors of the coefficients, derived

Substitute the model into the estimator:
$$\hat\beta = (X^\top X)^{-1}X^\top(X\beta + \varepsilon) = \beta + (X^\top X)^{-1}X^\top\varepsilon.$$
- **Unbiased:** $E[\hat\beta\mid X] = \beta + (X^\top X)^{-1}X^\top E[\varepsilon\mid X] = \beta$ (uses A3).
- **Variance:** with $M = (X^\top X)^{-1}X^\top$, $\mathrm{Var}(\hat\beta\mid X) = M\,\mathrm{Var}(\varepsilon)\,M^\top = \sigma^2 (X^\top X)^{-1}X^\top X(X^\top X)^{-1} = \sigma^2(X^\top X)^{-1}$ (uses A4).

Replace the unknown $\sigma^2$ by $s^2 = \mathrm{RSS}/(n-p)$:
$$\mathrm{SE}(\hat\beta_j) = s\sqrt{\big[(X^\top X)^{-1}\big]_{jj}}.$$
For one input this is $\mathrm{SE}(\hat\beta_1) = s/\sqrt{S_{xx}}$: **spread your inputs** (sweep the full temperature range, use many codes) and the slope becomes more precise. That is a test-plan lesson, not just a formula.

### 4.3 t-test and confidence interval for one coefficient

$H_0: \beta_j = 0$ ("this input has no linear effect, given the others"). Under A1-A5,
$$t_j = \frac{\hat\beta_j - 0}{\mathrm{SE}(\hat\beta_j)} \sim t_{n-p},\qquad p\text{-value} = 2\,P(T_{n-p} > |t_j|),$$
$$95\%\ \mathrm{CI}:\ \hat\beta_j \pm t_{0.975,\,n-p}\,\mathrm{SE}(\hat\beta_j).$$
The t-statistic is the coefficient measured in units of its own uncertainty (PSDS › Ch. 4 › Multiple Linear Regression › p.168).

Below: the full WS-to-FT model (lot as two dummy columns, explained in Part 5) by hand, then compared with statsmodels.
"""),
code(r"""
lot_b = (df["lot"] == "B").astype(float)
lot_c = (df["lot"] == "C").astype(float)
X = np.column_stack([np.ones(len(df)), df["vref_ws_mv"] - 1250, df["iq_ws_ua"] - 42, df["ileak_ws_na"],
                     df["temp_c"] - 25, lot_b, lot_c])
names = ["const", "vref_ws-1250", "iq_ws-42", "ileak_ws", "temp-25", "lot_B", "lot_C"]
y = yr
n, p = X.shape
beta = ols_lstsq(X, y)
e = y - X @ beta
s2 = e @ e / (n - p)
XtX_inv = np.linalg.inv(X.T @ X)
se = np.sqrt(s2 * np.diag(XtX_inv))
t_stat = beta / se
p_val = 2 * stats.t.sf(np.abs(t_stat), df=n - p)
t_crit = stats.t.ppf(0.975, df=n - p)
by_hand = pd.DataFrame({"coef": beta, "se": se, "t": t_stat, "p": p_val,
                        "ci_lo": beta - t_crit * se, "ci_hi": beta + t_crit * se}, index=names)
res = sm.OLS(y, X).fit()
print("residual standard error s =", np.sqrt(s2), " (true noise sd 0.25 mV)")
display(by_hand)
print("matches statsmodels:", np.allclose(beta, res.params), np.allclose(se, res.bse), np.allclose(p_val, res.pvalues))
print("truth: const 2+0.98*1250+0.15*42 = %.3f (FT value of a nominal lot-A die at 25 C), 0.98, 0.15, 0, -0.012, 0.6, -0.4" % (2 + 0.98 * 1250 + 0.15 * 42))
by_hand["truth"] = [2 + 0.98 * 1250 + 0.15 * 42, 0.98, 0.15, 0.0, -0.012, 0.6, -0.4]
by_hand["truth in CI"] = (by_hand["ci_lo"] <= by_hand["truth"]) & (by_hand["truth"] <= by_hand["ci_hi"])
display(by_hand[["coef", "truth", "truth in CI"]])
"""),
md(r"""
Read it: `ileak_ws` has a large p-value and a CI that contains 0, as it should (it is a decoy in the generator). The last table checks each 95 % CI against the generator's truth; expect about 1 in 20 to miss by chance. **A CI is a statement about the procedure:** if you repeated the whole experiment many times, 95 % of the intervals built this way would contain the true coefficient. The simulation below repeats the resistor experiment 2000 times with the same temperatures and checks both the SE formula and the coverage.
"""),
code(r"""
rng = np.random.default_rng(11)
true_b = np.array([997.5, 0.10])
slopes, covered = [], []
t_c = stats.t.ppf(0.975, df=temp.size - 2)
for _ in range(2000):
    y_sim = X1 @ true_b + rng.normal(0, 2.0, temp.size)
    b_sim = ols_lstsq(X1, y_sim)
    s_sim = np.sqrt(np.sum((y_sim - X1 @ b_sim) ** 2) / (temp.size - 2))
    se_sim = s_sim / np.sqrt(Sxx)
    slopes.append(b_sim[1])
    covered.append(abs(b_sim[1] - true_b[1]) <= t_c * se_sim)
print(f"spread of 2000 fitted slopes: {np.std(slopes):.5f}   formula sigma/sqrt(Sxx): {2.0 / np.sqrt(Sxx):.5f}")
print(f"95 % CI coverage in the simulation: {np.mean(covered):.3f}")
fig, ax = new_figure("Sampling distribution of the slope", "fitted slope (ohm/C)", "count")
ax.hist(slopes, bins=40)
ax.axvline(0.10, color="k", ls="--", label="true slope")
ax.legend()
plt.show()
"""),
md(r"""
### 4.4 Confidence interval (mean) vs prediction interval (one new part)

At a new input row $x_0$ the prediction is $\hat y_0 = x_0^\top\hat\beta$.
- **Uncertainty of the mean response** (where is the line?): $\mathrm{Var}(\hat y_0) = x_0^\top\mathrm{Var}(\hat\beta)x_0 = \sigma^2\,x_0^\top(X^\top X)^{-1}x_0$.
- **Uncertainty of one new measurement** $y_0 = x_0^\top\beta + \varepsilon_0$: the new noise $\varepsilon_0$ is independent of the fit, so $\mathrm{Var}(y_0 - \hat y_0) = \sigma^2\big(1 + x_0^\top(X^\top X)^{-1}x_0\big)$.

$$\mathrm{CI}: \hat y_0 \pm t_{0.975,n-p}\,s\sqrt{x_0^\top(X^\top X)^{-1}x_0},\qquad \mathrm{PI}: \hat y_0 \pm t_{0.975,n-p}\,s\sqrt{1 + x_0^\top(X^\top X)^{-1}x_0}.$$

The CI shrinks to zero as $n$ grows; the PI never gets narrower than about $\pm 1.96\,\sigma$, because a new part has its own noise. **For test limits and guard bands you need the PI**, not the CI (PSDS › Ch. 4 › Confidence and Prediction Intervals, book p.161, cross-referenced from p.200).
"""),
code(r"""
grid = np.linspace(-60, 150, 200)
Xg0 = np.column_stack([np.ones_like(grid), grid])
s_r = np.sqrt(rss(beta_ls) / (n_r := temp.size - 2))
XtX1_inv = np.linalg.inv(X1.T @ X1)
h0 = np.einsum("ij,jk,ik->i", Xg0, XtX1_inv, Xg0)          # x0^T (X^T X)^-1 x0 for every grid row
yhat0 = Xg0 @ beta_ls
tc = stats.t.ppf(0.975, n_r)
ci = tc * s_r * np.sqrt(h0)
pi = tc * s_r * np.sqrt(1 + h0)
sf = sm.OLS(r_meas, X1).fit().get_prediction(Xg0).summary_frame(alpha=0.05)
print("by hand == statsmodels:", np.allclose(yhat0 + ci, sf["mean_ci_upper"]), np.allclose(yhat0 + pi, sf["obs_ci_upper"]))
fig, ax = new_figure("95 % confidence band (line) vs prediction band (new part)", "temperature (C)", "R (ohm)")
ax.fill_between(grid, yhat0 - pi, yhat0 + pi, alpha=0.2, label="prediction interval")
ax.fill_between(grid, yhat0 - ci, yhat0 + ci, alpha=0.5, label="confidence interval")
ax.plot(grid, yhat0, color="C1")
ax.scatter(temp, r_meas, s=15, color="k")
ax.axvspan(-60, -40, color="grey", alpha=0.1)
ax.axvspan(125, 150, color="grey", alpha=0.1, label="extrapolation")
ax.legend()
plt.show()
rng = np.random.default_rng(5)
new_parts = 997.5 + 0.10 * temp + rng.normal(0, 2.0, (4000, temp.size))
inside = np.abs(new_parts - X1 @ beta_ls) <= tc * s_r * np.sqrt(1 + h)
print(f"fraction of 100 000 new parts inside the 95 % PI: {inside.mean():.3f}")
"""),
md(r"""
### 4.5 $R^2$, adjusted $R^2$ and the overall F-test

Split the variation of $y$: $\mathrm{TSS} = \sum(y_i - \bar y)^2$ (total), $\mathrm{RSS} = \sum e_i^2$ (left over), $\mathrm{ESS} = \sum(\hat y_i - \bar y)^2$ (explained). With an intercept, $\mathrm{TSS} = \mathrm{ESS} + \mathrm{RSS}$ (because $e \perp \hat y - \bar y\mathbf{1}$, Part 1 geometry).
$$R^2 = 1 - \frac{\mathrm{RSS}}{\mathrm{TSS}},\qquad R^2_{\mathrm{adj}} = 1 - \frac{\mathrm{RSS}/(n-p)}{\mathrm{TSS}/(n-1)},\qquad F = \frac{(\mathrm{TSS} - \mathrm{RSS})/(p-1)}{\mathrm{RSS}/(n-p)} \sim F_{p-1,\,n-p}.$$
- $R^2$ is the fraction of variance explained. It **never decreases** when you add a column, even pure noise.
- Adjusted $R^2$ charges for every extra column and can go down.
- The F-test asks "are *all* slopes zero?" A huge F (tiny p) only says the model beats a flat line; it does not say the model is right.
"""),
code(r"""
tss = np.sum((y - y.mean()) ** 2)
rss_full = e @ e
r2 = 1 - rss_full / tss
r2_adj = 1 - (rss_full / (n - p)) / (tss / (n - 1))
F = ((tss - rss_full) / (p - 1)) / (rss_full / (n - p))
print(f"R2 {r2:.5f} (sm {res.rsquared:.5f}), adj R2 {r2_adj:.5f} (sm {res.rsquared_adj:.5f}), F {F:.1f} (sm {res.fvalue:.1f})")
rng = np.random.default_rng(3)
rows = []
for k in [0, 5, 20, 60, 150]:
    Xj = np.column_stack([X, rng.normal(size=(n, k))]) if k else X
    rj = sm.OLS(y, Xj).fit()
    rows.append({"junk columns added": k, "R2": rj.rsquared, "adj R2": rj.rsquared_adj})
display(pd.DataFrame(rows))
"""),
md(r"""
### 4.6 Residual diagnostics

The residuals are the model's confession. Plot them before you trust any p-value:
1. **Residuals vs fitted:** should be a structureless band around 0. A curve means a missing non-linear term (A1); a funnel means non-constant variance (A4).
2. **Normal Q-Q plot:** points on the line if the errors are Gaussian (A5). Heavy tails show up as S-shapes.
3. **Residuals vs each input and vs measurement order:** trends reveal missing terms or drift (correlated errors).
"""),
code(r"""
fitted = X @ beta
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].scatter(fitted, e, s=8)
axes[0].axhline(0, color="k")
axes[0].set(title="residuals vs fitted", xlabel="fitted FT vref (mV)", ylabel="residual (mV)")
stats.probplot(e, dist="norm", plot=axes[1])
axes[1].set_title("normal Q-Q plot")
axes[2].plot(e, ".", ms=4)
axes[2].set(title="residuals in test order (drift?)", xlabel="die index", ylabel="residual (mV)")
plt.tight_layout()
plt.show()
"""),
md(r"""
### 4.7 Heteroscedasticity

Leakage-type measurements often get noisier as the value grows (a funnel). The coefficients stay unbiased, but $\sigma^2(X^\top X)^{-1}$ is the wrong variance, so the SEs and p-values lie. Two tools:
- **Breusch-Pagan test:** regress $e_i^2$ on the inputs; a small p-value says the variance depends on them.
- **Robust (sandwich, HC3) standard errors:** $\mathrm{Var}(\hat\beta) = (X^\top X)^{-1}X^\top\,\mathrm{diag}(\tilde e_i^2)\,X(X^\top X)^{-1}$ with $\tilde e_i = e_i/(1-h_{ii})$. Use `fit(cov_type="HC3")`. Alternatively model the variance (weighted least squares) or transform $y$ (for example $\log$ of a leakage current).
"""),
code(r"""
rng = np.random.default_rng(8)
vdd = rng.uniform(1.0, 5.0, 300)
ileak_meas = 2.0 + 1.5 * vdd + rng.normal(0, 0.15 * vdd ** 2, vdd.size)    # noise grows with vdd
Xh = sm.add_constant(vdd)
res_h = sm.OLS(ileak_meas, Xh).fit()
res_hc3 = sm.OLS(ileak_meas, Xh).fit(cov_type="HC3")
lm_stat, lm_p, _, _ = het_breuschpagan(res_h.resid, Xh)
print(f"Breusch-Pagan p-value = {lm_p:.2e}  (small => variance changes with vdd)")
print(f"slope SE classic = {res_h.bse[1]:.4f},  HC3 robust = {res_hc3.bse[1]:.4f}")
fig, ax = new_figure("Funnel-shaped residuals = heteroscedasticity", "fitted leakage (nA)", "residual (nA)")
ax.scatter(res_h.fittedvalues, res_h.resid, s=8)
ax.axhline(0, color="k")
plt.show()
"""),
md(r"""
### 4.8 Multicollinearity and the VIF

When inputs are correlated, the data cannot tell their effects apart, so their coefficients become uncertain (PSDS › Ch. 4 › Multicollinearity › p.190). The **variance inflation factor** of column $j$ measures this: regress $x_j$ on all the other columns, get $R_j^2$, and
$$\mathrm{VIF}_j = \frac{1}{1 - R_j^2},\qquad \mathrm{Var}(\hat\beta_j) = \frac{\sigma^2}{(n-1)\,\mathrm{Var}(x_j)}\cdot\mathrm{VIF}_j.$$
VIF = 1: no inflation. Rule of thumb: above 5 investigate, above 10 act (drop, combine, or regularise, m08). In our data `iq_ws` is built to correlate with `vref_ws` (r about 0.6): a VIF near 1.5, harmless.
"""),
code(r"""
def vif_by_hand(X, j):
    others = np.delete(X, j, axis=1)                  # keeps the intercept column
    b = ols_lstsq(others, X[:, j])
    r = X[:, j] - others @ b
    r2_j = 1 - r @ r / np.sum((X[:, j] - X[:, j].mean()) ** 2)
    return 1 / (1 - r2_j)


vif_tab = pd.DataFrame({"VIF by hand": [vif_by_hand(X, j) for j in range(1, p)],
                        "statsmodels": [variance_inflation_factor(X, j) for j in range(1, p)]}, index=names[1:])
display(vif_tab)
print("corr(vref_ws, iq_ws) =", np.corrcoef(df["vref_ws_mv"], df["iq_ws_ua"])[0, 1].round(3))
"""),
md(r"""
### 4.9 Leverage, outliers and Cook's distance

Three different things:
- **Leverage** $h_{ii}$ (Part 2.4): unusual *inputs*. High leverage is not bad by itself.
- **Outlier:** unusual *output* given the inputs; measured by the studentised residual $r_i = e_i / (s\sqrt{1-h_{ii}})$ (a residual at high leverage is naturally smaller, so we divide by its own SD).
- **Influence:** how much the fit moves if point $i$ is deleted. **Cook's distance** combines both:
$$D_i = \frac{e_i^2}{p\,s^2}\cdot\frac{h_{ii}}{(1-h_{ii})^2} = \frac{r_i^2}{p}\cdot\frac{h_{ii}}{1-h_{ii}}.$$
Common flags: $D_i > 4/n$ (look) or $D_i > 1$ (serious). An influential point is a point to *investigate* (contact fail? mis-logged unit? a real new regime?), never one to delete silently.
"""),
code(r"""
h_ws = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
r_stud = e / np.sqrt(s2 * (1 - h_ws))
cooks = r_stud ** 2 / p * h_ws / (1 - h_ws)
infl = OLSInfluence(res)
print("leverage, studentised residuals and Cook's D match statsmodels:",
      np.allclose(h_ws, infl.hat_matrix_diag), np.allclose(r_stud, infl.resid_studentized_internal),
      np.allclose(cooks, infl.cooks_distance[0]))
print(f"dies with D > 4/n: {np.sum(cooks > 4 / n)} of {n}; max D = {cooks.max():.3f}")
fig, ax = new_figure("Influence plot", "leverage h_ii", "studentised residual")
sc = ax.scatter(h_ws, r_stud, s=300 * cooks / cooks.max() + 4, alpha=0.6)
ax.axhline(3, color="C3", ls="--")
ax.axhline(-3, color="C3", ls="--")
ax.axvline(2 * p / n, color="k", ls=":", label="2p/n")
ax.legend()
plt.show()
"""),
md(r"""
### 4.10 The bias-variance tradeoff, seen with polynomial features

"Linear" means linear in $\beta$, so $y = \beta_0 + \beta_1x + \beta_2x^2 + \dots + \beta_dx^d$ is still linear regression. Higher degree $d$ = more flexible. For a new point the expected squared error splits into
$$E\big[(y_0 - \hat f(x_0))^2\big] = \underbrace{\big(f(x_0) - E\hat f(x_0)\big)^2}_{\text{bias}^2} + \underbrace{\mathrm{Var}\big(\hat f(x_0)\big)}_{\text{variance}} + \underbrace{\sigma^2}_{\text{noise}}.$$
Low degree: high bias (too stiff). High degree: high variance (it fits the noise). Training error always falls with $d$; **test error is U-shaped**. Choose $d$ on held-out data, never on the training error.
"""),
code(r"""
def truth_curve(x):
    return np.sin(2.5 * x) + 0.5 * x


rng = np.random.default_rng(21)
x_tr = rng.uniform(-1, 1, 40)
y_tr = truth_curve(x_tr) + rng.normal(0, 0.3, x_tr.size)
x_te = rng.uniform(-1, 1, 2000)
y_te = truth_curve(x_te) + rng.normal(0, 0.3, x_te.size)
degrees = range(1, 16)
tr_err, te_err = [], []
for d in degrees:
    model = make_pipeline(PolynomialFeatures(d), LinearRegression()).fit(x_tr[:, None], y_tr)
    tr_err.append(mean_squared_error(y_tr, model.predict(x_tr[:, None])))
    te_err.append(mean_squared_error(y_te, model.predict(x_te[:, None])))
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].plot(degrees, tr_err, "o-", label="train MSE")
axes[0].plot(degrees, te_err, "o-", label="test MSE")
axes[0].axhline(0.3 ** 2, color="k", ls=":", label="noise floor sigma^2")
axes[0].set(yscale="log", xlabel="polynomial degree", ylabel="MSE", title="train falls, test is U-shaped")
axes[0].legend()
xg = np.linspace(-1, 1, 200)[:, None]
for d, c in [(1, "C0"), (4, "C2"), (14, "C3")]:
    for b in range(20):                                  # 20 bootstrap resamples => see the variance
        idx = rng.integers(0, x_tr.size, x_tr.size)
        m = make_pipeline(PolynomialFeatures(d), LinearRegression()).fit(x_tr[idx, None], y_tr[idx])
        axes[1].plot(xg, m.predict(xg), color=c, alpha=0.25, label=f"degree {d}" if b == 0 else None)
axes[1].plot(xg, truth_curve(xg), "k", lw=2, label="truth")
axes[1].set(ylim=(-3, 3), title="bootstrap fits: stiff (bias) vs wiggly (variance)")
axes[1].legend()
plt.tight_layout()
plt.show()
print("best test degree:", list(degrees)[int(np.argmin(te_err))])
""")]

# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data: what linear regression needs and how to prepare it

| Need | Why | What to do |
|---|---|---|
| Numeric target $y$ | it predicts a number | continuous parameter (mV, nA, LSB) |
| Numeric input columns | $X\beta$ is arithmetic | encode categories (one-hot), dates, bins |
| More rows than columns, ideally $n \ge 10$-$20\times p$ | $n-p$ residual degrees of freedom drive the SEs | merge rare categories, drop useless columns |
| No exact duplicates of information | full rank (A2) | drop one dummy per category; remove derived columns |
| A sensible range of each input | $\mathrm{SE}(\hat\beta_1) = s/\sqrt{S_{xx}}$; no extrapolation | sweep inputs widely in the test plan |
| No missing values | the maths needs every cell | drop rows, or impute *inside* the pipeline |
| No leakage | features must exist at prediction time | build features only from what is known when you predict |

### 5.1 Scaling
For plain OLS, scaling an input by a constant **does not change the predictions**; it only changes the unit of its coefficient. It matters for: gradient descent (Part 3, condition number), regularisation (m08, the penalty treats all coefficients alike), and interpretation (centring makes the intercept meaningful: "FT value of a die at nominal WS values").
"""),
code(r"""
Xs_raw = df[["vref_ws_mv", "iq_ws_ua", "temp_c"]].to_numpy()
pred_raw = LinearRegression().fit(Xs_raw, yr).predict(Xs_raw)
scaler = StandardScaler().fit(Xs_raw)
lr_std = LinearRegression().fit(scaler.transform(Xs_raw), yr)
print("same predictions after standardising:", np.allclose(pred_raw, lr_std.predict(scaler.transform(Xs_raw))))
print("coefficients per 1 SD of input (mV of FT):", lr_std.coef_.round(4), " per raw unit:", LinearRegression().fit(Xs_raw, yr).coef_.round(4))
"""),
md(r"""
### 5.2 Categorical inputs: one-hot (dummy) encoding and the dummy trap
A lot label is not a number. Replace it with 0/1 columns, one per level **minus one** (the dropped level is the *reference*; each dummy coefficient is the shift relative to it). Keeping all $L$ dummies plus the intercept makes the columns linearly dependent (they sum to the ones column): the dummy-variable trap (PSDS › Ch. 4 › Multicollinearity › p.190).
"""),
code(r"""
dummies_all = pd.get_dummies(df["lot"], dtype=float)                 # A, B, C
X_trap = np.column_stack([np.ones(len(df)), dummies_all])
X_ok = np.column_stack([np.ones(len(df)), pd.get_dummies(df["lot"], drop_first=True, dtype=float)])
print("columns:", X_trap.shape[1], " rank with all 3 dummies:", np.linalg.matrix_rank(X_trap))
print("columns:", X_ok.shape[1], " rank with drop_first:", np.linalg.matrix_rank(X_ok))
print("lot shift estimates vs A (truth B +0.6, C -0.4):",
      smf.ols("vref_ft_mv ~ vref_ws_mv + iq_ws_ua + temp_c + C(lot)", df).fit().params.filter(like="lot").round(3).to_dict())
"""),
md(r"""
### 5.3 Interactions and polynomial terms
- **Interaction** $x_1 x_2$: the effect of $x_1$ depends on $x_2$ (for example the temperature coefficient differs by lot). In a formula, `temp_c * C(lot)` expands to both main effects plus their products.
- **Polynomial** $x^2, x^3$: curvature in a single input (for example a DAC bow, a leakage-vs-temperature curve). Centre $x$ first, or the powers are strongly collinear.

Our generator has no interaction, so the interaction terms should be non-significant: a good habit is to *test* an interaction rather than assume it.
"""),
code(r"""
res_int = smf.ols("vref_ft_mv ~ vref_ws_mv + iq_ws_ua + temp_c * C(lot)", df).fit()
display(res_int.summary2().tables[1].loc[lambda t: t.index.str.contains(":"), ["Coef.", "Std.Err.", "P>|t|"]])
xt = df["temp_c"].to_numpy()
print("corr(T, T^2) raw:", np.corrcoef(xt, xt ** 2)[0, 1].round(4),
      " centred:", np.corrcoef(xt - xt.mean(), (xt - xt.mean()) ** 2)[0, 1].round(4))
"""),
md(r"""
### 5.4 Outliers and missing values
- **Outliers:** at test, a contact failure logs 0 mV or a rail value. Squared loss lets one such row move every coefficient. Screen physically impossible values first (limits you know from the datasheet), then use studentised residuals / Cook's distance (4.9) for the rest, and always report what you removed.
- **Missing values:** `LinearRegression` refuses NaN. Options: drop rows (fine if few and random), or impute (median) **inside a pipeline** so the imputation value is learned from the training data only. If missingness itself carries information (a test skipped because an earlier one failed), add a 0/1 "was missing" column.
"""),
code(r"""
df_dirty = df.copy()
rng = np.random.default_rng(4)
bad = rng.choice(len(df), 3, replace=False)
df_dirty.loc[bad, "vref_ft_mv"] = 0.0                                   # contact fails logged as 0 mV
df_dirty.loc[rng.choice(len(df), 20, replace=False), "iq_ws_ua"] = np.nan
f = "vref_ft_mv ~ vref_ws_mv + iq_ws_ua + temp_c + C(lot)"
clean_fit = smf.ols(f, df).fit()
dirty_fit = smf.ols(f, df_dirty).fit()                                  # formula API drops NaN rows by default
screened = df_dirty[df_dirty["vref_ft_mv"].between(1200, 1270)]
screen_fit = smf.ols(f, screened).fit()
display(pd.DataFrame({"clean": clean_fit.params, "with 3 zero-mV rows": dirty_fit.params,
                      "after limit screen": screen_fit.params}).round(4))
print("rows used:", int(clean_fit.nobs), int(dirty_fit.nobs), int(screen_fit.nobs))
"""),
md(r"""
### 5.5 Train/test split and a leakage warning
Fit on one part of the data, judge on another the model never saw. With lots, the honest test is often **by lot** (train on A and B, test on C), because a new lot is what production will send you.

**Leakage** = information at fit time that would not exist at prediction time. Classic test-floor leaks: a feature computed from the FT result itself (an FT retest value, an FT bin), a scaler or imputer fitted on all rows including the test rows, or random splits that put dies of the same wafer on both sides. Leakage makes test scores look wonderful and production scores terrible. The pipeline below fits the imputer, scaler and encoder on the training rows only.
"""),
code(r"""
num_cols, cat_cols = ["vref_ws_mv", "iq_ws_ua", "ileak_ws_na", "temp_c"], ["lot"]
prep = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num_cols),
    ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols),
])
pipe = Pipeline([("prep", prep), ("ols", LinearRegression())])
d_tr, d_te = train_test_split(df_dirty.loc[df_dirty["vref_ft_mv"] > 1000], test_size=0.25, random_state=0)
pipe.fit(d_tr[num_cols + cat_cols], d_tr["vref_ft_mv"])
rmse = lambda a, b: float(np.sqrt(mean_squared_error(a, b)))
print(f"honest pipeline: train RMSE {rmse(d_tr['vref_ft_mv'], pipe.predict(d_tr)):.3f} mV, test RMSE {rmse(d_te['vref_ft_mv'], pipe.predict(d_te)):.3f} mV")
# a leaky feature: an FT retest reading, which does not exist at wafer sort
leak = df.assign(vref_ft_retest=df["vref_ft_mv"] + np.random.default_rng(9).normal(0, 0.05, len(df)))
l_tr, l_te = train_test_split(leak, test_size=0.25, random_state=0)
cols_leak = ["vref_ws_mv", "iq_ws_ua", "temp_c", "vref_ft_retest"]
m_leak = LinearRegression().fit(l_tr[cols_leak], l_tr["vref_ft_mv"])
print(f"leaky model test RMSE {rmse(l_te['vref_ft_mv'], m_leak.predict(l_te[cols_leak])):.3f} mV  <- too good to be true")
""")]

# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library versions: scikit-learn and statsmodels

Use **scikit-learn** when the goal is prediction inside a pipeline (train/test, cross-validation, swapping models). Use **statsmodels** when the goal is explanation: standard errors, p-values, intervals, diagnostics.

### 6.1 `sklearn.linear_model.LinearRegression`

| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `fit_intercept` | add the column of ones for you | `True` | almost every physical relation has an offset; set `False` only if your $X$ already has a ones column or the line must pass through 0 by physics |
| `copy_X` | work on a copy of $X$ instead of overwriting it | `True` | avoids silently changing your data; memory is rarely an issue at test-data sizes |
| `n_jobs` | CPU cores for multi-target problems | `None` | a single-target OLS is a fraction of a second; parallelism only helps with many targets |
| `positive` | force every coefficient $\ge 0$ | `False` | use `True` only when physics demands it (e.g. mixing proportions); it changes the solver and the statistics |

Fitted attributes: `coef_` (slopes, same order as the columns), `intercept_`, `rank_` (rank of $X$: less than the number of columns means collinearity), `singular_` (singular values of $X$; their ratio is the condition number), `n_features_in_`, `feature_names_in_` (if fitted on a DataFrame).
"""),
code(r"""
lr_sk = LinearRegression(fit_intercept=True, copy_X=True, n_jobs=None, positive=False)
lr_sk.fit(X[:, 1:], y)                              # our X without its ones column; sklearn adds the intercept
print("intercept_:", round(lr_sk.intercept_, 6), " coef_:", lr_sk.coef_)
print("rank_:", lr_sk.rank_, " condition number from singular_:", round(lr_sk.singular_.max() / lr_sk.singular_.min(), 2))
print("same as Part 3 from scratch:", np.allclose(np.r_[lr_sk.intercept_, lr_sk.coef_], ols_lstsq(X, y)))
"""),
md(r"""
### 6.2 `statsmodels` OLS

Two equivalent entry points:
- Array API: `sm.OLS(endog=y, exog=X, missing="none", hasconst=None)`. **It does not add an intercept**: wrap your inputs in `sm.add_constant(X)` (forgetting this is the most common statsmodels bug).
- Formula API: `smf.ols("y ~ x1 + x2 + C(lot)", data=df)`. Adds the intercept, one-hot encodes `C(...)` with the first level as reference, supports `x1:x2` (interaction), `x1*x2` (both main effects + interaction) and `I(x**2)` (arithmetic inside the formula).

| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `missing` | what to do with NaN rows | `"drop"` in the array API (formula API already drops) | `"none"` gives NaN results; `"raise"` stops; make the choice visible |
| `hasconst` | tell statsmodels whether $X$ has a constant | `None` (auto-detect) | only matters for unusual designs; it changes how $R^2$ is computed |
| `fit(method=...)` | linear-algebra route | `"pinv"` (default) | SVD-based, robust; `"qr"` is the alternative |
| `fit(cov_type=...)` | how standard errors are computed | `"nonrobust"` if the residual plot is a clean band, otherwise `"HC3"` | HC3 stays valid under heteroscedasticity (4.7); `"cluster"` with `cov_kwds={"groups": lot}` when dies of one lot share errors |

Below is the full summary of the WS-to-FT model; after it, every line is explained.
"""),
code(r"""
res_f = smf.ols("vref_ft_mv ~ vref_ws_mv + iq_ws_ua + ileak_ws_na + temp_c + C(lot)", data=df).fit()
print(res_f.summary())
"""),
md(r"""
**Reading the summary, line by line**

*Top-left block (the setup)*
| Line | Meaning |
|---|---|
| Dep. Variable | the target $y$ |
| Model / Method | OLS fitted by least squares |
| No. Observations | $n$ rows actually used (after dropping NaN) |
| Df Residuals | $n - p$: degrees of freedom left for estimating $\sigma^2$ |
| Df Model | $p - 1$: number of slopes (not counting the intercept) |
| Covariance Type | how SEs were computed (`nonrobust` = $s^2(X^\top X)^{-1}$; `HC3` = sandwich) |

*Top-right block (overall fit)*
| Line | Meaning |
|---|---|
| R-squared / Adj. R-squared | 4.5; adjusted penalises extra columns |
| F-statistic / Prob (F-statistic) | overall test that all slopes are 0; a tiny p only means "better than a flat line" |
| Log-Likelihood | $\ell(\hat\beta, \hat\sigma^2_{MLE})$ from 2.3 |
| AIC / BIC | $-2\ell + 2k$ and $-2\ell + k\log n$ ($k$ = parameters): lower is better when comparing models on the **same** rows (m45) |

*Middle block (one row per coefficient)*
| Column | Meaning |
|---|---|
| coef | $\hat\beta_j$: change in $y$ per unit of $x_j$, **holding the other columns fixed** |
| std err | $\mathrm{SE}(\hat\beta_j)$ from 4.2 |
| t | coef / std err |
| P>\|t\| | two-sided p-value for $H_0: \beta_j = 0$ |
| [0.025 0.975] | 95 % confidence interval |
| `C(lot)[T.B]` | shift of lot B relative to the reference lot A (Treatment coding) |

*Bottom block (residual diagnostics)*
| Line | Meaning | Good value |
|---|---|---|
| Omnibus / Prob(Omnibus) | test of normal residuals from skew and kurtosis | Prob > 0.05 |
| Skew | asymmetry of residuals | near 0 |
| Kurtosis | tail weight (normal = 3) | near 3 |
| Durbin-Watson | correlation of consecutive residuals (in row order) | near 2 (below 1.5: drift / correlated errors) |
| Jarque-Bera (JB) / Prob(JB) | another normality test | Prob > 0.05 |
| Cond. No. | condition number of $X$: large (above ~1e3 to 1e4) warns of collinearity **or simply of unscaled inputs** | here large only because `vref_ws_mv` sits near 1250 and is not centred: the note about "strong multicollinearity" is a false alarm that the VIF (4.8) refutes |
"""),
code(r"""
print("statsmodels params vs our Part 4 table (same model, centred inputs):")
print("slopes equal:", np.allclose(res_f.params[["vref_ws_mv", "iq_ws_ua", "ileak_ws_na", "temp_c"]].to_numpy(), beta[1:5]))
print("std errors equal:", np.allclose(res_f.bse[["vref_ws_mv", "iq_ws_ua", "ileak_ws_na", "temp_c"]].to_numpy(), se[1:5]))
print("robust (HC3) vs classic SE of vref_ws:", round(smf.ols(res_f.model.formula, df).fit(cov_type="HC3").bse["vref_ws_mv"], 5), round(res_f.bse["vref_ws_mv"], 5))
""")]

# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes, each with a check you can run

| Failure | Symptom | Check |
|---|---|---|
| Extrapolation | confident numbers outside the measured range | compare the prediction input with the training range; look at leverage $h_{00}$ of the new point |
| Omitted variable | a coefficient changes when another input is added | refit with / without the suspect; bias = (effect of omitted) x (slope of omitted on kept) |
| Collinearity blow-up | huge SEs, coefficients flip sign between samples | VIF; bootstrap the coefficients |
| Outlier / high leverage | one row moves the line | Cook's distance, studentised residuals, refit without the row |
| Heteroscedasticity | funnel in residuals vs fitted | Breusch-Pagan; HC3 SEs (4.7) |
| Non-linearity | curved residual pattern | residuals vs fitted and vs each input (4.6) |

### 7.1 Extrapolation
Leakage current grows exponentially with temperature. Characterise at 25-85 C only, fit a line, and predict 125 C.
"""),
code(r"""
rng = np.random.default_rng(12)
t_char = np.repeat([25.0, 45.0, 65.0, 85.0], 15)
ileak_c = 0.5 * np.exp((t_char - 25) / 20) + rng.normal(0, 0.15, t_char.size)
fit_lin = sm.OLS(ileak_c, sm.add_constant(t_char)).fit()
x_new = np.array([[1.0, 125.0]])
pr = fit_lin.get_prediction(x_new).summary_frame(alpha=0.05)
true_125 = 0.5 * np.exp(100 / 20)
h_new = (x_new @ np.linalg.inv(fit_lin.model.exog.T @ fit_lin.model.exog) @ x_new.T).item()
print(f"training range {t_char.min():.0f}-{t_char.max():.0f} C; leverage of 125 C point = {h_new:.3f} vs max training leverage {OLSInfluence(fit_lin).hat_matrix_diag.max():.3f}")
print(f"linear prediction at 125 C: {pr['mean'].iloc[0]:.2f} nA, 95 % PI [{pr['obs_ci_lower'].iloc[0]:.2f}, {pr['obs_ci_upper'].iloc[0]:.2f}]  truth {true_125:.2f} nA")
print("R2 of the line on the training data:", round(fit_lin.rsquared, 3), " <- a high R2 does not protect you outside the data")


def extrapolation_flag(X_train, x_new):
    lo, hi = X_train.min(axis=0), X_train.max(axis=0)
    return bool(np.any((x_new < lo) | (x_new > hi)))


print("extrapolation flag for 125 C:", extrapolation_flag(t_char[:, None], np.array([125.0])))
"""),
md(r"""
### 7.2 Omitted-variable bias
If the true model is $y = \beta_1x_1 + \beta_2x_2 + \varepsilon$ and you leave out $x_2$, the slope you get for $x_1$ converges to
$$\beta_1 + \beta_2\,\delta,\qquad \delta = \frac{\mathrm{Cov}(x_1,x_2)}{\mathrm{Var}(x_1)}\ \text{(slope of } x_2 \text{ on } x_1).$$
In the WS data, `iq_ws` rises 0.8 uA per mV of `vref_ws` and affects FT with $\beta_2 = 0.15$, so dropping it inflates the vref slope by about $0.15 \times 0.8 = 0.12$. The coefficient is no longer "the effect of vref"; it now carries part of the iq effect (confounding, PSDS › Ch. 4 › Interpreting the Regression Equation).
"""),
code(r"""
full = smf.ols("vref_ft_mv ~ vref_ws_mv + iq_ws_ua + temp_c + C(lot)", df).fit()
short = smf.ols("vref_ft_mv ~ vref_ws_mv + temp_c + C(lot)", df).fit()
delta = smf.ols("iq_ws_ua ~ vref_ws_mv + temp_c + C(lot)", df).fit().params["vref_ws_mv"]
print(f"vref slope with iq: {full.params['vref_ws_mv']:.4f}   without iq: {short.params['vref_ws_mv']:.4f}")
print(f"predicted biased slope beta1 + beta2*delta = {full.params['vref_ws_mv'] + full.params['iq_ws_ua'] * delta:.4f}")
"""),
md(r"""
### 7.3 Collinearity blow-up
Two sensors reading nearly the same voltage (for example `vref` measured at two pads). Predictions stay fine, but the individual coefficients become meaningless.
"""),
code(r"""
rng = np.random.default_rng(13)
x1 = rng.normal(0, 1, 200)
x2 = x1 + rng.normal(0, 0.02, 200)                      # almost a copy
yc = 1.0 + 2.0 * x1 + rng.normal(0, 0.5, 200)           # only x1 matters
Xc = sm.add_constant(np.column_stack([x1, x2]))
rc = sm.OLS(yc, Xc).fit()
print("VIF of x1, x2:", [round(variance_inflation_factor(Xc, j), 1) for j in (1, 2)])
print("coefficients:", rc.params.round(2), " SEs:", rc.bse.round(2))
boot = np.array([sm.OLS(yc[i], Xc[i]).fit().params for i in (rng.integers(0, 200, 200) for _ in range(200))])
print("bootstrap 5-95 % range of the x1 coefficient:", np.percentile(boot[:, 1], [5, 95]).round(2), "(truth 2.0)")
print("but the sum b1 + b2 is stable:", np.percentile(boot[:, 1] + boot[:, 2], [5, 95]).round(3))
"""),
md(r"""
### 7.4 One outlier with high leverage
A single unit measured at an unusual condition *and* logged wrong can rotate the line. Cook's distance finds it.
"""),
code(r"""
x_o = np.r_[temp, 300.0]                                 # one row at 300 C (a mis-logged handler temperature)
y_o = np.r_[r_meas, 1000.0]                              # and its resistance is ordinary
fit_o = sm.OLS(y_o, sm.add_constant(x_o)).fit()
cook_o = OLSInfluence(fit_o).cooks_distance[0]
print(f"slope without the point {beta_ls[1]:.4f}, with it {fit_o.params[1]:.4f} ohm/C")
print(f"Cook's D of the bad row = {cook_o[-1]:.2f} (flag > 4/n = {4 / x_o.size:.2f}); next largest = {np.sort(cook_o)[-2]:.3f}")
fig, ax = new_figure("One high-leverage outlier rotates the fit", "temperature (C)", "R (ohm)")
ax.scatter(x_o, y_o, s=15)
xx = np.array([-40.0, 300.0])
ax.plot(xx, beta_ls[0] + beta_ls[1] * xx, label="without the point")
ax.plot(xx, fit_o.params[0] + fit_o.params[1] * xx, label="with the point")
ax.legend()
plt.show()
""")]

# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to test data

### 8.1 DAC transfer function: gain error, offset error and INL from the residuals

A 10-bit DAC with $V_{ref} = 2.5$ V has an ideal step of $\mathrm{LSB} = 2.5/1024$ V. Measure the output at every code and fit $v = b_0 + b_1\,\mathrm{code}$:
- **offset error** $= b_0$ (V at code 0, reported in mV);
- **gain error** $= (b_1/\mathrm{LSB}_{ideal} - 1) \times 100\ \%$;
- **INL (best-fit)** at each code $= e_{\mathrm{code}} / b_1$, the residual expressed in LSB of the fitted line. INL *is* the residual plot of this regression;
- **DNL** $= (v_{k+1} - v_k)/b_1 - 1$ (LSB).

The *endpoint* method draws the line through the first and last code instead of least squares; it gives a different offset and a different INL. Always state which definition you use. Here the bow is symmetric, so the best-fit slope is unaffected but its mean (2/3 of the peak) moves into the offset.
"""),
code(r"""
codes, v_dac = dac_transfer(n_bits=10, vref=2.5, gain_err_pct=0.4, offset_mv=3.0, bow_lsb=1.5, noise_lsb=0.15, seed=3)
lsb_ideal = 2.5 / 2 ** 10
Xd = np.column_stack([np.ones(codes.size), codes])
b_dac = ols_lstsq(Xd, v_dac)
inl_bf = (v_dac - Xd @ b_dac) / b_dac[1]
slope_ep = (v_dac[-1] - v_dac[0]) / (codes[-1] - codes[0])
inl_ep = (v_dac - (v_dac[0] + slope_ep * codes)) / slope_ep
dnl = np.diff(v_dac) / b_dac[1] - 1
print(f"best-fit: offset {b_dac[0] * 1e3:.3f} mV, gain error {(b_dac[1] / lsb_ideal - 1) * 100:.4f} %  (truth 3.0 mV + bow mean, 0.4 %)")
print(f"endpoint: offset {v_dac[0] * 1e3:.3f} mV, gain error {(slope_ep / lsb_ideal - 1) * 100:.4f} %")
print(f"max |INL| best-fit {np.abs(inl_bf).max():.3f} LSB, endpoint {np.abs(inl_ep).max():.3f} LSB, max |DNL| {np.abs(dnl).max():.3f} LSB")
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].plot(codes, v_dac, ".", ms=2)
axes[0].plot(codes, Xd @ b_dac, color="C1")
axes[0].set(title="transfer function + best-fit line", xlabel="code", ylabel="V")
axes[1].plot(codes, inl_bf, ".", ms=2, label="best-fit INL")
axes[1].plot(codes, inl_ep, ".", ms=2, label="endpoint INL")
axes[1].set(title="INL = residuals in LSB (a bow)", xlabel="code", ylabel="LSB")
axes[1].legend()
axes[2].plot(codes[:-1], dnl, ".", ms=2)
axes[2].set(title="DNL", xlabel="code", ylabel="LSB")
plt.tight_layout()
plt.show()
"""),
md(r"""
The residual plot is a bow, not a random band: the straight line is the wrong *model of the device*, and the bow is exactly the INL we want to report. Adding the term $u(1-u)$ with $u = \mathrm{code}/\mathrm{code}_{\max}$ models the bow; the remaining residual should be pure measurement noise (0.15 LSB rms in the generator).
"""),
code(r"""
u = codes / codes[-1]
Xq = np.column_stack([np.ones(codes.size), codes, u * (1 - u)])
res_q = sm.OLS(v_dac, Xq).fit()
print(f"bow amplitude estimate: {res_q.params[2] / 4 / lsb_ideal:.3f} LSB peak (truth 1.5), offset {res_q.params[0] * 1e3:.3f} mV (truth 3.0)")
print(f"residual sd after the bow term: {res_q.resid.std(ddof=3) / lsb_ideal:.3f} LSB (truth noise 0.15 LSB)")
"""),
md(r"""
### 8.2 Predicting a final-test parameter from wafer-sort data

Can WS measurements predict the FT reference voltage well enough to (a) catch dies that will fail FT before packaging, or (b) skip an FT insertion? Honest protocol: train on lots A and B, test on lot C that the model never saw; use the **prediction interval** to decide.

Lot C has its own shift, so a model with lot dummies cannot predict it (it never saw a C dummy). That is the realistic situation for a new lot: the lot-to-lot offset becomes part of the error. We compare the error budget explicitly.
"""),
code(r"""
train, test = df[df["lot"] != "C"], df[df["lot"] == "C"]
f_ws = "vref_ft_mv ~ vref_ws_mv + iq_ws_ua + temp_c"
m_ws = smf.ols(f_ws, train).fit()
pred = m_ws.get_prediction(test).summary_frame(alpha=0.05)
err = test["vref_ft_mv"].to_numpy() - pred["mean"].to_numpy()
inside_pi = np.mean((test["vref_ft_mv"] >= pred["obs_ci_lower"]) & (test["vref_ft_mv"] <= pred["obs_ci_upper"]))
print(f"train RMSE {np.sqrt(m_ws.mse_resid):.3f} mV, unseen lot C RMSE {np.sqrt(np.mean(err ** 2)):.3f} mV, mean error (bias) {err.mean():.3f} mV")
print(f"fraction of lot C inside the 95 % PI: {inside_pi:.3f}  <- below 0.95: the new lot has a shift the model has not seen")
lo_lim, hi_lim = 1232.0, 1235.0
p_pass = stats.norm.cdf((hi_lim - pred["mean"]) / np.sqrt(m_ws.scale)) - stats.norm.cdf((lo_lim - pred["mean"]) / np.sqrt(m_ws.scale))
actual_pass = test["vref_ft_mv"].between(lo_lim, hi_lim)
screen = p_pass < 0.01                               # WS screen: reject if predicted P(FT pass) < 1 %
tab = pd.crosstab(pd.Series(np.where(screen, "WS reject", "WS keep"), name="screen"),
                  pd.Series(np.where(actual_pass, "FT pass", "FT fail"), name="FT truth"))
display(tab)
print("overkill (rejected good dies):", int((screen & actual_pass).sum()), " escapes (kept dies that fail FT):", int((~screen & ~actual_pass).sum()))
"""),
md(r"""
Read the table: the screen rejects only dies that really fail (no overkill), but most lot-C failures escape, because the model never saw lot C's -0.4 mV shift. That is the lot-holdout lesson in one table.

**What this result does and does not support.** A WS-based linear model predicts FT vref to within a few tenths of a mV on dies like the training lots. On a new lot it carries an unmodelled lot shift, so its intervals are too narrow there; a screen built on it must be validated per lot, and its overkill and escapes reported, before anyone uses it in production. The model shows association, not cause: the coefficients are meaningful only because the generator is linear and we included the confounder `iq_ws`.

### Summary
- OLS = projection of $y$ onto the column space of $X$; $\hat\beta = (X^\top X)^{-1}X^\top y$, best computed by QR/SVD.
- Same answer from gradient descent and from maximum likelihood with Gaussian noise.
- $\mathrm{Var}(\hat\beta) = \sigma^2(X^\top X)^{-1}$ gives SEs, t-tests and CIs; prediction intervals add $\sigma^2$ for the new part's own noise.
- Look at residuals, VIF, leverage and Cook's distance before trusting any p-value.
- Validate on data the model never saw (a new lot), and never extrapolate silently.

Now open `assignment.ipynb`.
""")]

# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = r"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor, OLSInfluence
from dslearn.data import dac_transfer, ws_ft_params
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m07_linear_regression")
codes, v = dac_transfer(n_bits=10, vref=2.5, gain_err_pct=0.4, offset_mv=3.0, bow_lsb=1.5, noise_lsb=0.15, seed=5)
LSB_IDEAL = 2.5 / 2 ** 10
df = ws_ft_params(n=600, seed=7)
print(df.head())
"""

TASKS = [
    (r"""**Task 1 (OLS from scratch).** Write `ols_fit(X, y)` that returns $\hat\beta$ solving the normal equations $X^\top X\hat\beta = X^\top y$ (Part 2). Use NumPy only (`np.linalg.solve`, `np.linalg.lstsq` or QR). `X` already contains its column of ones.""",
     "def ols_fit(X, y):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def ols_fit(X, y):\n    X = np.asarray(X, dtype=float)\n    y = np.asarray(y, dtype=float)\n    Q, R = np.linalg.qr(X)\n    return np.linalg.solve(R, Q.T @ y)",
     r"""_rng = np.random.default_rng(0)
_A = np.column_stack([np.ones(30), _rng.normal(size=(30, 2))])
_b = _A @ np.array([1.0, -2.0, 0.5]) + _rng.normal(0, 0.1, 30)
check_function("T1 ols_fit", ols_fit, [
    ((np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]]), np.array([1.0, 3.0, 5.0])), np.array([1.0, 2.0])),
    ((_A, _b), np.linalg.lstsq(_A, _b, rcond=None)[0]),
])"""),
    (r"""**Task 2 (DAC gain and offset).** Build the design matrix `X_dac` = [ones, codes] (shape 1024 x 2), fit it with `ols_fit` to the measured voltages `v`, and compute
- `offset_mv` = intercept in mV,
- `gain_err_pct` = $(b_1/\mathrm{LSB}_{ideal} - 1)\times 100$.""",
     "X_dac = None        # YOUR CODE HERE\nbeta_dac = None\noffset_mv = None\ngain_err_pct = None",
     "X_dac = np.column_stack([np.ones(codes.size), codes])\nbeta_dac = ols_fit(X_dac, v)\noffset_mv = beta_dac[0] * 1000\ngain_err_pct = (beta_dac[1] / LSB_IDEAL - 1) * 100",
     r"""_p = np.polyfit(codes, v, 1)
check_array("T2 X_dac", X_dac, np.column_stack([np.ones(codes.size), codes]))
check("T2 offset_mv", offset_mv, _p[1] * 1000, tol=1e-6)
check("T2 gain_err_pct", gain_err_pct, (_p[0] / LSB_IDEAL - 1) * 100, tol=1e-6)"""),
    (r"""**Task 3 (INL from the residuals).** Best-fit INL at each code is the residual divided by the fitted slope: `inl_lsb = (v - X_dac @ beta_dac) / beta_dac[1]`. Also store `inl_max` = the largest absolute INL in LSB.""",
     "inl_lsb = None     # YOUR CODE HERE\ninl_max = None",
     "inl_lsb = (v - X_dac @ beta_dac) / beta_dac[1]\ninl_max = np.abs(inl_lsb).max()",
     r"""_p = np.polyfit(codes, v, 1)
_inl = (v - np.polyval(_p, codes)) / _p[0]
check_array("T3 inl_lsb", inl_lsb, _inl, tol=1e-6)
check("T3 inl_max", inl_max, np.abs(_inl).max(), tol=1e-6)"""),
    (r"""**Task 4 (WS to FT design matrix).** Build `X_ws` with these 7 columns, in this order (centring makes the intercept the FT value of a nominal die at 25 C in lot A):

`[1, vref_ws_mv - 1250, iq_ws_ua - 42, ileak_ws_na, temp_c - 25, lot_B, lot_C]` where `lot_B` is 1.0 if `lot == "B"` else 0.0 (same for C).

Set `y_ws = df["vref_ft_mv"].to_numpy()` and fit `beta_ws = ols_fit(X_ws, y_ws)`.""",
     "X_ws = None        # YOUR CODE HERE\ny_ws = None\nbeta_ws = None",
     "X_ws = np.column_stack([np.ones(len(df)), df['vref_ws_mv'] - 1250, df['iq_ws_ua'] - 42, df['ileak_ws_na'],\n                        df['temp_c'] - 25, (df['lot'] == 'B').astype(float), (df['lot'] == 'C').astype(float)])\ny_ws = df['vref_ft_mv'].to_numpy()\nbeta_ws = ols_fit(X_ws, y_ws)",
     r"""_Xr = np.column_stack([np.ones(len(df)), df["vref_ws_mv"] - 1250, df["iq_ws_ua"] - 42, df["ileak_ws_na"],
                       df["temp_c"] - 25, (df["lot"] == "B").astype(float), (df["lot"] == "C").astype(float)])
_res = sm.OLS(df["vref_ft_mv"].to_numpy(), _Xr).fit()
check_array("T4 X_ws", X_ws, _Xr)
check_array("T4 beta_ws", beta_ws, _res.params, tol=1e-6)"""),
    (r"""**Task 5 (standard errors by hand).** Compute the unbiased noise variance `sigma2_hat` $= \mathrm{RSS}/(n-p)$ and the coefficient standard errors `se_ws` $= \sqrt{\mathrm{diag}\big(\hat\sigma^2 (X^\top X)^{-1}\big)}$ (Part 4.2). The check compares with statsmodels.""",
     "sigma2_hat = None  # YOUR CODE HERE\nse_ws = None",
     "n_ws, k_ws = X_ws.shape\nresid_ws = y_ws - X_ws @ beta_ws\nsigma2_hat = resid_ws @ resid_ws / (n_ws - k_ws)\nse_ws = np.sqrt(sigma2_hat * np.diag(np.linalg.inv(X_ws.T @ X_ws)))",
     r"""check("T5 sigma2_hat", sigma2_hat, _res.scale, tol=1e-6)
check_array("T5 se_ws", se_ws, _res.bse, tol=1e-6)"""),
    (r"""**Task 6 (t-statistics and p-values).** `t_ws` = coefficient / SE and `p_ws` = two-sided p-value with $n-p$ degrees of freedom (`stats.t.sf`).""",
     "t_ws = None        # YOUR CODE HERE\np_ws = None",
     "t_ws = beta_ws / se_ws\np_ws = 2 * stats.t.sf(np.abs(t_ws), df=X_ws.shape[0] - X_ws.shape[1])",
     r"""check_array("T6 t_ws", t_ws, _res.tvalues, tol=1e-6)
check_array("T6 p_ws", p_ws, _res.pvalues, tol=1e-6)"""),
    (r"""**Task 7 ($R^2$, adjusted $R^2$, F).** Compute `r2`, `r2_adj` and the overall F-statistic `f_stat` from RSS and TSS (Part 4.5).""",
     "r2 = None          # YOUR CODE HERE\nr2_adj = None\nf_stat = None",
     "rss_ws = np.sum((y_ws - X_ws @ beta_ws) ** 2)\ntss_ws = np.sum((y_ws - y_ws.mean()) ** 2)\nn_ws, k_ws = X_ws.shape\nr2 = 1 - rss_ws / tss_ws\nr2_adj = 1 - (rss_ws / (n_ws - k_ws)) / (tss_ws / (n_ws - 1))\nf_stat = ((tss_ws - rss_ws) / (k_ws - 1)) / (rss_ws / (n_ws - k_ws))",
     r"""check("T7 r2", r2, _res.rsquared, tol=1e-6)
check("T7 r2_adj", r2_adj, _res.rsquared_adj, tol=1e-6)
check("T7 f_stat", f_stat, _res.fvalue, tol=1e-6)"""),
    (r"""**Task 8 (confidence interval).** `ci_vref` = the 95 % CI `[low, high]` of the `vref_ws` coefficient (column 1), using $t_{0.975,\,n-p}$.""",
     "ci_vref = None     # YOUR CODE HERE",
     "_tc = stats.t.ppf(0.975, X_ws.shape[0] - X_ws.shape[1])\nci_vref = np.array([beta_ws[1] - _tc * se_ws[1], beta_ws[1] + _tc * se_ws[1]])",
     r"""check_array("T8 ci_vref", ci_vref, _res.conf_int(alpha=0.05)[1], tol=1e-6)"""),
    (r"""**Task 9 (CI vs PI for one new die).** A new die from lot B has `vref_ws = 1251 mV`, `iq_ws = 42.5 uA`, `ileak_ws = 1.0 nA` and is tested at 125 C, so `x0 = [1, 1.0, 0.5, 1.0, 100.0, 1.0, 0.0]`. Compute `yhat0`, the 95 % **confidence** half-width `ci_half` $= t\,s\sqrt{x_0^\top(X^\top X)^{-1}x_0}$ and the 95 % **prediction** half-width `pi_half` $= t\,s\sqrt{1 + x_0^\top(X^\top X)^{-1}x_0}$ (Part 4.4).""",
     "x0 = np.array([1, 1.0, 0.5, 1.0, 100.0, 1.0, 0.0])\nyhat0 = None       # YOUR CODE HERE\nci_half = None\npi_half = None",
     "x0 = np.array([1, 1.0, 0.5, 1.0, 100.0, 1.0, 0.0])\nyhat0 = x0 @ beta_ws\n_h0 = x0 @ np.linalg.inv(X_ws.T @ X_ws) @ x0\n_tc = stats.t.ppf(0.975, X_ws.shape[0] - X_ws.shape[1])\nci_half = _tc * np.sqrt(sigma2_hat * _h0)\npi_half = _tc * np.sqrt(sigma2_hat * (1 + _h0))",
     r"""_sf = _res.get_prediction(np.array([[1, 1.0, 0.5, 1.0, 100.0, 1.0, 0.0]])).summary_frame(alpha=0.05)
check("T9 yhat0", yhat0, _sf["mean"].iloc[0], tol=1e-6)
check("T9 ci_half", ci_half, (_sf["mean_ci_upper"] - _sf["mean"]).iloc[0], tol=1e-6)
check("T9 pi_half", pi_half, (_sf["obs_ci_upper"] - _sf["mean"]).iloc[0], tol=1e-6)"""),
    (r"""**Task 10 (VIF by hand).** Regress column 2 of `X_ws` (`iq_ws - 42`) on all the other columns (including the ones column), take its $R_j^2$ and return `vif_iq` $= 1/(1-R_j^2)$ (Part 4.8).""",
     "vif_iq = None      # YOUR CODE HERE",
     "_others = np.delete(X_ws, 2, axis=1)\n_xj = X_ws[:, 2]\n_r = _xj - _others @ ols_fit(_others, _xj)\nvif_iq = 1 / (_r @ _r / np.sum((_xj - _xj.mean()) ** 2))",
     r"""check("T10 vif_iq", vif_iq, variance_inflation_factor(_Xr, 2), tol=1e-6)"""),
    (r"""**Task 11 (leverage and Cook's distance).** Compute the leverages `lev` (diagonal of the hat matrix, without building the full 600 x 600 matrix if you can) and Cook's distances `cooks` $= \frac{e_i^2}{p\,s^2}\frac{h_{ii}}{(1-h_{ii})^2}$ (Part 4.9). Then `n_flag` = number of dies with `cooks > 4/n`.""",
     "lev = None         # YOUR CODE HERE\ncooks = None\nn_flag = None",
     "_XtXi = np.linalg.inv(X_ws.T @ X_ws)\nlev = np.einsum('ij,jk,ik->i', X_ws, _XtXi, X_ws)\n_e = y_ws - X_ws @ beta_ws\ncooks = _e ** 2 / (X_ws.shape[1] * sigma2_hat) * lev / (1 - lev) ** 2\nn_flag = int(np.sum(cooks > 4 / X_ws.shape[0]))",
     r"""_inf = OLSInfluence(_res)
check_array("T11 lev", lev, _inf.hat_matrix_diag, tol=1e-6)
check_array("T11 cooks", cooks, _inf.cooks_distance[0], tol=1e-6)
check("T11 n_flag", n_flag, int(np.sum(_inf.cooks_distance[0] > 4 / len(df))))"""),
    (r"""**Task 12 (diagnostic interpretation).** Answer from your results (plot `inl_lsb` against `codes` if you have not yet):
- `ileak_significant`: is the `ileak_ws` coefficient significant at the 5 % level? (`True` / `False`)
- `dac_residual_shape`: which word describes the DAC residuals vs code: `"random"`, `"funnel"` or `"bow"`?
- `collinearity_problem`: is `vif_iq` above the usual alarm level of 5? (`True` / `False`)
- `use_pi_for_limits`: to set an FT guard band for individual dies, should you use the prediction interval (`True`) or the confidence interval (`False`)?""",
     "ileak_significant = None    # YOUR CODE HERE\ndac_residual_shape = None\ncollinearity_problem = None\nuse_pi_for_limits = None",
     "ileak_significant = bool(p_ws[3] < 0.05)\ndac_residual_shape = 'bow'\ncollinearity_problem = bool(vif_iq > 5)\nuse_pi_for_limits = True",
     r"""check("T12 ileak_significant", ileak_significant, False)
check("T12 dac_residual_shape", dac_residual_shape, "bow")
check("T12 collinearity_problem", collinearity_problem, False)
check("T12 use_pi_for_limits", use_pi_for_limits, True)"""),
]


def build(kind: str):
    head = (f"# m07 Linear regression: {kind}\n\n"
            "Data: a 10-bit DAC measured at every code (`codes`, `v` in volts) and 600 dies with wafer-sort "
            "readings and a final-test reference voltage (`df`). Write your code in the cells marked "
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
