"""Generate the m09 logistic regression notebooks (lesson, assignment, solution) with nbformat.

Run: conda run -n ds_learning python scripts/make_m09.py
Idempotent: overwrites the three notebooks in modules/b1_linear/m09_logistic_regression/.
Follows the full 8-part model template (course/module_template.md), same structure as make_m07.py.
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

OUT = Path(__file__).resolve().parent.parent / "modules" / "b1_linear" / "m09_logistic_regression"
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
import statsmodels.formula.api as smf
from scipy import optimize, stats
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (confusion_matrix, roc_curve, roc_auc_score, precision_recall_curve,
                             average_precision_score, log_loss, brier_score_loss, accuracy_score)
from sklearn.calibration import calibration_curve
from statsmodels.tools.sm_exceptions import ConvergenceWarning as SMConvergenceWarning
from dslearn.data import ws_ft_fail
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m09_logistic_regression")
use_style()
np.set_printoptions(precision=4, suppress=True)
pd.set_option("display.precision", 4)
"""

LESSON = []

# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m09 Logistic regression: lesson

**Question the model answers:** *"Given these inputs (wafer-sort readings of a die), what is the **probability** that the outcome is 1 (the die fails final test)?"* A decision (reject or ship) comes afterwards, from that probability and a threshold that you choose from the costs.

Logistic regression is the reference **classifier** of this course, the way m07 was the reference regressor. Its loss (log-loss = cross-entropy) is the loss of every neural-network classifier in Block 5, and its metrics (confusion matrix, ROC, PR, calibration) are used for every classifier after it.

| Part | Content |
|---|---|
| 1 | How it thinks: why a straight line fails for 0/1 data; odds, log-odds and the sigmoid |
| 2 | The math: Bernoulli likelihood, log-loss, gradient, Hessian, Newton = IRLS, separation, softmax |
| 3 | Build it from scratch in NumPy: gradient descent, Newton/IRLS, softmax; matched to statsmodels and sklearn |
| 4 | Statistics: odds ratios, Wald SEs and CIs, likelihood-ratio test, deviance; threshold, confusion matrix, precision/recall, ROC/AUC, PR-AUC, calibration |
| 5 | Data: scaling, skewed inputs, categories, events per variable, class imbalance |
| 6 | Library: `sklearn` `LogisticRegression` (every parameter), the `statsmodels` Logit summary read line by line |
| 7 | Failure modes, each with a check you can run: accuracy paradox, `class_weight` and calibration, separation, threshold leakage |
| 8 | Apply to test data: probability that a die fails FT from WS parameters; overkill vs escapes when choosing the threshold |

**Prerequisites:** m07 (linear model, SEs), m08 (penalties), m04 (likelihood, MLE, Fisher information), m05 (gradient descent, Newton), m06 (cross-entropy).

**References used in this module**
- Practical Statistics for Data Scientists (Bruce, Bruce & Gedeck, 2nd ed.) › Chapter 5. Classification › Logistic Regression › p.226; › Logistic Response Function and Logit › p.226; › Logistic Regression and the GLM › p.228; › Interpreting the Coefficients and Odds Ratios › p.231; › Linear and Logistic Regression: Similarities and Differences › p.232; › Assessing the Model › p.235-237.
- Practical Statistics for Data Scientists › Chapter 6. Statistical Machine Learning › Regularization: Avoiding Overfitting › p.296 (L1 / L2 penalties, reused in 6.1).
"""),
code(SETUP_LESSON)]

# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks

Each die gets a wafer-sort (WS) reference-voltage reading and, later, an FT result: 1 = fail, 0 = pass. Dies with a high vref fail more often. We want $P(\text{fail} \mid \text{vref})$.

**Attempt 1: linear regression on the 0/1 label** (the *linear probability model*). It fits a line through the zeros and ones. Problems: the line goes below 0 and above 1 (not a probability); the noise is not Gaussian or constant-variance (a 0/1 outcome has variance $p(1-p)$); and a few extreme dies tilt the whole line.

**Attempt 2: model the log-odds as a line** (PSDS › Ch. 5 › Logistic Response Function and Logit › p.226). The **odds** of failing are $p/(1-p)$: 0.25 (1 fail per 4 passes) for $p = 0.2$. Odds live on $(0, \infty)$; the **log-odds** (logit) $\log\frac{p}{1-p}$ live on $(-\infty, \infty)$, the natural range of a straight line. So
$$\log\frac{p}{1-p} = \beta_0 + \beta_1 x\quad\Longleftrightarrow\quad p = \sigma(\beta_0 + \beta_1 x) = \frac{1}{1 + e^{-(\beta_0 + \beta_1 x)}}.$$
The **sigmoid** $\sigma$ squeezes any number into $(0,1)$. The model is still linear, but in the log-odds, not in the probability.
"""),
code(r"""
df = ws_ft_fail(n=4000, fail_rate=0.05, seed=0)
display(df.head())
print(f"{len(df)} dies, FT fail rate {df['ft_fail'].mean():.3f}")
x1 = df["vref_ws_mv"].to_numpy() - 1250
y = df["ft_fail"].to_numpy()
lpm = LinearRegression().fit(x1[:, None], y)
logit_1d = sm.Logit(y, sm.add_constant(x1)).fit(disp=0)
xs = np.linspace(x1.min() - 1, x1.max() + 1, 300)
bins = np.linspace(x1.min(), x1.max(), 16)
idx = np.digitize(x1, bins)
centres = [x1[idx == k].mean() for k in np.unique(idx) if np.sum(idx == k) >= 15]
rates = [y[idx == k].mean() for k in np.unique(idx) if np.sum(idx == k) >= 15]
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
axes[0].scatter(x1, y + np.random.default_rng(0).uniform(-0.03, 0.03, y.size), s=3, alpha=0.3, label="dies (jittered 0/1)")
axes[0].plot(centres, rates, "ko", label="observed fail rate per bin")
axes[0].plot(xs, lpm.predict(xs[:, None]), label="linear regression on 0/1")
axes[0].plot(xs, logit_1d.predict(sm.add_constant(xs)), lw=2, label="logistic regression")
axes[0].axhline(0, color="k", lw=0.5)
axes[0].axhline(1, color="k", lw=0.5)
axes[0].set(xlabel="vref_ws - 1250 (mV)", ylabel="P(FT fail)", title="a line leaves [0, 1]; the sigmoid cannot")
axes[0].legend(fontsize=8)
pp = np.linspace(0.001, 0.999, 400)
axes[1].plot(pp, pp / (1 - pp), label="odds p/(1-p)")
axes[1].plot(pp, np.log(pp / (1 - pp)), label="log-odds (logit)")
axes[1].set(ylim=(-7, 10), xlabel="probability p", title="probability -> odds -> log-odds")
axes[1].legend()
plt.tight_layout()
plt.show()
print("linear model predictions at the extremes:", lpm.predict(np.array([[x1.min()], [x1.max()]])).round(3))
"""),
md(r"""
**Key idea to keep:** logistic regression is a linear model for the **log-odds**. Each unit of $x_j$ adds $\beta_j$ to the log-odds, i.e. **multiplies the odds by $e^{\beta_j}$** (the *odds ratio*, Part 4). The probability then follows from the sigmoid, and a decision follows from a threshold you choose.
""")]

# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math, step by step

**Notation.** $X \in \mathbb R^{n\times p}$ with a ones column, $y_i \in \{0,1\}$, linear predictor $\eta_i = x_i^\top\beta$, probability $p_i = \sigma(\eta_i)$.

### 2.1 The sigmoid and its derivative
$\sigma(\eta) = \frac{1}{1+e^{-\eta}}$, $1 - \sigma(\eta) = \frac{e^{-\eta}}{1+e^{-\eta}} = \sigma(-\eta)$, and
$$\sigma'(\eta) = \frac{e^{-\eta}}{(1+e^{-\eta})^2} = \sigma(\eta)\,\big(1 - \sigma(\eta)\big).$$
Inverse: $\eta = \log\frac{p}{1-p}$ (the logit). The derivative $p(1-p)$ is largest at $p = 0.5$: the model learns most from the uncertain dies.

### 2.2 Bernoulli likelihood → log-loss (links to m04 and m06)
Each label is a coin flip with its own probability: $P(y_i \mid x_i) = p_i^{y_i}(1-p_i)^{1-y_i}$ (equal to $p_i$ if $y_i = 1$, to $1-p_i$ if $y_i = 0$). Independent dies:
$$\mathcal L(\beta) = \prod_i p_i^{y_i}(1-p_i)^{1-y_i},\qquad \ell(\beta) = \sum_i \big[y_i\log p_i + (1-y_i)\log(1-p_i)\big].$$
Maximising $\ell$ is minimising the **log-loss** (binary cross-entropy, m06):
$$J(\beta) = -\frac1n\ell(\beta) = -\frac1n\sum_i\big[y_i\log p_i + (1-y_i)\log(1-p_i)\big].$$
It is the average number of nats of "surprise" the model has at the true labels. A confident wrong answer ($p_i = 0.001$ for a die that fails) costs $-\log 0.001 = 6.9$; a hedged one ($p_i = 0.3$) costs 1.2. Least squares is **not** used: there is no closed form and the squared error on probabilities is not convex in $\beta$ (PSDS › Ch. 5 › Linear and Logistic Regression: Similarities and Differences › p.232).

A useful rewrite: $\log p_i = -\log(1+e^{-\eta_i})$ and $\log(1-p_i) = -\eta_i - \log(1+e^{-\eta_i})$, so
$$\ell(\beta) = \sum_i\big[y_i\eta_i - \log(1 + e^{\eta_i})\big]\qquad(\text{compute }\log(1+e^{\eta})\text{ with } \texttt{np.logaddexp(0, eta)}\text{ to avoid overflow}).$$

### 2.3 The gradient, derived
Differentiate one term: $\frac{\partial}{\partial\beta}\big[y_i\eta_i - \log(1+e^{\eta_i})\big] = y_i x_i - \frac{e^{\eta_i}}{1+e^{\eta_i}}x_i = (y_i - p_i)\,x_i$. Summing,
$$\boxed{\nabla\ell = X^\top(y - p),\qquad \nabla J = \frac1n X^\top(p - y)}$$
the **same form as least squares** ($X^\top(\hat y - y)$, m07): inputs times residuals. At the optimum $X^\top(y - p) = 0$. The intercept row gives $\sum_i p_i = \sum_i y_i$: with an intercept, **the average predicted probability equals the observed fail rate** on the training data (calibration-in-the-large; used in Part 7).

### 2.4 The Hessian: the loss is convex
$\frac{\partial p_i}{\partial\beta} = p_i(1-p_i)x_i$ (chain rule with 2.1), so
$$\nabla^2\ell = -\sum_i p_i(1-p_i)\,x_ix_i^\top = -X^\top WX,\qquad W = \mathrm{diag}\big(p_i(1-p_i)\big).$$
For any $v$: $v^\top X^\top WXv = \sum_i p_i(1-p_i)(x_i^\top v)^2 \ge 0$. The log-loss is **convex**, so any local minimum is the global one and Newton's method is safe. $X^\top WX$ is also the **Fisher information** of m04, which gives the standard errors in Part 4.

### 2.5 Newton's method = iteratively reweighted least squares (IRLS)
Newton (m05): $\beta_{\text{new}} = \beta - (\nabla^2\ell)^{-1}\nabla\ell = \beta + (X^\top WX)^{-1}X^\top(y - p)$. Factor out $X^\top W$:
$$\beta_{\text{new}} = (X^\top WX)^{-1}X^\top W\big(X\beta + W^{-1}(y - p)\big) = (X^\top WX)^{-1}X^\top W z,\qquad z = \eta + \frac{y - p}{p(1-p)}.$$
Each Newton step is a **weighted least-squares** fit (m07 with weights $W$) of a *working response* $z$, the linearised log-odds. Recompute $p$, $W$, $z$ and repeat: IRLS. It converges in 5-10 iterations (quadratically near the optimum); this is what R's `glm` and statsmodels do ("Fisher scoring", PSDS › Ch. 5 › Linear and Logistic Regression › p.232).

### 2.6 Separation: when the MLE does not exist
If some line puts every fail on one side and every pass on the other (*complete separation*), making $\beta$ larger always pushes every $p_i$ closer to its label and the likelihood keeps rising toward 1. The MLE is at infinity: coefficients and SEs explode and the optimiser stops on its iteration limit. Common with few fails and many inputs, or with an input that is effectively the FT result. Remedies: a penalty (m08: the default `C=1` of sklearn does exactly this), fewer inputs, more data (Part 7.3).

### 2.7 More than two classes: softmax (multinomial) regression
With $K$ classes (e.g. FT pass / leakage fail / vref fail) give each class its own coefficient vector $\beta_k$ and
$$P(y = k \mid x) = \frac{e^{x^\top\beta_k}}{\sum_{m=1}^K e^{x^\top\beta_m}}\quad(\text{softmax}).$$
Only differences $\beta_k - \beta_m$ are identified (add the same vector to all and nothing changes), so one class is the reference, or a penalty picks a unique solution. With one-hot labels $Y$ ($n\times K$) and probabilities $P$, the log-loss is $-\frac1n\sum_{i,k}Y_{ik}\log P_{ik}$ and its gradient is $\frac1n X^\top(P - Y)$, the same "inputs times residuals" form. $K = 2$ gives back the sigmoid with $\beta = \beta_1 - \beta_0$.
"""),
code(r"""
def sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))           # same as 1/(1+exp(-z)) but never overflows


def neg_loglik(beta, X, y):
    eta = X @ beta
    return -np.sum(y * eta - np.logaddexp(0.0, eta))


X = np.column_stack([np.ones(len(df)), df["vref_ws_mv"] - 1250, df["iq_ws_ua"] - 42, np.log(df["ileak_ws_na"]), df["vos_ws_uv"] / 40])
names = ["const", "vref_ws-1250 (mV)", "iq_ws-42 (uA)", "log ileak_ws", "vos_ws/40 (per 40 uV)"]
b_try = np.array([-3.0, 0.5, 0.1, 1.0, 0.3])
grad_formula = -X.T @ (y - sigmoid(X @ b_try))
eps = 1e-6
grad_numeric = np.array([(neg_loglik(b_try + eps * e, X, y) - neg_loglik(b_try - eps * e, X, y)) / (2 * eps) for e in np.eye(5)])
print("gradient of -loglik: formula", grad_formula.round(4), "\n                     numeric", grad_numeric.round(4))
H_formula = X.T @ (X * (sigmoid(X @ b_try) * (1 - sigmoid(X @ b_try)))[:, None])
print("Hessian eigenvalues (all > 0 => convex):", np.linalg.eigvalsh(H_formula).round(2))
print("sigmoid'(0) =", (sigmoid(1e-6) - sigmoid(-1e-6)) / 2e-6, " = 0.5*(1-0.5) = 0.25")
""")]

# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy only)

Two fitting routes from Part 2: gradient descent on the mean log-loss (on standardised inputs, as in m07 Part 3) and Newton/IRLS (on the raw design; Newton does not care about scaling). Both must reproduce `statsmodels` `Logit` and sklearn `LogisticRegression(C=np.inf)` (no penalty).
"""),
code(r"""
def logistic_gd(X, y, lr=1.0, n_iter=50000, tol=1e-9):
    beta = np.zeros(X.shape[1])
    hist = []
    for _ in range(n_iter):
        p_ = sigmoid(X @ beta)
        grad = X.T @ (p_ - y) / len(y)
        beta -= lr * grad
        hist.append(np.linalg.norm(grad))
        if hist[-1] < tol:
            break
    return beta, np.array(hist)


def logistic_irls(X, y, n_iter=50, tol=1e-12):
    beta = np.zeros(X.shape[1])
    hist = []
    for _ in range(n_iter):
        eta = X @ beta
        p_ = sigmoid(eta)
        w = p_ * (1 - p_)
        z = eta + (y - p_) / w                          # working response
        beta_new = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (w * z))   # weighted least squares
        hist.append(np.max(np.abs(beta_new - beta)))
        beta = beta_new
        if hist[-1] < tol:
            break
    return beta, np.array(hist)


mu_x, sd_x = X[:, 1:].mean(0), X[:, 1:].std(0)
Zs = np.column_stack([np.ones(len(y)), (X[:, 1:] - mu_x) / sd_x])
bz, hist_gd = logistic_gd(Zs, y)
b_gd = np.r_[bz[0] - np.sum(bz[1:] / sd_x * mu_x), bz[1:] / sd_x]        # back to raw units
b_irls, hist_irls = logistic_irls(X, y)
res = sm.Logit(y, X).fit(disp=0)
sk = LogisticRegression(C=np.inf, tol=1e-10, max_iter=10000).fit(X[:, 1:], y)
b_sk = np.r_[sk.intercept_, sk.coef_.ravel()]
display(pd.DataFrame({"gradient descent": b_gd, "Newton / IRLS": b_irls, "statsmodels Logit": res.params,
                      "sklearn C=inf": b_sk}, index=names))
print(f"GD steps: {hist_gd.size}, IRLS iterations: {hist_irls.size}")
print("IRLS == statsmodels:", np.allclose(b_irls, res.params, atol=1e-8), "  GD == IRLS:", np.allclose(b_gd, b_irls, atol=1e-5),
      "  sklearn == IRLS:", np.allclose(b_sk, b_irls, atol=1e-4))
print("score equation at the optimum: sum(p) =", sigmoid(X @ b_irls).sum().round(4), " sum(y) =", y.sum())
fig, ax = new_figure("Convergence: gradient descent vs Newton (IRLS)", "iteration", "size of the step / gradient (log)")
ax.semilogy(hist_gd, label="GD: gradient norm")
ax.semilogy(hist_irls, "o-", label="IRLS: max coefficient change")
ax.set_xscale("log")
ax.legend()
plt.show()
"""),
md(r"""
IRLS needs a handful of iterations, gradient descent needs thousands: Newton uses the curvature (m05). Gradient descent wins only when $p$ is so large that the $p\times p$ Hessian is too expensive, which is the neural-network situation.

**Softmax from scratch.** Three FT outcomes generated from a known softmax model: 0 = pass, 1 = leakage fail, 2 = vref fail. sklearn's multinomial `LogisticRegression` minimises $C\sum_i(\text{log-loss}_i) + \frac12\|W\|^2$ (unpenalised intercepts); we minimise the same objective by gradient descent and compare.
"""),
code(r"""
rng = np.random.default_rng(3)
n3 = 1500
X3 = rng.normal(size=(n3, 2))                          # standardised (vref, log ileak)
W_true = np.array([[0.0, 0.5, 2.5], [0.0, 2.5, 0.3]])  # class 0 (pass) is the reference
b_true = np.array([0.0, -3.0, -3.0])
logits = X3 @ W_true + b_true
P3 = np.exp(logits - logits.max(1, keepdims=True))
P3 /= P3.sum(1, keepdims=True)
y3 = np.array([rng.choice(3, p=pr) for pr in P3])
Y3 = np.eye(3)[y3]
print("class counts (pass, leak fail, vref fail):", np.bincount(y3))


def softmax(S):
    S = S - S.max(axis=1, keepdims=True)              # subtract the row max: same result, no overflow
    E = np.exp(S)
    return E / E.sum(axis=1, keepdims=True)


def softmax_gd(X, Y, C=1.0, lr=0.5, n_iter=20000, tol=1e-10):
    n_obs = len(X)
    W, b = np.zeros((X.shape[1], Y.shape[1])), np.zeros(Y.shape[1])
    for _ in range(n_iter):
        R = softmax(X @ W + b) - Y                        # residuals P - Y
        gW = (C * X.T @ R + W) / n_obs                    # gradient of C*sum(loss) + 0.5||W||^2, scaled by 1/n
        gb = C * R.sum(0) / n_obs
        W -= lr * gW
        b -= lr * gb
        if max(np.abs(gW).max(), np.abs(gb).max()) < tol:
            break
    return W, b


W_gd, b_gd3 = softmax_gd(X3, Y3, C=1.0)
sk3 = LogisticRegression(C=1.0, tol=1e-12, max_iter=10000).fit(X3, y3)
print("max |W ours - sklearn| =", np.abs(W_gd - sk3.coef_.T).max().round(8), "  intercepts:", np.abs(b_gd3 - sk3.intercept_).max().round(8))
print("differences to the reference class (identified), ours:", (W_gd[:, 1:] - W_gd[:, [0]]).round(2).tolist(), " truth:", W_true[:, 1:].tolist())
print("predicted probabilities equal:", np.allclose(softmax(X3 @ W_gd + b_gd3), sk3.predict_proba(X3), atol=1e-6))
""")]

# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. The statistics behind it

### 4.1 Assumptions
| # | Assumption | In words | If it fails |
|---|---|---|---|
| L1 | Linear log-odds | $\log\frac{p}{1-p}$ is linear in the inputs (you may use $\log x$, $x^2$, splines) | biased probabilities; check with binned log-odds plots (5.2) |
| L2 | Independent outcomes | dies fail independently given the inputs | SEs too small when dies of a wafer/lot share a cause; use cluster-robust SEs or lot effects |
| L3 | No perfect separation | no hyperplane splits fails from passes exactly | MLE does not exist (2.6, 7.3) |
| L4 | Enough events | rule of thumb: at least 10-20 **fails** per estimated coefficient | unstable, biased-away-from-zero coefficients |
| L5 | No severe collinearity | as in m07 | large SEs, sign flips |

No normality and no constant variance are assumed: the Bernoulli distribution fixes the variance at $p(1-p)$.

### 4.2 Coefficients as odds ratios
With $\eta = \beta_0 + \beta_1x_1 + \dots$, raising $x_j$ by one unit with the others fixed adds $\beta_j$ to the log-odds, so
$$\frac{\text{odds}(x_j + 1)}{\text{odds}(x_j)} = e^{\beta_j}\qquad(\text{the odds ratio, PSDS › Ch. 5 › Interpreting the Coefficients and Odds Ratios › p.231}).$$
For $\Delta$ units it is $e^{\beta_j\Delta}$. For an input entered as $\log x$, doubling $x$ multiplies the odds by $e^{\beta_j\log 2} = 2^{\beta_j}$. The odds ratio is constant; the change in **probability** is not: it is $\approx \beta_j\,p(1-p)$ per unit (largest at $p = 0.5$, tiny when $p$ is near 0 or 1). When $p$ is small (rare fails), odds $\approx p$, so an odds ratio of 2 roughly doubles the fail rate.

### 4.3 Wald standard errors, z-tests and confidence intervals
From m04, the MLE is approximately normal with covariance equal to the inverse Fisher information:
$$\widehat{\mathrm{Var}}(\hat\beta) = (X^\top \hat WX)^{-1},\qquad \mathrm{SE}_j = \sqrt{[(X^\top\hat WX)^{-1}]_{jj}},\qquad z_j = \hat\beta_j/\mathrm{SE}_j \sim \mathcal N(0,1)\ \text{under}\ H_0.$$
There is no $\sigma^2$ to estimate (unlike m07), so the reference distribution is the normal, not $t$. 95 % CI for $\beta_j$: $\hat\beta_j \pm 1.96\,\mathrm{SE}_j$; for the odds ratio, exponentiate both ends: $[e^{\hat\beta_j - 1.96\mathrm{SE}_j}, e^{\hat\beta_j + 1.96\mathrm{SE}_j}]$ (asymmetric around $e^{\hat\beta_j}$).

### 4.4 Deviance, likelihood-ratio test and pseudo-$R^2$
- **Deviance** $D = -2\ell(\hat\beta)$ (for 0/1 data), the analogue of the RSS (PSDS › Ch. 5 › Linear and Logistic Regression › p.232). Null deviance $D_0$: intercept-only model.
- **Likelihood-ratio test** of $q$ coefficients: $D_{\text{reduced}} - D_{\text{full}} \sim \chi^2_q$ under $H_0$. More reliable than Wald when coefficients are large or $n$ small.
- **McFadden pseudo-$R^2$** $= 1 - \ell(\hat\beta)/\ell_0$. Not a fraction of variance; 0.2-0.4 is already a good classifier.
- AIC $= D + 2p$.
"""),
code(r"""
p_hat = sigmoid(X @ b_irls)
w_hat = p_hat * (1 - p_hat)
cov = np.linalg.inv(X.T @ (X * w_hat[:, None]))
se = np.sqrt(np.diag(cov))
z = b_irls / se
pval = 2 * stats.norm.sf(np.abs(z))
ll_full = -neg_loglik(b_irls, X, y)
ll_null = np.sum(y * np.log(y.mean()) + (1 - y) * np.log(1 - y.mean()))
tab = pd.DataFrame({"coef": b_irls, "se": se, "z": z, "p": pval, "odds ratio": np.exp(b_irls),
                    "OR ci_lo": np.exp(b_irls - 1.96 * se), "OR ci_hi": np.exp(b_irls + 1.96 * se)}, index=names)
display(tab)
print("SEs == statsmodels:", np.allclose(se, res.bse), "  p == statsmodels:", np.allclose(pval, res.pvalues))
print(f"log-lik {ll_full:.3f} (sm {res.llf:.3f}), null {ll_null:.3f} (sm {res.llnull:.3f}), McFadden R2 {1 - ll_full / ll_null:.4f} (sm {res.prsquared:.4f})")
res_red = sm.Logit(y, np.delete(X, 2, axis=1)).fit(disp=0)          # drop iq_ws
lr_stat = 2 * (res.llf - res_red.llf)
print(f"LR test of iq_ws: chi2 = {lr_stat:.3f}, p = {stats.chi2.sf(lr_stat, 1):.3f}   (Wald p = {pval[2]:.3f})")
tc = df.attrs["true_coef"]
print("truth: vref", round(tc["vref_ws_mv"], 4), " iq 0  log ileak", round(tc["log_ileak"], 4), " vos/40", round(tc["vos_ws_uv"] * 40, 4))
print(f"reading: +1 mV of WS vref multiplies the odds of an FT fail by {np.exp(b_irls[1]):.2f}; doubling the leakage by {2 ** b_irls[3]:.2f}")
"""),
md(r"""
### 4.5 From probability to decision: threshold and confusion matrix
The model outputs $\hat p_i$. A decision needs a **threshold** $t$: reject the die at WS if $\hat p_i \ge t$. The default $t = 0.5$ is the right choice only if a missed fail and a wrongly rejected good die cost the same and the probabilities are calibrated. Write the 2 x 2 table, with "positive" = predicted fail:

| | truly fails FT (1) | truly passes FT (0) |
|---|---|---|
| **rejected** ($\hat p \ge t$) | TP (caught) | FP = **overkill** (good die thrown away) |
| **kept** ($\hat p < t$) | FN = **escape** (bad die shipped to FT / customer) | TN |

- **Recall** (sensitivity, fail *capture*) $= \mathrm{TP}/(\mathrm{TP}+\mathrm{FN})$: fraction of the bad dies we catch.
- **Precision** $= \mathrm{TP}/(\mathrm{TP}+\mathrm{FP})$: fraction of the rejected dies that really were bad.
- **Specificity** $= \mathrm{TN}/(\mathrm{TN}+\mathrm{FP})$; **false-positive rate** $= 1 -$ specificity = overkill rate among good dies.
- **Accuracy** $= (\mathrm{TP}+\mathrm{TN})/n$: misleading with 5 % fails, since "ship everything" already scores 95 % (Part 7.1).

**Cost-optimal threshold.** If an escape costs $c_{FN}$ and an overkill costs $c_{FP}$, rejecting a die with probability $p$ costs $(1-p)c_{FP}$ in expectation and keeping it costs $p\,c_{FN}$. Reject when $p\,c_{FN} > (1-p)c_{FP}$:
$$t^* = \frac{c_{FP}}{c_{FP} + c_{FN}}.$$
An escape 20 times as expensive as an overkill gives $t^* = 1/21 \approx 0.048$. This needs **calibrated** probabilities (4.8).

### 4.6 ROC curve and AUC
Sweep $t$ from 1 down to 0 and plot recall (TPR) against the false-positive rate. The area under it, **AUC**, has a clean meaning: the probability that a randomly chosen failing die gets a higher $\hat p$ than a randomly chosen passing die (the Mann-Whitney statistic):
$$\mathrm{AUC} = \frac{1}{n_1 n_0}\sum_{i: y_i=1}\sum_{k: y_k=0}\Big[\mathbb 1(\hat p_i > \hat p_k) + \tfrac12\mathbb 1(\hat p_i = \hat p_k)\Big] = \frac{R_1 - n_1(n_1+1)/2}{n_1n_0},$$
with $R_1$ the sum of the ranks of the failing dies. AUC judges the **ranking** only: it does not depend on the threshold and is unchanged by any monotone transform of $\hat p$ (so it cannot detect miscalibration).

### 4.7 Precision-recall curve and PR-AUC
With rare fails the ROC can look excellent while precision is poor, because the FPR divides by the huge number of good dies. The **PR curve** (precision vs recall) shows what fraction of the rejects are real. Its summary, **average precision** $\mathrm{AP} = \sum_k (R_k - R_{k-1})P_k$, has baseline = the fail rate (a random ranking), not 0.5.

### 4.8 Calibration
A model is calibrated if, among dies given $\hat p \approx 0.2$, about 20 % fail. Check with a **reliability diagram**: bin $\hat p$, plot the mean $\hat p$ against the observed fail rate per bin; the diagonal is perfect. The **Brier score** $\frac1n\sum(\hat p_i - y_i)^2$ and the log-loss measure ranking and calibration together. Maximum-likelihood logistic regression is calibrated on its training data by construction (score equation, 2.3), *if* the model form is right.
"""),
code(r"""
t = 0.5
pred = (p_hat >= t).astype(int)
tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
print(f"threshold {t}: TP {tp}  FP (overkill) {fp}  FN (escapes) {fn}  TN {tn}")
print(f"recall {tp / (tp + fn):.3f}, precision {tp / (tp + fp):.3f}, accuracy {(tp + tn) / len(y):.4f} (ship-everything accuracy {1 - y.mean():.4f})")
order = np.argsort(-p_hat)                         # ROC by hand: sort by decreasing probability
tpr_h = np.r_[0, np.cumsum(y[order]) / y.sum()]
fpr_h = np.r_[0, np.cumsum(1 - y[order]) / (1 - y).sum()]
auc_trap = np.trapezoid(tpr_h, fpr_h)
ranks = stats.rankdata(p_hat)
auc_rank = (ranks[y == 1].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (1 - y).sum())
print(f"AUC: trapezoid {auc_trap:.5f}, rank formula {auc_rank:.5f}, sklearn {roc_auc_score(y, p_hat):.5f}")
prec_h = np.cumsum(y[order]) / np.arange(1, len(y) + 1)
ap_h = np.sum(np.diff(np.r_[0, tpr_h[1:]]) * prec_h)
print(f"average precision: by hand {ap_h:.5f}, sklearn {average_precision_score(y, p_hat):.5f}, baseline (fail rate) {y.mean():.3f}")
print(f"log-loss {log_loss(y, p_hat):.4f}, Brier {brier_score_loss(y, p_hat):.4f}")
fr, tr_, _ = roc_curve(y, p_hat)
pr_p, pr_r, _ = precision_recall_curve(y, p_hat)
frac_pos, mean_pred = calibration_curve(y, p_hat, n_bins=10, strategy="quantile")
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
axes[0].plot(fr, tr_, label=f"ROC, AUC = {auc_rank:.3f}")
axes[0].plot([0, 1], [0, 1], "k:", label="random")
axes[0].plot(fp / (fp + tn), tp / (tp + fn), "ro", label="t = 0.5")
axes[0].set(xlabel="false-positive rate (overkill among good dies)", ylabel="recall (fail capture)", title="ROC")
axes[0].legend()
axes[1].plot(pr_r, pr_p, label=f"PR, AP = {ap_h:.3f}")
axes[1].axhline(y.mean(), color="k", ls=":", label="random = fail rate")
axes[1].plot(tp / (tp + fn), tp / (tp + fp), "ro", label="t = 0.5")
axes[1].set(xlabel="recall", ylabel="precision", title="precision-recall")
axes[1].legend()
axes[2].plot(mean_pred, frac_pos, "o-", label="model")
axes[2].plot([0, 1], [0, 1], "k:", label="perfect")
axes[2].set(xscale="log", yscale="log", xlabel="mean predicted P(fail) in bin", ylabel="observed fail rate", title="reliability diagram (deciles)")
axes[2].legend()
plt.tight_layout()
plt.show()
""")]

# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data: what logistic regression needs and how to prepare it

| Need | Why | What to do |
|---|---|---|
| Binary target coded 0/1 | the Bernoulli likelihood | define "1" = the event you want to catch (FT fail), state it |
| Linear log-odds in each input | assumption L1 | transform skewed inputs (`log` of leakage), add splines / bins if the binned log-odds curve bends (5.2) |
| Enough **fails** | the information is in the rare class | at least 10-20 fails per coefficient; otherwise penalise (C) or use fewer inputs |
| Standardised inputs **if penalised** | as in m08, the penalty depends on units; sklearn penalises by default (`C=1`) | `StandardScaler` in a `Pipeline` |
| Numeric inputs | $X\beta$ | one-hot encode categories; a lot with zero fails gives separation for its dummy |
| No missing values | the solvers need every cell | impute inside the pipeline; a "test skipped" flag can be very predictive (and leaky, if skipping was caused by an FT event) |
| A split that mirrors use | a new lot is what production sends | hold out whole lots; `StratifiedKFold` keeps the fail rate equal across folds |

### 5.1 Scaling
For unpenalised MLE, scaling only changes the unit of the coefficients. For sklearn's default (`C=1`, L2 penalty) it changes the fit, and for the `lbfgs` solver it also changes the speed of convergence. Always scale inside a pipeline.
"""),
code(r"""
Xraw4 = df[["vref_ws_mv", "iq_ws_ua", "ileak_ws_na", "vos_ws_uv"]].assign(ileak_ws_na=np.log(df["ileak_ws_na"])).to_numpy()
raw_c1 = LogisticRegression(C=0.01, max_iter=10000).fit(Xraw4, y)
std_c1 = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=10000)).fit(Xraw4, y)
cmp_ = pd.DataFrame({"raw units, C=0.01": raw_c1.coef_.ravel(), "standardised, C=0.01 (back to raw units)": std_c1[-1].coef_.ravel() / std_c1[0].scale_,
                     "unpenalised MLE": b_irls[1:] / np.r_[1, 1, 1, 1 / 40]}, index=["vref_ws_mv", "iq_ws_ua", "log ileak", "vos_ws_uv"])
display(cmp_.round(4))
print("with a strong penalty the raw-unit fit crushes vref (spread 1.5 mV) and hands its effect to the correlated decoy iq;")
print("vos (spread 40 uV) needs only a tiny raw coefficient and is barely shrunk. Standardised: same footing for all inputs.")
"""),
md(r"""
### 5.2 Is the log-odds linear? The binned log-odds plot
Bin one input into deciles, compute the observed fail rate per bin, convert to log-odds and plot against the bin mean. A straight line supports L1. Leakage is log-normal: raw leakage gives a bent curve, $\log$(leakage) a straight one (the generator is linear in $\log$ leakage).
"""),
code(r"""
def binned_logodds(x, yv, n_bins=10):
    q = np.quantile(x, np.linspace(0, 1, n_bins + 1))
    k = np.clip(np.searchsorted(q, x, side="right") - 1, 0, n_bins - 1)
    xm = np.array([x[k == i].mean() for i in range(n_bins)])
    r = np.array([(yv[k == i].sum() + 0.5) / ((k == i).sum() + 1.0) for i in range(n_bins)])   # +0.5/+1 avoids log(0)
    return xm, np.log(r / (1 - r))


fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, xv, lab in [(axes[0], df["ileak_ws_na"].to_numpy(), "ileak_ws (nA)"), (axes[1], np.log(df["ileak_ws_na"].to_numpy()), "log ileak_ws")]:
    xm, lo = binned_logodds(xv, y)
    ax.plot(xm, lo, "o-")
    ax.set(xlabel=lab, ylabel="observed log-odds of FT fail", title=f"binned log-odds vs {lab}")
plt.tight_layout()
plt.show()
"""),
md(r"""
### 5.3 Class imbalance
5 % fails is normal on a mature product; 0.1 % is not unusual. Imbalance by itself does **not** bias the MLE probabilities; it makes them noisier (few events) and makes accuracy useless as a metric. The options:
1. **Keep the data, move the threshold** (cost-based $t^*$, 4.5). Probabilities stay calibrated. This is the default recommendation.
2. **Reweight** (`class_weight="balanced"`: each fail counts $n/(2n_1)$ times). The ranking (AUC) barely changes, but the probabilities are inflated toward 0.5 (Part 7.2): you must not read them as fail rates without correcting.
3. **Resample** (undersample passes / oversample fails): same effect as reweighting, plus noise. Rarely needed for logistic regression (m42 covers it in depth).
""")]

# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library versions: scikit-learn and statsmodels

### 6.1 `sklearn.linear_model.LogisticRegression` (sklearn 1.9)

sklearn minimises $\;C\sum_i \text{log-loss}_i + \frac{1-\rho}{2}\|\beta\|_2^2 + \rho\|\beta\|_1\;$ with $\rho$ = `l1_ratio` and the intercept never penalised. **`C` is the inverse of the penalty strength** ($C = 1/\lambda$): small `C` = strong shrinkage. In sklearn 1.8+ the old `penalty=` argument is deprecated: choose the penalty with `l1_ratio` and switch it off with `C=np.inf`.

| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `C` | inverse penalty strength | `1.0` as a start, then CV over `np.logspace(-3, 3, 13)`; `np.inf` for plain MLE (to match statsmodels) | the default **is** penalised: many people are surprised their "logistic regression" is a ridge-logistic |
| `l1_ratio` | 0 = L2 (ridge-like), 1 = L1 (lasso-like, sparse), between = elastic net | `0.0` | L2 is stable with correlated WS inputs; use 1 or 0.5 when you want selection (m08), with `solver="saga"` or `"liblinear"` |
| `solver` | the optimiser | `"lbfgs"` (default) | quasi-Newton, fast for L2 and multinomial; `"saga"` for L1 / elastic net and huge $n$; `"liblinear"` for small data with L1; `"newton-cholesky"` for many rows, few columns (it is IRLS) |
| `class_weight` | extra weight per class | `None` | `"balanced"` reweights fails by $n/(2n_1)$: same ranking, inflated probabilities (7.2); prefer moving the threshold |
| `max_iter` | iteration limit | `1000` (default 100 is often too small) | a `ConvergenceWarning` means the coefficients are not final |
| `tol` | stopping tolerance | `1e-4` default; `1e-8` when comparing with your own solver | |
| `fit_intercept` | add an unpenalised intercept | `True` | |
| `intercept_scaling` | only for `liblinear` (which penalises a fake intercept column) | `1` | irrelevant for other solvers |
| `warm_start` | start from the previous solution | `False` | useful when looping over `C` |
| `dual` | dual formulation (liblinear, L2) | `False` | only helps when $p \gg n$ |
| `random_state` | seed for `saga` / `liblinear` shuffling | `0` | reproducibility |
| `n_jobs`, `verbose` | parallelism and printing | defaults | |

Multiclass targets are handled with the multinomial (softmax) loss automatically (Part 3); the old `multi_class` argument is gone. Fitted: `coef_` (shape classes x features; 1 x features for binary), `intercept_`, `classes_`, `n_iter_`. Methods: `predict_proba` (use this), `predict` (applies $t = 0.5$: almost never what a test engineer wants), `decision_function` (the log-odds $\eta$).
"""),
code(r"""
grid_C = np.logspace(-3, 3, 13)
skf = StratifiedKFold(5, shuffle=True, random_state=0)
cv_ll = [-cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=1000)), Xraw4, y, cv=skf,
                          scoring="neg_log_loss").mean() for c in grid_C]
fig, ax = new_figure("Choosing C by 5-fold CV log-loss", "C (log) = 1/penalty", "CV log-loss")
ax.semilogx(grid_C, cv_ll, "o-")
plt.show()
print("best C:", grid_C[int(np.argmin(cv_ll))], " (with 4 inputs and 200 fails almost any C >= 0.1 is fine: the penalty matters when p is large)")
l1 = make_pipeline(StandardScaler(), LogisticRegression(C=0.02, l1_ratio=1.0, solver="saga", max_iter=5000, random_state=0)).fit(Xraw4, y)
print("L1 (C=0.02) coefficients per sd:", dict(zip(["vref", "iq", "log ileak", "vos"], l1[-1].coef_.ravel().round(3))), "<- the decoy iq is set to 0")
"""),
md(r"""
### 6.2 `statsmodels` Logit and its summary, line by line

`sm.Logit(endog=y, exog=X)` (add the constant yourself, as in m07) or `smf.logit("ft_fail ~ vref_ws_mv + iq_ws_ua + np.log(ileak_ws_na) + vos_ws_uv", data=df)`. `fit(method="newton")` is the default (Newton = IRLS, Part 2.5); `disp=0` silences the iteration log; `fit(cov_type="cluster", cov_kwds={"groups": ...})` for dies that share a wafer or lot. Unpenalised: use it for **explanation** (SEs, p-values, CIs); use sklearn for prediction pipelines.
"""),
code(r"""
res_f = smf.logit("ft_fail ~ vref_ws_mv + iq_ws_ua + np.log(ileak_ws_na) + vos_ws_uv", data=df).fit(disp=0)
print(res_f.summary())
print("odds ratios with 95 % CI:")
display(np.exp(pd.concat([res_f.params, res_f.conf_int()], axis=1)).set_axis(["OR", "2.5 %", "97.5 %"], axis=1))
"""),
md(r"""
**Reading the summary**

*Top block*
| Line | Meaning |
|---|---|
| Dep. Variable / No. Observations | target and $n$ used |
| Model / Method | Logit fitted by MLE (Newton) |
| Df Residuals / Df Model | $n - p$ and $p - 1$ |
| converged | `True` is required; `False` usually means separation (7.3) or too few iterations |
| Covariance Type | `nonrobust` = $(X^\top WX)^{-1}$ (4.3) |
| Pseudo R-squ. | McFadden $1 - \ell/\ell_0$ (4.4) |
| Log-Likelihood / LL-Null | $\ell(\hat\beta)$ and the intercept-only $\ell_0$ |
| LLR p-value | likelihood-ratio test that all slopes are 0 ($2(\ell - \ell_0) \sim \chi^2_{p-1}$) |

*Coefficient block*
| Column | Meaning |
|---|---|
| coef | $\hat\beta_j$: change in **log-odds** per unit of $x_j$, others fixed; `np.exp(coef)` is the odds ratio |
| std err | Wald SE from the inverse Fisher information |
| z / P>\|z\| | $z = $ coef / SE and its two-sided normal p-value (normal, not t: no $\sigma$ estimated) |
| [0.025 0.975] | Wald 95 % CI of the coefficient; exponentiate for the odds-ratio CI |
| Intercept | log-odds at all inputs = 0 (here at vref = 0 mV: meaningless unless you centre, m07 Part 5) |

Read it here: vref, log leakage and vos are strongly significant; `iq_ws` is not (it is the decoy; its correlation with vref inflates its SE). +1 mV of WS vref multiplies the odds of an FT fail by about 2.5-3.
""")]

# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes, each with a check you can run

| Failure | Symptom | Check |
|---|---|---|
| Accuracy paradox | 95 % accuracy, zero fails caught | report recall, precision, PR-AUC; compare with "ship everything" (7.1) |
| `class_weight` / resampling miscalibration | mean predicted P(fail) far above the real fail rate | calibration-in-the-large and reliability diagram; correct the intercept (7.2) |
| Separation | huge coefficients and SEs, `converged: False` | look at the coefficient vs `C`; cross-tab each input against y (7.3) |
| Threshold tuned on the test set | optimistic overkill/escape numbers | pick $t$ on training/CV data, evaluate once on the held-out lot (Part 8) |
| Non-linear log-odds | systematic miscalibration in some range | binned log-odds plots (5.2) |
| Distribution shift (new lot) | calibration drifts on a new lot | reliability diagram and observed vs predicted fail rate **per lot** (Part 8) |
| Unpenalised default assumed | sklearn coefficients differ from statsmodels | remember `C=1` is a penalty; use `C=np.inf` to match |

### 7.1 The accuracy paradox
"""),
code(r"""
print(f"ship everything: accuracy {accuracy_score(y, np.zeros_like(y)):.4f}, recall 0.000")
print(f"logistic model at t = 0.5: accuracy {accuracy_score(y, p_hat >= 0.5):.4f}, recall {np.mean(p_hat[y == 1] >= 0.5):.3f}")
print(f"logistic model at t = 0.05: accuracy {accuracy_score(y, p_hat >= 0.05):.4f}, recall {np.mean(p_hat[y == 1] >= 0.05):.3f}  <- lower accuracy, far more useful")
"""),
md(r"""
### 7.2 `class_weight="balanced"` keeps the ranking, breaks the probabilities
Weighting fails by $w_1$ and passes by $w_0$ is (approximately) the same as having $w_1/w_0$ times more fails, which adds $\log(w_1/w_0)$ to the intercept. The fix is to subtract it back (*prior correction*), or simply not to reweight and to move the threshold instead.
"""),
code(r"""
plain = make_pipeline(StandardScaler(), LogisticRegression(C=np.inf, max_iter=1000)).fit(Xraw4, y)
bal = make_pipeline(StandardScaler(), LogisticRegression(C=np.inf, class_weight="balanced", max_iter=1000)).fit(Xraw4, y)
p_plain, p_bal = plain.predict_proba(Xraw4)[:, 1], bal.predict_proba(Xraw4)[:, 1]
w1, w0 = len(y) / (2 * y.sum()), len(y) / (2 * (len(y) - y.sum()))
p_corr = sigmoid(bal.decision_function(Xraw4) - np.log(w1 / w0))
print(f"observed fail rate {y.mean():.4f}; mean predicted: plain {p_plain.mean():.4f}, balanced {p_bal.mean():.4f}, balanced + intercept correction {p_corr.mean():.4f}")
print(f"AUC plain {roc_auc_score(y, p_plain):.4f} vs balanced {roc_auc_score(y, p_bal):.4f} (ranking unchanged)")
print(f"log-loss plain {log_loss(y, p_plain):.4f} vs balanced {log_loss(y, p_bal):.4f} vs corrected {log_loss(y, p_corr):.4f}")
print("slopes per sd, plain   :", plain[-1].coef_.ravel().round(3), " intercept", plain[-1].intercept_.round(3))
print("slopes per sd, balanced:", bal[-1].coef_.ravel().round(3), " intercept", bal[-1].intercept_.round(3), f"(shift log(w1/w0) = {np.log(w1 / w0):.3f})")
print("the intercept moves by about log(w1/w0); the slopes also change somewhat, because reweighting is not an exact prior shift when the model is fitted by MLE")
"""),
md(r"""
### 7.3 Separation
Twenty dies, and the WS leakage reading splits fails from passes perfectly (for example because a WS screen already binned them). The likelihood keeps rising as the slope grows.
"""),
code(r"""
x_sep = np.r_[np.linspace(-2, -0.1, 10), np.linspace(0.1, 2, 10)]
y_sep = (x_sep > 0).astype(int)
with warnings.catch_warnings(record=True) as wlist:
    warnings.simplefilter("always")
    r_sep = sm.Logit(y_sep, sm.add_constant(x_sep)).fit(disp=0, maxiter=100)
print(f"statsmodels: slope {r_sep.params[1]:.1f}, SE {r_sep.bse[1]:.1f}, converged {r_sep.mle_retvals['converged']}, warnings: {[type(w_.message).__name__ for w_ in wlist][:2]}")
for c in [0.1, 1, 10, 100, 1e4]:
    print(f"  sklearn C = {c:>7}: slope {LogisticRegression(C=c, max_iter=10000).fit(x_sep[:, None], y_sep).coef_[0, 0]:8.2f}")
print("the slope grows without limit as the penalty is removed: the MLE does not exist; a penalty (finite C) gives a finite answer")
""")]

# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to test data: probability that a die fails FT, and the WS reject threshold

**Engineering question.** Can WS parameters give each die a probability of failing FT, so that we reject the riskiest dies at WS (saving package + FT cost) without throwing away too many good ones? Protocol:
1. train on lots A, B, C; lot D (vref shifted +1 mV, a lot the model never saw) is the held-out test;
2. choose the threshold on the **training** lots, from the costs: an escape (bad die packaged and tested) costs 20 units, an overkill (good die scrapped at WS) costs 1, so $t^* = 1/21$ (4.5); also report the threshold that captures 90 % of the training fails;
3. on lot D report capture, overkill and escapes, plus calibration (predicted vs observed fail rate).
"""),
code(r"""
dfa = ws_ft_fail(n=8000, fail_rate=0.05, seed=1)
form = "ft_fail ~ vref_ws_mv + iq_ws_ua + np.log(ileak_ws_na) + vos_ws_uv"
train, test = dfa[dfa["lot"] != "D"], dfa[dfa["lot"] == "D"]
m8 = smf.logit(form, data=train).fit(disp=0)
p_tr, p_te = m8.predict(train).to_numpy(), m8.predict(test).to_numpy()
y_tr, y_te = train["ft_fail"].to_numpy(), test["ft_fail"].to_numpy()
t_cost = 1 / (1 + 20)
t_90 = np.sort(p_tr[y_tr == 1])[int(np.floor(0.10 * y_tr.sum()))]     # 90 % of training fails have p >= t_90


def screen_table(p_, y_, thresholds):
    rows = []
    for name, t_ in thresholds:
        rej = p_ >= t_
        rows.append({"threshold": name, "t": t_, "rejected": int(rej.sum()), "capture (recall)": rej[y_ == 1].mean(),
                     "overkill (good dies rejected)": int((rej & (y_ == 0)).sum()), "escapes (bad dies kept)": int((~rej & (y_ == 1)).sum()),
                     "precision": rej[y_ == 1].sum() / max(rej.sum(), 1), "cost (20*esc + 1*ovk)": int(20 * (~rej & (y_ == 1)).sum() + (rej & (y_ == 0)).sum())})
    return pd.DataFrame(rows).set_index("threshold")


ths = [("0.5 (default)", 0.5), ("cost-optimal 1/21", t_cost), ("90 % capture on train", t_90), ("reject nothing", 1.01)]
print(f"lot D: {len(test)} dies, {y_te.sum()} FT fails ({y_te.mean():.3f}); training fail rate {y_tr.mean():.3f}")
display(screen_table(p_te, y_te, ths).round(3))
print(f"lot D AUC {roc_auc_score(y_te, p_te):.3f}, AP {average_precision_score(y_te, p_te):.3f}; mean predicted P(fail) {p_te.mean():.4f} vs observed {y_te.mean():.4f}")
"""),
code(r"""
grid_t = np.linspace(0.005, 0.6, 120)
ovk = [int(((p_te >= t_) & (y_te == 0)).sum()) for t_ in grid_t]
esc = [int(((p_te < t_) & (y_te == 1)).sum()) for t_ in grid_t]
cost = 20 * np.array(esc) + np.array(ovk)
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
axes[0].plot(grid_t, ovk, label="overkill (good dies rejected)")
axes[0].plot(grid_t, esc, label="escapes (bad dies kept)")
axes[0].axvline(t_cost, color="C3", ls="--", label="t* = 1/21 (chosen on costs)")
axes[0].set(xlabel="threshold t", ylabel="dies in lot D", title="the threshold trades overkill against escapes", xscale="log")
axes[0].legend()
axes[1].plot(grid_t, cost, color="C4")
axes[1].axvline(t_cost, color="C3", ls="--")
axes[1].set(xlabel="threshold t", ylabel="20 x escapes + 1 x overkill", title="total cost on lot D", xscale="log")
plt.tight_layout()
plt.show()
per_lot = pd.DataFrame([{"lot": g, "dies": len(d_), "observed fail rate": d_["ft_fail"].mean(), "mean predicted": m8.predict(d_).mean(),
                         "capture at t*": (m8.predict(d_)[d_["ft_fail"] == 1] >= t_cost).mean(),
                         "overkill at t*": int(((m8.predict(d_) >= t_cost) & (d_["ft_fail"] == 0)).sum())} for g, d_ in dfa.groupby("lot")])
display(per_lot.set_index("lot").round(4))
"""),
md(r"""
**How to read it.**
- At the default $t = 0.5$ the screen rejects almost nothing and most fails escape; the cost-based $t^* = 1/21$ catches most fails at the price of an overkill count that the table states explicitly. Neither number is "the" answer: the threshold is a business decision, made from costs, on training data, and verified once on the held-out lot.
- Per lot: lot D is shifted toward higher vref, so it has more fails; because vref is an input, the model *predicts* that higher rate (mean predicted close to observed). A shift in something the model does not see would not be tracked; check this table for every new lot.
- The recipe is the same for any WS-to-FT screen: probability model → calibration check → cost-based threshold → per-lot capture, overkill and escapes.

**What this result does and does not support.** It supports "a 4-parameter logistic model ranks dies by FT-fail risk well (AUC and AP above), and at an escape:overkill cost ratio of 20:1 the WS screen catches most FT fails on a new lot with the overkill shown". It does **not** support using $t = 0.5$, using probabilities from a reweighted model as fail rates, extrapolating to lots whose shift is outside the training range, or reading the coefficients as causes (the decoy `iq_ws` is correlated with vref; its odds ratio is about 1 only because vref is in the model).

### Summary
- Logistic regression = linear model for the log-odds; $p = \sigma(x^\top\beta)$; $e^{\beta_j}$ is an odds ratio.
- Fit by maximum likelihood (log-loss = cross-entropy): gradient $X^\top(p - y)$, Hessian $X^\top WX$; Newton = IRLS; SEs from $(X^\top WX)^{-1}$.
- The threshold is a separate, cost-based decision; judge with recall/precision, ROC-AUC, PR-AUC and calibration, never accuracy alone.
- sklearn's default is penalised (`C=1`); `class_weight` inflates probabilities; separation makes the MLE infinite.

Now open `assignment.ipynb`.
""")]

# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = r"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score, log_loss
from dslearn.data import ws_ft_fail
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m09_logistic_regression")
df = ws_ft_fail(n=3000, fail_rate=0.08, seed=5)
y = df["ft_fail"].to_numpy()
train_mask = (df["lot"] != "D").to_numpy()
print(df.head(), "\nfail rate", y.mean())
"""

TASKS = [
    (r"""**Task 1 (sigmoid and logit).** Write `sigmoid(z)` $= 1/(1+e^{-z})$ and `logit(p)` $= \log\frac{p}{1-p}$ (Part 2.1). Both must work element-wise on arrays.""",
     "def sigmoid(z):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\ndef logit(p):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def sigmoid(z):\n    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))\n\n\ndef logit(p):\n    p = np.asarray(p, dtype=float)\n    return np.log(p / (1 - p))",
     r"""check_function("T1 sigmoid", sigmoid, [(0.0, 0.5), (2.0, 1 / (1 + np.exp(-2.0))), (np.array([-1.0, 0.0, 3.0]), 1 / (1 + np.exp(-np.array([-1.0, 0.0, 3.0]))))])
check_function("T1 logit", logit, [(0.5, 0.0), (0.2, np.log(0.25)), (np.array([0.1, 0.9]), np.array([np.log(1 / 9), np.log(9)]))])
check("T1 logit inverts sigmoid", float(logit(sigmoid(1.7))), 1.7)"""),
    (r"""**Task 2 (design matrix).** Build `X` with 5 columns in this order: `[1, vref_ws_mv - 1250, iq_ws_ua - 42, log(ileak_ws_na), vos_ws_uv / 40]` (centring makes the intercept the log-odds of a nominal die).""",
     "X = None           # YOUR CODE HERE",
     "X = np.column_stack([np.ones(len(df)), df['vref_ws_mv'] - 1250, df['iq_ws_ua'] - 42, np.log(df['ileak_ws_na']), df['vos_ws_uv'] / 40])",
     r"""_X = np.column_stack([np.ones(len(df)), df["vref_ws_mv"] - 1250, df["iq_ws_ua"] - 42, np.log(df["ileak_ws_na"]), df["vos_ws_uv"] / 40])
check_array("T2 X", X, _X)"""),
    (r"""**Task 3 (log-loss and its gradient).** Write `mean_log_loss(beta, X, y)` $= -\frac1n\sum[y\log p + (1-y)\log(1-p)]$ and `grad_log_loss(beta, X, y)` $= \frac1n X^\top(p - y)$ (Part 2.2-2.3).""",
     "def mean_log_loss(beta, X, y):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\ndef grad_log_loss(beta, X, y):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def mean_log_loss(beta, X, y):\n    eta = X @ beta\n    return np.mean(np.logaddexp(0.0, eta) - y * eta)\n\n\ndef grad_log_loss(beta, X, y):\n    return X.T @ (sigmoid(X @ beta) - y) / len(y)",
     r"""_b = np.array([-2.5, 0.4, 0.1, 0.8, 0.2])
_p = 1 / (1 + np.exp(-(_X @ _b)))
check("T3 mean_log_loss", mean_log_loss(_b, _X, y), log_loss(y, _p), tol=1e-8)
_num = np.array([(mean_log_loss(_b + 1e-6 * e, _X, y) - mean_log_loss(_b - 1e-6 * e, _X, y)) / 2e-6 for e in np.eye(5)])
check_array("T3 grad_log_loss vs numerical derivative", grad_log_loss(_b, _X, y), _num, tol=1e-5)"""),
    (r"""**Task 4 (Newton / IRLS from scratch).** Write `fit_irls(X, y, n_iter=50, tol=1e-10)` returning $\hat\beta$: repeat $p = \sigma(X\beta)$, $W = p(1-p)$, $\beta \leftarrow \beta + (X^\top WX)^{-1}X^\top(y - p)$ until the largest change is below `tol` (Part 2.5). Then `beta_hat = fit_irls(X, y)` on **all** dies.""",
     "def fit_irls(X, y, n_iter=50, tol=1e-10):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nbeta_hat = None",
     "def fit_irls(X, y, n_iter=50, tol=1e-10):\n    beta = np.zeros(X.shape[1])\n    for _ in range(n_iter):\n        p = sigmoid(X @ beta)\n        w = p * (1 - p)\n        step = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (y - p))\n        beta = beta + step\n        if np.max(np.abs(step)) < tol:\n            break\n    return beta\n\n\nbeta_hat = fit_irls(X, y)",
     r"""_res = sm.Logit(y, _X).fit(disp=0)
check_array("T4 beta_hat", beta_hat, _res.params, tol=1e-6)"""),
    (r"""**Task 5 (Wald inference).** From `beta_hat` compute `se` $= \sqrt{\mathrm{diag}((X^\top WX)^{-1})}$, `z_stat` and two-sided normal `p_val` (Part 4.3).""",
     "se = None          # YOUR CODE HERE\nz_stat = None\np_val = None",
     "_p = sigmoid(X @ beta_hat)\nse = np.sqrt(np.diag(np.linalg.inv(X.T @ (X * (_p * (1 - _p))[:, None]))))\nz_stat = beta_hat / se\np_val = 2 * stats.norm.sf(np.abs(z_stat))",
     r"""check_array("T5 se", se, _res.bse, tol=1e-6)
check_array("T5 z_stat", z_stat, _res.tvalues, tol=1e-6)
check_array("T5 p_val", p_val, _res.pvalues, tol=1e-6)"""),
    (r"""**Task 6 (odds ratios).** Compute `or_vref` = the odds ratio for +1 mV of WS vref, `or_vref_ci` = its 95 % Wald CI `[low, high]` (exponentiate $\hat\beta \pm 1.96\,\mathrm{SE}$, use `stats.norm.ppf(0.975)`), and `or_leak_double` = the odds ratio for a **doubling** of the leakage current (column 3 is log leakage, Part 4.2).""",
     "or_vref = None     # YOUR CODE HERE\nor_vref_ci = None\nor_leak_double = None",
     "_zc = stats.norm.ppf(0.975)\nor_vref = np.exp(beta_hat[1])\nor_vref_ci = np.exp(np.array([beta_hat[1] - _zc * se[1], beta_hat[1] + _zc * se[1]]))\nor_leak_double = np.exp(beta_hat[3] * np.log(2))",
     r"""check("T6 or_vref", or_vref, np.exp(_res.params[1]))
check_array("T6 or_vref_ci", or_vref_ci, np.exp(_res.conf_int(alpha=0.05)[1]))
check("T6 or_leak_double", or_leak_double, 2 ** _res.params[3])"""),
    (r"""**Task 7 (held-out lot and the confusion matrix).** Refit with `fit_irls` on the training lots only (`train_mask`: lots A-C) to get `beta_train`, compute `p_test` = predicted P(fail) for lot D, and at threshold 0.5 the counts `tn, fp, fn, tp` (positive = predicted fail).""",
     "beta_train = None  # YOUR CODE HERE\np_test = None\ntn = fp = fn = tp = None",
     "beta_train = fit_irls(X[train_mask], y[train_mask])\np_test = sigmoid(X[~train_mask] @ beta_train)\ny_test = y[~train_mask]\n_pr = p_test >= 0.5\ntp = int(np.sum(_pr & (y_test == 1)))\nfp = int(np.sum(_pr & (y_test == 0)))\nfn = int(np.sum(~_pr & (y_test == 1)))\ntn = int(np.sum(~_pr & (y_test == 0)))",
     r"""_rt = sm.Logit(y[train_mask], _X[train_mask]).fit(disp=0)
_pt = _rt.predict(_X[~train_mask])
_yt = y[~train_mask]
check_array("T7 p_test", p_test, _pt, tol=1e-6)
_cm = confusion_matrix(_yt, (_pt >= 0.5).astype(int)).ravel()
check_array("T7 [tn, fp, fn, tp]", np.array([tn, fp, fn, tp]), _cm)"""),
    (r"""**Task 8 (a lower threshold).** At threshold `t = 0.1` on lot D compute `recall_01`, `precision_01`, `overkill_01` (good dies rejected) and `escapes_01` (failing dies kept).""",
     "recall_01 = None   # YOUR CODE HERE\nprecision_01 = None\noverkill_01 = None\nescapes_01 = None",
     "_r = p_test >= 0.1\nrecall_01 = _r[y_test == 1].mean()\nprecision_01 = _r[y_test == 1].sum() / _r.sum()\noverkill_01 = int(np.sum(_r & (y_test == 0)))\nescapes_01 = int(np.sum(~_r & (y_test == 1)))",
     r"""_tn, _fp, _fn, _tp = confusion_matrix(_yt, (_pt >= 0.1).astype(int)).ravel()
check("T8 recall_01", recall_01, _tp / (_tp + _fn))
check("T8 precision_01", precision_01, _tp / (_tp + _fp))
check("T8 overkill_01", overkill_01, _fp)
check("T8 escapes_01", escapes_01, _fn)"""),
    (r"""**Task 9 (AUC by hand).** Compute `auc_test` on lot D with the rank formula $\big(R_1 - n_1(n_1+1)/2\big)/(n_1n_0)$, where $R_1$ is the sum of the ranks (`stats.rankdata`) of the failing dies (Part 4.6).""",
     "auc_test = None    # YOUR CODE HERE",
     "_rk = stats.rankdata(p_test)\n_n1 = y_test.sum()\n_n0 = len(y_test) - _n1\nauc_test = (_rk[y_test == 1].sum() - _n1 * (_n1 + 1) / 2) / (_n1 * _n0)",
     r"""check("T9 auc_test", auc_test, roc_auc_score(_yt, _pt))"""),
    (r"""**Task 10 (threshold for 90 % capture, chosen on training data).** Using the **training** predictions `p_train = sigmoid(X[train_mask] @ beta_train)`, find `t90` = the largest threshold $t$ such that at least 90 % of the training fails have $p \ge t$: sort the training-fail probabilities ascending and take the element at index `floor(0.1 * n_fail_train)`. Then on lot D compute `capture_t90` (recall) and `overkill_t90`.""",
     "t90 = None         # YOUR CODE HERE\ncapture_t90 = None\noverkill_t90 = None",
     "p_train = sigmoid(X[train_mask] @ beta_train)\n_yf = y[train_mask]\nt90 = np.sort(p_train[_yf == 1])[int(np.floor(0.1 * _yf.sum()))]\ncapture_t90 = (p_test[y_test == 1] >= t90).mean()\noverkill_t90 = int(np.sum((p_test >= t90) & (y_test == 0)))",
     r"""_ptr = _rt.predict(_X[train_mask])
_ytr = y[train_mask]
_cands = np.unique(_ptr)
_ok = [t_ for t_ in _cands if np.mean(_ptr[_ytr == 1] >= t_) >= 0.9]
_t90 = max(_ok)
check("T10 t90", t90, _t90, tol=1e-6)
check("T10 capture_t90", capture_t90, np.mean(_pt[_yt == 1] >= _t90), tol=1e-6)
check("T10 overkill_t90", overkill_t90, int(np.sum((_pt >= _t90) & (_yt == 0))))"""),
    (r"""**Task 11 (class_weight and calibration).** Fit two unpenalised sklearn models on the training lots, on the inputs `X[train_mask, 1:]` (sklearn adds the intercept): `LogisticRegression(C=np.inf, max_iter=1000)` and the same with `class_weight="balanced"`. On lot D store the mean predicted P(fail) of each, `mean_p_plain` and `mean_p_bal`, and the observed fail rate `obs_rate`.""",
     "mean_p_plain = None  # YOUR CODE HERE\nmean_p_bal = None\nobs_rate = None",
     "_m0 = LogisticRegression(C=np.inf, max_iter=1000).fit(X[train_mask, 1:], y[train_mask])\n_m1 = LogisticRegression(C=np.inf, class_weight='balanced', max_iter=1000).fit(X[train_mask, 1:], y[train_mask])\nmean_p_plain = _m0.predict_proba(X[~train_mask, 1:])[:, 1].mean()\nmean_p_bal = _m1.predict_proba(X[~train_mask, 1:])[:, 1].mean()\nobs_rate = y_test.mean()",
     r"""_a = LogisticRegression(C=np.inf, max_iter=1000).fit(_X[train_mask, 1:], y[train_mask]).predict_proba(_X[~train_mask, 1:])[:, 1].mean()
_b2 = LogisticRegression(C=np.inf, class_weight="balanced", max_iter=1000).fit(_X[train_mask, 1:], y[train_mask]).predict_proba(_X[~train_mask, 1:])[:, 1].mean()
check("T11 mean_p_plain", mean_p_plain, _a, tol=1e-4)
check("T11 mean_p_bal", mean_p_bal, _b2, tol=1e-4)
check("T11 obs_rate", obs_rate, _yt.mean())
check("T11 balanced inflates the probabilities", bool(mean_p_bal > 2 * obs_rate), True)"""),
    (r"""**Task 12 (interpretation).** Answer with `True` / `False`:
- `accuracy_is_good_metric`: is accuracy a good way to compare WS screens when 8 % of dies fail?
- `auc_depends_on_threshold`: does the AUC change when you change the decision threshold?
- `balanced_probs_are_fail_rates`: can the probabilities of a `class_weight="balanced"` model be read directly as fail rates?
- `separation_gives_finite_mle`: under complete separation, does the unpenalised MLE have finite coefficients?""",
     "accuracy_is_good_metric = None  # YOUR CODE HERE\nauc_depends_on_threshold = None\nbalanced_probs_are_fail_rates = None\nseparation_gives_finite_mle = None",
     "accuracy_is_good_metric = False\nauc_depends_on_threshold = False\nbalanced_probs_are_fail_rates = False\nseparation_gives_finite_mle = False",
     r"""check("T12 accuracy_is_good_metric", accuracy_is_good_metric, False)
check("T12 auc_depends_on_threshold", auc_depends_on_threshold, False)
check("T12 balanced_probs_are_fail_rates", balanced_probs_are_fail_rates, False)
check("T12 separation_gives_finite_mle", separation_gives_finite_mle, False)"""),
]


def build(kind: str):
    head = (f"# m09 Logistic regression: {kind}\n\n"
            "Data: 3000 dies with wafer-sort readings and a final-test outcome `ft_fail` (1 = fails FT), lots A-D (`df`, `y`). "
            "Lot D is the held-out lot (`train_mask` selects lots A-C). Write your code in the cells marked "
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
