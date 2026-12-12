"""Generate the m10 generalised linear model notebooks (lesson, assignment, solution) with nbformat.

Run: conda run -n ds_learning python scripts/make_m10.py
Idempotent: overwrites the three notebooks in modules/b1_linear/m10_glms/.
Follows the full 8-part model template (course/module_template.md); m07 is the reference style.
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

OUT = Path(__file__).resolve().parent.parent / "modules" / "b1_linear" / "m10_glms"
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
from scipy import stats, optimize, special
from sklearn.linear_model import PoissonRegressor, GammaRegressor, TweedieRegressor
from dslearn.data import wafer_defects, stress_life
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m10_glms")
use_style()
np.set_printoptions(precision=4, suppress=True)
pd.set_option("display.precision", 4)
"""

LESSON = []

# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m10 Generalised linear models (GLMs): lesson

**Question the model answers:** *"How does the expected value of a response that is not a nice Gaussian number (a count of defects, a yes/no, a positive skewed lifetime) change with my inputs, and how sure am I?"*

In m07 the response was a voltage: continuous, symmetric noise, constant spread. In m09 it was pass/fail. Many test-floor quantities are neither: **defects per wafer** (0, 1, 2, ... with a spread that grows with the mean), **hours to first failure** in burn-in (positive, long right tail). A GLM keeps the linear-regression machinery (a linear combination of inputs, coefficients with standard errors, tests) and changes only two things: *which distribution* the response has, and *how* the linear combination is mapped to the mean.

| Part | Content |
|---|---|
| 1 | How it thinks: a linear score, a link to the mean, a distribution around the mean |
| 2 | The math: exponential family, Poisson log-likelihood, score, Hessian, Newton = IRLS |
| 3 | Build it from scratch: one IRLS routine for Gaussian, Binomial, Poisson, Gamma, negative binomial |
| 4 | Statistics: deviance, AIC, likelihood-ratio tests, residuals, overdispersion, negative binomial, Gamma |
| 5 | Data: exposure and offset, counts and zeros, scaling, categories, aggregation |
| 6 | Library: `statsmodels` GLM (every parameter, summary line by line) and `sklearn` Poisson/Gamma/Tweedie |
| 7 | Failure modes, each with a check you can run |
| 8 | Apply to test data: defect counts per wafer vs process parameters with wafer area as offset |

**Prerequisites:** m04 (likelihood, MLE, Fisher information), m05 (Newton's method), m07 (OLS, standard errors, residual plots), m09 (logistic regression).

**References used in this module**
- Practical Statistics for Data Scientists (Bruce, Bruce & Gedeck, 2nd ed.) › Chapter 5. Classification › Logistic Regression / Generalized Linear Models › p.230 (a GLM = a family + a link; Poisson for counts, negative binomial and Gamma for elapsed time; "use with care").
- Practical Statistics for Data Scientists › Chapter 5 › Linear and Logistic Regression: Similarities and Differences › p.232-233 (fit by maximum likelihood with Fisher scoring; deviance $= -2\log$ likelihood, lower is better).
- Practical Statistics for Data Scientists › Chapter 5 › Logistic Regression / Assessing the Model › p.235 (`smf.glm(..., family=sm.families.Binomial())`; p-values as relative importance).
- Think Stats (Allen B. Downey) › Regression › Glossary › p.190 (Poisson regression: the response is a non-negative integer count).
"""),
code(SETUP_LESSON)]

# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks

A GLM is three decisions stacked on top of each other:

1. **A linear score** (the *linear predictor*) $\eta_i = x_i^\top\beta = \beta_0 + \beta_1 x_{i1} + \dots$. Exactly as in m07: it can be any real number.
2. **A link function** $g$ that connects the score to the *mean* of the response: $g(\mu_i) = \eta_i$, i.e. $\mu_i = g^{-1}(\eta_i)$. The link makes sure the mean lands in the allowed range: a count rate must be $> 0$, so use $\mu = e^{\eta}$ (log link); a probability must be in $(0,1)$, so use $\mu = 1/(1+e^{-\eta})$ (logit link, m09).
3. **A distribution (family)** for the scatter of $y_i$ around $\mu_i$: Gaussian (constant spread), Poisson (variance = mean), Gamma (standard deviation proportional to the mean), Binomial (variance $\mu(1-\mu)$).

Practical Statistics for Data Scientists › Ch. 5 › Generalized Linear Models › p.230 puts it in two bullets: a *family* and a *link*. The third ingredient, the linear predictor, is shared by every GLM.

**Picture it for defects on wafers.** With a log link, each coefficient acts **multiplicatively**: $\mu = e^{\beta_0} e^{\beta_1 x_1}$, so raising $x_1$ by one unit multiplies the expected defect count by $e^{\beta_1}$ (a *rate ratio*). A straight line on the log scale is a curve on the count scale, and the scatter grows with the mean: that is what defect data look like.
"""),
code(r"""
rng = np.random.default_rng(3)
anneal = np.sort(rng.uniform(960, 1040, 150))
eta = np.log(4.0) + 0.25 * (anneal - 1000) / 10          # linear predictor
mu = np.exp(eta)                                         # inverse log link
counts = rng.poisson(mu)                                 # Poisson scatter around mu

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].plot(anneal, eta)
axes[0].set(title="1. linear predictor eta = x'b", xlabel="anneal temperature (C)", ylabel="eta (log scale)")
axes[1].plot(anneal, mu, color="C1")
axes[1].set(title="2. mean mu = exp(eta)", xlabel="anneal temperature (C)", ylabel="expected defects")
axes[2].scatter(anneal, counts, s=12, alpha=0.7)
axes[2].plot(anneal, mu, color="C1", label="mean")
lo, hi = stats.poisson.ppf(0.05, mu), stats.poisson.ppf(0.95, mu)
axes[2].fill_between(anneal, lo, hi, alpha=0.2, color="C1", label="90 % Poisson band")
axes[2].set(title="3. counts ~ Poisson(mu): spread grows with mu", xlabel="anneal temperature (C)", ylabel="defects")
axes[2].legend()
plt.tight_layout()
plt.show()
print("rate ratio per +10 C =", round(np.exp(0.25), 4), "-> every +10 C multiplies the defect rate by 1.284")
"""),
md(r"""
**Why not just run OLS on the counts?** Three things go wrong (we test each in Part 7):
- OLS can predict negative counts.
- OLS assumes a constant spread; for counts the spread grows with the mean, so standard errors and intervals are wrong.
- OLS on $\log(y)$ fails at $y = 0$ (a perfectly good wafer!) and estimates $E[\log y]$, not $\log E[y]$.

A GLM avoids all three by modelling the mean on the right scale *and* using the right variance. The family list below covers almost everything on a test floor:

| Response | Example | Family | Variance $V(\mu)$ | Usual link |
|---|---|---|---|---|
| continuous, symmetric noise | Vref (mV) | Gaussian | $\sigma^2$ (constant) | identity |
| yes / no, k of n | die pass/fail, yield | Binomial | $\mu(1-\mu)$ | logit |
| count, variance = mean | defects per wafer | Poisson | $\mu$ | log |
| count, variance > mean | clustered defects | negative binomial | $\mu + \alpha\mu^2$ | log |
| positive, skewed, CV constant | burn-in hours, leakage | Gamma | $\phi\,\mu^2$ | log (canonical: inverse) |
"""),
]

# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math

### 2.1 The exponential family: one formula for many distributions

A distribution belongs to the (one-parameter) **exponential family** if its density or probability mass can be written as

$$f(y;\theta,\phi) = \exp\!\Big(\frac{y\,\theta - b(\theta)}{a(\phi)} + c(y,\phi)\Big).$$

- $\theta$ is the *natural (canonical) parameter*, a function of the mean.
- $b(\theta)$ is the *cumulant function*; it holds everything about the mean and variance.
- $\phi$ is the *dispersion* (scale); $a(\phi)=\phi$ in all our cases. For Poisson and Binomial $\phi = 1$ (fixed).
- $c(y,\phi)$ does not depend on $\theta$: it never affects the fit of $\beta$.

**Two facts follow from $\int f\,dy = 1$** (differentiate it once and twice with respect to $\theta$):

$$E[y] = \mu = b'(\theta), \qquad \operatorname{Var}(y) = a(\phi)\,b''(\theta) = \phi\,V(\mu).$$

$V(\mu) = b''(\theta)$ written as a function of $\mu$ is the **variance function**: it is *the* thing that distinguishes the families.

**Poisson as an example.** $P(y) = \mu^y e^{-\mu}/y! = \exp\big(y\log\mu - \mu - \log y!\big)$. Match the pattern: $\theta = \log\mu$, $b(\theta) = e^\theta$, $\phi = 1$, $c = -\log y!$. Then $b'(\theta) = e^\theta = \mu$ and $b''(\theta) = e^\theta = \mu$: the variance equals the mean.

| Family | $\theta(\mu)$ | $b(\theta)$ | $V(\mu)$ | $\phi$ |
|---|---|---|---|---|
| Gaussian | $\mu$ | $\theta^2/2$ | 1 | $\sigma^2$ |
| Bernoulli | $\log\frac{\mu}{1-\mu}$ | $\log(1+e^\theta)$ | $\mu(1-\mu)$ | 1 |
| Poisson | $\log\mu$ | $e^\theta$ | $\mu$ | 1 |
| Gamma | $-1/\mu$ | $-\log(-\theta)$ | $\mu^2$ | $1/\text{shape}$ |
| neg. binomial ($\alpha$ fixed) | $\log\frac{\alpha\mu}{1+\alpha\mu}$ | $-\frac1\alpha\log(1-e^\theta)$ | $\mu+\alpha\mu^2$ | 1 |

The **canonical link** is the link that makes $\theta = \eta$: identity for Gaussian, logit for Bernoulli, log for Poisson. That is why logistic regression uses the logit: it is the canonical link of the Bernoulli. Canonical links give the simplest math (below), but you may pick another (Gamma is usually fitted with a log link, not its canonical inverse link, because the log keeps $\mu>0$ and gives rate-ratio coefficients).

### 2.2 Linear and logistic regression are GLMs

- **Gaussian + identity:** $\mu = x^\top\beta$, $\ell(\beta) = -\frac{1}{2\sigma^2}\sum(y_i - x_i^\top\beta)^2 + \text{const}$. Maximising it is least squares: m07 is a GLM.
- **Bernoulli + logit:** $\mu = \sigma(x^\top\beta)$, $\ell(\beta) = \sum y_i\log\mu_i + (1-y_i)\log(1-\mu_i)$: m09 is a GLM.

We verify both numerically in Part 3 with one single fitting routine.
"""),
md(r"""
### 2.3 Poisson regression: the log-likelihood

Model: $y_i \sim \text{Poisson}(\mu_i)$, $\log\mu_i = \eta_i = o_i + x_i^\top\beta$, where $o_i$ is a known **offset** (Part 5: $o_i = \log(\text{area}_i)$; set $o_i = 0$ if there is none).

Step 1, likelihood of one wafer: $P(y_i) = \mu_i^{y_i}e^{-\mu_i}/y_i!$.

Step 2, independent wafers multiply, so the log-likelihood adds:
$$\ell(\beta) = \sum_{i=1}^n \big(y_i\log\mu_i - \mu_i - \log y_i!\big) = \sum_{i=1}^n \big(y_i\,\eta_i - e^{\eta_i} - \log y_i!\big).$$

Step 3, gradient (the **score**). With $\partial\eta_i/\partial\beta = x_i$ and $\partial e^{\eta_i}/\partial\beta = \mu_i x_i$:
$$\nabla\ell(\beta) = \sum_i (y_i - \mu_i)\,x_i = X^\top(y - \mu).$$
Setting it to zero gives the **score equations** $X^\top(y-\hat\mu) = 0$. Compare m07: $X^\top(y - X\hat\beta) = 0$. Same shape; only $\hat\mu$ is now nonlinear in $\beta$, so there is no closed form. One useful consequence: with an intercept, the first equation says $\sum y_i = \sum\hat\mu_i$: **the fitted counts add up to the observed total**.

Step 4, Hessian (second derivatives). Differentiate $\sum (y_i - \mu_i)x_i$ once more; only $\mu_i$ depends on $\beta$:
$$\nabla^2\ell(\beta) = -\sum_i \mu_i\, x_i x_i^\top = -X^\top W X, \qquad W = \operatorname{diag}(\mu_1,\dots,\mu_n).$$
Because every $\mu_i > 0$, $X^\top W X$ is positive definite (when $X$ has full rank): $\ell$ is **strictly concave**, there is one maximum, and Newton's method finds it.

### 2.4 Newton's method becomes iteratively reweighted least squares (IRLS)

Newton step (m05): $\beta^{new} = \beta - [\nabla^2\ell]^{-1}\nabla\ell = \beta + (X^\top W X)^{-1}X^\top(y-\mu)$.

Multiply out and use $X^\top W X\beta = X^\top W(\eta - o)$:
$$\beta^{new} = (X^\top W X)^{-1}X^\top W\Big[(\eta - o) + W^{-1}(y-\mu)\Big] = (X^\top W X)^{-1}X^\top W z,$$
$$z_i = (\eta_i - o_i) + \frac{y_i - \mu_i}{\mu_i}.$$

That is a **weighted least-squares** fit of a "working response" $z$ on $X$ with weights $W$. Recompute $\mu$, $W$, $z$ and repeat: *iteratively reweighted least squares*. Each step is the m07 normal equations with weights.

### 2.5 IRLS for any family and link

For a general family with variance function $V(\mu)$ and link $g$, the same algebra (chain rule through $\theta \to \mu \to \eta$) gives
$$z_i = (\eta_i - o_i) + (y_i - \mu_i)\,g'(\mu_i), \qquad w_i = \frac{1}{V(\mu_i)\,g'(\mu_i)^2}.$$
For a canonical link $g'(\mu) = 1/V(\mu)$, so $w_i = V(\mu_i)$; for Poisson + log, $g'(\mu) = 1/\mu$ and $w_i = \mu_i$, which matches 2.4. For a non-canonical link this is **Fisher scoring** (Newton with the *expected* Hessian), the algorithm named in Practical Statistics for Data Scientists › Ch. 5 › p.232.

| Link | $g(\mu)$ | $g^{-1}(\eta)$ | $g'(\mu)$ |
|---|---|---|---|
| identity | $\mu$ | $\eta$ | 1 |
| log | $\log\mu$ | $e^\eta$ | $1/\mu$ |
| logit | $\log\frac{\mu}{1-\mu}$ | $\frac{1}{1+e^{-\eta}}$ | $\frac{1}{\mu(1-\mu)}$ |
| inverse | $1/\mu$ | $1/\eta$ | $-1/\mu^2$ |
| sqrt | $\sqrt\mu$ | $\eta^2$ | $\frac{1}{2\sqrt\mu}$ |

### 2.6 Standard errors

From m04, the covariance of the MLE is the inverse Fisher information. Here the Fisher information is $X^\top W X/\phi$, so
$$\widehat{\operatorname{Cov}}(\hat\beta) = \hat\phi\,(X^\top \hat W X)^{-1}, \qquad \text{SE}_j = \sqrt{[\hat\phi(X^\top\hat W X)^{-1}]_{jj}}.$$
$\phi = 1$ for Poisson, Binomial and negative binomial (with $\alpha$ fixed); for Gaussian and Gamma $\phi$ is estimated with the Pearson statistic (Part 4): $\hat\phi = \frac{1}{n-p}\sum (y_i-\hat\mu_i)^2/V(\hat\mu_i)$. Tests use $z = \hat\beta_j/\text{SE}_j$ against a standard normal (a large-sample result: that is why the summary says `z`, not `t`).
"""),
code(r"""
# numerical check of the Poisson score and Hessian formulas at a random beta
df_demo = wafer_defects(200, alpha=0.0, seed=0)
Xd = np.column_stack([np.ones(len(df_demo)), (df_demo["anneal_c"] - 1000) / 10, (df_demo["etch_s"] - 60) / 10])
yd = df_demo["defects"].to_numpy()
od = np.log(df_demo["area_cm2"].to_numpy())


def pois_loglik(b):
    eta_ = od + Xd @ b
    return np.sum(yd * eta_ - np.exp(eta_) - special.gammaln(yd + 1))


b_try = np.array([-3.5, 0.1, -0.2])
mu_try = np.exp(od + Xd @ b_try)
grad_formula = Xd.T @ (yd - mu_try)
hess_formula = -(Xd * mu_try[:, None]).T @ Xd
h = 1e-6
grad_num = np.array([(pois_loglik(b_try + h * e) - pois_loglik(b_try - h * e)) / (2 * h) for e in np.eye(3)])
print("score formula  :", grad_formula)
print("score numerical:", grad_num)
print("Hessian eigenvalues (all negative -> concave):", np.linalg.eigvalsh(hess_formula))
print("log-lik matches scipy.stats.poisson:", np.isclose(pois_loglik(b_try), stats.poisson.logpmf(yd, mu_try).sum()))
"""),
]

# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy only)

One routine fits every GLM in this module. A family is described by its variance function and its unit deviance (Part 4); a link by $g$, $g^{-1}$ and $g'$. The loop is Part 2.5 verbatim.

Starting values: $\mu^{(0)} = (y + \bar y)/2$ (the same choice statsmodels makes; it is never 0, so $\log\mu$ is defined), then $\eta^{(0)} = g(\mu^{(0)})$. Stop when the deviance changes by less than a relative $10^{-10}$.
"""),
code(r"""
LINKS = {
    "identity": (lambda m: m, lambda e: e, lambda m: np.ones_like(m)),
    "log": (np.log, np.exp, lambda m: 1.0 / m),
    "logit": (lambda m: np.log(m / (1 - m)), lambda e: 1.0 / (1.0 + np.exp(-e)), lambda m: 1.0 / (m * (1 - m))),
    "inverse": (lambda m: 1.0 / m, lambda e: 1.0 / e, lambda m: -1.0 / m ** 2),
    "sqrt": (np.sqrt, lambda e: e ** 2, lambda m: 0.5 / np.sqrt(m)),
}


def xlogy_over(y, mu):
    # y * log(y / mu) with the convention 0 * log(0) = 0
    return special.xlogy(y, y) - special.xlogy(y, mu)


def unit_deviance(family, y, mu, alpha=1.0):
    if family == "gaussian":
        return (y - mu) ** 2
    if family == "binomial":
        return 2 * (xlogy_over(y, mu) + xlogy_over(1 - y, 1 - mu))
    if family == "poisson":
        return 2 * (xlogy_over(y, mu) - (y - mu))
    if family == "gamma":
        return 2 * (-np.log(y / mu) + (y - mu) / mu)
    if family == "negbin":
        return 2 * (xlogy_over(y, mu) - (y + 1 / alpha) * np.log((1 + alpha * y) / (1 + alpha * mu)))
    raise ValueError(family)


def variance(family, mu, alpha=1.0):
    return {"gaussian": np.ones_like(mu), "binomial": mu * (1 - mu), "poisson": mu,
            "gamma": mu ** 2, "negbin": mu + alpha * mu ** 2}[family]


def glm_irls(X, y, family="poisson", link="log", offset=None, alpha=1.0, max_iter=100, tol=1e-10):
    # Fit a GLM by IRLS. Returns a dict with beta, mu, se, phi, deviance, n_iter.
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    o = np.zeros(len(y)) if offset is None else np.asarray(offset, dtype=float)
    g, ginv, gprime = LINKS[link]
    mu = (y + y.mean()) / 2
    eta = g(mu)
    dev_old = np.inf
    for it in range(1, max_iter + 1):
        gp = gprime(mu)
        z = (eta - o) + (y - mu) * gp                       # working response
        w = 1.0 / (variance(family, mu, alpha) * gp ** 2)   # working weights
        XtW = X.T * w
        beta = np.linalg.solve(XtW @ X, XtW @ z)            # weighted least squares
        eta = o + X @ beta
        mu = ginv(eta)
        dev = unit_deviance(family, y, mu, alpha).sum()
        if abs(dev - dev_old) <= tol * (abs(dev) + 0.1):
            break
        dev_old = dev
    n, p = X.shape
    w = 1.0 / (variance(family, mu, alpha) * gprime(mu) ** 2)
    pearson = np.sum((y - mu) ** 2 / variance(family, mu, alpha))
    phi = pearson / (n - p) if family in ("gaussian", "gamma") else 1.0
    cov = phi * np.linalg.inv((X.T * w) @ X)
    return {"beta": beta, "mu": mu, "se": np.sqrt(np.diag(cov)), "cov": cov, "phi": phi,
            "deviance": dev, "pearson_chi2": pearson, "n_iter": it}
"""),
md(r"""
**Test 1: Poisson with an offset**, the main model of this module, against `statsmodels`.
"""),
code(r"""
fit_p = glm_irls(Xd, yd, "poisson", "log", offset=od)
res_p = sm.GLM(yd, Xd, family=sm.families.Poisson(), offset=od).fit()
print("from scratch beta:", fit_p["beta"], " iterations:", fit_p["n_iter"])
print("statsmodels  beta:", res_p.params)
print("SE scratch / sm  :", fit_p["se"], res_p.bse)
print("deviance         :", round(fit_p["deviance"], 6), round(res_p.deviance, 6))
print("fitted total = observed total:", round(fit_p["mu"].sum(), 6), yd.sum())
assert np.allclose(fit_p["beta"], res_p.params, atol=1e-8) and np.allclose(fit_p["se"], res_p.bse, atol=1e-8)
"""),
md(r"""
**Test 2: the special cases.** Gaussian + identity must equal OLS (m07) and converges in *one* step (the weights are all 1, so the first weighted least-squares fit is already the answer). Bernoulli + logit must equal logistic regression (m09).
"""),
code(r"""
rng = np.random.default_rng(10)
Xs = np.column_stack([np.ones(300), rng.normal(size=(300, 2))])
y_gauss = Xs @ np.array([1.0, 2.0, -0.5]) + rng.normal(0, 0.3, 300)
y_bin = (rng.uniform(size=300) < 1 / (1 + np.exp(-(Xs @ np.array([-0.3, 1.2, -0.8]))))).astype(float)

fit_g = glm_irls(Xs, y_gauss, "gaussian", "identity")
fit_b = glm_irls(Xs, y_bin, "binomial", "logit")
ols = sm.OLS(y_gauss, Xs).fit()
logit = sm.Logit(y_bin, Xs).fit(disp=0)
print("Gaussian/identity = OLS     :", np.allclose(fit_g["beta"], ols.params), " SE equal:", np.allclose(fit_g["se"], ols.bse),
      " phi = OLS s^2:", np.isclose(fit_g["phi"], ols.scale), " IRLS steps:", fit_g["n_iter"], "(step 2 only confirms step 1)")
print("Binomial/logit  = Logit     :", np.allclose(fit_b["beta"], logit.params, atol=1e-7), " SE equal:", np.allclose(fit_b["se"], logit.bse, atol=1e-7))
"""),
md(r"""
**Test 3: Gamma with a log link** on burn-in lifetimes (Part 4.8 explains the family). Here $\phi$ is estimated, so the standard errors also test the Pearson-based scale.
"""),
code(r"""
life = stress_life(200, shape=2.0, seed=3)
Xl = np.column_stack([np.ones(len(life)), life["vstress_v"] - 1.2, life["temp_c"] - 85])
fit_gam = glm_irls(Xl, life["life_h"], "gamma", "log")
res_gam = sm.GLM(life["life_h"], Xl, family=sm.families.Gamma(link=sm.families.links.Log())).fit()
print("beta scratch:", fit_gam["beta"], "\nbeta sm     :", res_gam.params.to_numpy())
print("phi scratch / sm:", round(fit_gam["phi"], 6), round(res_gam.scale, 6), "  (true 1/shape = 0.5)")
print("SE equal:", np.allclose(fit_gam["se"], res_gam.bse, atol=1e-8))
print("truth: log(2000) =", round(np.log(2000), 4), ", -4.0 per V, -0.02 per C")
"""),
md(r"""
**Newton converges fast.** The deviance per iteration below (Poisson model) drops to its minimum in a handful of steps: Newton's quadratic convergence (m05). Gradient descent on the same problem would need hundreds of steps and a learning rate.
"""),
code(r"""
devs = []
for k in range(1, 9):
    devs.append(glm_irls(Xd, yd, "poisson", "log", offset=od, max_iter=k, tol=0)["deviance"])
fig, ax = new_figure("IRLS: deviance after k iterations", "iteration k", "deviance - final deviance")
ax.semilogy(range(1, 9), np.maximum(np.array(devs) - fit_p["deviance"], 1e-14), "o-")
plt.show()
print(np.round(devs, 8))
"""),
]

# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. Statistics behind it

From here on we use an **overdispersed** wafer data set (the realistic case: defects cluster, so wafers differ more than Poisson allows) next to the clean Poisson one from Part 2. The model: $\log\mu_i = \log(\text{area}_i) + \beta_0 + \beta_1\,\frac{\text{anneal}-1000}{10} + \beta_2\,\frac{\text{etch}-60}{10} + \beta_3\,[\text{chamber B}]$.

### 4.1 Deviance: the GLM version of the residual sum of squares

The **saturated model** has one parameter per observation, $\hat\mu_i = y_i$: it fits perfectly and is the best any model can do. The **deviance** measures how far our model is from it:
$$D = 2\big[\ell(\text{saturated}) - \ell(\hat\beta)\big] = \sum_i d_i \quad(\text{times } \phi \text{ if } \phi \neq 1).$$
For the Poisson, plug the log-likelihood of 2.3 in twice; the $\log y_i!$ terms cancel:
$$d_i = 2\Big[y_i\log\frac{y_i}{\hat\mu_i} - (y_i - \hat\mu_i)\Big], \qquad 0\log 0 = 0.$$
For the Gaussian $d_i = (y_i-\hat\mu_i)^2$: the deviance *is* the RSS of m07. Practical Statistics for Data Scientists › Ch. 5 › p.233 defines deviance as $-2\log$ likelihood ("lower deviance corresponds to a better fit"); subtracting the saturated log-likelihood only shifts it by a constant that does not depend on $\beta$, so both versions rank models identically.

- **Null deviance** $D_0$: deviance of the intercept-only model (plus offset). The analogue of the total sum of squares.
- **Goodness of fit:** if the model is right and the counts are not small, $D \approx \chi^2_{n-p}$, so $D/(n-p) \approx 1$. Much larger means lack of fit or overdispersion. For small counts ($\mu < 3$ or so) the $\chi^2$ approximation is poor: use the Pearson ratio (4.5) or a simulation instead.
"""),
code(r"""
df4 = wafer_defects(300, alpha=0.3, seed=1)
X4 = np.column_stack([np.ones(len(df4)), (df4["anneal_c"] - 1000) / 10, (df4["etch_s"] - 60) / 10,
                      (df4["chamber"] == "B").astype(float)])
y4 = df4["defects"].to_numpy()
o4 = np.log(df4["area_cm2"].to_numpy())
res4 = sm.GLM(y4, X4, family=sm.families.Poisson(), offset=o4).fit()
mu4 = res4.mu

dev_by_hand = np.sum(2 * (special.xlogy(y4, y4 / mu4) - (y4 - mu4)))
mu_null = np.exp(o4) * y4.sum() / np.exp(o4).sum()       # intercept + offset only: rate = total / total area
null_by_hand = np.sum(2 * (special.xlogy(y4, y4 / mu_null) - (y4 - mu_null)))
for name, mine, sm_val in [("deviance", dev_by_hand, res4.deviance), ("null deviance", null_by_hand, res4.null_deviance)]:
    print(f"{name:14s} by hand {mine:10.4f}   statsmodels {sm_val:10.4f}")
print(f"D/(n-p) = {res4.deviance / res4.df_resid:.3f}  (about 1 if Poisson were right);"
      f" p-value of chi2 goodness of fit = {stats.chi2.sf(res4.deviance, res4.df_resid):.2e}")
"""),
md(r"""
### 4.2 Log-likelihood, AIC and BIC

$$\text{AIC} = -2\ell(\hat\beta) + 2k, \qquad \text{BIC} = -2\ell(\hat\beta) + k\log n,$$
with $k$ the number of estimated parameters (statsmodels counts $p$ coefficients for Poisson/Binomial, $p + 1$ when it also estimates a scale or $\alpha$). Unlike deviance, AIC can compare **non-nested** models and **different families** fitted to the same $y$ (Poisson vs negative binomial), as long as every log-likelihood is complete (includes $-\log y!$). Lower is better; a difference below about 2 is not worth acting on.
"""),
code(r"""
ll_by_hand = stats.poisson.logpmf(y4, mu4).sum()
print("log-likelihood by hand", round(ll_by_hand, 4), "  statsmodels", round(res4.llf, 4))
print("AIC by hand", round(-2 * ll_by_hand + 2 * X4.shape[1], 4), "  statsmodels", round(res4.aic, 4))
print("BIC (log-lik version) by hand", round(-2 * ll_by_hand + X4.shape[1] * np.log(len(y4)), 4),
      "  statsmodels", round(res4.bic_llf, 4))
"""),
md(r"""
### 4.3 Likelihood-ratio (deviance) tests

To test whether a group of $q$ coefficients is zero, fit the model with and without them. Under $H_0$:
$$\Lambda = 2\big[\ell(\text{full}) - \ell(\text{reduced})\big] = D_{\text{reduced}} - D_{\text{full}} \;\sim\; \chi^2_q.$$
This is the GLM version of the m07 F-test. The **Wald** $z$-test in the summary table ($z = \hat\beta_j/\text{SE}_j$) tests one coefficient at a time with a quadratic approximation of the log-likelihood; the LR test uses the actual likelihood and is more reliable when the two disagree (small counts, coefficients near a boundary). If $\phi$ is estimated (quasi-Poisson, Gamma), divide by $\hat\phi$ and use an F-test: $F = \frac{(D_r - D_f)/q}{\hat\phi}$ with $(q, n-p)$ degrees of freedom.
"""),
code(r"""
res4_no_etch = sm.GLM(y4, np.delete(X4, 2, axis=1), family=sm.families.Poisson(), offset=o4).fit()
lr = res4_no_etch.deviance - res4.deviance
print(f"LR statistic for etch: {lr:.3f}, p = {stats.chi2.sf(lr, 1):.3g}")
print(f"Wald z^2 for etch:     {res4.tvalues[2] ** 2:.3f}, p = {res4.pvalues[2]:.3g}   (close to LR, as expected for large counts)")
print("overall test vs null model: LR =", round(res4.null_deviance - res4.deviance, 2), "on", X4.shape[1] - 1, "df")
"""),
md(r"""
### 4.4 Residuals for a GLM

A raw residual $y_i - \hat\mu_i$ is hard to read when the spread grows with $\mu$: a miss of 10 is huge at $\mu=2$ and nothing at $\mu=400$. Two standardised versions:

- **Pearson residual:** $r^P_i = \dfrac{y_i - \hat\mu_i}{\sqrt{V(\hat\mu_i)}}$ (Poisson: divide by $\sqrt{\hat\mu_i}$). Their sum of squares is the **Pearson $\chi^2$** statistic $X^2$.
- **Deviance residual:** $r^D_i = \operatorname{sign}(y_i-\hat\mu_i)\sqrt{d_i}$. Their sum of squares is the deviance. Usually closer to normal than Pearson residuals for skewed families.

If the model is right, both have mean about 0 and variance about $\phi$, with no trend against $\hat\eta$ or any predictor. Plot them against the **linear predictor** $\hat\eta$ (not against $\hat\mu$, which squeezes the small values together).
"""),
code(r"""
r_pear = (y4 - mu4) / np.sqrt(mu4)
r_dev = np.sign(y4 - mu4) * np.sqrt(2 * (special.xlogy(y4, y4 / mu4) - (y4 - mu4)))
print("Pearson residuals match statsmodels :", np.allclose(r_pear, res4.resid_pearson))
print("deviance residuals match statsmodels:", np.allclose(r_dev, res4.resid_deviance))
print("sum of squared Pearson residuals = Pearson chi2:", round(np.sum(r_pear ** 2), 4), round(res4.pearson_chi2, 4))

eta4 = np.log(mu4)
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].scatter(eta4, y4 - mu4, s=10)
axes[0].set(title="raw residual: spread grows with the mean", xlabel="linear predictor eta", ylabel="y - mu")
axes[1].scatter(eta4, r_pear, s=10)
for v in (-2, 2):
    axes[1].axhline(v, color="C3", ls="--")
axes[1].set(title=f"Pearson residual (var = {np.var(r_pear):.2f}, want 1)", xlabel="linear predictor eta", ylabel="r_P")
stats.probplot(r_dev, plot=axes[2])
axes[2].set_title("deviance residuals vs normal quantiles")
plt.tight_layout()
plt.show()
"""),
md(r"""
### 4.5 Overdispersion

The Poisson insists that $\operatorname{Var}(y) = \mu$. Real defect counts nearly always vary more: defects come in clusters (a scratch, a particle shower), and wafers differ in ways no predictor captures. Then $\operatorname{Var}(y) > \mu$: **overdispersion**.

*Consequence:* the coefficients $\hat\beta$ stay (nearly) unbiased, because the score equations $X^\top(y-\mu)=0$ only need the mean to be right. But the standard errors $\sqrt{(X^\top W X)^{-1}}$ assume $\phi = 1$; when the true variance is $\phi\mu$ they are too small by a factor $\sqrt\phi$, so p-values are too small and confidence intervals too narrow (Part 7 measures the coverage).

*Detect it:*
1. **Dispersion ratio** $\hat\phi = X^2/(n-p)$ (Pearson) or $D/(n-p)$. About 1 is fine; above about 1.5 with $n$ in the hundreds is a real problem.
2. **Cameron-Trivedi test:** if $\operatorname{Var}(y) = \mu + \alpha\mu^2$, then $E[(y-\mu)^2 - y] = \alpha\mu^2$. Regress $\big((y_i-\hat\mu_i)^2 - y_i\big)/\hat\mu_i$ on $\hat\mu_i$ without intercept; the slope estimates $\alpha$ and its $t$-test tests $\alpha = 0$.

*Fix it* with one of:
- **quasi-Poisson:** keep $\hat\beta$, multiply the covariance by $\hat\phi$ (`fit(scale="X2")` in statsmodels);
- **negative binomial** (4.6): a real likelihood with variance $\mu + \alpha\mu^2$;
- **robust (sandwich) SEs:** `fit(cov_type="HC0")`, valid for any variance shape;
- add the missing predictor, if you can find it (the best fix).
"""),
code(r"""
phi_hat = res4.pearson_chi2 / res4.df_resid
aux_y = ((y4 - mu4) ** 2 - y4) / mu4
ct = sm.OLS(aux_y, mu4).fit()
print(f"Pearson dispersion phi = {phi_hat:.3f}   deviance dispersion = {res4.deviance / res4.df_resid:.3f}")
print(f"Cameron-Trivedi: alpha estimate = {ct.params[0]:.4f}, t = {ct.tvalues[0]:.2f}, p = {ct.pvalues[0]:.2g}  (true alpha = 0.3)")

res4_q = sm.GLM(y4, X4, family=sm.families.Poisson(), offset=o4).fit(scale="X2")
res4_r = sm.GLM(y4, X4, family=sm.families.Poisson(), offset=o4).fit(cov_type="HC0")
print(pd.DataFrame({"coef": res4.params, "SE Poisson": res4.bse, "SE quasi": res4_q.bse, "SE robust": res4_r.bse,
                    "quasi / Poisson": res4_q.bse / res4.bse}, index=["const", "anneal/10C", "etch/10s", "chamber B"]))
print("sqrt(phi) =", round(np.sqrt(phi_hat), 4), "-> the quasi SEs are exactly the Poisson SEs times sqrt(phi)")
"""),
md(r"""
### 4.6 The negative binomial: a Poisson with a random rate

**Derivation (Gamma-Poisson mixture).** Suppose each wafer has its own hidden multiplier $u_i$ on the rate (local contamination), $u_i \sim \text{Gamma}(\text{shape}=1/\alpha,\ \text{scale}=\alpha)$, so $E[u_i] = 1$ and $\operatorname{Var}(u_i) = \alpha$. Given $u_i$, $y_i \sim \text{Poisson}(\mu_i u_i)$. Then by the law of total variance (m03):
$$E[y_i] = \mu_i, \qquad \operatorname{Var}(y_i) = E[\mu_i u_i] + \operatorname{Var}(\mu_i u_i) = \mu_i + \alpha\mu_i^2.$$
Integrating $u_i$ out gives the **negative binomial (NB2)** probability mass
$$P(y_i) = \frac{\Gamma(y_i + 1/\alpha)}{\Gamma(1/\alpha)\,y_i!}\Big(\frac{1}{1+\alpha\mu_i}\Big)^{1/\alpha}\Big(\frac{\alpha\mu_i}{1+\alpha\mu_i}\Big)^{y_i}.$$
$\alpha \to 0$ gives back the Poisson. Unlike quasi-Poisson, the variance grows *quadratically*, so big-$\mu$ wafers get relatively less weight in the fit; the coefficients change a little, not just the SEs.

**Fitting.** For a fixed $\alpha$ the NB2 is an exponential family with $V(\mu) = \mu + \alpha\mu^2$, so the IRLS of Part 3 fits $\beta$. To estimate $\alpha$ as well, maximise the **profile likelihood** $\ell_p(\alpha) = \ell(\hat\beta(\alpha), \alpha)$ over $\alpha$: a 1-D search wrapped around IRLS. `statsmodels`' discrete `NegativeBinomial` maximises over $(\beta, \alpha)$ jointly and must agree.

**Testing $\alpha = 0$.** LR statistic $2(\ell_{NB} - \ell_{P})$. Because $\alpha = 0$ is on the edge of the allowed range, the null distribution is a 50:50 mix of 0 and $\chi^2_1$: halve the $\chi^2_1$ p-value.
"""),
code(r"""
def nb_loglik(y, mu, alpha):
    r = 1.0 / alpha
    return np.sum(special.gammaln(y + r) - special.gammaln(r) - special.gammaln(y + 1)
                  + r * np.log(r / (r + mu)) + special.xlogy(y, mu / (r + mu)))


def nb_profile(log_alpha):
    a = np.exp(log_alpha)
    fit = glm_irls(X4, y4, "negbin", "log", offset=o4, alpha=a)
    return -nb_loglik(y4, fit["mu"], a)


opt = optimize.minimize_scalar(nb_profile, bounds=(np.log(1e-4), np.log(10.0)), method="bounded",
                               options={"xatol": 1e-10})
alpha_hat = float(np.exp(opt.x))
fit_nb = glm_irls(X4, y4, "negbin", "log", offset=o4, alpha=alpha_hat)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    res_nb = sm.NegativeBinomial(y4, X4, offset=o4, loglike_method="nb2").fit(disp=0, maxiter=500)
print("alpha: profile likelihood", round(alpha_hat, 5), "  statsmodels", round(res_nb.params[-1], 5), "  (true 0.3)")
print("beta NB scratch:", fit_nb["beta"], "\nbeta NB sm     :", res_nb.params[:-1])
print("beta Poisson   :", res4.params)
ll_nb = nb_loglik(y4, fit_nb["mu"], alpha_hat)
lr_alpha = 2 * (ll_nb - res4.llf)
print(f"LR test alpha = 0: stat = {lr_alpha:.1f}, p = {0.5 * stats.chi2.sf(lr_alpha, 1):.2g}")
print(f"AIC Poisson = {res4.aic:.1f}   AIC NB = {-2 * ll_nb + 2 * (X4.shape[1] + 1):.1f} (sm: {res_nb.aic:.1f})")
"""),
md(r"""
Plot the profile log-likelihood to *see* the estimate and its uncertainty: the 95 % profile-likelihood interval is the set of $\alpha$ where $\ell_p$ is within $\chi^2_{1,0.95}/2 = 1.92$ of its maximum.
"""),
code(r"""
a_grid = np.linspace(0.12, 0.6, 60)
prof = np.array([-nb_profile(np.log(a)) for a in a_grid])
inside = a_grid[prof >= prof.max() - stats.chi2.ppf(0.95, 1) / 2]
fig, ax = new_figure("Profile log-likelihood of alpha", "alpha", "max over beta of log-likelihood")
ax.plot(a_grid, prof)
ax.axhline(prof.max() - 1.92, color="C3", ls="--", label="max - 1.92")
ax.axvline(alpha_hat, color="k", lw=0.8, label=f"alpha hat = {alpha_hat:.3f}")
ax.axvline(0.3, color="C2", ls=":", label="true alpha = 0.3")
ax.legend()
plt.show()
print(f"approx. 95 % profile interval for alpha: [{inside.min():.3f}, {inside.max():.3f}]")
"""),
md(r"""
### 4.7 Interpreting coefficients on the log link

$\log\mu = \dots + \beta_j x_j$, so a one-unit increase of $x_j$ multiplies $\mu$ by $e^{\beta_j}$: the **rate ratio** (RR). Confidence intervals are built on the coefficient scale and then exponentiated: $[e^{\hat\beta_j - 1.96\,\text{SE}_j},\ e^{\hat\beta_j + 1.96\,\text{SE}_j}]$ (asymmetric around $e^{\hat\beta_j}$, which is correct for a ratio). The intercept with an area offset is the log **defect density** (defects per cm$^2$) of a reference wafer: all $x = 0$, i.e. nominal anneal, nominal etch, chamber A. This is why we centred the predictors.
"""),
code(r"""
names4 = ["D0 (defects/cm2)", "per +10 C anneal", "per +10 s etch", "chamber B vs A"]
ci_nb = np.column_stack([fit_nb["beta"] - 1.96 * fit_nb["se"], fit_nb["beta"] + 1.96 * fit_nb["se"]])
print(pd.DataFrame({"estimate": np.exp(fit_nb["beta"]), "CI low": np.exp(ci_nb[:, 0]), "CI high": np.exp(ci_nb[:, 1]),
                    "truth": np.exp([np.log(0.02), 0.15, -0.10, 0.30])}, index=names4))
"""),
md(r"""
### 4.8 The Gamma family: positive, skewed, constant coefficient of variation

For a lifetime, a leakage current or a rework time, the response is $> 0$ and right-skewed, and the spread is proportional to the level: a part that lives 2000 h scatters by hundreds of hours, one that lives 50 h by tens. That is $\operatorname{sd}(y) \propto \mu$, i.e. $V(\mu) = \mu^2$ and $\operatorname{Var}(y) = \phi\mu^2$, a constant **coefficient of variation** $\text{CV} = \sqrt\phi$. The Gamma distribution with shape $k$ has exactly this, with $\phi = 1/k$.

- **Link:** the canonical link is the inverse $1/\mu$, which can go negative; use the **log** link for positivity and rate-ratio coefficients ($e^{\beta_j}$ = *life ratio*).
- **Scale:** $\phi$ is unknown and estimated by the Pearson statistic $X^2/(n-p)$ (statsmodels' default); standard errors scale with $\sqrt{\hat\phi}$.
- **vs. OLS on $\log y$:** both give similar slopes (both are multiplicative models), but OLS on $\log y$ estimates $E[\log y]$, which is below $\log E[y]$ (Jensen). The Gamma GLM predicts the mean lifetime directly, with no retransformation bias. It also needs $y > 0$ strictly (one zero breaks it, like $\log 0$).
"""),
code(r"""
res_logols = sm.OLS(np.log(life["life_h"]), Xl).fit()
print(pd.DataFrame({"Gamma GLM (log link)": res_gam.params.to_numpy(), "OLS on log(y)": res_logols.params.to_numpy(),
                    "truth": [np.log(2000), -4.0, -0.02]}, index=["intercept", "per V above 1.2", "per C above 85"]))
print(f"CV estimated = sqrt(phi) = {np.sqrt(res_gam.scale):.3f}   (true 1/sqrt(2) = {1 / np.sqrt(2):.3f})")
print(f"mean life at 1.2 V, 85 C: Gamma GLM {np.exp(res_gam.params.iloc[0]):.0f} h, naive exp(OLS on log) "
      f"{np.exp(res_logols.params.iloc[0]):.0f} h, truth 2000 h  <- retransformation bias")
fig, ax = new_figure("Gamma GLM: Pearson residuals vs linear predictor", "eta", "Pearson residual / sqrt(phi)")
ax.scatter(np.log(res_gam.mu), res_gam.resid_pearson / np.sqrt(res_gam.scale), s=10)
ax.axhline(0, color="k")
plt.show()
"""),
]

# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data: what a GLM needs and how to prepare it

| Item | What the GLM needs | What to do |
|---|---|---|
| response, Poisson / NB | non-negative integer counts | never pre-divide by area (that destroys the count scale); keep counts and use an offset |
| response, Gamma | strictly positive | drop or investigate zeros; a lifetime of 0 h is a data error or needs a different model |
| response, Binomial | 0/1, or k successes of n trials | for yields pass `[k, n-k]` as two columns, or proportions with `var_weights = n` |
| exposure (area, test time, number of dies) | known and $> 0$ | enters as offset $\log(\text{exposure})$, coefficient fixed at 1 |
| numeric predictors | any real value | centre at a nominal value (intercept becomes the reference rate) and scale to a meaningful unit (per 10 C), so $e^\beta$ reads as "per 10 C" |
| categorical predictors | one-hot with a reference level | `C(chamber)` in a formula; the coefficient is the log rate ratio vs the reference |
| missing values | none | statsmodels `missing="drop"`; report how many wafers were dropped and why |
| sample size | about 10 events per coefficient | with very few counts, use exact or simulation-based tests |

### 5.1 Exposure and offset

A 300 mm wafer has more area than a 150 mm wafer, so it collects more defects at the *same* defect density $D_0$. If the density is $\lambda_i = e^{x_i^\top\beta}$ defects/cm$^2$ and the inspected area is $A_i$, then
$$\mu_i = A_i\,\lambda_i \;\Rightarrow\; \log\mu_i = \underbrace{\log A_i}_{\text{offset}} + x_i^\top\beta.$$
The offset is a column whose coefficient is **fixed at 1**, not estimated. `statsmodels` accepts it as `offset=np.log(area)` or, equivalently, `exposure=area` (it takes the log for you). The alternative of putting $\log A_i$ in $X$ as an ordinary predictor lets the data estimate its coefficient: a useful *check* (should be close to 1; much less than 1 means defects are concentrated near the edge or the area measure is wrong).
"""),
code(r"""
res_off = sm.GLM(y4, X4, family=sm.families.Poisson(), offset=o4).fit()
res_exp = sm.GLM(y4, X4, family=sm.families.Poisson(), exposure=df4["area_cm2"].to_numpy()).fit()
res_free = sm.GLM(y4, np.column_stack([X4, o4]), family=sm.families.Poisson()).fit()
res_none = sm.GLM(y4, X4, family=sm.families.Poisson()).fit()
print("offset == exposure:", np.allclose(res_off.params, res_exp.params))
print(f"log(area) as a free predictor: coefficient = {res_free.params[-1]:.3f} +/- {res_free.bse[-1]:.3f} (should be ~1)")
print(f"dispersion with offset {res_off.pearson_chi2 / res_off.df_resid:.2f}, without offset "
      f"{res_none.pearson_chi2 / res_none.df_resid:.2f}  <- area differences look like extra noise")
"""),
md(r"""
### 5.2 Aggregation does not change a Poisson fit

A sum of independent Poissons is Poisson, and the score equations only involve sums of $y$ and $\mu$ per covariate pattern. So if the predictors are categorical, you may aggregate wafers that share the same predictor values (add the counts and the areas) and get **identical** coefficients from far fewer rows. Useful for millions of dies: fit counts per (lot, tool, recipe) cell instead of one row per die. The *deviance* and dispersion change (fewer, larger cells), so judge goodness of fit on the level that matches your question.
"""),
code(r"""
Xc = sm.add_constant((df4["chamber"] == "B").astype(float).to_numpy())
res_rows = sm.GLM(y4, Xc, family=sm.families.Poisson(), offset=o4).fit()
agg = df4.groupby("chamber").agg(defects=("defects", "sum"), area_cm2=("area_cm2", "sum")).reset_index()
Xa = sm.add_constant((agg["chamber"] == "B").astype(float).to_numpy())
res_agg = sm.GLM(agg["defects"], Xa, family=sm.families.Poisson(), offset=np.log(agg["area_cm2"])).fit()
print(agg)
print("per-wafer fit  :", res_rows.params, "\naggregated fit :", res_agg.params.to_numpy())
"""),
md(r"""
### 5.3 Other preparation points

- **Scaling:** IRLS does not care about the scale of $X$ (it solves normal equations), but very large values make $e^{\eta}$ overflow during the first steps. Centring and a sensible unit avoid it and make the intercept meaningful.
- **Transforming predictors:** a log link already makes effects multiplicative. If a predictor acts as a power law (defects $\propto$ particle count$^{b}$), enter $\log x$.
- **No leakage:** predictors must exist *before* the count is observed. A "number of reworks" column recorded after inspection is caused by the defects, not a cause.
- **Outliers:** one wafer with a scratch (500 defects) dominates a Poisson fit (its weight is $\mu_i$). Look at the largest Pearson residuals and Cook's distance (`res.get_influence().cooks_distance`), and prefer NB, which down-weights large counts.
"""),
]

# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library versions: statsmodels and scikit-learn

Use **statsmodels** to *explain* (standard errors, tests, deviance, offsets, every family). Use **scikit-learn** to *predict* inside a pipeline (cross-validation, regularisation). sklearn has no offset argument; Part 6.4 shows the exact workaround.

### 6.1 `sm.GLM(endog, exog, family, offset, exposure, freq_weights, var_weights, missing)`

| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `endog` | the response $y$ | counts / 0-1 / positive values | must match the family |
| `exog` | the design matrix $X$ | `sm.add_constant(X)` | **the array API does not add an intercept**; the formula API `smf.glm` does |
| `family` | distribution + link | `sm.families.Poisson()` for counts; `NegativeBinomial(alpha=a)` with a known $\alpha$; `Gamma(link=sm.families.links.Log())` for lifetimes; `Binomial()` for pass/fail | each family has a default canonical link; pass `link=` to change it |
| `offset` | known term added to $\eta$, coefficient fixed at 1 | `np.log(area)` | the exposure correction of 5.1 |
| `exposure` | same, given on the original scale (statsmodels logs it) | either `offset` or `exposure`, never both | only valid with the log link |
| `freq_weights` | "this row stands for $w$ identical rows" | `None` unless rows are deduplicated | changes $n$ and the degrees of freedom |
| `var_weights` | "this row's variance is $\phi V(\mu)/w$" | `None`; `n` for binomial proportions | e.g. a yield measured on $n$ dies |
| `missing` | NaN handling | `"drop"` | the default `"none"` gives NaN results |

### 6.2 `.fit(method, maxiter, tol, scale, cov_type, start_params)`

| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `method` | fitting algorithm | `"IRLS"` (default) | Newton/Fisher scoring, exactly Part 3; fast and reliable |
| `maxiter` | maximum iterations | `100` (default) | IRLS needs 5-25; hitting the limit means a problem (separation, bad link) |
| `tol` | convergence tolerance on the deviance | `1e-8` (default) | tighter has no practical benefit |
| `scale` | the dispersion $\phi$ used for SEs | `None` (1 for Poisson/Binomial, Pearson for Gaussian/Gamma); `"X2"` for quasi-Poisson | `"X2"` = Pearson $X^2/(n-p)$, `"dev"` = $D/(n-p)$ |
| `cov_type` | how SEs are computed | `"nonrobust"` if the dispersion is about 1; `"HC0"` otherwise; `"cluster"` with `cov_kwds={"groups": lot}` when wafers of a lot share errors | sandwich SEs stay valid when the variance function is wrong |
| `start_params` | starting $\beta$ | `None` | only needed for awkward links (identity with Poisson) |

Family-specific: `sm.families.NegativeBinomial(alpha=1.0)` uses a **fixed** $\alpha$ (default 1, almost never right); estimate it first (Part 4.6) with `sm.NegativeBinomial(y, X, offset=..., loglike_method="nb2").fit()` or the profile likelihood, then pass it. Link classes: `sm.families.links.Log()`, `Logit()`, `Identity()`, `InversePower()`, `Sqrt()`, `CLogLog()`.

### 6.3 The GLM summary, line by line
"""),
code(r"""
df4["anneal10"] = (df4["anneal_c"] - 1000) / 10
df4["etch10"] = (df4["etch_s"] - 60) / 10
res_f = smf.glm("defects ~ anneal10 + etch10 + C(chamber)", data=df4,
                family=sm.families.NegativeBinomial(alpha=alpha_hat), offset=np.log(df4["area_cm2"])).fit()
print(res_f.summary())
order = ["Intercept", "anneal10", "etch10", "C(chamber)[T.B]"]      # the formula API puts C(...) terms first
print("same as Part 4.6 from scratch:", np.allclose(res_f.params[order].to_numpy(), fit_nb["beta"]),
      np.allclose(res_f.bse[order].to_numpy(), fit_nb["se"]))
"""),
md(r"""
*Top-left block (the setup)*
| Line | Meaning |
|---|---|
| Dep. Variable | the response column |
| Model / Model Family / Link Function | GLM, the family (NegativeBinomial with the $\alpha$ we passed) and the link (Log) |
| Method | IRLS (Part 3) |
| Date / Time | when it was fitted |
| No. Iterations | IRLS steps until the deviance stopped changing (5-25 is normal) |
| Covariance Type | `nonrobust` = $\hat\phi(X^\top WX)^{-1}$; `HC0` = sandwich |

*Top-right block (overall fit)*
| Line | Meaning | What to look for |
|---|---|---|
| No. Observations | rows used | equals your wafer count after dropping NaN |
| Df Residuals | $n - p$ | denominator of the dispersion ratios |
| Df Model | $p - 1$ slopes | |
| Scale | $\phi$ used for the SEs | 1.0 for Poisson/NB/Binomial; estimated for Gaussian/Gamma or with `scale="X2"` |
| Log-Likelihood | $\ell(\hat\beta)$ | feeds AIC and LR tests |
| Deviance | $D$ (Part 4.1) | $D/(n-p)$ near 1 means the variance function fits |
| Pearson chi2 | $X^2 = \sum r_P^2$ | $X^2/(n-p)$ is the dispersion check; here near 1 because NB absorbed the overdispersion |
| Pseudo R-squ. (CS) | Cox-Snell: $1 - e^{2(\ell_0 - \ell)/n}$ | a rough "share explained"; never compare it with an OLS $R^2$ |

*Coefficient table*
| Column | Meaning |
|---|---|
| coef | $\hat\beta_j$ on the log scale; $e^{\hat\beta_j}$ is the rate ratio |
| std err | $\sqrt{[\hat\phi(X^\top \hat WX)^{-1}]_{jj}}$ |
| z | Wald statistic coef / std err (normal reference: a large-sample result, hence z not t) |
| P>\|z\| | two-sided Wald p-value; Practical Statistics for Data Scientists › Ch. 5 › p.235 advises reading it as relative importance, not as a formal decision |
| [0.025 0.975] | 95 % Wald CI on the log scale; exponentiate both ends for the rate-ratio CI |

What the summary does **not** show: whether overdispersion was dealt with (compare Pearson chi2 / Df Residuals yourself), influence, and residual plots. Get them from `res.resid_pearson`, `res.resid_deviance`, `res.get_influence()`.
"""),
md(r"""
### 6.4 scikit-learn: `PoissonRegressor`, `GammaRegressor`, `TweedieRegressor`

| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `alpha` | strength of an L2 (ridge, m08) penalty | `0` to reproduce statsmodels; tune by CV for prediction | **the default is 1.0**, which shrinks every coefficient: the most common surprise |
| `fit_intercept` | add an intercept | `True` | as in m07 |
| `solver` | optimiser | `"newton-cholesky"` | Newton, like IRLS; best for $n \gg p$ and one-hot features. `"lbfgs"` (default) for many features |
| `max_iter` | iteration limit | `1000` | the default 100 can stop early with lbfgs |
| `tol` | stopping tolerance | `1e-8` when comparing with statsmodels | the default 1e-4 is loose |
| `warm_start` | start from the previous fit | `False` | only for regularisation paths |
| `power` (Tweedie only) | variance power $V(\mu) = \mu^{p}$ | 0 Gaussian, 1 Poisson, 2 Gamma, 1-2 compound Poisson-Gamma | 1.5 suits "mostly zero, sometimes large" (e.g. rework cost) |
| `link` (Tweedie only) | link | `"log"` | `"auto"` picks log for power > 0 |

**The offset workaround.** sklearn has no `offset`, but with a log link fitting the **rate** $y_i/A_i$ with `sample_weight` $=A_i$ gives exactly the offset model. Why: the weighted Poisson deviance of the rate, $A_i\cdot d(y_i/A_i, \lambda_i)$, equals $d(y_i, A_i\lambda_i)$ (expand $d$ from 4.1: every term scales by $A_i$), so both objectives are the same function of $\beta$.
"""),
code(r"""
rate = y4 / df4["area_cm2"].to_numpy()
pr = PoissonRegressor(alpha=0.0, fit_intercept=True, solver="newton-cholesky", max_iter=1000, tol=1e-10)
pr.fit(X4[:, 1:], rate, sample_weight=df4["area_cm2"].to_numpy())
print("sklearn  :", np.r_[pr.intercept_, pr.coef_])
print("statsmodels Poisson with offset:", res4.params)
print("identical:", np.allclose(np.r_[pr.intercept_, pr.coef_], res4.params, atol=1e-6))
pr_default = PoissonRegressor().fit(X4[:, 1:], rate, sample_weight=df4["area_cm2"].to_numpy())
print("with the default alpha=1.0 (penalised):", np.r_[pr_default.intercept_, pr_default.coef_], "<- shrunk towards 0")

gr = GammaRegressor(alpha=0.0, solver="newton-cholesky", max_iter=1000, tol=1e-10).fit(Xl[:, 1:], life["life_h"])
tw = TweedieRegressor(power=2, link="log", alpha=0.0, solver="newton-cholesky", max_iter=1000, tol=1e-10).fit(Xl[:, 1:], life["life_h"])
print("GammaRegressor = Tweedie(power=2) = statsmodels Gamma:",
      np.allclose(np.r_[gr.intercept_, gr.coef_], res_gam.params, atol=1e-6), np.allclose(np.r_[tw.intercept_, tw.coef_], res_gam.params, atol=1e-6))
"""),
]

# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes, each with a check

### 7.1 Ignoring overdispersion: intervals that are too narrow

Check: simulate many data sets from a known NB truth, fit a plain Poisson and an NB each time, and count how often the 95 % CI contains the true anneal coefficient (0.15). A correct 95 % interval covers it about 95 % of the time.
"""),
code(r"""
cover = {"Poisson": 0, "quasi-Poisson": 0, "robust HC0": 0, "NB (true alpha)": 0}
n_rep = 200
for rep in range(n_rep):
    d = wafer_defects(300, alpha=0.3, seed=1000 + rep)
    Xr = np.column_stack([np.ones(len(d)), (d["anneal_c"] - 1000) / 10, (d["etch_s"] - 60) / 10, (d["chamber"] == "B")])
    orr = np.log(d["area_cm2"].to_numpy())
    mod = sm.GLM(d["defects"].to_numpy(), Xr.astype(float), family=sm.families.Poisson(), offset=orr)
    fits = {"Poisson": mod.fit(), "quasi-Poisson": mod.fit(scale="X2"), "robust HC0": mod.fit(cov_type="HC0"),
            "NB (true alpha)": sm.GLM(d["defects"].to_numpy(), Xr.astype(float), family=sm.families.NegativeBinomial(alpha=0.3), offset=orr).fit()}
    for k, f in fits.items():
        lo_, hi_ = f.conf_int()[1]
        cover[k] += lo_ <= 0.15 <= hi_
print({k: f"{v / n_rep:.1%}" for k, v in cover.items()}, "  target 95 %")
"""),
md(r"""
### 7.2 Forgetting the offset

Without $\log(\text{area})$ the model attributes the area differences to noise (higher dispersion, Part 5.1) or, worse, to any predictor that is correlated with wafer size (e.g. if one chamber only runs 300 mm wafers, "chamber" absorbs the area effect). Check: add $\log(\text{area})$ as a free predictor; its coefficient should be close to 1.

### 7.3 Excess zeros

Some wafers may have zero defects for a reason the model does not know (a clean tool after maintenance). Check: compare the observed number of zero counts with the number the model expects, $\sum_i P(y_i = 0 \mid \hat\mu_i)$. Far more observed zeros points to a zero-inflated or hurdle model (`statsmodels.discrete.count_model.ZeroInflatedPoisson`).
"""),
code(r"""
exp_zero_p = stats.poisson.pmf(0, mu4).sum()
r_nb = 1 / alpha_hat
exp_zero_nb = stats.nbinom.pmf(0, r_nb, r_nb / (r_nb + fit_nb["mu"])).sum()
print(f"observed zero-defect wafers: {np.sum(y4 == 0)}   expected under Poisson: {exp_zero_p:.1f}   under NB: {exp_zero_nb:.1f}")
"""),
md(r"""
### 7.4 Wrong link or a missing curvature

An identity link on counts lets $\mu$ go negative and assumes additive effects. Check: plot Pearson residuals against each predictor; a systematic curve means the link or the functional form is wrong. Compare links by AIC on the same family.
"""),
code(r"""
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    res_id = sm.GLM(y4, X4 * np.exp(o4)[:, None], family=sm.families.Poisson(link=sm.families.links.Identity())).fit()
print(f"AIC log link {res4.aic:.1f}   identity link (density x area, additive) {res_id.aic:.1f}")
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, r, name in [(axes[0], res4, "log link"), (axes[1], res_id, "identity link")]:
    ax.scatter(df4["anneal_c"], r.resid_pearson, s=10)
    smooth = pd.Series(r.resid_pearson).groupby(pd.cut(df4["anneal_c"], 8), observed=True).mean()
    ax.plot([iv.mid for iv in smooth.index], smooth.to_numpy(), "C1o-", label="binned mean")
    ax.axhline(0, color="k")
    ax.set(title=f"Pearson residuals vs anneal ({name})", xlabel="anneal (C)", ylabel="r_P")
    ax.legend()
plt.tight_layout()
plt.show()
"""),
md(r"""
### 7.5 OLS on counts, and OLS on log counts

Check: count negative predictions from OLS, and note that $\log(y)$ is undefined for zero-defect wafers (they would be silently dropped or need an arbitrary $+1$).
"""),
code(r"""
ols_counts = sm.OLS(y4, np.column_stack([X4, df4["area_cm2"]])).fit()
grid_x = np.column_stack([np.ones(5), [-4, -2, 0, 2, 4], [2, 2, 2, 2, 2], [0, 0, 0, 0, 0], [140.0] * 5])
print("OLS predictions for 150 mm wafers at extreme settings:", ols_counts.predict(grid_x).round(2))
print("zero-defect wafers that log(y) would drop:", int(np.sum(y4 == 0)))
"""),
md(r"""
### 7.6 Extrapolating an exponential

On the log link a small coefficient error becomes a large multiplicative error far from the data: predicted defects at anneal 1100 C (outside the 955-1045 C seen) rest entirely on the assumption of a straight line on the log scale. Check: compare every prediction point with the training range of each predictor (the m07 `extrapolation_flag` idea) and report the CI, which widens quickly.

### 7.7 Gamma with a zero response; non-convergence

The Gamma deviance contains $\log(y)$, which is undefined at $y = 0$. Depending on the version, `sm.families.Gamma` raises, returns NaN or (as here) silently clips $y$ to a tiny positive number, which drags the fit. Check `(y <= 0).sum()` first. If IRLS reports many iterations or a `PerfectSeparationWarning` (binomial), a predictor separates the classes perfectly (m09) or the link pushes $\mu$ out of range.
"""),
code(r"""
y_bad = life["life_h"].to_numpy().copy()
y_bad[0] = 0.0
print("responses <= 0:", int((y_bad <= 0).sum()))
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bad = sm.GLM(y_bad, Xl, family=sm.families.Gamma(link=sm.families.links.Log())).fit()
    print(f"no error, but statsmodels silently clipped the zero to a tiny positive value: deviance "
          f"{bad.deviance:.1f} vs {res_gam.deviance:.1f} without it; coefficients moved from "
          f"{res_gam.params.to_numpy().round(3)} to {bad.params.round(3)}")
except Exception as exc:
    print("Gamma fit failed:", type(exc).__name__, exc)
"""),
]

# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to test data: defect counts per wafer

**Problem.** 400 inspected wafers from three wafer sizes, two etch chambers, varying anneal temperature and etch time. Questions from the fab: (1) which process parameters drive the defect density, and by how much; (2) is chamber B worse; (3) what is a sensible upper control limit for the defect count of a 300 mm wafer at nominal settings?

Workflow: look at the rates, fit Poisson with the area offset, check dispersion, switch to NB if needed, interpret the rate ratios, and use the fitted distribution (not a Gaussian $\mu + 3\sigma$) for the limit.
"""),
code(r"""
wd = wafer_defects(400, alpha=0.25, seed=21)
wd["density"] = wd["defects"] / wd["area_cm2"]
print(wd.groupby(["wafer_mm", "chamber"])["density"].agg(["count", "mean", "std"]).round(4))
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].scatter(wd["area_cm2"], wd["defects"], c=(wd["chamber"] == "B"), cmap="coolwarm", s=12)
axes[0].set(title="defects grow with area (red = chamber B)", xlabel="inspected area (cm2)", ylabel="defects")
axes[1].scatter(wd["anneal_c"], wd["density"], s=12)
axes[1].set(title="density vs anneal", xlabel="anneal (C)", ylabel="defects / cm2")
plt.tight_layout()
plt.show()
"""),
code(r"""
wd["anneal10"] = (wd["anneal_c"] - 1000) / 10
wd["etch10"] = (wd["etch_s"] - 60) / 10
formula = "defects ~ anneal10 + etch10 + C(chamber)"
pois = smf.glm(formula, data=wd, family=sm.families.Poisson(), offset=np.log(wd["area_cm2"])).fit()
disp = pois.pearson_chi2 / pois.df_resid
print(f"Poisson dispersion X2/(n-p) = {disp:.2f}")
Xw = pois.model.exog
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    nb_disc = sm.NegativeBinomial(wd["defects"].to_numpy(), Xw, offset=np.log(wd["area_cm2"]).to_numpy(),
                                  loglike_method="nb2").fit(disp=0, maxiter=500)
a_w = float(nb_disc.params[-1])
nb = smf.glm(formula, data=wd, family=sm.families.NegativeBinomial(alpha=a_w), offset=np.log(wd["area_cm2"])).fit()
print(f"alpha = {a_w:.3f};  AIC Poisson {pois.aic:.1f}  vs  NB {nb_disc.aic:.1f};  NB dispersion {nb.pearson_chi2 / nb.df_resid:.2f}")
ci = np.exp(nb.conf_int())
table = pd.DataFrame({"rate ratio": np.exp(nb.params), "CI low": ci[0], "CI high": ci[1], "p": nb.pvalues})
print(table.round(4))
"""),
md(r"""
**Reading it.** The intercept is the reference defect density (defects/cm$^2$ for chamber A at 1000 C and 60 s). Each +10 C of anneal multiplies the density by the anneal rate ratio; each +10 s of etch reduces it; chamber B runs a fixed percentage higher. All with intervals that honour the overdispersion. With the Poisson SEs the intervals would be about $\sqrt{\phi}$ times too narrow (Part 7.1).

**A control limit from the fitted distribution.** For a 300 mm wafer at nominal settings in chamber B, the predicted mean is $\hat\mu_0 = A_0\,e^{x_0^\top\hat\beta}$, and the count follows NB($\hat\mu_0, \hat\alpha$). The upper limit at the same false-alarm rate as a 3-sigma chart (0.135 %) is the 99.865 % quantile of that distribution. A Poisson or Gaussian limit would be far too tight, giving false alarms on normal wafers.
"""),
code(r"""
area300 = np.pi * (300 / 20 - 0.3) ** 2
new = pd.DataFrame({"anneal10": [0.0], "etch10": [0.0], "chamber": ["B"]})
mu0 = float(nb.predict(new, offset=np.log([area300]))[0])
r0 = 1 / a_w
ucl_nb = stats.nbinom.ppf(0.99865, r0, r0 / (r0 + mu0))
ucl_pois = stats.poisson.ppf(0.99865, mu0)
ucl_gauss = mu0 + 3 * np.sqrt(mu0)
print(f"expected defects mu0 = {mu0:.1f};  UCL NB = {ucl_nb:.0f}, Poisson = {ucl_pois:.0f}, mu + 3 sqrt(mu) = {ucl_gauss:.1f}")
sim = wafer_defects(20000, alpha=0.25, seed=99)
mask = (sim["wafer_mm"] == 300) & (sim["chamber"] == "B") & (sim["anneal_c"].between(995, 1005)) & (sim["etch_s"].between(55, 65))
print(f"false-alarm rate on fresh nominal 300 mm chamber-B wafers (n = {mask.sum()}): "
      f"NB limit {np.mean(sim.loc[mask, 'defects'] > ucl_nb):.2%}, Poisson limit {np.mean(sim.loc[mask, 'defects'] > ucl_pois):.2%}")
"""),
md(r"""
### What this result does and does not support

- It supports *multiplicative* effects of anneal, etch time and chamber on the defect **density**, with honest (NB) intervals, on the range of settings seen (955-1045 C, 40-80 s).
- It does **not** prove causation: chamber B may also run different lots or products. A designed experiment, or at least checking the lot mix per chamber, is needed before changing a recipe.
- The NB limit assumes the wafer-to-wafer variability (alpha) stays as in the training period. Re-estimate it after tool maintenance.

**Summary of the module**
- GLM = linear predictor + link + exponential-family distribution. OLS and logistic regression are two special cases.
- All GLMs are fitted by IRLS = Newton on the log-likelihood = repeated weighted least squares.
- Deviance replaces RSS; LR tests compare nested models; AIC compares anything fitted to the same $y$.
- Counts: Poisson with $\log$(exposure) as offset; check $X^2/(n-p)$; if $\gg 1$ use NB (or quasi/robust SEs).
- Positive skewed data: Gamma with a log link.

Now open `assignment.ipynb`.
"""),
]

# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = r"""
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats, special
from dslearn.data import wafer_defects
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m10_glms")
df = wafer_defects(n=250, alpha=0.3, seed=11)
print(df.head())
"""

TASKS = [
    (r"""**Task 1 (Poisson log-likelihood).** Write `poisson_loglik(beta, X, y, offset)` returning $\ell(\beta) = \sum_i \big(y_i\eta_i - e^{\eta_i} - \log y_i!\big)$ with $\eta = \text{offset} + X\beta$ (Part 2.3). Use `special.gammaln(y + 1)` for $\log y!$.""",
     "def poisson_loglik(beta, X, y, offset):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def poisson_loglik(beta, X, y, offset):\n    eta = np.asarray(offset, dtype=float) + np.asarray(X, dtype=float) @ np.asarray(beta, dtype=float)\n    y = np.asarray(y, dtype=float)\n    return float(np.sum(y * eta - np.exp(eta) - special.gammaln(y + 1)))",
     r"""_rng = np.random.default_rng(0)
_A = np.column_stack([np.ones(20), _rng.normal(size=20)])
_y = _rng.poisson(3, 20)
_o = np.log(_rng.uniform(1, 2, 20))
_b = np.array([0.5, 0.2])
check_function("T1 poisson_loglik", poisson_loglik, [
    ((_b, _A, _y, _o), stats.poisson.logpmf(_y, np.exp(_o + _A @ _b)).sum()),
    ((np.zeros(2), _A, _y, np.zeros(20)), stats.poisson.logpmf(_y, 1.0).sum()),
])"""),
    (r"""**Task 2 (IRLS from scratch).** Write `poisson_irls(X, y, offset, n_iter=50)` returning $\hat\beta$ for Poisson regression with a log link. Start from $\mu = (y + \bar y)/2$, $\eta = \log\mu$, then repeat: $z = (\eta - o) + (y-\mu)/\mu$, $W = \operatorname{diag}(\mu)$, $\beta = (X^\top W X)^{-1}X^\top W z$, $\eta = o + X\beta$, $\mu = e^\eta$ (Part 2.4). A fixed number of iterations is fine.""",
     "def poisson_irls(X, y, offset, n_iter=50):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def poisson_irls(X, y, offset, n_iter=50):\n    X = np.asarray(X, dtype=float)\n    y = np.asarray(y, dtype=float)\n    o = np.asarray(offset, dtype=float)\n    mu = (y + y.mean()) / 2\n    eta = np.log(mu)\n    for _ in range(n_iter):\n        z = (eta - o) + (y - mu) / mu\n        XtW = X.T * mu\n        beta = np.linalg.solve(XtW @ X, XtW @ z)\n        eta = o + X @ beta\n        mu = np.exp(eta)\n    return beta",
     r"""_rng = np.random.default_rng(1)
_A = np.column_stack([np.ones(200), _rng.normal(size=(200, 2))])
_o = np.log(_rng.uniform(1, 3, 200))
_y = _rng.poisson(np.exp(_o + _A @ np.array([0.3, 0.5, -0.4])))
check_function("T2 poisson_irls", poisson_irls, [
    ((_A, _y, _o), sm.GLM(_y, _A, family=sm.families.Poisson(), offset=_o).fit().params),
], tol=1e-6)"""),
    (r"""**Task 3 (fit the wafer data).** Build `X_w` with the columns `[1, (anneal_c - 1000)/10, (etch_s - 60)/10, chamber_B]` (chamber_B = 1.0 for chamber "B"), `y_w` = defect counts, `off_w` = $\log(\text{area\_cm2})$, and fit `beta_w = poisson_irls(X_w, y_w, off_w)`.""",
     "X_w = None         # YOUR CODE HERE\ny_w = None\noff_w = None\nbeta_w = None",
     "X_w = np.column_stack([np.ones(len(df)), (df['anneal_c'] - 1000) / 10, (df['etch_s'] - 60) / 10,\n                       (df['chamber'] == 'B').astype(float)])\ny_w = df['defects'].to_numpy()\noff_w = np.log(df['area_cm2'].to_numpy())\nbeta_w = poisson_irls(X_w, y_w, off_w)",
     r"""_Xr = np.column_stack([np.ones(len(df)), (df["anneal_c"] - 1000) / 10, (df["etch_s"] - 60) / 10,
                       (df["chamber"] == "B").astype(float)])
_or = np.log(df["area_cm2"].to_numpy())
_res = sm.GLM(df["defects"].to_numpy(), _Xr, family=sm.families.Poisson(), offset=_or).fit()
check_array("T3 X_w", X_w, _Xr)
check_array("T3 off_w", off_w, _or)
check_array("T3 beta_w", beta_w, _res.params, tol=1e-6)"""),
    (r"""**Task 4 (standard errors).** With $\hat\mu = e^{o + X\hat\beta}$, compute `mu_w` and `se_w` $= \sqrt{\operatorname{diag}\big((X^\top \hat W X)^{-1}\big)}$, $\hat W = \operatorname{diag}(\hat\mu)$ (Part 2.6, $\phi = 1$).""",
     "mu_w = None        # YOUR CODE HERE\nse_w = None",
     "mu_w = np.exp(off_w + X_w @ beta_w)\nse_w = np.sqrt(np.diag(np.linalg.inv((X_w.T * mu_w) @ X_w)))",
     r"""check_array("T4 mu_w", mu_w, _res.mu, tol=1e-6)
check_array("T4 se_w", se_w, _res.bse, tol=1e-6)"""),
    (r"""**Task 5 (deviance and null deviance).** `dev_w` $= 2\sum[y\log(y/\hat\mu) - (y-\hat\mu)]$ (use `special.xlogy` so that $0\log 0 = 0$). `null_dev_w` is the same formula with the intercept-plus-offset model, whose fitted mean is $\mu^{(0)}_i = A_i \cdot \sum y / \sum A$ (one common defect density).""",
     "dev_w = None       # YOUR CODE HERE\nnull_dev_w = None",
     "dev_w = 2 * np.sum(special.xlogy(y_w, y_w / mu_w) - (y_w - mu_w))\n_A_w = np.exp(off_w)\n_mu0 = _A_w * y_w.sum() / _A_w.sum()\nnull_dev_w = 2 * np.sum(special.xlogy(y_w, y_w / _mu0) - (y_w - _mu0))",
     r"""check("T5 dev_w", dev_w, _res.deviance, tol=1e-6)
check("T5 null_dev_w", null_dev_w, _res.null_deviance, tol=1e-6)"""),
    (r"""**Task 6 (dispersion).** `pearson_chi2_w` $= \sum (y-\hat\mu)^2/\hat\mu$ and `phi_w` $= X^2/(n-p)$ (Part 4.5).""",
     "pearson_chi2_w = None   # YOUR CODE HERE\nphi_w = None",
     "pearson_chi2_w = np.sum((y_w - mu_w) ** 2 / mu_w)\nphi_w = pearson_chi2_w / (X_w.shape[0] - X_w.shape[1])",
     r"""check("T6 pearson_chi2_w", pearson_chi2_w, _res.pearson_chi2, tol=1e-6)
check("T6 phi_w", phi_w, _res.pearson_chi2 / _res.df_resid, tol=1e-6)"""),
    (r"""**Task 7 (likelihood-ratio test).** Refit without the etch column (column 2) using your `poisson_irls`, and compute `lr_etch` $= D_{\text{reduced}} - D_{\text{full}}$ and `p_etch` from $\chi^2_1$ (Part 4.3).""",
     "lr_etch = None     # YOUR CODE HERE\np_etch = None",
     "_Xred = np.delete(X_w, 2, axis=1)\n_mur = np.exp(off_w + _Xred @ poisson_irls(_Xred, y_w, off_w))\n_devr = 2 * np.sum(special.xlogy(y_w, y_w / _mur) - (y_w - _mur))\nlr_etch = _devr - dev_w\np_etch = stats.chi2.sf(lr_etch, 1)",
     r"""_red = sm.GLM(df["defects"].to_numpy(), np.delete(_Xr, 2, axis=1), family=sm.families.Poisson(), offset=_or).fit()
check("T7 lr_etch", lr_etch, _red.deviance - _res.deviance, tol=1e-6)
check("T7 p_etch", p_etch, stats.chi2.sf(_red.deviance - _res.deviance, 1), tol=1e-6)"""),
    (r"""**Task 8 (AIC).** `aic_w` $= -2\ell(\hat\beta) + 2p$, using your `poisson_loglik` (Part 4.2).""",
     "aic_w = None       # YOUR CODE HERE",
     "aic_w = -2 * poisson_loglik(beta_w, X_w, y_w, off_w) + 2 * X_w.shape[1]",
     r"""check("T8 aic_w", aic_w, _res.aic, tol=1e-6)"""),
    (r"""**Task 9 (residuals).** Compute the Pearson residuals `r_pearson` $= (y-\hat\mu)/\sqrt{\hat\mu}$ and the deviance residuals `r_deviance` $= \operatorname{sign}(y-\hat\mu)\sqrt{d_i}$ (Part 4.4).""",
     "r_pearson = None   # YOUR CODE HERE\nr_deviance = None",
     "r_pearson = (y_w - mu_w) / np.sqrt(mu_w)\nr_deviance = np.sign(y_w - mu_w) * np.sqrt(2 * (special.xlogy(y_w, y_w / mu_w) - (y_w - mu_w)))",
     r"""check_array("T9 r_pearson", r_pearson, _res.resid_pearson, tol=1e-6)
check_array("T9 r_deviance", r_deviance, _res.resid_deviance, tol=1e-6)"""),
    (r"""**Task 10 (chamber rate ratio with an honest interval).** `rr_chamber` $= e^{\hat\beta_3}$. Then the **quasi-Poisson** 95 % CI `rr_ci_quasi` $= [e^{\hat\beta_3 - z\,\text{SE}_3\sqrt{\hat\phi}},\ e^{\hat\beta_3 + z\,\text{SE}_3\sqrt{\hat\phi}}]$ with $z$ = `stats.norm.ppf(0.975)` (Parts 4.5 and 4.7).""",
     "rr_chamber = None  # YOUR CODE HERE\nrr_ci_quasi = None",
     "rr_chamber = np.exp(beta_w[3])\n_z = stats.norm.ppf(0.975)\n_s = se_w[3] * np.sqrt(phi_w)\nrr_ci_quasi = np.exp(np.array([beta_w[3] - _z * _s, beta_w[3] + _z * _s]))",
     r"""_resq = sm.GLM(df["defects"].to_numpy(), _Xr, family=sm.families.Poisson(), offset=_or).fit(scale="X2")
check("T10 rr_chamber", rr_chamber, np.exp(_res.params[3]), tol=1e-6)
check_array("T10 rr_ci_quasi", rr_ci_quasi, np.exp(_resq.conf_int(alpha=0.05)[3]), tol=1e-6)"""),
    (r"""**Task 11 (negative binomial alpha and a control limit).** (a) Estimate the NB2 overdispersion with the Cameron-Trivedi regression (Part 4.5): `alpha_ct` = slope of a no-intercept least-squares fit of $a_i = ((y_i-\hat\mu_i)^2 - y_i)/\hat\mu_i$ on $\hat\mu_i$, i.e. $\sum \hat\mu_i a_i / \sum \hat\mu_i^2$. (b) For a new 300 mm wafer (area $\pi(14.7)^2$ cm$^2$) at nominal anneal and etch in chamber B, compute the predicted mean `mu_new` from your Poisson fit and the upper control limit `ucl_nb` = 99.865 % quantile of NB with mean `mu_new` and $\alpha$ = `alpha_ct` (scipy: `stats.nbinom.ppf(q, r, r / (r + mu))` with $r = 1/\alpha$).""",
     "alpha_ct = None    # YOUR CODE HERE\nmu_new = None\nucl_nb = None",
     "_a = ((y_w - mu_w) ** 2 - y_w) / mu_w\nalpha_ct = np.sum(mu_w * _a) / np.sum(mu_w ** 2)\nmu_new = np.exp(np.log(np.pi * 14.7 ** 2) + np.array([1.0, 0.0, 0.0, 1.0]) @ beta_w)\n_r = 1 / alpha_ct\nucl_nb = stats.nbinom.ppf(0.99865, _r, _r / (_r + mu_new))",
     r"""_mu = _res.mu
_ct = sm.OLS(((df["defects"].to_numpy() - _mu) ** 2 - df["defects"].to_numpy()) / _mu, _mu).fit().params[0]
_mun = float(_res.predict(np.array([[1.0, 0.0, 0.0, 1.0]]), offset=np.log([np.pi * 14.7 ** 2]))[0])
check("T11 alpha_ct", alpha_ct, _ct, tol=1e-6)
check("T11 mu_new", mu_new, _mun, tol=1e-6)
check("T11 ucl_nb", ucl_nb, stats.nbinom.ppf(0.99865, 1 / _ct, (1 / _ct) / (1 / _ct + _mun)))"""),
    (r"""**Task 12 (interpretation).** Answer from your results:
- `overdispersed`: is `phi_w` above 1.5? (`True` / `False`)
- `poisson_se_trustworthy`: can you trust the plain Poisson standard errors from Task 4 for a decision? (`True` / `False`)
- `chamber_b_worse`: does the quasi-Poisson CI of the chamber rate ratio lie entirely above 1? (`True` / `False`)
- `offset_coefficient`: the coefficient that the offset $\log(\text{area})$ carries in the model (a number).""",
     "overdispersed = None    # YOUR CODE HERE\npoisson_se_trustworthy = None\nchamber_b_worse = None\noffset_coefficient = None",
     "overdispersed = bool(phi_w > 1.5)\npoisson_se_trustworthy = not overdispersed\nchamber_b_worse = bool(rr_ci_quasi[0] > 1)\noffset_coefficient = 1.0",
     r"""_phi = _res.pearson_chi2 / _res.df_resid
check("T12 overdispersed", overdispersed, bool(_phi > 1.5))
check("T12 poisson_se_trustworthy", poisson_se_trustworthy, not bool(_phi > 1.5))
check("T12 chamber_b_worse", chamber_b_worse, bool(np.exp(_resq.conf_int(alpha=0.05)[3][0]) > 1))
check("T12 offset_coefficient", offset_coefficient, 1.0)"""),
]


def build(kind: str):
    head = (f"# m10 Generalised linear models: {kind}\n\n"
            "Data: 250 inspected wafers (`df`) with inspected area, anneal temperature, etch time, etch chamber and "
            "the defect count. Write your code in the cells marked `# YOUR CODE HERE`, then run the check cell "
            "below it. Tasks build on each other: run them in order.")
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
    print("wrote", OUT)


if __name__ == "__main__":
    main()
