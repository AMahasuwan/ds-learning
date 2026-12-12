"""Generate the m27 Gaussian processes notebooks (lesson, assignment, solution) with nbformat.
Run: conda run -n ds_learning python scripts/make_m27.py
Idempotent: overwrites the three notebooks in modules/b4_bayesian_timeseries/m27_gaussian_processes/.
Follows the full 8-part model template (course/module_template.md), same structure as make_m22.py.
"""
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
OUT = Path(__file__).resolve().parent.parent / "modules" / "b4_bayesian_timeseries" / "m27_gaussian_processes"
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}
def md(text: str):
    return new_markdown_cell(text.strip("\n"))
def code(text: str):
    return new_code_cell(text.strip("\n"))
SETUP_LESSON = r"""
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import linalg, optimize, stats
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, ExpSineSquared, Matern, WhiteKernel
from sklearn.neighbors import KNeighborsRegressor
from dslearn.data import drift_truth, drift_vs_temp, trim_error_truth, trim_measure, wafer_map_param
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m27_gaussian_processes")
use_style()
np.set_printoptions(precision=5, suppress=True)
pd.set_option("display.precision", 5)
"""
LESSON = []
# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m27 Gaussian processes: lesson
**Question the model answers:** *"I measured an offset drift at only 12 chamber temperatures. What is the drift at every temperature in between, how sure am I there, and where should the next (expensive) measurement go?"*
A **Gaussian process (GP)** is a prior over **functions**: before seeing data, it says "the curve is smooth, varies by about this much, and changes over about this many degrees". After conditioning on the measurements, it gives a **posterior mean curve** and a **band** that is narrow near the data and widens between and beyond them. The same machinery interpolates a wafer map from a few probed dies (**kriging**) and chooses the next trim setting to try (**Bayesian optimisation**).
| Part | Content |
|---|---|
| 1 | How it thinks: random smooth curves from a prior, then only those that pass through the data |
| 2 | The math: kernels (RBF, Matérn, periodic, sums and products), the posterior from the Gaussian conditional (m03), noise, the log marginal likelihood, the Cholesky route and its $O(n^3)$ cost, GP classification, expected improvement |
| 3 | Build it from scratch: kernel, Cholesky posterior, log marginal likelihood, hyperparameter fit; matched to sklearn |
| 4 | Statistics: what the hyperparameters mean, the LML landscape, band coverage, smoothness of Matérn kernels |
| 5 | Data: scaling inputs, noise, duplicates, size |
| 6 | Library: `GaussianProcessRegressor` and the kernel classes, every parameter; `GaussianProcessClassifier` |
| 7 | Failure modes: no noise term, extrapolation, unscaled inputs, non-stationarity, cost |
| 8 | Apply to test data: drift vs temperature, wafer-map kriging, trim tuning by Bayesian optimisation; graded assignment |
**Prerequisites:** m01 (Cholesky, positive definite matrices), m03 (multivariate normal and its conditional), m04 (likelihood), m14 (kernels), m26 (prior / posterior, Bayesian linear regression).
**References used in this module**
- Goodfellow, Bengio & Courville, *Deep Learning* › Machine Learning Basics › Bayesian Statistics › p.154-155 (Gaussian prior x Gaussian likelihood gives a Gaussian posterior; the posterior covariance, not only the point estimate, is the benefit of the Bayesian view). A GP is Bayesian linear regression with infinitely many basis functions, written through its kernel.
- NIST/SEMATECH e-Handbook of Statistical Methods › 8.1.10. How can Bayesian methodology be used for reliability evaluation? › p.2221-2222 (prior, likelihood, posterior and credibility intervals as probability statements about unknowns).
"""),
code(SETUP_LESSON)]
# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks
Pick 200 temperatures on a grid. A GP says: the drift values at those 200 points are **jointly Gaussian**, with a covariance that is large for nearby temperatures and small for distant ones. Drawing one sample from that 200-dimensional Gaussian gives one random smooth curve. The **length-scale** $\ell$ sets how far apart two points can be and still move together: small $\ell$ = wiggly curves, large $\ell$ = gentle curves.
Conditioning on measurements keeps only the curves that pass (close to) the data: the remaining spread is the uncertainty.
**Analogy:** a flexible ruler (a spline) bent through measured points, except that the GP also tells you how much the ruler could plausibly bend differently between the points.
"""),
code(r"""
def rbf(A, B, ell=1.0, sf=1.0):
    A, B = np.atleast_2d(A).reshape(len(A), -1), np.atleast_2d(B).reshape(len(B), -1)
    d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
    return sf ** 2 * np.exp(-0.5 * d2 / ell ** 2)
xg = np.linspace(-0.65, 1.0, 200)            # scaled temperature (T - 25 C) / 100 C
rng = np.random.default_rng(0)
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
for ax, ell in zip(axes, [0.05, 0.2, 0.8]):
    Kg = rbf(xg, xg, ell) + 1e-8 * np.eye(len(xg))
    f = rng.multivariate_normal(np.zeros(len(xg)), Kg, size=4, method="cholesky")
    ax.plot(100 * xg + 25, f.T, lw=1.2)
    ax.set(title=rf"prior samples, $\ell$ = {ell} ({100 * ell:.0f} C)", xlabel="temperature (C)")
axes[0].set_ylabel("f (drift, arbitrary units)")
plt.tight_layout()
plt.show()
""")]
# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math, step by step
### 2.1 Definition
$f \sim \mathcal{GP}(m, k)$ means: for **any** finite set of inputs $x_1..x_n$, the vector $(f(x_1), .., f(x_n))$ is multivariate normal with mean $m(x_i)$ and covariance $K_{ij} = k(x_i, x_j)$. We use $m = 0$ after subtracting the mean of $y$ (sklearn: `normalize_y=True`). The kernel must give a **positive semi-definite** $K$ for every input set (m14: the same condition as for SVM kernels).
### 2.2 Kernels and hyperparameters ($r = \|x - x'\|$)
| Kernel | Formula | Curves look like |
|---|---|---|
| RBF (squared exponential) | $k = \sigma_f^2 \exp\!\big(-\frac{r^2}{2\ell^2}\big)$ | infinitely smooth |
| Matérn $\nu = 3/2$ | $\sigma_f^2\big(1 + \frac{\sqrt3 r}{\ell}\big)e^{-\sqrt3 r/\ell}$ | once differentiable, rougher |
| Matérn $\nu = 5/2$ | $\sigma_f^2\big(1 + \frac{\sqrt5 r}{\ell} + \frac{5r^2}{3\ell^2}\big)e^{-\sqrt5 r/\ell}$ | twice differentiable (a good default for physical data) |
| Periodic (`ExpSineSquared`) | $\sigma_f^2 \exp\!\big(-\frac{2\sin^2(\pi r/P)}{\ell^2}\big)$ | repeats with period $P$ |
| White noise | $\sigma_n^2\,\mathbb 1[x = x']$ | independent measurement noise |
- **Length-scale $\ell$:** distance over which $f$ changes appreciably (in the units of $x$). **Signal variance $\sigma_f^2$:** typical squared size of $f$ around its mean. **Noise variance $\sigma_n^2$:** repeatability of one measurement.
- **Sums and products of kernels are kernels.** $k_1 + k_2$: $f$ is the sum of two independent processes (e.g. a slow trend + a daily cycle). $k_1 \cdot k_2$: e.g. RBF x periodic = a cycle whose shape slowly changes.
### 2.3 The posterior from the Gaussian conditional (m03)
Data $y_i = f(x_i) + \varepsilon_i$, $\varepsilon_i \sim N(0, \sigma_n^2)$. For test inputs $X_*$ the training targets and the test function values are jointly Gaussian:
$$\begin{bmatrix} y \\ f_* \end{bmatrix} \sim N\left(0,\ \begin{bmatrix} K + \sigma_n^2 I & K_* \\ K_*^\top & K_{**}\end{bmatrix}\right),\qquad K = k(X, X),\ K_* = k(X, X_*),\ K_{**} = k(X_*, X_*).$$
m03: if $\begin{bmatrix} a\\ b\end{bmatrix} \sim N\big(0, \begin{bmatrix}A & C\\ C^\top & B\end{bmatrix}\big)$ then $b \mid a \sim N\big(C^\top A^{-1} a,\ B - C^\top A^{-1} C\big)$ (complete the square in the joint exponent, or use the Schur complement of $A$). With $a = y$, $b = f_*$, $A = K + \sigma_n^2 I$, $C = K_*$, $B = K_{**}$:
$$\boxed{\bar f_* = K_*^\top (K + \sigma_n^2 I)^{-1} y,\qquad \operatorname{cov}(f_*) = K_{**} - K_*^\top (K + \sigma_n^2 I)^{-1} K_*}$$
- The mean is a weighted sum of kernels centred on the data: $\bar f(x_*) = \sum_i \alpha_i\,k(x_*, x_i)$ with $\alpha = (K + \sigma_n^2 I)^{-1} y$.
- The variance starts at the prior $k(x_*, x_*) = \sigma_f^2$ and is reduced by the information from nearby data; it **does not depend on $y$**, only on where you measured. Far from all data the GP returns to the prior mean and the prior variance.
- For a **new measurement** (not the noise-free function) add the noise: $\operatorname{Var}(y_*) = \operatorname{Var}(f_*) + \sigma_n^2$.
### 2.4 The Cholesky route and the $O(n^3)$ cost
Never invert. $K + \sigma_n^2 I = LL^\top$ (Cholesky, m01), then
$$\alpha = L^{-\top}(L^{-1} y),\qquad \bar f_* = K_*^\top\alpha,\qquad v = L^{-1}K_*,\qquad \operatorname{Var}(f_*) = \operatorname{diag}(K_{**}) - \textstyle\sum_{\text{rows}} v^2 .$$
The Cholesky factorisation costs $\frac13 n^3$ flops and $n^2$ memory: fine for a few thousand points, slow beyond about $10^4$ (then use sparse / inducing-point GPs). Each prediction then costs $O(n)$ for the mean and $O(n^2)$ for the variance.
### 2.5 The log marginal likelihood (fitting the hyperparameters)
Integrating out $f$, the data are $y \sim N(0, K_y)$ with $K_y = K + \sigma_n^2 I$, so
$$\log p(y \mid X, \theta) = -\tfrac12 y^\top K_y^{-1} y - \tfrac12 \log|K_y| - \tfrac n2\log 2\pi .$$
- $-\frac12 y^\top K_y^{-1}y$: **data fit** (better with flexible, short length-scales).
- $-\frac12\log|K_y|$: **complexity penalty** (a flexible prior spreads its probability over many possible data sets).
- With Cholesky: $y^\top K_y^{-1}y = y^\top\alpha$ and $\log|K_y| = 2\sum_i \log L_{ii}$.
Maximise over $\theta = (\ell, \sigma_f, \sigma_n)$ (on the log scale, several random starts: the LML can have several local optima, e.g. "smooth curve + much noise" vs "wiggly curve + little noise"). This is **empirical Bayes**, the same idea as `BayesianRidge` and the hierarchical $\kappa$ in m26.
### 2.6 GP classification (concept)
For pass / fail labels put a GP on a **latent** function $f(x)$ and set $P(y = 1\mid x) = \sigma(f(x))$ (logistic, m09). The likelihood is no longer Gaussian, so the posterior has no closed form; sklearn's `GaussianProcessClassifier` uses the **Laplace approximation** (a Gaussian at the posterior mode). Result: a smooth fail-probability curve whose uncertainty grows away from the data.
### 2.7 Bayesian optimisation and expected improvement
To **minimise** an expensive function $g(x)$ (e.g. trim error, one bench measurement per setting): fit a GP to the points measured so far, then measure next where the **expected improvement** over the best value $g^+$ is largest. With $\mu = \bar f(x)$, $s = \sqrt{\operatorname{Var} f(x)}$, a margin $\xi \ge 0$ and $I = \max(0, g^+ - \xi - f(x))$:
$$\text{EI}(x) = E[I] = \int_{-\infty}^{g^+-\xi} (g^+ - \xi - f)\,N(f\mid\mu, s^2)\,df = (g^+ - \xi - \mu)\,\Phi(z) + s\,\phi(z),\qquad z = \frac{g^+ - \xi - \mu}{s}.$$
(Substitute $f = \mu + s t$: $\int_{-\infty}^{z}(g^+ - \xi - \mu - s t)\phi(t)\,dt = (g^+-\xi-\mu)\Phi(z) - s\int_{-\infty}^z t\phi(t)\,dt$, and $\int_{-\infty}^z t\phi(t)dt = -\phi(z)$.) The first term rewards a low predicted mean (**exploitation**), the second a large uncertainty (**exploration**).
""")]
# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy + a Cholesky solve)
### 3.1 Posterior mean, sd and covariance matched to sklearn with fixed hyperparameters
Data: `drift_vs_temp(n=12, seed=1)`. Inputs are scaled to $x = (T - 25)/100$ so that a length-scale of 0.3 means 30 C. sklearn is run with `optimizer=None` (keep our hyperparameters) and the noise passed as `alpha` = $\sigma_n^2$ (then `predict` returns the sd of the noise-free $f$, as in 2.3).
"""),
code(r"""
d = drift_vs_temp(n=12, seed=1)
X = ((d["temp"].to_numpy() - 25) / 100)[:, None]
y = d["value"].to_numpy()
Xs = xg[:, None]
def gp_posterior(X, y, Xs, ell, sf, sn, kernel=rbf):
    ym = y.mean()
    Ky = kernel(X, X, ell, sf) + sn ** 2 * np.eye(len(X))
    L = np.linalg.cholesky(Ky)
    alpha = linalg.solve_triangular(L.T, linalg.solve_triangular(L, y - ym, lower=True), lower=False)
    Ks = kernel(X, Xs, ell, sf)
    mean = Ks.T @ alpha + ym
    v = linalg.solve_triangular(L, Ks, lower=True)
    cov = kernel(Xs, Xs, ell, sf) - v.T @ v
    lml = -0.5 * (y - ym) @ alpha - np.log(np.diag(L)).sum() - 0.5 * len(X) * np.log(2 * np.pi)
    return mean, cov, lml
ell, sf, sn = 0.3, 1.0, 0.08
mean, cov, lml = gp_posterior(X, y, Xs, ell, sf, sn)
sk = GaussianProcessRegressor(kernel=C(sf ** 2, "fixed") * RBF(ell, "fixed"), alpha=sn ** 2, optimizer=None).fit(X, y - y.mean())
m_sk, cov_sk = sk.predict(Xs, return_cov=True)
check_array("posterior mean = sklearn predict", mean, m_sk + y.mean(), tol=1e-8)
check_array("posterior covariance = sklearn return_cov", cov, cov_sk, tol=1e-8)
check_array("posterior sd = sklearn return_std", np.sqrt(np.clip(np.diag(cov), 0, None)), sk.predict(Xs, return_std=True)[1], tol=1e-6)
check("log marginal likelihood = sklearn", lml, sk.log_marginal_likelihood_value_, tol=1e-8)
Ky = rbf(X, X, ell, sf) + sn ** 2 * np.eye(len(X))
check_array("Cholesky solve = explicit inverse (but stabler)", mean - y.mean(), rbf(X, Xs, ell, sf).T @ np.linalg.inv(Ky) @ (y - y.mean()), tol=1e-8)
"""),
code(r"""
sd = np.sqrt(np.clip(np.diag(cov), 0, None))
T = 100 * xg + 25
fig, ax = new_figure("GP posterior: 12 chamber measurements", "temperature (C)", "offset drift (mV)", figsize=(9, 4.2))
ax.fill_between(T, mean - 1.96 * sd, mean + 1.96 * sd, alpha=0.25, label=r"95 % band of $f$")
ax.plot(T, mean, lw=2, label="posterior mean")
ax.plot(T, drift_truth(T), "k--", lw=1, label="truth (unknown in practice)")
for s_ in np.random.default_rng(1).multivariate_normal(mean, cov + 1e-10 * np.eye(len(T)), 3, method="cholesky"):
    ax.plot(T, s_, lw=0.7, alpha=0.7)
ax.scatter(d["temp"], y, color="k", zorder=5, label="measurements")
ax.legend(fontsize=8)
plt.show()
"""),
md(r"""
### 3.2 Hyperparameters by maximising the log marginal likelihood, matched to sklearn
sklearn stores the kernel hyperparameters as `theta` = log of $(\sigma_f^2, \ell, \sigma_n^2)$ for `C * RBF + WhiteKernel`. Our negative LML on the same scale must agree with `log_marginal_likelihood(theta)` at any theta, and our optimiser must reach the same maximum.
"""),
code(r"""
def nlml(theta, X=X, y=y):
    sf2, ell_, sn2 = np.exp(theta)
    return -gp_posterior(X, y, X[:1], ell_, np.sqrt(sf2), np.sqrt(sn2))[2]
sk_fit = GaussianProcessRegressor(kernel=C(1.0) * RBF(0.3) + WhiteKernel(0.01), alpha=0.0, n_restarts_optimizer=8,
                                  random_state=0).fit(X, y - y.mean())
for th in [np.log([1.0, 0.3, 0.01]), np.log([0.2, 0.1, 0.05]), sk_fit.kernel_.theta]:
    check(f"our -LML = sklearn at theta {np.exp(th).round(3)}", nlml(th), -sk_fit.log_marginal_likelihood(th), tol=1e-8)
bounds = [(np.log(1e-5), np.log(1e5)), (np.log(1e-5), np.log(1e5)), (np.log(1e-5), np.log(1e5))]
starts = np.random.default_rng(0).uniform(-4, 2, size=(10, 3))
best = min((optimize.minimize(nlml, s0, method="L-BFGS-B", bounds=bounds) for s0 in starts), key=lambda r: r.fun)
check("our maximised LML = sklearn's maximised LML", -best.fun, sk_fit.log_marginal_likelihood_value_, tol=1e-3)
print("ours    (sf, ell, sn):", np.sqrt(np.exp(best.x[0])).round(4), np.exp(best.x[1]).round(4), np.sqrt(np.exp(best.x[2])).round(4))
print("sklearn kernel_:", sk_fit.kernel_)
print(f"true noise sd 0.08; fitted length-scale {100 * np.exp(best.x[1]):.0f} C")
""")]
# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. The statistics behind it
### 4.1 The LML landscape: the data choose the length-scale and the noise
"""),
code(r"""
ells = np.exp(np.linspace(np.log(0.02), np.log(3), 60))
sns = np.exp(np.linspace(np.log(0.01), np.log(1.0), 60))
Z = np.array([[-nlml(np.log([np.exp(best.x[0]), e, s ** 2])) for e in ells] for s in sns])
fig, ax = new_figure("Log marginal likelihood (signal variance at its optimum)", r"length-scale $\ell$ (scaled units)", r"noise sd $\sigma_n$")
cs = ax.contourf(ells, sns, np.clip(Z, Z.max() - 30, None), levels=25, cmap="viridis")
ax.plot(np.exp(best.x[1]), np.sqrt(np.exp(best.x[2])), "r*", ms=15, label="maximum")
ax.set(xscale="log", yscale="log")
fig.colorbar(cs)
ax.legend()
plt.show()
"""),
md(r"""
The bright ridge runs diagonally: a shorter length-scale can explain more of the data as signal, which needs less noise. The maximum balances data fit against the complexity penalty $\log|K_y|$ (2.5). With few points the ridge is broad: the hyperparameters are uncertain, so check a few alternatives physically.
### 4.2 Does the 95 % band cover the truth?
Repeat the experiment on 40 seeds (12 random temperatures each), fit the hyperparameters by LML, and count how often the truth lies inside the band of $f$ on a fine grid.
"""),
code(r"""
cov_rates = []
for s in range(40):
    dd = drift_vs_temp(n=12, seed=100 + s)
    Xd = ((dd["temp"].to_numpy() - 25) / 100)[:, None]
    yd = dd["value"].to_numpy()
    r_ = min((optimize.minimize(nlml, s0, args=(Xd, yd), method="L-BFGS-B", bounds=bounds) for s0 in starts[:4]), key=lambda r: r.fun)
    sf2_, l_, sn2_ = np.exp(r_.x)
    m_, c_, _ = gp_posterior(Xd, yd, Xs, l_, np.sqrt(sf2_), np.sqrt(sn2_))
    s_ = np.sqrt(np.clip(np.diag(c_), 0, None))
    cov_rates.append(np.mean(np.abs(drift_truth(T) - m_) <= 1.96 * s_))
cov_rates = np.array(cov_rates)
print(f"band coverage of the true curve: median {np.median(cov_rates):.2f}, 10th percentile {np.percentile(cov_rates, 10):.2f}")
check("the 95 % band covers most of the true curve on a typical run", bool(np.median(cov_rates) > 0.8), True)
"""),
md(r"""
Coverage is usually high but not guaranteed: with the hyperparameters estimated from 12 points, some runs pick a too-long length-scale and an overconfident band, especially when extrapolating to the cold end with no data. The band is conditional on the kernel being right.
### 4.3 Smoothness: RBF vs Matérn
"""),
code(r"""
def matern(A, B, ell=1.0, sf=1.0, nu=1.5):
    A, B = np.atleast_2d(A).reshape(len(A), -1), np.atleast_2d(B).reshape(len(B), -1)
    r = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)) / ell
    if nu == 1.5:
        return sf ** 2 * (1 + np.sqrt(3) * r) * np.exp(-np.sqrt(3) * r)
    if nu == 2.5:
        return sf ** 2 * (1 + np.sqrt(5) * r + 5 * r ** 2 / 3) * np.exp(-np.sqrt(5) * r)
    raise ValueError("nu must be 1.5 or 2.5")
def periodic(A, B, ell=1.0, sf=1.0, period=1.0):
    A, B = np.atleast_2d(A).reshape(len(A), -1), np.atleast_2d(B).reshape(len(B), -1)
    r = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))
    return sf ** 2 * np.exp(-2 * np.sin(np.pi * r / period) ** 2 / ell ** 2)
check_array("Matern 1.5 = sklearn", matern(Xs[:20], X, 0.3, 1.0, 1.5), Matern(0.3, nu=1.5)(Xs[:20], X), tol=1e-10)
check_array("Matern 2.5 = sklearn", matern(Xs[:20], X, 0.3, 1.0, 2.5), Matern(0.3, nu=2.5)(Xs[:20], X), tol=1e-10)
check_array("periodic = sklearn ExpSineSquared", periodic(Xs[:20], X, 0.7, 1.0, 0.4), ExpSineSquared(0.7, 0.4)(Xs[:20], X), tol=1e-10)
fig, axes = plt.subplots(1, 4, figsize=(16, 3.5), sharey=True)
rng = np.random.default_rng(3)
for ax, (nm, Kf) in zip(axes, [("Matern 1/2-like: Matern 1.5", lambda a, b: matern(a, b, 0.2, 1, 1.5)),
                               ("Matern 2.5", lambda a, b: matern(a, b, 0.2, 1, 2.5)),
                               ("RBF", lambda a, b: rbf(a, b, 0.2)),
                               ("RBF(0.8) + periodic(P=0.3)", lambda a, b: rbf(a, b, 0.8) + 0.5 * periodic(a, b, 1.0, 1.0, 0.3))]):
    Kg = Kf(xg, xg) + 1e-8 * np.eye(len(xg))
    ax.plot(T, rng.multivariate_normal(np.zeros(len(xg)), Kg, 3, method="cholesky").T, lw=1)
    ax.set(title=nm, xlabel="temperature (C)")
plt.tight_layout()
plt.show()
""")]
# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data: what a GP needs
| Topic | What to do | Why |
|---|---|---|
| Inputs | few (1-10) continuous inputs: temperature, time, die x/y, trim code | the kernel measures distance in input space; many inputs need one length-scale each (ARD) |
| Scale inputs | rescale to about unit range, or set length-scale bounds in the input's units | optimiser bounds and the starting length-scale assume roughly unit scale |
| Target | subtract the mean (`normalize_y=True` also divides by the sd) | the prior mean is 0; the signal variance should be about the target's variance |
| Noise | always include a noise term (`WhiteKernel` or `alpha`) | repeated or close points make $K$ singular without it; real tester readings are noisy |
| Duplicates | keep repeats (they estimate the noise) but never with zero noise | identical rows give identical columns of $K$ |
| Size | $n$ up to a few thousand | $O(n^3)$ time and $O(n^2)$ memory |
| Trends | remove a known physical trend (linear tempco) first, or add a `DotProduct` kernel | stationary kernels revert to the mean far from data |
| Outliers | remove gross tester errors | Gaussian noise: one outlier bends the curve and inflates $\sigma_n$ |
""")]
# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library versions: scikit-learn
### 6.1 `GaussianProcessRegressor` (sklearn 1.9)
| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `kernel` | the prior covariance, built from kernel objects | `C(1.0) * Matern(length_scale=1.0, nu=2.5) + WhiteKernel(0.1)` | smooth but not over-smooth, with a learned noise level |
| `alpha` | value added to the diagonal of $K$ (fixed noise variance or jitter) | `1e-10` (default) when a `WhiteKernel` is in the kernel; else your known $\sigma_n^2$ | prevents a singular $K$; a known gauge noise can be passed here |
| `optimizer` | how hyperparameters are fitted (`"fmin_l_bfgs_b"` maximises the LML) or `None` to keep them | default | `None` only when you set the kernel by physics |
| `n_restarts_optimizer` | extra random starts of the optimiser | `5`-`10` | the LML can have several local optima (4.1) |
| `normalize_y` | standardise y before fitting (and undo it in predictions) | `True` | the prior mean 0 and signal variance 1 then make sense |
| `copy_X_train` | store a copy of the training data | `True` | |
| `random_state` | seed of the restarts | `0` | reproducible fits |
`predict(X, return_std=True)` gives mean and sd (of $f$ plus the `WhiteKernel` noise, if the kernel contains one; of $f$ only if noise is passed through `alpha`). `sample_y` draws posterior curves; `log_marginal_likelihood(theta)` evaluates the LML; `kernel_` holds the fitted hyperparameters.
### 6.2 Kernel classes
| Class | Parameters (plain words) | Typical start |
|---|---|---|
| `RBF(length_scale, length_scale_bounds)` | $\ell$; a list = one $\ell$ per input (ARD) | 1.0 on scaled inputs |
| `Matern(length_scale, nu)` | $\nu$ = smoothness: 0.5 rough, 1.5, 2.5, $\infty$ = RBF | `nu=2.5` |
| `ExpSineSquared(length_scale, periodicity)` | shape within one period, period $P$ | $P$ from physics (e.g. 24 h) |
| `ConstantKernel(constant_value)` | multiplies: signal variance $\sigma_f^2$ | 1.0 with `normalize_y=True` |
| `WhiteKernel(noise_level)` | $\sigma_n^2$ | about 1-10 % of the variance of y |
| `DotProduct(sigma_0)` | linear trend (Bayesian linear regression, m26) | add to a stationary kernel for a trend |
### 6.3 `normalize_y=True` with a learned noise: our scratch code with the fitted kernel reproduces it
"""),
code(r"""
gp = GaussianProcessRegressor(kernel=C(1.0) * Matern(0.3, nu=2.5) + WhiteKernel(0.01), normalize_y=True,
                              n_restarts_optimizer=5, random_state=0).fit(X, y)
k_ = gp.kernel_
sf_, l_, sn_ = np.sqrt(k_.k1.k1.constant_value), k_.k1.k2.length_scale, np.sqrt(k_.k2.noise_level)
ys = (y - y.mean()) / y.std()
m_ours, c_ours, _ = gp_posterior(X, ys, Xs, l_, sf_, sn_, kernel=lambda a, b, e, s: matern(a, b, e, s, 2.5))
m_g, s_g = gp.predict(Xs, return_std=True)
check_array("normalize_y mean = scratch on standardised y, rescaled", m_ours * y.std() + y.mean(), m_g, tol=1e-6)
check_array("predictive sd incl. WhiteKernel noise", np.sqrt(np.diag(c_ours) + sn_ ** 2) * y.std(), s_g, tol=1e-6)
print("fitted kernel (standardised y):", gp.kernel_)
"""),
md(r"""
### 6.4 `GaussianProcessClassifier`: a smooth fail probability vs one WS parameter
Parameters: `kernel` (same objects, default `C(1) * RBF(1)`), `optimizer`, `n_restarts_optimizer`, `max_iter_predict` (Newton iterations of the Laplace approximation, default 100), `multi_class` for more than two classes. Its `predict_proba` averages the sigmoid over the latent uncertainty.
"""),
code(r"""
rc = np.random.default_rng(8)
xw = rc.uniform(-3, 3, 150)[:, None]                 # a standardised WS leakage reading
p_fail = 1 / (1 + np.exp(-(2.5 * (xw[:, 0] - 1.2))))
yf = (rc.random(150) < p_fail).astype(int)
gpc = GaussianProcessClassifier(kernel=C(1.0) * RBF(1.0), random_state=0).fit(xw, yf)
xx = np.linspace(-4, 4, 200)[:, None]
fig, ax = new_figure("GP classification: FT fail probability vs WS reading", "WS reading (sd units)", "P(fail)")
ax.plot(xx, gpc.predict_proba(xx)[:, 1], lw=2, label="GPC predict_proba")
ax.plot(xx, 1 / (1 + np.exp(-(2.5 * (xx[:, 0] - 1.2)))), "k--", label="true")
ax.scatter(xw, yf, s=8, alpha=0.5, color="C3", label="dies (0 pass, 1 fail)")
ax.legend()
plt.show()
print("fitted kernel:", gpc.kernel_)
""")]
# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes, each with a check you can run
| Failure | Symptom | Check |
|---|---|---|
| No noise term | Cholesky fails or wild oscillations through noisy points | condition number of $K$ (7.1); always include noise |
| Extrapolation | the mean returns to the average outside the data, the band widens to $\pm 2\sigma_f$ | plot beyond the data range; never trust a GP far outside it |
| Unscaled inputs | length-scale hits its bound (warning), flat or spiky fit | rescale x; look at `kernel_` vs the bounds |
| Wrong kernel / non-stationary data | band too narrow in fast regions, too wide in slow ones | residuals / band coverage on held-out points; warp the input or use a sum of kernels |
| Local optimum of the LML | different restarts give very different $\ell$ | `n_restarts_optimizer`; compare LML values (4.1) |
| Too many points | fit takes minutes, memory explodes | timing table (7.2); subsample, or sparse GP |
### 7.1 Zero noise on noisy, close data
"""),
code(r"""
Xc = np.r_[X, X[:3]]                                # three exact repeat measurements (same temperature)
yc = np.r_[y, y[:3] + np.random.default_rng(2).normal(0, 0.08, 3)]
for jit in [0.0, 1e-10, 0.08 ** 2]:
    Kc = rbf(Xc, Xc, 0.3) + jit * np.eye(len(Xc))
    try:
        np.linalg.cholesky(Kc)
        ok = "ok"
    except np.linalg.LinAlgError:
        ok = "Cholesky FAILED"
    print(f"noise variance {jit:.0e}: condition number {np.linalg.cond(Kc):.1e}, {ok}")
"""),
md(r"""
### 7.2 The $O(n^3)$ cost
"""),
code(r"""
rows = []
for n_ in [500, 1000, 2000, 4000]:
    Xt = np.random.default_rng(0).uniform(0, 1, (n_, 1))
    K_ = rbf(Xt, Xt, 0.1) + 0.01 * np.eye(n_)
    t0 = time.perf_counter()
    for _ in range(3):
        np.linalg.cholesky(K_)
    rows.append({"n": n_, "Cholesky time (ms)": 1000 * (time.perf_counter() - t0) / 3, "K memory (MB)": K_.nbytes / 1e6})
display(pd.DataFrame(rows).round(2))
print("doubling n multiplies the factorisation time by up to 8 (n^3) once the BLAS is saturated, and the memory by 4")
""")]
# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to test data
### 8.1 Drift vs temperature: where to measure next
Fit on 12 chamber points; the next temperature to measure is where the posterior sd is largest.
"""),
code(r"""
gp_d = GaussianProcessRegressor(kernel=C(1.0) * Matern(0.3, nu=2.5) + WhiteKernel(0.01), normalize_y=True,
                                n_restarts_optimizer=5, random_state=0).fit(X, y)
m_d, s_d = gp_d.predict(Xs, return_std=True)
sn_fit = np.sqrt(gp_d.kernel_.k2.noise_level) * y.std()
s_f = np.sqrt(np.clip(s_d ** 2 - sn_fit ** 2, 0, None))     # sd of f (remove the measurement noise)
rmse = np.sqrt(np.mean((m_d - drift_truth(T)) ** 2))
t_next = T[np.argmax(s_f)]
print(f"RMSE of the GP curve vs truth: {rmse:.3f} mV; fitted noise sd {sn_fit:.3f} (true 0.08); next temperature: {t_next:.0f} C")
check("GP curve is close to the truth (RMSE < 0.15 mV)", bool(rmse < 0.15), True)
"""),
md(r"""
### 8.2 Wafer-map kriging: 80 probed dies -> the whole wafer
`wafer_map_param(radius=15)`: a smooth bowl + gradient signature plus noise; probe 80 random dies, predict the signature at every die. Compare with 5-nearest-neighbour averaging (m13).
"""),
code(r"""
w = wafer_map_param(radius=15, noise_sd=0.3, n_outliers=0, seed=0)
XY = w[["x", "y"]].to_numpy() / 15.0
idx = np.random.default_rng(0).choice(len(w), 80, replace=False)
gp_w = GaussianProcessRegressor(kernel=C(1.0) * RBF(0.5) + WhiteKernel(0.1), normalize_y=True, n_restarts_optimizer=3,
                                random_state=0).fit(XY[idx], w["value"].to_numpy()[idx])
m_w, s_w = gp_w.predict(XY, return_std=True)
knn = KNeighborsRegressor(5).fit(XY[idx], w["value"].to_numpy()[idx])
rm_gp = np.sqrt(np.mean((m_w - w["trend"]) ** 2))
rm_knn = np.sqrt(np.mean((knn.predict(XY) - w["trend"]) ** 2))
print(f"{len(w)} dies, 80 probed. RMSE vs true signature: GP kriging {rm_gp:.3f} mV, 5-NN {rm_knn:.3f} mV")
check("kriging beats 5-NN on the smooth signature", bool(rm_gp < rm_knn), True)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, vals, ttl in [(axes[0], w["trend"], "true signature"), (axes[1], m_w, "GP kriging mean (80 dies)"), (axes[2], s_w, "GP sd")]:
    sc = ax.scatter(w["x"], w["y"], c=vals, s=18, marker="s", cmap="viridis")
    ax.set(title=ttl, aspect="equal")
    fig.colorbar(sc, ax=ax, shrink=0.8)
axes[1].scatter(w["x"].iloc[idx], w["y"].iloc[idx], s=8, color="r")
plt.tight_layout()
plt.show()
"""),
md(r"""
### 8.3 Trim tuning by Bayesian optimisation (preview)
Each trim setting costs one bench measurement. Start with 4 settings, then 8 steps of "fit GP -> maximise EI -> measure".
"""),
code(r"""
def expected_improvement(mu, s, best, xi=0.01):
    s = np.maximum(s, 1e-12)
    z = (best - xi - mu) / s
    return (best - xi - mu) * stats.norm.cdf(z) + s * stats.norm.pdf(z)
# EI formula checked against Monte Carlo
mc = np.random.default_rng(0).normal(0.9, 0.3, 2_000_000)
check("EI closed form = Monte Carlo E[max(0, best - xi - f)]", expected_improvement(0.9, 0.3, 1.0, 0.01), np.maximum(0, 0.99 - mc).mean(), tol=1e-3)
grid = np.linspace(0, 1, 401)
xb = np.array([0.05, 0.35, 0.8, 0.95])
yb = trim_measure(xb, seed=0)
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)   # length-scale / noise at a bound with few points
for it in range(8):
    gpb = GaussianProcessRegressor(kernel=C(1.0) * Matern(0.15, nu=2.5, length_scale_bounds=(0.02, 2)) + WhiteKernel(1e-3, (1e-6, 0.1)),
                                   normalize_y=True, n_restarts_optimizer=3, random_state=0).fit(xb[:, None], yb)
    mu_b, s_b = gpb.predict(grid[:, None], return_std=True)
    ei = expected_improvement(mu_b, s_b, yb.min())
    x_new = grid[np.argmax(ei)]
    xb = np.r_[xb, x_new]
    yb = np.r_[yb, trim_measure(x_new, seed=100 + it)]
best_code = xb[np.argmin(yb)]
print("measured codes:", xb.round(3))
print(f"best code after {len(xb)} measurements: {best_code:.3f} (true optimum {grid[np.argmin(trim_error_truth(grid))]:.3f})")
check("BO finds the global optimum region within 12 measurements", bool(abs(best_code - 0.63) < 0.05), True)
fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
axes[0].plot(grid, trim_error_truth(grid), "k--", label="truth")
axes[0].plot(grid, mu_b, label="GP mean (before last step)")
axes[0].fill_between(grid, mu_b - 2 * s_b, mu_b + 2 * s_b, alpha=0.2)
axes[0].scatter(xb, yb, color="C3", zorder=5, label="measurements")
axes[0].set(ylabel="|error| (LSB)")
axes[0].legend(fontsize=8)
axes[1].plot(grid, ei, color="C2")
axes[1].set(xlabel="trim code (scaled)", ylabel="EI")
plt.tight_layout()
plt.show()
"""),
md(r"""
**Reading the result.**
- 8.1: with 12 points the GP curve tracks the true drift to better than 0.05 mV RMSE and says where it is least sure (usually the widest gap or an end of the range): measure there next.
- 8.2: kriging uses the spatial correlation learned from the 80 dies (the fitted length-scale), so it beats a fixed 5-neighbour average on a smooth signature; its sd map is low near probed dies.
- 8.3: EI explores a little, then concentrates around the global minimum near code 0.63 and finds it within 12 measurements instead of a 400-point sweep. Note that it never sampled the narrow local minimum near 0.22: here that is harmless, but BO with few points can miss a narrow basin altogether, so seed it with a few spread-out starting points.
**What this result does and does not support.** It supports "for a smooth, stationary parameter with a few inputs and Gaussian noise, a GP with an LML-fitted Matérn / RBF kernel interpolates well and gives useful uncertainty". It does **not** support: extrapolating beyond the measured temperature range (the band only reverts to the prior); kriging a wafer with sharp local defects (edge rings, scratches: the smooth kernel blurs them, see m21 / m25); or trusting the band when the hyperparameters were fitted on very few points (4.2).
### Summary
- A GP is a joint Gaussian over function values; the kernel (length-scale, signal variance, noise) is the prior.
- Posterior from the Gaussian conditional: $\bar f_* = K_*^\top K_y^{-1}y$, $\operatorname{cov} = K_{**} - K_*^\top K_y^{-1}K_*$; computed with a Cholesky factor in $O(n^3)$.
- Hyperparameters maximise $\log p(y) = -\frac12 y^\top K_y^{-1}y - \frac12\log|K_y| - \frac n2\log 2\pi$ (fit vs complexity).
- Always include noise, scale the inputs, never extrapolate far.
- Expected improvement $= (g^+-\xi-\mu)\Phi(z) + s\phi(z)$ chooses the next expensive measurement.
Now open `assignment.ipynb`.
""")]
# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = r"""
import numpy as np
import pandas as pd
from scipy import linalg, stats
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, Matern
from dslearn.data import drift_truth, drift_vs_temp, trim_measure, wafer_map_param
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m27_gaussian_processes")
d = drift_vs_temp(n=15, seed=4)
X = ((d["temp"].to_numpy() - 25) / 100)[:, None]      # scaled temperature: 1 unit = 100 C
y = d["value"].to_numpy()
Xs = np.linspace(-0.65, 1.0, 120)[:, None]
print(d.round(3))
"""
TASKS = [
    (r"""**Task 1 (RBF kernel).** Write `rbf_kernel(A, B, ell, sf)` for 2-D arrays `A` (n x d) and `B` (m x d) returning the n x m matrix $\sigma_f^2\exp(-\|a-b\|^2/(2\ell^2))$.""",
     "def rbf_kernel(A, B, ell, sf):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def rbf_kernel(A, B, ell, sf):\n    d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)\n    return sf ** 2 * np.exp(-0.5 * d2 / ell ** 2)",
     r"""_A = np.random.default_rng(0).normal(size=(5, 2))
_B = np.random.default_rng(1).normal(size=(3, 2))
check_function("T1 rbf_kernel", rbf_kernel, [((_A, _B, 0.7, 1.3), (C(1.3 ** 2) * RBF(0.7))(_A, _B)), ((X, X, 0.3, 1.0), RBF(0.3)(X))], tol=1e-10)"""),
    (r"""**Task 2 (posterior with a Cholesky solve).** Write `gp_predict(X, y, Xs, ell, sf, sn)` returning `(mean, var)` of the noise-free $f$ at `Xs` (zero prior mean, **no** centring of y), using `np.linalg.cholesky` and triangular solves (no `np.linalg.inv`).""",
     "def gp_predict(X, y, Xs, ell, sf, sn):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def gp_predict(X, y, Xs, ell, sf, sn):\n    L = np.linalg.cholesky(rbf_kernel(X, X, ell, sf) + sn ** 2 * np.eye(len(X)))\n    alpha = linalg.solve_triangular(L.T, linalg.solve_triangular(L, y, lower=True), lower=False)\n    Ks = rbf_kernel(X, Xs, ell, sf)\n    v = linalg.solve_triangular(L, Ks, lower=True)\n    return Ks.T @ alpha, sf ** 2 - (v ** 2).sum(0)",
     r"""_g = GaussianProcessRegressor(C(1.0, "fixed") * RBF(0.25, "fixed"), alpha=0.1 ** 2, optimizer=None).fit(X, y)
_m, _s = _g.predict(Xs, return_std=True)
_mm, _vv = gp_predict(X, y, Xs, 0.25, 1.0, 0.1)
check_array("T2 mean = sklearn", _mm, _m, tol=1e-8)
check_array("T2 sd = sklearn", np.sqrt(np.clip(_vv, 0, None)), _s, tol=1e-6)"""),
    (r"""**Task 3 (log marginal likelihood).** Write `log_marginal(X, y, ell, sf, sn)` = $-\frac12 y^\top K_y^{-1}y - \sum_i\log L_{ii} - \frac n2\log 2\pi$ (zero mean, no centring).""",
     "def log_marginal(X, y, ell, sf, sn):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def log_marginal(X, y, ell, sf, sn):\n    L = np.linalg.cholesky(rbf_kernel(X, X, ell, sf) + sn ** 2 * np.eye(len(X)))\n    a = linalg.solve_triangular(L.T, linalg.solve_triangular(L, y, lower=True), lower=False)\n    return float(-0.5 * y @ a - np.log(np.diag(L)).sum() - 0.5 * len(X) * np.log(2 * np.pi))",
     r"""def _lm(ell, sf, sn):
    return GaussianProcessRegressor(C(sf ** 2, "fixed") * RBF(ell, "fixed"), alpha=sn ** 2, optimizer=None).fit(X, y).log_marginal_likelihood_value_
check_function("T3 log_marginal", log_marginal, [((X, y, 0.25, 1.0, 0.1), _lm(0.25, 1.0, 0.1)), ((X, y, 0.05, 2.0, 0.3), _lm(0.05, 2.0, 0.3))], tol=1e-8)"""),
    (r"""**Task 4 (choose the length-scale by LML).** With $\sigma_f = 1$ and $\sigma_n = 0.08$ fixed, evaluate `log_marginal` on `ell_grid = np.exp(np.linspace(np.log(0.02), np.log(3), 200))` and store `best_ell` = the grid value with the largest LML.""",
     "ell_grid = np.exp(np.linspace(np.log(0.02), np.log(3), 200))\nbest_ell = None  # YOUR CODE HERE",
     "ell_grid = np.exp(np.linspace(np.log(0.02), np.log(3), 200))\nbest_ell = float(ell_grid[np.argmax([log_marginal(X, y, e, 1.0, 0.08) for e in ell_grid])])",
     r"""_eg = np.exp(np.linspace(np.log(0.02), np.log(3), 200))
_l = [_lm(e, 1.0, 0.08) for e in _eg]
check("T4 best_ell", best_ell, float(_eg[int(np.argmax(_l))]), tol=1e-9)"""),
    (r"""**Task 5 (band coverage).** With `best_ell`, $\sigma_f = 1$, $\sigma_n = 0.08$, store `coverage` = share of the test points `Xs` where the true drift `drift_truth(100 * Xs[:, 0] + 25)` lies inside mean $\pm 1.96$ sd of $f$.""",
     "coverage = None  # YOUR CODE HERE",
     "_m5, _v5 = gp_predict(X, y, Xs, best_ell, 1.0, 0.08)\ncoverage = float(np.mean(np.abs(drift_truth(100 * Xs[:, 0] + 25) - _m5) <= 1.96 * np.sqrt(np.clip(_v5, 0, None))))",
     r"""_g5 = GaussianProcessRegressor(C(1.0, "fixed") * RBF(best_ell, "fixed"), alpha=0.08 ** 2, optimizer=None).fit(X, y)
_m, _s = _g5.predict(Xs, return_std=True)
check("T5 coverage", coverage, float(np.mean(np.abs(drift_truth(100 * Xs[:, 0] + 25) - _m) <= 1.96 * _s)), tol=1e-9)"""),
    (r"""**Task 6 (Matérn 3/2).** Write `matern32(A, B, ell, sf)` = $\sigma_f^2(1 + \sqrt3 r/\ell)e^{-\sqrt3 r/\ell}$ with $r$ the Euclidean distance.""",
     "def matern32(A, B, ell, sf):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def matern32(A, B, ell, sf):\n    r = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)) / ell\n    return sf ** 2 * (1 + np.sqrt(3) * r) * np.exp(-np.sqrt(3) * r)",
     r"""check_function("T6 matern32", matern32, [((X, Xs, 0.2, 1.0), Matern(0.2, nu=1.5)(X, Xs)), ((X, X, 0.5, 2.0), 4.0 * Matern(0.5, nu=1.5)(X))], tol=1e-10)"""),
    (r"""**Task 7 (expected improvement).** Write `expected_improvement(mu, s, best, xi)` for **minimisation**: $(g^+-\xi-\mu)\Phi(z) + s\,\phi(z)$, $z = (g^+-\xi-\mu)/s$ (arrays allowed).""",
     "def expected_improvement(mu, s, best, xi=0.01):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def expected_improvement(mu, s, best, xi=0.01):\n    z = (best - xi - mu) / s\n    return (best - xi - mu) * stats.norm.cdf(z) + s * stats.norm.pdf(z)",
     r"""def _ei(mu, s, b, xi):
    z = (b - xi - mu) / s
    return (b - xi - mu) * stats.norm.cdf(z) + s * stats.norm.pdf(z)
check_function("T7 expected_improvement", expected_improvement,
               [((0.9, 0.3, 1.0, 0.01), _ei(0.9, 0.3, 1.0, 0.01)), ((np.array([2.0, 0.5]), np.array([0.1, 0.4]), 1.0, 0.0), _ei(np.array([2.0, 0.5]), np.array([0.1, 0.4]), 1.0, 0.0))], tol=1e-10)
_mc = np.random.default_rng(0).normal(1.2, 0.5, 1_000_000)
check("T7 EI = Monte Carlo", float(expected_improvement(1.2, 0.5, 1.0, 0.0)), float(np.maximum(0, 1.0 - _mc).mean()), tol=2e-3)"""),
    (r"""**Task 8 (next trim code).** Trim codes `xb = [0.1, 0.4, 0.7, 0.9]` were measured with `trim_measure(xb, seed=1)`. Fit `gp_predict` with $\ell = 0.15$, $\sigma_f = 1$, $\sigma_n = 0.05$ to the **centred** measurements (subtract their mean, add it back to the predicted mean), evaluate EI ($\xi = 0.01$, best = the smallest measurement) on `grid = np.linspace(0, 1, 501)` and store `next_code` = the grid value with the largest EI.""",
     "xb = np.array([0.1, 0.4, 0.7, 0.9])\nyb = trim_measure(xb, seed=1)\ngrid = np.linspace(0, 1, 501)\nnext_code = None  # YOUR CODE HERE",
     "xb = np.array([0.1, 0.4, 0.7, 0.9])\nyb = trim_measure(xb, seed=1)\ngrid = np.linspace(0, 1, 501)\n_m8, _v8 = gp_predict(xb[:, None], yb - yb.mean(), grid[:, None], 0.15, 1.0, 0.05)\n_ei8 = expected_improvement(_m8 + yb.mean(), np.sqrt(np.clip(_v8, 1e-12, None)), yb.min(), 0.01)\nnext_code = float(grid[np.argmax(_ei8)])",
     r"""_xb = np.array([0.1, 0.4, 0.7, 0.9])
_yb = trim_measure(_xb, seed=1)
_gg = GaussianProcessRegressor(C(1.0, "fixed") * RBF(0.15, "fixed"), alpha=0.05 ** 2, optimizer=None).fit(_xb[:, None], _yb - _yb.mean())
_m, _s = _gg.predict(np.linspace(0, 1, 501)[:, None], return_std=True)
_e = _ei(_m + _yb.mean(), np.maximum(_s, 1e-6), _yb.min(), 0.01)
check("T8 next_code", next_code, float(np.linspace(0, 1, 501)[np.argmax(_e)]), tol=1e-9)"""),
    (r"""**Task 9 (kriging).** On `w = wafer_map_param(radius=12, noise_sd=0.3, n_outliers=0, seed=5)` use the scaled coordinates `XY = w[["x","y"]].to_numpy() / 12` and the 60 probed dies `idx = np.random.default_rng(5).choice(len(w), 60, replace=False)`. With `gp_predict`, $\ell = 0.6$, $\sigma_f = 1$, $\sigma_n = 0.3$, predict the **centred** values (add the mean of the probed values back) at every die; store `krig` (one value per die) and `rmse_krig` = RMSE of `krig` vs `w["trend"]`.""",
     "w = wafer_map_param(radius=12, noise_sd=0.3, n_outliers=0, seed=5)\nXY = w[[\"x\", \"y\"]].to_numpy() / 12\nidx = np.random.default_rng(5).choice(len(w), 60, replace=False)\nkrig = None  # YOUR CODE HERE\nrmse_krig = None",
     "w = wafer_map_param(radius=12, noise_sd=0.3, n_outliers=0, seed=5)\nXY = w[[\"x\", \"y\"]].to_numpy() / 12\nidx = np.random.default_rng(5).choice(len(w), 60, replace=False)\n_v = w[\"value\"].to_numpy()[idx]\nkrig = gp_predict(XY[idx], _v - _v.mean(), XY, 0.6, 1.0, 0.3)[0] + _v.mean()\nrmse_krig = float(np.sqrt(np.mean((krig - w[\"trend\"].to_numpy()) ** 2)))",
     r"""_v = w["value"].to_numpy()[idx]
_gk = GaussianProcessRegressor(C(1.0, "fixed") * RBF(0.6, "fixed"), alpha=0.09, optimizer=None).fit(XY[idx], _v - _v.mean())
_k = _gk.predict(XY) + _v.mean()
check_array("T9 krig", krig, _k, tol=1e-8)
check("T9 rmse_krig", rmse_krig, float(np.sqrt(np.mean((_k - w["trend"].to_numpy()) ** 2))), tol=1e-9)
check("T9 kriging error is below the measurement noise", bool(rmse_krig < 0.3), True)"""),
    (r"""**Task 10 (interpretation).** Answer with `True` / `False`:
- `var_depends_on_y`: does the GP posterior variance (fixed hyperparameters) depend on the measured y values?
- `extrapolation_reverts`: far from all data, does the posterior mean of a zero-mean stationary GP return to the prior mean?
- `noise_optional`: is it safe to fit noisy repeated measurements with zero noise variance?
- `cost_cubic`: does exact GP fitting cost grow like $n^3$ in the number of training points?""",
     "var_depends_on_y = None  # YOUR CODE HERE\nextrapolation_reverts = None\nnoise_optional = None\ncost_cubic = None",
     "var_depends_on_y = False\nextrapolation_reverts = True\nnoise_optional = False\ncost_cubic = True",
     r"""check("T10 var_depends_on_y", var_depends_on_y, False)
check("T10 extrapolation_reverts", extrapolation_reverts, True)
check("T10 noise_optional", noise_optional, False)
check("T10 cost_cubic", cost_cubic, True)"""),
]
def build(kind: str):
    head = (f"# m27 Gaussian processes: {kind}\n\n"
            "Data: `drift_vs_temp(n=15, seed=4)`: 15 chamber measurements of an offset drift (mV) vs temperature, "
            "plus a trim-tuning and a wafer-kriging task. "
            "Write your code in the cells marked `# YOUR CODE HERE`, then run the check cell below it. "
            "Tasks build on each other: run them in order.")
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
