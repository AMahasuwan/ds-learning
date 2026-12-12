"""Build the m04 statistics (likelihood & estimation) notebooks (lesson, assignment, solution).

Run: conda run -n ds_learning python scripts/make_m04.py
Idempotent: overwrites the three notebooks in modules/b0_foundations/m04_statistics_estimation/.
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

MID = "m04_statistics_estimation"
OUT = Path(__file__).resolve().parent.parent / "modules" / "b0_foundations" / MID
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}


def md(s):
    return new_markdown_cell(s.strip("\n"))


def code(s):
    return new_code_cell(s.strip("\n"))


SETUP = r'''
import numpy as np
from scipy import optimize, stats
from dslearn.grader import check, check_array, check_function, set_module, summary
from dslearn.plotting import new_figure
set_module("m04_statistics_estimation")
rng = np.random.default_rng(0)
# Offset voltage (mV) of 40 parts from one lot: the running example of this module
vos = rng.normal(loc=0.35, scale=1.2, size=40)
# Leakage current (nA), right-skewed: log-normal
leak = rng.lognormal(mean=np.log(5.0), sigma=0.6, size=60)
'''

LESSON = [
    md(r'''
# m04 Statistics: likelihood & estimation: lesson

m03 went from a known distribution to the data it produces. Statistics goes **backwards**: from the data to the distribution. That reverse step is what every model fit does. This module builds:

1. populations, samples and estimators, and how to judge an estimator (bias, variance, MSE);
2. **likelihood and maximum likelihood (MLE)**, derived for the Bernoulli and the normal;
3. the bridge to ML: **minimising MSE is Gaussian MLE, minimising cross-entropy is Bernoulli MLE**;
4. MAP estimation, where a prior acts as regularisation;
5. uncertainty: standard error, confidence intervals, bootstrap;
6. hypothesis tests, p-values, the t-test, and the multiple-testing trap.

Structure (foundation variant): **Intuition, Math, Code it (NumPy), Worked example, Where it is used in ML, Assignment.**
'''),
    code(SETUP),
    md(r'''
## 1. Population, sample, estimator

**Intuition.** The *population* is every part the process will ever make; its offset distribution has a true mean $\mu$ and sd $\sigma$ that nobody knows. You test a *sample* of $n=40$ parts. A **statistic** is any number computed from the sample; an **estimator** is a statistic used to guess a population parameter, e.g. $\hat\mu = \bar x$.

The key idea: if you took a different sample of 40 you would get a different $\bar x$. The estimate is a random variable with its own **sampling distribution**. Every question about "how sure are we" is a question about that distribution.

**Samples must be representative.** All formulas below assume independent draws from the population of interest. A sample of 40 parts from one wafer edge says little about the lot (Practical Statistics for Data Scientists › Ch. 2 › Random Sampling and Sample Bias, PDF p.66).
'''),
    code(r'''
mu_true, sd_true, n = 0.35, 1.2, 40
xbars = rng.normal(mu_true, sd_true, size=(5000, n)).mean(axis=1)
print(f"this sample: xbar = {vos.mean():.3f} mV, s = {vos.std(ddof=1):.3f} mV")
print(f"5000 other samples: xbar ranges {xbars.min():.2f} .. {xbars.max():.2f}, sd {xbars.std():.4f} (theory sigma/sqrt(n) = {sd_true/np.sqrt(n):.4f})")
fig, ax = new_figure("Sampling distribution of the mean (n = 40)", "xbar (mV)", "count")
ax.hist(xbars, bins=60)
ax.axvline(mu_true, color="k", ls="--");
'''),
    md(r'''
## 2. Bias, variance and MSE of an estimator

For an estimator $\hat\theta$ of $\theta$:
$$\text{Bias}(\hat\theta) = E[\hat\theta] - \theta, \qquad \operatorname{MSE}(\hat\theta) = E[(\hat\theta-\theta)^2].$$
**Decomposition.** Add and subtract $E[\hat\theta]$ inside the square:
$$E[(\hat\theta - E\hat\theta + E\hat\theta - \theta)^2] = \underbrace{E[(\hat\theta - E\hat\theta)^2]}_{\operatorname{Var}(\hat\theta)} + 2\underbrace{E[\hat\theta - E\hat\theta]}_{=0}(E\hat\theta-\theta) + (E\hat\theta-\theta)^2,$$
$$\boxed{\operatorname{MSE} = \operatorname{Var} + \text{Bias}^2.}$$
This is the **bias-variance trade-off** you will meet in every model module: a slightly biased estimator can win if it cuts the variance (ridge regression, shrinkage, pruned trees).

### Why the sample variance divides by $n-1$
Take $\hat\sigma^2_n = \frac1n\sum(x_i-\bar x)^2$. Write $x_i - \bar x = (x_i-\mu) - (\bar x-\mu)$ and expand:
$$\sum_i (x_i-\bar x)^2 = \sum_i (x_i-\mu)^2 - 2(\bar x-\mu)\sum_i(x_i-\mu) + n(\bar x-\mu)^2 = \sum_i (x_i-\mu)^2 - n(\bar x-\mu)^2,$$
using $\sum_i(x_i-\mu) = n(\bar x-\mu)$. Take expectations: $E\sum(x_i-\mu)^2 = n\sigma^2$ and $E[(\bar x-\mu)^2] = \operatorname{Var}(\bar x) = \sigma^2/n$. So
$$E\Big[\sum_i (x_i-\bar x)^2\Big] = n\sigma^2 - \sigma^2 = (n-1)\sigma^2.$$
Hence $E[\hat\sigma^2_n] = \frac{n-1}{n}\sigma^2$ (bias $-\sigma^2/n$) and $s^2 = \frac{1}{n-1}\sum(x_i-\bar x)^2$ is unbiased. Intuition: $\bar x$ is fitted to the same data, so the data sit closer to $\bar x$ than to the true $\mu$; one "degree of freedom" is used up. Yet $\hat\sigma^2_n$ has the **lower MSE**: a first bias-variance example.
'''),
    code(r'''
n, sigma2 = 5, 4.0
x = rng.normal(0, np.sqrt(sigma2), size=(200_000, n))
for ddof in (0, 1):
    est = x.var(axis=1, ddof=ddof)
    bias = est.mean() - sigma2
    print(f"ddof={ddof}: bias {bias:+.3f} (theory {-sigma2/n if ddof == 0 else 0.0:+.3f}), var {est.var():.3f}, MSE {np.mean((est - sigma2)**2):.3f}")
'''),
    md(r'''
## 3. Likelihood and maximum likelihood

**Intuition.** Turn the probability model around. $p(x\mid\theta)$ as a function of $x$ with $\theta$ fixed is a distribution. The same formula as a function of $\theta$ with the observed data fixed is the **likelihood** $L(\theta)$: how well each candidate parameter value explains the data you actually saw. The **MLE** is the value that explains it best (NIST/SEMATECH e-Handbook › 1.3.6.5.2 Maximum Likelihood › p.315).

For independent observations the joint probability is a product, so we work with the log (sums are easier, and the maximiser does not change because $\log$ is increasing):
$$L(\theta) = \prod_{i=1}^n p(x_i\mid\theta), \qquad \ell(\theta) = \log L(\theta) = \sum_{i=1}^n \log p(x_i\mid\theta).$$
In ML we *minimise* the **negative log-likelihood** $\text{NLL}(\theta) = -\ell(\theta)$.

### 3.1 Bernoulli MLE (yield)
Data $x_i\in\{0,1\}$ (1 = pass), $k=\sum x_i$ passes out of $n$. $p(x\mid p) = p^{x}(1-p)^{1-x}$, so
$$\ell(p) = \sum_i [x_i\log p + (1-x_i)\log(1-p)] = k\log p + (n-k)\log(1-p).$$
Set the derivative to zero:
$$\frac{d\ell}{dp} = \frac{k}{p} - \frac{n-k}{1-p} = 0 \;\Rightarrow\; k(1-p) = (n-k)p \;\Rightarrow\; \hat p = \frac{k}{n}.$$
Second derivative $-k/p^2 - (n-k)/(1-p)^2 < 0$, so it is a maximum. The MLE of yield is the observed pass fraction: reassuring.

### 3.2 Normal MLE
$$\ell(\mu,\sigma^2) = \sum_i \Big[-\tfrac12\log(2\pi\sigma^2) - \frac{(x_i-\mu)^2}{2\sigma^2}\Big] = -\frac n2\log(2\pi\sigma^2) - \frac{1}{2\sigma^2}\sum_i (x_i-\mu)^2.$$
Derivative in $\mu$: $\frac{\partial\ell}{\partial\mu} = \frac{1}{\sigma^2}\sum_i (x_i-\mu) = 0 \Rightarrow \hat\mu = \bar x$.

Derivative in $v=\sigma^2$: $\frac{\partial\ell}{\partial v} = -\frac{n}{2v} + \frac{1}{2v^2}\sum_i(x_i-\mu)^2 = 0 \Rightarrow \hat\sigma^2 = \frac1n\sum_i(x_i-\bar x)^2.$

So the normal MLE of the variance is the **biased** $1/n$ version of section 2. "MLE" does not mean "unbiased"; it means "most likely", and it is consistent (the bias vanishes as $n$ grows).
'''),
    code(r'''
def normal_nll(mu, sigma, x):
    x = np.asarray(x)
    return 0.5 * x.size * np.log(2 * np.pi * sigma**2) + np.sum((x - mu) ** 2) / (2 * sigma**2)

mu_hat, s2_hat = vos.mean(), np.mean((vos - vos.mean()) ** 2)
print(f"closed form MLE: mu = {mu_hat:.4f}, sigma = {np.sqrt(s2_hat):.4f}")
print(f"scipy norm.fit : mu = {stats.norm.fit(vos)[0]:.4f}, sigma = {stats.norm.fit(vos)[1]:.4f}")
res = optimize.minimize(lambda th: normal_nll(th[0], np.exp(th[1]), vos), x0=[0.0, 0.0])
print(f"numeric minimise NLL: mu = {res.x[0]:.4f}, sigma = {np.exp(res.x[1]):.4f}")
print("NLL check vs scipy logpdf:", np.isclose(normal_nll(0.3, 1.1, vos), -stats.norm.logpdf(vos, 0.3, 1.1).sum()))

# Log-likelihood surface on a grid, MLE marked
mus = np.linspace(-0.5, 1.2, 120)
sds = np.linspace(0.7, 2.0, 120)
LL = np.array([[-normal_nll(m, s, vos) for m in mus] for s in sds])
fig, ax = new_figure("Normal log-likelihood surface (offset data, n = 40)", "mu (mV)", "sigma (mV)")
ax.contour(mus, sds, LL, levels=np.max(LL) - np.array([20, 10, 5, 2, 0.5]))
ax.plot(mu_hat, np.sqrt(s2_hat), "r*", ms=14, label="MLE")
ax.legend();
'''),
    md(r'''
## 4. The bridge to ML: losses are negative log-likelihoods

### 4.1 Mean squared error = Gaussian MLE
Regression model: $y_i = f(x_i;w) + \varepsilon_i$ with $\varepsilon_i \sim N(0,\sigma^2)$ independent. Then $y_i \sim N(f(x_i;w), \sigma^2)$ and, exactly as in 3.2,
$$\text{NLL}(w) = \frac n2\log(2\pi\sigma^2) + \frac{1}{2\sigma^2}\sum_i \big(y_i - f(x_i;w)\big)^2.$$
The first term does not depend on $w$, and $1/(2\sigma^2)$ is a positive constant, so
$$\arg\min_w \text{NLL}(w) = \arg\min_w \sum_i (y_i - f(x_i;w))^2 = \arg\min_w \operatorname{MSE}(w).$$
**Least squares is maximum likelihood under Gaussian noise.** This tells you when least squares is the right tool (roughly symmetric, constant-variance noise) and when it is not (outliers or heavy tails, which call for a Laplace likelihood or the L1 / Huber loss).

### 4.2 Binary cross-entropy = Bernoulli MLE
Classification: $y_i\in\{0,1\}$ and the model outputs $p_i = P(y_i=1\mid x_i;w)$ (for logistic regression $p_i = \sigma(w^\top x_i)$). From 3.1 with a different $p$ per row:
$$\text{NLL}(w) = -\sum_i \big[y_i\log p_i + (1-y_i)\log(1-p_i)\big].$$
Divided by $n$ this is exactly **binary cross-entropy**, the default Keras loss `binary_crossentropy`. Training a classifier = maximum likelihood for a Bernoulli model. (m06 shows the same quantity from information theory.)
'''),
    code(r'''
# Calibrate a sensor: y = a + b * x + Gaussian noise. Fit by minimising NLL and by least squares.
x = np.linspace(0, 5, 50)
y = 0.2 + 1.9 * x + rng.normal(0, 0.3, x.size)
nll = lambda th: normal_nll(0.0, np.exp(th[2]), y - (th[0] + th[1] * x))
th = optimize.minimize(nll, x0=[0, 1, 0]).x
b_ls, a_ls = np.polyfit(x, y, 1)
print(f"MLE        : a = {th[0]:.4f}, b = {th[1]:.4f}, sigma = {np.exp(th[2]):.4f}")
print(f"least sq.  : a = {a_ls:.4f}, b = {b_ls:.4f}, sigma_MLE = {np.sqrt(np.mean((y - a_ls - b_ls*x)**2)):.4f}")

# Bernoulli: cross-entropy equals the mean Bernoulli NLL
yb = rng.random(200) < 0.3
p = np.clip(rng.uniform(0.05, 0.95, 200), 1e-12, 1 - 1e-12)
bce = -np.mean(yb * np.log(p) + (1 - yb) * np.log(1 - p))
print(f"BCE {bce:.6f} vs -mean(bernoulli.logpmf) {-stats.bernoulli.logpmf(yb, p).mean():.6f}")
'''),
    md(r'''
## 5. MAP: priors as regularisation (preview of m08 and m26)

MLE uses only the data. With little data it can be silly: 0 fails in 20 units gives $\hat p_{\text{fail}} = 0$, a claim that the part *never* fails. **Maximum a posteriori** estimation adds a prior $p(\theta)$ and maximises the posterior, from Bayes rule $p(\theta\mid x)\propto p(x\mid\theta)p(\theta)$:
$$\hat\theta_{\text{MAP}} = \arg\max_\theta \big[\ell(\theta) + \log p(\theta)\big].$$
**Beta prior for a fail rate.** With prior $p(\theta)\propto\theta^{a-1}(1-\theta)^{b-1}$ and $k$ fails in $n$:
$$\ell + \log p = (k+a-1)\log\theta + (n-k+b-1)\log(1-\theta) \;\Rightarrow\; \hat\theta_{\text{MAP}} = \frac{k+a-1}{n+a+b-2}.$$
The prior acts like $a-1$ extra fails and $b-1$ extra passes.

**Gaussian prior on regression weights.** With $w_j\sim N(0,\tau^2)$, $\log p(w) = -\frac{1}{2\tau^2}\sum_j w_j^2 + \text{const}$, so
$$\hat w_{\text{MAP}} = \arg\min_w \Big[\sum_i (y_i - f(x_i;w))^2 + \lambda\sum_j w_j^2\Big], \qquad \lambda = \sigma^2/\tau^2.$$
That is **ridge regression**: an L2 penalty *is* a Gaussian prior. A Laplace prior gives the L1 penalty of the lasso. A tight prior (small $\tau$) means strong regularisation.
'''),
    code(r'''
k, n = 0, 20
for a, b in [(1, 1), (2, 20), (2, 100)]:
    print(f"Beta({a},{b}) prior: MAP fail rate = {(k + a - 1) / (n + a + b - 2):.4f}   (MLE = {k/n:.4f})")
'''),
    md(r'''
## 6. Standard error and confidence intervals

**Standard error (SE)** = sd of the sampling distribution of an estimator. For the mean, from m03: $\operatorname{SE}(\bar x) = \sigma/\sqrt n$, estimated by $s/\sqrt n$ (Practical Statistics for Data Scientists › Ch. 2 › Standard Error, PDF p.78). Four times the data halves the SE.

**Confidence interval for the mean.** If the data are normal, the standardised mean with the *estimated* sd follows a Student t distribution with $n-1$ degrees of freedom:
$$T = \frac{\bar x - \mu}{s/\sqrt n} \sim t_{n-1}.$$
So $P(-t^* \le T \le t^*) = 0.95$ with $t^* = t_{n-1,\,0.975}$, and solving the inequality for $\mu$:
$$\bar x - t^*\frac{s}{\sqrt n} \;\le\; \mu \;\le\; \bar x + t^*\frac{s}{\sqrt n}.$$
By the CLT this is also approximately right for non-normal data when $n$ is moderate. The t has heavier tails than the normal to pay for estimating $\sigma$; for $n\ge 30$, $t^*\approx 2.0$ vs $z^* = 1.96$.

**What "95 %" means.** The *procedure* captures the true $\mu$ in 95 % of repeated samples. A given interval either contains $\mu$ or not; it is not "95 % probability that $\mu$ is in this interval" (that is a Bayesian credible interval). See Practical Statistics for Data Scientists › Chapter 2 › Confidence Intervals › p.83 (library citation).
'''),
    code(r'''
n = vos.size
xbar, s = vos.mean(), vos.std(ddof=1)
se = s / np.sqrt(n)
tcrit = stats.t.ppf(0.975, df=n - 1)
ci = (xbar - tcrit * se, xbar + tcrit * se)
print(f"xbar = {xbar:.4f}, SE = {se:.4f}, t* = {tcrit:.4f}, 95% CI = ({ci[0]:.4f}, {ci[1]:.4f})")
print("scipy:", stats.t.interval(0.95, df=n - 1, loc=xbar, scale=se))

# Coverage by simulation: how often does the interval contain the true mu?
samples = rng.normal(mu_true, sd_true, size=(10_000, n))
m, sd_ = samples.mean(axis=1), samples.std(axis=1, ddof=1)
hit_t = np.abs(m - mu_true) <= tcrit * sd_ / np.sqrt(n)
samples5 = samples[:, :5]
m5, s5 = samples5.mean(axis=1), samples5.std(axis=1, ddof=1)
print(f"coverage n=40 t-interval {hit_t.mean():.3f}")
print(f"coverage n=5: t-interval {np.mean(np.abs(m5 - mu_true) <= stats.t.ppf(0.975, 4)*s5/np.sqrt(5)):.3f}, "
      f"z-interval {np.mean(np.abs(m5 - mu_true) <= 1.96*s5/np.sqrt(5)):.3f} (too narrow)")
'''),
    md(r'''
## 7. The bootstrap

**Intuition.** The CI formula needs the sampling distribution. For a mean we derived it; for a median, a percentile or a Cpk we usually cannot. The bootstrap replaces the unknown population by the sample itself: resample $n$ values **with replacement**, recompute the statistic, repeat $B$ times. The spread of the $B$ values estimates the sampling distribution (Practical Statistics for Data Scientists › Ch. 2 › The Bootstrap, PDF p.79; NIST/SEMATECH e-Handbook › 1.3.3.4 Bootstrap Plot › p.70).

**Percentile CI** (library citation above, p.83): take the 2.5 % and 97.5 % quantiles of the bootstrap values.

Caveats: the sample must represent the population (it cannot invent tails it never saw), and statistics that depend on extremes (range, max, min) bootstrap badly (NIST, same section).
'''),
    code(r'''
B = 5000
g = np.random.default_rng(123)
idx = g.integers(0, leak.size, size=(B, leak.size))
boot_med = np.median(leak[idx], axis=1)
lo, hi = np.percentile(boot_med, [2.5, 97.5])
print(f"median leakage = {np.median(leak):.3f} nA, bootstrap SE = {boot_med.std(ddof=1):.3f}, 95% CI = ({lo:.3f}, {hi:.3f})")
res = stats.bootstrap((leak,), np.median, n_resamples=B, method="percentile", random_state=np.random.default_rng(123))
print(f"scipy.stats.bootstrap percentile CI = ({res.confidence_interval.low:.3f}, {res.confidence_interval.high:.3f})")
fig, ax = new_figure("Bootstrap distribution of the median leakage", "median (nA)", "count")
ax.hist(boot_med, bins=50)
for v in (lo, hi):
    ax.axvline(v, color="k", ls="--")
'''),
    md(r'''
## 8. Hypothesis tests and p-values

**Logic** (Practical Statistics for Data Scientists › Ch. 3 › Hypothesis Tests, PDF p.111; Statistical Significance and p-Values, PDF p.121):

1. State a **null hypothesis** $H_0$ (nothing changed: "the new probe card gives the same mean offset as the old one").
2. Choose a test statistic whose distribution under $H_0$ is known.
3. The **p-value** is the probability, *assuming $H_0$ is true*, of a statistic at least as extreme as the one observed.
4. If $p < \alpha$ (commonly 0.05) reject $H_0$. $\alpha$ is the false-alarm rate you accept (type I error); missing a real change is a type II error, and $1-P(\text{type II})$ is the **power**.

The p-value is **not** the probability that $H_0$ is true, and a small p-value does not mean a large or important effect: with 100,000 parts a 0.01 mV shift is "significant". Always report the effect size with a CI.

### Two-sample t-test (Welch)
Groups A, B with means $\bar x_A,\bar x_B$, variances $s_A^2, s_B^2$, sizes $n_A,n_B$. The difference of means has SE $\sqrt{s_A^2/n_A + s_B^2/n_B}$ (variances of independent quantities add), so
$$t = \frac{\bar x_A - \bar x_B}{\sqrt{s_A^2/n_A + s_B^2/n_B}},\qquad \nu = \frac{(s_A^2/n_A + s_B^2/n_B)^2}{\frac{(s_A^2/n_A)^2}{n_A-1} + \frac{(s_B^2/n_B)^2}{n_B-1}}$$
(Welch-Satterthwaite degrees of freedom), and the two-sided p-value is $2\,P(t_\nu > |t|)$. Welch does not assume equal variances; prefer it by default (PSDS › Ch. 3 › t-Tests, PDF p.128).
'''),
    code(r'''
g2 = np.random.default_rng(2)
old = g2.normal(0.35, 1.2, 40)     # offsets with old probe card
new = g2.normal(0.95, 1.5, 35)     # new card: true shift +0.6 mV
# Power check: rerun with other seeds; a true 0.6 mV shift is NOT always detected at n = 35-40.
def welch(a, b):
    va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    t = (a.mean() - b.mean()) / np.sqrt(va + vb)
    nu = (va + vb) ** 2 / (va**2 / (a.size - 1) + vb**2 / (b.size - 1))
    return t, nu, 2 * stats.t.sf(abs(t), nu)
t, nu, pval = welch(old, new)
r = stats.ttest_ind(old, new, equal_var=False)
print(f"mine : t = {t:.4f}, df = {nu:.2f}, p = {pval:.5f}")
print(f"scipy: t = {r.statistic:.4f}, p = {r.pvalue:.5f}")
print(f"effect: mean shift = {new.mean() - old.mean():.3f} mV")
'''),
    md(r'''
## 9. Multiple testing

A test program has hundreds of parameters. Test each one for a lot-to-lot shift at $\alpha = 0.05$ and, even if **nothing** changed, you expect $0.05\times m$ false alarms; the chance of at least one is $1-(1-\alpha)^m$, which is 99.4 % for $m=100$ (PSDS › Ch. 3 › Multiple Testing, PDF p.130).

- **Bonferroni:** test each at $\alpha/m$. Controls the probability of *any* false alarm (family-wise error). Simple, conservative.
- **Benjamini-Hochberg (BH):** controls the **false discovery rate** (expected share of false alarms among the flagged). Sort p-values $p_{(1)}\le\dots\le p_{(m)}$, find the largest $k$ with $p_{(k)} \le \frac{k}{m}\alpha$, and reject the $k$ smallest. Much more power when there are real effects.

Same lesson for ML: if you try 200 features or 200 hyperparameter settings and keep the best on one validation set, part of the "improvement" is selection noise (m41, m45).
'''),
    code(r'''
m = 200
g = np.random.default_rng(5)
pv_null = np.array([stats.ttest_ind(g.normal(size=30), g.normal(size=30)).pvalue for _ in range(m)])
print(f"all-null: {np.sum(pv_null < 0.05)} of {m} 'significant' at 0.05; Bonferroni flags {np.sum(pv_null < 0.05/m)}")

def bh_reject(p, alpha=0.05):
    p = np.asarray(p)
    order = np.argsort(p)
    thresh = alpha * np.arange(1, p.size + 1) / p.size
    below = p[order] <= thresh
    k = np.max(np.nonzero(below)[0]) + 1 if below.any() else 0
    rej = np.zeros(p.size, bool)
    rej[order[:k]] = True
    return rej

# 20 real shifts among 200 parameters
pv = np.array([stats.ttest_ind(g.normal(size=30), g.normal(0.9 if i < 20 else 0.0, 1, 30)).pvalue for i in range(m)])
rej = bh_reject(pv)
print(f"BH: flagged {rej.sum()}, true positives {rej[:20].sum()}, false {rej[20:].sum()}")
print("matches scipy false_discovery_control:", np.array_equal(rej, stats.false_discovery_control(pv) <= 0.05))
print(f"Bonferroni: flagged {np.sum(pv < 0.05/m)}, uncorrected: {np.sum(pv < 0.05)} (false {np.sum(pv[20:] < 0.05)})")
'''),
    md(r'''
## 10. Where this is used in ML

| Concept | Where it reappears |
|---|---|
| MLE / NLL | the training objective of nearly every model: linear (m07), logistic (m09), GLMs (m10), GMM/EM (m19), neural nets (m31+) |
| MSE = Gaussian NLL | regression losses; choosing L1 / Huber when noise is heavy-tailed |
| Cross-entropy = Bernoulli NLL | logistic regression, Keras `binary_crossentropy` / `categorical_crossentropy` |
| MAP, priors | ridge and lasso (m08), Bayesian models (m26), weight decay in DL (m32) |
| Bias / variance / MSE | the bias-variance trade-off, under/over-fitting, ensembles (m16, m17) |
| SE, CI, bootstrap | error bars on CV scores, uncertainty (m41, m44), random forest bagging (m16) |
| Tests, multiple testing | feature screening, A/B comparison of models, why leaderboard winners overfit (m41, m45) |

## References
- NIST/SEMATECH e-Handbook of Statistical Methods › 1. Exploratory Data Analysis › 1.3.6.5.2. Maximum Likelihood › p.315; 8. Assessing Product Reliability › 8.4.1.2. Maximum likelihood estimation › p.2289 (small samples: MLE can be heavily biased); 1. Exploratory Data Analysis › 1.3.3.4. Bootstrap Plot › p.70.
- Practical Statistics for Data Scientists (2nd ed.) › Chapter 2. Data and Sampling Distributions › Confidence Intervals › p.83 and › Sampling Distribution of a Statistic / Central Limit Theorem › p.78 (library citations); Random Sampling and Sample Bias (PDF p.66), Standard Error (PDF p.78), The Bootstrap (PDF p.79); Chapter 3. Statistical Experiments and Significance Testing › Hypothesis Tests (PDF p.111), Statistical Significance and p-Values (PDF p.121), t-Tests (PDF p.128), Multiple Testing (PDF p.130).

Next: `assignment.ipynb`.
'''),
]

TASKS = [
    (r'''**Task 1. Bernoulli MLE.** Write `bernoulli_mle(x)` that returns the MLE of $p$ for a 0/1 array (section 3.1).''',
     "def bernoulli_mle(x):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def bernoulli_mle(x):\n    return float(np.mean(np.asarray(x, float)))",
     "check_function(\"bernoulli_mle\", bernoulli_mle, [(([1, 1, 0, 1],), 0.75), (([0] * 9 + [1],), 0.1), (([1] * 5,), 1.0)])"),
    (r'''**Task 2. Normal MLE.** Write `normal_mle(x)` returning `np.array([mu_hat, sigma2_hat])` (MLE: divide by $n$).''',
     "def normal_mle(x):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def normal_mle(x):\n    x = np.asarray(x, float)\n    mu = x.mean()\n    return np.array([mu, np.mean((x - mu) ** 2)])",
     "check_function(\"normal_mle\", normal_mle, [(([1.0, 2.0, 3.0, 6.0],), np.array([3.0, 3.5])), ((vos,), np.array([vos.mean(), vos.var(ddof=0)]))])"),
    (r'''**Task 3. Gaussian NLL.** Write `gauss_nll(mu, sigma, x)` $= \frac n2\log(2\pi\sigma^2) + \frac{1}{2\sigma^2}\sum(x_i-\mu)^2$ in NumPy (no scipy).''',
     "def gauss_nll(mu, sigma, x):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def gauss_nll(mu, sigma, x):\n    x = np.asarray(x, float)\n    return 0.5 * x.size * np.log(2 * np.pi * sigma**2) + np.sum((x - mu) ** 2) / (2 * sigma**2)",
     "check_function(\"gauss_nll\", gauss_nll, [((m, s, vos), float(-stats.norm.logpdf(vos, m, s).sum())) for m, s in [(0.0, 1.0), (0.4, 1.3), (-1.0, 2.5)]])"),
    (r'''**Task 4. Binary cross-entropy.** Write `bce(y, p)` returning the **mean** binary cross-entropy. Clip `p` to $[10^{-12}, 1-10^{-12}]$ so $\log 0$ never occurs.''',
     "def bce(y, p):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def bce(y, p):\n    y = np.asarray(y, float)\n    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)\n    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))",
     "_y = np.array([1, 0, 1, 1, 0])\n_p = np.array([0.9, 0.2, 0.6, 0.99, 0.4])\ncheck_function(\"bce\", bce, [((_y, _p), float(-stats.bernoulli.logpmf(_y, _p).mean())), (([1, 0], [0.5, 0.5]), np.log(2))])"),
    (r'''**Task 5. Bias of the MLE variance.** For $n=8$ normal samples with $\sigma^2=2.5$, store the bias $E[\hat\sigma^2_n]-\sigma^2$ of the divide-by-$n$ estimator in `bias_mle_var` (use the formula from section 2, no simulation).''',
     "bias_mle_var = None  # YOUR CODE HERE",
     "bias_mle_var = -2.5 / 8",
     "check(\"bias_mle_var\", bias_mle_var, -0.3125)"),
    (r'''**Task 6. MAP fail rate.** 0 fails were seen in 50 units. With a Beta$(a=2, b=30)$ prior, store the MAP fail-rate estimate in `map_fail`.''',
     "map_fail = None  # YOUR CODE HERE",
     "map_fail = (0 + 2 - 1) / (50 + 2 + 30 - 2)",
     "check(\"map_fail\", map_fail, 1 / 80)"),
    (r'''**Task 7. Standard error and 95 % t-interval.** For the `leak` data store the standard error of the mean in `se_leak` and the 95 % t confidence interval for the mean as `ci_leak = np.array([low, high])`. Use `stats.t.ppf` for the critical value.''',
     "se_leak = None  # YOUR CODE HERE\nci_leak = None",
     "se_leak = leak.std(ddof=1) / np.sqrt(leak.size)\n_t = stats.t.ppf(0.975, leak.size - 1)\nci_leak = np.array([leak.mean() - _t * se_leak, leak.mean() + _t * se_leak])",
     "_se = stats.sem(leak)\ncheck(\"se_leak\", se_leak, _se)\ncheck_array(\"ci_leak\", ci_leak, np.array(stats.t.interval(0.95, leak.size - 1, loc=leak.mean(), scale=_se)))"),
    (r'''**Task 8. Bootstrap CI of the 90th percentile.** With `g = np.random.default_rng(2024)`, draw `idx = g.integers(0, leak.size, size=(4000, leak.size))`, compute the 90th percentile of each resample (`np.percentile(..., 90, axis=1)`), and store the percentile 95 % CI as `boot_ci = np.array([low, high])`.''',
     "g = np.random.default_rng(2024)\nboot_ci = None  # YOUR CODE HERE",
     "g = np.random.default_rng(2024)\nidx = g.integers(0, leak.size, size=(4000, leak.size))\nbq = np.percentile(leak[idx], 90, axis=1)\nboot_ci = np.percentile(bq, [2.5, 97.5])",
     "_g = np.random.default_rng(2024)\n_bq = np.percentile(leak[_g.integers(0, leak.size, size=(4000, leak.size))], 90, axis=1)\ncheck_array(\"boot_ci\", boot_ci, np.percentile(_bq, [2.5, 97.5]))\ncheck(\"boot_ci_contains_estimate\", bool(boot_ci[0] < np.percentile(leak, 90) < boot_ci[1]), True)"),
    (r'''**Task 9. Welch t-test from scratch.** Write `welch_t(a, b)` returning `np.array([t, p_two_sided])`. Use the Welch-Satterthwaite df and `stats.t.sf` only for the tail probability.''',
     "def welch_t(a, b):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def welch_t(a, b):\n    a, b = np.asarray(a, float), np.asarray(b, float)\n    va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size\n    t = (a.mean() - b.mean()) / np.sqrt(va + vb)\n    nu = (va + vb) ** 2 / (va**2 / (a.size - 1) + vb**2 / (b.size - 1))\n    return np.array([t, 2 * stats.t.sf(abs(t), nu)])",
     "_g = np.random.default_rng(9)\n_cases = []\nfor _ in range(3):\n    _a, _b = _g.normal(0, 1, 25), _g.normal(0.5, 2, 18)\n    _r = stats.ttest_ind(_a, _b, equal_var=False)\n    _cases.append(((_a, _b), np.array([_r.statistic, _r.pvalue])))\ncheck_function(\"welch_t\", welch_t, _cases)"),
    (r'''**Task 10. Benjamini-Hochberg.** Write `bh(p, alpha=0.05)` returning a boolean array, True for the hypotheses rejected by the BH procedure (section 9).''',
     "def bh(p, alpha=0.05):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def bh(p, alpha=0.05):\n    p = np.asarray(p, float)\n    order = np.argsort(p)\n    below = p[order] <= alpha * np.arange(1, p.size + 1) / p.size\n    k = np.max(np.nonzero(below)[0]) + 1 if below.any() else 0\n    rej = np.zeros(p.size, bool)\n    rej[order[:k]] = True\n    return rej",
     "_g = np.random.default_rng(11)\n_p1 = np.concatenate([_g.uniform(0, 0.004, 8), _g.uniform(0, 1, 92)])\n_p2 = np.array([0.01, 0.02, 0.03, 0.04, 0.05])\n_p3 = np.array([0.2, 0.5, 0.9])\ncheck_function(\"bh\", bh, [((p,), stats.false_discovery_control(p) <= 0.05) for p in (_p1, _p2, _p3)])"),
]


def build(kind: str):
    cells = [md(f"# m04 Statistics: likelihood & estimation: {kind}\n\nWrite your code in the cells marked `# YOUR CODE HERE`, then run the check cell below it. "
                "Each check prints PASS or FAIL with a hint. Re-read the matching lesson section if a check fails."),
             code(SETUP)]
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
