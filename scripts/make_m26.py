"""Generate the m26 Bayesian inference & MCMC notebooks (lesson, assignment, solution) with nbformat.
Run: conda run -n ds_learning python scripts/make_m26.py
Idempotent: overwrites the three notebooks in modules/b4_bayesian_timeseries/m26_bayesian_mcmc/.
Follows the full 8-part model template (course/module_template.md), same structure as make_m22.py.
"""
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
OUT = Path(__file__).resolve().parent.parent / "modules" / "b4_bayesian_timeseries" / "m26_bayesian_mcmc"
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}
def md(text: str):
    return new_markdown_cell(text.strip("\n"))
def code(text: str):
    return new_code_cell(text.strip("\n"))
SETUP_LESSON = r"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats, optimize, special
from sklearn.linear_model import BayesianRidge, Ridge
from dslearn.data import lot_fail_counts
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m26_bayesian_mcmc")
use_style()
np.set_printoptions(precision=5, suppress=True)
pd.set_option("display.precision", 5)
"""
LESSON = []
# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m26 Bayesian inference & MCMC: lesson
**Question the model answers:** *"An engineering lot of 60 units shows 0 FT fails. A production lot of 3000 units shows 52. What is each lot's fail rate, how sure am I, and what is a defensible upper limit when I have almost no fails?"*
Classical statistics treats the fail rate $p$ as a fixed unknown and asks how the **data** would vary. Bayesian statistics treats $p$ itself as uncertain: you start from a **prior** belief (what similar lots usually do), multiply by the **likelihood** of the data you saw, and get a **posterior** distribution for $p$. Every question ("what is $P(p > 1\,\%)$?", "how many fails in the next 500 units?") is then answered from that one distribution.
When the posterior has no closed form, **Markov chain Monte Carlo (MCMC)** draws samples from it using only the unnormalised density. You will build Metropolis-Hastings and Gibbs samplers from scratch, check them against closed-form answers, and diagnose them with trace plots, $\hat R$ and the effective sample size.
| Part | Content |
|---|---|
| 1 | How it thinks: prior x likelihood = posterior, on a grid |
| 2 | The math: Bayes' rule for parameters; Beta-Binomial and Normal-Normal conjugacy; credible intervals; the posterior predictive; Metropolis-Hastings (acceptance ratio from detailed balance); Gibbs; Bayesian linear regression = ridge; hierarchical models and shrinkage |
| 3 | Build it from scratch: grid posterior, MH sampler, $\hat R$, ESS, Gibbs sampler; all matched to closed forms |
| 4 | Statistics: credible vs confidence intervals (exact coverage), prior sensitivity, zero-fail limits |
| 5 | Data: counts, exposure, priors from history |
| 6 | Library: `scipy.stats` conjugate families, `sklearn.linear_model.BayesianRidge` matched from scratch |
| 7 | Failure modes: proposal scale, burn-in, multimodality, prior dominance, improper priors |
| 8 | Apply to test data: per-lot fail rates with partial pooling (empirical Bayes and full MCMC), graded assignment |
**Prerequisites:** m03 (Bayes' rule, Beta / Binomial / Normal), m04 (likelihood, MLE, confidence intervals), m08 (ridge).
**References used in this module**
- NIST/SEMATECH e-Handbook of Statistical Methods › 8. Assessing Product Reliability › 8.1.10. How can Bayesian methodology be used for reliability evaluation? › p.2221-2222 (parameters treated as random; credibility intervals; Bayes formula for densities $g(\theta\mid x) \propto f(x\mid\theta)g(\theta)$; Beta is the conjugate prior of the binomial proportion).
- NIST/SEMATECH e-Handbook › 8.2.5. Bayesian models for reliability evaluation › p.2267 and › 8.4.6. Estimating reliability with the Bayesian gamma prior › p.2326 (conjugate update "add the new fails to $a$, the new exposure to $b$"; posterior bounds from posterior quantiles).
- Goodfellow, Bengio & Courville, *Deep Learning* › Machine Learning Basics › Bayesian Statistics › p.154-155 (Bayesian linear regression posterior $\Lambda_m, \mu_m$; a Gaussian prior on the weights = weight decay; MAP estimation).
"""),
code(SETUP_LESSON)]
# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks
Think of the fail rate $p$ of a lot as a dial you cannot see. Before testing, history tells you the dial is usually near 2 % (the **prior**). Then you test 200 units and see 7 fails. For every possible dial setting $p$ you ask "how likely is 7 fails out of 200 if the dial were at $p$?" (the **likelihood**). Multiply the two curves point by point and rescale to area 1: that is the **posterior**, your updated belief.
- Little data -> the posterior stays close to the prior.
- Lots of data -> the likelihood is sharp and dominates; the prior hardly matters.
- The posterior is a full distribution: its mean is an estimate, its quantiles are limits, its spread is your uncertainty.
**Analogy:** a weather forecaster's "70 % chance of rain" mixes climate history (prior) with today's radar (data). A new radar image updates the forecast; it does not throw away the climate.
The simplest way to compute a posterior is a **grid**: evaluate prior x likelihood on many values of $p$ and normalise.
"""),
code(r"""
p = np.linspace(1e-5, 0.12, 4000)
dp = p[1] - p[0]
prior = stats.beta.pdf(p, 4, 196)                  # history: about 2 %, worth about 200 units of evidence
lik = stats.binom.pmf(7, 200, p)                   # 7 fails in 200 units
post_grid = prior * lik
post_grid /= post_grid.sum() * dp                  # normalise to area 1
fig, ax = new_figure("Prior x likelihood = posterior (grid)", "fail rate p", "density")
ax.plot(p, prior, label="prior Beta(4, 196)")
ax.plot(p, lik / (lik.sum() * dp), "--", label="likelihood (scaled to area 1)")
ax.plot(p, post_grid, lw=2.5, label="posterior")
ax.legend()
plt.show()
print("grid posterior mean:", (p * post_grid).sum() * dp)
""")]
# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math, step by step
### 2.1 Bayes' rule for a parameter
For data $D$ and parameter $\theta$ (m03 Bayes' rule, now with a density over $\theta$):
$$p(\theta\mid D) = \frac{p(D\mid\theta)\,p(\theta)}{p(D)},\qquad p(D) = \int p(D\mid\theta)\,p(\theta)\,d\theta .$$
- $p(\theta)$ **prior**; $p(D\mid\theta)$ **likelihood** (the same function as in m04 MLE, read as a function of $\theta$); $p(\theta\mid D)$ **posterior**; $p(D)$ **evidence** or marginal likelihood, a constant in $\theta$ (it matters only for comparing models).
- So $p(\theta\mid D) \propto p(D\mid\theta)\,p(\theta)$: we can work with the unnormalised posterior and normalise at the end. MCMC needs only this unnormalised form.
- Point estimates: posterior mean $E[\theta\mid D]$ (minimises squared error), posterior median, and the **MAP** $\arg\max_\theta [\log p(D\mid\theta) + \log p(\theta)]$ (Goodfellow et al. p.155): the MLE plus a penalty $\log p(\theta)$.
### 2.2 Beta-Binomial: fail rate with few fails
Data: $k$ fails in $n$ independent units, $k \mid p \sim \text{Binomial}(n, p)$, likelihood $\binom nk p^k(1-p)^{n-k}$. Prior $p \sim \text{Beta}(a, b)$, density $\frac{p^{a-1}(1-p)^{b-1}}{B(a,b)}$. Multiply and keep only the factors with $p$:
$$p(p\mid k) \propto p^{k}(1-p)^{n-k}\cdot p^{a-1}(1-p)^{b-1} = p^{(a+k)-1}(1-p)^{(b+n-k)-1}.$$
That is the kernel of another Beta, so
$$p \mid k \sim \text{Beta}(a' , b'),\qquad a' = a + k,\quad b' = b + n - k .$$
**Read it as counting:** $a$ = "prior fails", $b$ = "prior passes", $a+b$ = the **prior strength** in units. The update adds the new fails to $a$ and the new passes to $b$ (the same rule as the NIST gamma-exponential update $a' = a+r$, $b' = b+T$). The posterior mean is a weighted average:
$$E[p\mid k] = \frac{a+k}{a+b+n} = \underbrace{\frac{a+b}{a+b+n}}_{\text{prior weight}}\cdot\frac{a}{a+b} + \underbrace{\frac{n}{a+b+n}}_{\text{data weight}}\cdot\frac{k}{n}.$$
Variance $\operatorname{Var}(p\mid k) = \frac{a'b'}{(a'+b')^2(a'+b'+1)}$. With $k = 0$ the raw rate $k/n = 0$ is useless as an estimate, but the posterior still gives a sensible mean $a/(a+b+n)$ and an upper limit.
### 2.3 Normal-Normal: a mean with known noise
Data $x_1..x_n \sim N(\mu, \sigma^2)$ with $\sigma$ known (e.g. tester repeatability), prior $\mu \sim N(\mu_0, \tau_0^2)$. Log-posterior up to a constant:
$$-\frac{1}{2\sigma^2}\sum_i (x_i-\mu)^2 - \frac{1}{2\tau_0^2}(\mu-\mu_0)^2 = -\frac12\Big(\frac{n}{\sigma^2} + \frac1{\tau_0^2}\Big)\mu^2 + \Big(\frac{n\bar x}{\sigma^2} + \frac{\mu_0}{\tau_0^2}\Big)\mu + \text{const}.$$
A quadratic in $\mu$ is a Gaussian; completing the square:
$$\mu\mid x \sim N(\mu_n, \tau_n^2),\qquad \frac1{\tau_n^2} = \frac1{\tau_0^2} + \frac{n}{\sigma^2},\qquad \mu_n = \tau_n^2\Big(\frac{\mu_0}{\tau_0^2} + \frac{n\bar x}{\sigma^2}\Big).$$
**Precisions add**, and the posterior mean is the precision-weighted average of the prior mean and the sample mean.
### 2.4 Credible intervals vs confidence intervals
- A 95 % **credible interval** $[L, U]$ satisfies $P(L \le \theta \le U \mid D) = 0.95$: a probability statement about the parameter, given *this* data (NIST 8.1.10). Equal-tailed: $L, U$ = the 2.5 % and 97.5 % posterior quantiles. One-sided upper limit: the 95 % quantile.
- A 95 % **confidence interval** is a procedure that covers the fixed true $\theta$ in 95 % of repeated experiments (m04). It says nothing about the probability for *this* interval.
- For Binomial data the exact (Clopper-Pearson) interval is $[\text{Beta}_{0.025}(k, n-k+1),\ \text{Beta}_{0.975}(k+1, n-k)]$; the Jeffreys prior Beta(1/2, 1/2) gives a credible interval with near-nominal frequentist coverage. Part 4 computes both coverages exactly.
- Zero fails in $n$ units, uniform prior Beta(1,1): posterior Beta(1, n+1), so $P(p \le U) = 1-(1-U)^{n+1} = 0.95$ gives $U = 1 - 0.05^{1/(n+1)} \approx 3/(n+1)$: the Bayesian version of the "rule of three".
### 2.5 The posterior predictive
"How many fails $\tilde k$ in the next $m$ units?" Average the Binomial over the posterior:
$$p(\tilde k\mid D) = \int \text{Bin}(\tilde k\mid m, p)\,\text{Beta}(p\mid a', b')\,dp = \binom m{\tilde k}\frac{B(a'+\tilde k,\ b'+m-\tilde k)}{B(a',b')}:$$
the **Beta-Binomial** distribution. It is wider than a Binomial at the point estimate because it includes the uncertainty about $p$. Simulation recipe (works for any model): draw $p^{(s)}$ from the posterior, then $\tilde k^{(s)} \sim \text{Bin}(m, p^{(s)})$.
### 2.6 MCMC: Metropolis-Hastings, the acceptance ratio derived
Goal: draws from a target $\pi(\theta) = p(\theta\mid D) = f(\theta)/Z$ when only $f$ is computable. Build a Markov chain whose **stationary distribution** is $\pi$. A sufficient condition is **detailed balance**: the probability flow from $\theta$ to $\theta'$ equals the flow back,
$$\pi(\theta)\,T(\theta'\mid\theta) = \pi(\theta')\,T(\theta\mid\theta').$$
(Sum both sides over $\theta$: $\sum_\theta \pi(\theta)T(\theta'\mid\theta) = \pi(\theta')$, so $\pi$ is stationary.) MH builds $T$ in two steps: **propose** $\theta' \sim q(\theta'\mid\theta)$, then **accept** with probability $\alpha(\theta\to\theta')$, otherwise stay at $\theta$. For $\theta' \ne \theta$, $T = q\,\alpha$ and detailed balance needs
$$\pi(\theta)\,q(\theta'\mid\theta)\,\alpha(\theta\to\theta') = \pi(\theta')\,q(\theta\mid\theta')\,\alpha(\theta'\to\theta).$$
Choose the largest $\alpha$ that satisfies it: set the larger of the two $\alpha$'s to 1. That gives
$$\boxed{\alpha(\theta\to\theta') = \min\Big(1,\ \frac{f(\theta')\,q(\theta\mid\theta')}{f(\theta)\,q(\theta'\mid\theta)}\Big)}$$
($Z$ cancels: that is why MCMC needs no normalising constant.) For a **symmetric random walk** $\theta' = \theta + s\,\varepsilon$, $\varepsilon \sim N(0,1)$, $q$ cancels too (the **Metropolis** algorithm): $\alpha = \min(1, f(\theta')/f(\theta))$. Always compute it in logs: $\log u < \log f(\theta') - \log f(\theta)$ with $u \sim U(0,1)$. A proposal outside the support (e.g. $p < 0$) has $f = 0$ and is always rejected; the chain then **repeats** the current value (repeats are part of the sample, do not drop them).
**Tuning and diagnostics**
- **Proposal scale $s$:** too small -> almost every move accepted but tiny steps (a slow random walk, high autocorrelation); too large -> most proposals land in the tails and are rejected (the chain sticks). For a 1-D Gaussian-like target the optimum is about $s \approx 2.4\,\text{sd}$, acceptance about 0.44; in high dimension about 0.23.
- **Burn-in:** drop the first draws while the chain travels from the starting point to the high-density region.
- **Thinning:** keeping every $t$-th draw reduces storage but never increases information; with enough memory, keep all draws.
- **Trace plot:** draws vs iteration; a good chain looks like a "hairy caterpillar" with no trend.
- **$\hat R$ (Gelman-Rubin):** run $M$ chains of length $N$ from dispersed starts. $W$ = mean within-chain variance, $B = N\cdot\operatorname{Var}(\text{chain means})$, $\widehat{\operatorname{Var}} = \frac{N-1}{N}W + \frac1N B$, $\hat R = \sqrt{\widehat{\operatorname{Var}}/W}$. Converged chains have $\hat R \approx 1$; use $\hat R < 1.01$ (split each chain in two halves to also catch trends).
- **ESS:** correlated draws carry less information. With lag-$t$ autocorrelation $\rho_t$, $\text{ESS} = \frac{N}{1 + 2\sum_{t\ge1}\rho_t}$ (sum truncated when consecutive pairs $\rho_{2m}+\rho_{2m+1}$ turn negative: Geyer's initial positive sequence). The Monte Carlo error of a posterior mean is $\text{sd}/\sqrt{\text{ESS}}$. For an AR(1) chain with coefficient $\phi$: $\text{ESS} = N\frac{1-\phi}{1+\phi}$.
### 2.7 Gibbs sampling
For $\theta = (\theta_1, \theta_2)$, if each **full conditional** $p(\theta_1\mid\theta_2, D)$ and $p(\theta_2\mid\theta_1, D)$ can be sampled directly, alternate between them. Each update is an MH step with acceptance ratio exactly 1 (the proposal is the conditional itself). Example: $x_i \sim N(\mu, \sigma^2)$, priors $\mu \sim N(m_0, s_0^2)$, $\sigma^2 \sim \text{InvGamma}(a_0, b_0)$:
$$\mu \mid \sigma^2, x \sim N\Big(\frac{m_0/s_0^2 + \sum x_i/\sigma^2}{1/s_0^2 + n/\sigma^2},\ \frac1{1/s_0^2 + n/\sigma^2}\Big),\qquad \sigma^2\mid\mu, x \sim \text{InvGamma}\Big(a_0 + \frac n2,\ b_0 + \frac12\sum (x_i-\mu)^2\Big).$$
(The first is 2.3 with $\sigma$ fixed; the second: the likelihood $(\sigma^2)^{-n/2}e^{-S/(2\sigma^2)}$ times the prior $(\sigma^2)^{-a_0-1}e^{-b_0/\sigma^2}$ is again an inverse-gamma kernel.)
### 2.8 Bayesian linear regression and ridge (m08)
$y = Xw + \varepsilon$, $\varepsilon \sim N(0, \sigma^2 I)$, prior $w \sim N(0, \tau^2 I)$. Log-posterior:
$$\log p(w\mid y) = -\frac{1}{2\sigma^2}\|y - Xw\|^2 - \frac{1}{2\tau^2}\|w\|^2 + \text{const}.$$
Multiply by $-2\sigma^2$: maximising it = minimising $\|y-Xw\|^2 + \frac{\sigma^2}{\tau^2}\|w\|^2$, i.e. **ridge with $\lambda = \sigma^2/\tau^2$**. The posterior is Gaussian (Goodfellow et al. p.154, with $\mu_0 = 0$):
$$w\mid y \sim N(\mu_m, \Sigma_m),\qquad \Sigma_m = \Big(\frac{X^\top X}{\sigma^2} + \frac{I}{\tau^2}\Big)^{-1},\qquad \mu_m = \frac{\Sigma_m X^\top y}{\sigma^2} = (X^\top X + \lambda I)^{-1}X^\top y .$$
Ridge gives only $\mu_m$; the Bayesian view adds $\Sigma_m$, hence a predictive variance $\sigma^2 + x_*^\top \Sigma_m x_*$ for a new die. sklearn's `BayesianRidge` also **estimates** $\sigma^2$ and $\tau^2$ by maximising the evidence $p(y)$ (empirical Bayes); in its notation $\alpha = 1/\sigma^2$, $\lambda = 1/\tau^2$.
### 2.9 Hierarchical models and partial pooling
Lots $i = 1..L$ with $k_i$ fails in $n_i$ units. Three choices:
- **No pooling:** $\hat p_i = k_i/n_i$. Small lots give wild estimates (0 % or 6 %).
- **Complete pooling:** one rate $\sum k_i / \sum n_i$ for all lots. Hides real lot differences.
- **Partial pooling:** $p_i \sim \text{Beta}(\mu\kappa, (1-\mu)\kappa)$, $k_i\mid p_i \sim \text{Bin}(n_i, p_i)$. The population mean $\mu$ and concentration $\kappa$ (prior strength in units) are learned from all lots. Integrating out $p_i$ gives the marginal $k_i \sim \text{BetaBinomial}(n_i, \mu\kappa, (1-\mu)\kappa)$, so the likelihood of $(\mu, \kappa)$ is $\prod_i \text{BetaBin}(k_i\mid n_i, \mu\kappa, (1-\mu)\kappa)$. Given $(\mu,\kappa)$ each lot's posterior is Beta$(\mu\kappa + k_i, (1-\mu)\kappa + n_i - k_i)$ with mean
$$E[p_i\mid\cdot] = w_i\,\frac{k_i}{n_i} + (1-w_i)\,\mu,\qquad w_i = \frac{n_i}{n_i + \kappa}.$$
**Shrinkage:** a lot of 60 units ($w \approx 60/(60+300) = 0.17$) is pulled strongly toward the population mean; a lot of 3000 units ($w \approx 0.9$) keeps its own rate. **Empirical Bayes** plugs in the $(\hat\mu, \hat\kappa)$ that maximise the marginal likelihood; **full Bayes** puts priors on $(\mu,\kappa)$ and samples them by MCMC, which also propagates their uncertainty.
""")]
# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy only)
### 3.1 Conjugate update matched to the grid
"""),
code(r"""
def beta_binomial_update(a, b, k, n):
    return a + k, b + n - k
a1, b1 = beta_binomial_update(4, 196, 7, 200)
check("grid posterior mean = (a+k)/(a+b+n)", (p * post_grid).sum() * dp, a1 / (a1 + b1), tol=1e-6)
cdf_grid = np.cumsum(post_grid) * dp
q95_grid = p[np.searchsorted(cdf_grid, 0.95)]
check("grid 95 % quantile = Beta(a', b') 95 % quantile", q95_grid, stats.beta.ppf(0.95, a1, b1), tol=1e-4)
w_prior = (4 + 196) / (4 + 196 + 200)
check("posterior mean = weighted average of prior mean and k/n", w_prior * 4 / 200 + (1 - w_prior) * 7 / 200, a1 / (a1 + b1), tol=1e-12)
print(f"posterior Beta({a1}, {b1}); mean {a1 / (a1 + b1):.4f}; 95 % upper limit {stats.beta.ppf(0.95, a1, b1):.4f}")
"""),
md(r"""
### 3.2 Normal-Normal matched to the grid
A reference offset measured 8 times with tester noise $\sigma = 0.5$ mV; prior from the previous lot $\mu \sim N(1.0, 0.3^2)$.
"""),
code(r"""
rng = np.random.default_rng(0)
sigma, mu0, tau0 = 0.5, 1.0, 0.3
xs = rng.normal(1.6, sigma, 8)
def normal_normal(xbar, n, sigma, mu0, tau0):
    prec = 1 / tau0 ** 2 + n / sigma ** 2
    return (mu0 / tau0 ** 2 + n * xbar / sigma ** 2) / prec, np.sqrt(1 / prec)
mu_n, tau_n = normal_normal(xs.mean(), len(xs), sigma, mu0, tau0)
g = np.linspace(-1, 4, 20001)
lp = stats.norm.logpdf(g, mu0, tau0) + stats.norm.logpdf(xs[:, None], g, sigma).sum(0)
pg = np.exp(lp - lp.max())
pg /= pg.sum()
check("Normal-Normal posterior mean = grid", (g * pg).sum(), mu_n, tol=1e-6)
check("Normal-Normal posterior sd = grid", np.sqrt(((g - mu_n) ** 2 * pg).sum()), tau_n, tol=1e-6)
print(f"xbar = {xs.mean():.3f}, prior mean {mu0}, posterior N({mu_n:.3f}, {tau_n:.3f}^2)")
"""),
md(r"""
### 3.3 Metropolis-Hastings from scratch, checked against the Beta posterior
Target: the unnormalised log posterior of 3.1, $\log f(p) = (a'-1)\log p + (b'-1)\log(1-p)$ for $0<p<1$, $-\infty$ otherwise. Random-walk proposal $p' = p + s\varepsilon$.
"""),
code(r"""
def log_f(pp, a=a1, b=b1):
    if pp <= 0 or pp >= 1:
        return -np.inf
    return (a - 1) * np.log(pp) + (b - 1) * np.log(1 - pp)
def metropolis(logf, x0, scale, n_steps, seed=0):
    rng_ = np.random.default_rng(seed)
    x, lx = float(x0), logf(x0)
    chain = np.empty(n_steps)
    n_acc = 0
    for t in range(n_steps):
        prop = x + scale * rng_.normal()
        lprop = logf(prop)
        if np.log(rng_.random()) < lprop - lx:     # accept with prob min(1, f(prop)/f(x))
            x, lx = prop, lprop
            n_acc += 1
        chain[t] = x                               # a rejection repeats the current value
    return chain, n_acc / n_steps
post_sd = stats.beta.std(a1, b1)
chain, acc = metropolis(log_f, 0.10, 2.4 * post_sd, 40000, seed=1)
burn = 2000
draws = chain[burn:]
print(f"acceptance rate {acc:.3f}")
check("MH posterior mean = Beta mean", draws.mean(), stats.beta.mean(a1, b1), tol=1e-3)
check("MH posterior sd = Beta sd", draws.std(), post_sd, tol=1e-3)
check("MH 95 % quantile = Beta 95 % quantile", np.quantile(draws, 0.95), stats.beta.ppf(0.95, a1, b1), tol=2e-3)
fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
axes[0].plot(chain[:3000], lw=0.6)
axes[0].axvspan(0, burn, color="grey", alpha=0.2, label="burn-in")
axes[0].set(title="Trace plot (first 3000 steps, start at p = 0.10)", xlabel="iteration", ylabel="p")
axes[0].legend()
axes[1].hist(draws, bins=80, density=True, alpha=0.6, label="MH draws")
axes[1].plot(p, stats.beta.pdf(p, a1, b1), lw=2, label="exact Beta(a', b')")
axes[1].set(xlim=(0, 0.06), title="MH histogram vs closed form", xlabel="p")
axes[1].legend()
plt.tight_layout()
plt.show()
"""),
md(r"""
### 3.4 $\hat R$ and the effective sample size from scratch
"""),
code(r"""
def rhat(chains):
    chains = np.asarray(chains, dtype=float)
    M, N = chains.shape
    W = chains.var(axis=1, ddof=1).mean()
    B = N * chains.mean(axis=1).var(ddof=1)
    var_hat = (N - 1) / N * W + B / N
    return float(np.sqrt(var_hat / W))
def split_rhat(chains):
    chains = np.asarray(chains, dtype=float)
    h = chains.shape[1] // 2
    return rhat(np.vstack([chains[:, :h], chains[:, h:2 * h]]))
def autocorr(x):
    x = np.asarray(x, dtype=float) - np.mean(x)
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    return ac / ac[0]
def ess(x):
    rho = autocorr(x)
    s, t = 0.0, 1
    while t + 1 < len(rho):
        pair = rho[t] + rho[t + 1]
        if pair < 0:
            break
        s += pair
        t += 2
    return len(x) / (1 + 2 * s)
# check ESS on an AR(1) process with known answer N (1 - phi) / (1 + phi)
phi, N = 0.9, 200000
r_ = np.random.default_rng(5)
e_ = r_.normal(size=N)
ar = np.empty(N)
ar[0] = e_[0]
for t in range(1, N):
    ar[t] = phi * ar[t - 1] + e_[t]
check("ESS of AR(1) within 5 % of N(1-phi)/(1+phi)", ess(ar) / (N * (1 - phi) / (1 + phi)), 1.0, tol=0.05)
starts = [0.001, 0.03, 0.08, 0.15]
chains4 = np.array([metropolis(log_f, s0, 2.4 * post_sd, 6000, seed=10 + i)[0] for i, s0 in enumerate(starts)])
print("R-hat with burn-in kept (first 200 steps):", round(split_rhat(chains4[:, :200]), 3))
print("split R-hat after dropping 1000 burn-in:", round(split_rhat(chains4[:, 1000:]), 4))
print("ESS of one chain (5000 draws):", round(ess(chains4[0, 1000:])), "-> MC error of the mean",
      f"{post_sd / np.sqrt(ess(chains4[0, 1000:])):.5f}")
check("converged chains have split R-hat < 1.01", bool(split_rhat(chains4[:, 1000:]) < 1.01), True)
"""),
md(r"""
### 3.5 Proposal scale: acceptance vs efficiency
"""),
code(r"""
rows = []
for mult in [0.05, 0.3, 1.0, 2.4, 6.0, 20.0]:
    ch, ac = metropolis(log_f, stats.beta.mean(a1, b1), mult * post_sd, 20000, seed=3)
    rows.append({"scale / posterior sd": mult, "acceptance": ac, "ESS per 1000 draws": ess(ch) / 20})
display(pd.DataFrame(rows).round(3))
"""),
md(r"""
Too small a step accepts nearly everything but moves by tiny amounts (low ESS); too big rejects almost everything (low ESS). The ESS peaks near $s \approx 2.4\,\text{sd}$ with acceptance around 0.4-0.45.
### 3.6 Gibbs sampler, checked against a 2-D grid posterior
Ten repeated measurements of a leakage reading; unknown mean **and** noise variance.
"""),
code(r"""
xg = np.random.default_rng(7).normal(5.0, 0.8, 10)
m0, s0, a0, b0 = 4.0, 2.0, 2.0, 1.0
def gibbs(x, n_iter, seed=0):
    rng_ = np.random.default_rng(seed)
    n, sx = len(x), x.sum()
    mu, s2 = x.mean(), x.var()
    out = np.empty((n_iter, 2))
    for t in range(n_iter):
        prec = 1 / s0 ** 2 + n / s2
        mu = rng_.normal((m0 / s0 ** 2 + sx / s2) / prec, np.sqrt(1 / prec))
        s2 = 1 / rng_.gamma(a0 + n / 2, 1 / (b0 + 0.5 * ((x - mu) ** 2).sum()))   # InvGamma via 1/Gamma
        out[t] = mu, s2
    return out
gs = gibbs(xg, 30000, seed=1)[1000:]
M_, S_ = np.meshgrid(np.linspace(2, 8, 600), np.linspace(0.02, 6, 600), indexing="ij")
lpg = (stats.norm.logpdf(M_, m0, s0) + stats.invgamma.logpdf(S_, a0, scale=b0)
       + stats.norm.logpdf(xg[:, None, None], M_, np.sqrt(S_)).sum(0))
wg = np.exp(lpg - lpg.max())
wg /= wg.sum()
check("Gibbs E[mu] = grid", gs[:, 0].mean(), (M_ * wg).sum(), tol=5e-3)
check("Gibbs E[sigma^2] = grid", gs[:, 1].mean(), (S_ * wg).sum(), tol=1e-2)
print("Gibbs posterior means (mu, sigma^2):", gs.mean(0).round(4), " grid:", round((M_ * wg).sum(), 4), round((S_ * wg).sum(), 4))
""")]
# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. Statistics behind it
### 4.1 Exact coverage: Clopper-Pearson vs Jeffreys credible interval
For a fixed true $p$ and $n$, every $k = 0..n$ has a known Binomial probability, so the coverage of an interval rule can be computed **exactly**: $\sum_k \text{Bin}(k\mid n,p)\,\mathbb 1[p \in I(k)]$.
"""),
code(r"""
def cp_interval(k, n, conf=0.95):
    al = 1 - conf
    lo = stats.beta.ppf(al / 2, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(1 - al / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi
def jeffreys_interval(k, n, conf=0.95):
    al = 1 - conf
    return stats.beta.ppf(al / 2, k + 0.5, n - k + 0.5), stats.beta.ppf(1 - al / 2, k + 0.5, n - k + 0.5)
def coverage(rule, ptrue, n):
    ks = np.arange(n + 1)
    pm = stats.binom.pmf(ks, n, ptrue)
    inside = np.array([lo <= ptrue <= hi for lo, hi in (rule(k, n) for k in ks)])
    return float((pm * inside).sum())
rows = []
for n_ in [50, 200, 1000]:
    for pt in [0.005, 0.02, 0.05]:
        rows.append({"n": n_, "true p": pt, "Clopper-Pearson": coverage(cp_interval, pt, n_),
                     "Jeffreys credible": coverage(jeffreys_interval, pt, n_)})
display(pd.DataFrame(rows).round(3))
"""),
md(r"""
Clopper-Pearson never covers less than 95 % (it is conservative, often 97-99 %); the Jeffreys credible interval is shorter and its coverage scatters around 95 % (it can dip below, e.g. 0.885 at n = 50, p = 5 %, because the Binomial is discrete). Both are fine; they answer different questions. For **zero-fail** lots the upper limits nearly coincide:
"""),
code(r"""
rows = []
for n_ in [30, 60, 200, 1000]:
    rows.append({"n (0 fails)": n_, "rule of 3: 3/n": 3 / n_, "Clopper-Pearson 95 % one-sided": 1 - 0.05 ** (1 / n_),
                 "Bayes uniform prior 95 %": stats.beta.ppf(0.95, 1, n_ + 1),
                 "Bayes prior Beta(1, 49) (history ~2 %)": stats.beta.ppf(0.95, 1, 49 + n_)})
display(pd.DataFrame(rows).round(4))
check("uniform-prior zero-fail limit = 1 - 0.05^(1/(n+1))", stats.beta.ppf(0.95, 1, 61), 1 - 0.05 ** (1 / 61), tol=1e-10)
"""),
md(r"""
### 4.2 Prior sensitivity
A prior is an assumption: always show how much it moves the answer. Same data (2 fails in 80 units), different priors with the same mean 2 % but different strength $a + b$:
"""),
code(r"""
rows = []
for strength in [2, 20, 100, 500, 2000]:
    a_, b_ = 0.02 * strength, 0.98 * strength
    rows.append({"prior strength a+b (units)": strength, "posterior mean": (a_ + 2) / (strength + 80),
                 "95 % upper": stats.beta.ppf(0.95, a_ + 2, b_ + 78), "data weight n/(a+b+n)": 80 / (strength + 80)})
display(pd.DataFrame(rows).round(4))
"""),
md(r"""
If the prior strength is much larger than the lot, the data hardly matter: justify such a prior with real history (similar product, same process, same test program), or estimate it from the lots themselves (Part 8, empirical / hierarchical Bayes).
""")]
# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data: what Bayesian fail-rate models need
| Topic | What to do | Why |
|---|---|---|
| Counts and exposure | one row per lot (or wafer, tester, site): units tested $n$ and fails $k$ for **one** bin or test | the Binomial likelihood needs both; a rate without $n$ loses the uncertainty |
| Independence | units within a lot should fail independently; clustered fails (one bad wafer) violate it | use wafer as the group level, or an over-dispersed model (the hierarchical Beta is one) |
| Retests | count first-pass results only, or model retest separately | a retested fail that passes changes the meaning of $k$ |
| Prior from history | fit $\mu, \kappa$ on comparable past lots (same product, program revision, site) | an honest prior is an estimate, not a wish |
| Weak prior | when in doubt use Jeffreys Beta(1/2, 1/2) or uniform Beta(1, 1) | lets the data speak; still gives limits at $k = 0$ |
| Continuous parameters | Normal-Normal needs the measurement noise $\sigma$ (a gauge R&R study) | otherwise put a prior on $\sigma$ too (Gibbs, 3.6) |
| MCMC inputs | parameters on an unconstrained scale (logit $p$, log $\kappa$) | random-walk proposals then never leave the support; remember the Jacobian of the transform |
""")]
# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library versions
### 6.1 `scipy.stats` for conjugate models
`stats.beta(a, b)` (`.mean()`, `.ppf(q)`, `.interval(0.95)`), `stats.betabinom(m, a, b)` (posterior predictive), `stats.norm`, `stats.invgamma(a, scale=b)`. No fitting is needed: the posterior parameters are the formulas of Part 2.
"""),
code(r"""
m_next = 500
pred = stats.betabinom(m_next, a1, b1)
sims = np.random.default_rng(2).binomial(m_next, np.random.default_rng(3).beta(a1, b1, 200000))
check("posterior predictive mean (simulation) = betabinom mean", sims.mean(), pred.mean(), tol=0.05)
check("P(no fail in next 500) simulation = betabinom pmf(0)", (sims == 0).mean(), pred.pmf(0), tol=2e-3)
print(f"next {m_next} units: expected fails {pred.mean():.2f}, 95 % predictive upper {pred.ppf(0.95):.0f}; "
      f"plug-in Binomial upper {stats.binom.ppf(0.95, m_next, a1 / (a1 + b1)):.0f} (too narrow)")
"""),
md(r"""
### 6.2 `sklearn.linear_model.BayesianRidge` (sklearn 1.9)
| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `max_iter` | iterations of the evidence maximisation for $\alpha, \lambda$ | `300` (default) | converges in a few dozen for well-scaled data |
| `tol` | stop when the weights change less than this | `1e-3` (default) | fine for prediction; lower it to match by hand |
| `alpha_1`, `alpha_2` | Gamma hyperprior (shape, rate) on the noise precision $\alpha = 1/\sigma^2$ | `1e-6` (default) | nearly flat: let the data decide the noise |
| `lambda_1`, `lambda_2` | Gamma hyperprior on the weight precision $\lambda = 1/\tau^2$ | `1e-6` (default) | nearly flat |
| `alpha_init`, `lambda_init` | starting values | `None` | defaults are $1/\operatorname{Var}(y)$ and 1 |
| `compute_score` | store the log evidence each iteration | `True` when you want to see convergence | |
| `fit_intercept` | centre X and y and fit an unpenalised intercept | `True` | the prior should shrink slopes, not the offset |
| `copy_X` | work on a copy | `True` | |
Fitted: `coef_` ($\mu_m$), `sigma_` ($\Sigma_m$), `alpha_` (noise precision), `lambda_` (weight precision), `scores_`. `predict(X, return_std=True)` gives the predictive sd $\sqrt{1/\alpha + x^\top\Sigma_m x}$.
Below: resistance vs 6 standardised process readings; our closed forms of 2.8 with sklearn's $\alpha, \lambda$ must reproduce its output, and `Ridge(alpha=\lambda/\alpha)` must give the same weights.
"""),
code(r"""
rr = np.random.default_rng(11)
Xb = rr.normal(size=(60, 6))
w_true = np.array([1.5, -0.8, 0.0, 0.4, 0.0, 0.0])
yb = 3.0 + Xb @ w_true + rr.normal(0, 1.0, 60)
br = BayesianRidge(tol=1e-10, max_iter=1000).fit(Xb, yb)
Xc, yc = Xb - Xb.mean(0), yb - yb.mean()
lam_ratio = br.lambda_ / br.alpha_                        # = sigma^2 / tau^2
mu_m = np.linalg.solve(Xc.T @ Xc + lam_ratio * np.eye(6), Xc.T @ yc)
Sig_m = np.linalg.inv(br.alpha_ * Xc.T @ Xc + br.lambda_ * np.eye(6))
check_array("posterior mean (2.8) = BayesianRidge.coef_", mu_m, br.coef_, tol=1e-8)
check_array("posterior covariance (2.8) = BayesianRidge.sigma_", Sig_m, br.sigma_, tol=1e-8)
check_array("ridge with lambda = sigma^2/tau^2 gives the same weights", Ridge(alpha=lam_ratio).fit(Xb, yb).coef_, br.coef_, tol=1e-8)
Xn = rr.normal(size=(5, 6))
_, sd_sk = br.predict(Xn, return_std=True)
Xnc = Xn - Xb.mean(0)
sd_ours = np.sqrt(1 / br.alpha_ + np.einsum("ij,jk,ik->i", Xnc, Sig_m, Xnc))
check_array("predictive sd = sqrt(1/alpha + x' Sigma x)", sd_ours, sd_sk, tol=1e-8)
print(f"estimated noise sd {1 / np.sqrt(br.alpha_):.3f} (true 1.0); weight prior sd {1 / np.sqrt(br.lambda_):.3f}; "
      f"equivalent ridge lambda {lam_ratio:.3f}")
print("coef:", br.coef_.round(3), " +- 1 sd:", np.sqrt(np.diag(br.sigma_)).round(3))
""")]
# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes, each with a check you can run
| Failure | Symptom | Check |
|---|---|---|
| Proposal scale wrong | acceptance > 0.9 or < 0.1, low ESS, trace looks like a slow drift or flat steps | acceptance rate and ESS table (3.5); aim at 0.2-0.5 |
| Not converged / burn-in kept | trend at the start of the trace, chains from different starts disagree | split $\hat R$ < 1.01 on 4 chains from dispersed starts (3.4) |
| Too few effective draws | posterior quantiles change between runs | ESS > 400 for the quantity you report; MC error $\text{sd}/\sqrt{\text{ESS}}$ |
| Multimodal posterior | one chain stays in one mode; chains disagree; $\hat R \gg 1$ | several dispersed starts (7.1); a better parameterisation or tempering |
| Prior dominates | the result does not move when the data change | prior sensitivity table (4.2); compare the prior strength $a+b$ with $n$ |
| Improper / wrong-support prior | MCMC drifts to infinity; NaN log densities | every parameter has a proper prior; sample on log / logit scales with the Jacobian |
| Thinning instead of running longer | fewer draws, same autocorrelation | ESS per kept draw; thin only to save memory |
### 7.1 A bimodal target: one chain lies, $\hat R$ tells
"""),
code(r"""
def log_bimodal(x):
    return np.logaddexp(stats.norm.logpdf(x, -3, 0.5), stats.norm.logpdf(x, 3, 0.5))
ch_b = np.array([metropolis(log_bimodal, s0, 0.8, 4000, seed=20 + i)[0] for i, s0 in enumerate([-4, -2, 2, 4])])
print("chain means:", ch_b[:, 500:].mean(1).round(2), " (true mean 0)")
print("split R-hat:", round(split_rhat(ch_b[:, 500:]), 2), " -> not converged: the chains never cross between the modes")
check("R-hat detects the stuck chains", bool(split_rhat(ch_b[:, 500:]) > 1.1), True)
""")]
# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to test data: per-lot fail rates with partial pooling
15 lots of one product, 40 to 4000 units each, FT fails of one bin (`lot_fail_counts(seed=0)`). True lot rates were drawn from Beta($\mu\kappa, (1-\mu)\kappa$) with $\mu = 2\,\%$, $\kappa = 300$ (unknown to the analyst).
### 8.1 Empirical Bayes: maximise the Beta-Binomial marginal likelihood
"""),
code(r"""
df = lot_fail_counts(seed=0)
n_i, k_i = df["n"].to_numpy(), df["fails"].to_numpy()
def neg_marg(theta, k=k_i, n=n_i):
    mu, kap = special.expit(theta[0]), np.exp(theta[1])
    return -stats.betabinom.logpmf(k, n, mu * kap, (1 - mu) * kap).sum()
res = optimize.minimize(neg_marg, x0=[special.logit(k_i.sum() / n_i.sum()), np.log(100)], method="Nelder-Mead",
                        options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 4000})
mu_eb, kap_eb = special.expit(res.x[0]), np.exp(res.x[1])
w_i = n_i / (n_i + kap_eb)
df["pooled_EB"] = (mu_eb * kap_eb + k_i) / (kap_eb + n_i)
check_array("EB posterior mean = w * k/n + (1-w) * mu", df["pooled_EB"], w_i * k_i / n_i + (1 - w_i) * mu_eb, tol=1e-12)
print(f"empirical Bayes: mu = {mu_eb:.4f}, kappa = {kap_eb:.0f}  (true 0.02, 300)")
"""),
md(r"""
### 8.2 Full Bayes by MCMC on $(\operatorname{logit}\mu, \log\kappa)$
Priors: $\mu \sim \text{Beta}(1, 1)$, $\log\kappa \sim N(5, 2^2)$. On the transformed scale $u = \operatorname{logit}\mu$ the uniform prior becomes $p(u) = \mu(1-\mu)$ (the Jacobian $d\mu/du$). A 2-D random-walk Metropolis sampler, checked against a 2-D grid of the same posterior.
"""),
code(r"""
def log_post_hyper(th):
    u, v = th
    mu, kap = special.expit(u), np.exp(v)
    return (stats.betabinom.logpmf(k_i, n_i, mu * kap, (1 - mu) * kap).sum()
            + np.log(mu) + np.log1p(-mu) + stats.norm.logpdf(v, 5, 2))
def metropolis_nd(logf, x0, scales, n_steps, seed=0):
    rng_ = np.random.default_rng(seed)
    x = np.array(x0, dtype=float)
    lx = logf(x)
    out = np.empty((n_steps, len(x)))
    acc = 0
    for t in range(n_steps):
        prop = x + scales * rng_.normal(size=len(x))
        lp_ = logf(prop)
        if np.log(rng_.random()) < lp_ - lx:
            x, lx = prop, lp_
            acc += 1
        out[t] = x
    return out, acc / n_steps
hc = [metropolis_nd(log_post_hyper, [special.logit(0.02) + d, 5 + 2 * d], np.array([0.15, 0.8]), 6000, seed=30 + i)
      for i, d in enumerate([-1, -0.3, 0.3, 1])]
H = np.array([h[0][1000:] for h in hc])
print("acceptance:", [round(h[1], 2) for h in hc], " split R-hat (logit mu, log kappa):",
      round(split_rhat(H[:, :, 0]), 3), round(split_rhat(H[:, :, 1]), 3))
U_, V_ = np.meshgrid(np.linspace(-5, -2.8, 220), np.linspace(-1, 13, 220), indexing="ij")
LG = np.array([[log_post_hyper((u, v)) for v in V_[0]] for u in U_[:, 0]])
WG = np.exp(LG - LG.max())
WG /= WG.sum()
allh = H.reshape(-1, 2)
check("MCMC E[logit mu] = grid", allh[:, 0].mean(), (U_ * WG).sum(), tol=0.02)
check("MCMC E[log kappa] = grid", allh[:, 1].mean(), (V_ * WG).sum(), tol=0.15)
mu_s, kap_s = special.expit(allh[:, 0]), np.exp(allh[:, 1])
df["pooled_FB"] = ((mu_s[:, None] * kap_s[:, None] + k_i) / (kap_s[:, None] + n_i)).mean(0)
fb_up = [np.quantile(np.random.default_rng(4).beta(mu_s * kap_s + k, (1 - mu_s) * kap_s + n - k), 0.95) for k, n in zip(k_i, n_i)]
df["FB_upper95"] = fb_up
df["CP_upper95"] = [stats.beta.ppf(0.95, k + 1, n - k) for k, n in zip(k_i, n_i)]
display(df.round(4))
"""),
md(r"""
### 8.3 Did pooling help? (truth is known here)
"""),
code(r"""
err = {c: np.sqrt(((df[c] - df["true_rate"]) ** 2).mean()) for c in ["raw_rate", "pooled_EB", "pooled_FB"]}
err["complete pooling"] = np.sqrt(((k_i.sum() / n_i.sum() - df["true_rate"]) ** 2).mean())
print("RMSE vs true lot rate:", {k_: round(v, 5) for k_, v in err.items()})
rm_raw, rm_eb = [], []
for s in range(1, 31):
    d_ = lot_fail_counts(seed=s)
    kk, nn = d_["fails"].to_numpy(), d_["n"].to_numpy()
    r_ = optimize.minimize(neg_marg, x0=[special.logit(kk.sum() / nn.sum()), np.log(100)], args=(kk, nn), method="Nelder-Mead")
    mu_, ka_ = special.expit(r_.x[0]), np.exp(r_.x[1])
    rm_raw.append(np.sqrt(((kk / nn - d_["true_rate"]) ** 2).mean()))
    rm_eb.append(np.sqrt((((mu_ * ka_ + kk) / (ka_ + nn) - d_["true_rate"]) ** 2).mean()))
print(f"30 repeated plants: mean RMSE raw {np.mean(rm_raw):.5f}, EB pooled {np.mean(rm_eb):.5f}; pooled better in "
      f"{np.mean(np.array(rm_eb) < np.array(rm_raw)):.0%} of them")
check("partial pooling reduces the average RMSE", bool(np.mean(rm_eb) < np.mean(rm_raw)), True)
fig, ax = new_figure("Shrinkage: raw lot rate -> pooled estimate", "lot size n (log scale)", "fail rate")
ax.scatter(df["n"], df["raw_rate"], label="raw k/n", color="C3")
ax.scatter(df["n"], df["pooled_FB"], label="partial pooling (full Bayes)", color="C0")
for _, r in df.iterrows():
    ax.plot([r.n, r.n], [r.raw_rate, r.pooled_FB], color="grey", lw=0.8)
ax.scatter(df["n"], df["true_rate"], marker="x", color="k", label="true rate")
ax.axhline(mu_s.mean(), ls="--", color="C2", label=r"population mean $\mu$")
ax.set_xscale("log")
ax.legend(fontsize=8)
plt.show()
"""),
md(r"""
**Reading the result.**
- Small lots (left) are pulled hard toward the population mean; big lots barely move. The 61-unit lot with 4 fails (6.6 % raw) is estimated near 3.3 %, much closer to its true 1.4 %.
- Over 30 repeated simulations the pooled estimates have a lower RMSE than the raw rates in most of them (but not every single one: shrinkage trades a little bias for much less variance).
- The full-Bayes 95 % upper limits are much tighter than Clopper-Pearson for small lots because they borrow strength from the other lots.
**What this result does and does not support.** It supports "for lots of one product, program and bin, whose true rates scatter around a common mean, partial pooling gives better per-lot estimates and narrower honest limits than k/n". It does **not** support: pooling across products or program revisions (different populations; pooling would hide a real excursion); using the pooled estimate to *release* a truly excursion lot (a real outlier lot is pulled toward the mean: always also flag lots whose raw rate is far outside their posterior predictive); or ignoring wafer-level clustering of fails (over-dispersion within a lot widens the true uncertainty).
### Summary
- Posterior $\propto$ likelihood x prior. Beta-Binomial: $\text{Beta}(a+k, b+n-k)$; Normal-Normal: precisions add.
- Credible interval = probability statement about the parameter; confidence interval = long-run coverage of a procedure. Zero fails: $U = 1 - 0.05^{1/(n+1)}$ with a uniform prior.
- MH: accept with $\min(1, f(\theta')q(\theta\mid\theta')/(f(\theta)q(\theta'\mid\theta)))$; tune the scale, drop burn-in, check trace, split $\hat R < 1.01$, ESS.
- Gibbs = alternate exact conditional draws. Bayesian linear regression's posterior mean = ridge with $\lambda = \sigma^2/\tau^2$.
- Hierarchical models shrink small groups toward the population: $E[p_i] = w_i k_i/n_i + (1-w_i)\mu$, $w_i = n_i/(n_i+\kappa)$.
Now open `assignment.ipynb`.
""")]
# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = r"""
import numpy as np
import pandas as pd
from scipy import stats, optimize, special
from sklearn.linear_model import Ridge
from dslearn.data import lot_fail_counts
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m26_bayesian_mcmc")
df = lot_fail_counts(seed=3)
n_i, k_i = df["n"].to_numpy(), df["fails"].to_numpy()
display(df[["lot", "n", "fails"]])
"""
TASKS = [
    (r"""**Task 1 (conjugate update).** Prior from history: Beta(2, 98) (mean 2 %, worth 100 units). Lot `L01` has `n_i[0]` units and `k_i[0]` fails. Store the posterior parameters `a_post`, `b_post`.""",
     "a_post = None  # YOUR CODE HERE\nb_post = None",
     "a_post = 2 + k_i[0]\nb_post = 98 + n_i[0] - k_i[0]",
     r"""check("T1 a_post", a_post, 2 + k_i[0])
check("T1 b_post", b_post, 98 + n_i[0] - k_i[0])"""),
    (r"""**Task 2 (posterior summaries).** Store `post_mean` and the equal-tailed 95 % credible interval `ci_lo`, `ci_hi` of that posterior.""",
     "post_mean = None  # YOUR CODE HERE\nci_lo = None\nci_hi = None",
     "post_mean = a_post / (a_post + b_post)\nci_lo, ci_hi = stats.beta.ppf([0.025, 0.975], a_post, b_post)",
     r"""_a, _b = 2 + k_i[0], 98 + n_i[0] - k_i[0]
check("T2 post_mean", post_mean, _a / (_a + _b), tol=1e-10)
check("T2 ci_lo", ci_lo, stats.beta.ppf(0.025, _a, _b), tol=1e-8)
check("T2 ci_hi", ci_hi, stats.beta.ppf(0.975, _a, _b), tol=1e-8)"""),
    (r"""**Task 3 (zero-fail limit).** Write `zero_fail_upper(n, conf)`: the one-sided Bayesian upper limit for a lot with 0 fails in `n` units under a **uniform** prior, using the closed form of Part 2.4 (no scipy).""",
     "def zero_fail_upper(n, conf=0.95):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def zero_fail_upper(n, conf=0.95):\n    return 1 - (1 - conf) ** (1 / (n + 1))",
     r"""check_function("T3 zero_fail_upper", zero_fail_upper,
               [((n, c), float(stats.beta.ppf(c, 1, n + 1))) for n, c in [(30, 0.95), (100, 0.9), (1000, 0.99)]], tol=1e-9)"""),
    (r"""**Task 4 (posterior predictive).** With the Task 1 posterior, store `p_any_fail` = probability of **at least one** fail in the next 300 units (Beta-Binomial).""",
     "p_any_fail = None  # YOUR CODE HERE",
     "p_any_fail = 1 - stats.betabinom.pmf(0, 300, a_post, b_post)",
     r"""check("T4 p_any_fail", p_any_fail, 1 - stats.betabinom.pmf(0, 300, 2 + k_i[0], 98 + n_i[0] - k_i[0]), tol=1e-9)"""),
    (r"""**Task 5 (Normal-Normal).** Write `normal_posterior(xbar, n, sigma, mu0, tau0)` returning `(mu_n, tau_n)` (posterior mean and sd, Part 2.3).""",
     "def normal_posterior(xbar, n, sigma, mu0, tau0):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def normal_posterior(xbar, n, sigma, mu0, tau0):\n    prec = 1 / tau0 ** 2 + n / sigma ** 2\n    return (mu0 / tau0 ** 2 + n * xbar / sigma ** 2) / prec, np.sqrt(1 / prec)",
     r"""def _np(xbar, n, s, m0, t0):
    pr = 1 / t0 ** 2 + n / s ** 2
    return np.array([(m0 / t0 ** 2 + n * xbar / s ** 2) / pr, np.sqrt(1 / pr)])
check_function("T5 normal_posterior", normal_posterior,
               [((1.6, 8, 0.5, 1.0, 0.3), _np(1.6, 8, 0.5, 1.0, 0.3)), ((0.0, 100, 2.0, 5.0, 1.0), _np(0.0, 100, 2.0, 5.0, 1.0))], tol=1e-10)"""),
    (r"""**Task 6 (acceptance probability).** Write `accept_prob(logf_current, logf_proposal)` = the Metropolis acceptance probability $\min(1, f(\theta')/f(\theta))$ computed from the **log** densities (handle `-np.inf` for the proposal: probability 0).""",
     "def accept_prob(logf_current, logf_proposal):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def accept_prob(logf_current, logf_proposal):\n    return float(np.exp(min(0.0, logf_proposal - logf_current)))",
     r"""check_function("T6 accept_prob", accept_prob, [((-3.0, -2.0), 1.0), ((-2.0, -3.0), float(np.exp(-1))), ((-1.0, -np.inf), 0.0), ((-700.0, -705.5), float(np.exp(-5.5)))], tol=1e-12)"""),
    (r"""**Task 7 (Metropolis sampler).** Write `metropolis(logf, x0, scale, n_steps, seed)` (random-walk proposal `x + scale * N(0,1)`, a rejection repeats the current value) returning `(chain, acceptance_rate)`. Run it on the Task 1 posterior (`logf` = its unnormalised log density, $-\infty$ outside (0, 1)) from `x0 = 0.05` with `scale = 0.01`, 30000 steps, `seed = 0`; store `draws` = the chain after dropping 2000 burn-in steps.""",
     "def metropolis(logf, x0, scale, n_steps, seed=0):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\ndraws = None",
     "def metropolis(logf, x0, scale, n_steps, seed=0):\n    rng = np.random.default_rng(seed)\n    x, lx = float(x0), logf(x0)\n    chain = np.empty(n_steps)\n    acc = 0\n    for t in range(n_steps):\n        prop = x + scale * rng.normal()\n        lp = logf(prop)\n        if np.log(rng.random()) < lp - lx:\n            x, lx = prop, lp\n            acc += 1\n        chain[t] = x\n    return chain, acc / n_steps\n\n\ndef logf1(p):\n    if p <= 0 or p >= 1:\n        return -np.inf\n    return (a_post - 1) * np.log(p) + (b_post - 1) * np.log(1 - p)\n\n\nchain, acc_rate = metropolis(logf1, 0.05, 0.01, 30000, seed=0)\ndraws = chain[2000:]",
     r"""_a, _b = 2 + k_i[0], 98 + n_i[0] - k_i[0]
check("T7 number of kept draws", len(draws), 28000)
check("T7 MH mean matches the Beta posterior (MC tolerance)", float(np.mean(draws)), _a / (_a + _b), tol=1.5e-3)
check("T7 MH 95 % quantile matches the Beta posterior", float(np.quantile(draws, 0.95)), stats.beta.ppf(0.95, _a, _b), tol=3e-3)"""),
    (r"""**Task 8 (R-hat).** Write `rhat(chains)` for an array of shape (M, N): $W$ = mean within-chain variance (`ddof=1`), $B = N\cdot$ variance of the chain means (`ddof=1`), $\hat R = \sqrt{((N-1)/N\,W + B/N)/W}$.""",
     "def rhat(chains):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def rhat(chains):\n    c = np.asarray(chains, dtype=float)\n    M, N = c.shape\n    W = c.var(axis=1, ddof=1).mean()\n    B = N * c.mean(axis=1).var(ddof=1)\n    return float(np.sqrt(((N - 1) / N * W + B / N) / W))",
     r"""def _rh(c):
    c = np.asarray(c, float)
    M, N = c.shape
    W = c.var(1, ddof=1).mean()
    B = N * c.mean(1).var(ddof=1)
    return float(np.sqrt(((N - 1) / N * W + B / N) / W))
_r = np.random.default_rng(9)
_c1 = _r.normal(size=(4, 500))
_c2 = _c1 + np.array([[0.0], [0.5], [1.0], [1.5]])
check_function("T8 rhat", rhat, [(_c1, _rh(_c1)), (_c2, _rh(_c2))], tol=1e-10)
check("T8 shifted chains give R-hat > 1.1", bool(rhat(_c2) > 1.1), True)"""),
    (r"""**Task 9 (Bayesian regression = ridge).** For the data below, the noise sd is $\sigma = 0.5$ and the prior on every weight is $N(0, \tau^2)$ with $\tau = 0.25$ (no intercept). Store `w_post` = the posterior mean $(X^\top X + \frac{\sigma^2}{\tau^2} I)^{-1}X^\top y$ and `Sigma_post` = the posterior covariance $(X^\top X/\sigma^2 + I/\tau^2)^{-1}$.
```python
_r9 = np.random.default_rng(4); X9 = _r9.normal(size=(40, 3)); y9 = X9 @ np.array([0.6, -0.3, 0.0]) + _r9.normal(0, 0.5, 40)
```""",
     "_r9 = np.random.default_rng(4)\nX9 = _r9.normal(size=(40, 3))\ny9 = X9 @ np.array([0.6, -0.3, 0.0]) + _r9.normal(0, 0.5, 40)\nw_post = None  # YOUR CODE HERE\nSigma_post = None",
     "_r9 = np.random.default_rng(4)\nX9 = _r9.normal(size=(40, 3))\ny9 = X9 @ np.array([0.6, -0.3, 0.0]) + _r9.normal(0, 0.5, 40)\nw_post = np.linalg.solve(X9.T @ X9 + (0.5 / 0.25) ** 2 * np.eye(3), X9.T @ y9)\nSigma_post = np.linalg.inv(X9.T @ X9 / 0.5 ** 2 + np.eye(3) / 0.25 ** 2)",
     r"""check_array("T9 w_post = Ridge(alpha=sigma^2/tau^2, no intercept)", w_post, Ridge(alpha=4.0, fit_intercept=False).fit(X9, y9).coef_, tol=1e-8)
check_array("T9 Sigma_post", Sigma_post, np.linalg.inv(X9.T @ X9 / 0.25 + 16 * np.eye(3)), tol=1e-10)"""),
    (r"""**Task 10 (empirical Bayes partial pooling).** Fit $(\mu, \kappa)$ by maximising $\sum_i \log\text{BetaBin}(k_i\mid n_i, \mu\kappa, (1-\mu)\kappa)$ with `optimize.minimize(..., method="Nelder-Mead")` on $\theta = (\operatorname{logit}\mu, \log\kappa)$, starting at `[logit(sum k / sum n), log(100)]`, options `{"xatol": 1e-8, "fatol": 1e-10, "maxiter": 4000}`. Store `mu_eb`, `kappa_eb` and `pooled` = the posterior mean rate of every lot.""",
     "mu_eb = None  # YOUR CODE HERE\nkappa_eb = None\npooled = None",
     "def _neg(th):\n    m, kp = special.expit(th[0]), np.exp(th[1])\n    return -stats.betabinom.logpmf(k_i, n_i, m * kp, (1 - m) * kp).sum()\n\n\n_res = optimize.minimize(_neg, [special.logit(k_i.sum() / n_i.sum()), np.log(100)], method=\"Nelder-Mead\",\n                        options={\"xatol\": 1e-8, \"fatol\": 1e-10, \"maxiter\": 4000})\nmu_eb, kappa_eb = special.expit(_res.x[0]), np.exp(_res.x[1])\npooled = (mu_eb * kappa_eb + k_i) / (kappa_eb + n_i)",
     r"""def _ng(th):
    m, kp = special.expit(th[0]), np.exp(th[1])
    return -stats.betabinom.logpmf(k_i, n_i, m * kp, (1 - m) * kp).sum()
_rs = optimize.minimize(_ng, [special.logit(k_i.sum() / n_i.sum()), np.log(100)], method="Nelder-Mead",
                        options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 4000})
_m, _kp = special.expit(_rs.x[0]), np.exp(_rs.x[1])
check("T10 mu_eb", mu_eb, _m, tol=1e-5)
check("T10 log kappa_eb", float(np.log(kappa_eb)), float(np.log(_kp)), tol=1e-3)
check_array("T10 pooled", pooled, (_m * _kp + k_i) / (_kp + n_i), tol=1e-5)
_w = n_i / (n_i + _kp)
check("T10 the smallest lot is shrunk more than the largest", bool(_w[np.argmin(n_i)] < _w[np.argmax(n_i)]), True)"""),
    (r"""**Task 11 (interpretation).** Answer with `True` / `False`:
- `credible_is_probability`: does a 95 % credible interval state a 95 % probability that the parameter lies inside it, given the data and the prior?
- `thinning_adds_information`: does thinning a chain increase the information about the posterior?
- `high_acceptance_is_good`: is an acceptance rate of 0.98 a sign of a well-tuned random-walk sampler?
- `pool_across_products`: should fail rates of different products be pooled in one hierarchical prior by default?""",
     "credible_is_probability = None  # YOUR CODE HERE\nthinning_adds_information = None\nhigh_acceptance_is_good = None\npool_across_products = None",
     "credible_is_probability = True\nthinning_adds_information = False\nhigh_acceptance_is_good = False\npool_across_products = False",
     r"""check("T11 credible_is_probability", credible_is_probability, True)
check("T11 thinning_adds_information", thinning_adds_information, False)
check("T11 high_acceptance_is_good", high_acceptance_is_good, False)
check("T11 pool_across_products", pool_across_products, False)"""),
]
def build(kind: str):
    head = (f"# m26 Bayesian inference & MCMC: {kind}\n\n"
            "Data: `lot_fail_counts(seed=3)`: 15 lots of one product with units tested `n` and FT fails `fails` of one bin. "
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
