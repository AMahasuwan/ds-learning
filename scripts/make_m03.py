"""Build the m03 probability notebooks (lesson, assignment, solution).

Run: conda run -n ds_learning python scripts/make_m03.py
Idempotent: overwrites the three notebooks in modules/b0_foundations/m03_probability/.
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

MID = "m03_probability"
OUT = Path(__file__).resolve().parent.parent / "modules" / "b0_foundations" / MID
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}


def md(s):
    return new_markdown_cell(s.strip("\n"))


def code(s):
    return new_code_cell(s.strip("\n"))


SETUP = r'''
import math
import numpy as np
from scipy import stats
from dslearn.grader import check, check_array, check_function, set_module, summary
from dslearn.plotting import new_figure
set_module("m03_probability")
rng = np.random.default_rng(0)
'''

LESSON = [
    md(r'''
# m03 Probability: lesson

**Why this module matters.** Every ML model is a statement about probability. A classifier outputs $P(\text{fail}\mid\text{measurements})$, a regression assumes noise with some distribution, and a yield forecast is a binomial count. Here you build the vocabulary from zero: sample spaces, conditional probability, Bayes rule, random variables, the six distributions you will meet every week, covariance, and the two limit theorems (LLN and CLT) that justify averaging.

Structure (foundation variant): **1 Intuition, 2 Math, 3 Code it (NumPy), 4 Worked example, 5 Where it is used in ML, 6 Assignment** (in `assignment.ipynb`).
'''),
    code(SETUP),
    md(r'''
## 1. Sample spaces, events and the axioms

**Intuition.** An *experiment* is anything with an uncertain outcome: test one die, measure one resistor, count particles on one wafer. The **sample space** $\Omega$ is the set of all possible outcomes. An **event** $A$ is a subset of $\Omega$ ("the die fails", "the resistor is above 1010 ohm").

**Math.** A probability $P$ assigns a number to each event and obeys three axioms (Kolmogorov):

1. $P(A) \ge 0$ for every event $A$.
2. $P(\Omega) = 1$.
3. If $A$ and $B$ cannot both happen ($A \cap B = \emptyset$), then $P(A \cup B) = P(A) + P(B)$.

Everything else follows. Two consequences you will use constantly:

- Complement: $A$ and $A^c$ are disjoint and $A \cup A^c = \Omega$, so $P(A) + P(A^c) = 1$, i.e. $P(A^c) = 1 - P(A)$.
- Union of overlapping events: split $A \cup B$ into the disjoint pieces $A$ and $B \setminus A$. Then $P(A\cup B) = P(A) + P(B) - P(A\cap B)$ (inclusion-exclusion).

**Frequency view.** If you repeat the experiment $N$ times and $A$ happens $N_A$ times, then $N_A/N \to P(A)$ as $N$ grows. That is the Law of Large Numbers (section 7), and it is why simulation works.
'''),
    code(r'''
# A die passes test 1 with prob 0.97 and test 2 with prob 0.95; both pass with prob 0.93.
pA, pB, pAB = 0.97, 0.95, 0.93
p_union = pA + pB - pAB
print(f"P(pass test1 or test2) = {p_union:.3f}")
print(f"P(fails both)          = {1 - p_union:.3f}")
'''),
    md(r'''
## 2. Conditional probability and Bayes rule

**Intuition.** Conditioning means *shrinking the world*. "Given that the tester said FAIL" throws away every outcome where it said PASS, then rescales so the remaining probabilities add to 1.

**Math.** For $P(B) > 0$:
$$P(A\mid B) = \frac{P(A\cap B)}{P(B)}.$$
Rearranged, this is the **product rule** $P(A\cap B) = P(A\mid B)P(B) = P(B\mid A)P(A)$.

**Law of total probability.** If $H_1, \dots, H_k$ split $\Omega$ into disjoint pieces (e.g. "die is good", "die is bad"), then
$$P(B) = \sum_{j} P(B\mid H_j)\,P(H_j).$$

**Bayes rule.** Write the product rule both ways and divide by $P(B)$:
$$P(A\mid B) = \frac{P(B\mid A)\,P(A)}{P(B)} = \frac{P(B\mid A)\,P(A)}{\sum_j P(B\mid H_j)P(H_j)}.$$
Names: $P(A)$ is the **prior**, $P(B\mid A)$ the **likelihood**, $P(A\mid B)$ the **posterior**.

### Worked example: how much of the fail bin is really good? (overkill)

A test screens dies. Let $D$ = "die is truly defective", $F$ = "tester says FAIL".

| Quantity | Symbol | Value |
|---|---|---|
| Defect rate of the incoming population (prior) | $P(D)$ | 0.02 |
| Sensitivity: fails a truly bad die | $P(F\mid D)$ | 0.98 |
| Specificity: passes a truly good die | $P(F^c\mid D^c)$ | 0.99 |

So the **false-fail rate** on good dies is $P(F\mid D^c) = 1 - 0.99 = 0.01$.

Step 1, total probability of a FAIL:
$$P(F) = P(F\mid D)P(D) + P(F\mid D^c)P(D^c) = 0.98(0.02) + 0.01(0.98) = 0.0196 + 0.0098 = 0.0294.$$
Step 2, Bayes:
$$P(D\mid F) = \frac{0.0196}{0.0294} = 0.667.$$
So **one third of the fail bin is good dies thrown away**, i.e. overkill $P(D^c\mid F)=0.333$, even with a 99 % specific test. The cause is the low prior: good dies outnumber bad ones 49 : 1, so a 1 % false-fail rate on the large good population is comparable to the 98 % catch on the small bad one. This "base-rate" effect is the most common probability mistake in practice.

Escapes (bad dies that pass) are the mirror image: $P(D\mid F^c) = \dfrac{P(F^c\mid D)P(D)}{P(F^c)} = \dfrac{0.02\cdot 0.02}{1-0.0294}$.
'''),
    code(r'''
def bayes_fail(prior, sens, spec):
    """Return P(defective | FAIL), overkill P(good | FAIL), escape P(defective | PASS)."""
    p_fail = sens * prior + (1 - spec) * (1 - prior)
    p_def_given_fail = sens * prior / p_fail
    p_def_given_pass = (1 - sens) * prior / (1 - p_fail)
    return p_def_given_fail, 1 - p_def_given_fail, p_def_given_pass

ppv, overkill, escape = bayes_fail(0.02, 0.98, 0.99)
print(f"P(D|F) = {ppv:.4f}   overkill = {overkill:.4f}   escape rate in PASS bin = {escape*1e6:.0f} ppm")

# Check by simulation: 1,000,000 dies (frequency view of probability)
n = 1_000_000
bad = rng.random(n) < 0.02
fail = np.where(bad, rng.random(n) < 0.98, rng.random(n) < 0.01)
print(f"simulated P(D|F) = {bad[fail].mean():.4f}   simulated escape = {bad[~fail].mean()*1e6:.0f} ppm")
'''),
    md(r'''
**Natural frequencies** make the same result obvious: out of 10,000 dies, 200 are bad, of which 196 fail; 9,800 are good, of which 98 fail. The fail bin holds $196 + 98 = 294$ dies, and $98/294 = 1/3$ are good.

**Independence.** $A$ and $B$ are independent when $P(A\cap B) = P(A)P(B)$, equivalently $P(A\mid B) = P(A)$: knowing $B$ tells you nothing about $A$. Retesting a die is *not* independent of the first test if the false fail was caused by a property of the die (e.g. a marginal parameter), but it is close to independent if it was caused by contact noise. That distinction decides whether retest recovers yield.
'''),
    md(r'''
## 3. Random variables, PMF / PDF / CDF, expectation and variance

**Intuition.** A **random variable** $X$ is a number attached to each outcome: number of failing dies, measured leakage in nA. Discrete variables have a **probability mass function** $p(x) = P(X=x)$; continuous ones have a **density** $f(x)$ with $P(a \le X \le b) = \int_a^b f(x)\,dx$. Both have a **CDF** $F(x) = P(X\le x)$.

**Expectation** (the long-run average):
$$E[X] = \sum_x x\,p(x) \quad\text{or}\quad E[X] = \int x f(x)\,dx.$$
It is linear: $E[aX + bY + c] = aE[X] + bE[Y] + c$, always (no independence needed).

**Variance** (spread around the mean):
$$\operatorname{Var}(X) = E[(X-\mu)^2].$$
Expand the square, using linearity and $E[X]=\mu$:
$$E[X^2 - 2\mu X + \mu^2] = E[X^2] - 2\mu^2 + \mu^2 = E[X^2] - \mu^2.$$
Scaling: $\operatorname{Var}(aX+c) = a^2\operatorname{Var}(X)$ (a shift moves the mean but not the spread). The standard deviation $\sigma = \sqrt{\operatorname{Var}(X)}$ has the units of $X$.
'''),
    code(r'''
# Discrete example: number of fails per tray (made-up PMF)
x = np.array([0, 1, 2, 3])
p = np.array([0.6, 0.25, 0.1, 0.05])
mean = np.sum(x * p)
var = np.sum(x**2 * p) - mean**2
print(f"E[X] = {mean:.3f}, Var = {var:.4f}, check E[(X-mu)^2] = {np.sum((x-mean)**2 * p):.4f}")
'''),
    md(r'''
## 4. The key distributions

For each one: the story (when it appears), the formula, mean and variance with a derivation, then NumPy vs `scipy.stats`.

### 4.1 Bernoulli$(p)$: one pass/fail
$X\in\{0,1\}$, $P(X=1)=p$. Mean $E[X] = 0(1-p) + 1\cdot p = p$. Since $X^2 = X$, $E[X^2]=p$, so $\operatorname{Var}(X) = p - p^2 = p(1-p)$. Largest at $p=0.5$.

### 4.2 Binomial$(n,p)$: number of good dies out of $n$ (yield)
$K = X_1 + \dots + X_n$ with independent Bernoulli $X_i$. A particular sequence with $k$ ones has probability $p^k(1-p)^{n-k}$, and there are $\binom{n}{k}$ such sequences:
$$P(K=k) = \binom{n}{k}p^k(1-p)^{n-k}.$$
By linearity $E[K] = np$; by independence variances add, so $\operatorname{Var}(K) = np(1-p)$.
Assumption to question in test data: independence. Dies cluster (edge effects, scratches), so real wafer counts are often *over-dispersed* (variance larger than $np(1-p)$).
'''),
    code(r'''
def binom_pmf(k, n, p):
    return math.comb(n, k) * p**k * (1 - p) ** (n - k)

n, p = 100, 0.97
ks = np.arange(85, 101)
mine = np.array([binom_pmf(int(k), n, p) for k in ks])
print("max |mine - scipy| =", np.max(np.abs(mine - stats.binom.pmf(ks, n, p))))
print(f"E[K] = {n*p:.1f}, sd = {math.sqrt(n*p*(1-p)):.3f}")
print(f"P(at least 95 good of 100) = {stats.binom.sf(94, n, p):.4f}")  # sf(k) = P(K > k)
fig, ax = new_figure("Good dies out of 100 at p = 0.97", "k good", "P(K = k)")
ax.bar(ks, mine);
'''),
    md(r'''
### 4.3 Poisson$(\lambda)$: count of rare events (defects per wafer, per cm$^2$)
Take the binomial with many trials and tiny probability, $n\to\infty$, $p=\lambda/n$:
$$\binom{n}{k}\Big(\frac{\lambda}{n}\Big)^k\Big(1-\frac{\lambda}{n}\Big)^{n-k} \to \frac{\lambda^k}{k!}e^{-\lambda},$$
because $\binom{n}{k}/n^k \to 1/k!$ and $(1-\lambda/n)^n \to e^{-\lambda}$. Mean $=$ variance $=\lambda$.

**Yield model.** If killer defects land at density $D$ per cm$^2$ on a die of area $A$, the count on one die is Poisson with $\lambda = AD$. A die is good when it has zero defects:
$$Y = P(K=0) = e^{-AD}.$$
That is the classic Poisson yield model (real fabs use clustered variants such as negative-binomial, which predict higher yield for the same $D$).
'''),
    code(r'''
A, D = 0.5, 0.4   # cm^2, defects/cm^2
lam = A * D
k = np.arange(0, 6)
pmf = lam**k * np.exp(-lam) / np.array([math.factorial(int(i)) for i in k])
print("Poisson pmf mine :", np.round(pmf, 5))
print("Poisson pmf scipy:", np.round(stats.poisson.pmf(k, lam), 5))
print(f"Poisson yield exp(-AD) = {np.exp(-lam):.4f}")
sim = rng.poisson(lam, 200_000)
print(f"simulated mean {sim.mean():.4f}, var {sim.var():.4f} (both should be ~{lam})")
'''),
    md(r'''
### 4.4 Normal$(\mu,\sigma^2)$: sums of many small effects
$$f(x) = \frac{1}{\sqrt{2\pi\sigma^2}}\exp\Big(-\frac{(x-\mu)^2}{2\sigma^2}\Big).$$
Mean $\mu$, variance $\sigma^2$. Standardise with $Z=(X-\mu)/\sigma \sim N(0,1)$. The rule of thumb 68 / 95 / 99.7 % within $\pm1,2,3\sigma$ is $2\Phi(k)-1$ for $k=1,2,3$, where $\Phi$ is the standard normal CDF. Why it is everywhere: the CLT (section 7) says sums of many independent small contributions (thermal noise, process variation) look normal.

### 4.5 Uniform$(a,b)$: quantisation noise
$f(x)=1/(b-a)$ on $[a,b]$. Mean $(a+b)/2$. For the variance take the centred case $[-\Delta/2, \Delta/2]$:
$$\operatorname{Var} = \int_{-\Delta/2}^{\Delta/2} \frac{x^2}{\Delta}\,dx = \frac{1}{\Delta}\Big[\frac{x^3}{3}\Big]_{-\Delta/2}^{\Delta/2} = \frac{1}{\Delta}\cdot\frac{2(\Delta/2)^3}{3} = \frac{\Delta^2}{12}.$$
An ideal ADC with step $\Delta = \text{LSB} = V_{FS}/2^N$ rounds to the nearest code; the error is roughly uniform on $[-\Delta/2,\Delta/2]$, so the quantisation noise is $\Delta/\sqrt{12}$ rms. That is where $\text{SNR} \approx 6.02N + 1.76$ dB comes from.
'''),
    code(r'''
N_bits, vfs = 12, 3.3
lsb = vfs / 2**N_bits
v = rng.uniform(0, vfs, 200_000)
err = np.round(v / lsb) * lsb - v
print(f"LSB = {lsb*1e3:.4f} mV, theory rms = {lsb/np.sqrt(12)*1e3:.4f} mV, simulated rms = {err.std()*1e3:.4f} mV")
snr = 20 * np.log10((vfs / (2 * np.sqrt(2))) / (lsb / np.sqrt(12)))
print(f"full-scale sine SNR = {snr:.2f} dB vs 6.02N + 1.76 = {6.02*N_bits + 1.76:.2f} dB")
'''),
    md(r'''
### 4.6 Exponential$(\lambda)$: waiting time between random events
If events arrive as a Poisson process with rate $\lambda$, the time $T$ to the next one has $P(T>t) = P(\text{0 events in }[0,t]) = e^{-\lambda t}$. So $F(t) = 1-e^{-\lambda t}$, $f(t)=\lambda e^{-\lambda t}$, mean $1/\lambda$, variance $1/\lambda^2$.

**Memoryless:** $P(T > s+t \mid T > s) = e^{-\lambda(s+t)}/e^{-\lambda s} = e^{-\lambda t}$. A part that has survived $s$ hours is "as good as new". That fits random failures (flat part of the bathtub curve), not wear-out, which needs Weibull.

Note on `scipy.stats`: the exponential takes `scale` $= 1/\lambda$, not the rate. Wrong parameterisation is the most common bug with library distributions; always check the mean after you create one.
'''),
    code(r'''
lam_fail = 1 / 5000.0          # failures per hour
t = rng.exponential(scale=1 / lam_fail, size=100_000)
print(f"mean {t.mean():.0f} h (theory 5000), P(T > 1000 h) sim {np.mean(t > 1000):.4f}, theory {np.exp(-lam_fail*1000):.4f}")
print("scipy expon mean with scale=1/lam:", stats.expon(scale=1 / lam_fail).mean())
s = 3000
print(f"memoryless: P(T > s+1000 | T > s) = {np.mean(t[t > s] > s + 1000):.4f}")
'''),
    md(r'''
## 5. Joint distributions, covariance, correlation, independence

**Intuition.** Two measurements on the same die (say reference voltage and offset) have a **joint** distribution. Covariance asks: when one is above its mean, is the other too?

**Math.**
$$\operatorname{Cov}(X,Y) = E[(X-\mu_X)(Y-\mu_Y)] = E[XY] - \mu_X\mu_Y,$$
$$\rho = \operatorname{Corr}(X,Y) = \frac{\operatorname{Cov}(X,Y)}{\sigma_X\sigma_Y} \in [-1, 1].$$
Variance of a sum (expand the square):
$$\operatorname{Var}(X+Y) = \operatorname{Var}(X) + \operatorname{Var}(Y) + 2\operatorname{Cov}(X,Y).$$
Independence means $f(x,y) = f_X(x)f_Y(y)$; then $E[XY]=E[X]E[Y]$ and the covariance is 0. **The reverse is false:** with $X\sim N(0,1)$ and $Y = X^2$, $Y$ is completely determined by $X$ but $\operatorname{Cov}(X, X^2) = E[X^3] = 0$. Correlation only measures *linear* association.

Sample versions (from data): $\hat{\operatorname{Cov}} = \frac{1}{n-1}\sum_i (x_i-\bar x)(y_i-\bar y)$, and the $n-1$ cancels in the correlation.
'''),
    code(r'''
cov = np.array([[1.0, 0.6], [0.6, 1.0]]) * (2e-3) ** 2     # V^2, rho = 0.6
xy = rng.multivariate_normal([1.2, 0.0], cov, size=5000)
x, y = xy[:, 0], xy[:, 1]

def corr(x, y):
    xc, yc = x - x.mean(), y - y.mean()
    return np.sum(xc * yc) / np.sqrt(np.sum(xc**2) * np.sum(yc**2))

print(f"my corr {corr(x, y):.4f}, numpy {np.corrcoef(x, y)[0, 1]:.4f}, scipy pearson {stats.pearsonr(x, y)[0]:.4f}")
print(f"Var(x+y) direct {np.var(x+y, ddof=1):.3e} vs formula {np.var(x, ddof=1)+np.var(y, ddof=1)+2*np.cov(x, y)[0, 1]:.3e}")
z = rng.normal(size=100_000)
print(f"corr(Z, Z^2) = {corr(z, z**2):.4f}  (dependent, yet uncorrelated)")
fig, ax = new_figure("Joint distribution, rho = 0.6", "Vref (V)", "offset (V)")
ax.scatter(x, y, s=2, alpha=0.3);
'''),
    md(r'''
## 6. Monte Carlo: probability by simulation

**Idea.** If you can *simulate* the experiment, $P(A) \approx \frac{1}{N}\sum_{k=1}^{N} \mathbf{1}[A \text{ happened in run } k]$ and $E[g(X)] \approx \frac1N\sum g(x_k)$. The estimate is itself a binomial proportion, so its standard error is $\sqrt{\hat p(1-\hat p)/N}$: halving the error needs **4 times** as many runs ($1/\sqrt N$ convergence).

**Worked example: voltage divider yield.** $V_{out} = V_{in}\,R_2/(R_1+R_2)$ with $R_1 = R_2 = 10\,\text{k}\Omega$, each 1 % parts (treated as $\pm3\sigma$). What fraction of boards have $V_{out}$ within $\pm 0.5\,\%$ of nominal? Doing this analytically requires a ratio distribution; simulation takes four lines.
'''),
    code(r'''
N = 200_000
sig = 10e3 * 0.01 / 3
r1 = rng.normal(10e3, sig, N)
r2 = rng.normal(10e3, sig, N)
vout = 3.3 * r2 / (r1 + r2)
ok = np.abs(vout / 1.65 - 1) <= 0.005
p_hat = ok.mean()
print(f"MC yield = {p_hat:.4f} +/- {np.sqrt(p_hat*(1-p_hat)/N):.4f} (1 standard error)")
# Linearised check: Vout/Vnom - 1 ~ (dR2 - dR1)/(2R) -> sd = sqrt(2)*sig/(2R)
sd_rel = np.sqrt(2) * sig / (2 * 10e3)
print(f"first-order theory: {2*stats.norm.cdf(0.005/sd_rel) - 1:.4f}")
'''),
    md(r'''
## 7. Law of Large Numbers and Central Limit Theorem

Let $X_1,\dots,X_n$ be independent with mean $\mu$ and variance $\sigma^2$, and $\bar X_n = \frac1n\sum_i X_i$.

**Mean and variance of the average** (linearity, then independence so covariances vanish):
$$E[\bar X_n] = \frac1n \sum_i \mu = \mu, \qquad \operatorname{Var}(\bar X_n) = \frac{1}{n^2}\sum_i \sigma^2 = \frac{\sigma^2}{n}.$$
So the spread of the average is $\sigma/\sqrt{n}$, the **standard error**.

**LLN.** Because $\operatorname{Var}(\bar X_n)\to 0$, Chebyshev's inequality $P(|\bar X_n-\mu|\ge\varepsilon)\le \sigma^2/(n\varepsilon^2)$ gives $\bar X_n \to \mu$. Averages settle down.

**CLT.** Not only does the spread shrink, the *shape* becomes normal whatever the source distribution (if $\sigma^2$ is finite):
$$\frac{\bar X_n - \mu}{\sigma/\sqrt n} \xrightarrow{d} N(0,1).$$
How large $n$ must be depends on skewness: a symmetric uniform is fine at $n\approx 5$, a skewed exponential needs $n \approx 30$+, and a heavy-tailed source may need far more. Try it on the Streamlit page `03_probability`.
'''),
    code(r'''
reps = 20_000
fig, axes = new_figure("", "", "", ncols=3, figsize=(12, 3.5))
fig.suptitle("CLT: standardised means of n exponential(1) draws vs N(0,1)")
grid = np.linspace(-4, 4, 200)
for ax, n in zip(axes, [1, 5, 30]):
    means = rng.exponential(1.0, size=(reps, n)).mean(axis=1)
    zz = (means - 1.0) / (1.0 / np.sqrt(n))
    ax.hist(zz, bins=80, density=True, alpha=0.6)
    ax.plot(grid, stats.norm.pdf(grid), "k")
    ax.set_title(f"n = {n}, skew = {stats.skew(means):.2f}")
    print(f"n={n:3d}: sd of means {means.std():.4f}, theory 1/sqrt(n) = {1/np.sqrt(n):.4f}")
'''),
    code(r'''
# LLN: running average of pass/fail results converges to the true yield
x = rng.random(5000) < 0.93
running = np.cumsum(x) / np.arange(1, x.size + 1)
fig, ax = new_figure("LLN: running yield estimate", "dies tested", "estimated yield")
ax.plot(running)
ax.axhline(0.93, color="k", ls="--")
ax.set_xscale("log");
'''),
    md(r'''
## 8. Where this is used in ML

| Concept | Where it reappears |
|---|---|
| Bayes rule, prior / likelihood / posterior | naive Bayes (m11), LDA/QDA (m12), Bayesian inference (m26), threshold choice under class imbalance (m42) |
| Base-rate effect, overkill / escape | precision vs recall, PR curves, why accuracy is misleading on 1 % fail rates (m41, m42) |
| Bernoulli / binomial | logistic regression output and its loss (m04, m09) |
| Poisson | Poisson GLM for defect counts (m10) |
| Normal | noise model behind least squares (m04, m07), GMMs (m19), Gaussian processes (m27), Kalman (m29) |
| Covariance / correlation | PCA (m22), multicollinearity (m07, m08), feature screening |
| LLN / CLT / standard error | confidence intervals, A/B tests, cross-validation error bars (m04, m41) |
| Monte Carlo | bootstrap (m04), MCMC (m26), dropout uncertainty (m44), random forests (m16) |

## References
- Practical Statistics for Data Scientists (Bruce, Bruce & Gedeck, 2nd ed.) › Chapter 2. Data and Sampling Distributions › Sampling Distribution of a Statistic / Central Limit Theorem › p.78 (library citation); Normal Distribution (PDF p.87), Binomial Distribution (PDF p.96), Poisson and Related Distributions / Exponential Distribution (PDF p.100-102).
- NIST/SEMATECH e-Handbook of Statistical Methods › 1. Exploratory Data Analysis › 1.3.6 Probability Distributions (context for 1.3.6.5.2 Maximum Likelihood › p.315).

Next: `assignment.ipynb`, then `m04` turns these distributions into estimation: likelihood, MLE, confidence intervals and tests.
'''),
]

# (task text, blank code, solution code, check code)
TASKS = [
    (r'''**Task 1. Bayes for a screen.** Write `p_defective_given_fail(prior, sens, spec)` returning $P(D\mid F)$, where `sens` $=P(F\mid D)$ and `spec` $=P(F^c\mid D^c)$. Use the law of total probability for $P(F)$.''',
     "def p_defective_given_fail(prior, sens, spec):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def p_defective_given_fail(prior, sens, spec):\n    p_fail = sens * prior + (1 - spec) * (1 - prior)\n    return sens * prior / p_fail",
     "check_function(\"bayes_ppv\", p_defective_given_fail, [((0.02, 0.98, 0.99), 0.0196 / 0.0294), ((0.5, 0.9, 0.9), 0.9), ((0.001, 0.99, 0.999), 0.00099 / (0.00099 + 0.000999))])"),
    (r'''**Task 2. Overkill.** A product has a 0.5 % defect rate; the test has sensitivity 0.995 and specificity 0.998. Store the overkill fraction $P(D^c\mid F)$ (share of the fail bin that is really good) in `overkill`.''',
     "overkill = None  # YOUR CODE HERE",
     "overkill = 1 - p_defective_given_fail(0.005, 0.995, 0.998)",
     "check(\"overkill\", overkill, (0.002 * 0.995) / (0.002 * 0.995 + 0.995 * 0.005))"),
    (r'''**Task 3. Binomial PMF from scratch.** Write `binom_pmf(k, n, p)` $=\binom{n}{k}p^k(1-p)^{n-k}$ using `math.comb` (no scipy).''',
     "def binom_pmf(k, n, p):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def binom_pmf(k, n, p):\n    return math.comb(n, k) * p**k * (1 - p) ** (n - k)",
     "check_function(\"binom_pmf\", binom_pmf, [((k, 50, 0.9), float(stats.binom.pmf(k, 50, 0.9))) for k in (40, 45, 50)] + [((0, 10, 0.3), 0.7**10)])"),
    (r'''**Task 4. Yield tail.** A wafer has 200 dies, each good with probability 0.95, independently. Store $P(\text{at least } 185 \text{ good})$ in `p_atleast_185`. Use your `binom_pmf` (sum over $k=185..200$).''',
     "p_atleast_185 = None  # YOUR CODE HERE",
     "p_atleast_185 = sum(binom_pmf(k, 200, 0.95) for k in range(185, 201))",
     "check(\"p_atleast_185\", p_atleast_185, float(stats.binom.sf(184, 200, 0.95)))"),
    (r'''**Task 5. Poisson yield.** Defect density $D = 0.25$ /cm$^2$, die area $A = 0.8$ cm$^2$. Store the Poisson-model yield in `poisson_yield` and the probability a die has **two or more** defects in `p_2plus`.''',
     "poisson_yield = None  # YOUR CODE HERE\np_2plus = None",
     "lam = 0.25 * 0.8\npoisson_yield = np.exp(-lam)\np_2plus = 1 - np.exp(-lam) - lam * np.exp(-lam)",
     "check(\"poisson_yield\", poisson_yield, float(stats.poisson.pmf(0, 0.2)))\ncheck(\"p_2plus\", p_2plus, float(stats.poisson.sf(1, 0.2)))"),
    (r'''**Task 6. Quantisation noise.** Store in `q_noise_uV` the rms quantisation noise, in microvolts, of an ideal 16-bit ADC with a 5 V full scale ($\Delta/\sqrt{12}$, $\Delta = V_{FS}/2^N$).''',
     "q_noise_uV = None  # YOUR CODE HERE",
     "q_noise_uV = 5.0 / 2**16 / np.sqrt(12) * 1e6",
     "check(\"q_noise_uV\", q_noise_uV, 22.0237, tol=1e-4)"),
    (r'''**Task 7. Correlation from scratch.** Write `pearson(x, y)` using only sums of centred values (no `np.corrcoef`, no scipy).''',
     "def pearson(x, y):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def pearson(x, y):\n    x, y = np.asarray(x, float), np.asarray(y, float)\n    xc, yc = x - x.mean(), y - y.mean()\n    return np.sum(xc * yc) / np.sqrt(np.sum(xc**2) * np.sum(yc**2))",
     "_g = np.random.default_rng(7)\n_a = _g.normal(size=300)\n_b = 0.5 * _a + _g.normal(size=300)\ncheck_function(\"pearson\", pearson, [((_a, _b), float(np.corrcoef(_a, _b)[0, 1])), (([1, 2, 3, 4], [2, 4, 6, 8]), 1.0), (([1, 2, 3], [3, 2, 1]), -1.0)])"),
    (r'''**Task 8. Variance of a sum.** Two error sources on a measurement: gain error with sd 3 mV and offset error with sd 4 mV, correlation $\rho = 0.5$. Store the sd of the total error in `sd_total_mV`.''',
     "sd_total_mV = None  # YOUR CODE HERE",
     "sd_total_mV = np.sqrt(3**2 + 4**2 + 2 * 0.5 * 3 * 4)",
     "check(\"sd_total_mV\", sd_total_mV, np.sqrt(37.0))"),
    (r'''**Task 9. CLT by simulation.** With `g = np.random.default_rng(42)`, draw a `(10000, 25)` array from an exponential with mean 2 (`g.exponential(scale=2.0, size=...)`), average each row, and store the 10,000 means in `means`. The check compares their sd with the theory value $\sigma/\sqrt{n}$.''',
     "g = np.random.default_rng(42)\nmeans = None  # YOUR CODE HERE",
     "g = np.random.default_rng(42)\nmeans = g.exponential(scale=2.0, size=(10000, 25)).mean(axis=1)",
     "check(\"means_shape\", np.shape(means), (10000,))\ncheck(\"clt_sd\", float(np.std(means)), 2.0 / np.sqrt(25), tol=0.01)\ncheck(\"clt_mean\", float(np.mean(means)), 2.0, tol=0.01)"),
    (r'''**Task 10. Monte Carlo yield.** With `g = np.random.default_rng(1)` draw `r1` then `r2`, each 100,000 values from $N(10\,\text{k}\Omega, \sigma)$ with $\sigma = 10\,\text{k}\Omega \times 1\% / 3$. Compute $V_{out} = 3.3\,r_2/(r_1+r_2)$ and store the fraction with $|V_{out}/1.65 - 1| \le 0.3\,\%$ in `mc_yield`.''',
     "g = np.random.default_rng(1)\nmc_yield = None  # YOUR CODE HERE",
     "g = np.random.default_rng(1)\nsig = 10e3 * 0.01 / 3\nr1 = g.normal(10e3, sig, 100_000)\nr2 = g.normal(10e3, sig, 100_000)\nvout = 3.3 * r2 / (r1 + r2)\nmc_yield = np.mean(np.abs(vout / 1.65 - 1) <= 0.003)",
     "_sd = np.sqrt(2) * (10e3 * 0.01 / 3) / 2e4\ncheck(\"mc_yield\", float(mc_yield), 2 * stats.norm.cdf(0.003 / _sd) - 1, tol=0.005)"),
]


def build(kind: str):
    cells = [md(f"# m03 Probability: {kind}\n\nWrite your code in the cells marked `# YOUR CODE HERE`, then run the check cell below it. "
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
