"""Generate the m06 notebooks (information theory: entropy, cross-entropy, KL) with nbformat.

Run: conda run -n ds_learning python scripts/make_m06.py
Idempotent: overwrites lesson / assignment / solution in modules/b0_foundations/m06_information_theory/.
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

MID = "m06_information_theory"
OUT = Path(__file__).resolve().parent.parent / "modules" / "b0_foundations" / MID
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}

CITE_IT = "Deep Learning (Goodfellow, Bengio, Courville) › Probability and Information Theory › Information Theory › p.90"
CITE_SGD = "Deep Learning (Goodfellow, Bengio, Courville) › Machine Learning Basics › Stochastic Gradient Descent › p.167"


def md(text):
    return new_markdown_cell(text.strip("\n"))


def code(text):
    return new_code_cell(text.strip("\n"))


SETUP = r"""
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import log_loss, mutual_info_score
from dslearn.grader import check, check_array, check_function, set_module, summary
from dslearn.plotting import new_figure
set_module("m06_information_theory")
rng = np.random.default_rng(6)
"""

LESSON = [
    md(r"""
# m06 Information theory: entropy, cross-entropy, KL: lesson

Information theory measures **uncertainty** and **surprise** in numbers. In ML it gives us the standard
classification loss (cross-entropy), a way to compare distributions (KL divergence), a feature-relevance
score (mutual information) and the split criterion of decision trees.

Structure: **1 Intuition → 2 Math → 3 Code it (NumPy) → 4 Worked examples → 5 Where it is used in ML →
6 Assignment** (separate notebook).

References (textbook library):
- """ + CITE_IT + r"""
- """ + CITE_SGD + r""" (negative log-likelihood as the per-example loss)
"""),
    code(SETUP),
    md(r"""
## 1 Intuition: information = surprise

A production line yields 99 % good parts. Hearing "this part passed" tells you almost nothing new; hearing
"this part failed" is news. A good measure of the information in an event $x$ with probability $p(x)$ should:
1. be $0$ for a certain event ($p=1$),
2. grow as the event gets rarer,
3. **add up for independent events**: $I(x,y)=I(x)+I(y)$ when $p(x,y)=p(x)p(y)$.

The logarithm is the only (continuous) function that turns products into sums, so
$$I(x)=-\log p(x)=\log\frac{1}{p(x)} .$$
With $\log_2$ the unit is **bits**, with $\ln$ it is **nats** ($1\text{ nat}=1/\ln2\approx1.443$ bits).
One bit = the surprise of a fair coin flip. A part failing at $p=0.01$ carries $-\log_2 0.01\approx6.64$ bits,
passing carries only $0.0145$ bits.

## 2 The math

### 2.1 Entropy = average surprise
$$H(X)=\mathbb{E}[I(X)]=-\sum_x p(x)\log p(x)\qquad(\text{with }0\log0:=0)$$
- $H\ge0$, with $0$ only for a deterministic variable.
- For $K$ outcomes $H\le\log K$, with equality for the uniform distribution (most uncertain).
- **Bernoulli**: $H(p)=-p\log p-(1-p)\log(1-p)$, maximal ($1$ bit) at $p=0.5$ (""" + CITE_IT + r""").
- Interpretation (Shannon's source coding theorem): $H$ in bits is the minimum average number of yes/no
  questions, or of bits per symbol, needed to encode outcomes of $X$.
"""),
    code(r"""
def entropy(p, base=2.0):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]                                   # 0 log 0 = 0
    return float(-(p * np.log(p)).sum() / np.log(base))

pp = np.linspace(1e-6, 1 - 1e-6, 500)
H_bern = -pp * np.log2(pp) - (1 - pp) * np.log2(1 - pp)
fig, ax = new_figure("Entropy of a pass/fail outcome", "p = P(fail)", "H (bits)")
ax.plot(pp, H_bern)
for y in [0.01, 0.1, 0.5]:
    ax.plot(y, entropy([y, 1 - y]), "o", label=f"yield {1 - y:.0%}: H = {entropy([y, 1 - y]):.3f} bit")
ax.legend();
print("die with 6 faces :", entropy(np.ones(6) / 6), "= log2(6) =", np.log2(6))
print("scipy.stats.entropy (base 2):", stats.entropy(np.ones(6) / 6, base=2))
"""),
    md(r"""
### 2.2 Joint and conditional entropy
For two variables (say $X$ = tester site, $Y$ = pass/fail):
$$H(X,Y)=-\sum_{x,y}p(x,y)\log p(x,y),\qquad H(Y\mid X)=\sum_x p(x)\,H(Y\mid X=x)=-\sum_{x,y}p(x,y)\log p(y\mid x).$$
$H(Y\mid X)$ is the uncertainty left in $Y$ **after** you know $X$. Because $p(x,y)=p(x)p(y\mid x)$, taking
$-\log$ and averaging gives the **chain rule**
$$H(X,Y)=H(X)+H(Y\mid X).$$
Knowing more never hurts on average: $H(Y\mid X)\le H(Y)$, equal only if $X$ and $Y$ are independent.

### 2.3 Mutual information
$$I(X;Y)=H(Y)-H(Y\mid X)=H(X)+H(Y)-H(X,Y)=\sum_{x,y}p(x,y)\log\frac{p(x,y)}{p(x)p(y)}$$
How many bits knowing $X$ removes from the uncertainty about $Y$. It is symmetric, $\ge0$, and $0$ **iff**
$X$ and $Y$ are independent. Unlike correlation, it detects *any* dependence, including non-linear and
non-monotonic ones. That makes it a natural **feature-selection** score: rank candidate tests by how much
they tell you about the final bin (preview of m41-m43; `sklearn.feature_selection.mutual_info_classif`).
"""),
    code(r"""
# counts: rows = tester site 1..4, columns = (pass, fail). Site 4 has a contact problem.
counts = np.array([[480, 20], [485, 15], [478, 22], [430, 70]])
pxy = counts / counts.sum()
px, py = pxy.sum(axis=1), pxy.sum(axis=0)
H_X, H_Y, H_XY = entropy(px), entropy(py), entropy(pxy.ravel())
H_Y_given_X = H_XY - H_X                                   # chain rule
I_XY = H_Y - H_Y_given_X
I_direct = float(np.sum(pxy * np.log2(pxy / np.outer(px, py))))
print(f"H(site)={H_X:.4f}  H(pass/fail)={H_Y:.4f}  H(site,pf)={H_XY:.4f} bits")
print(f"H(pf | site)={H_Y_given_X:.4f}   I(site; pf)={I_XY:.5f} bits  (direct formula {I_direct:.5f})")
print(f"sklearn mutual_info_score (nats -> bits): {mutual_info_score(None, None, contingency=counts) / np.log(2):.5f}")
"""),
    md(r"""
The site tells us only about 0.02 bits about pass/fail, yet that small number is a real signal: a site with no
effect would give exactly 0 in the population (in a finite sample MI is biased slightly upwards, so compare with a
shuffled baseline before you believe a small value).

### 2.4 Cross-entropy
Suppose the true distribution is $p$ but you **encode / predict with** a model $q$. The average surprise you
experience, measured with your model's probabilities, is the **cross-entropy**
$$H(p,q)=-\sum_x p(x)\log q(x)=-\mathbb{E}_{x\sim p}[\log q(x)] .$$

### 2.5 KL divergence
The extra cost of using $q$ instead of the truth $p$:
$$D_{\mathrm{KL}}(p\,\|\,q)=H(p,q)-H(p)=\sum_x p(x)\log\frac{p(x)}{q(x)} .$$
Properties (""" + CITE_IT + r"""):
- $D_{\mathrm{KL}}\ge0$ (Gibbs' inequality, from Jensen: $-\sum p\log\frac qp\ge-\log\sum p\frac qp=-\log1=0$),
  and $=0$ iff $p=q$.
- **Not symmetric**: $D_{\mathrm{KL}}(p\|q)\ne D_{\mathrm{KL}}(q\|p)$ in general, so it is not a distance.
  $D_{\mathrm{KL}}(p\|q)$ explodes when $q(x)\approx0$ where $p(x)>0$: the model calls something impossible that
  actually happens.
- Since $H(p)$ does not depend on $q$, **minimising cross-entropy over $q$ = minimising KL to the truth.**
"""),
    code(r"""
def cross_entropy(p, q, base=2.0):
    p = np.asarray(p, float); q = np.asarray(q, float)
    mask = p > 0
    return float(-(p[mask] * np.log(q[mask])).sum() / np.log(base))

def kl(p, q, base=2.0):
    return cross_entropy(p, q, base) - entropy(p, base)

p_bins = np.array([0.90, 0.05, 0.03, 0.02])     # true bin distribution: good, open, short, leakage
q_bins = np.array([0.70, 0.10, 0.10, 0.10])     # a model's prediction
print(f"H(p) = {entropy(p_bins):.4f}  H(p,q) = {cross_entropy(p_bins, q_bins):.4f}  bits")
print(f"KL(p||q) = {kl(p_bins, q_bins):.4f}   KL(q||p) = {kl(q_bins, p_bins):.4f}   (not symmetric)")
print(f"scipy.stats.entropy(p, q, base=2) = {stats.entropy(p_bins, q_bins, base=2):.4f}  (scipy's KL)")
"""),
    md(r"""
### 2.6 Why cross-entropy is *the* classification loss
A classifier outputs $\hat p_i=P(y_i=1\mid x_i)$. The likelihood of the observed labels (m04) is
$\prod_i\hat p_i^{\,y_i}(1-\hat p_i)^{1-y_i}$. Take $-\frac1n\log$:
$$-\frac1n\log\mathcal{L}=-\frac1n\sum_i\big[y_i\log\hat p_i+(1-y_i)\log(1-\hat p_i)\big],$$
which is exactly the average cross-entropy between the one-hot "truth" $(y_i,1-y_i)$ and the prediction
$(\hat p_i,1-\hat p_i)$. So **minimising cross-entropy = maximum likelihood = minimising KL from the data to the
model**. Three views, one loss.

**Gradient.** With $\hat p=\sigma(z)$, $\sigma(z)=1/(1+e^{-z})$ and $\sigma'(z)=\sigma(z)(1-\sigma(z))$:
$$\ell=-y\log\sigma(z)-(1-y)\log(1-\sigma(z))$$
$$\frac{\partial\ell}{\partial z}=-y\frac{\sigma(1-\sigma)}{\sigma}+(1-y)\frac{\sigma(1-\sigma)}{1-\sigma}=-y(1-\sigma)+(1-y)\sigma=\boxed{\sigma(z)-y}$$
Clean and proportional to the error. Compare squared error $\tfrac12(\sigma(z)-y)^2$:
$\partial/\partial z=(\sigma-y)\,\sigma(1-\sigma)$, which goes to $0$ when the model is **confidently wrong**
($\sigma\approx0$ but $y=1$): learning stalls exactly when it is most needed. Cross-entropy does not have that
problem, which is why logistic regression (m09) and every neural classifier (m31) use it.
"""),
    code(r"""
z = np.linspace(-8, 8, 400); sig = 1 / (1 + np.exp(-z)); y_true = 1
fig, ax = new_figure("Gradient wrt the logit z, true label y = 1", "logit z", "|d loss / dz|")
ax.plot(z, np.abs(sig - y_true), label="cross-entropy: |sigma - y|")
ax.plot(z, np.abs((sig - y_true) * sig * (1 - sig)), label="squared error: |(sigma - y) sigma (1 - sigma)|")
ax.axvspan(-8, -3, alpha=0.1, color="C3", label="confidently wrong")
ax.legend(fontsize=8)
y_lab = rng.integers(0, 2, 200); p_hat = np.clip(rng.beta(2, 2, 200) * 0.5 + 0.5 * y_lab * 0.8, 1e-6, 1 - 1e-6)
bce = -np.mean(y_lab * np.log(p_hat) + (1 - y_lab) * np.log(1 - p_hat))
print(f"binary cross-entropy from scratch = {bce:.6f} nats, sklearn log_loss = {log_loss(y_lab, p_hat):.6f}")
"""),
    md(r"""
### 2.7 Gini vs entropy for decision-tree splits (preview of m15)
A tree node with class proportions $p_k$ is scored by an **impurity**:
$$\text{entropy: } H=-\sum_k p_k\log_2p_k,\qquad \text{Gini: } G=\sum_k p_k(1-p_k)=1-\sum_kp_k^2 .$$
Gini is the probability of mislabelling a random item if you label it randomly according to $p$; it is also a
first-order Taylor approximation of entropy ($-\ln p\approx1-p$ near $p=1$). A split of a parent node into left/right
children is scored by the weighted decrease (**information gain** when using entropy):
$$\Delta=\text{imp}(\text{parent})-\frac{n_L}{n}\text{imp}(L)-\frac{n_R}{n}\text{imp}(R).$$
In practice both pick nearly the same splits; Gini is a bit cheaper (no log), entropy punishes impure nodes slightly
more. sklearn: `DecisionTreeClassifier(criterion="gini")` (default) or `"entropy"` / `"log_loss"`.
"""),
    code(r"""
def gini(p):
    p = np.asarray(p, float); return float(1 - np.sum(p**2))

def split_gain(parent, left, right, imp):
    # parent/left/right are class COUNTS, e.g. [n_pass, n_fail]
    parent, left, right = (np.asarray(c, float) for c in (parent, left, right))
    n = parent.sum()
    return imp(parent / n) - left.sum() / n * imp(left / left.sum()) - right.sum() / n * imp(right / right.sum())

# 1000 dies, 100 fail. Split A on IDDQ > limit, split B on Vth < limit
parent = [900, 100]
splits = {"A: IDDQ": ([850, 30], [50, 70]), "B: Vth": ([700, 40], [200, 60])}
for name, (L, R) in splits.items():
    print(f"{name}: info gain = {split_gain(parent, L, R, entropy):.4f} bit, Gini decrease = {split_gain(parent, L, R, gini):.4f}")
fig, ax = new_figure("Impurity of a 2-class node", "p (class 1)", "impurity")
ax.plot(pp, H_bern, label="entropy (bits)"); ax.plot(pp, 2 * pp * (1 - pp), label="Gini")
ax.plot(pp, 2 * (2 * pp * (1 - pp)), "--", label="2 x Gini (same peak as entropy)"); ax.legend();
"""),
    md(r"""
### 2.8 Perplexity
$$\text{PPL}=2^{H(p,q)}\quad(\text{or } e^{H}\text{ in nats})$$
the "effective number of equally likely choices" the model is confused between. A fair die has perplexity 6; a
language model with perplexity 20 is, on average, as unsure as if choosing uniformly among 20 words. It is the
standard report number for language models (m35), computed as $\exp$ of the mean per-token cross-entropy on held-out text.
"""),
    code(r"""
print("perplexity of a fair die      :", 2 ** entropy(np.ones(6) / 6))
print("perplexity of the true bins p :", round(2 ** entropy(p_bins), 4))
print("perplexity of model q on p    :", round(2 ** cross_entropy(p_bins, q_bins), 4))
"""),
    md(r"""
## 3 Worked example: bits in an ADC (a light electronics link)

An ideal $N$-bit ADC has $2^N$ codes. If the input is spread uniformly over the full scale, every code is equally
likely and the output entropy is exactly $\log_2 2^N=N$ bits: the ADC delivers $N$ bits of information per sample.
Real converters add noise and distortion, so fewer bits are *useful*. For a full-scale sine wave the ideal
quantisation noise is uniform on $[-q/2,q/2]$ with power $q^2/12$; with full-scale amplitude $A=2^{N}q/2$:
$$\text{SNR}_{\text{ideal}}=\frac{A^2/2}{q^2/12}=\frac{3}{2}\,2^{2N}\;\Rightarrow\;
10\log_{10}\text{SNR}=6.02N+1.76\ \text{dB}.$$
Inverting with the **measured** SINAD gives the **effective number of bits**
$$\text{ENOB}=\frac{\text{SINAD}_{\text{dB}}-1.76}{6.02}.$$
Below: a 12-bit ADC with extra input noise of $0.8$ LSB rms. We estimate ENOB two ways: from the SINAD of a
sine test, and from the entropy view (the code histogram of a uniform ramp still has about $N$ bits of entropy, but
noise adds entropy that is *not* information about the input, so entropy alone overstates the resolution).
"""),
    code(r"""
N = 12; q = 2.0 / 2**N                       # +/- 1 V full scale
n_s = 2**14; k_cyc = 127                      # coherent sampling: prime number of cycles
tt = np.arange(n_s)
x_sine = 0.999 * np.sin(2 * np.pi * k_cyc * tt / n_s)
def adc(x, noise_lsb):
    xn = x + rng.normal(0, noise_lsb * q, x.size)
    return np.clip(np.round(xn / q), -2**(N - 1), 2**(N - 1) - 1)
for noise_lsb in [0.0, 0.8]:
    codes = adc(x_sine, noise_lsb) * q
    a_fit = np.linalg.lstsq(np.column_stack([np.sin(2 * np.pi * k_cyc * tt / n_s), np.cos(2 * np.pi * k_cyc * tt / n_s),
                                             np.ones(n_s)]), codes, rcond=None)[0]
    fitted = np.column_stack([np.sin(2 * np.pi * k_cyc * tt / n_s), np.cos(2 * np.pi * k_cyc * tt / n_s), np.ones(n_s)]) @ a_fit
    sinad = 10 * np.log10(np.mean((fitted - a_fit[2])**2) / np.mean((codes - fitted)**2))
    ramp_codes = adc(rng.uniform(-1, 1, 200000), noise_lsb)
    _, cnt = np.unique(ramp_codes, return_counts=True)
    print(f"noise {noise_lsb:.1f} LSB: SINAD = {sinad:6.2f} dB -> ENOB = {(sinad - 1.76) / 6.02:5.2f} bits;"
          f" output-code entropy (uniform input) = {entropy(cnt / cnt.sum()):.3f} bits")
"""),
    md(r"""
Lesson from the numbers: the output entropy stays near 12 bits even with noise (noise just reshuffles codes), but
ENOB drops by about 1.5 bits. What matters is the **mutual information between input and output**, not the entropy of the
output alone, which is the same distinction as $H(Y)$ vs $I(X;Y)$ above.

## 4 Where it is used in ML

| Concept | Where you meet it |
|---|---|
| Cross-entropy / log loss | logistic regression (m09), every Keras classifier (`binary_crossentropy`, `categorical_crossentropy`), calibration checks |
| KL divergence | VAE loss term (m36), knowledge distillation, t-SNE objective (m24), drift monitoring between lots |
| Entropy / information gain | decision-tree splits (m15), random forest and boosting (m16, m17) |
| Mutual information | feature selection (`mutual_info_classif`), ICA (m23) |
| Perplexity | language models and Transformers (m35); also a t-SNE parameter (m24) |

Practical notes: always clip predicted probabilities away from 0 and 1 (`np.clip(p, 1e-15, 1 - 1e-15)`) before
taking logs; sklearn and Keras do it internally. Keras' `from_logits=True` computes the loss from $z$ directly, which is
numerically safer than applying a sigmoid first.

**What this lesson does not show:** differential entropy of continuous variables (it can be negative and depends on
units), and estimating MI for continuous features (sklearn uses a k-nearest-neighbour estimator that has its own bias
and variance; compare against shuffled features).
"""),
]

TASKS = [
    (r"""
**Task 1 (surprise).** Write `surprise_bits(p)` returning $-\log_2 p$.
""",
     "def surprise_bits(p):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def surprise_bits(p):\n    return float(-np.log2(p))",
     "check_function(\"surprise_bits\", surprise_bits, [(0.5, 1.0), (0.25, 2.0), (1.0, 0.0), (0.01, np.log2(100))])"),
    (r"""
**Task 2 (entropy).** Write `my_entropy(p, base=2)` for a discrete distribution `p` (a list or array summing to 1).
Treat $0\log0$ as $0$.
""",
     "def my_entropy(p, base=2):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def my_entropy(p, base=2):\n    p = np.asarray(p, float)\n    p = p[p > 0]\n    return float(-(p * np.log(p)).sum() / np.log(base))",
     "check_function(\"my_entropy\", my_entropy, [(([0.5, 0.5],), 1.0), (([1.0, 0.0],), 0.0),\n"
     "    (([0.7, 0.2, 0.1],), stats.entropy([0.7, 0.2, 0.1], base=2)),\n"
     "    (([0.25] * 4, np.e), np.log(4))])"),
    (r"""
**Task 3 (yield entropy).** A line has 97 % yield. Store the entropy of one pass/fail outcome in bits in `H_yield`.
""",
     "H_yield = None  # YOUR CODE HERE",
     "H_yield = my_entropy([0.97, 0.03])",
     "check(\"H_yield\", H_yield, -(0.97 * np.log2(0.97) + 0.03 * np.log2(0.03)))"),
    (r"""
**Task 4 (conditional entropy and mutual information).** `counts` is a contingency table: rows = probe card
(A, B, C), columns = (pass, fail). Compute, in **bits**, `H_Y` = entropy of pass/fail, `H_Y_given_X` = conditional
entropy of pass/fail given the card, and `MI` = their difference.
""",
     "counts = np.array([[950, 50], [900, 100], [700, 300]])\n"
     "H_Y = None  # YOUR CODE HERE\nH_Y_given_X = None  # YOUR CODE HERE\nMI = None  # YOUR CODE HERE",
     "counts = np.array([[950, 50], [900, 100], [700, 300]])\npxy = counts / counts.sum()\npx = pxy.sum(axis=1)\n"
     "H_Y = my_entropy(pxy.sum(axis=0))\nH_Y_given_X = sum(px[i] * my_entropy(counts[i] / counts[i].sum()) for i in range(len(px)))\n"
     "MI = H_Y - H_Y_given_X",
     "mi_ref = mutual_info_score(None, None, contingency=counts) / np.log(2)\n"
     "py_ref = counts.sum(axis=0) / counts.sum()\n"
     "check(\"H_Y\", H_Y, stats.entropy(py_ref, base=2))\ncheck(\"MI\", MI, mi_ref, tol=1e-8)\n"
     "check(\"H_Y_given_X\", H_Y_given_X, stats.entropy(py_ref, base=2) - mi_ref, tol=1e-8)"),
    (r"""
**Task 5 (cross-entropy and KL).** Write `my_cross_entropy(p, q)` and `my_kl(p, q)`, both in **bits**
(skip terms where $p=0$).
""",
     "def my_cross_entropy(p, q):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n"
     "def my_kl(p, q):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def my_cross_entropy(p, q):\n    p = np.asarray(p, float); q = np.asarray(q, float)\n    m = p > 0\n    return float(-(p[m] * np.log2(q[m])).sum())\n\n"
     "def my_kl(p, q):\n    return my_cross_entropy(p, q) - my_entropy(p)",
     "p_t, q_t = [0.6, 0.3, 0.1], [0.4, 0.4, 0.2]\n"
     "check_function(\"my_kl\", my_kl, [((p_t, q_t), stats.entropy(p_t, q_t, base=2)), ((p_t, p_t), 0.0),\n"
     "                                ((q_t, p_t), stats.entropy(q_t, p_t, base=2))])\n"
     "check_function(\"my_cross_entropy\", my_cross_entropy,\n"
     "               [((p_t, q_t), stats.entropy(p_t, base=2) + stats.entropy(p_t, q_t, base=2)), (([1.0, 0.0], [0.5, 0.5]), 1.0)])"),
    (r"""
**Task 6 (asymmetry).** For `p = [0.98, 0.02]` (true) and `q = [0.5, 0.5]` (model), store
`kl_pq` $=D_{\mathrm{KL}}(p\|q)$, `kl_qp` $=D_{\mathrm{KL}}(q\|p)$ in bits, and the bool `pq_bigger` = whether `kl_pq > kl_qp`.
""",
     "p6, q6 = [0.98, 0.02], [0.5, 0.5]\nkl_pq = None  # YOUR CODE HERE\nkl_qp = None  # YOUR CODE HERE\npq_bigger = None  # YOUR CODE HERE",
     "p6, q6 = [0.98, 0.02], [0.5, 0.5]\nkl_pq = my_kl(p6, q6)\nkl_qp = my_kl(q6, p6)\npq_bigger = kl_pq > kl_qp",
     "check(\"kl_pq\", kl_pq, stats.entropy(p6, q6, base=2))\ncheck(\"kl_qp\", kl_qp, stats.entropy(q6, p6, base=2))\n"
     "check(\"pq_bigger\", pq_bigger, stats.entropy(p6, q6) > stats.entropy(q6, p6))"),
    (r"""
**Task 7 (binary cross-entropy loss).** Write `bce(y, p_hat)` = mean binary cross-entropy in **nats** (natural log),
clipping `p_hat` to $[10^{-15},1-10^{-15}]$ first. Also write `bce_grad_logit(y, z)` = $\sigma(z)-y$ element-wise.
""",
     "def bce(y, p_hat):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n"
     "def bce_grad_logit(y, z):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def bce(y, p_hat):\n    y = np.asarray(y, float); p = np.clip(np.asarray(p_hat, float), 1e-15, 1 - 1e-15)\n"
     "    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))\n\n"
     "def bce_grad_logit(y, z):\n    return 1 / (1 + np.exp(-np.asarray(z, float))) - np.asarray(y, float)",
     "r7 = np.random.default_rng(7)\ny7 = r7.integers(0, 2, 50); p7 = r7.uniform(0.01, 0.99, 50)\n"
     "check_function(\"bce\", bce, [((y7, p7), log_loss(y7, p7)), (([1, 0], [0.5, 0.5]), np.log(2))])\n"
     "z7 = np.array([-2.0, 0.0, 3.0]); y7b = np.array([1.0, 0.0, 1.0])\n"
     "h = 1e-6; num = [((lambda zz: -(yy * np.log(1 / (1 + np.exp(-zz))) + (1 - yy) * np.log(1 - 1 / (1 + np.exp(-zz)))))(zi + h)\n"
     "      - (lambda zz: -(yy * np.log(1 / (1 + np.exp(-zz))) + (1 - yy) * np.log(1 - 1 / (1 + np.exp(-zz)))))(zi - h)) / (2 * h)\n"
     "      for zi, yy in zip(z7, y7b)]   # central finite difference\n"
     "check_array(\"bce_grad_logit\", bce_grad_logit(y7b, z7), num, tol=1e-6)"),
    (r"""
**Task 8 (tree split: Gini vs entropy).** A node has 600 pass and 400 fail. A candidate split sends `[500, 100]`
left and `[100, 300]` right. Store the information gain in bits in `gain_entropy` and the Gini decrease in `gain_gini`.
""",
     "parent8, left8, right8 = np.array([600, 400]), np.array([500, 100]), np.array([100, 300])\n"
     "gain_entropy = None  # YOUR CODE HERE\ngain_gini = None  # YOUR CODE HERE",
     "parent8, left8, right8 = np.array([600, 400]), np.array([500, 100]), np.array([100, 300])\n"
     "def _gini(c):\n    p = c / c.sum(); return 1 - np.sum(p**2)\n"
     "def _gain(imp):\n    n = parent8.sum()\n    return imp(parent8) - left8.sum() / n * imp(left8) - right8.sum() / n * imp(right8)\n"
     "gain_entropy = _gain(lambda c: my_entropy(c / c.sum()))\ngain_gini = _gain(_gini)",
     "Hb = lambda c: stats.entropy(c, base=2)\n"
     "check(\"gain_entropy\", gain_entropy, Hb(parent8) - 0.6 * Hb(left8) - 0.4 * Hb(right8))\n"
     "G = lambda c: 1 - np.sum((c / c.sum())**2)\n"
     "check(\"gain_gini\", gain_gini, G(parent8) - 0.6 * G(left8) - 0.4 * G(right8))"),
    (r"""
**Task 9 (perplexity and ENOB).** (a) Store in `ppl` the perplexity $2^{H(p,q)}$ of model `q = [0.5, 0.25, 0.25]` on
truth `p = [0.7, 0.2, 0.1]`. (b) An ADC measures SINAD = 68.0 dB; store its effective number of bits in `enob`.
""",
     "ppl = None  # YOUR CODE HERE\nenob = None  # YOUR CODE HERE",
     "ppl = 2 ** my_cross_entropy([0.7, 0.2, 0.1], [0.5, 0.25, 0.25])\nenob = (68.0 - 1.76) / 6.02",
     "check(\"ppl\", ppl, 2 ** (0.7 * 1 + 0.2 * 2 + 0.1 * 2))\ncheck(\"enob\", enob, 66.24 / 6.02, tol=1e-9)"),
]


def build(kind: str):
    cells = [md(f"# m06 Information theory: {kind}\n\nWrite your code in the cells marked `# YOUR CODE HERE`, "
                "then run the check cell below it. Each check prints PASS or FAIL with a hint."),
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
