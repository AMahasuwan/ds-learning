"""Generate the m11 naive Bayes notebooks (lesson, assignment, solution) with nbformat.

Run: conda run -n ds_learning python scripts/make_m11.py
Idempotent: overwrites the three notebooks in modules/b1_linear/m11_naive_bayes/.
Follows the full 8-part model template (course/module_template.md); m07 is the reference style.
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

OUT = Path(__file__).resolve().parent.parent / "modules" / "b1_linear" / "m11_naive_bayes"
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}


def md(text: str):
    return new_markdown_cell(text.strip("\n"))


def code(text: str):
    return new_code_cell(text.strip("\n"))


SETUP_LESSON = r"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats, special
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB, CategoricalNB, ComplementNB
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss, confusion_matrix
from dslearn.data import failbin_tests, tester_log_keywords
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m11_naive_bayes")
use_style()
np.set_printoptions(precision=4, suppress=True)
pd.set_option("display.precision", 4)
"""

LESSON = []

# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m11 Naive Bayes: lesson

**Question the model answers:** *"Given these test results (or these words in the tester log), which failure bin is this device most likely in, and with what probability?"*

Naive Bayes is the simplest classifier that is honestly *probabilistic*: it builds a little model of how the data look **inside each class**, then turns it around with Bayes' rule (m03). It trains in one pass (counts and averages, no iterations), needs very little data, handles hundreds of features and many classes, and is often a surprisingly strong baseline. Its weakness is in its name: it *naively* assumes the features are independent inside each class, which makes its probabilities overconfident.

| Part | Content |
|---|---|
| 1 | How it thinks: prior x likelihood -> posterior, one feature at a time |
| 2 | The math: Bayes classifier, the conditional-independence assumption, MLE for Gaussian / multinomial / Bernoulli, Laplace smoothing, log space |
| 3 | Build it from scratch: Gaussian, multinomial and Bernoulli NB, matched against scikit-learn |
| 4 | Statistics: why it works anyway, double counting, generative vs discriminative (vs logistic regression), calibration |
| 5 | Data: distributions per class, transforms, counts vs binary, priors, missing values, mixed types |
| 6 | Library: `GaussianNB`, `MultinomialNB`, `BernoulliNB` (and `CategoricalNB`, `ComplementNB`), every parameter |
| 7 | Failure modes, each with a check you can run |
| 8 | Apply to test data: fail bin from three test results; root cause from tester-log keywords |

**Prerequisites:** m03 (Bayes' rule, conditional independence, Gaussian/multinomial distributions), m04 (MLE, priors), m06 (cross-entropy / log loss), m09 (logistic regression).

**References used in this module**
- Practical Statistics for Data Scientists (Bruce, Bruce & Gedeck, 2nd ed.) › Chapter 5. Classification › Naive Bayes / The Naive Solution › p.216 (the five-step naive algorithm and the conditional-independence formula).
- Practical Statistics for Data Scientists › Chapter 5 › Naive Bayes / The Naive Solution › p.217 (`MultinomialNB(alpha=0.01, fit_prior=True)` on one-hot predictors; `feature_log_prob_`).
- Practical Statistics for Data Scientists › Chapter 5 › Logistic Regression / Generalized Linear Models › p.230 (logistic regression as the discriminative comparison, see m09 / m10).
"""),
code(SETUP_LESSON)]

# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks

You have one test result, $x = \log_{10} I_{DDQ}$, and two bins: PASS and LEAK. From history you know:
- **the prior**: 70 % of the devices that reach this step pass, 30 % are LEAK;
- **the class-conditional densities** $p(x \mid \text{PASS})$ and $p(x \mid \text{LEAK})$: what $I_{DDQ}$ looks like *inside* each bin.

For a new device with reading $x$, Bayes' rule (m03) turns those around:
$$P(\text{LEAK}\mid x) = \frac{P(\text{LEAK})\,p(x\mid\text{LEAK})}{P(\text{PASS})\,p(x\mid\text{PASS}) + P(\text{LEAK})\,p(x\mid\text{LEAK})}.$$
The numerator is "how common is the bin" times "how typical is this reading for the bin". The denominator just makes the two posteriors add up to 1. The device goes to the bin with the larger posterior. The point where the two weighted curves cross is the **decision threshold**; notice how a rarer LEAK bin pushes the threshold towards higher currents.

That is the whole idea. "Naive" enters only when there are several features (Part 2): instead of modelling their joint shape inside each class, naive Bayes multiplies one curve per feature.
"""),
code(r"""
xs = np.linspace(-1.0, 2.2, 400)
prior = {"PASS": 0.7, "LEAK": 0.3}
dens = {"PASS": stats.norm(0.0, 0.25).pdf(xs), "LEAK": stats.norm(0.8, 0.35).pdf(xs)}
joint = {c: prior[c] * dens[c] for c in prior}
post_leak = joint["LEAK"] / (joint["PASS"] + joint["LEAK"])
thr = xs[np.argmax(post_leak > 0.5)]

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for c in prior:
    axes[0].plot(xs, dens[c], label=f"p(x | {c})")
    axes[1].plot(xs, joint[c], label=f"P({c}) p(x | {c})")
axes[0].set(title="1. what each bin looks like", xlabel="log10 Iddq (uA)", ylabel="density")
axes[1].axvline(thr, color="k", ls=":")
axes[1].set(title="2. weighted by the prior", xlabel="log10 Iddq (uA)")
axes[2].plot(xs, post_leak, color="C3")
axes[2].axhline(0.5, color="k", lw=0.8)
axes[2].axvline(thr, color="k", ls=":", label=f"threshold {thr:.2f}")
axes[2].set(title="3. posterior P(LEAK | x)", xlabel="log10 Iddq (uA)", ylabel="probability")
for ax in axes:
    ax.legend()
plt.tight_layout()
plt.show()
for p_leak in [0.3, 0.1, 0.01]:
    j_l = p_leak * dens["LEAK"]
    j_p = (1 - p_leak) * dens["PASS"]
    print(f"prior P(LEAK) = {p_leak:5.2f} -> threshold at log10 Iddq = {xs[np.argmax(j_l > j_p)]:.3f}")
"""),
]

# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math

### 2.1 Bayes' rule as a classifier

Classes $c \in \{1,\dots,K\}$, a feature vector $x = (x_1,\dots,x_p)$. Bayes' rule (m03):
$$P(y=c\mid x) = \frac{P(y=c)\,p(x\mid y=c)}{\sum_{k=1}^K P(y=k)\,p(x\mid y=k)} = \frac{\pi_c\,p(x\mid c)}{p(x)}.$$
The **Bayes classifier** picks $\hat y = \arg\max_c \pi_c\,p(x\mid c)$ (the denominator is the same for every class, so it does not change the argmax). If $\pi_c$ and $p(x\mid c)$ were *known*, this rule would have the smallest possible error rate of any classifier (the **Bayes error**; the 0-1 loss is minimised by picking the most probable class). Every generative classifier (naive Bayes, LDA/QDA in m12, Gaussian mixtures) is an attempt to *estimate* $p(x\mid c)$ well enough.

### 2.2 The problem: $p(x\mid c)$ in many dimensions

With $p = 30$ binary features, a full table of $p(x\mid c)$ has $2^{30}-1 \approx 10^9$ probabilities per class. With $p$ Gaussian features, a full covariance needs $p(p+1)/2$ numbers per class and enough data to estimate them. Either way, most combinations of $x$ never occur in the training set (Practical Statistics for Data Scientists › Ch. 5 › Naive Bayes › p.216 starts from exactly this: exact Bayes needs records that match the new one on *all* predictors, and there are rarely any).

### 2.3 The naive assumption: conditional independence

Assume the features are **independent given the class**:
$$p(x\mid c) = \prod_{j=1}^p p(x_j\mid c).$$
Then
$$P(y=c\mid x) = \frac{\pi_c\prod_j p(x_j\mid c)}{\sum_k \pi_k\prod_j p(x_j\mid k)},$$
which is the formula of Practical Statistics for Data Scientists › Ch. 5 › The Naive Solution › p.216. Each $p(x_j\mid c)$ is a 1-D distribution that is easy to estimate: $p$ binary features need only $p$ numbers per class instead of $2^p - 1$.

**Careful: conditional independence is not independence.** $I_{DDQ}$ and $f_{max}$ can be strongly correlated over *all* devices (leaky devices are also slow), because both depend on the class, yet be independent *within* each class. Naive Bayes only needs the second, weaker statement. It is violated when, inside a bin, two readings share a cause (e.g. both depend on the local supply drop).

### 2.4 Fitting = maximum likelihood, one class and one feature at a time

The log-likelihood of the training set factorises:
$$\ell = \sum_i \log\pi_{y_i} + \sum_i\sum_j \log p(x_{ij}\mid y_i).$$
Each piece can be maximised separately.

**Priors.** Maximise $\sum_c N_c\log\pi_c$ subject to $\sum_c\pi_c = 1$ (Lagrange multiplier $\lambda$): $N_c/\pi_c = \lambda \Rightarrow \hat\pi_c = N_c/N$, the class frequency.

**Gaussian NB** ($x_j$ continuous). $p(x_j\mid c) = \mathcal N(x_j;\mu_{jc},\sigma^2_{jc})$. Setting the derivatives of $\sum_{i:y_i=c}\log\mathcal N(x_{ij};\mu,\sigma^2)$ to zero (m04):
$$\hat\mu_{jc} = \frac{1}{N_c}\sum_{i:y_i=c}x_{ij}, \qquad \hat\sigma^2_{jc} = \frac{1}{N_c}\sum_{i:y_i=c}(x_{ij}-\hat\mu_{jc})^2 \quad(\text{divide by } N_c,\text{ the MLE}).$$

**Multinomial NB** ($x_j$ = count of word $j$ in a document of length $n_i = \sum_j x_{ij}$). Inside class $c$ every word is drawn from the same probabilities $\theta_{1c},\dots,\theta_{Vc}$ with $\sum_j\theta_{jc} = 1$:
$$p(x\mid c) = \frac{n!}{\prod_j x_j!}\prod_j \theta_{jc}^{x_j}\;\Rightarrow\;\log p(x\mid c) = \text{const} + \sum_j x_j\log\theta_{jc}.$$
Maximise $\sum_j N_{jc}\log\theta_{jc}$ with $N_{jc} = \sum_{i:y_i=c}x_{ij}$ (total count of word $j$ in class $c$) under $\sum_j\theta_{jc}=1$: the Lagrange condition gives $\hat\theta_{jc} = N_{jc}/\sum_k N_{kc}$, the word's share of all words in that class.

**Bernoulli NB** ($x_j \in \{0,1\}$: word present or not). $p(x_j\mid c) = p_{jc}^{x_j}(1-p_{jc})^{1-x_j}$ and $\hat p_{jc} = (\#\text{ class-}c\text{ rows with } x_j = 1)/N_c$. Unlike multinomial NB, an *absent* word also counts as evidence, through the factor $(1-p_{jc})$.
"""),
md(r"""
### 2.5 Laplace (additive) smoothing

If the word "fmax" never appeared in a "contact" log in training, $\hat\theta_{\text{fmax},\text{contact}} = 0$, and *any* future log containing "fmax" gets $P(\text{contact}\mid x) = 0$ exactly, however strongly the other words point to contact. One unseen word vetoes the class: the **zero-frequency problem**. The fix is to add a pseudo-count $\alpha$ to every cell:
$$\hat\theta_{jc} = \frac{N_{jc} + \alpha}{\sum_k N_{kc} + \alpha V}, \qquad \hat p_{jc} = \frac{N_{jc}^{(\text{docs})} + \alpha}{N_c + 2\alpha}.$$
$\alpha = 1$ is Laplace's "add one"; $0<\alpha<1$ is Lidstone smoothing. **Bayesian reading (m04):** with a Dirichlet($\alpha+1,\dots,\alpha+1$) prior on $\theta_c$, this is the posterior *mode* (MAP); with a Dirichlet($\alpha,\dots,\alpha$) prior it is the posterior *mean*. Either way it pulls rare-word estimates towards the uniform $1/V$, more strongly when the class has few words. For Gaussian NB the analogue is `var_smoothing`: a tiny variance added to every $\hat\sigma^2_{jc}$ so that a constant feature in one class does not divide by zero.

### 2.6 Working in log space

A product of 500 probabilities around $10^{-2}$ is $10^{-1000}$, below the smallest double ($\approx 10^{-308}$): it underflows to 0 for every class and the posterior becomes $0/0$. So all implementations add logs instead:
$$\log\big[\pi_c\,p(x\mid c)\big] = \log\pi_c + \sum_j\log p(x_j\mid c) =: J_c(x) \quad(\text{the joint log-likelihood}).$$
Normalising needs $\log\sum_k e^{J_k}$. Computing $e^{J_k}$ directly underflows again, so use the **log-sum-exp trick**: with $m = \max_k J_k$,
$$\log\sum_k e^{J_k} = m + \log\sum_k e^{J_k - m},$$
where every exponent is now $\le 0$ and the largest term is exactly $e^0 = 1$. Then $\log P(c\mid x) = J_c - \operatorname{LSE}(J)$.

### 2.7 What the decision boundary looks like

Take two classes and Gaussian NB. The log posterior odds are
$$\log\frac{P(1\mid x)}{P(0\mid x)} = \log\frac{\pi_1}{\pi_0} + \sum_j\Big[-\tfrac12\log\frac{\sigma^2_{j1}}{\sigma^2_{j0}} - \frac{(x_j-\mu_{j1})^2}{2\sigma^2_{j1}} + \frac{(x_j-\mu_{j0})^2}{2\sigma^2_{j0}}\Big].$$
That is **quadratic** in each $x_j$ (with no cross terms $x_jx_k$: the independence assumption), so the boundary is an axis-aligned conic. If the two classes share each variance, $\sigma^2_{j1} = \sigma^2_{j0} = \sigma^2_j$, the squares cancel:
$$\log\frac{P(1\mid x)}{P(0\mid x)} = \underbrace{\log\frac{\pi_1}{\pi_0} + \sum_j\frac{\mu_{j0}^2-\mu_{j1}^2}{2\sigma_j^2}}_{w_0} + \sum_j\underbrace{\frac{\mu_{j1}-\mu_{j0}}{\sigma_j^2}}_{w_j}\,x_j,$$
**exactly the logistic-regression form** $P(1\mid x) = \sigma(w_0 + w^\top x)$ of m09. The same holds for multinomial and Bernoulli NB (their log-likelihoods are linear in $x$). So NB and logistic regression describe the same family of boundaries; they differ in **how the weights are chosen** (Part 4.3).
"""),
code(r"""
# numerical check of 2.6: the naive product underflows, the log-sum-exp version does not
rng = np.random.default_rng(0)
logp = np.log(rng.uniform(0.005, 0.02, size=(3, 500)))      # 3 classes x 500 word probabilities in a long log
prod = np.exp(logp).prod(axis=1)
J = np.log([0.5, 0.3, 0.2]) + logp.sum(axis=1)
m = J.max()
lse = m + np.log(np.exp(J - m).sum())
print("direct products:", prod, "-> posterior", prod / prod.sum() if prod.sum() > 0 else "0/0 = undefined")
print("joint log-likelihoods J:", J.round(2))
print("posterior from log space:", np.exp(J - lse), "  same as scipy:", np.allclose(J - lse, J - special.logsumexp(J)))
"""),
]

# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy only)

### 3.1 Gaussian naive Bayes

The data: three test results per device and the final bin (PASS, LEAK, VREF). $I_{DDQ}$ is log-normal, so we use $\log_{10} I_{DDQ}$ (Part 5). Fitting is three `groupby`-style averages; prediction is Part 2.6. scikit-learn's `var_smoothing` adds $\epsilon = 10^{-9}\cdot\max_j \operatorname{Var}(x_j)$ to every variance; we do the same so the numbers match to machine precision.
"""),
code(r"""
df = failbin_tests(900, rho=0.0, seed=2)
X = np.column_stack([np.log10(df["iddq_ua"]), df["vref_mv"], df["fmax_mhz"]])
y = df["bin"].to_numpy()
feat = ["log10 Iddq", "Vref (mV)", "Fmax (MHz)"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)


def gnb_fit(X, y, var_smoothing=1e-9):
    classes = np.unique(y)
    eps = var_smoothing * np.var(X, axis=0).max()
    priors = np.array([np.mean(y == c) for c in classes])
    means = np.array([X[y == c].mean(axis=0) for c in classes])
    variances = np.array([X[y == c].var(axis=0) for c in classes]) + eps    # MLE: divide by N_c
    return {"classes": classes, "priors": priors, "means": means, "vars": variances}


def gnb_joint_log_lik(model, X):
    # J[i, c] = log pi_c + sum_j log N(x_ij; mu_jc, var_jc)
    X = np.atleast_2d(X)
    ll = -0.5 * (np.log(2 * np.pi * model["vars"])[None, :, :]
                 + (X[:, None, :] - model["means"][None, :, :]) ** 2 / model["vars"][None, :, :]).sum(axis=2)
    return np.log(model["priors"])[None, :] + ll


def nb_predict_proba(J):
    return np.exp(J - special.logsumexp(J, axis=1, keepdims=True))


gm = gnb_fit(X_tr, y_tr)
P_mine = nb_predict_proba(gnb_joint_log_lik(gm, X_te))
sk_g = GaussianNB().fit(X_tr, y_tr)
print("classes:", gm["classes"], " priors:", gm["priors"])
print(pd.DataFrame(gm["means"], index=gm["classes"], columns=feat))
print("means   == sklearn theta_:", np.allclose(gm["means"], sk_g.theta_))
print("vars    == sklearn var_  :", np.allclose(gm["vars"], sk_g.var_))
print("posterior == predict_proba:", np.allclose(P_mine, sk_g.predict_proba(X_te)))
print(f"test accuracy: {np.mean(gm['classes'][P_mine.argmax(1)] == y_te):.4f}  (sklearn {sk_g.score(X_te, y_te):.4f})")
"""),
md(r"""
### 3.2 Multinomial naive Bayes for tester-log keywords

Each row is one failing device; the columns count how often each of 12 keywords appears in its tester log; the label is the root cause an engineer assigned. The fit is a table of smoothed word shares per class (2.4 and 2.5).
"""),
code(r"""
Xw, vocab, yw = tester_log_keywords(600, seed=4)
Xw_tr, Xw_te, yw_tr, yw_te = train_test_split(Xw, yw, test_size=0.3, random_state=0, stratify=yw)


def mnb_fit(X, y, alpha=1.0):
    classes = np.unique(y)
    counts = np.array([X[y == c].sum(axis=0) for c in classes], dtype=float)     # N_jc
    theta = (counts + alpha) / (counts.sum(axis=1, keepdims=True) + alpha * X.shape[1])
    log_prior = np.log(np.array([np.mean(y == c) for c in classes]))
    return {"classes": classes, "log_prior": log_prior, "log_theta": np.log(theta), "counts": counts}


def mnb_joint_log_lik(model, X):
    return model["log_prior"][None, :] + np.asarray(X, dtype=float) @ model["log_theta"].T


mm = mnb_fit(Xw_tr, yw_tr, alpha=1.0)
sk_m = MultinomialNB(alpha=1.0).fit(Xw_tr, yw_tr)
print(pd.DataFrame(mm["counts"].astype(int), index=mm["classes"], columns=vocab))
print("log theta == feature_log_prob_:", np.allclose(mm["log_theta"], sk_m.feature_log_prob_))
print("log prior == class_log_prior_ :", np.allclose(mm["log_prior"], sk_m.class_log_prior_))
print("posterior == predict_proba    :", np.allclose(nb_predict_proba(mnb_joint_log_lik(mm, Xw_te)), sk_m.predict_proba(Xw_te)))
print(f"test accuracy {np.mean(mm['classes'][mnb_joint_log_lik(mm, Xw_te).argmax(1)] == yw_te):.4f}")
"""),
md(r"""
### 3.3 Bernoulli naive Bayes: present or absent

Same logs, but only "does the keyword appear at all". The joint log-likelihood is $\log\pi_c + \sum_j\big[x_j\log p_{jc} + (1-x_j)\log(1-p_{jc})\big]$, which we write as one matrix product plus a constant per class.
"""),
code(r"""
def bnb_fit(X, y, alpha=1.0, binarize=0.0):
    B = (np.asarray(X) > binarize).astype(float)
    classes = np.unique(y)
    n_c = np.array([np.sum(y == c) for c in classes], dtype=float)
    docs = np.array([B[y == c].sum(axis=0) for c in classes])
    p = (docs + alpha) / (n_c[:, None] + 2 * alpha)
    return {"classes": classes, "log_prior": np.log(n_c / n_c.sum()), "log_p": np.log(p), "log_1mp": np.log1p(-p),
            "binarize": binarize}


def bnb_joint_log_lik(model, X):
    B = (np.asarray(X) > model["binarize"]).astype(float)
    return model["log_prior"][None, :] + B @ (model["log_p"] - model["log_1mp"]).T + model["log_1mp"].sum(axis=1)[None, :]


bm = bnb_fit(Xw_tr, yw_tr)
sk_b = BernoulliNB(alpha=1.0, binarize=0.0).fit(Xw_tr, yw_tr)
print("log p == feature_log_prob_:", np.allclose(bm["log_p"], sk_b.feature_log_prob_))
print("posterior == predict_proba:", np.allclose(nb_predict_proba(bnb_joint_log_lik(bm, Xw_te)), sk_b.predict_proba(Xw_te)))
print(f"test accuracy: Bernoulli {sk_b.score(Xw_te, yw_te):.4f}  vs multinomial {sk_m.score(Xw_te, yw_te):.4f}")
"""),
md(r"""
### 3.4 Why smoothing matters, in numbers

Fit the multinomial model with (almost) no smoothing and score a log that contains one keyword never seen in its true class during training.
"""),
code(r"""
zero_cells = [(str(c), vocab[j]) for ci, c in enumerate(mm["classes"]) for j in range(len(vocab)) if mm["counts"][ci, j] == 0]
print("(class, keyword) pairs never seen in training:", zero_cells)
cls, word = zero_cells[0]
j0 = vocab.index(word)
row = mm["counts"][list(mm["classes"]).index(cls)]
doc = np.round(row / row.sum() * 6)
doc[j0] = 1
print("test log (counts):", {w: int(v) for w, v in zip(vocab, doc) if v > 0}, f"  <- a typical '{cls}' log plus one '{word}'")
for a in [1e-10, 0.01, 0.1, 1.0]:
    mod = MultinomialNB(alpha=a, force_alpha=True).fit(Xw_tr, yw_tr)
    print(f"alpha = {a:7.0e}: P(class | log) =", {str(c): round(float(p), 4) for c, p in zip(mod.classes_, mod.predict_proba(doc[None, :])[0])})
"""),
]

LESSON += [md(r"""
With $\alpha \approx 0$ the single unseen keyword sets $P(\text{true class}) = 0$: one word vetoes all the other evidence. Any $\alpha$ of 0.01 or more restores the sensible answer. Smoothing is not cosmetic.
""")]

# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. Statistics behind it

### 4.1 Why it works even when the assumption is false

The independence assumption is almost never exactly true. Naive Bayes still classifies well in many problems because:

1. **Classification only needs the argmax.** The estimated $P(c\mid x)$ can be badly off (too close to 0 or 1) while the *ranking* of the classes is still right. Zero-one loss forgives wrong probabilities as long as the right class stays on top.
2. **Low variance.** Gaussian NB with $p$ features and $K$ classes estimates $2pK + K - 1$ numbers; a full-covariance model (QDA, m12) needs $K\big(p + p(p+1)/2\big) + K - 1$. With little data the simpler, biased model often wins (bias-variance trade-off, m07).
3. **Dependencies often cancel.** If two features are correlated *in the same way in every class*, the double counting inflates the evidence for each class by a similar amount.

**Where it hurts: double counting.** Feed the same information twice and NB counts it twice. Below we copy $\log_{10} I_{DDQ}$ $k$ times. A correct model would not change at all (the copies carry no new information). NB's accuracy changes only a little, but its **log loss** (m06: the cross-entropy of the predicted probabilities) gets much worse: the probabilities are pushed towards 0 and 1.
"""),
code(r"""
rows = []
for k in [1, 2, 4, 8]:
    Xk_tr = np.column_stack([np.repeat(X_tr[:, :1], k, axis=1), X_tr[:, 1:]])
    Xk_te = np.column_stack([np.repeat(X_te[:, :1], k, axis=1), X_te[:, 1:]])
    g = GaussianNB().fit(Xk_tr, y_tr)
    P = g.predict_proba(Xk_te)
    rows.append({"copies of log10 Iddq": k, "accuracy": g.score(Xk_te, y_te), "log loss": log_loss(y_te, P, labels=g.classes_),
                 "share of P > 0.99": np.mean(P.max(1) > 0.99)})
print(pd.DataFrame(rows))
"""),
md(r"""
### 4.2 When correlation inside the classes hurts

`failbin_tests(rho=...)` sets the correlation between $\log_{10}I_{DDQ}$ and $V_{ref}$ *inside every bin*. At $\rho = 0$ NB's assumption is exactly true (each bin is a Gaussian with diagonal covariance), so NB is the correct model and should match QDA, which fits a full covariance per class. As $|\rho|$ grows, the true class shapes become tilted ellipses that NB cannot represent. Check: fit both on each data set and compare the test log loss and accuracy.
"""),
code(r"""
rows = []
for rho in [0.0, 0.5, 0.8, 0.95]:
    d = failbin_tests(1500, rho=rho, seed=3)
    Xr = np.column_stack([np.log10(d["iddq_ua"]), d["vref_mv"], d["fmax_mhz"]])
    a_tr, a_te, b_tr, b_te = train_test_split(Xr, d["bin"].to_numpy(), test_size=0.4, random_state=0, stratify=d["bin"])
    for name, mdl in [("GaussianNB", GaussianNB()), ("QDA (full covariance)", QuadraticDiscriminantAnalysis()),
                      ("logistic regression", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)))]:
        mdl.fit(a_tr, b_tr)
        rows.append({"rho": rho, "model": name, "accuracy": mdl.score(a_te, b_te), "log loss": log_loss(b_te, mdl.predict_proba(a_te))})
tab_rho = pd.DataFrame(rows).pivot(index="rho", columns="model")
print("test accuracy\n", tab_rho["accuracy"].round(4).to_string(), "\n\ntest log loss\n", tab_rho["log loss"].round(4).to_string())
"""),
md(r"""
### 4.3 Generative vs discriminative: naive Bayes vs logistic regression

Part 2.7 showed that NB with shared variances and logistic regression (m09) produce the **same family** of boundaries, linear log-odds. They choose the weights differently:

| | Naive Bayes (generative) | Logistic regression (discriminative) |
|---|---|---|
| models | $p(x\mid c)$ and $P(c)$, then Bayes' rule | $P(c\mid x)$ directly |
| fit | closed form: means, variances, counts | iterative: maximise the conditional likelihood $\sum\log P(y_i\mid x_i)$ |
| uses the assumption | yes: weights come from per-feature estimates | no: weights adjust for correlated features |
| small $n$ | converges fast (needs about $\log p$ samples per class, Ng & Jordan 2002) | needs more data (about $p$) |
| large $n$ | stuck at its bias if features are dependent | reaches the best linear boundary |
| missing features | drop that factor from the product | needs imputation |
| probabilities | often overconfident | usually well calibrated |

Check: a **learning curve**. Train both models on growing subsets of correlated data ($\rho = 0.8$) and measure test error, averaged over repeated draws. Expect NB to be better (or level) with very few devices and logistic regression to pull ahead as $n$ grows.
"""),
code(r"""
pool = failbin_tests(6000, rho=0.8, seed=11)
Xp = np.column_stack([np.log10(pool["iddq_ua"]), pool["vref_mv"], pool["fmax_mhz"]])
yp = pool["bin"].to_numpy()
Xp_test, yp_test = Xp[4000:], yp[4000:]
sizes = [12, 20, 40, 80, 160, 400, 1000, 4000]
curve = {"GaussianNB": [], "logistic regression": []}
rng_lc = np.random.default_rng(0)
for n_tr in sizes:
    errs = {k: [] for k in curve}
    for rep in range(20 if n_tr < 1000 else 3):
        idx = rng_lc.choice(4000, n_tr, replace=False)
        if len(np.unique(yp[idx])) < 3:
            continue
        errs["GaussianNB"].append(1 - GaussianNB().fit(Xp[idx], yp[idx]).score(Xp_test, yp_test))
        lr_m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xp[idx], yp[idx])
        errs["logistic regression"].append(1 - lr_m.score(Xp_test, yp_test))
    for k in curve:
        curve[k].append(np.mean(errs[k]))
fig, ax = new_figure("Learning curve, rho = 0.8 (mean of repeated draws)", "training devices n", "test error rate")
for k, v in curve.items():
    ax.semilogx(sizes, v, "o-", label=k)
ax.legend()
plt.show()
print(pd.DataFrame(curve, index=sizes).round(4))
"""),
md(r"""
### 4.4 Calibration: can you trust the probability?

A classifier is **calibrated** if, among all devices it gives $P(\text{LEAK}) = 0.8$, about 80 % really are LEAK. For an automatic disposition ("scrap if $P(\text{LEAK}) > 0.9$") calibration matters as much as accuracy. Checks:

- **Reliability diagram:** bin the predicted probabilities, plot the observed frequency per bin against the mean prediction; a calibrated model lies on the diagonal. NB typically gives an S-shape: too many predictions near 0 and 1.
- **Brier score** $\frac1n\sum(\hat p_i - y_i)^2$ and **log loss**: both reward calibrated, sharp probabilities (lower is better).
- **Fix:** `CalibratedClassifierCV(GaussianNB(), method="isotonic" or "sigmoid", cv=5)` learns a monotone map from the raw score to a calibrated probability on held-out folds. It keeps the ranking (and almost the accuracy) and repairs the *probabilities*, but it cannot repair a wrong *ranking*: when NB's errors come from the tilted class shapes (here $\rho = 0.8$), calibration gains little and the honest fix is a model that sees the correlation (logistic regression, QDA in m12). Use `"sigmoid"` (Platt scaling) for small data, `"isotonic"` for a few thousand rows or more.
"""),
code(r"""
cal_d = failbin_tests(4000, rho=0.8, seed=21)
Xc = np.column_stack([np.log10(cal_d["iddq_ua"]), cal_d["vref_mv"], cal_d["fmax_mhz"]])
c_tr, c_te, d_tr, d_te = train_test_split(Xc, cal_d["bin"].to_numpy(), test_size=0.5, random_state=0, stratify=cal_d["bin"])
models = {"GaussianNB": GaussianNB(),
          "GaussianNB + isotonic": CalibratedClassifierCV(GaussianNB(), method="isotonic", cv=5),
          "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))}
fig, ax = new_figure("Reliability diagram: LEAK vs rest (rho = 0.8)", "mean predicted P(LEAK)", "observed share of LEAK")
ax.plot([0, 1], [0, 1], "k:", label="perfect calibration")
rows = []
for name, mdl in models.items():
    mdl.fit(c_tr, d_tr)
    p_leak = mdl.predict_proba(c_te)[:, list(mdl.classes_).index("LEAK")]
    frac, mean_pred = calibration_curve(d_te == "LEAK", p_leak, n_bins=10, strategy="quantile")
    ax.plot(mean_pred, frac, "o-", label=name)
    rows.append({"model": name, "accuracy": mdl.score(c_te, d_te), "Brier (LEAK)": brier_score_loss(d_te == "LEAK", p_leak),
                 "log loss": log_loss(d_te, mdl.predict_proba(c_te))})
ax.legend()
plt.show()
print(pd.DataFrame(rows).set_index("model").round(4))
"""),
md(r"""
### 4.5 Explaining one prediction

Because the joint log-likelihood is a *sum* over features, NB explains itself: the log posterior odds of LEAK vs PASS for one device split exactly into a prior term plus one term per feature, $\log\frac{p(x_j\mid\text{LEAK})}{p(x_j\mid\text{PASS})}$. Positive terms push towards LEAK. This is the same additive "weight of evidence" idea as the coefficients times inputs of logistic regression.
"""),
code(r"""
i0 = int(np.flatnonzero(y_te == "LEAK")[0])
x0 = X_te[i0]
ci_l, ci_p = list(gm["classes"]).index("LEAK"), list(gm["classes"]).index("PASS")
per_feat = (stats.norm.logpdf(x0, gm["means"][ci_l], np.sqrt(gm["vars"][ci_l]))
            - stats.norm.logpdf(x0, gm["means"][ci_p], np.sqrt(gm["vars"][ci_p])))
prior_term = np.log(gm["priors"][ci_l] / gm["priors"][ci_p])
print(pd.Series(np.r_[prior_term, per_feat], index=["prior"] + feat).round(3))
J0 = gnb_joint_log_lik(gm, x0)[0]
print("sum of terms:", round(prior_term + per_feat.sum(), 6), "  = J_LEAK - J_PASS:", round(J0[ci_l] - J0[ci_p], 6))
"""),
]

# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data: what naive Bayes needs and how to prepare it

| Feature type | Variant | Preparation |
|---|---|---|
| continuous, roughly normal *inside each class* | `GaussianNB` | transform skewed readings first: $\log I_{DDQ}$, $\log$ leakage, $\log$ resistance ratio |
| counts (words, events, fail counts per pattern) | `MultinomialNB` | non-negative; raw counts or TF-IDF; no scaling, no centring (negative values are rejected) |
| binary (present / absent, pass / fail per test) | `BernoulliNB` | 0/1 or set `binarize` to a threshold |
| categorical (tester ID, lot, handler site) | `CategoricalNB` | integer-encode with `OrdinalEncoder`; one-hot + `MultinomialNB` also works (Practical Statistics for Data Scientists › Ch. 5 › p.217) |
| mixed | fit one NB per type, then add their joint log-likelihoods and subtract the duplicated log prior | see the code below |

- **Scaling does not matter for Gaussian NB.** Each feature gets its own mean and variance, so $x \to ax + b$ changes nothing (checked below). This is unlike kNN or SVM.
- **Shape matters.** Gaussian NB uses one bell curve per feature and class. A bimodal or heavy-tailed feature (e.g. raw $I_{DDQ}$ with a long right tail) is badly modelled; transform it, or bin it and use `CategoricalNB`.
- **Missing values:** in theory NB can simply leave the missing feature's factor out of the product (it marginalises exactly). scikit-learn does not support NaN, so either impute (median per class is *not* allowed at prediction time: the class is unknown) or implement the skip yourself with the from-scratch code.
- **Class imbalance and priors:** the fitted prior $\hat\pi_c$ is the training frequency. If production has a different mix (a new lot with more LEAK), pass `priors=` (Gaussian) or `class_prior=` (multinomial/Bernoulli) with the expected mix, or move the decision threshold (Part 1).
- **Size:** works with a few dozen rows per class; each class needs at least 2 rows (a variance).
- **No leakage:** features must be available at decision time (do not use a retest result to predict the first-pass bin).
"""),
code(r"""
X_scaled_tr = X_tr * np.array([10.0, 0.001, 3.0]) + np.array([5.0, -1.0, 100.0])
X_scaled_te = X_te * np.array([10.0, 0.001, 3.0]) + np.array([5.0, -1.0, 100.0])
P_a = GaussianNB(var_smoothing=0.0).fit(X_tr, y_tr).predict_proba(X_te)
P_b = GaussianNB(var_smoothing=0.0).fit(X_scaled_tr, y_tr).predict_proba(X_scaled_te)
print("Gaussian NB unchanged by per-feature linear rescaling (var_smoothing=0):", np.allclose(P_a, P_b, atol=1e-9))
print("(with the default var_smoothing the tiny epsilon depends on the largest feature variance, so tiny differences appear:",
      f"max |dP| = {np.abs(GaussianNB().fit(X_tr, y_tr).predict_proba(X_te) - GaussianNB().fit(X_scaled_tr, y_tr).predict_proba(X_scaled_te)).max():.2e})")

raw_tr = np.column_stack([10 ** X_tr[:, 0], X_tr[:, 1:]])
raw_te = np.column_stack([10 ** X_te[:, 0], X_te[:, 1:]])
print(f"accuracy with raw Iddq (skewed) {GaussianNB().fit(raw_tr, y_tr).score(raw_te, y_te):.4f}"
      f"  vs log10 Iddq {GaussianNB().fit(X_tr, y_tr).score(X_te, y_te):.4f}")
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for c in np.unique(y_tr):
    axes[0].hist(raw_tr[y_tr == c, 0], bins=40, alpha=0.5, label=c)
    axes[1].hist(X_tr[y_tr == c, 0], bins=40, alpha=0.5, label=c)
axes[0].set(title="raw Iddq: skewed inside each bin", xlabel="Iddq (uA)")
axes[1].set(title="log10 Iddq: close to normal", xlabel="log10 Iddq")
axes[0].legend()
plt.tight_layout()
plt.show()
"""),
md(r"""
**Mixed feature types.** Suppose each device has the three continuous readings *and* a tester log. Under the naive assumption the two blocks are independent given the class, so their log-likelihoods add. Each fitted model includes the log prior once, so subtract one copy.
"""),
code(r"""
rng_mix = np.random.default_rng(5)
n_mix = len(y)
Xw_mix = np.zeros((n_mix, len(vocab)), dtype=int)
word_p = {"PASS": np.r_[np.ones(4), 0.2 * np.ones(8)], "LEAK": np.r_[np.ones(4), 3 * np.ones(4), 0.2 * np.ones(4)],
          "VREF": np.r_[np.ones(4), 0.2 * np.ones(4), 3 * np.ones(4)]}
for i, c in enumerate(y):
    Xw_mix[i] = rng_mix.multinomial(2, word_p[c] / word_p[c].sum())
idx_tr, idx_te = train_test_split(np.arange(n_mix), test_size=0.3, random_state=0, stratify=y)
g_part = GaussianNB().fit(X[idx_tr], y[idx_tr])
m_part = MultinomialNB().fit(Xw_mix[idx_tr], y[idx_tr])
J_mix = (g_part.predict_joint_log_proba(X[idx_te]) + m_part.predict_joint_log_proba(Xw_mix[idx_te])
         - np.log(g_part.class_prior_)[None, :])
print(f"accuracy: Gaussian block {g_part.score(X[idx_te], y[idx_te]):.4f}, word block {m_part.score(Xw_mix[idx_te], y[idx_te]):.4f}, "
      f"combined {np.mean(g_part.classes_[J_mix.argmax(1)] == y[idx_te]):.4f}")
"""),
]

# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library versions: scikit-learn

All naive Bayes classes share `fit`, `partial_fit` (stream data in batches: NB's sufficient statistics are just sums), `predict`, `predict_proba`, `predict_log_proba` and `predict_joint_log_proba` (the $J_c(x)$ of Part 2.6), plus `classes_`, `class_count_` and `class_prior_` or `class_log_prior_`.

### 6.1 `GaussianNB(priors=None, var_smoothing=1e-9)`

| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `priors` | class probabilities to use instead of the training frequencies | `None`; the production mix if it differs from training | the prior moves every threshold (Part 1) |
| `var_smoothing` | adds $\epsilon = $ `var_smoothing` $\times$ (largest feature variance) to every variance | `1e-9` (default) | only prevents division by zero; tune on a log scale (1e-9 ... 1e-1) by CV only if a class has near-constant features |

Fitted: `theta_` (means, classes x features), `var_` (variances), `epsilon_`, `class_prior_`, `class_count_`.

### 6.2 `MultinomialNB(alpha=1.0, force_alpha=True, fit_prior=True, class_prior=None)`

| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `alpha` | pseudo-count added to every (word, class) cell (Part 2.5) | `1.0` to start, tune 0.01-2 by CV | 1 is safe for small vocabularies; large vocabularies often prefer 0.01-0.1 (Practical Statistics for Data Scientists › Ch. 5 › p.217 uses 0.01) |
| `force_alpha` | keep a very small `alpha` instead of raising it to 1e-10 | `True` (default from 1.4) | so the value you set is the value used |
| `fit_prior` | learn class priors from the data | `True` | `False` = uniform priors, useful when training classes were deliberately balanced |
| `class_prior` | fixed priors | `None` or the production mix | overrides `fit_prior` |

Fitted: `feature_count_` ($N_{jc}$), `feature_log_prob_` ($\log\hat\theta_{jc}$), `class_log_prior_`.

### 6.3 `BernoulliNB(alpha=1.0, force_alpha=True, binarize=0.0, fit_prior=True, class_prior=None)`

| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `alpha` | pseudo-count: $(N_{jc}+\alpha)/(N_c+2\alpha)$ | `1.0` | as above |
| `binarize` | threshold: $x > $ `binarize` becomes 1 | `0.0` for counts (present / absent); `None` if $X$ is already 0/1 | a wrong threshold silently throws information away |
| `fit_prior`, `class_prior` | as above | as above | |

Use Bernoulli for short documents and binary flags (absence is informative); multinomial for longer documents where repetition matters.

### 6.4 The other two

- `CategoricalNB(alpha=1.0, min_categories=None)`: each feature is a category code $0,\dots,m_j-1$ with its own smoothed frequency table per class. Set `min_categories` to the number of possible codes so that a code missing from training does not crash prediction.
- `ComplementNB(alpha=1.0, norm=False)`: multinomial NB that estimates each class from the words of all *other* classes; more stable with imbalanced text classes.
"""),
code(r"""
g6 = GaussianNB(priors=None, var_smoothing=1e-9).fit(X_tr, y_tr)
print("epsilon_ =", g6.epsilon_, " = 1e-9 x max feature variance =", 1e-9 * np.var(X_tr, axis=0).max())
print("joint log proba == from-scratch J:", np.allclose(g6.predict_joint_log_proba(X_te), gnb_joint_log_lik(gm, X_te)))
g_stream = GaussianNB()
for chunk in np.array_split(np.arange(len(y_tr)), 5):
    g_stream.partial_fit(X_tr[chunk], y_tr[chunk], classes=np.unique(y))
print("partial_fit in 5 batches == one fit:", np.allclose(g_stream.theta_, g6.theta_), np.allclose(g_stream.var_, g6.var_))
g_prior = GaussianNB(priors=[0.5, 0.25, 0.25]).fit(X_tr, y_tr)
print("predicted LEAK share with fitted priors", np.mean(g6.predict(X_te) == "LEAK").round(4),
      "| with priors LEAK = 0.5:", np.mean(g_prior.predict(X_te) == "LEAK").round(4))

from sklearn.preprocessing import OrdinalEncoder
cat = pd.DataFrame({"site": np.where(y_tr == "LEAK", np.random.default_rng(1).choice(["s0", "s1", "s2", "s3"], y_tr.size, p=[0.1, 0.1, 0.2, 0.6]),
                                     np.random.default_rng(2).choice(["s0", "s1", "s2", "s3"], y_tr.size))})
enc = OrdinalEncoder()
cnb = CategoricalNB(alpha=1.0, min_categories=4).fit(enc.fit_transform(cat), y_tr)
print("CategoricalNB P(site | class):\n", pd.DataFrame(np.exp(cnb.feature_log_prob_[0]), index=cnb.classes_, columns=enc.categories_[0]).round(3))
"""),
]

# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes, each with a check

| Failure | Symptom | Check | Fix |
|---|---|---|---|
| correlated / duplicated features | probabilities near 0 or 1, log loss poor | Part 4.1: correlation matrix *within each class*; compare log loss with logistic regression | drop or merge duplicates; use logistic regression / QDA |
| zero frequency | one feature vetoes a class | Part 3.4: count zero cells in `feature_count_` | `alpha` > 0 |
| non-Gaussian feature in GaussianNB | poor accuracy for one class | per-class histogram, Shapiro or KS test | transform, or bin + `CategoricalNB` |
| prior shift | predicted class mix differs from the real one | compare `predict` shares with the known production mix | `priors=` / `class_prior=` |
| far out-of-range reading | a value far from all classes goes to the widest class | flag devices whose $|z| > 4$ for every class | send to manual review, do not auto-bin |
| poor calibration | P = 0.99 wrong 10 % of the time | Part 4.4 reliability diagram, Brier | `CalibratedClassifierCV` |

### 7.1 A bimodal feature

Two speed grades share the PASS bin: $f_{max}$ inside PASS has two peaks. One Gaussian per class puts its mean between the peaks, where almost no PASS device lives.
"""),
code(r"""
rng7 = np.random.default_rng(7)
fm_pass = np.r_[rng7.normal(95, 2, 300), rng7.normal(115, 2, 300)]
fm_slow = rng7.normal(105, 2.5, 200)                 # a "SPEED" fail bin right between the grades
x7 = np.r_[fm_pass, fm_slow][:, None]
y7 = np.r_[["PASS"] * 600, ["SPEED"] * 200]
a_tr, a_te, b_tr, b_te = train_test_split(x7, y7, test_size=0.4, random_state=0, stratify=y7)
g7 = GaussianNB().fit(a_tr, b_tr)
bins7 = np.linspace(85, 125, 41)
c7 = CategoricalNB(min_categories=len(bins7) + 1).fit(np.digitize(a_tr, bins7), b_tr)
print(f"GaussianNB accuracy {g7.score(a_te, b_te):.4f}   binned + CategoricalNB {c7.score(np.digitize(a_te, bins7), b_te):.4f}")
print("Shapiro-Wilk p-value of Fmax inside PASS:", f"{stats.shapiro(a_tr[b_tr == 'PASS', 0]).pvalue:.2e}", "(tiny: not normal)")
fig, ax = new_figure("Fmax inside each bin vs the Gaussians NB assumes", "Fmax (MHz)", "density")
grid7 = np.linspace(85, 125, 300)
for k, c in enumerate(g7.classes_):
    ax.hist(a_tr[b_tr == c, 0], bins=40, density=True, alpha=0.4, color=f"C{k}", label=f"{c} data")
    ax.plot(grid7, stats.norm.pdf(grid7, g7.theta_[k, 0], np.sqrt(g7.var_[k, 0])), color=f"C{k}", label=f"{c} NB Gaussian")
ax.legend()
plt.show()
"""),
md(r"""
### 7.2 Out-of-range readings

A device with $V_{ref} = 1300$ mV is far from every bin. NB still returns a confident answer: the class whose Gaussian has the fattest tail in that direction wins. Check: compute the per-class $z$-scores and refuse to auto-bin when all of them are large.
"""),
code(r"""
odd = np.array([[0.0, 1300.0, 105.0]])
print("posterior for Vref = 1300 mV:", {str(c): round(float(p), 4) for c, p in zip(g6.classes_, g6.predict_proba(odd)[0])})
z_all = np.abs((odd[0] - g6.theta_) / np.sqrt(g6.var_)).max(axis=1)
print("largest |z| per class:", {str(c): round(float(z), 1) for c, z in zip(g6.classes_, z_all)}, "-> min over classes",
      round(float(z_all.min()), 1), "> 4: flag for manual review")
"""),
]

# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to test data

### 8.1 Fail bin from three test results

The 900 devices of Part 3 (bins PASS / LEAK / VREF). Questions: how good is NB per bin, which mistakes does it make, and how should the LEAK decision threshold move if shipping a leaky part costs 20 times more than scrapping a good one?
"""),
code(r"""
pred = g6.predict(X_te)
cm = pd.DataFrame(confusion_matrix(y_te, pred, labels=g6.classes_), index=[f"true {c}" for c in g6.classes_],
                  columns=[f"pred {c}" for c in g6.classes_])
print(cm)
print("recall per bin:", {str(c): round(float(r), 3) for c, r in zip(g6.classes_, np.diag(cm.to_numpy()) / cm.to_numpy().sum(1))})
p_leak = g6.predict_proba(X_te)[:, list(g6.classes_).index("LEAK")]
cost_ship, cost_scrap = 20.0, 1.0
thr_cost = cost_scrap / (cost_scrap + cost_ship)        # scrap when P(LEAK) * cost_ship > (1 - P(LEAK)) * cost_scrap
for name, t in [("argmax (about 0.5)", 0.5), (f"cost-based {thr_cost:.3f}", thr_cost)]:
    flag = p_leak > t
    print(f"threshold {name:22s}: LEAK caught {np.mean(flag[y_te == 'LEAK']):.3f}, good parts scrapped "
          f"{np.mean(flag[y_te != 'LEAK']):.3f}, total cost {cost_ship * np.sum(~flag & (y_te == 'LEAK')) + cost_scrap * np.sum(flag & (y_te != 'LEAK')):.0f}")
"""),
md(r"""
The cost-based threshold $t = \frac{C_{\text{scrap}}}{C_{\text{scrap}} + C_{\text{ship}}}$ is the Bayes decision with unequal costs: flag LEAK when the expected cost of shipping exceeds that of scrapping. It only works if the probabilities are calibrated (Part 4.4). Here $\rho = 0$, so NB is the right model and its probabilities can be trusted. Check the reliability diagram before applying this on real data.

### 8.2 Root cause from tester-log keywords

The multinomial model of Part 3.2. Which keywords drive each class? The log ratio $\log\hat\theta_{jc} - \log\hat\theta_{j,\text{other}}$ ranks the words by how much more often they appear in class $c$. Then classify new free-text messages with the same vocabulary.
"""),
code(r"""
from sklearn.feature_extraction.text import CountVectorizer

lp = sk_m.feature_log_prob_
for k, c in enumerate(sk_m.classes_):
    other = np.log(np.exp(np.delete(lp, k, axis=0)).mean(axis=0))
    top = np.argsort(lp[k] - other)[::-1][:3]
    print(f"{c:8s} top keywords:", [(vocab[j], round(float(lp[k, j] - other[j]), 2)) for j in top])

vec = CountVectorizer(vocabulary=vocab)
msgs = ["ERROR continuity open on pin 12, retest", "iddq overcurrent, vdd clamp tripped",
        "strobe fail at fmax, setup violation", "retest"]
P_msg = sk_m.predict_proba(vec.transform(msgs).toarray())
print(pd.DataFrame(P_msg, index=msgs, columns=sk_m.classes_).round(3))
"""),
md(r"""
The last message ("retest" alone) is the honest case: that word appears in every class, so the posterior stays close to the prior. A good disposition rule sends such logs to an engineer instead of auto-assigning them.

### What these results do and do not support

- NB is a strong, cheap baseline when the features are close to conditionally independent (here by construction at $\rho = 0$) and when data per class are few.
- It does **not** give trustworthy probabilities when features are correlated inside a class (Parts 4.1-4.4): use them for ranking, or calibrate, or switch to logistic regression.
- The keyword model knows only its 12 words. A new failure mode with new words will be forced into an old class: monitor the share of low-confidence logs.

**Summary of the module**
- Bayes' rule turns per-class models of the data into a classifier: posterior $\propto$ prior $\times$ likelihood.
- The naive assumption factorises the likelihood per feature: few parameters, closed-form fit, one pass.
- Gaussian (continuous), multinomial (counts), Bernoulli (binary): the same recipe with a different 1-D distribution.
- Always smooth ($\alpha$, `var_smoothing`) and always work in log space (log-sum-exp).
- NB and logistic regression share the linear log-odds form; NB wins with little data, logistic regression with correlated features and much data; NB's probabilities need a calibration check.

Now open `assignment.ipynb`.
"""),
]

# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = r"""
import numpy as np
import pandas as pd
from scipy import special
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss, brier_score_loss
from dslearn.data import failbin_tests, tester_log_keywords
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m11_naive_bayes")
df = failbin_tests(n=900, rho=0.0, seed=5)
X = np.column_stack([np.log10(df["iddq_ua"]), df["vref_mv"], df["fmax_mhz"]])
y = df["bin"].to_numpy()
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
Xw, vocab, yw = tester_log_keywords(n=600, seed=8)
Xw_tr, Xw_te, yw_tr, yw_te = train_test_split(Xw, yw, test_size=0.3, random_state=0, stratify=yw)
print(df.head(), "\nkeywords:", vocab)
"""

TASKS = [
    (r"""**Task 1 (log-sum-exp).** Write `logsumexp_rows(J)` returning, for a 2-D array `J`, the vector $\log\sum_c e^{J_{ic}}$ per row, computed stably with the max trick (Part 2.6). Do not call `scipy.special.logsumexp`.""",
     "def logsumexp_rows(J):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def logsumexp_rows(J):\n    J = np.atleast_2d(np.asarray(J, dtype=float))\n    m = J.max(axis=1, keepdims=True)\n    return (m + np.log(np.exp(J - m).sum(axis=1, keepdims=True)))[:, 0]",
     r"""_J = np.array([[-1000.0, -1001.0, -1003.0], [1.0, 2.0, 3.0]])
check_function("T1 logsumexp_rows", logsumexp_rows, [
    (_J, special.logsumexp(_J, axis=1)),
    (np.array([[0.0, 0.0]]), np.array([np.log(2.0)])),
])"""),
    (r"""**Task 2 (Gaussian NB fit).** Write `gnb_fit(X, y, var_smoothing=1e-9)` returning a dict with `classes` (sorted, `np.unique`), `priors`, `means` (classes x features), `vars` (MLE variances, divide by $N_c$, plus $\epsilon = $ `var_smoothing` $\times \max_j \operatorname{Var}(x_j)$ over all rows) (Parts 2.4 and 3.1).""",
     "def gnb_fit(X, y, var_smoothing=1e-9):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def gnb_fit(X, y, var_smoothing=1e-9):\n    X = np.asarray(X, dtype=float)\n    classes = np.unique(y)\n    eps = var_smoothing * np.var(X, axis=0).max()\n    return {'classes': classes,\n            'priors': np.array([np.mean(y == c) for c in classes]),\n            'means': np.array([X[y == c].mean(axis=0) for c in classes]),\n            'vars': np.array([X[y == c].var(axis=0) for c in classes]) + eps}\n\n\ngm = gnb_fit(X_tr, y_tr)",
     r"""_g = GaussianNB().fit(X_tr, y_tr)
check_array("T2 classes", gm["classes"], _g.classes_)
check_array("T2 priors", gm["priors"], _g.class_prior_)
check_array("T2 means", gm["means"], _g.theta_)
check_array("T2 vars", gm["vars"], _g.var_, tol=1e-9)"""),
    (r"""**Task 3 (Gaussian NB posterior).** Write `gnb_predict_proba(model, X)` returning the (n, K) posterior matrix: build $J_{ic} = \log\pi_c + \sum_j \log\mathcal N(x_{ij};\mu_{jc},\sigma^2_{jc})$ and normalise with your `logsumexp_rows`. Then store `acc_gnb` = test accuracy of the argmax on `X_te`.""",
     "def gnb_predict_proba(model, X):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nacc_gnb = None",
     "def gnb_predict_proba(model, X):\n    X = np.atleast_2d(np.asarray(X, dtype=float))\n    ll = -0.5 * (np.log(2 * np.pi * model['vars'])[None] + (X[:, None, :] - model['means'][None]) ** 2 / model['vars'][None]).sum(axis=2)\n    J = np.log(model['priors'])[None, :] + ll\n    return np.exp(J - logsumexp_rows(J)[:, None])\n\n\nacc_gnb = np.mean(gm['classes'][gnb_predict_proba(gm, X_te).argmax(axis=1)] == y_te)",
     r"""check_array("T3 gnb_predict_proba", gnb_predict_proba(gm, X_te), _g.predict_proba(X_te), tol=1e-8)
check("T3 acc_gnb", acc_gnb, _g.score(X_te, y_te))"""),
    (r"""**Task 4 (explain one device).** For the first test device (`X_te[0]`), compute `evidence` = the 3 per-feature log-likelihood ratios $\log\frac{p(x_j\mid\text{LEAK})}{p(x_j\mid\text{PASS})}$ and `log_odds_leak_pass` = $\log\frac{P(\text{LEAK}\mid x)}{P(\text{PASS}\mid x)}$ = log prior ratio + sum of the evidence (Part 4.5).""",
     "evidence = None    # YOUR CODE HERE\nlog_odds_leak_pass = None",
     "_x = X_te[0]\n_l, _p = list(gm['classes']).index('LEAK'), list(gm['classes']).index('PASS')\n\n\ndef _logn(x, m, v):\n    return -0.5 * (np.log(2 * np.pi * v) + (x - m) ** 2 / v)\n\n\nevidence = _logn(_x, gm['means'][_l], gm['vars'][_l]) - _logn(_x, gm['means'][_p], gm['vars'][_p])\nlog_odds_leak_pass = np.log(gm['priors'][_l] / gm['priors'][_p]) + evidence.sum()",
     r"""_P0 = _g.predict_log_proba(X_te[:1])[0]
_cl = list(_g.classes_)
_ev = (-0.5 * (np.log(2 * np.pi * _g.var_[_cl.index("LEAK")]) + (X_te[0] - _g.theta_[_cl.index("LEAK")]) ** 2 / _g.var_[_cl.index("LEAK")])
       + 0.5 * (np.log(2 * np.pi * _g.var_[_cl.index("PASS")]) + (X_te[0] - _g.theta_[_cl.index("PASS")]) ** 2 / _g.var_[_cl.index("PASS")]))
check_array("T4 evidence", evidence, _ev, tol=1e-8)
check("T4 log_odds_leak_pass", log_odds_leak_pass, _P0[_cl.index("LEAK")] - _P0[_cl.index("PASS")], tol=1e-8)"""),
    (r"""**Task 5 (multinomial NB fit).** From the keyword counts `Xw_tr`, `yw_tr`, compute `counts_w` = $N_{jc}$ (classes x words, classes sorted), `log_theta` = $\log\frac{N_{jc}+\alpha}{\sum_k N_{kc}+\alpha V}$ with $\alpha = 1$, and `log_prior_w` (Parts 2.4-2.5).""",
     "counts_w = None    # YOUR CODE HERE\nlog_theta = None\nlog_prior_w = None",
     "_cw = np.unique(yw_tr)\ncounts_w = np.array([Xw_tr[yw_tr == c].sum(axis=0) for c in _cw], dtype=float)\nlog_theta = np.log((counts_w + 1.0) / (counts_w.sum(axis=1, keepdims=True) + 1.0 * Xw_tr.shape[1]))\nlog_prior_w = np.log(np.array([np.mean(yw_tr == c) for c in _cw]))",
     r"""_m = MultinomialNB(alpha=1.0).fit(Xw_tr, yw_tr)
check_array("T5 counts_w", counts_w, _m.feature_count_)
check_array("T5 log_theta", log_theta, _m.feature_log_prob_, tol=1e-9)
check_array("T5 log_prior_w", log_prior_w, _m.class_log_prior_, tol=1e-9)"""),
    (r"""**Task 6 (multinomial posterior).** `P_w` = the (n, 3) posterior for `Xw_te`: $J = \log\pi + X\,\log\theta^\top$, normalised in log space. Also `acc_mnb` = test accuracy.""",
     "P_w = None         # YOUR CODE HERE\nacc_mnb = None",
     "_Jw = log_prior_w[None, :] + Xw_te @ log_theta.T\nP_w = np.exp(_Jw - logsumexp_rows(_Jw)[:, None])\nacc_mnb = np.mean(np.unique(yw_tr)[P_w.argmax(axis=1)] == yw_te)",
     r"""check_array("T6 P_w", P_w, _m.predict_proba(Xw_te), tol=1e-8)
check("T6 acc_mnb", acc_mnb, _m.score(Xw_te, yw_te))"""),
    (r"""**Task 7 (Bernoulli NB).** Binarise the counts ($x > 0$) and compute `log_p_bern` = $\log\frac{N^{docs}_{jc}+1}{N_c+2}$ (classes x words) and `acc_bnb` = test accuracy of the Bernoulli model, whose joint log-likelihood is $\log\pi_c + \sum_j[x_j\log p_{jc} + (1-x_j)\log(1-p_{jc})]$ (Part 3.3).""",
     "log_p_bern = None  # YOUR CODE HERE\nacc_bnb = None",
     "_B_tr = (Xw_tr > 0).astype(float)\n_B_te = (Xw_te > 0).astype(float)\n_cw = np.unique(yw_tr)\n_nc = np.array([np.sum(yw_tr == c) for c in _cw], dtype=float)\n_pb = (np.array([_B_tr[yw_tr == c].sum(axis=0) for c in _cw]) + 1.0) / (_nc[:, None] + 2.0)\nlog_p_bern = np.log(_pb)\n_Jb = np.log(_nc / _nc.sum())[None, :] + _B_te @ np.log(_pb).T + (1 - _B_te) @ np.log(1 - _pb).T\nacc_bnb = np.mean(_cw[_Jb.argmax(axis=1)] == yw_te)",
     r"""_b = BernoulliNB(alpha=1.0, binarize=0.0).fit(Xw_tr, yw_tr)
check_array("T7 log_p_bern", log_p_bern, _b.feature_log_prob_, tol=1e-9)
check("T7 acc_bnb", acc_bnb, _b.score(Xw_te, yw_te))"""),
    (r"""**Task 8 (zero-frequency problem).** `n_zero_cells` = number of (class, word) cells with $N_{jc} = 0$ in `counts_w`. Then fit `MultinomialNB(alpha=1e-10, force_alpha=True)` on the training data and store `min_prob_unsmoothed` = the smallest entry of its `predict_proba(Xw_te)` (it shows how unseen words force probabilities to about 0).""",
     "n_zero_cells = None   # YOUR CODE HERE\nmin_prob_unsmoothed = None",
     "n_zero_cells = int(np.sum(counts_w == 0))\nmin_prob_unsmoothed = MultinomialNB(alpha=1e-10, force_alpha=True).fit(Xw_tr, yw_tr).predict_proba(Xw_te).min()",
     r"""check("T8 n_zero_cells", n_zero_cells, int(np.sum(_m.feature_count_ == 0)))
check("T8 min_prob_unsmoothed", min_prob_unsmoothed,
      MultinomialNB(alpha=1e-10, force_alpha=True).fit(Xw_tr, yw_tr).predict_proba(Xw_te).min(), tol=1e-9)"""),
    (r"""**Task 9 (calibration metrics).** For the Gaussian NB of Task 3 on `X_te`, compute `logloss_gnb` (`sklearn.metrics.log_loss` with `labels=gm["classes"]`) and `brier_leak` = Brier score of $P(\text{LEAK})$ for the binary event "true bin is LEAK" (Part 4.4).""",
     "logloss_gnb = None   # YOUR CODE HERE\nbrier_leak = None",
     "_P = gnb_predict_proba(gm, X_te)\nlogloss_gnb = log_loss(y_te, _P, labels=gm['classes'])\nbrier_leak = brier_score_loss(y_te == 'LEAK', _P[:, list(gm['classes']).index('LEAK')])",
     r"""_Pg = _g.predict_proba(X_te)
check("T9 logloss_gnb", logloss_gnb, log_loss(y_te, _Pg, labels=_g.classes_), tol=1e-6)
check("T9 brier_leak", brier_leak, brier_score_loss(y_te == "LEAK", _Pg[:, list(_g.classes_).index("LEAK")]), tol=1e-6)"""),
    (r"""**Task 10 (when independence fails).** Generate `d9 = failbin_tests(n=2000, rho=0.9, seed=9)`, build the same 3 features (log10 Iddq, Vref, Fmax), split with `train_test_split(..., test_size=0.4, random_state=0, stratify=bin)`, and store the test log loss of `GaussianNB()` as `ll_nb_corr` and of `make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))` as `ll_lr_corr` (Part 4.2).""",
     "ll_nb_corr = None  # YOUR CODE HERE\nll_lr_corr = None",
     "d9 = failbin_tests(n=2000, rho=0.9, seed=9)\n_X9 = np.column_stack([np.log10(d9['iddq_ua']), d9['vref_mv'], d9['fmax_mhz']])\n_a, _b9, _c, _d = train_test_split(_X9, d9['bin'].to_numpy(), test_size=0.4, random_state=0, stratify=d9['bin'])\nll_nb_corr = log_loss(_d, GaussianNB().fit(_a, _c).predict_proba(_b9))\nll_lr_corr = log_loss(_d, make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(_a, _c).predict_proba(_b9))",
     r"""_d9 = failbin_tests(n=2000, rho=0.9, seed=9)
_X9r = np.column_stack([np.log10(_d9["iddq_ua"]), _d9["vref_mv"], _d9["fmax_mhz"]])
_A, _B, _C, _D = train_test_split(_X9r, _d9["bin"].to_numpy(), test_size=0.4, random_state=0, stratify=_d9["bin"])
_ll_nb = log_loss(_D, GaussianNB().fit(_A, _C).predict_proba(_B))
_ll_lr = log_loss(_D, make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(_A, _C).predict_proba(_B))
check("T10 ll_nb_corr", ll_nb_corr, _ll_nb, tol=1e-6)
check("T10 ll_lr_corr", ll_lr_corr, _ll_lr, tol=1e-4)"""),
    (r"""**Task 11 (classify one new device with a cost-based threshold).** A device reads Iddq = 2.5 uA, Vref = 1249.5 mV, Fmax = 102 MHz. Compute `p_leak_new` = its posterior $P(\text{LEAK})$ from your model `gm` (remember: log10 of Iddq), `bin_new` = the argmax bin (a string), and `scrap_new` = whether to scrap it when shipping a leaky part costs 20 and scrapping a good one costs 1 (scrap if `p_leak_new` > 1/21) (Part 8.1).""",
     "p_leak_new = None  # YOUR CODE HERE\nbin_new = None\nscrap_new = None",
     "_xn = np.array([[np.log10(2.5), 1249.5, 102.0]])\n_pn = gnb_predict_proba(gm, _xn)[0]\np_leak_new = _pn[list(gm['classes']).index('LEAK')]\nbin_new = str(gm['classes'][_pn.argmax()])\nscrap_new = bool(p_leak_new > 1 / 21)",
     r"""_pn_ref = _g.predict_proba(np.array([[np.log10(2.5), 1249.5, 102.0]]))[0]
check("T11 p_leak_new", p_leak_new, _pn_ref[list(_g.classes_).index("LEAK")], tol=1e-8)
check("T11 bin_new", bin_new, str(_g.classes_[_pn_ref.argmax()]))
check("T11 scrap_new", scrap_new, bool(_pn_ref[list(_g.classes_).index("LEAK")] > 1 / 21))"""),
    (r"""**Task 12 (interpretation).** Answer:
- `nb_better_when_correlated`: at $\rho = 0.9$, does naive Bayes have the lower log loss than logistic regression? (`True` / `False`, from Task 10)
- `smoothing_needed`: does the keyword data contain at least one zero (class, word) cell? (`True` / `False`)
- `scaling_changes_gnb`: does multiplying one feature by 1000 change Gaussian NB's predictions (ignore the tiny `var_smoothing`)? (`True` / `False`)
- `nb_models_directly`: which distribution does naive Bayes model directly, `"p(x|y)"` or `"p(y|x)"`?""",
     "nb_better_when_correlated = None   # YOUR CODE HERE\nsmoothing_needed = None\nscaling_changes_gnb = None\nnb_models_directly = None",
     "nb_better_when_correlated = bool(ll_nb_corr < ll_lr_corr)\nsmoothing_needed = bool(n_zero_cells > 0)\nscaling_changes_gnb = False\nnb_models_directly = 'p(x|y)'",
     r"""check("T12 nb_better_when_correlated", nb_better_when_correlated, bool(_ll_nb < _ll_lr))
check("T12 smoothing_needed", smoothing_needed, bool(np.sum(_m.feature_count_ == 0) > 0))
check("T12 scaling_changes_gnb", scaling_changes_gnb, False)
check("T12 nb_models_directly", nb_models_directly, "p(x|y)")"""),
]


def build(kind: str):
    head = (f"# m11 Naive Bayes: {kind}\n\n"
            "Data: 900 devices with three test results and their final bin (`X`, `y`, split into train/test), and "
            "600 tester logs as keyword counts with an engineer's root-cause label (`Xw`, `yw`). Write your code in "
            "the cells marked `# YOUR CODE HERE`, then run the check cell below it. Tasks build on each other: run "
            "them in order.")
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
