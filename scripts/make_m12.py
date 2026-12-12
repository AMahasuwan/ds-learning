"""Generate the m12 LDA / QDA notebooks (lesson, assignment, solution) with nbformat.

Run: conda run -n ds_learning python scripts/make_m12.py
Idempotent: overwrites the three notebooks in modules/b1_linear/m12_lda_qda/.
Follows the full 8-part model template (course/module_template.md); m07 is the reference module.
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

OUT = Path(__file__).resolve().parent.parent / "modules" / "b1_linear" / "m12_lda_qda"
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
from scipy import stats, linalg
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.covariance import ledoit_wolf, shrunk_covariance, MinCovDet
from sklearn.metrics import accuracy_score, log_loss
from dslearn.data import paired_parametrics
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m12_lda_qda")
use_style()
np.set_printoptions(precision=4, suppress=True)
pd.set_option("display.precision", 4)
"""

LESSON = []

# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m12 Linear and quadratic discriminant analysis (LDA / QDA): lesson

**Question the model answers:** *"Each class (good die, bad die, bin 3, ...) produces measurements that scatter like a cloud. Given the shape of every cloud, which cloud most likely produced this new point?"*

LDA and QDA are **generative** classifiers: instead of learning the boundary directly (logistic regression, m09), they learn a full probability model of each class, $p(x \mid k)$, and turn it into a decision with Bayes' rule. Naive Bayes (m11) did the same with independent features; LDA/QDA keep the **correlations** between features, which is exactly what matters when two parametrics track each other.

| Part | Content |
|---|---|
| 1 | How it thinks: one Gaussian cloud per class, Bayes' rule, a line (LDA) or a curve (QDA) |
| 2 | The math: multivariate Gaussian, discriminant functions, MLE of the parameters, Mahalanobis distance, Fisher's criterion and the eigenproblem |
| 3 | Build it from scratch in NumPy (LDA, QDA, Fisher directions) and match scikit-learn |
| 4 | Statistics: assumptions and how to check them (Box's M, $\chi^2$ Q-Q plot), parameter count and bias-variance, reading the weights, LDA vs logistic regression |
| 5 | Data: scaling, size vs dimension, shrinkage / regularised covariance, categorical inputs, missing values, outliers, priors |
| 6 | Library: `LinearDiscriminantAnalysis` and `QuadraticDiscriminantAnalysis`, every parameter |
| 7 | Failure modes, each with a check you can run |
| 8 | Apply to test data: good vs bad dies with two correlated parametrics; per-test limits vs Mahalanobis vs LDA/QDA |

**Prerequisites:** m01 (eigenvalues, inverse, determinant), m03 (multivariate Gaussian, Bayes' rule), m04 (maximum likelihood), m09 (logistic regression), m11 (naive Bayes).

**References used in this module**
- Practical Statistics for Data Scientists (Bruce, Bruce & Gedeck, 2nd ed.) › Chapter 5. Classification › Discriminant Analysis › p.219; › Discriminant Analysis / Covariance Matrix › p.220; › Discriminant Analysis / Fisher's Linear Discriminant › p.221; › Discriminant Analysis / A Simple Example › p.224.
- Practical Statistics for Data Scientists › Chapter 6. Statistical Machine Learning › K-Nearest Neighbors / Distance Metrics › p.260 (Mahalanobis distance).
"""),
code(SETUP_LESSON)]

# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks

Imagine two populations of dies measured on two tests. Each population forms a cloud: an ellipse-shaped scatter whose **centre** is the mean vector $\mu_k$ and whose **shape and tilt** are set by the covariance matrix $\Sigma_k$ (variances on the diagonal, covariances off it; Practical Statistics for Data Scientists › Ch. 5 › Covariance Matrix › p.220).

The model's reasoning for a new die $x$:
1. *How typical is $x$ of class 0?* Evaluate the class-0 Gaussian density at $x$: $p(x\mid 0)$.
2. *How typical of class 1?* $p(x \mid 1)$.
3. *How common is each class anyway?* The priors $\pi_0, \pi_1$ (e.g. 98 % good, 2 % bad).
4. Bayes' rule (m03): $P(k \mid x) \propto \pi_k\,p(x \mid k)$. Pick the class with the largest posterior.

The **boundary** is where the two posteriors are equal. Its shape follows from the covariances:
- **same** covariance for both classes (same ellipse shape, only shifted) → the boundary is a **straight line** (a hyperplane in more dimensions): **LDA**;
- **different** covariances → the boundary is a **curve** (ellipse, parabola or hyperbola): **QDA**.

Note: Practical Statistics for Data Scientists › Ch. 5 › A Simple Example › p.224 calls QDA "still a linear discriminant function"; the decision rule is in fact quadratic in $x$ (Part 2.3). What is true is that in many applications the difference in accuracy is small.
"""),
code(r"""
def gauss_logpdf(X, mu, S):
    # log density of a multivariate Gaussian N(mu, S) at every row of X
    D = np.atleast_2d(X) - mu
    _, logdet = np.linalg.slogdet(S)
    q = np.einsum("ij,jk,ik->i", D, np.linalg.inv(S), D)
    return -0.5 * (mu.size * np.log(2 * np.pi) + logdet + q)


def ellipse_xy(mu, S, nsig=2.0, n=200):
    # points on the nsig-Mahalanobis ellipse of N(mu, S): mu + U sqrt(Lambda) * circle
    vals, vecs = np.linalg.eigh(S)
    t = np.linspace(0, 2 * np.pi, n)
    circle = np.stack([np.cos(t), np.sin(t)])
    return (mu[:, None] + vecs @ (nsig * np.sqrt(vals)[:, None] * circle)).T


mu0, mu1 = np.array([0.0, 0.0]), np.array([2.0, 1.0])
S_shared = np.array([[1.0, 0.6], [0.6, 1.0]])
S1_other = np.array([[2.5, -0.6], [-0.6, 0.4]])
rng = np.random.default_rng(0)
g1, g2 = np.meshgrid(np.linspace(-4, 6, 300), np.linspace(-4, 5, 300))
G = np.column_stack([g1.ravel(), g2.ravel()])
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, S1, name in zip(axes, [S_shared, S1_other], ["same covariance: LDA line", "different covariance: QDA curve"]):
    A0 = rng.multivariate_normal(mu0, S_shared, 200)
    A1 = rng.multivariate_normal(mu1, S1, 200)
    post1 = 1 / (1 + np.exp(gauss_logpdf(G, mu0, S_shared) - gauss_logpdf(G, mu1, S1)))   # equal priors
    ax.contourf(g1, g2, post1.reshape(g1.shape), levels=20, cmap="RdBu_r", alpha=0.35)
    ax.contour(g1, g2, post1.reshape(g1.shape), levels=[0.5], colors="k", linewidths=2)
    ax.scatter(*A0.T, s=8, label="class 0")
    ax.scatter(*A1.T, s=8, label="class 1")
    for m, S, c in [(mu0, S_shared, "C0"), (mu1, S1, "C1")]:
        ax.plot(*ellipse_xy(m, S).T, color=c, lw=2)
    ax.set_title(name + " (colour = P(class 1 | x))")
    ax.set_xlabel("test 1")
    ax.set_ylabel("test 2")
    ax.legend()
plt.tight_layout()
plt.show()
"""),
md(r"""
**Key idea to keep:** LDA/QDA never search for a boundary. They estimate *means, covariances and priors* (simple averages), and the boundary falls out of Bayes' rule. That makes them fast, closed-form, and very data-efficient when the Gaussian picture is right.
""")]

# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math, step by step

**Notation.** $n$ observations, $p$ features, $K$ classes labelled $k = 1..K$, $n_k$ observations in class $k$. Model: $x \mid y=k \sim \mathcal N(\mu_k, \Sigma_k)$ and $P(y = k) = \pi_k$.

### 2.1 The multivariate Gaussian (m03)
$$p(x \mid k) = \frac{1}{(2\pi)^{p/2}|\Sigma_k|^{1/2}}\exp\!\Big(-\tfrac12 (x-\mu_k)^\top\Sigma_k^{-1}(x-\mu_k)\Big),$$
$$\log p(x \mid k) = -\tfrac p2\log 2\pi - \tfrac12\log|\Sigma_k| - \tfrac12 (x-\mu_k)^\top\Sigma_k^{-1}(x-\mu_k).$$
The quadratic form $(x-\mu_k)^\top\Sigma_k^{-1}(x-\mu_k)$ is the **squared Mahalanobis distance** of $x$ from the class centre (2.5).

### 2.2 Bayes' rule and the discriminant function
$$P(y=k \mid x) = \frac{\pi_k\,p(x\mid k)}{\sum_{j}\pi_j\,p(x\mid j)}.$$
The denominator is the same for every $k$, so the most probable class maximises $\pi_k\,p(x\mid k)$, or equivalently its log. Dropping the constant $-\frac p2 \log 2\pi$ (same for all classes) gives the **discriminant function**
$$\delta_k(x) = \log\pi_k - \tfrac12\log|\Sigma_k| - \tfrac12 (x-\mu_k)^\top\Sigma_k^{-1}(x-\mu_k).$$
Posteriors come back with a softmax: $P(y=k\mid x) = e^{\delta_k(x)}/\sum_j e^{\delta_j(x)}$ (the dropped constant cancels).

### 2.3 QDA: each class has its own $\Sigma_k$
Expand the quadratic form:
$$(x-\mu_k)^\top\Sigma_k^{-1}(x-\mu_k) = x^\top\Sigma_k^{-1}x - 2x^\top\Sigma_k^{-1}\mu_k + \mu_k^\top\Sigma_k^{-1}\mu_k$$
(the two cross terms are equal numbers because $\Sigma_k^{-1}$ is symmetric). So
$$\delta_k(x) = \underbrace{-\tfrac12 x^\top\Sigma_k^{-1}x}_{\text{quadratic in }x} + \underbrace{x^\top\Sigma_k^{-1}\mu_k}_{\text{linear}} \underbrace{- \tfrac12\mu_k^\top\Sigma_k^{-1}\mu_k - \tfrac12\log|\Sigma_k| + \log\pi_k}_{\text{constant}}.$$
The boundary $\delta_0(x) = \delta_1(x)$ keeps the term $-\frac12 x^\top(\Sigma_0^{-1} - \Sigma_1^{-1})x$, a quadratic: in 2-D a conic section (ellipse, parabola or hyperbola).

### 2.4 LDA: one shared $\Sigma$
If $\Sigma_k = \Sigma$ for all $k$, the terms $-\frac12 x^\top\Sigma^{-1}x$ and $-\frac12\log|\Sigma|$ are identical for every class and drop out of the comparison:
$$\boxed{\delta_k(x) = x^\top\Sigma^{-1}\mu_k - \tfrac12\mu_k^\top\Sigma^{-1}\mu_k + \log\pi_k}\qquad\text{(linear in }x\text{)}.$$
**Two classes.** Subtract:
$$\delta_1(x)-\delta_0(x) = x^\top\underbrace{\Sigma^{-1}(\mu_1-\mu_0)}_{w} \underbrace{-\tfrac12\big(\mu_1^\top\Sigma^{-1}\mu_1-\mu_0^\top\Sigma^{-1}\mu_0\big) + \log\tfrac{\pi_1}{\pi_0}}_{b}= w^\top x + b,$$
and with the softmax of two terms,
$$P(y=1\mid x) = \frac{e^{\delta_1}}{e^{\delta_0}+e^{\delta_1}} = \frac{1}{1+e^{-(\delta_1-\delta_0)}} = \sigma(w^\top x + b).$$
**This is exactly the logistic-regression model of m09.** The difference is only *how $w, b$ are estimated* (Part 4.7).

### 2.5 Estimating the parameters by maximum likelihood (m04)
The log-likelihood of the labelled data is
$$\ell = \sum_{i=1}^n\Big[\log\pi_{y_i} + \log\mathcal N(x_i;\mu_{y_i},\Sigma)\Big].$$
- **Priors:** maximise $\sum_k n_k\log\pi_k$ subject to $\sum_k\pi_k = 1$. Lagrangian $\sum_k n_k\log\pi_k - \lambda(\sum_k\pi_k-1)$; derivative $n_k/\pi_k = \lambda$, so $\pi_k \propto n_k$ and $\hat\pi_k = n_k/n$.
- **Means:** $\partial\ell/\partial\mu_k = \sum_{i:y_i=k}\Sigma^{-1}(x_i-\mu_k) = 0 \Rightarrow \hat\mu_k = \frac{1}{n_k}\sum_{i:y_i=k}x_i$ (the class average).
- **Shared covariance:** write $\Lambda = \Sigma^{-1}$ and $d_i = x_i - \hat\mu_{y_i}$. The part of $\ell$ that depends on $\Lambda$ is $\frac n2\log|\Lambda| - \frac12\sum_i d_i^\top\Lambda d_i = \frac n2\log|\Lambda| - \frac12\operatorname{tr}(\Lambda S_W)$ with the **within-class scatter matrix** $S_W = \sum_i d_i d_i^\top$. Using $\partial\log|\Lambda|/\partial\Lambda = \Lambda^{-1}$ and $\partial\operatorname{tr}(\Lambda S_W)/\partial\Lambda = S_W$: $\frac n2\Sigma - \frac12 S_W = 0$, so
$$\hat\Sigma_{\text{MLE}} = \frac{S_W}{n} = \frac1n\sum_{k}\sum_{i:y_i=k}(x_i-\hat\mu_k)(x_i-\hat\mu_k)^\top.$$
The unbiased "pooled" version divides by $n-K$ (each class mean uses up one degree of freedom, as in m07). scikit-learn uses $S_W/n$; with $n \gg K$ the difference is negligible, but it matters if you want to reproduce sklearn to 1e-10.
- **QDA:** the same steps per class give $\hat\Sigma_k = \frac1{n_k}\sum_{i:y_i=k}(x_i-\hat\mu_k)(x_i-\hat\mu_k)^\top$ (sklearn ≥ 1.8 uses this $/n_k$ version).

### 2.6 Mahalanobis distance and whitening
$$d_M(x,\mu)^2 = (x-\mu)^\top\Sigma^{-1}(x-\mu).$$
It is the multivariate z-score (Practical Statistics for Data Scientists › Ch. 5 › Covariance Matrix › p.220): it measures distance in units of the cloud's own spread **along each direction**, and it discounts directions in which the features move together. Eigen-decompose $\Sigma = U\Lambda U^\top$ (m01) and define $z = \Lambda^{-1/2}U^\top(x-\mu)$. Then
$$\|z\|^2 = (x-\mu)^\top U\Lambda^{-1}U^\top(x-\mu) = (x-\mu)^\top\Sigma^{-1}(x-\mu) = d_M^2 .$$
So Mahalanobis distance is plain Euclidean distance after **whitening** (rotate onto the principal axes, divide each by its standard deviation; Practical Statistics for Data Scientists › Ch. 6 › Distance Metrics › p.260).

Two consequences:
1. **LDA is a nearest-centroid classifier in the whitened space**: $\delta_k(x) = -\frac12 d_M(x,\mu_k)^2 + \log\pi_k + \text{const}$ (expand it to see the $x^\top\Sigma^{-1}x$ term is the shared constant). Pick the closest class centre, nudged by the prior.
2. **A distribution for limits.** If $x\sim\mathcal N(\mu,\Sigma)$ then $z\sim\mathcal N(0, I)$, so $d_M^2 = \sum_{j=1}^p z_j^2 \sim \chi^2_p$. A limit $d_M^2 \le \chi^2_{p,\,0.9973}$ keeps 99.73 % of good parts, the multivariate analogue of $\pm3\sigma$ (Part 8).
"""),
code(r"""
def mahal2(X, mu, S):
    # squared Mahalanobis distance of every row of X from mu under covariance S
    D = np.atleast_2d(X) - mu
    return np.einsum("ij,jk,ik->i", D, np.linalg.inv(S), D)


# (a) whitening turns Mahalanobis into Euclidean
Xw = rng.multivariate_normal(mu0, S_shared, 2000)
vals, U = np.linalg.eigh(S_shared)
Z = (Xw - mu0) @ U / np.sqrt(vals)
print("max |d_M^2 - ||z||^2| =", np.abs(mahal2(Xw, mu0, S_shared) - (Z ** 2).sum(1)).max())
print("covariance of the whitened points (should be I):\n", np.cov(Z.T))
# (b) d_M^2 follows chi-square with p = 2 degrees of freedom
d2 = mahal2(Xw, mu0, S_shared)
print("fraction inside chi2_2(0.9973) =", np.mean(d2 <= stats.chi2.ppf(0.9973, 2)).round(4), " (expected 0.9973)")
# (c) the two-class LDA posterior is a sigmoid of w^T x + b, and equals Bayes' rule with Gaussians
Sinv = np.linalg.inv(S_shared)
w_th = Sinv @ (mu1 - mu0)
b_th = -0.5 * (mu1 @ Sinv @ mu1 - mu0 @ Sinv @ mu0) + np.log(0.3 / 0.7)
x_test = rng.normal(size=(5, 2))
bayes = 0.3 * np.exp(gauss_logpdf(x_test, mu1, S_shared))
bayes = bayes / (bayes + 0.7 * np.exp(gauss_logpdf(x_test, mu0, S_shared)))
print("Bayes rule posterior :", bayes)
print("sigmoid(w^T x + b)   :", 1 / (1 + np.exp(-(x_test @ w_th + b_th))))
"""),
md(r"""
### 2.7 Fisher's criterion: the best 1-D projection (Fisher 1936)

Fisher asked a different question with no Gaussian assumption: *which linear combination $t = w^\top x$ separates the classes best?* "Best" = the class means are far apart **relative to** the spread inside each class (Practical Statistics for Data Scientists › Ch. 5 › Fisher's Linear Discriminant › p.221: maximise $SS_{\text{between}}/SS_{\text{within}}$).

**Step 1 (between).** Projected means $w^\top\mu_1$ and $w^\top\mu_0$; squared gap $(w^\top(\mu_1-\mu_0))^2 = w^\top S_B w$ with $S_B = (\mu_1-\mu_0)(\mu_1-\mu_0)^\top$.

**Step 2 (within).** $\sum_k\sum_{i:y_i=k}(w^\top x_i - w^\top\mu_k)^2 = w^\top\Big[\sum_k\sum_i (x_i-\mu_k)(x_i-\mu_k)^\top\Big]w = w^\top S_W w$.

**Step 3 (criterion).** $J(w) = \dfrac{w^\top S_B w}{w^\top S_W w}$. Scaling $w$ does not change $J$, so only the direction matters.

**Step 4 (maximise).** Quotient rule with $\nabla(w^\top A w) = 2Aw$:
$$\nabla J = \frac{2S_Bw\,(w^\top S_Ww) - 2S_Ww\,(w^\top S_Bw)}{(w^\top S_Ww)^2} = 0 \iff S_B w = J(w)\,S_W w .$$
This is a **generalised eigenproblem** $S_B w = \lambda S_W w$ (m01): the best $w$ is the eigenvector with the largest $\lambda$, and $\lambda$ is the achieved ratio.

**Step 5 (two classes, closed form).** $S_B w = (\mu_1-\mu_0)\,[(\mu_1-\mu_0)^\top w]$ always points along $\mu_1-\mu_0$. So $S_W w \propto \mu_1-\mu_0$, giving
$$w_{\text{Fisher}} \propto S_W^{-1}(\mu_1-\mu_0),$$
**the same direction as the LDA weight** $\Sigma^{-1}(\mu_1-\mu_0)$ (since $\hat\Sigma = S_W/n$). Fisher's geometric view and the Gaussian-Bayes view meet; they differ only in the threshold (LDA adds the prior and the Gaussian constant).

**K classes.** Use $S_B = \sum_k n_k(\mu_k-\bar\mu)(\mu_k-\bar\mu)^\top$. It is a sum of $K$ rank-1 matrices whose weighted deviations sum to zero, so $\operatorname{rank}(S_B) \le K-1$: **at most $K-1$ useful directions**. Projecting onto them is **supervised dimensionality reduction**: unlike PCA (which keeps the directions of largest *total* variance, labels ignored; m22), LDA keeps the directions that *separate the labels*.

How to solve it with tools from m01: whiten with $S_W$ (so $S_W \to I$), then the problem becomes an ordinary symmetric eigenproblem of the whitened $S_B$. `scipy.linalg.eigh(S_B, S_W)` does this in one call.
"""),
code(r"""
# PCA vs Fisher on two classes whose separation lies along the *small* variance direction
Xa = rng.multivariate_normal([0, 0], [[4.0, 1.9], [1.9, 1.0]], 300)
Xb = rng.multivariate_normal([0.6, -0.9], [[4.0, 1.9], [1.9, 1.0]], 300)
Xab = np.vstack([Xa, Xb])
yab = np.r_[np.zeros(300), np.ones(300)].astype(int)
ma, mb = Xa.mean(0), Xb.mean(0)
Sw_ab = (Xa - ma).T @ (Xa - ma) + (Xb - mb).T @ (Xb - mb)
w_f = np.linalg.solve(Sw_ab, mb - ma)
w_f /= np.linalg.norm(w_f)
w_pca = PCA(1).fit(Xab).components_[0]


def fisher_J(w):
    sb = (w @ (mb - ma)) ** 2
    return sb / (w @ Sw_ab @ w)


fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].scatter(*Xa.T, s=6, label="class 0")
axes[0].scatter(*Xb.T, s=6, label="class 1")
for v, name, c in [(w_pca, "PCA axis", "C5"), (w_f, "Fisher axis", "C3")]:
    axes[0].plot([-3 * v[0], 3 * v[0]], [-3 * v[1], 3 * v[1]], color=c, lw=2, label=name)
axes[0].set_title("data and the two projection axes")
axes[0].legend(fontsize=8)
axes[0].set_aspect("equal")
for ax, v, name in [(axes[1], w_pca, "projected on PCA axis"), (axes[2], w_f, "projected on Fisher axis")]:
    ax.hist(Xa @ v, bins=40, alpha=0.6)
    ax.hist(Xb @ v, bins=40, alpha=0.6)
    ax.set_title(f"{name}: J = {fisher_J(v):.4f}")
plt.tight_layout()
plt.show()
lam, vecs = linalg.eigh(np.outer(mb - ma, mb - ma), Sw_ab)
w_eig = vecs[:, -1] / np.linalg.norm(vecs[:, -1])
print("|cos| between closed form and generalised-eigen solution:", abs(w_eig @ w_f).round(10))
print("largest eigenvalue = max J:", lam[-1], " J(w_fisher) =", fisher_J(w_f))
"""),
md(r"""
The PCA axis follows the long direction of the clouds, along which the classes overlap completely. The Fisher axis is almost perpendicular to it and separates them. **Unsupervised variance is not class information.**
""")]

# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy only)

Data: three populations of dies measured on 4 parametrics (good, a leaky bin, a slow bin), sharing one covariance. We write LDA and QDA as tiny classes with the same method names as scikit-learn, then compare.
"""),
code(r"""
rng = np.random.default_rng(12)
S_true = np.array([[1.0, 0.7, 0.2, 0.0], [0.7, 1.0, 0.1, 0.0], [0.2, 0.1, 1.0, 0.5], [0.0, 0.0, 0.5, 1.0]])
means_true = np.array([[0.0, 0.0, 0.0, 0.0], [1.5, 0.5, 0.0, 1.0], [-0.5, 1.5, 1.0, 0.0]])
n_per = [400, 150, 150]
X3 = np.vstack([rng.multivariate_normal(m, S_true, k) for m, k in zip(means_true, n_per)])
y3 = np.repeat([0, 1, 2], n_per)
print(X3.shape, np.bincount(y3))
"""),
code(r"""
class LDAScratch:
    # Gaussian classes with one shared covariance (MLE, divided by n as in sklearn)
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        n = X.shape[0]
        self.priors_ = np.array([np.mean(y == c) for c in self.classes_])
        self.means_ = np.array([X[y == c].mean(0) for c in self.classes_])
        Sw = sum((X[y == c] - m).T @ (X[y == c] - m) for c, m in zip(self.classes_, self.means_))
        self.covariance_ = Sw / n
        Sinv = np.linalg.inv(self.covariance_)
        self.coef_ = self.means_ @ Sinv                                  # row k = (Sigma^-1 mu_k)^T
        self.intercept_ = -0.5 * np.sum(self.coef_ * self.means_, axis=1) + np.log(self.priors_)
        return self

    def decision_function(self, X):
        return X @ self.coef_.T + self.intercept_                       # delta_k(x), one column per class

    def predict_proba(self, X):
        d = self.decision_function(X)
        d = d - d.max(axis=1, keepdims=True)                            # stable softmax
        e = np.exp(d)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]


class QDAScratch:
    # Gaussian classes, each with its own covariance (MLE / n_k), optional shrink toward I
    def __init__(self, reg_param=0.0):
        self.reg_param = reg_param

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.priors_ = np.array([np.mean(y == c) for c in self.classes_])
        self.means_ = np.array([X[y == c].mean(0) for c in self.classes_])
        p = X.shape[1]
        self.covariance_ = []
        for c, m in zip(self.classes_, self.means_):
            D = X[y == c] - m
            S = D.T @ D / D.shape[0]
            self.covariance_.append((1 - self.reg_param) * S + self.reg_param * np.eye(p))
        return self

    def decision_function(self, X):
        cols = []
        for m, S, pi in zip(self.means_, self.covariance_, self.priors_):
            _, logdet = np.linalg.slogdet(S)
            cols.append(-0.5 * logdet - 0.5 * mahal2(X, m, S) + np.log(pi))
        return np.column_stack(cols)

    predict_proba = LDAScratch.predict_proba
    predict = LDAScratch.predict


def fisher_directions(X, y):
    # generalised eigenproblem S_B w = lambda S_W w; returns (eigenvalues, directions) sorted, K-1 kept
    classes = np.unique(y)
    mu = X.mean(0)
    Sw = np.zeros((X.shape[1], X.shape[1]))
    Sb = np.zeros_like(Sw)
    for c in classes:
        Xc = X[y == c]
        mc = Xc.mean(0)
        Sw += (Xc - mc).T @ (Xc - mc)
        Sb += Xc.shape[0] * np.outer(mc - mu, mc - mu)
    lam, W = linalg.eigh(Sb, Sw)
    order = np.argsort(lam)[::-1][: classes.size - 1]
    return lam[order], W[:, order]
"""),
code(r"""
lda_s = LDAScratch().fit(X3, y3)
lda_k = LinearDiscriminantAnalysis(solver="lsqr", store_covariance=True).fit(X3, y3)
print("covariance     max diff:", np.abs(lda_s.covariance_ - lda_k.covariance_).max())
print("coef_          max diff:", np.abs(lda_s.coef_ - lda_k.coef_).max())
print("intercept_     max diff:", np.abs(lda_s.intercept_ - lda_k.intercept_).max())
print("predict_proba  max diff:", np.abs(lda_s.predict_proba(X3) - lda_k.predict_proba(X3)).max())
qda_s = QDAScratch(reg_param=0.1).fit(X3, y3)
qda_k = QuadraticDiscriminantAnalysis(reg_param=0.1).fit(X3, y3)
print("QDA predict_proba max diff:", np.abs(qda_s.predict_proba(X3) - qda_k.predict_proba(X3)).max())
lam3, W3 = fisher_directions(X3, y3)
lda_e = LinearDiscriminantAnalysis(solver="eigen").fit(X3, y3)
cos = [abs(W3[:, j] @ lda_e.scalings_[:, j]) / (np.linalg.norm(W3[:, j]) * np.linalg.norm(lda_e.scalings_[:, j])) for j in range(2)]
print("Fisher directions |cos| vs sklearn scalings_:", np.round(cos, 10))
print("share of separation per direction:", (lam3 / lam3.sum()).round(4), " sklearn:", lda_e.explained_variance_ratio_.round(4))
"""),
code(r"""
T3 = (X3 - X3.mean(0)) @ W3                       # supervised 4-D -> 2-D projection
P3 = PCA(2).fit_transform(X3)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, T, name in [(axes[0], P3, "PCA (labels ignored)"), (axes[1], T3, "Fisher / LDA directions (labels used)")]:
    for c, lab in enumerate(["good", "leaky", "slow"]):
        ax.scatter(*T[y3 == c].T, s=7, label=lab)
    ax.set_title(name)
    ax.legend()
plt.tight_layout()
plt.show()
print("training accuracy, LDA from scratch:", round(accuracy_score(y3, lda_s.predict(X3)), 4))
"""),
md(r"""
Everything matches sklearn to round-off. Note the two details we had to get right: the covariance is divided by $n$ (LDA) or $n_k$ (QDA), and the QDA regulariser is $(1-r)\hat\Sigma_k + rI$. The Fisher directions match up to sign and scale (only the direction is defined).
""")]

# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. Statistics behind it

### 4.1 The assumptions, ranked by how much they matter
1. **Rows are independent** (no die counted twice, no time drift inside one class). Violations make every probability over-confident.
2. **Each class is one Gaussian-like cloud** (unimodal, roughly elliptical). Two failure mechanisms inside one "bad" label = two clouds = LDA fails (Part 7.2). Mild skew is fine: "the method works well even for nonextreme departures from normality" (Practical Statistics for Data Scientists › Ch. 5 › Fisher's Linear Discriminant › p.221).
3. **LDA only: equal covariance matrices.** If the bad class is wider or tilted differently, QDA (or regularised QDA) is the right model.
4. Enough rows to estimate each covariance (Part 5.3): "estimating the covariance matrix requires a sufficient number of records per variable" (p.224).

### 4.2 Checking equal covariance: Box's M test and a direct look
Box's M compares the per-class (unbiased) covariances $S_k$ with the pooled $S_p = \sum_k (n_k-1)S_k/(n-K)$:
$$M = (n-K)\log|S_p| - \sum_k (n_k-1)\log|S_k|,\qquad c = \frac{2p^2+3p-1}{6(p+1)(K-1)}\Big(\sum_k\frac1{n_k-1} - \frac1{n-K}\Big),$$
and $M(1-c) \approx \chi^2$ with $p(p+1)(K-1)/2$ degrees of freedom under $H_0$: all $\Sigma_k$ equal. $M \ge 0$, with equality only when all $S_k$ are identical (log-determinant is concave).

**Caution:** Box's M is extremely sensitive to non-normality and, with large $n$, flags differences too small to matter. Use it as an alarm, and let **cross-validated LDA vs QDA accuracy** make the decision.
"""),
code(r"""
def box_m(X, y):
    cls = np.unique(y)
    K, (n, p) = cls.size, X.shape
    nk = np.array([np.sum(y == c) for c in cls])
    Sk = [np.cov(X[y == c].T) for c in cls]
    Sp = sum((m - 1) * S for m, S in zip(nk, Sk)) / (n - K)
    M = (n - K) * np.linalg.slogdet(Sp)[1] - sum((m - 1) * np.linalg.slogdet(S)[1] for m, S in zip(nk, Sk))
    c = (2 * p ** 2 + 3 * p - 1) / (6 * (p + 1) * (K - 1)) * (np.sum(1 / (nk - 1)) - 1 / (n - K))
    dof = p * (p + 1) * (K - 1) / 2
    stat = M * (1 - c)
    return stat, dof, stats.chi2.sf(stat, dof)


print("Part 3 data (truly equal covariances): stat = %.2f, df = %d, p = %.3f" % box_m(X3, y3))
X_uneq = np.vstack([rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], 300),
                    rng.multivariate_normal([1.5, 0.5], [[2.5, -0.6], [-0.6, 0.4]], 300)])
y_uneq = np.r_[np.zeros(300), np.ones(300)].astype(int)
print("unequal covariances:                   stat = %.2f, df = %d, p = %.3g" % box_m(X_uneq, y_uneq))
cv = StratifiedKFold(5, shuffle=True, random_state=0)
for name, Xc_, yc_ in [("equal cov", X3, y3), ("unequal cov", X_uneq, y_uneq)]:
    a_l = cross_val_score(LinearDiscriminantAnalysis(), Xc_, yc_, cv=cv).mean()
    a_q = cross_val_score(QuadraticDiscriminantAnalysis(), Xc_, yc_, cv=cv).mean()
    print(f"{name:12s}: 5-fold CV accuracy LDA {a_l:.4f}  QDA {a_q:.4f}")
"""),
md(r"""
### 4.3 Checking the Gaussian shape: a $\chi^2$ Q-Q plot per class
Under the model, the squared Mahalanobis distance of each training point from its own class mean follows $\chi^2_p$ (Part 2.6). Sort them and plot against $\chi^2_p$ quantiles: a straight 45° line means "Gaussian enough"; an upward bend at the top means heavy tails or outliers; a kink means a mixture.
"""),
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
heavy = rng.standard_t(3, size=(400, 4)) @ np.linalg.cholesky(S_true).T * np.sqrt(1 / 3)   # t(3): heavy tails
for ax, Xq, name in [(axes[0], X3[y3 == 0], "Gaussian class"), (axes[1], heavy, "heavy-tailed class (t, 3 df)")]:
    d2q = np.sort(mahal2(Xq, Xq.mean(0), np.cov(Xq.T)))
    qq = stats.chi2.ppf((np.arange(1, d2q.size + 1) - 0.5) / d2q.size, df=4)
    ax.scatter(qq, d2q, s=8)
    ax.plot([0, qq.max()], [0, qq.max()], "k--")
    ax.set(title=name, xlabel="chi2_4 quantile", ylabel="sorted d_M^2")
plt.tight_layout()
plt.show()
"""),
md(r"""
### 4.4 Parameter count and the bias-variance trade-off
| Model | Parameters to estimate | $p=2$, $K=2$ | $p=10$, $K=2$ | $p=50$, $K=2$ |
|---|---|---|---|---|
| Naive Bayes (m11) | $K\cdot 2p + (K-1)$ | 9 | 41 | 201 |
| LDA | $Kp + p(p+1)/2 + (K-1)$ | 8 | 76 | 1376 |
| QDA | $K[p + p(p+1)/2] + (K-1)$ | 11 | 131 | 2651 |

QDA is more flexible (less bias) but must estimate $K$ covariance matrices (more variance). With small $n_k$, LDA often wins **even when the covariances truly differ**, because its errors in $\hat\Sigma$ are averaged over all classes. Regularised QDA (`reg_param`) and shrinkage LDA sit in between. The simulation below shows the crossover.
"""),
code(r"""
def sim_curve(S1, n_list, reps=20, p=5, seed=3):
    r = np.random.default_rng(seed)
    S0 = 0.5 * np.eye(p) + 0.5
    d = np.r_[1.0, np.zeros(p - 1)]
    Xt = np.vstack([r.multivariate_normal(np.zeros(p), S0, 3000), r.multivariate_normal(d, S1, 3000)])
    yt = np.r_[np.zeros(3000), np.ones(3000)]
    out = []
    for nk in n_list:
        acc = []
        for _ in range(reps):
            Xtr = np.vstack([r.multivariate_normal(np.zeros(p), S0, nk), r.multivariate_normal(d, S1, nk)])
            ytr = np.r_[np.zeros(nk), np.ones(nk)]
            acc.append([LinearDiscriminantAnalysis().fit(Xtr, ytr).score(Xt, yt),
                        QuadraticDiscriminantAnalysis().fit(Xtr, ytr).score(Xt, yt)])
        out.append(np.mean(acc, axis=0))
    return np.array(out)


n_list = [10, 20, 50, 200, 800]
p5 = 5
same = sim_curve(0.5 * np.eye(p5) + 0.5, n_list)
diff = sim_curve(np.diag([0.3, 3.0, 0.3, 3.0, 1.0]), n_list)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, res, name in [(axes[0], same, "truth: equal covariances"), (axes[1], diff, "truth: different covariances")]:
    ax.semilogx(n_list, res[:, 0], "o-", label="LDA")
    ax.semilogx(n_list, res[:, 1], "o-", label="QDA")
    ax.set(title=name, xlabel="training rows per class", ylabel="test accuracy")
    ax.legend()
plt.tight_layout()
plt.show()
print(pd.DataFrame(np.c_[same, diff], index=n_list, columns=["eq: LDA", "eq: QDA", "diff: LDA", "diff: QDA"]))
"""),
md(r"""
### 4.5 Reading the weights: $w = \Sigma^{-1}(\mu_1-\mu_0)$ is not the mean difference
A feature can have **zero** mean shift between classes and still get a large weight. If test 2 carries the same noise as test 1 but no signal, LDA uses it to *cancel* the noise in test 1 (a "suppressor" variable). The weights therefore describe *the best combination*, not *which test differs*. Compare them only after standardising the features (multiply each weight by the feature's pooled sd), and never read a weight in isolation when features are correlated: the same warning as multicollinearity in m07.
"""),
code(r"""
rng_s = np.random.default_rng(5)
noise = rng_s.normal(0, 1, 2000)
cls = np.repeat([0, 1], 1000)
t1 = 0.5 * cls + noise + rng_s.normal(0, 0.3, 2000)     # signal + shared noise
t2 = noise + rng_s.normal(0, 0.3, 2000)                  # shared noise only, no mean shift
Xsup = np.column_stack([t1, t2])
m_sup = LinearDiscriminantAnalysis().fit(Xsup, cls)
print("mean difference per test :", (Xsup[cls == 1].mean(0) - Xsup[cls == 0].mean(0)).round(3))
print("LDA weights              :", m_sup.coef_[0].round(3), "(test 2 gets a big negative weight)")
print("accuracy with test 1 only:", round(LinearDiscriminantAnalysis().fit(Xsup[:, :1], cls).score(Xsup[:, :1], cls), 4),
      "  with both:", round(m_sup.score(Xsup, cls), 4))
"""),
md(r"""
### 4.6 Probabilities, not only labels
LDA/QDA return calibrated posteriors **if** the Gaussian model is right. They are often over-confident when it is not (heavy tails, mixtures). Check with the log-loss on held-out data or a reliability plot (m44), and set the reject threshold from the cost of an escape vs the cost of overkill, not at 0.5 by default.

### 4.7 LDA vs logistic regression
Both give $P(y=1\mid x) = \sigma(w^\top x + b)$ (Part 2.4). They differ in what they fit:
| | LDA | Logistic regression (m09) |
|---|---|---|
| Fits | the **joint** $p(x, y)$: means, covariance, priors | only the **conditional** $P(y \mid x)$ |
| Solution | closed form (averages) | iterative (Newton / gradient) |
| If classes really are Gaussian, equal $\Sigma$ | more efficient: needs fewer rows for the same accuracy | correct but noisier |
| If not Gaussian (skew, outliers, binary inputs) | biased: points far from the boundary still move $\hat\mu, \hat\Sigma$ | robust: only points near the boundary matter much |
| Perfectly separable classes | still finite and stable | coefficients run to infinity without regularisation |
| Gives | also a generative model (Mahalanobis, simulation, novelty score) | only the boundary |

Rule of thumb: try both; when they disagree, look at the class shapes (Part 4.3).
"""),
code(r"""
rng_l = np.random.default_rng(8)
Xg = np.vstack([rng_l.multivariate_normal([0, 0], S_shared, 500), rng_l.multivariate_normal([1.5, 0.5], S_shared, 500)])
yg = np.r_[np.zeros(500), np.ones(500)].astype(int)
far = rng_l.multivariate_normal([-8, -8], 0.5 * np.eye(2), 40)       # class-0 points far from the boundary
Xo, yo = np.vstack([Xg, far]), np.r_[yg, np.zeros(40, dtype=int)]
rows = []
for name, Xd, yd in [("clean Gaussian", Xg, yg), ("+40 far class-0 points", Xo, yo)]:
    l = LinearDiscriminantAnalysis().fit(Xd, yd)
    g = LogisticRegression(C=1e8, max_iter=5000).fit(Xd, yd)
    rows.append([name, *l.coef_[0], *g.coef_[0], l.score(Xg, yg), g.score(Xg, yg)])
print(pd.DataFrame(rows, columns=["data", "LDA w1", "LDA w2", "logit w1", "logit w2", "LDA acc (clean)", "logit acc (clean)"]))
"""),
md(r"""
On clean Gaussian data the two give nearly the same weights. Forty harmless class-0 points far away from the boundary drag the LDA class mean and inflate its covariance, so the LDA weights move and its accuracy drops; logistic regression hardly notices them.
""")]

# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data: what LDA / QDA need and how to prepare it

| Item | What the model needs | What to do |
|---|---|---|
| Types | continuous numeric features | binary / one-hot inputs work but break the Gaussian picture; prefer logistic regression or naive Bayes when most inputs are categorical |
| Scale | **plain LDA and QDA are unchanged by rescaling** (affine invariance) | standardise anyway when you use `reg_param` (QDA) or compare weights; `shrinkage="auto"` standardises internally |
| Size | $n_k$ well above $p$ for every class (QDA), $n$ well above $p$ (LDA) | below about $5p$ rows per class use shrinkage LDA or `reg_param` QDA |
| Collinearity | an invertible covariance | drop exact duplicates (two pads measuring the same node); the `svd` solver tolerates rank deficiency, `lsqr` / `eigen` need shrinkage |
| Missing values | not allowed (NaN raises) | drop or impute **inside** a pipeline (m07 Part 5); a missing test is often itself informative (aborted test = fail) |
| Outliers | they inflate $\hat\Sigma$ and move $\hat\mu$ | look at the $\chi^2$ Q-Q plot; robust covariance (`MinCovDet`) for Mahalanobis limits |
| Class balance | priors $\pi_k$ | set `priors` to the **production** rate if training was re-balanced (Part 7.5) |
| Leakage | statistics from training rows only | fit scaler + model inside `make_pipeline` so CV refits them per fold |

### 5.1 Affine invariance, demonstrated
If $x' = Ax + c$ (new units, rotated features), then $\mu_k' = A\mu_k + c$, $\Sigma' = A\Sigma A^\top$ and every Mahalanobis distance is unchanged: $(x'-\mu')^\top\Sigma'^{-1}(x'-\mu') = (x-\mu)^\top A^\top A^{-\top}\Sigma^{-1}A^{-1}A(x-\mu)$. So predictions do not change. The identity regulariser in QDA breaks this: $(1-r)\Sigma + rI$ depends on the units. A second unit trap: sklearn treats any class variance below `tol` (default `1e-4`, an **absolute** number) as zero and raises a rank error. A feature in volts with a spread of 1 mV has variance $10^{-6}$: standardise, or express it in mV.
"""),
code(r"""
A_units = np.diag([1e3, 0.1, 1.0, 1.0])            # e.g. V -> mV on test 1, a x0.1 gain on test 2
X3u = X3 @ A_units.T + 5.0
same_lda = np.allclose(LinearDiscriminantAnalysis().fit(X3, y3).predict_proba(X3),
                       LinearDiscriminantAnalysis().fit(X3u, y3).predict_proba(X3u))
same_qda = np.allclose(QuadraticDiscriminantAnalysis().fit(X3, y3).predict_proba(X3),
                       QuadraticDiscriminantAnalysis().fit(X3u, y3).predict_proba(X3u))
acc_reg = [QuadraticDiscriminantAnalysis(reg_param=0.3).fit(Xc_, y3).score(Xc_, y3) for Xc_ in (X3, X3u)]
acc_reg_std = make_pipeline(StandardScaler(), QuadraticDiscriminantAnalysis(reg_param=0.3)).fit(X3u, y3).score(X3u, y3)
print("LDA unchanged by new units:", same_lda, "  QDA (no reg) unchanged:", same_qda)
print("QDA reg_param=0.3 accuracy, original units vs new units:", np.round(acc_reg, 4), " standardised first:", round(acc_reg_std, 4))
"""),
md(r"""
### 5.2 Shrinkage: when $p$ is large compared with $n$

The sample covariance is unbiased, but its **eigenvalues are not**: with few rows the largest eigenvalues come out too large and the smallest too small (often near zero). Inverting $\hat\Sigma$ then divides by those tiny eigenvalues, so the noisiest directions get the largest weights. The fix is to pull $\hat\Sigma$ toward a simple target:
$$\hat\Sigma_\alpha = (1-\alpha)\,\hat\Sigma + \alpha\,\frac{\operatorname{tr}(\hat\Sigma)}{p}\,I,\qquad 0\le\alpha\le1 .$$
The target $\frac{\operatorname{tr}\hat\Sigma}{p}I$ has the same average variance but no correlations; every eigenvalue $\lambda_j$ becomes $(1-\alpha)\lambda_j + \alpha\bar\lambda$: big ones shrink, small ones grow, the condition number falls. $\alpha = 0$ is plain LDA, $\alpha = 1$ ignores correlations (a nearest-centroid / naive-Bayes-like rule).

**Ledoit-Wolf** chooses $\alpha$ in closed form by minimising the expected squared (Frobenius) error between $\hat\Sigma_\alpha$ and the true $\Sigma$; it needs no cross-validation. In sklearn: `LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")`. The same bias-variance idea as ridge regression (m08).
"""),
code(r"""
rng_h = np.random.default_rng(21)
p_hi = 40
B = rng_h.normal(size=(p_hi, p_hi))
S_hi = B @ B.T / p_hi + 0.5 * np.eye(p_hi)
delta_hi = np.zeros(p_hi)
delta_hi[:5] = 0.6


def draw_hi(n_each):
    Xa_ = rng_h.multivariate_normal(np.zeros(p_hi), S_hi, n_each)
    Xb_ = rng_h.multivariate_normal(delta_hi, S_hi, n_each)
    return np.vstack([Xa_, Xb_]), np.r_[np.zeros(n_each), np.ones(n_each)].astype(int)


Xh_tr, yh_tr = draw_hi(30)                 # 60 rows, 40 features
Xh_te, yh_te = draw_hi(2000)
bayes_acc = stats.norm.cdf(0.5 * np.sqrt(delta_hi @ np.linalg.solve(S_hi, delta_hi)))
rows = []
for shrink in [None, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0, "auto"]:
    m = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=shrink).fit(Xh_tr, yh_tr)
    rows.append([str(shrink), m.score(Xh_tr, yh_tr), m.score(Xh_te, yh_te)])
print(pd.DataFrame(rows, columns=["shrinkage", "train acc", "test acc"]))
print(f"best possible (Bayes) accuracy = {bayes_acc:.4f}")
S_hat = np.cov(Xh_tr[yh_tr == 0].T, bias=True)
S_lw, a_lw = ledoit_wolf(Xh_tr[yh_tr == 0])
print(f"Ledoit-Wolf alpha for class 0 = {a_lw:.3f};  check vs formula: "
      f"{np.abs(S_lw - shrunk_covariance(S_hat, a_lw)).max():.2e}")
fig, ax = new_figure("Eigenvalues: sample covariance vs truth (30 rows, 40 features)", "rank", "eigenvalue")
ax.semilogy(np.sort(np.linalg.eigvalsh(S_hi))[::-1], "k-", label="true covariance")
ax.semilogy(np.clip(np.sort(np.linalg.eigvalsh(S_hat))[::-1], 1e-6, None), "o-", ms=3, label="sample covariance")
ax.semilogy(np.sort(np.linalg.eigvalsh(S_lw))[::-1], "s-", ms=3, label="Ledoit-Wolf shrunk")
ax.legend()
plt.show()
"""),
md(r"""
With 30 rows per class and 40 features the sample covariance has at least 10 zero eigenvalues (rank $\le n_k - 1$): plain LDA fits the training rows perfectly and generalises badly. A moderate shrinkage gets close to the Bayes accuracy; Ledoit-Wolf finds a good value without any tuning. Note the shrunk spectrum is flatter than the truth: shrinkage trades a little bias for a large drop in variance.
""")]

# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library version: scikit-learn

### 6.1 `sklearn.discriminant_analysis.LinearDiscriminantAnalysis`

| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `solver` | the linear-algebra route | `"svd"` (default) for plain LDA; `"lsqr"` when you want shrinkage; `"eigen"` for shrinkage **and** `transform` | `svd` never forms $\Sigma$ explicitly, so it is stable with collinear features; only `lsqr` / `eigen` accept `shrinkage` |
| `shrinkage` | how much to pull $\hat\Sigma$ toward a diagonal target (Part 5.2) | `None` when $n \gg p$; `"auto"` (Ledoit-Wolf) when rows per class are below about $5p$ | `"auto"` is tuning-free and standardises internally; a float in $[0, 1]$ only if you tune it by CV |
| `priors` | class probabilities $\pi_k$ used by Bayes' rule | `None` (training frequencies) unless training was re-balanced; then the production rates | a wrong prior shifts every posterior (Part 7.5) |
| `n_components` | number of Fisher directions kept by `transform` | `None` = $\min(K-1, p)$ | only affects `transform` (dimensionality reduction), not `predict` |
| `store_covariance` | keep $\hat\Sigma$ in `covariance_` (svd solver) | `True` while learning | lets you inspect it / compute Mahalanobis distances; tiny memory cost |
| `tol` | singular-value cut-off for the svd solver | `1e-4` (default) | directions with smaller variance are treated as rank-deficient; change only for very small-scale data (standardise instead) |
| `covariance_estimator` | plug in any sklearn covariance object (e.g. `MinCovDet()`) | `None` | use for robust LDA with `solver="lsqr"`/`"eigen"`; cannot be combined with `shrinkage` |

Fitted attributes: `classes_`, `priors_`, `means_`, `covariance_`, `coef_` / `intercept_` (for $K=2$ one row: $w$ and $b$ of Part 2.4), `scalings_` (Fisher directions), `explained_variance_ratio_` (share of between-class separation per direction), `xbar_`.

### 6.2 `sklearn.discriminant_analysis.QuadraticDiscriminantAnalysis`

| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `solver` | `"svd"` (default) or `"eigen"` (sklearn ≥ 1.8) | `"svd"`; `"eigen"` only to use `shrinkage` | `svd` is the classic, stable route |
| `reg_param` | shrink each class covariance toward $I$: $(1-r)\hat\Sigma_k + rI$ | `0.0` with plenty of rows; tune in $[0, 0.5]$ by CV when rows per class are few; **standardise first** | it is not scale-invariant (Part 5.1) |
| `shrinkage` | Ledoit-Wolf / fixed shrinkage per class (`solver="eigen"`) | `None`, or `"auto"` with few rows | same idea as LDA, per class |
| `priors` | as for LDA | `None` or production rates | as for LDA |
| `store_covariance` | keep the per-class covariances | `True` while learning | for inspection (compute them yourself for exact numbers) |
| `tol` | rank threshold that raises an error when a class covariance is singular | `1e-4` | an error here means: too few rows in a class, or duplicated features |
| `covariance_estimator` | custom estimator per class (`solver="eigen"`) | `None` | robust QDA with `MinCovDet()` |

Fitted attributes: `means_`, `priors_`, `rotations_` and `scalings_` (eigenvectors and eigenvalues of each $\hat\Sigma_k$).
"""),
code(r"""
X6_tr, X6_te, y6_tr, y6_te = train_test_split(X3, y3, test_size=0.3, stratify=y3, random_state=0)
lda6 = LinearDiscriminantAnalysis(solver="svd", shrinkage=None, priors=None, n_components=None,
                                  store_covariance=True, tol=1e-4).fit(X6_tr, y6_tr)
qda6 = QuadraticDiscriminantAnalysis(reg_param=0.0, priors=None, store_covariance=True, tol=1e-4).fit(X6_tr, y6_tr)
print("priors_:", lda6.priors_, "\nmeans_:\n", lda6.means_)
print("test accuracy  LDA %.4f   QDA %.4f" % (lda6.score(X6_te, y6_te), qda6.score(X6_te, y6_te)))
print("test log-loss  LDA %.4f   QDA %.4f" % (log_loss(y6_te, lda6.predict_proba(X6_te)), log_loss(y6_te, qda6.predict_proba(X6_te))))
print("same as Part 3 from scratch: LDA", np.allclose(lda6.predict_proba(X6_te), LDAScratch().fit(X6_tr, y6_tr).predict_proba(X6_te)),
      " QDA", np.allclose(qda6.predict_proba(X6_te), QDAScratch().fit(X6_tr, y6_tr).predict_proba(X6_te)))
print("explained_variance_ratio_ (separation per Fisher direction):", lda6.explained_variance_ratio_)
# binary case: coef_ is w = Sigma^-1 (mu1 - mu0), intercept_ is b
lda_bin = LinearDiscriminantAnalysis(solver="lsqr").fit(X_uneq, y_uneq)
S_b = LDAScratch().fit(X_uneq, y_uneq)
print("binary coef_:", lda_bin.coef_[0], " from scratch delta_1 - delta_0:", S_b.coef_[1] - S_b.coef_[0])
""")]

# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes, each with a check

| # | Failure | Symptom | Check you can run |
|---|---|---|---|
| 7.1 | unequal covariances fed to LDA | boundary in the wrong place for the wider class | Box's M + CV accuracy LDA vs QDA (Part 4.2) |
| 7.2 | one label = two mechanisms (multimodal class) | LDA near the "always good" accuracy | scatter / $\chi^2$ Q-Q per class; cluster the bad class first |
| 7.3 | too many features for the rows | train accuracy ≫ test accuracy | train-test gap; shrinkage (Part 5.2) |
| 7.4 | outliers in the training data | inflated $\hat\Sigma$, limits too loose | robust (MCD) vs classical Mahalanobis distances |
| 7.5 | priors of the training set ≠ production | posteriors systematically too high/low | mean posterior vs observed rate on production data |
| 7.6 | duplicated / collinear features | singular covariance, errors or huge weights | rank of the centred data; `svd` solver warning |

### 7.2 A multimodal "bad" class
Bad dies come from two mechanisms: one shifts both tests up, the other shifts both down. The class mean of "bad" lands on top of the good mean, so LDA has nothing to separate. QDA sees the bad class as one *wide* Gaussian and does much better, and a model of the two mechanisms separately does best.
"""),
code(r"""
rng7 = np.random.default_rng(70)
good7 = rng7.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], 800)
bad7 = np.vstack([rng7.multivariate_normal([2.5, 2.5], 0.3 * np.eye(2), 100), rng7.multivariate_normal([-2.5, -2.5], 0.3 * np.eye(2), 100)])
X7 = np.vstack([good7, bad7])
y7 = np.r_[np.zeros(800), np.ones(200)].astype(int)
mech = np.r_[np.zeros(800), np.ones(100), 2 * np.ones(100)].astype(int)       # if the mechanisms were labelled
cv = StratifiedKFold(5, shuffle=True, random_state=0)
print("always 'good' accuracy:", 0.8)
print("LDA CV accuracy        :", cross_val_score(LinearDiscriminantAnalysis(), X7, y7, cv=cv).mean().round(4))
print("QDA CV accuracy        :", cross_val_score(QuadraticDiscriminantAnalysis(), X7, y7, cv=cv).mean().round(4))
pred3 = np.zeros_like(y7)
for tr, te in cv.split(X7, y7):
    pred3[te] = LinearDiscriminantAnalysis().fit(X7[tr], mech[tr]).predict(X7[te]) > 0
print("LDA on 3 mechanisms, then merged:", round(accuracy_score(y7, pred3), 4))
"""),
md(r"""
### 7.4 Outliers inflate the covariance: classical vs robust Mahalanobis
Fit a Mahalanobis limit on "good" dies that secretly contain 3 % gross outliers (a probe-contact problem). The classical covariance swells, the ellipse grows, and real bad dies escape. The Minimum Covariance Determinant (MCD) estimate uses the most compact half of the data and ignores the outliers.
"""),
code(r"""
rng74 = np.random.default_rng(74)
clean = rng74.multivariate_normal([0, 0], [[1, 0.9], [0.9, 1]], 970)
gross = rng74.multivariate_normal([0, 0], 25 * np.eye(2), 30)
train74 = np.vstack([clean, gross])
probe = rng74.multivariate_normal([1.6, -1.6], 0.2 * np.eye(2), 200)          # bad dies off the correlation line
lim = stats.chi2.ppf(0.9973, 2)
classical = (train74.mean(0), np.cov(train74.T))
mcd = MinCovDet(random_state=0).fit(train74)
for name, (m, S) in [("classical", classical), ("robust MCD", (mcd.location_, mcd.covariance_))]:
    print(f"{name:10s}: correlation {S[0, 1] / np.sqrt(S[0, 0] * S[1, 1]):.3f}, bad dies caught "
          f"{np.mean(mahal2(probe, m, S) > lim):.3f}, clean dies rejected {np.mean(mahal2(clean, m, S) > lim):.4f}")
"""),
md(r"""
### 7.5 Training priors vs production priors
You trained on a re-balanced set (50 % bad) but production has 2 % bad. Bayes' rule says the posterior log-odds shift by the log prior-ratio:
$$\operatorname{logit}P_{\text{new}}(1\mid x) = \operatorname{logit}P_{\text{train}}(1\mid x) + \log\frac{\pi_1^{\text{new}}}{\pi_0^{\text{new}}} - \log\frac{\pi_1^{\text{train}}}{\pi_0^{\text{train}}}.$$
In sklearn simply pass `priors=[0.98, 0.02]`. The check: compare the mean predicted probability on production data with the observed fail rate.
"""),
code(r"""
rng75 = np.random.default_rng(75)
Xbal = np.vstack([rng75.multivariate_normal(mu0, S_shared, 500), rng75.multivariate_normal(mu1, S_shared, 500)])
ybal = np.r_[np.zeros(500), np.ones(500)].astype(int)
prod_y = (rng75.random(20000) < 0.02).astype(int)
prod_X = np.where(prod_y[:, None] == 1, rng75.multivariate_normal(mu1, S_shared, 20000), rng75.multivariate_normal(mu0, S_shared, 20000))
m_bal = LinearDiscriminantAnalysis().fit(Xbal, ybal)
m_fix = LinearDiscriminantAnalysis(priors=[0.98, 0.02]).fit(Xbal, ybal)
p_bal = m_bal.predict_proba(prod_X)[:, 1]
logit = np.log(p_bal / (1 - p_bal)) + np.log(0.02 / 0.98)
print(f"observed production fail rate {prod_y.mean():.4f}")
print(f"mean posterior, training priors   {p_bal.mean():.4f}   (far too high)")
print(f"mean posterior, priors=[.98,.02]  {m_fix.predict_proba(prod_X)[:, 1].mean():.4f}")
print("manual log-odds correction equals sklearn priors:", np.allclose(1 / (1 + np.exp(-logit)), m_fix.predict_proba(prod_X)[:, 1]))
"""),
md(r"""
### 7.6 Duplicated features
"""),
code(r"""
X_dup = np.column_stack([X3, X3[:, 0] * 2.0 + 1.0])               # a 5th column that is a copy of column 1
print("rank of centred data:", np.linalg.matrix_rank(X_dup - X_dup.mean(0)), "of", X_dup.shape[1])
with warnings.catch_warnings(record=True) as wlist:
    warnings.simplefilter("always")
    acc = LinearDiscriminantAnalysis(solver="svd").fit(X_dup, y3).score(X_dup, y3)
print("svd solver still works, accuracy", round(acc, 4), "| warnings:", [str(w.message)[:40] for w in wlist])
try:
    QuadraticDiscriminantAnalysis().fit(X_dup, y3)
except Exception as exc:
    print("QDA:", type(exc).__name__, str(exc)[:90])
print("QDA with reg_param=0.05 works:", round(QuadraticDiscriminantAnalysis(reg_param=0.05).fit(X_dup, y3).score(X_dup, y3), 4))
""")]

# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to test data: two correlated parametrics, good vs bad dies

`paired_parametrics()` simulates two wafer-sort tests that track each other on good dies (a reference voltage `vref_mv` and a bias current `iq_ua`, correlation 0.9: both follow the same process corner). A defect mechanism breaks the tracking: bad dies have a slightly high `vref` **and** a slightly low `iq`, each still inside its own $\pm3\sigma$ window.

Four screens, all built on the training half, judged on the test half:
1. **Per-test limits**: mean $\pm 3$ sd of good dies, each test on its own (the classic box).
2. **Mahalanobis limit** on good dies only: $d_M^2 \le \chi^2_{2,\,0.9973}$ (an ellipse). Needs **no bad examples**: a one-class screen, the preview of anomaly detection (m25).
3. **LDA** and 4. **QDA**: supervised, reject if $P(\text{bad}\mid x) > 0.5$.

Every screen has two costs: **escapes** (bad dies shipped) and **overkill** (good dies scrapped). Report both, with counts.
"""),
code(r"""
df8 = paired_parametrics(n_good=900, n_bad=100, rho=0.9, seed=3)
cols = ["vref_mv", "iq_ua"]
X8, y8 = df8[cols].to_numpy(), df8["bad"].to_numpy()
X8_tr, X8_te, y8_tr, y8_te = train_test_split(X8, y8, test_size=0.5, stratify=y8, random_state=0)
good_tr = X8_tr[y8_tr == 0]
mu_g, sd_g, S_g = good_tr.mean(0), good_tr.std(0, ddof=1), np.cov(good_tr.T)
print(df8.groupby("bad")[cols].agg(["mean", "std"]))
print("correlation of good dies:", np.corrcoef(good_tr.T)[0, 1].round(3))
print("bad test dies inside BOTH per-test windows:", np.mean((np.abs((X8_te[y8_te == 1] - mu_g) / sd_g) <= 3).all(1)).round(3))
"""),
code(r"""
lim8 = stats.chi2.ppf(0.9973, 2)
lda8 = LinearDiscriminantAnalysis(store_covariance=True).fit(X8_tr, y8_tr)
qda8 = QuadraticDiscriminantAnalysis().fit(X8_tr, y8_tr)
rejects = {
    "per-test +/-3 sd": (np.abs((X8_te - mu_g) / sd_g) > 3).any(1),
    "Mahalanobis (good only)": mahal2(X8_te, mu_g, S_g) > lim8,
    "LDA P(bad) > 0.5": lda8.predict_proba(X8_te)[:, 1] > 0.5,
    "QDA P(bad) > 0.5": qda8.predict_proba(X8_te)[:, 1] > 0.5,
}


def screen_table(rej_dict, y):
    rows = []
    for name, rej in rej_dict.items():
        nb, ng = int(np.sum(y == 1)), int(np.sum(y == 0))
        caught, over = int(np.sum(rej & (y == 1))), int(np.sum(rej & (y == 0)))
        rows.append([name, nb, caught, nb - caught, caught / nb, ng, over, over / ng])
    return pd.DataFrame(rows, columns=["screen", "n bad", "caught", "escapes", "capture", "n good", "overkill", "overkill rate"])


print(screen_table(rejects, y8_te).to_string(index=False))
"""),
code(r"""
gx, gy = np.meshgrid(np.linspace(X8[:, 0].min() - 0.5, X8[:, 0].max() + 0.5, 300), np.linspace(X8[:, 1].min() - 0.5, X8[:, 1].max() + 0.5, 300))
GG = np.column_stack([gx.ravel(), gy.ravel()])
fig, ax = new_figure("Per-test box vs Mahalanobis ellipse vs LDA / QDA", "vref (mV)", "iq (uA)", figsize=(8, 6))
ax.scatter(*X8_te[y8_te == 0].T, s=8, alpha=0.5, label="good (test half)")
ax.scatter(*X8_te[y8_te == 1].T, s=14, color="C3", label="bad (test half)")
lo, hi = mu_g - 3 * sd_g, mu_g + 3 * sd_g
ax.plot([lo[0], hi[0], hi[0], lo[0], lo[0]], [lo[1], lo[1], hi[1], hi[1], lo[1]], "k--", label="per-test limits")
ax.plot(*ellipse_xy(mu_g, S_g, np.sqrt(lim8)).T, color="C2", lw=2, label="Mahalanobis limit")
ax.contour(gx, gy, lda8.predict_proba(GG)[:, 1].reshape(gx.shape), levels=[0.5], colors="C4", linewidths=2)
ax.contour(gx, gy, qda8.predict_proba(GG)[:, 1].reshape(gx.shape), levels=[0.5], colors="C1", linewidths=2)
ax.plot([], [], color="C4", label="LDA boundary")
ax.plot([], [], color="C1", label="QDA boundary")
ax.legend(fontsize=8)
plt.show()
"""),
md(r"""
**Reading the result.**
- The per-test box catches only the few bad dies that leave one window. The defect hides *between* the limits: it is visible only in the **combination** of the two tests. Mahalanobis measures distance along the narrow axis of the good cloud, where the bad dies are many standard deviations away.
- The Mahalanobis screen was built **without a single bad example**. That is its strength in production (new mechanisms are caught too) and its limit (it cannot tell a harmless new corner from a defect).
- LDA and QDA use the labels to place the boundary where the classes cross. Here the bad cloud has a different shape (lower correlation) from the good one, so QDA, which bends around it, catches more than LDA's straight line; with only 50 bad training dies that extra flexibility is not free (Part 4.4), so confirm it by cross-validation before trusting it.
- Move the threshold (0.5) or the $\chi^2$ quantile to trade overkill for escapes; always print the table.

**What this does not support:** the data are synthetic and Gaussian by construction; a real screen must be validated on lots the model never saw, with the escape rate confirmed by final test or field returns, and per lot as well as pooled.
"""),
md(r"""
### 8.2 The threshold trade-off as a curve
"""),
code(r"""
thr = np.linspace(0.01, 0.99, 99)
p8 = lda8.predict_proba(X8_te)[:, 1]
cap = [np.mean(p8[y8_te == 1] > t) for t in thr]
ovk = [np.mean(p8[y8_te == 0] > t) for t in thr]
fig, ax = new_figure("LDA screen: capture vs overkill as the threshold moves", "posterior threshold", "rate")
ax.plot(thr, cap, label="capture (bad rejected)")
ax.plot(thr, ovk, label="overkill (good rejected)")
ax.axvline(0.5, color="k", ls=":")
ax.legend()
plt.show()
""")]

# ---------------------------------------------------------------- summary
LESSON += [md(r"""
## Summary

- LDA/QDA model every class as a Gaussian cloud and classify with Bayes' rule; the boundary is linear with a shared covariance (LDA) and quadratic with per-class covariances (QDA).
- Parameters are averages: priors $n_k/n$, class means, (pooled) covariance. No iterations.
- Mahalanobis distance = Euclidean distance after whitening; $d_M^2 \sim \chi^2_p$ gives multivariate limits.
- Fisher's criterion $w^\top S_B w / w^\top S_W w$ leads to the eigenproblem $S_Bw = \lambda S_Ww$; for two classes $w \propto S_W^{-1}(\mu_1-\mu_0)$, the LDA direction. At most $K-1$ directions: supervised dimensionality reduction.
- Check the class shapes (Q-Q of $d_M^2$), compare LDA vs QDA by CV, shrink the covariance when $p$ is large, and set the priors to production rates.
- Next: m13 k-nearest neighbours, a model with no distribution assumption at all.
""")]

# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = r"""
import numpy as np
import pandas as pd
from scipy import stats, linalg
from scipy.spatial.distance import mahalanobis
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.covariance import shrunk_covariance
from sklearn.model_selection import train_test_split
from dslearn.data import paired_parametrics
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m12_lda_qda")
df = paired_parametrics(n_good=900, n_bad=100, rho=0.9, seed=11)
X = df[["vref_mv", "iq_ua"]].to_numpy()
y = df["bad"].to_numpy()
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.4, stratify=y, random_state=0)
_lda = LinearDiscriminantAnalysis(solver="lsqr", store_covariance=True).fit(X_tr, y_tr)
print(df.head(), "\ntrain", X_tr.shape, "test", X_te.shape, "bad rate", y.mean())
"""

TASKS = [
    (r"""**Task 1 (priors and class means).** From the **training** rows compute `priors` (shape (2,): fraction of class 0 and class 1) and `means` (shape (2, 2): row $k$ = mean of class $k$) (Part 2.5).""",
     "priors = None     # YOUR CODE HERE\nmeans = None",
     "priors = np.array([np.mean(y_tr == 0), np.mean(y_tr == 1)])\nmeans = np.array([X_tr[y_tr == k].mean(0) for k in (0, 1)])",
     r"""check_array("T1 priors", priors, _lda.priors_)
check_array("T1 means", means, _lda.means_)"""),
    (r"""**Task 2 (shared covariance, MLE).** Compute `Sigma` $= S_W/n$, the within-class scatter divided by the number of training rows (Part 2.5). This is what sklearn stores in `covariance_`.""",
     "Sigma = None      # YOUR CODE HERE",
     "Sigma = sum((X_tr[y_tr == k] - means[k]).T @ (X_tr[y_tr == k] - means[k]) for k in (0, 1)) / X_tr.shape[0]",
     r"""check_array("T2 Sigma", Sigma, _lda.covariance_)"""),
    (r"""**Task 3 (Mahalanobis distance).** Write `mahalanobis2(x, mu, S)` returning the **squared** Mahalanobis distance of one point `x` (shape (p,)) from `mu` under covariance `S` (Part 2.6).""",
     "def mahalanobis2(x, mu, S):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def mahalanobis2(x, mu, S):\n    d = np.asarray(x, dtype=float) - np.asarray(mu, dtype=float)\n    return float(d @ np.linalg.solve(S, d))",
     r"""_S = np.array([[2.0, 0.9], [0.9, 1.0]])
_cases = [((np.array([1.0, 2.0]), np.zeros(2), _S), mahalanobis([1.0, 2.0], [0, 0], np.linalg.inv(_S)) ** 2),
          ((np.array([0.5, -1.0]), np.array([1.0, 1.0]), np.eye(2)), 4.25),
          ((X_te[0], _lda.means_[0], _lda.covariance_), mahalanobis(X_te[0], _lda.means_[0], np.linalg.inv(_lda.covariance_)) ** 2)]
check_function("T3 mahalanobis2", mahalanobis2, _cases)"""),
    (r"""**Task 4 (the LDA line).** Using `priors`, `means`, `Sigma`, compute the two-class weight vector `w` $=\Sigma^{-1}(\mu_1-\mu_0)$ and the bias `b` $= -\frac12(\mu_1^\top\Sigma^{-1}\mu_1 - \mu_0^\top\Sigma^{-1}\mu_0) + \log(\pi_1/\pi_0)$ (Part 2.4).""",
     "w = None          # YOUR CODE HERE\nb = None",
     "_Si = np.linalg.inv(Sigma)\nw = _Si @ (means[1] - means[0])\nb = -0.5 * (means[1] @ _Si @ means[1] - means[0] @ _Si @ means[0]) + np.log(priors[1] / priors[0])",
     r"""check_array("T4 w", w, _lda.coef_[0], tol=1e-6)
check("T4 b", b, _lda.intercept_[0], tol=1e-6)"""),
    (r"""**Task 5 (LDA posterior).** Compute `p_lda`, the probability of "bad" for every **test** row, as $\sigma(w^\top x + b)$.""",
     "p_lda = None      # YOUR CODE HERE",
     "p_lda = 1 / (1 + np.exp(-(X_te @ w + b)))",
     r"""check_array("T5 p_lda", p_lda, _lda.predict_proba(X_te)[:, 1], tol=1e-6)"""),
    (r"""**Task 6 (QDA from scratch).** Fit one covariance per class on the training rows (divide by $n_k$, as sklearn does), compute $\delta_k(x) = \log\pi_k - \frac12\log|\Sigma_k| - \frac12 d_M^2(x,\mu_k)$ for every test row and return `p_qda` $= P(\text{bad}\mid x)$ by a softmax of the two discriminants (Parts 2.2-2.3).""",
     "p_qda = None      # YOUR CODE HERE",
     "_d = []\nfor k in (0, 1):\n    _D = X_tr[y_tr == k] - means[k]\n    _Sk = _D.T @ _D / _D.shape[0]\n    _E = X_te - means[k]\n    _q = np.einsum('ij,jk,ik->i', _E, np.linalg.inv(_Sk), _E)\n    _d.append(np.log(priors[k]) - 0.5 * np.linalg.slogdet(_Sk)[1] - 0.5 * _q)\np_qda = 1 / (1 + np.exp(_d[0] - _d[1]))",
     r"""check_array("T6 p_qda", p_qda, QuadraticDiscriminantAnalysis().fit(X_tr, y_tr).predict_proba(X_te)[:, 1], tol=1e-6)"""),
    (r"""**Task 7 (Fisher direction).** Solve the generalised eigenproblem $S_B w = \lambda S_W w$ (use `scipy.linalg.eigh(S_B, S_W)` with $S_B = \sum_k n_k(\mu_k-\bar\mu)(\mu_k-\bar\mu)^\top$, $S_W$ the within-class scatter) and return `w_fisher`: the top eigenvector scaled to **unit length** with a **positive first element** (Part 2.7).""",
     "w_fisher = None   # YOUR CODE HERE",
     "_mu = X_tr.mean(0)\n_Sb = sum(np.sum(y_tr == k) * np.outer(means[k] - _mu, means[k] - _mu) for k in (0, 1))\n_Sw = Sigma * X_tr.shape[0]\n_lam, _V = linalg.eigh(_Sb, _Sw)\nw_fisher = _V[:, np.argmax(_lam)]\nw_fisher = w_fisher / np.linalg.norm(w_fisher)\nw_fisher = w_fisher * np.sign(w_fisher[0])",
     r"""_v = LinearDiscriminantAnalysis(solver="eigen").fit(X_tr, y_tr).scalings_[:, 0]
_v = _v / np.linalg.norm(_v) * np.sign(_v[0])
check_array("T7 w_fisher", w_fisher, _v, tol=1e-6)"""),
    (r"""**Task 8 (per-test limits vs Mahalanobis).** Using only the **good training** dies, compute their mean, their sd (`ddof=1`) and covariance (`np.cov`). On the **test** rows:
- per-test screen: reject if any test is more than 3 sd from the good mean;
- Mahalanobis screen: reject if $d_M^2 > \chi^2_{2,\,0.9973}$ (`stats.chi2.ppf(0.9973, 2)`).

Return `box_capture`, `maha_capture` (fraction of bad test dies rejected) and `box_overkill`, `maha_overkill` (fraction of good test dies rejected) (Part 8).""",
     "box_capture = None     # YOUR CODE HERE\nbox_overkill = None\nmaha_capture = None\nmaha_overkill = None",
     "_g = X_tr[y_tr == 0]\n_m, _s, _C = _g.mean(0), _g.std(0, ddof=1), np.cov(_g.T)\n_rb = (np.abs((X_te - _m) / _s) > 3).any(1)\n_rm = np.array([mahalanobis2(x, _m, _C) for x in X_te]) > stats.chi2.ppf(0.9973, 2)\nbox_capture, box_overkill = _rb[y_te == 1].mean(), _rb[y_te == 0].mean()\nmaha_capture, maha_overkill = _rm[y_te == 1].mean(), _rm[y_te == 0].mean()",
     r"""_g = pd.DataFrame(X_tr[y_tr == 0], columns=["a", "b"])
_z = (pd.DataFrame(X_te, columns=["a", "b"]) - _g.mean()) / _g.std()
_rb = (_z.abs() > 3).any(axis=1).to_numpy()
_Ci = np.linalg.inv(_g.cov().to_numpy())
_rm = np.array([mahalanobis(x, _g.mean().to_numpy(), _Ci) ** 2 for x in X_te]) > stats.chi2.ppf(0.9973, 2)
check("T8 box_capture", box_capture, _rb[y_te == 1].mean())
check("T8 box_overkill", box_overkill, _rb[y_te == 0].mean())
check("T8 maha_capture", maha_capture, _rm[y_te == 1].mean())
check("T8 maha_overkill", maha_overkill, _rm[y_te == 0].mean())"""),
    (r"""**Task 9 (shrinkage by hand).** Shrink `Sigma` toward its scaled identity with $\alpha = 0.3$: `Sigma_shrunk` $= (1-\alpha)\Sigma + \alpha\,\frac{\operatorname{tr}\Sigma}{p} I$. Also return `cond_ratio` = condition number of `Sigma` divided by the condition number of `Sigma_shrunk` (`np.linalg.cond`) (Part 5.2).""",
     "Sigma_shrunk = None   # YOUR CODE HERE\ncond_ratio = None",
     "Sigma_shrunk = 0.7 * Sigma + 0.3 * np.trace(Sigma) / 2 * np.eye(2)\ncond_ratio = np.linalg.cond(Sigma) / np.linalg.cond(Sigma_shrunk)",
     r"""_ss = shrunk_covariance(_lda.covariance_, 0.3)
check_array("T9 Sigma_shrunk", Sigma_shrunk, _ss)
check("T9 cond_ratio", cond_ratio, np.linalg.cond(_lda.covariance_) / np.linalg.cond(_ss))"""),
    (r"""**Task 10 (LDA vs QDA on held-out data).** With sklearn (default settings), fit LDA and QDA on the training rows and return the **test** accuracies `acc_lda`, `acc_qda` and the test log-losses `ll_lda`, `ll_qda` (`sklearn.metrics.log_loss`).""",
     "acc_lda = None    # YOUR CODE HERE\nacc_qda = None\nll_lda = None\nll_qda = None",
     "from sklearn.metrics import log_loss\n_l = LinearDiscriminantAnalysis().fit(X_tr, y_tr)\n_q = QuadraticDiscriminantAnalysis().fit(X_tr, y_tr)\nacc_lda, acc_qda = _l.score(X_te, y_te), _q.score(X_te, y_te)\nll_lda, ll_qda = log_loss(y_te, _l.predict_proba(X_te)), log_loss(y_te, _q.predict_proba(X_te))",
     r"""_pl = _lda.predict_proba(X_te)[:, 1]
_pq = QuadraticDiscriminantAnalysis().fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
check("T10 acc_lda", acc_lda, np.mean((_pl > 0.5) == y_te))
check("T10 acc_qda", acc_qda, np.mean((_pq > 0.5) == y_te))
from sklearn.metrics import log_loss as _ll
check("T10 ll_lda", ll_lda, _ll(y_te, np.c_[1 - _pl, _pl]))
check("T10 ll_qda", ll_qda, _ll(y_te, np.c_[1 - _pq, _pq]))"""),
    (r"""**Task 11 (production priors).** Production has only 1 % bad dies. Correct the LDA posterior `p_lda` with the log-odds shift of Part 7.5 (training priors = `priors`, new priors = [0.99, 0.01]) and return `p_prod` for every test row, plus `n_reject_prod` = number of test rows with `p_prod > 0.5`.""",
     "p_prod = None     # YOUR CODE HERE\nn_reject_prod = None",
     "_lo = np.log(p_lda / (1 - p_lda)) + np.log(0.01 / 0.99) - np.log(priors[1] / priors[0])\np_prod = 1 / (1 + np.exp(-_lo))\nn_reject_prod = int(np.sum(p_prod > 0.5))",
     r"""_pp = LinearDiscriminantAnalysis(priors=[0.99, 0.01]).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
check_array("T11 p_prod", p_prod, _pp, tol=1e-6)
check("T11 n_reject_prod", n_reject_prod, int(np.sum(_pp > 0.5)))"""),
    (r"""**Task 12 (interpretation).** Answer from the lesson and your results:
- `lda_boundary`: shape of the LDA decision boundary in 2-D: `"line"`, `"ellipse"` or `"any conic"`?
- `qda_boundary`: same question for QDA.
- `needs_bad_examples`: which screen of Task 8 / Task 10 can be built from good dies only: `"mahalanobis"` or `"lda"`?
- `maha_beats_box`: did the Mahalanobis screen capture more bad dies than the per-test limits? (`True` / `False`)
- `rescale_changes_lda`: does converting `vref` from mV to V change LDA predictions? (`True` / `False`)""",
     "lda_boundary = None    # YOUR CODE HERE\nqda_boundary = None\nneeds_bad_examples = None\nmaha_beats_box = None\nrescale_changes_lda = None",
     "lda_boundary = 'line'\nqda_boundary = 'any conic'\nneeds_bad_examples = 'mahalanobis'\nmaha_beats_box = bool(maha_capture > box_capture)\nrescale_changes_lda = False",
     r"""check("T12 lda_boundary", lda_boundary, "line")
check("T12 qda_boundary", qda_boundary, "any conic")
check("T12 needs_bad_examples", needs_bad_examples, "mahalanobis")
check("T12 maha_beats_box", maha_beats_box, True)
check("T12 rescale_changes_lda", rescale_changes_lda, False)"""),
]


def build(kind: str):
    head = (f"# m12 LDA / QDA: {kind}\n\n"
            "Data: 1000 dies with two correlated wafer-sort parametrics (`vref_mv`, `iq_ua`) and a label "
            "`bad` (1 = defect mechanism), split 60/40 into `X_tr, y_tr` and `X_te, y_te`. Write your code in the "
            "cells marked `# YOUR CODE HERE`, then run the check cell below it. Tasks build on each other: run them in order.")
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
