"""Generate the m19 Gaussian mixture / EM notebooks (lesson, assignment, solution) with nbformat.
Run: conda run -n ds_learning python scripts/make_m19.py
Idempotent: overwrites the three notebooks in modules/b3_unsupervised/m19_gmm_em/.
Follows the full 8-part model template (course/module_template.md), same structure as make_m15.py.
"""
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
OUT = Path(__file__).resolve().parent.parent / "modules" / "b3_unsupervised" / "m19_gmm_em"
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
from matplotlib.patches import Ellipse
from scipy import stats
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import adjusted_rand_score
from dslearn.data import bimodal_population
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m19_gmm_em")
use_style()
warnings.filterwarnings("ignore", category=ConvergenceWarning)
np.set_printoptions(precision=4, suppress=True)
pd.set_option("display.precision", 4)
FEATS = ["vth_mv", "log10_ileak"]
def ellipse(ax, mu, S, color, n_sd=2.0, **kw):
    vals, vecs = np.linalg.eigh(S)
    ang = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    w, h = 2 * n_sd * np.sqrt(vals[::-1])
    ax.add_patch(Ellipse(mu, w, h, angle=ang, fill=False, color=color, lw=2, **kw))
"""
LESSON = []
# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m19 Gaussian mixtures and the EM algorithm: lesson
**Question the model answers:** *"These dies look like a mix of a few bell-shaped populations. How many, where are they, how wide and tilted is each one, and what is the probability that this particular die belongs to each?"* A Gaussian mixture model (GMM) is k-means grown up: every cluster gets its own mean, its own **covariance** (an ellipse instead of a circle) and its own share of the dies, and every die gets a **probability** of membership instead of a hard label.
In test engineering this is the model behind *bimodal* parametric histograms: two implant doses in one lot, a drifted furnace, a tester-site offset, a mixed wafer batch. The probability of membership is a screening score: "reject the dies that are more than 50 % likely to come from the bad population".
| Part | Content |
|---|---|
| 1 | How it thinks: a mixture density, soft clustering, ellipses |
| 2 | The math: mixture likelihood, latent variable, EM derived from the ELBO (m04 likelihood, m06 KL), E-step and M-step formulas, monotone likelihood |
| 3 | Build it from scratch in NumPy: EM for all four covariance types, matched to `GaussianMixture` exactly; k-means as the small-variance limit |
| 4 | Statistics: BIC / AIC for the number of components, soft vs hard, identifiability, local maxima |
| 5 | Data: scaling (when it matters), outliers, singular covariances, dimension |
| 6 | Library: `GaussianMixture` (every parameter) |
| 7 | Failure modes, each with a check: collapsing component, non-Gaussian clusters, wrong $k$, label switching |
| 8 | Apply to test data: two process populations, P(bad population) screening judged by capture / overkill / escapes on a new lot |
**Prerequisites:** m03 (multivariate normal, Bayes' rule), m04 (maximum likelihood), m06 (KL divergence), m12 (Gaussian class densities, QDA), m18 (k-means).
**References used in this module**
- Practical Statistics for Data Scientists (Bruce, Bruce & Gedeck, 2nd ed.) › Chapter 7. Unsupervised Learning › Model-Based Clustering / Mixtures of Normals › p.330-331 (each record from one of $K$ multivariate normals with its own $\mu$ and $\Sigma$; `GaussianMixture`, `means_`, `covariances_`; a wide component can absorb long tails).
- Practical Statistics for Data Scientists › Chapter 7 › Model-Based Clustering / Selecting the Number of Clusters › p.333-334 (BIC trades fit against the number of parameters; sklearn's BIC is minimised; loop over `n_components` and `covariance_type`).
- NIST/SEMATECH e-Handbook of Statistical Methods › 1. Exploratory Data Analysis › 1.4.2.9.2 Graphical Output and Interpretation › p.599-601 (AIC and BIC: smaller is better; $\exp(-\text{BIC}/2)$ gives approximate posterior model probabilities).
"""),
code(SETUP_LESSON)]
# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks
Imagine the lot was built from two recipes. Recipe A made 70 % of the dies with threshold voltage around 450 mV and low leakage; recipe B made 30 % with higher vth and higher leakage, and its spread is wider and tilted differently. Nobody logged which die came from which recipe. A GMM says: *the density of the readings is a weighted sum of bell curves*, finds the weights, centres and shapes, and then for each die computes Bayes' rule (m03):
$$P(\text{recipe B} \mid x) = \frac{\pi_B\,\mathcal N(x \mid \mu_B, \Sigma_B)}{\pi_A\,\mathcal N(x \mid \mu_A, \Sigma_A) + \pi_B\,\mathcal N(x \mid \mu_B, \Sigma_B)}.$$
This is exactly QDA (m12), **except that the labels are unknown**: EM alternates between guessing the labels softly and refitting the Gaussians.
"""),
code(r"""
df = bimodal_population(n=1500, frac_b=0.3, seed=0)
X = df[FEATS].to_numpy()
gm = GaussianMixture(n_components=2, covariance_type="full", random_state=0).fit(X)
P = gm.predict_proba(X)
b = int(np.argmax(gm.means_[:, 0]))                       # the component with the higher vth = population B
fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
axes[0].hist(X[:, 0], bins=60, color="grey")
axes[0].set(title="vth histogram: a shoulder, not two clean peaks", xlabel="vth (mV)")
axes[1].scatter(*X.T, s=5, c="grey", alpha=0.6)
for j, col in zip(range(2), ["C0", "C3"]):
    for s_ in (1, 2):
        ellipse(axes[1], gm.means_[j], gm.covariances_[j], col, n_sd=s_)
axes[1].set(title="GMM: one ellipse (1 and 2 sd) per population", xlabel="vth (mV)", ylabel="log10 ileak")
sc = axes[2].scatter(*X.T, s=5, c=P[:, b], cmap="coolwarm", vmin=0, vmax=1)
fig.colorbar(sc, ax=axes[2], label="P(population B | x)")
axes[2].set(title="soft clustering: probability of membership", xlabel="vth (mV)")
plt.tight_layout()
plt.show()
print("weights", gm.weights_.round(3), "(truth", df.attrs["weights"], ")")
print("means\n", gm.means_.round(3), "\ntruth\n", df.attrs["means"])
"""),
md(r"""
**Key idea to keep:** a GMM is a **density model** (it can generate dies and give a likelihood to any reading) and a **soft clustering** at the same time. The colour in the right plot fades between the populations: dies in the overlap get probabilities near 0.5 and deserve that honesty. k-means would force them to one side.
""")]
# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math, step by step
### 2.1 The mixture density
With $K$ components, weights $\pi_k \ge 0$, $\sum_k \pi_k = 1$, means $\mu_k$ and covariances $\Sigma_k$:
$$p(x \mid \theta) = \sum_{k=1}^{K}\pi_k\,\mathcal N(x \mid \mu_k, \Sigma_k),\qquad \mathcal N(x \mid \mu, \Sigma) = \frac{1}{(2\pi)^{d/2}\lvert\Sigma\rvert^{1/2}}\exp\!\Big(-\tfrac12 (x-\mu)^\top\Sigma^{-1}(x-\mu)\Big).$$
In logs (what the code computes, to avoid underflow): $\log\mathcal N = -\tfrac12\big[d\log 2\pi + \log\lvert\Sigma\rvert + (x-\mu)^\top\Sigma^{-1}(x-\mu)\big]$; the last term is the squared **Mahalanobis distance**.
### 2.2 The latent variable
Introduce a hidden label $z_i \in \{1, \dots, K\}$ ("which recipe made die $i$") with $P(z_i = k) = \pi_k$ and $x_i \mid z_i = k \sim \mathcal N(\mu_k, \Sigma_k)$. Summing the joint over $z$ gives back 2.1: $p(x) = \sum_k p(z = k)\,p(x \mid z = k)$. The posterior of the label is Bayes' rule, the **responsibility**:
$$\gamma_{ik} = P(z_i = k \mid x_i, \theta) = \frac{\pi_k\,\mathcal N(x_i \mid \mu_k, \Sigma_k)}{\sum_{j}\pi_j\,\mathcal N(x_i \mid \mu_j, \Sigma_j)}.$$
### 2.3 Why direct maximum likelihood is hard
The log-likelihood of $n$ independent dies (m04) is
$$\ell(\theta) = \sum_{i=1}^{n}\log\sum_{k=1}^{K}\pi_k\,\mathcal N(x_i \mid \mu_k, \Sigma_k).$$
The **log of a sum** does not split into separate pieces per component: setting the gradient to zero gives equations in which every parameter appears inside $\gamma_{ik}$, which itself depends on all parameters. No closed form. If we **knew** the labels, the complete-data log-likelihood $\sum_i \log\big[\pi_{z_i}\mathcal N(x_i \mid \mu_{z_i}, \Sigma_{z_i})\big]$ would split into $K$ ordinary Gaussian fits (m04, m12). EM exploits this.
### 2.4 The ELBO (evidence lower bound), derived
For one die and **any** distribution $q(z)$ over its label, multiply and divide by $q$ and use Jensen's inequality ($\log$ is concave):
$$\log p(x) = \log\sum_z q(z)\frac{p(x, z)}{q(z)} \ \ge\ \sum_z q(z)\log\frac{p(x, z)}{q(z)} =: \mathcal L(q, \theta).$$
The gap is exactly a KL divergence (m06). Since $p(x, z) = p(z \mid x)\,p(x)$:
$$\mathcal L(q, \theta) = \sum_z q(z)\log\frac{p(z \mid x)\,p(x)}{q(z)} = \log p(x) - \mathrm{KL}\big(q(z)\,\Vert\,p(z \mid x, \theta)\big).$$
So $\log p(x) = \mathcal L(q, \theta) + \mathrm{KL}(q \Vert p(z \mid x))$ with $\mathrm{KL} \ge 0$.
### 2.5 EM = coordinate ascent on the ELBO
- **E-step** (maximise $\mathcal L$ over $q$ with $\theta$ fixed): $\log p(x)$ does not depend on $q$, so maximise by making the KL zero: $q_i(z = k) = p(z = k \mid x_i, \theta^{(t)}) = \gamma_{ik}$. Now the bound is **tight**: $\mathcal L = \ell(\theta^{(t)})$.
- **M-step** (maximise $\mathcal L$ over $\theta$ with $q$ fixed): $\mathcal L = \sum_i\sum_k\gamma_{ik}\log\big[\pi_k\mathcal N(x_i \mid \mu_k, \Sigma_k)\big] + \text{const}$, a **weighted** version of the complete-data likelihood. Write $N_k = \sum_i \gamma_{ik}$ (the effective number of dies in component $k$).
  - $\mu_k$: $\nabla_{\mu_k} = \sum_i \gamma_{ik}\Sigma_k^{-1}(x_i - \mu_k) = 0 \Rightarrow \mu_k = \frac{1}{N_k}\sum_i\gamma_{ik}x_i$.
  - $\Sigma_k$: the same algebra as the Gaussian MLE (m04), with weights: $\Sigma_k = \frac{1}{N_k}\sum_i\gamma_{ik}(x_i - \mu_k)(x_i - \mu_k)^\top$.
  - $\pi_k$: maximise $\sum_k N_k\log\pi_k$ subject to $\sum_k\pi_k = 1$ with a Lagrange multiplier $\lambda$: $N_k/\pi_k = \lambda \Rightarrow \pi_k = N_k/n$.
**Monotonicity.** $\ell(\theta^{(t+1)}) \ge \mathcal L(q^{(t)}, \theta^{(t+1)}) \ge \mathcal L(q^{(t)}, \theta^{(t)}) = \ell(\theta^{(t)})$: the first inequality is the ELBO bound, the second is the M-step, the equality is the tight E-step. **The log-likelihood never decreases.** Like Lloyd's algorithm (m18) it converges to a **local** maximum (or a saddle), so starts matter.
### 2.6 Covariance types (what sklearn calls `covariance_type`)
| type | $\Sigma_k$ | M-step | parameters for the covariances |
|---|---|---|---|
| `full` | any SPD matrix per component | $\frac{1}{N_k}\sum_i\gamma_{ik}(x_i-\mu_k)(x_i-\mu_k)^\top$ | $K\,d(d+1)/2$ |
| `tied` | one shared $\Sigma$ | $\frac1n\sum_k\sum_i\gamma_{ik}(x_i-\mu_k)(x_i-\mu_k)^\top$ | $d(d+1)/2$ |
| `diag` | diagonal per component (axis-aligned ellipses) | the diagonal of `full` | $K\,d$ |
| `spherical` | $\sigma_k^2 I$ per component (circles) | the mean of the `diag` variances | $K$ |
`tied` with known labels is LDA, `full` is QDA (m12). sklearn adds `reg_covar` (default $10^{-6}$) to every diagonal so that no $\Sigma_k$ becomes singular.
### 2.7 k-means as a limit of the GMM
Fix $\Sigma_k = \sigma^2 I$ and $\pi_k = 1/K$ for all $k$. Then
$$\gamma_{ik} = \frac{\exp(-\lVert x_i - \mu_k\rVert^2/2\sigma^2)}{\sum_j\exp(-\lVert x_i - \mu_j\rVert^2/2\sigma^2)} \xrightarrow{\ \sigma \to 0\ } \begin{cases}1 & k = \arg\min_j\lVert x_i - \mu_j\rVert^2\\ 0 & \text{otherwise}\end{cases}$$
(the nearest centroid wins by an exponentially large factor). The E-step becomes the k-means assign step and the M-step $\mu_k = \sum_i\gamma_{ik}x_i/N_k$ becomes the k-means update. **k-means is EM for a GMM with equal, spherical, vanishing variances**: this is why k-means assumes round clusters of equal width (m18 Part 4.1).
### 2.8 Choosing $K$: BIC and AIC
With $p$ free parameters ($Kd$ means, $K-1$ weights, plus the covariance count of 2.6) and maximised log-likelihood $\hat\ell$:
$$\text{AIC} = -2\hat\ell + 2p,\qquad \text{BIC} = -2\hat\ell + p\log n .$$
Both are minimised (PSDS › Ch. 7 › Selecting the Number of Clusters › p.333: sklearn's BIC is minimised, R's mclust flips the sign). BIC's penalty grows with $n$, so it prefers fewer components; it approximates $-2\log p(\text{data} \mid \text{model})$, so $\exp(-\Delta\text{BIC}/2)$ is roughly a Bayes factor (NIST › 1.4.2.9.2 › p.601).
""")]
# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy only)
`em(X, w, M, S, n_iter, cov_type)` runs E-step / M-step pairs, keeping the log-likelihood at every E-step. To compare with sklearn exactly, we start sklearn from the **same** parameters (`weights_init`, `means_init`, `precisions_init`), set `tol=0` so it runs exactly `max_iter` iterations, and copy two details of its M-step: `reg_covar` added to the diagonal and $N_k + 10\varepsilon$ (machine epsilon) in the denominators.
"""),
code(r"""
REG = 1e-6
def log_gauss(X, mu, S):
    d = X.shape[1]
    L = np.linalg.cholesky(S)
    sol = np.linalg.solve(L, (X - mu).T)                   # L^{-1}(x - mu): its squared norm is the Mahalanobis distance
    return -0.5 * (d * np.log(2 * np.pi) + 2 * np.log(np.diag(L)).sum() + (sol ** 2).sum(0))
def to_full(cov, cov_type, K, d):
    if cov_type == "full":
        return cov
    if cov_type == "tied":
        return np.repeat(cov[None], K, 0)
    if cov_type == "diag":
        return np.array([np.diag(c) for c in cov])
    return np.array([c * np.eye(d) for c in cov])         # spherical
def e_step(X, w, M, Sf):
    logp = np.column_stack([np.log(w[k]) + log_gauss(X, M[k], Sf[k]) for k in range(len(w))])
    lse = logsumexp(logp, axis=1)
    return np.exp(logp - lse[:, None]), lse.mean()           # responsibilities, mean log-likelihood
def m_step(X, R, cov_type="full", reg=REG):
    n, d = X.shape
    Nk = R.sum(0) + 10 * np.finfo(float).eps
    M = (R.T @ X) / Nk[:, None]
    w = Nk / Nk.sum()
    if cov_type == "full":
        cov = np.array([((R[:, k] * (X - M[k]).T) @ (X - M[k])) / Nk[k] + reg * np.eye(d) for k in range(len(Nk))])
    elif cov_type == "tied":
        cov = (X.T @ X - (Nk * M.T) @ M) / Nk.sum() + reg * np.eye(d)
    else:
        diag = (R.T @ (X * X)) / Nk[:, None] - 2 * M * (R.T @ X) / Nk[:, None] + M ** 2 + reg
        cov = diag if cov_type == "diag" else diag.mean(1)
    return w, M, cov
def em(X, w, M, cov, n_iter=50, cov_type="full"):
    K, d = M.shape
    ll = []
    for _ in range(n_iter):
        R, l = e_step(X, w, M, to_full(cov, cov_type, K, d))
        ll.append(l)
        w, M, cov = m_step(X, R, cov_type)
    return w, M, cov, np.array(ll)
def precisions(cov, cov_type):
    if cov_type in ("full", "tied"):
        return np.linalg.inv(cov)
    return 1.0 / cov
lab0 = KMeans(n_clusters=2, n_init=1, random_state=0).fit_predict(X)
R0 = np.eye(2)[lab0]
for ct in ["full", "tied", "diag", "spherical"]:
    w0, M0, c0 = m_step(X, R0, ct)
    w_, M_, c_, ll_ = em(X, w0, M0, c0, n_iter=30, cov_type=ct)
    sk = GaussianMixture(n_components=2, covariance_type=ct, weights_init=w0, means_init=M0,
                         precisions_init=precisions(c0, ct), max_iter=30, tol=0).fit(X)
    print(f"{ct:9s}: max|means diff| {np.abs(M_ - sk.means_).max():.1e}, max|cov diff| {np.abs(c_ - sk.covariances_).max():.1e}, "
          f"loglik ours {ll_[-1]:.6f} vs sklearn lower_bound_ {sk.lower_bound_:.6f}, never decreases: {bool(np.all(np.diff(ll_) >= -1e-10))}")
"""),
md(r"""
**Checking the E-step against scipy.** `log_gauss` must equal `scipy.stats.multivariate_normal.logpdf`, and our responsibilities must equal `predict_proba` of the fitted sklearn model.
"""),
code(r"""
print("log density vs scipy:", np.abs(log_gauss(X, gm.means_[0], gm.covariances_[0]) - stats.multivariate_normal(gm.means_[0], gm.covariances_[0]).logpdf(X)).max())
R_ours, _ = e_step(X, gm.weights_, gm.means_, gm.covariances_)
print("responsibilities vs predict_proba:", np.abs(R_ours - gm.predict_proba(X)).max())
w0, M0, c0 = m_step(X, R0, "full")
_, _, _, ll_full = em(X, w0, M0, c0, n_iter=60)
fig, ax = new_figure("EM: mean log-likelihood per iteration", "iteration", "mean log-likelihood")
ax.plot(np.arange(1, 61), ll_full, "o-", ms=3)
plt.show()
"""),
md(r"""
**k-means as the limit (2.7).** EM with $\Sigma_k = \sigma^2 I$ fixed and equal weights, on standardised data, started from the same centroids as `KMeans`: as $\sigma$ shrinks the responsibilities become 0/1 and the means become the k-means centroids.
"""),
code(r"""
Xz = (X - X.mean(0)) / X.std(0)
C0 = Xz[[0, 1]]
kmz = KMeans(n_clusters=2, init=C0, n_init=1, algorithm="lloyd", tol=0).fit(Xz)
for sigma in [1.0, 0.3, 0.1, 0.02]:
    Mu = C0.copy()
    for _ in range(100):
        logp = -((Xz[:, None, :] - Mu[None]) ** 2).sum(-1) / (2 * sigma ** 2)
        R = np.exp(logp - logsumexp(logp, axis=1, keepdims=True))
        Mu = (R.T @ Xz) / R.sum(0)[:, None]
    print(f"sigma = {sigma:4.2f}: mean max responsibility {R.max(1).mean():.4f}, max |mu - k-means centroid| {np.abs(Mu - kmz.cluster_centers_).max():.2e}")
"""),
md(r"""
The from-scratch EM reproduces `GaussianMixture` for all four covariance types to machine precision, its log-likelihood never decreases, and with vanishing spherical variances it turns into k-means. From now on we use sklearn.
""")]
# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. The statistics behind it
### 4.1 Assumptions
| # | Assumption | In words | If it is wrong |
|---|---|---|---|
| G1 | Each population is Gaussian | elliptical, light tails | a skewed or heavy-tailed population is split into several components (PSDS p.331: a wide component absorbs the tails) |
| G2 | Independent dies | the likelihood is a product | dies of one wafer share causes; BIC over-rewards components |
| G3 | $K$ is right | the number of populations | over-fitting with large $K$; choose with BIC |
| G4 | Enough dies per component | $\Sigma_k$ needs at least $d+1$ dies, preferably $\gg d^2$ | a component can collapse onto one die (7.1) |
### 4.2 BIC and AIC across $K$ and covariance types
"""),
code(r"""
rows = []
for ct in ["full", "tied", "diag", "spherical"]:
    for K in range(1, 7):
        g = GaussianMixture(n_components=K, covariance_type=ct, n_init=3, random_state=0).fit(X)
        rows.append({"cov": ct, "K": K, "BIC": g.bic(X), "AIC": g.aic(X), "params": g._n_parameters()})
ic = pd.DataFrame(rows)
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ct, g_ in ic.groupby("cov"):
    axes[0].plot(g_["K"], g_["BIC"], "o-", label=ct)
    axes[1].plot(g_["K"], g_["AIC"], "o-", label=ct)
axes[0].set(title="BIC (lower is better)", xlabel="n_components K")
axes[1].set(title="AIC (lower is better)", xlabel="n_components K")
axes[0].legend()
plt.tight_layout()
plt.show()
best = ic.loc[ic["BIC"].idxmin()]
print("BIC choice:", best["cov"], "K =", int(best["K"]), "; AIC choice:", ic.loc[ic["AIC"].idxmin(), ["cov", "K"]].tolist())
g2 = GaussianMixture(2, covariance_type="full", random_state=0).fit(X)
n_ = len(X)
p_ = 2 * 2 + 2 * 3 + 1
print(f"BIC by hand: -2*n*score + p*log(n) = {-2 * n_ * g2.score(X) + p_ * np.log(n_):.4f};  sklearn {g2.bic(X):.4f}  (p = {p_})")
bf = ic[ic["cov"] == "full"].set_index("K")["BIC"]
print("approximate posterior probability of K (full), exp(-BIC/2) normalised:", (np.exp(-(bf - bf.min()) / 2) / np.exp(-(bf - bf.min()) / 2).sum()).round(4).to_dict())
"""),
md(r"""
### 4.3 Soft vs hard clustering
Hard labels `predict` = $\arg\max_k\gamma_{ik}$ throw away the uncertainty. The **entropy** of a die's responsibilities (m06), $-\sum_k\gamma_{ik}\log\gamma_{ik}$, is 0 for a sure die and $\log K$ for a die in the middle. In screening, the uncertain dies are exactly where a second measurement (retest, extra test) pays off.
### 4.4 Identifiability and label switching
Swapping the component numbers gives the same likelihood: component 0 has no fixed meaning. Name components by a property (here: the one with the higher vth is "B"). Different starts can also converge to different **local** maxima: use `n_init > 1` and keep the highest likelihood.
"""),
code(r"""
Pg = g2.predict_proba(X)
ent = -(Pg * np.log(np.clip(Pg, 1e-300, 1))).sum(1)
print(f"dies with max responsibility < 0.8: {(Pg.max(1) < 0.8).sum()} of {len(X)};  mean entropy {ent.mean():.3f} nats (max log 2 = {np.log(2):.3f})")
print("hard GMM labels vs truth ARI:", round(adjusted_rand_score(df["pop"], g2.predict(X)), 3),
      "; k-means on z-scores ARI:", round(adjusted_rand_score(df["pop"], KMeans(2, n_init=10, random_state=0).fit_predict(Xz)), 3))
lls = [GaussianMixture(3, n_init=1, init_params="random", random_state=s).fit(X).lower_bound_ for s in range(10)]
print("K = 3, random starts: final mean log-likelihood per seed", np.round(lls, 4))
""")]
# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data: what a GMM needs
### 5.1 Scaling: matters less than for k-means, but still matters
Mathematically a `full` GMM is **affine-equivariant**: changing units (mV to V) or rotating the axes changes $\mu_k$ and $\Sigma_k$ accordingly and leaves the likelihood ranking and the responsibilities unchanged, because the Mahalanobis distance adapts. Two exceptions: `reg_covar` = $10^{-6}$ is an absolute number (with vth in V the variance is about $2\times10^{-4}$, and $10^{-6}$ already shifts the responsibilities by a few %, see below), and the `diag` / `spherical` types are not rotation-invariant and `spherical` needs comparable units like k-means. A third exception: the k-means start (`init_params`) is not scale-invariant, so compare from equivalent starts. Recommendation: standardise anyway, or at least check that the variances are far above `reg_covar`.
### 5.2 Outliers
A die at 20 sd has a tiny density under every component, so it gets responsibilities from the component whose tails are least thin, and drags its covariance. Remove gross outliers first (m25), or allow one extra wide component to absorb them (check BIC).
### 5.3 Singular covariances, missing values, dimension
Two identical readings (a quantised ADC code) or a test that is constant within a population make $\Sigma_k$ singular: `reg_covar` keeps it invertible; raise it to $10^{-4}$ (on z-scores) if the fit warns. `GaussianMixture` refuses NaN. A `full` covariance has $d(d+1)/2$ parameters per component: with 50 tests that is 1275 per component; use `diag`, `tied`, or reduce dimension with PCA (m22) first.
"""),
code(r"""
g_mv = GaussianMixture(2, covariance_type="full", random_state=0).fit(X)
sc_v = np.array([1e-3, 1.0])                           # vth in V instead of mV
X_v = X * sc_v
for reg in [1e-6, 1e-12]:                              # same (equivalent) start, so only reg_covar can differ
    g_v = GaussianMixture(2, covariance_type="full", reg_covar=reg, weights_init=g_mv.weights_, means_init=g_mv.means_ * sc_v,
                          precisions_init=np.linalg.inv(g_mv.covariances_ * np.outer(sc_v, sc_v))).fit(X_v)
    g_m = GaussianMixture(2, covariance_type="full", reg_covar=reg, weights_init=g_mv.weights_, means_init=g_mv.means_,
                          precisions_init=np.linalg.inv(g_mv.covariances_)).fit(X)
    print(f"reg_covar {reg:g}: vth in mV vs V, max |responsibility difference| = {np.abs(g_m.predict_proba(X) - g_v.predict_proba(X_v)).max():.2e}")
print(f"variance of vth in V: {X_v[:, 0].var():.2e}; reg_covar 1e-6 is {1e-6 / X_v[:, 0].var():.1%} of it, enough to change the answer")
for ct in ["spherical", "full"]:
    a = adjusted_rand_score(df["pop"], GaussianMixture(2, covariance_type=ct, random_state=0).fit_predict(X))
    print(f"{ct:9s} on raw units: ARI with the true populations {a:.3f}")
""")]
# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library version: `sklearn.mixture.GaussianMixture` (sklearn 1.9)
| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `n_components` | the number of populations $K$ | the BIC minimum (Part 4.2), checked against physics | more components always raise the likelihood |
| `covariance_type` | shape of each ellipse: `"full"`, `"tied"`, `"diag"`, `"spherical"` (2.6) | `"full"` for a few tests; `"diag"` or `"tied"` for many tests or few dies | full is most flexible but has $Kd(d+1)/2$ covariance parameters |
| `tol` | stop when the mean log-likelihood improves by less than this | `1e-3` (default) | tighter only for exact comparisons (we used 0) |
| `reg_covar` | number added to every covariance diagonal | `1e-6` (default) on z-scores; up to `1e-4` if a component collapses | keeps $\Sigma_k$ invertible (5.3) |
| `max_iter` | maximum EM iterations | `100` (default); `200`-`500` for overlapping populations | EM can be slow when components overlap |
| `n_init` | number of starts; the highest likelihood is kept | `5`-`10` | EM finds local maxima (4.4) |
| `init_params` | how the starting responsibilities are made: `"kmeans"`, `"k-means++"`, `"random"`, `"random_from_data"` | `"kmeans"` (default) | a k-means start is close to a good answer (and is the $\sigma \to 0$ limit) |
| `weights_init`, `means_init`, `precisions_init` | your own starting parameters | `None`; give `means_init` when physics says where the populations are | used in Part 3 for the exact comparison |
| `warm_start` | continue from the last fit when `fit` is called again | `False`; `True` to speed up a loop over similar models (PSDS p.334) | |
| `random_state` | seed of the starts | `0` | reproducible components |
Fitted attributes: `weights_` ($\pi_k$), `means_`, `covariances_` (shape depends on the type), `precisions_`, `converged_`, `n_iter_`, `lower_bound_` (final mean log-likelihood), `lower_bounds_` (per iteration). Methods: `predict_proba` ($\gamma_{ik}$), `predict` (argmax), `score_samples` ($\log p(x)$ per die: a density for anomaly detection, m25), `score` (mean of it), `bic`, `aic`, `sample` (generate synthetic dies).
"""),
code(r"""
g = GaussianMixture(n_components=2, covariance_type="full", n_init=5, random_state=0).fit(X)
print("converged:", g.converged_, " iterations:", g.n_iter_, " lower_bound_:", round(g.lower_bound_, 5))
print("per-iteration lower bounds (first 5):", np.round(g.lower_bounds_[:5], 5))
xs, zs = g.sample(5)
print("5 synthetic dies (vth, log10 ileak) and their component:\n", np.c_[xs.round(3), zs])
print("lowest log-density dies (density view of anomaly detection):", np.sort(g.score_samples(X))[:3].round(2))
""")]
# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes, each with a check you can run
| Failure | Symptom | Check |
|---|---|---|
| Collapsing component | a component with a tiny weight and near-zero variance; likelihood shoots up | weights and `np.linalg.det(covariances_)`; raise `reg_covar`; fewer components (7.1) |
| Non-Gaussian population | a skewed population needs 2-3 components; BIC says $K > $ number of real populations | Q-Q plot of each component; transform (log) first (7.2) |
| Wrong $K$ | components that do not match any physical factor | BIC curve flat; cross-tab components vs lot / site |
| Local maximum | different likelihood for different seeds | `n_init >= 5`; compare `lower_bound_` across seeds (4.4) |
| Label switching | component 0 means different things between runs or lots | name components by their means (Part 8) |
| Overlap | many dies with responsibilities near 0.5 | entropy of $\gamma$ (4.3); report the uncertain dies separately |
### 7.1 Collapse onto duplicated readings
"""),
code(r"""
Xc = np.r_[Xz, np.repeat([[4.0, -4.0]], 6, 0)]          # 6 identical readings (a stuck ADC code)
for reg in [1e-6, 1e-2]:
    gc = GaussianMixture(3, covariance_type="full", reg_covar=reg, random_state=0, n_init=3).fit(Xc)
    k_small = int(np.argmin(gc.weights_))
    print(f"reg_covar {reg:g}: smallest weight {gc.weights_[k_small]:.4f}, its det(Sigma) {np.linalg.det(gc.covariances_[k_small]):.2e}, mean loglik {gc.score(Xc):.3f}")
"""),
md(r"""
### 7.2 A skewed population is split into several components
Leakage in linear units is log-normal (skewed). A GMM on the raw nA values needs extra components to follow the tail; on $\log_{10}$ it needs one. Always look at the histogram and transform first.
"""),
code(r"""
rng = np.random.default_rng(2)
leak = 10 ** rng.normal(-1.0, 0.3, 1500)
for name, v in [("raw nA", leak), ("log10", np.log10(leak))]:
    bics = [GaussianMixture(K, random_state=0).fit(v[:, None]).bic(v[:, None]) for K in range(1, 5)]
    print(f"{name:7s}: BIC picks K = {int(np.argmin(bics)) + 1} for ONE log-normal population")
""")]
# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to test data: two process populations and probability-of-membership screening
**Engineering question.** A lot shows a bimodal vth / leakage cloud. Population B (the higher-vth, leakier recipe) has a much higher FT fail rate. Can we reject at WS the dies that are probably from B, and what does it cost? Protocol:
1. fit the GMM on **lot 1** (no FT data used): choose $K$ and the covariance type by BIC;
2. name the component with the higher vth "B";
3. on **lot 2** (never seen), reject a die when $P(B \mid x) \ge t$, for $t = 0.5$ and a cost-based $t$;
4. report capture, overkill and escapes with $n$, and compare with a classic single upper limit on vth that rejects the same number of dies.
"""),
code(r"""
lot1 = bimodal_population(n=2000, frac_b=0.3, seed=21)
lot2 = bimodal_population(n=2000, frac_b=0.3, seed=22)
X1, X2 = lot1[FEATS].to_numpy(), lot2[FEATS].to_numpy()
cand = [(ct, K, GaussianMixture(K, covariance_type=ct, n_init=5, random_state=0).fit(X1)) for ct in ["full", "tied", "diag"] for K in range(1, 5)]
ct_b, K_b, gmm = min(cand, key=lambda c: c[2].bic(X1))
print(f"lot 1 BIC choice: covariance_type={ct_b}, K={K_b}")
kB = int(np.argmax(gmm.means_[:, 0]))
pB = gmm.predict_proba(X2)[:, kB]
y2 = lot2["ft_fail"].to_numpy()
def metrics(rej, y):
    return {"rejected": int(rej.sum()), "FT fails": int(y.sum()), "capture": float(rej[y == 1].mean()),
            "overkill (good rejected)": int((rej & (y == 0)).sum()), "escapes (bad kept)": int((~rej & (y == 1)).sum())}
rows = []
for t in [0.5, 0.2]:
    rej = pB >= t
    rows.append({"rule": f"GMM P(B|x) >= {t}", **metrics(rej, y2)})
    lim = np.sort(X2[:, 0])[::-1][rej.sum() - 1] if rej.sum() else np.inf
    rows.append({"rule": f"vth >= {lim:.1f} mV (same reject count)", **metrics(X2[:, 0] >= lim, y2)})
rows.append({"rule": "oracle: true population B", **metrics(lot2["pop"].to_numpy() == 1, y2)})
display(pd.DataFrame(rows).set_index("rule").round(3))
print(f"lot 2 dies with 0.2 < P(B) < 0.8 (uncertain): {((pB > 0.2) & (pB < 0.8)).sum()}")
"""),
md(r"""
**How to read it.**
- The GMM rule uses **both** readings and the shape of each population, so at the same number of rejected dies it captures more FT fails (fewer escapes, less overkill) than a single vth limit, which cuts straight through the tilted overlap.
- Even the oracle (knowing the true population) escapes the fails of population A and scraps the good dies of population B: the fail rates are 2 % and 25 %, so membership is a *risk* factor, not a verdict. That limit is set by the physics, not by the model.
- Lowering $t$ from 0.5 to 0.2 trades overkill for capture. Choose $t$ from costs on lot 1, as in m09 and m15, never on the lot you report.
- The uncertain dies ($0.2 < P(B) < 0.8$) are the candidates for a retest or an extra measurement.
**What this result does and does not support.** It supports "on an unseen lot, the posterior $P(B \mid x)$ of a two-component GMM fitted without FT data ranks FT risk better than a single vth limit at equal reject count, with the capture / overkill / escape numbers in the table". It does **not** support: that component B is a physical recipe (confirm with the lot history / split table); that the populations stay Gaussian on another product (check 7.2); thresholds tuned on lot 2; or applying lot 1's GMM when lot 2 has shifted (refit or monitor the log-likelihood with `score_samples`).
### Summary
- A GMM models $p(x) = \sum_k\pi_k\mathcal N(x \mid \mu_k, \Sigma_k)$ with a hidden label per die.
- EM: E-step $\gamma_{ik} = \pi_k\mathcal N_{ik}/\sum_j\pi_j\mathcal N_{ij}$; M-step weighted means, covariances and $\pi_k = N_k/n$. It is coordinate ascent on the ELBO, so the log-likelihood never decreases.
- k-means = EM with equal spherical variances $\sigma^2 \to 0$.
- Choose $K$ and `covariance_type` with BIC $= -2\hat\ell + p\log n$ (lower is better).
- The responsibilities are a probability-of-membership screening score; judge it by capture, overkill and escapes on a new lot.
Now open `assignment.ipynb`.
""")]
# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = r"""
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture
from sklearn.exceptions import ConvergenceWarning
from dslearn.data import bimodal_population
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m19_gmm_em")
warnings.filterwarnings("ignore", category=ConvergenceWarning)
df = bimodal_population(n=1200, frac_b=0.35, seed=4)
X = df[["vth_mv", "log10_ileak"]].to_numpy()
w0 = np.array([0.5, 0.5])                                  # fixed starting parameters for Tasks 3-5
M0 = np.array([[445.0, -1.1], [480.0, -0.3]])
S0 = np.array([np.diag([100.0, 0.05]), np.diag([100.0, 0.05])])
new_lot = bimodal_population(n=1500, frac_b=0.35, seed=5)
print(df.head(), "\nshape", X.shape)
"""
TASKS = [
    (r"""**Task 1 (log density).** Write `log_gauss(X, mu, S)` returning $\log\mathcal N(x_i \mid \mu, \Sigma)$ for every row of `X` (Part 2.1). Hint: $-\tfrac12[d\log 2\pi + \log\lvert\Sigma\rvert + (x-\mu)^\top\Sigma^{-1}(x-\mu)]$; `np.linalg.slogdet` and `np.linalg.solve` help.""",
     "def log_gauss(X, mu, S):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def log_gauss(X, mu, S):\n    d = X.shape[1]\n    diff = X - mu\n    maha = (diff * np.linalg.solve(S, diff.T).T).sum(1)\n    return -0.5 * (d * np.log(2 * np.pi) + np.linalg.slogdet(S)[1] + maha)",
     r"""check_array("T1 log_gauss", log_gauss(X, M0[0], S0[0]), stats.multivariate_normal(M0[0], S0[0]).logpdf(X), tol=1e-9)
check_array("T1 log_gauss (correlated)", log_gauss(X[:5], np.array([450.0, -1.0]), np.array([[64.0, 0.7], [0.7, 0.0225]])),
            stats.multivariate_normal([450.0, -1.0], [[64.0, 0.7], [0.7, 0.0225]]).logpdf(X[:5]), tol=1e-9)"""),
    (r"""**Task 2 (E-step).** Write `e_step(X, w, M, S)` returning `(R, ll)`: the $n \times K$ responsibilities $\gamma_{ik}$ (Part 2.2) and the **mean** log-likelihood $\frac1n\sum_i\log\sum_k\pi_k\mathcal N(x_i \mid \mu_k, \Sigma_k)$. Work in logs with `logsumexp`.""",
     "def e_step(X, w, M, S):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def e_step(X, w, M, S):\n    logp = np.column_stack([np.log(w[k]) + log_gauss(X, M[k], S[k]) for k in range(len(w))])\n    lse = logsumexp(logp, axis=1)\n    return np.exp(logp - lse[:, None]), lse.mean()",
     r"""_lp = np.column_stack([np.log(w0[k]) + stats.multivariate_normal(M0[k], S0[k]).logpdf(X) for k in range(2)])
_R, _ll = e_step(X, w0, M0, S0)
check_array("T2 responsibilities", _R, np.exp(_lp - logsumexp(_lp, axis=1)[:, None]), tol=1e-9)
check("T2 rows sum to 1", bool(np.allclose(_R.sum(1), 1)), True)
check("T2 mean log-likelihood", _ll, logsumexp(_lp, axis=1).mean(), tol=1e-9)"""),
    (r"""**Task 3 (M-step, full covariance).** Write `m_step(X, R, reg=1e-6)` returning `(w, M, S)`: $N_k = \sum_i\gamma_{ik}$, $\pi_k = N_k/n$, $\mu_k = \sum_i\gamma_{ik}x_i/N_k$, $\Sigma_k = \sum_i\gamma_{ik}(x_i-\mu_k)(x_i-\mu_k)^\top/N_k + \text{reg}\cdot I$ (Part 2.5).""",
     "def m_step(X, R, reg=1e-6):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def m_step(X, R, reg=1e-6):\n    Nk = R.sum(0)\n    M = (R.T @ X) / Nk[:, None]\n    S = np.array([((R[:, k] * (X - M[k]).T) @ (X - M[k])) / Nk[k] + reg * np.eye(X.shape[1]) for k in range(R.shape[1])])\n    return Nk / len(X), M, S",
     r"""_R, _ = e_step(X, w0, M0, S0)
_Nk = _R.sum(0)
_M = (_R.T @ X) / _Nk[:, None]
_S = np.array([np.cov(X.T, aweights=_R[:, k], bias=True) + 1e-6 * np.eye(2) for k in range(2)])
_w, _Mm, _Sm = m_step(X, _R)
check_array("T3 weights", _w, _Nk / len(X), tol=1e-9)
check_array("T3 means", _Mm, _M, tol=1e-9)
check_array("T3 covariances", _Sm, _S, tol=1e-9)"""),
    (r"""**Task 4 (EM from scratch vs sklearn).** Write `em(X, w, M, S, n_iter)` that repeats E-step then M-step `n_iter` times and returns `(w, M, S, ll_hist)` (`ll_hist` = the mean log-likelihood of each E-step). Run 40 iterations from `w0, M0, S0`: `w_em, M_em, S_em, ll_hist`. It must match `GaussianMixture(2, covariance_type="full", weights_init=w0, means_init=M0, precisions_init=np.linalg.inv(S0), max_iter=40, tol=0)`. Store `ll_never_down` = `True` if `ll_hist` never decreases (Part 2.5).""",
     "def em(X, w, M, S, n_iter=40):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nw_em, M_em, S_em, ll_hist = None, None, None, None\nll_never_down = None",
     "def em(X, w, M, S, n_iter=40):\n    hist = []\n    for _ in range(n_iter):\n        R, ll = e_step(X, w, M, S)\n        hist.append(ll)\n        w, M, S = m_step(X, R)\n    return w, M, S, np.array(hist)\n\n\nw_em, M_em, S_em, ll_hist = em(X, w0, M0, S0, 40)\nll_never_down = bool(np.all(np.diff(ll_hist) >= -1e-10))",
     r"""_g = GaussianMixture(2, covariance_type="full", weights_init=w0, means_init=M0, precisions_init=np.linalg.inv(S0), max_iter=40, tol=0).fit(X)
check_array("T4 weights", w_em, _g.weights_, tol=1e-6)
check_array("T4 means", M_em, _g.means_, tol=1e-6)
check_array("T4 covariances", S_em, _g.covariances_, tol=1e-6)
check("T4 last log-likelihood = sklearn lower_bound_", ll_hist[-1], _g.lower_bound_, tol=1e-6)
check("T4 ll_never_down", ll_never_down, True)"""),
    (r"""**Task 5 (BIC by hand).** For `g2 = GaussianMixture(2, covariance_type="full", random_state=0).fit(X)` compute the number of free parameters `p2` ($Kd$ means $+ K\,d(d+1)/2$ covariances $+ K-1$ weights) and `bic2` $= -2\hat\ell + p\log n$ with $\hat\ell = n \cdot$ `g2.score(X)` (Part 2.8).""",
     "p2, bic2 = None, None   # YOUR CODE HERE",
     "g2 = GaussianMixture(2, covariance_type='full', random_state=0).fit(X)\np2 = 2 * 2 + 2 * 3 + 1\nbic2 = -2 * len(X) * g2.score(X) + p2 * np.log(len(X))",
     r"""_g2 = GaussianMixture(2, covariance_type="full", random_state=0).fit(X)
check("T5 p2", p2, 11)
check("T5 bic2", bic2, _g2.bic(X), tol=1e-8)"""),
    (r"""**Task 6 (choose K by BIC).** For $K = 1, \dots, 5$ fit `GaussianMixture(K, covariance_type="full", n_init=3, random_state=0)` and store `bics` (list) and `k_bic` (the $K$ with the lowest BIC, an int).""",
     "bics, k_bic = None, None   # YOUR CODE HERE",
     "bics = [GaussianMixture(K, covariance_type='full', n_init=3, random_state=0).fit(X).bic(X) for K in range(1, 6)]\nk_bic = int(np.argmin(bics)) + 1",
     r"""_b = [GaussianMixture(K, covariance_type="full", n_init=3, random_state=0).fit(X).bic(X) for K in range(1, 6)]
check_array("T6 bics", bics, _b, tol=1e-8)
check("T6 k_bic", k_bic, int(np.argmin(_b)) + 1)
check("T6 two populations found", k_bic, 2)"""),
    (r"""**Task 7 (probability of membership of one die).** With `g2` from Task 5, let `kB` be the index of the component with the larger mean vth (`g2.means_[:, 0]`). For the probe die $x = (468\ \text{mV}, -0.7)$ compute `p_probe_B` $= P(B \mid x)$ **by hand** from `g2.weights_`, `g2.means_`, `g2.covariances_` and your `log_gauss` (Bayes' rule, Part 2.2).""",
     "kB, p_probe_B = None, None   # YOUR CODE HERE",
     "kB = int(np.argmax(g2.means_[:, 0]))\n_x = np.array([[468.0, -0.7]])\n_lp = np.array([np.log(g2.weights_[k]) + log_gauss(_x, g2.means_[k], g2.covariances_[k])[0] for k in range(2)])\np_probe_B = float(np.exp(_lp[kB] - logsumexp(_lp)))",
     r"""_kB = int(np.argmax(_g2.means_[:, 0]))
check("T7 kB", kB, _kB)
check("T7 p_probe_B", p_probe_B, _g2.predict_proba(np.array([[468.0, -0.7]]))[0, _kB], tol=1e-8)"""),
    (r"""**Task 8 (screen a new lot).** Apply `g2` to `new_lot` (columns `vth_mv`, `log10_ileak`). Reject a die when $P(B \mid x) \ge 0.5$. Store `n_rej`, `capture_new` (share of the new lot's FT fails rejected), `overkill_new` and `escapes_new` (ints).""",
     "n_rej, capture_new, overkill_new, escapes_new = None, None, None, None   # YOUR CODE HERE",
     "_Xn = new_lot[['vth_mv', 'log10_ileak']].to_numpy()\n_yn = new_lot['ft_fail'].to_numpy()\n_rj = g2.predict_proba(_Xn)[:, kB] >= 0.5\nn_rej = int(_rj.sum())\ncapture_new = _rj[_yn == 1].mean()\noverkill_new = int((_rj & (_yn == 0)).sum())\nescapes_new = int((~_rj & (_yn == 1)).sum())",
     r"""_Xn_ = new_lot[["vth_mv", "log10_ileak"]].to_numpy()
_yn_ = new_lot["ft_fail"].to_numpy()
_r_ = _g2.predict_proba(_Xn_)[:, _kB] >= 0.5
check("T8 n_rej", n_rej, int(_r_.sum()))
check("T8 capture_new", capture_new, _r_[_yn_ == 1].mean(), tol=1e-9)
check("T8 overkill_new", overkill_new, int((_r_ & (_yn_ == 0)).sum()))
check("T8 escapes_new", escapes_new, int((~_r_ & (_yn_ == 1)).sum()))"""),
    (r"""**Task 9 (k-means is a limit).** Write `soft_kmeans(X, C0, sigma, n_iter=100)`: EM with fixed $\Sigma_k = \sigma^2 I$ and equal weights, i.e. $\gamma_{ik} \propto \exp(-\lVert x_i - \mu_k\rVert^2/2\sigma^2)$ and $\mu_k = \sum_i\gamma_{ik}x_i/\sum_i\gamma_{ik}$ (Part 2.7). Return the means. Run it on `Xz` (given below) from `Xz[[0, 1]]` with $\sigma = 0.02$: `mu_soft`.""",
     "Xz = (X - X.mean(0)) / X.std(0)\n\n\ndef soft_kmeans(X, C0, sigma, n_iter=100):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nmu_soft = None",
     "Xz = (X - X.mean(0)) / X.std(0)\n\n\ndef soft_kmeans(X, C0, sigma, n_iter=100):\n    mu = np.array(C0, dtype=float)\n    for _ in range(n_iter):\n        lp = -((X[:, None, :] - mu[None]) ** 2).sum(-1) / (2 * sigma ** 2)\n        R = np.exp(lp - logsumexp(lp, axis=1, keepdims=True))\n        mu = (R.T @ X) / R.sum(0)[:, None]\n    return mu\n\n\nmu_soft = soft_kmeans(Xz, Xz[[0, 1]], 0.02)",
     r"""from sklearn.cluster import KMeans
_km = KMeans(n_clusters=2, init=Xz[[0, 1]], n_init=1, algorithm="lloyd", tol=0).fit(Xz)
check_array("T9 mu_soft equals the k-means centroids", mu_soft, _km.cluster_centers_, tol=1e-6)"""),
    (r"""**Task 10 (interpretation).** Answer with `True` / `False`:
- `em_can_lower_loglik`: can one EM iteration lower the log-likelihood?
- `bic_higher_is_better`: in sklearn, is a higher BIC better?
- `component0_always_A`: is component 0 always the same population across fits?
- `gmm_gives_probabilities`: does a GMM give each die a probability of membership?""",
     "em_can_lower_loglik = None  # YOUR CODE HERE\nbic_higher_is_better = None\ncomponent0_always_A = None\ngmm_gives_probabilities = None",
     "em_can_lower_loglik = False\nbic_higher_is_better = False\ncomponent0_always_A = False\ngmm_gives_probabilities = True",
     r"""check("T10 em_can_lower_loglik", em_can_lower_loglik, False)
check("T10 bic_higher_is_better", bic_higher_is_better, False)
check("T10 component0_always_A", component0_always_A, False)
check("T10 gmm_gives_probabilities", gmm_gives_probabilities, True)"""),
]
def build(kind: str):
    head = (f"# m19 Gaussian mixtures and EM: {kind}\n\n"
            "Data: 1200 dies from a lot mixing two process populations (`df`, from `bimodal_population`): `X` = "
            "(`vth_mv`, `log10_ileak`); `pop` (hidden truth) and `ft_fail` are only used to judge results. `w0`, `M0`, "
            "`S0` are fixed starting parameters; `new_lot` is a second lot for screening. Write your code in the "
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
