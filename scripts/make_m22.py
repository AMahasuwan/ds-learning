"""Generate the m22 PCA notebooks (lesson, assignment, solution) with nbformat.
Run: conda run -n ds_learning python scripts/make_m22.py
Idempotent: overwrites the three notebooks in modules/b3_unsupervised/m22_pca/.
Follows the full 8-part model template (course/module_template.md), same structure as make_m15.py.
"""
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
OUT = Path(__file__).resolve().parent.parent / "modules" / "b3_unsupervised" / "m22_pca"
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}
def md(text: str):
    return new_markdown_cell(text.strip("\n"))
def code(text: str):
    return new_code_cell(text.strip("\n"))
SETUP_LESSON = r"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.decomposition import PCA, KernelPCA
from sklearn.preprocessing import StandardScaler
from dslearn.data import corr_pair, ws_parametric_pca
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m22_pca")
use_style()
np.set_printoptions(precision=4, suppress=True)
pd.set_option("display.precision", 4)
"""
LESSON = []
# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m22 Principal component analysis (PCA): lesson
**Question the model answers:** *"My wafer-sort program logs 40 (or 400) parametric tests per die, and most of them move together. How many independent directions of process variation are really in there, which tests belong to each direction, and is this die (or this lot) unusual in a way that no single test limit can see?"*
PCA rotates the cloud of dies to new axes, the **principal components** (PCs), ordered by how much of the total variance they carry. The first few PCs are the dominant process-variation axes (gate oxide, sheet resistance, implant, ...); the rest is mostly test noise. With the PCs you can (1) compress hundreds of correlated tests into a few scores, (2) run **multivariate SPC** with Hotelling's $T^2$ and the residual $Q$ (SPE) statistic, and (3) read which tests move together.
| Part | Content |
|---|---|
| 1 | How it thinks: rotate the data cloud to its own axes; the arrows of a 2-D cloud |
| 2 | The math: variance maximisation with a Lagrange multiplier -> eigenvectors of the covariance; the same answer as minimum reconstruction error; the SVD route; explained variance; $T^2$ and SPE with their limits; whitening; kernel PCA |
| 3 | Build it from scratch (NumPy): eigen route, SVD route, sklearn's sign convention, reconstruction error; matched to sklearn |
| 4 | Statistics: covariance vs correlation PCA, scree plot and how many PCs (Kaiser, parallel analysis), loadings vs scores, biplot, stability of loadings |
| 5 | Data: centring, scaling, missing values, outliers, lot effects, $n$ vs $p$ |
| 6 | Library: `PCA` (every parameter), `whiten=True`, `KernelPCA` preview matched from scratch |
| 7 | Failure modes, each with a check: no scaling, one outlier steering PC1, non-linear structure, PCs are mixtures of causes, sign flips |
| 8 | Apply to test data: 40 WS tests -> 3 PCs, Phase I / Phase II $T^2$ + SPE chart, contributions, graded assignment |
**Prerequisites:** m01 (eigenvectors, SVD: section 7-8 of the m01 lesson), m03 (multivariate normal, $\chi^2$), m04 (estimation), m05 (Lagrange / constrained optimisation).
**References used in this module**
- Practical Statistics for Data Scientists (Bruce, Bruce & Gedeck, 2nd ed.) › Chapter 7. Unsupervised Learning › Principal Components Analysis › p.302 (principal component, loadings, screeplot); › Principal Components Analysis / Computing the Principal Components › p.306 (successive uncorrelated components, retain those that explain most variance); › Principal Components Analysis / Interpreting Principal Components › p.307 (screeplot from `explained_variance_`, plot of the loadings).
- NIST/SEMATECH e-Handbook of Statistical Methods › 6.5.5. Principal Components › p.1920 (dimension reduction, variance-maximising linear function of standardised data); › 6.5.5.1. Properties of Principal Components › p.1922 (Hotelling's variance-maximising derivation with $v_1^\top v_1 = 1$), p.1924 ($RV = VL$, unit-variance principal factors $B = VL^{-1/2}$, Kaiser's eigenvalue > 1 rule, factor structure $S = VL^{1/2}$), p.1925-1926 (correlations between variables and PCs, communality, varimax).
"""),
code(SETUP_LESSON)]
# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks
Picture 400 dies plotted at their WS vref (x) and WS quiescent current iq (y). Because both depend on the same transistor threshold, the cloud is an ellipse tilted along a diagonal. PCA asks: *if I could put only ONE ruler on this cloud, in which direction would it see the most spread?* That direction is PC1, the long axis of the ellipse. PC2 is the best ruler at right angles to PC1, and so on. In $p$ dimensions you get $p$ orthogonal rulers, ordered by spread.
Three facts to keep:
- **Each PC is a weighted sum of the tests** (the weights are the *loadings*); a die's position along a PC is its *score*.
- **The PCs are uncorrelated**, so the 40 tangled tests become a few independent coordinates.
- **Dropping the last PCs = projecting onto a lower-dimensional plane**; what is left over (the residual) is the part of a die that does *not* follow the usual correlation pattern.
**Analogy:** photographing a long, flat object. From most angles it looks small; there is one angle (looking at its face) that shows its full size. PCA finds that camera angle, then the next best one at right angles.
"""),
code(r"""
df2 = corr_pair(400, rho=0.85, seed=0)
X2 = df2.to_numpy()
Z2 = (X2 - X2.mean(0)) / X2.std(0, ddof=1)        # standardised (both tests in sd units)
C2 = np.cov(Z2, rowvar=False)
lam2, V2 = np.linalg.eigh(C2)
lam2, V2 = lam2[::-1], V2[:, ::-1]                  # descending order
fig, ax = new_figure("400 dies: standardised vref vs iq with the principal axes", "vref (sd units)", "iq (sd units)", figsize=(6, 6))
ax.scatter(Z2[:, 0], Z2[:, 1], s=6, alpha=0.5)
for k, col in zip(range(2), ["C1", "C2"]):
    v = V2[:, k] * 2 * np.sqrt(lam2[k])
    ax.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=col, lw=3))
    ax.text(*(v * 1.1), f"PC{k + 1}: var {lam2[k]:.2f}", color=col, fontsize=11)
ax.set_aspect("equal")
plt.show()
print("covariance (= correlation here):\n", C2.round(3))
print("eigenvalues:", lam2.round(3), " PC1 direction:", V2[:, 0].round(3))
""")]
# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math, step by step
**Notation.** $X \in \mathbb{R}^{n\times p}$: $n$ dies (rows), $p$ tests (columns). Centre every column: $\tilde X = X - \mathbf 1\bar x^\top$. Sample covariance $C = \frac{1}{n-1}\tilde X^\top \tilde X$ ($p\times p$, symmetric, positive semi-definite). A direction is a unit vector $w$ ($w^\top w = 1$); the score of die $i$ along it is $t_i = \tilde x_i^\top w$.
### 2.1 PC1 = the direction of maximum variance (Lagrangian derivation)
The variance of the scores is
$$\operatorname{Var}(t) = \frac{1}{n-1}\sum_i (\tilde x_i^\top w)^2 = \frac{1}{n-1} w^\top \tilde X^\top \tilde X w = w^\top C w.$$
Maximise $w^\top C w$ subject to $w^\top w = 1$ (without the constraint the variance grows without bound by making $w$ longer). Lagrangian (m05):
$$\mathcal L(w, \lambda) = w^\top C w - \lambda\,(w^\top w - 1).$$
Gradient with respect to $w$ (using $\nabla_w\, w^\top C w = 2Cw$ for symmetric $C$, m02):
$$\nabla_w \mathcal L = 2Cw - 2\lambda w = 0 \quad\Longrightarrow\quad C w = \lambda w.$$
So every stationary point is an **eigenvector** of $C$. Multiply by $w^\top$: $w^\top C w = \lambda w^\top w = \lambda$, so the variance along an eigenvector **is its eigenvalue**. The maximum is the eigenvector of the **largest** eigenvalue $\lambda_1$.
### 2.2 The next components
PC2 maximises $w^\top C w$ subject to $w^\top w = 1$ **and** $w^\top w_1 = 0$. Lagrangian $w^\top Cw - \lambda(w^\top w - 1) - \mu\, w^\top w_1$; the gradient gives $2Cw - 2\lambda w - \mu w_1 = 0$. Multiply by $w_1^\top$: $2w_1^\top C w - \mu = 0$, and $w_1^\top C w = (Cw_1)^\top w = \lambda_1 w_1^\top w = 0$, so $\mu = 0$ and again $Cw = \lambda w$: PC2 is the eigenvector of the second-largest eigenvalue. By induction, the PCs are the eigenvectors $v_1,\dots,v_p$ of $C$ sorted by $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_p \ge 0$, and
$$C = V\Lambda V^\top,\qquad V^\top V = I,\qquad T = \tilde X V\ \text{(scores)},\qquad \operatorname{Cov}(T) = \Lambda\ \text{(uncorrelated)}.$$
### 2.3 The same answer: minimum reconstruction error
Keep $k$ orthonormal directions $W \in \mathbb{R}^{p\times k}$ ($W^\top W = I_k$). The best reconstruction of $\tilde x_i$ from them is the projection $\hat x_i = W W^\top \tilde x_i$. Its squared error, using Pythagoras (projection and residual are orthogonal):
$$\|\tilde x_i - WW^\top \tilde x_i\|^2 = \|\tilde x_i\|^2 - \|W^\top \tilde x_i\|^2.$$
Summed over dies and divided by $n-1$:
$$\frac{1}{n-1}\sum_i \|\tilde x_i - \hat x_i\|^2 = \operatorname{tr}(C) - \operatorname{tr}(W^\top C W).$$
$\operatorname{tr}(C)$ is fixed, so **minimising the reconstruction error = maximising the captured variance** $\operatorname{tr}(W^\top C W)$, which is solved by the top-$k$ eigenvectors (Ky Fan theorem), and the minimum error is the sum of the discarded eigenvalues:
$$\min_W \frac{1}{n-1}\sum_i \|\tilde x_i - \hat x_i\|^2 = \sum_{j=k+1}^{p} \lambda_j.$$
### 2.4 The SVD route (what sklearn does)
Write the thin SVD $\tilde X = U\Sigma V^\top$ (m01 section 8). Then
$$\tilde X^\top \tilde X = V\Sigma^\top U^\top U \Sigma V^\top = V\Sigma^2 V^\top \quad\Longrightarrow\quad C = V\,\frac{\Sigma^2}{n-1}\,V^\top.$$
So the right singular vectors are the PCs, $\lambda_j = \sigma_j^2/(n-1)$, and the scores are $T = \tilde X V = U\Sigma$. The SVD never forms $\tilde X^\top\tilde X$, which would square the condition number (m01), so it is the numerically preferred route.
**Sign.** If $v$ is an eigenvector, so is $-v$: the sign of a PC is arbitrary. sklearn fixes it deterministically (`svd_flip` with `u_based_decision=False`): in each row of $V^\top$ the entry with the largest absolute value is made **positive**. Our code must do the same to match.
### 2.5 Explained variance
$$\text{EVR}_j = \frac{\lambda_j}{\sum_{l=1}^p \lambda_l},\qquad \text{cumulative}_k = \sum_{j\le k}\text{EVR}_j.$$
For standardised data $\sum_l \lambda_l = \operatorname{tr}(R) = p$, so $\lambda_j > 1$ means "PC $j$ carries more than one test's worth of variance" (Kaiser's rule).
### 2.6 Multivariate SPC: Hotelling's $T^2$ and the residual $Q$ (SPE)
With $k$ retained PCs, split every die into a model part and a residual: $\tilde x = P t + e$, with $P = [v_1..v_k]$, $t = P^\top \tilde x$, $e = (I - PP^\top)\tilde x$.
- **Hotelling's $T^2$** = distance *inside* the model plane, each PC scaled by its own sd:
$$T^2 = \sum_{j=1}^{k} \frac{t_j^2}{\lambda_j} = t^\top \Lambda_k^{-1} t.$$
It is the Mahalanobis distance (m12) in PC coordinates. A die with a high $T^2$ is far along a **normal** process axis (an extreme but correlation-consistent die, or a lot mean shift).
- **SPE / Q** = squared distance *off* the plane:
$$Q = \|e\|^2 = \|\tilde x - PP^\top\tilde x\|^2.$$
A die with a high $Q$ **breaks the correlation structure** (e.g. vref high but iq not), even when every single test is inside its limits.
**Control limits.** If the dies are multivariate normal and the model was estimated from $n$ Phase I dies, a **new** (Phase II) die has
$$T^2 \sim \frac{k(n-1)(n+1)}{n(n-k)}\,F_{k,\,n-k}\quad\Rightarrow\quad T^2_{\text{lim}} = \frac{k(n-1)(n+1)}{n(n-k)}\,F_{k,\,n-k;\,1-\alpha}.$$
(For large $n$ this tends to $\chi^2_{k;1-\alpha}$.) For $Q$, the Jackson-Mudholkar limit uses the discarded eigenvalues, $\theta_i = \sum_{j>k}\lambda_j^i$ ($i=1,2,3$), $h_0 = 1 - \frac{2\theta_1\theta_3}{3\theta_2^2}$, $z_{1-\alpha}$ = normal quantile:
$$Q_{\text{lim}} = \theta_1\left[\frac{z_{1-\alpha}\sqrt{2\theta_2 h_0^2}}{\theta_1} + 1 + \frac{\theta_2 h_0(h_0-1)}{\theta_1^2}\right]^{1/h_0}.$$
**Contributions.** For an alarm, the per-test contribution to $Q$ is $e_j^2$ (which tests broke the pattern), and to $T^2$ it is $\sum_k \frac{t_k}{\lambda_k} v_{jk}\,\tilde x_j$ (these sum to $T^2$).
### 2.7 Whitening
Scale every score to unit variance: $z = \Lambda_k^{-1/2} V_k^\top \tilde x$. Then $\operatorname{Cov}(z) = I_k$ (NIST: the principal factors $B = VL^{-1/2}$). $T^2$ is simply $\|z\|^2$. Whitening is the first step of ICA (m23) and is what `PCA(whiten=True)` returns.
### 2.8 Kernel PCA (preview)
PCA finds only **linear** directions. Kernel PCA does PCA in a feature space $\phi(x)$ known only through a kernel $k(x, x') = \phi(x)^\top\phi(x')$ (m14). With the $n\times n$ Gram matrix $K$ and the centring matrix $H = I - \frac1n\mathbf 1\mathbf 1^\top$: $\tilde K = HKH$, eigen-decompose $\tilde K = A\,\mathrm{diag}(\mu)\,A^\top$, and the scores of the training dies are $t_j = \sqrt{\mu_j}\,a_j$. Useful for curved structure; costs $O(n^3)$ and the components are harder to interpret.
""")]
# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy only)
Three pieces, each matched to sklearn on the 40-test WS table:
1. `pca_eig`: covariance -> `eigh` -> sort descending -> sklearn's sign rule.
2. `pca_svd`: SVD of the centred data, same sign rule; eigenvalues $\sigma^2/(n-1)$.
3. Reconstruction error with $k$ PCs = sum of the discarded eigenvalues (2.3).
"""),
code(r"""
df = ws_parametric_pca(seed=0)
TESTS = df.attrs["tests"]
X = df[TESTS].to_numpy()
train = (df["lot"] != "D").to_numpy()          # Phase I: lots A-C build the model; lot D is monitored
mu, sd = X[train].mean(0), X[train].std(0, ddof=1)
Z = (X - mu) / sd                               # correlation PCA: every test in its own sd units
Ztr = Z[train]
print(f"{X.shape[0]} dies x {X.shape[1]} tests; Phase I dies: {train.sum()}")
def flip_signs(Vt):
    # sklearn rule: in each row of V^T the largest-|.| entry is positive
    idx = np.argmax(np.abs(Vt), axis=1)
    return Vt * np.sign(Vt[np.arange(Vt.shape[0]), idx])[:, None]
def pca_eig(Xm):
    Xc = Xm - Xm.mean(0)
    C = Xc.T @ Xc / (len(Xm) - 1)
    lam, V = np.linalg.eigh(C)                  # ascending
    order = np.argsort(lam)[::-1]
    return lam[order], flip_signs(V[:, order].T)
def pca_svd(Xm):
    Xc = Xm - Xm.mean(0)
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    return s ** 2 / (len(Xm) - 1), flip_signs(Vt)
lam_e, Vt_e = pca_eig(Ztr)
lam_s, Vt_s = pca_svd(Ztr)
sk = PCA().fit(Ztr)
check_array("eigen route eigenvalues = sklearn explained_variance_", lam_e, sk.explained_variance_, tol=1e-8)
check_array("SVD route eigenvalues = sklearn explained_variance_", lam_s, sk.explained_variance_, tol=1e-8)
check_array("SVD route components (sign rule) = sklearn components_", Vt_s[:10], sk.components_[:10], tol=1e-8)
check_array("eigen route components (sign rule) = sklearn components_", Vt_e[:3], sk.components_[:3], tol=1e-7)
check_array("scores = sklearn transform", (Ztr - Ztr.mean(0)) @ Vt_s[:3].T, sk.transform(Ztr)[:, :3], tol=1e-8)
"""),
md(r"""
Only the first 3 eigenvectors of the eigen route are compared to 1e-7: eigenvalues 4-40 are all close to the noise level, and nearly equal eigenvalues make their eigenvectors ill-determined (any rotation inside that subspace is equally valid), so tiny numerical differences between `eigh` and `svd` can rotate them. That is a lesson in itself: **only PCs with clearly separated eigenvalues have a meaningful direction.**
Now the reconstruction error identity (2.3) and the power iteration of m01, which finds PC1 without any decomposition:
"""),
code(r"""
Zc = Ztr - Ztr.mean(0)
rows = []
for k in [1, 2, 3, 5, 10]:
    P = Vt_s[:k].T
    err = ((Zc - Zc @ P @ P.T) ** 2).sum() / (len(Zc) - 1)
    rows.append((k, err, lam_s[k:].sum()))
    check(f"reconstruction error with k={k} = sum of discarded eigenvalues", err, lam_s[k:].sum(), tol=1e-9)
display(pd.DataFrame(rows, columns=["k", "mean squared reconstruction error", "sum of discarded eigenvalues"]))
C = Zc.T @ Zc / (len(Zc) - 1)
w = np.ones(C.shape[0]) / np.sqrt(C.shape[0])
for it in range(200):                     # power iteration (m01 section 7)
    w = C @ w
    w /= np.linalg.norm(w)
w = w * np.sign(w[np.argmax(np.abs(w))])
check_array("power iteration finds PC1", w, sk.components_[0], tol=1e-6)
check("Rayleigh quotient w'Cw = lambda_1", w @ C @ w, sk.explained_variance_[0], tol=1e-8)
""")]
# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. The statistics behind it
### 4.1 Standardise or not: covariance PCA vs correlation PCA
PCA maximises variance, and variance depends on **units**. A test logged in kHz with an sd of 50 has a variance 2500 times larger than a test in mV with an sd of 1, so covariance PCA (raw data) makes PC1 "the kHz test". Correlation PCA (standardise every test first: $z_{ij} = (x_{ij} - \bar x_j)/s_j$, i.e. PCA of the correlation matrix $R$) gives every test the same say.
**Rule:** tests in different units -> standardise (correlation PCA). Tests in the same units where a bigger spread really means more importance (e.g. 64 identical DAC-code INL readings) -> covariance PCA is fine.
"""),
code(r"""
cov_pca = PCA().fit(X[train])
cor_pca = PCA().fit(Ztr)
top_cov = [TESTS[i] for i in np.argsort(-np.abs(cov_pca.components_[0]))[:3]]
top_cor = [TESTS[i] for i in np.argsort(-np.abs(cor_pca.components_[0]))[:5]]
print("covariance PCA: EVR of PC1-3 =", cov_pca.explained_variance_ratio_[:3].round(3), " PC1 dominated by", top_cov)
print("correlation PCA: EVR of PC1-3 =", cor_pca.explained_variance_ratio_[:3].round(3), " PC1 top tests", top_cor)
print("raw test sd range:", sd.min().round(5), "to", sd.max().round(2))
"""),
md(r"""
Covariance PCA claims "68 % of the variance in PC1", but that is mostly the frequency test's units. The correlation PCA spreads PC1 over a whole group of tests that share one process factor.
### 4.2 How many components?
Three common rules, which should roughly agree:
- **Scree plot**: plot $\lambda_j$ against $j$ and keep the components before the "elbow" (the scree, i.e. rubble, after it is noise).
- **Kaiser** (NIST 6.5.5.1): on standardised data keep $\lambda_j > 1$ (more than one test's worth of variance). Tends to keep too many when $p$ is large.
- **Horn's parallel analysis**: shuffle every column independently (destroys all correlation, keeps every marginal distribution), redo PCA many times, and keep the components whose eigenvalue exceeds the 95th percentile of the shuffled eigenvalues. This is a permutation test of "is there more structure than chance?", and it is the most reliable of the three.
"""),
code(r"""
rng = np.random.default_rng(1)
perm_ev = np.array([PCA().fit(np.column_stack([rng.permutation(Ztr[:, j]) for j in range(Ztr.shape[1])])).explained_variance_
                    for _ in range(30)])
pa95 = np.percentile(perm_ev, 95, axis=0)
lam = cor_pca.explained_variance_
k_pa = int(np.argmax(lam < pa95))
k_kaiser = int((lam > 1).sum())
cum = np.cumsum(cor_pca.explained_variance_ratio_)
k90 = int(np.searchsorted(cum, 0.90) + 1)
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
j = np.arange(1, len(lam) + 1)
axes[0].plot(j, lam, "o-", label=r"eigenvalue $\lambda_j$ (data)")
axes[0].plot(j, pa95, "s--", label="95th pct of shuffled data (parallel analysis)")
axes[0].axhline(1, color="grey", ls=":", label="Kaiser line = 1")
axes[0].set(xlabel="component j", ylabel=r"$\lambda_j$", title="Scree plot", xlim=(0.5, 15.5))
axes[0].legend(fontsize=8)
axes[1].bar(j, cor_pca.explained_variance_ratio_, label="EVR")
axes[1].plot(j, cum, "o-", color="C3", label="cumulative")
axes[1].axhline(0.9, color="grey", ls=":")
axes[1].set(xlabel="component j", ylabel="share of variance", title="Explained variance ratio", xlim=(0.5, 15.5))
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()
print(f"parallel analysis keeps {k_pa}, Kaiser keeps {k_kaiser}, 90 % cumulative needs {k90}")
"""),
md(r"""
Parallel analysis says **3** (the true number of hidden process factors in this synthetic data). Kaiser keeps a few noise components that sit just above 1 (the 4 pure-noise tests each carry about one unit of variance), and the 90 % rule also asks for 5, i.e. two noise PCs, because test noise is spread across all 40 directions. Use parallel analysis plus physical sense.
### 4.3 Loadings vs scores (and the two meanings of "loading")
- **Scores** $T = \tilde Z V$: one row per **die**, its coordinates on the PCs. Use them for plots, SPC and as model inputs.
- **Loadings** (weights) $V$: one row per **test**, the recipe of each PC. sklearn calls them `components_` (that is $V^\top$).
- Many textbooks (NIST "factor structure" $S = V\Lambda^{1/2}$) call the **correlations** between tests and PCs the loadings: for standardised data $\operatorname{corr}(z_j, t_k) = v_{jk}\sqrt{\lambda_k}$. The sum of squares of a row over the kept PCs is the **communality**: the share of that test's variance the $k$ PCs explain.
"""),
code(r"""
k = 3
S_struct = cor_pca.components_[:k].T * np.sqrt(lam[:k])            # correlations test vs PC
T_tr = cor_pca.transform(Ztr)[:, :k]
direct = np.array([[np.corrcoef(Ztr[:, jj], T_tr[:, kk])[0, 1] for kk in range(k)] for jj in range(len(TESTS))])
check_array("structure matrix V*sqrt(lambda) = corr(test, PC score)", S_struct, direct, tol=1e-8)
communality = (S_struct ** 2).sum(1)
tab = pd.DataFrame(S_struct, index=TESTS, columns=["r(PC1)", "r(PC2)", "r(PC3)"])
tab["communality"] = communality
display(tab.iloc[[0, 5, 12, 13, 20, 27, 30, 36, 39]].round(3))
print("noise-only tests t37-t40 have communality", communality[-4:].round(3), ": the 3 PCs do not explain them")
"""),
md(r"""
### 4.4 Biplot: dies and tests in one picture
Dots = die scores on PC1-PC2; arrows = the correlation of a test with PC1 and PC2 (scaled). Tests whose arrows point the same way move together; an arrow's length shows how well the two PCs represent that test; a die lies far in the direction of the tests it is high on.
"""),
code(r"""
fig, ax = new_figure("Biplot of correlation PCA (lots A-C)", "PC1 score", "PC2 score", figsize=(7, 6))
ax.scatter(T_tr[:, 0], T_tr[:, 1], s=4, alpha=0.3, color="grey")
scale = 0.8 * np.abs(T_tr[:, :2]).max()
for jj in range(0, len(TESTS), 3):
    ax.annotate("", xy=S_struct[jj, :2] * scale, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="C3"))
    ax.text(*(S_struct[jj, :2] * scale * 1.08), TESTS[jj][:9], fontsize=7, color="C3")
plt.show()
"""),
md(r"""
### 4.5 Are the loadings stable? (bootstrap)
A loading direction is an estimate. Refit on bootstrap resamples of the dies and measure the angle between each refitted PC and the original one ($\cos\theta = |v^\top v^*|$). PCs with well-separated eigenvalues are stable; noise PCs rotate freely.
"""),
code(r"""
angles = []
for b in range(50):
    idx = rng.integers(0, len(Ztr), len(Ztr))
    Vb = PCA(n_components=5).fit(Ztr[idx]).components_
    angles.append(np.degrees(np.arccos(np.clip(np.abs((Vb * cor_pca.components_[:5]).sum(1)), 0, 1))))
angles = np.array(angles)
print("median bootstrap angle (deg) of PC1..PC5:", np.median(angles, 0).round(1))
print("eigenvalues PC1..PC6:", lam[:6].round(2), "-> PC4 and PC5 are not separated, so their directions are arbitrary")
""")]
# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data: what PCA needs
| Topic | What to do | Why |
|---|---|---|
| Types | numeric columns only; drop or separately treat bins, flags, site ids | PCA is about variances and correlations of numbers |
| Centring | always (sklearn does it) | without centring PC1 points at the mean, not along the spread |
| Scaling | standardise when units differ (4.1); use robust scaling (median / MAD) if tester glitches are frequent | variance is unit-dependent |
| Missing values | PCA cannot take NaN. Few NaNs: impute the column median of the Phase I dies; many: drop the test, or use iterative / probabilistic PCA | a stop-on-fail NaN pattern is information: check it first |
| Outliers | fit the model on clean Phase I dies (remove gross tester errors, or use robust PCA) | a single huge value can rotate PC1 onto one test (7.2) |
| Lot effects | decide: a lot mean shift **is** process variation (keep it), or a nuisance (centre per lot before PCA) | a lot offset can become PC1 and hide the within-lot structure |
| Size | rule of thumb $n \ge 5p$ to $10p$ dies for stable loadings; $p > n$ works (SVD) but only the first few PCs are meaningful | eigenvector noise grows when eigenvalues are close (4.5) |
| Distribution | PCA needs no normality to rotate; the $T^2$ / $Q$ **limits** assume approximate multivariate normality | heavy tails -> more false alarms than $\alpha$; check the in-control alarm rate |
| Train / monitor | estimate mean, sd and $V$ on Phase I only, then apply to new lots | otherwise the excursion you want to catch is absorbed into the model |
Log-transform strictly positive, skewed tests (leakage, ioff) **before** standardising: their correlations with other tests are usually linear on the log scale.
""")]
# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library versions: scikit-learn
### 6.1 `sklearn.decomposition.PCA` (sklearn 1.9)
| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `n_components` | how many PCs to keep: int, a float in (0, 1) = "enough for this share of variance", `"mle"` (Minka), or `None` = all | `None` first to see the scree plot, then the number from parallel analysis | the float option keeps noise PCs when the test noise is large (4.2) |
| `copy` | work on a copy of X | `True` | `False` overwrites your data when centring |
| `whiten` | divide each score by $\sqrt{\lambda_j}$ so every PC has variance 1 | `False` for interpretation and SPC (we compute $T^2$ explicitly); `True` before ICA (m23) or distance-based models | whitening amplifies the noise PCs |
| `svd_solver` | `"auto"`, `"full"` (exact LAPACK SVD), `"covariance_eigh"` (eigen of $X^\top X$, fast for $n \gg p$), `"arpack"` / `"randomized"` (only the top $k$) | `"full"` for a few hundred tests; `"randomized"` for thousands of tests and $k \ll p$ | exact results are easiest to check; randomized is approximate |
| `tol`, `n_oversamples`, `power_iteration_normalizer`, `iterated_power` | settings of the iterative solvers | defaults | only matter for `arpack` / `randomized` |
| `random_state` | seed for `randomized` / `arpack` | `0` | reproducible components |
Fitted attributes: `components_` ($V^\top$, $k\times p$), `explained_variance_` ($\lambda_j$, with $n-1$), `explained_variance_ratio_`, `singular_values_` ($\sigma_j$), `mean_`, `noise_variance_` (average discarded eigenvalue, used by probabilistic PCA), `n_components_`. Methods: `transform` (scores), `inverse_transform` (reconstruction), `score_samples` (Gaussian log-likelihood per die under probabilistic PCA).
**Related:** `StandardScaler` (do it first, inside a `Pipeline`), `IncrementalPCA` (data too big for memory, fits in batches), `KernelPCA` (6.3), `SparsePCA` (loadings with many exact zeros: easier to read), `FactorAnalysis` (a per-test noise variance instead of one shared one).
### 6.2 Whitening matched by hand
"""),
code(r"""
pw = PCA(n_components=3, whiten=True).fit(Ztr)
ours_w = (Ztr - Ztr.mean(0)) @ Vt_s[:3].T / np.sqrt(lam_s[:3])
check_array("whitened scores = PCA(whiten=True).transform", ours_w, pw.transform(Ztr), tol=1e-8)
check_array("whitened covariance = identity", np.cov(ours_w, rowvar=False), np.eye(3), tol=1e-8)
check_array("T^2 = squared norm of the whitened scores", (ours_w ** 2).sum(1), ((T_tr ** 2) / lam[:3]).sum(1), tol=1e-8)
"""),
md(r"""
### 6.3 Kernel PCA (preview): a ring that no straight line can unroll
Dies whose two readings lie on two concentric rings (e.g. a radial wafer effect seen in two tests): linear PCA only rotates, so the rings stay mixed on PC1. An RBF kernel PCA ($k(x,x') = e^{-\gamma\|x-x'\|^2}$) separates them on its first component. From scratch: Gram matrix, double centring, eigen-decomposition, scores $\sqrt{\mu_j}\,a_j$; matched to sklearn up to the sign of each component.
"""),
code(r"""
rr = np.random.default_rng(3)
ang = rr.uniform(0, 2 * np.pi, 300)
rad = np.where(np.arange(300) < 150, 1.0, 3.0) + 0.15 * rr.normal(size=300)
Xr = np.c_[rad * np.cos(ang), rad * np.sin(ang)]
ring = (np.arange(300) >= 150).astype(int)
gamma = 0.5
sq = (Xr ** 2).sum(1)
K = np.exp(-gamma * (sq[:, None] + sq[None, :] - 2 * Xr @ Xr.T))
H = np.eye(300) - np.ones((300, 300)) / 300
Kc = H @ K @ H
mu_k, A_k = np.linalg.eigh(Kc)
mu_k, A_k = mu_k[::-1][:2], A_k[:, ::-1][:, :2]
ours_k = A_k * np.sqrt(mu_k)
skk = KernelPCA(n_components=2, kernel="rbf", gamma=gamma, eigen_solver="dense").fit_transform(Xr)
sgn = np.sign((ours_k * skk).sum(0))
check_array("kernel PCA scores = sklearn KernelPCA (up to sign)", ours_k * sgn, skk, tol=1e-6)
lin = PCA(1).fit_transform(Xr)[:, 0]
def sep(s):
    # how well a single score separates the rings: |difference of means| / pooled sd
    return abs(s[ring == 1].mean() - s[ring == 0].mean()) / s.std()
print(f"ring separation on linear PC1: {sep(lin):.2f}   on kernel PC1: {sep(ours_k[:, 0]):.2f}")
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].scatter(Xr[:, 0], Xr[:, 1], c=ring, cmap="coolwarm", s=8)
axes[0].set(title="two rings in two tests", aspect="equal")
axes[1].scatter(ours_k[:, 0], ours_k[:, 1], c=ring, cmap="coolwarm", s=8)
axes[1].set(title="RBF kernel PCA scores", xlabel="kPC1", ylabel="kPC2")
plt.tight_layout()
plt.show()
""")]
# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes, each with a check you can run
| Failure | Symptom | Check |
|---|---|---|
| Not standardised | PC1 = the test with the biggest units | look at the top loadings of PC1 (4.1); compare EVR with and without scaling |
| One outlier steers PC1 | PC1 loads on one test only; one die has a huge score | fit with and without the top-$T^2$ / top-$Q$ dies (7.1) |
| Too many / too few PCs | noise PCs in the model (false SPE silence) or real factor in the residual (Q alarms everywhere) | parallel analysis (4.2); in-control alarm rate close to $\alpha$ |
| Non-linear structure | curved clouds, rings, clusters merged on PC1 | scatter the first score pairs; kernel PCA (6.3) or t-SNE / UMAP (m24) for viewing |
| PCs are mixtures of causes | one PC loads on two physical groups | PCA only decorrelates; rotate (varimax) or use ICA (m23) to find independent factors (7.2) |
| Sign / order flips between refits | a trend chart of PC1 jumps sign after a model refresh | align each new PC to the old one by the sign of $v_{\text{old}}^\top v_{\text{new}}$ |
| Phase I contaminated | the excursion is inside the model, $T^2$ never alarms | fit on known-good lots only; check that the limit gives about $\alpha$ alarms on clean data |
### 7.1 One gross tester error rotates PC1 (small sample)
"""),
code(r"""
small = Ztr[:60].copy()
v_clean = PCA(1).fit(small).components_[0]
small_bad = small.copy()
small_bad[0, 5] += 40.0                       # one glitch: 40 sd on one test of one die
v_bad = PCA(1).fit(small_bad).components_[0]
print("clean PC1: largest |loading| =", np.abs(v_clean).max().round(2), "on", TESTS[np.argmax(np.abs(v_clean))])
print("with glitch: largest |loading| =", np.abs(v_bad).max().round(2), "on", TESTS[np.argmax(np.abs(v_bad))])
print("angle between them:", np.degrees(np.arccos(abs(v_clean @ v_bad))).round(1), "deg")
"""),
md(r"""
### 7.2 PCs decorrelate, they do not find the physical causes
The data was generated from three independent factors (`f1`, `f2`, `f3` columns). How well does each PC match one factor?
"""),
code(r"""
F = df.loc[train, ["f1", "f2", "f3"]].to_numpy()
corrPF = np.array([[abs(np.corrcoef(T_tr[:, a], F[:, b])[0, 1]) for b in range(3)] for a in range(3)])
display(pd.DataFrame(corrPF, index=["PC1", "PC2", "PC3"], columns=["f1", "f2", "f3"]).round(3))
print("PCA is unique only up to rotation inside the 3-PC plane when the factors' loadings overlap: each PC is a blend.")
print("m23 ICA uses non-Gaussianity to undo that rotation and recover f1, f2, f3 individually.")
""")]
# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to test data: multivariate SPC on 40 WS tests
**Set-up.** Phase I = lots A-C (1200 dies): estimate the means, sds, $V$ and $\lambda$ with $k = 3$ (parallel analysis). Phase II = lot D (400 dies), which has a gate-oxide shift. Lots A-C also contain 16 planted outliers: 8 of type `t2` (extreme along the sheet-resistance factor, correlation intact) and 8 of type `spe` (three tests of one group pushed against the correlation).
**Limits** at $\alpha = 0.01$: $T^2_{\text{lim}}$ from the $F$ distribution (2.6), $Q_{\text{lim}}$ from Jackson-Mudholkar. For comparison: classic univariate $\pm 3s$ limits on every test.
"""),
code(r"""
alpha = 0.01
n1 = int(train.sum())
pca3 = PCA(n_components=3).fit(Ztr)
lam3 = pca3.explained_variance_
lam_all = PCA().fit(Ztr).explained_variance_
def t2_q(Zm):
    Zc_ = Zm - pca3.mean_
    t = Zc_ @ pca3.components_.T
    e = Zc_ - t @ pca3.components_
    return (t ** 2 / lam3).sum(1), (e ** 2).sum(1), e
T2, Q, E = t2_q(Z)
T2_lim = k * (n1 - 1) * (n1 + 1) / (n1 * (n1 - k)) * stats.f.ppf(1 - alpha, k, n1 - k)
th1, th2, th3 = [np.sum(lam_all[k:] ** i) for i in (1, 2, 3)]
h0 = 1 - 2 * th1 * th3 / (3 * th2 ** 2)
z_a = stats.norm.ppf(1 - alpha)
Q_lim = th1 * (z_a * np.sqrt(2 * th2 * h0 ** 2) / th1 + 1 + th2 * h0 * (h0 - 1) / th1 ** 2) ** (1 / h0)
uni = (np.abs(Z) > 3).any(1)
print(f"T2 limit = {T2_lim:.2f} (chi2 approx {stats.chi2.ppf(1 - alpha, k):.2f}),  Q limit = {Q_lim:.2f}")
rows = []
for name, m in [("clean, lots A-C", (df["outlier"] == "none").to_numpy() & train),
                ("planted t2 outliers", (df["outlier"] == "t2").to_numpy()),
                ("planted spe outliers", (df["outlier"] == "spe").to_numpy()),
                ("lot D (oxide shift)", ~train)]:
    rows.append({"group": name, "n": int(m.sum()), "T2 alarm": (T2[m] > T2_lim).mean(), "Q alarm": (Q[m] > Q_lim).mean(),
                 "any univariate 3s alarm": uni[m].mean()})
res = pd.DataFrame(rows)
display(res.round(3))
"""),
code(r"""
fig, axes = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True)
cols = {"A": "C0", "B": "C1", "C": "C2", "D": "C3"}
die = np.arange(len(Z))
for ax_, stat, lim, nm in [(axes[0], T2, T2_lim, r"Hotelling $T^2$"), (axes[1], Q, Q_lim, "SPE / Q")]:
    for lt, cc in cols.items():
        m = (df["lot"] == lt).to_numpy()
        ax_.scatter(die[m], stat[m], s=4, color=cc, label=f"lot {lt}")
    for typ, mk in [("t2", "^"), ("spe", "D")]:
        m = (df["outlier"] == typ).to_numpy()
        ax_.scatter(die[m], stat[m], s=60, facecolors="none", edgecolors="k", marker=mk, label=f"planted {typ}")
    ax_.axhline(lim, color="r", ls="--", label=f"limit ({1 - alpha:.0%})")
    ax_.set_yscale("log")
    ax_.set_ylabel(nm)
axes[0].legend(ncol=7, fontsize=8, loc="upper left")
axes[1].set_xlabel("die index (lots interleaved A, B, C, D, A, ...)")
plt.tight_layout()
plt.show()
lotD_mean = pca3.transform(Z[~train]).mean(0)
T2_lotmean = (~train).sum() * (lotD_mean ** 2 / lam3).sum()
print(f"lot D: mean scores {lotD_mean.round(2)}; T^2 of the lot MEAN = {T2_lotmean:.0f} (limit about {stats.chi2.ppf(0.99, 3):.1f})")
i_spe = int(np.where((df["outlier"] == "spe").to_numpy())[0][0])
contrib = E[i_spe] ** 2
top = np.argsort(-contrib)[:5]
print(f"die {i_spe} (spe outlier): Q = {Q[i_spe]:.1f}; top Q contributions:", [(TESTS[t], round(float(contrib[t]), 2)) for t in top])
"""),
md(r"""
**Reading the result.**
- The `t2` dies are caught by $T^2$ (they are far along a real process axis) but not by $Q$: their correlation pattern is normal.
- The `spe` dies are caught by $Q$ and **not** by $T^2$: they sit near the centre of the process but break the correlation between tests of one group. Univariate $3s$ limits catch at most a part of them. This is the main reason to use multivariate SPC on parametric data.
- Lot D: single dies alarm on $T^2$ only a little more often than $\alpha$ (the oxide shift is within the die-to-die spread along PC1). The univariate limits alarm more often on lot D, but at the price of a clean-die false-alarm rate several times $\alpha$ (40 tests x 0.27 % each), and they give no hint that one common factor moved. The **lot mean** $T^2$ is enormous: a multivariate lot-level control chart (one point per lot or per wafer) detects the excursion at once. Monitor at the level where the excursion lives.
- The $Q$ contribution list names the tests that broke the pattern: the starting point for failure analysis.
**What this result does and does not support.** It supports "with $k = 3$ PCs from clean Phase I lots, $T^2$ and $Q$ at $\alpha = 0.01$ catch the planted correlation-breaking dies that univariate limits miss, at an in-control alarm rate close to 1 %". It does **not** support: using these limits on a product with a different test list or units; a $k$ chosen on Phase II data; reading PC1 as "gate oxide" without checking the loadings with a device engineer (PCs are blends, 7.2); or the nominal $\alpha$ when tests are strongly non-normal (check the clean alarm rate).
### Summary
- PCA = eigenvectors of the covariance (or correlation) matrix, found by maximising $w^\top C w$ subject to $w^\top w = 1$; equivalently the plane with minimum reconstruction error $\sum_{j>k}\lambda_j$.
- Compute it with the SVD of the centred data: $V$ = loadings, $U\Sigma$ = scores, $\lambda = \sigma^2/(n-1)$; signs are arbitrary (sklearn makes the largest loading positive).
- Standardise tests with different units; choose $k$ by parallel analysis; only well-separated PCs have a stable direction.
- Multivariate SPC: $T^2 = \sum_{j\le k} t_j^2/\lambda_j$ (unusual along the process axes) and $Q = \|e\|^2$ (breaks the correlation), each with its own limit.
- PCs decorrelate but do not identify independent physical causes: that is m23 ICA.
Now open `assignment.ipynb`.
""")]
# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = r"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from dslearn.data import ws_parametric_pca
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m22_pca")
df = ws_parametric_pca(seed=2)
TESTS = df.attrs["tests"]
X = df[TESTS].to_numpy()
train = (df["lot"] != "D").to_numpy()     # Phase I = lots A-C, Phase II = lot D
print(X.shape, "Phase I dies:", train.sum())
"""
TASKS = [
    (r"""**Task 1 (standardise with Phase I statistics).** Store `mu` and `sd` = column means and sample sds (`ddof=1`) of `X[train]`, and `Z = (X - mu) / sd` for **all** dies.""",
     "mu = None  # YOUR CODE HERE\nsd = None\nZ = None",
     "mu = X[train].mean(0)\nsd = X[train].std(0, ddof=1)\nZ = (X - mu) / sd",
     r"""_mu, _sd = X[train].mean(0), X[train].std(0, ddof=1)
_Z = (X - _mu) / _sd
check_array("T1 mu", mu, _mu, tol=1e-9)
check_array("T1 Z", Z, _Z, tol=1e-9)
check_array("T1 Z[train] has unit sd", Z[train].std(0, ddof=1), np.ones(X.shape[1]), tol=1e-9)"""),
    (r"""**Task 2 (eigenvalues).** Write `pca_eigenvalues(Zm)`: centre `Zm`, form $C = \tilde Z^\top\tilde Z/(n-1)$ and return its eigenvalues in **descending** order. Store `lam = pca_eigenvalues(Z[train])`.""",
     "def pca_eigenvalues(Zm):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nlam = None",
     "def pca_eigenvalues(Zm):\n    Zc = Zm - Zm.mean(0)\n    C = Zc.T @ Zc / (len(Zm) - 1)\n    return np.sort(np.linalg.eigvalsh(C))[::-1]\n\n\nlam = pca_eigenvalues(Z[train])",
     r"""_Zt = (X[train] - X[train].mean(0)) / X[train].std(0, ddof=1)
_pca = PCA().fit(_Zt)
check_array("T2 lam = sklearn explained_variance_", lam, _pca.explained_variance_, tol=1e-8)
check("T2 sum of eigenvalues = number of tests (correlation PCA)", float(np.sum(lam)), float(X.shape[1]), tol=1e-8)"""),
    (r"""**Task 3 (SVD with sklearn's sign rule).** Write `pca_components(Zm, k)`: SVD of the centred `Zm`, take the first `k` rows of $V^\top$ and flip each row so that its largest-|.| entry is positive. Store `V3 = pca_components(Z[train], 3)` (shape 3 x 40).""",
     "def pca_components(Zm, k):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nV3 = None",
     "def pca_components(Zm, k):\n    Zc = Zm - Zm.mean(0)\n    _, _, Vt = np.linalg.svd(Zc, full_matrices=False)\n    Vt = Vt[:k]\n    i = np.argmax(np.abs(Vt), axis=1)\n    return Vt * np.sign(Vt[np.arange(k), i])[:, None]\n\n\nV3 = pca_components(Z[train], 3)",
     r"""check_array("T3 V3 = sklearn components_[:3]", V3, _pca.components_[:3], tol=1e-8)
check_array("T3 rows are orthonormal", V3 @ V3.T, np.eye(3), tol=1e-8)"""),
    (r"""**Task 4 (explained variance).** Store `evr` (the explained variance ratio of every component, from `lam`) and `k90` = the smallest number of components whose cumulative EVR is at least 0.90.""",
     "evr = None  # YOUR CODE HERE\nk90 = None",
     "evr = lam / lam.sum()\nk90 = int(np.argmax(np.cumsum(evr) >= 0.90) + 1)",
     r"""check_array("T4 evr", evr, _pca.explained_variance_ratio_, tol=1e-8)
check("T4 k90", k90, int(np.argmax(np.cumsum(_pca.explained_variance_ratio_) >= 0.90) + 1))"""),
    (r"""**Task 5 (reconstruction error).** With `V3`, reconstruct the centred Phase I data and store `recon_err` = the sum of squared residuals divided by $(n-1)$. It must equal the sum of the discarded eigenvalues (Part 2.3).""",
     "recon_err = None  # YOUR CODE HERE",
     "_c = Z[train] - Z[train].mean(0)\nrecon_err = ((_c - _c @ V3.T @ V3) ** 2).sum() / (train.sum() - 1)",
     r"""check("T5 recon_err", recon_err, float(_pca.explained_variance_[3:].sum()), tol=1e-8)"""),
    (r"""**Task 6 (Hotelling T² and its limit).** Using the Phase I mean of `Z[train]`, `V3` and `lam[:3]`, store `T2` for **all** dies ($T^2 = \sum_{j\le 3} t_j^2/\lambda_j$) and `T2_lim` = the Phase II limit $\frac{k(n-1)(n+1)}{n(n-k)}F_{k,n-k;0.99}$ with $k = 3$, $n$ = number of Phase I dies.""",
     "T2 = None  # YOUR CODE HERE\nT2_lim = None",
     "_t = (Z - Z[train].mean(0)) @ V3.T\nT2 = (_t ** 2 / lam[:3]).sum(1)\n_n = int(train.sum())\nT2_lim = 3 * (_n - 1) * (_n + 1) / (_n * (_n - 3)) * stats.f.ppf(0.99, 3, _n - 3)",
     r"""_p3 = PCA(3).fit(_Zt)
_Zall = (X - X[train].mean(0)) / X[train].std(0, ddof=1)
_T2 = (_p3.transform(_Zall) ** 2 / _p3.explained_variance_).sum(1)
_n = int(train.sum())
check_array("T6 T2", T2, _T2, tol=1e-7)
check("T6 T2_lim", T2_lim, 3 * (_n - 1) * (_n + 1) / (_n * (_n - 3)) * stats.f.ppf(0.99, 3, _n - 3), tol=1e-9)"""),
    (r"""**Task 7 (SPE / Q and the Jackson-Mudholkar limit).** Store `Q` for all dies ($\|e\|^2$, the squared residual after projecting onto `V3`) and `Q_lim` at $\alpha = 0.01$ from the discarded eigenvalues `lam[3:]` (formula in Part 2.6).""",
     "Q = None  # YOUR CODE HERE\nQ_lim = None",
     "_c = Z - Z[train].mean(0)\nQ = ((_c - _c @ V3.T @ V3) ** 2).sum(1)\n_th = [np.sum(lam[3:] ** i) for i in (1, 2, 3)]\n_h0 = 1 - 2 * _th[0] * _th[2] / (3 * _th[1] ** 2)\n_z = stats.norm.ppf(0.99)\nQ_lim = _th[0] * (_z * np.sqrt(2 * _th[1] * _h0 ** 2) / _th[0] + 1 + _th[1] * _h0 * (_h0 - 1) / _th[0] ** 2) ** (1 / _h0)",
     r"""_rec = _p3.inverse_transform(_p3.transform(_Zall))
_Q = ((_Zall - _rec) ** 2).sum(1)
_l = _pca.explained_variance_[3:]
_t1, _t2, _t3 = _l.sum(), (_l ** 2).sum(), (_l ** 3).sum()
_h = 1 - 2 * _t1 * _t3 / (3 * _t2 ** 2)
_ql = _t1 * (stats.norm.ppf(0.99) * np.sqrt(2 * _t2 * _h ** 2) / _t1 + 1 + _t2 * _h * (_h - 1) / _t1 ** 2) ** (1 / _h)
check_array("T7 Q", Q, _Q, tol=1e-7)
check("T7 Q_lim", Q_lim, _ql, tol=1e-7)"""),
    (r"""**Task 8 (which statistic catches which outlier).** Store `t2_catch` = share of dies with `outlier == "t2"` that have `T2 > T2_lim`, and `spe_catch` = share of dies with `outlier == "spe"` that have `Q > Q_lim`, and `spe_by_t2` = share of the `spe` dies with `T2 > T2_lim`.""",
     "t2_catch = None  # YOUR CODE HERE\nspe_catch = None\nspe_by_t2 = None",
     "_o = df[\"outlier\"].to_numpy()\nt2_catch = float((T2[_o == \"t2\"] > T2_lim).mean())\nspe_catch = float((Q[_o == \"spe\"] > Q_lim).mean())\nspe_by_t2 = float((T2[_o == \"spe\"] > T2_lim).mean())",
     r"""_o = df["outlier"].to_numpy()
_tl = 3 * (_n - 1) * (_n + 1) / (_n * (_n - 3)) * stats.f.ppf(0.99, 3, _n - 3)
check("T8 t2_catch", t2_catch, float((_T2[_o == "t2"] > _tl).mean()), tol=1e-9)
check("T8 spe_catch", spe_catch, float((_Q[_o == "spe"] > _ql).mean()), tol=1e-9)
check("T8 spe_by_t2", spe_by_t2, float((_T2[_o == "spe"] > _tl).mean()), tol=1e-9)
check("T8 Q catches most spe dies", bool(spe_catch >= 0.75), True)"""),
    (r"""**Task 9 (whitening).** Store `Zw` = the whitened Phase I scores ($t_j/\sqrt{\lambda_j}$ for the 3 PCs, shape $n_1\times 3$). Its covariance must be the identity and it must equal `PCA(3, whiten=True).fit_transform(Z[train])`.""",
     "Zw = None  # YOUR CODE HERE",
     "Zw = (Z[train] - Z[train].mean(0)) @ V3.T / np.sqrt(lam[:3])",
     r"""check_array("T9 Zw", Zw, PCA(3, whiten=True).fit_transform(_Zt), tol=1e-7)
check_array("T9 cov(Zw) = I", np.cov(Zw, rowvar=False), np.eye(3), tol=1e-8)"""),
    (r"""**Task 10 (lot-level monitoring).** Store `lotD_alarm` = share of lot-D dies with `T2 > T2_lim`, and `T2_lotD_mean` = the $T^2$ of the lot-D **mean** score vector: $n_D\,\bar t^\top \Lambda_3^{-1}\bar t$ where $\bar t$ is the mean of the lot-D scores (scores computed as in Task 6) and $n_D$ the number of lot-D dies.""",
     "lotD_alarm = None  # YOUR CODE HERE\nT2_lotD_mean = None",
     "lotD_alarm = float((T2[~train] > T2_lim).mean())\n_tb = ((Z[~train] - Z[train].mean(0)) @ V3.T).mean(0)\nT2_lotD_mean = float((~train).sum() * (_tb ** 2 / lam[:3]).sum())",
     r"""_tbm = _p3.transform(_Zall[~train]).mean(0)
check("T10 lotD_alarm", lotD_alarm, float((_T2[~train] > _tl).mean()), tol=1e-9)
check("T10 T2_lotD_mean", T2_lotD_mean, float((~train).sum() * (_tbm ** 2 / _p3.explained_variance_).sum()), tol=1e-7)
check("T10 the lot mean is far outside a chi2(3) 99 % limit", bool(T2_lotD_mean > 10 * stats.chi2.ppf(0.99, 3)), True)"""),
    (r"""**Task 11 (interpretation).** Answer with `True` / `False`:
- `scale_needed`: should WS tests in different units be standardised before PCA?
- `pc_sign_meaningful`: is the sign of a principal component a physical property of the data?
- `q_catches_correlation_break`: is SPE / Q the statistic that flags a die whose tests break the usual correlation pattern?
- `pcs_are_causes`: are principal components guaranteed to be the independent physical causes of the variation?""",
     "scale_needed = None  # YOUR CODE HERE\npc_sign_meaningful = None\nq_catches_correlation_break = None\npcs_are_causes = None",
     "scale_needed = True\npc_sign_meaningful = False\nq_catches_correlation_break = True\npcs_are_causes = False",
     r"""check("T11 scale_needed", scale_needed, True)
check("T11 pc_sign_meaningful", pc_sign_meaningful, False)
check("T11 q_catches_correlation_break", q_catches_correlation_break, True)
check("T11 pcs_are_causes", pcs_are_causes, False)"""),
]
def build(kind: str):
    head = (f"# m22 PCA: {kind}\n\n"
            "Data: `ws_parametric_pca(seed=2)`: 1600 dies x 40 WS parametric tests in mixed units, lots A-D. "
            "Lots A-C are Phase I (they build the model), lot D is Phase II (monitored; it has a process shift). "
            "Column `outlier` marks 16 planted dies: `t2` (extreme along a process axis) and `spe` (correlation broken). "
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
