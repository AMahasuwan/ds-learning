"""Generate the m23 ICA notebooks (lesson, assignment, solution) with nbformat.
Run: conda run -n ds_learning python scripts/make_m23.py
Idempotent: overwrites the three notebooks in modules/b3_unsupervised/m23_ica/.
Follows the full 8-part model template (course/module_template.md), same structure as make_m15.py / make_m22.py.
"""
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
OUT = Path(__file__).resolve().parent.parent / "modules" / "b3_unsupervised" / "m23_ica"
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
from scipy import stats
from sklearn.decomposition import PCA, FastICA
from dslearn.data import mixed_sources, mixing_matrix, ws_parametric_pca
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m23_ica")
use_style()
np.set_printoptions(precision=4, suppress=True)
pd.set_option("display.precision", 4)
def abs_corr(A, B):
    # |correlation| between every column of A (rows of the result) and every column of B
    k = A.shape[1]
    return np.abs(np.corrcoef(np.c_[A, B].T)[:k, k:])
"""
LESSON = []
LESSON += [md(r"""
# m23 Independent component analysis (ICA): lesson
**Question the model answers:** *"My scope channel (or my parametric test) is the sum of several things at once: the device output, supply ripple coupled through the board, a clock crosstalk, random noise. I can measure several such mixtures, but never the pure sources. Can I un-mix them without knowing how they were mixed?"*
This is **blind source separation**: the model is $x = A s$, with unknown sources $s$ and an unknown mixing matrix $A$. ICA recovers $s$ (up to order, sign and scale) using one assumption: the sources are **statistically independent and not Gaussian**. PCA (m22) cannot do this: it only makes the outputs *uncorrelated*, and uncorrelated mixtures are still mixtures.
| Part | Content |
|---|---|
| 1 | How it thinks: the cocktail-party problem; why "most non-Gaussian" means "least mixed" (CLT, m03) |
| 2 | The math: the model and its ambiguities, whitening, why Gaussian sources cannot be separated, kurtosis and negentropy, the FastICA fixed-point update derived |
| 3 | Build it from scratch (NumPy): whitening + parallel FastICA, matched to sklearn `FastICA` to machine precision; sources recovered up to sign / permutation / scale |
| 4 | Statistics: identifiability (at most one Gaussian source), sub- vs super-Gaussian, ICA vs PCA, stability across restarts |
| 5 | Data: centring, whitening, reducing to $k$ components first, sample size, time order is ignored |
| 6 | Library: `FastICA` (every parameter) |
| 7 | Failure modes with checks: Gaussian sources, too many components, delays (convolutive mixing), reading the scale |
| 8 | Apply: test-board crosstalk removal, and the independent process factors behind 40 correlated WS tests; graded assignment |
**Prerequisites:** m03 (central limit theorem, kurtosis), m06 (entropy), m05 (Lagrange / Newton), m22 (PCA, whitening).
**References used in this module**
- Practical Statistics for Data Scientists (Bruce, Bruce & Gedeck, 2nd ed.) › Chapter 7. Unsupervised Learning › Principal Components Analysis › p.302 and › Computing the Principal Components › p.306 (components as weighted linear combinations, uncorrelated by construction: the PCA baseline ICA is compared with).
- NIST/SEMATECH e-Handbook of Statistical Methods › 6.5.5.1. Properties of Principal Components › p.1922 (an orthogonalising transformation is not unique: "there are an infinite number of values for V that will produce a diagonal $D_y$"; PCA picks one by variance, ICA picks one by independence); › p.1924 (unit-variance principal factors $B = VL^{-1/2}$ = whitening); › p.1925 (rotation of factors, varimax).
"""),
code(SETUP_LESSON)]
LESSON += [md(r"""
## Part 1. How it thinks
Three microphones in a room with three people talking: each microphone records a different blend. ICA turns the three recordings back into three voices. On a test board: three channels (device output, a supply sense line, a ground-reference pickup) each see the 5 Hz device output $s_1$, a 13 Hz square-wave ripple $s_2$ and a broadband noise $s_3$, in different proportions.
**The key idea (central limit theorem, m03):** a sum of independent variables is *more Gaussian* than each of them. So a mixture is closer to a bell curve than any pure source, and turning the un-mixing weights until the output is **as non-Gaussian as possible** lands on a pure source. Kurtosis (tailedness) is the simplest gauge: a sine has excess kurtosis $-1.5$, a square wave $-2$, a Gaussian $0$; each mixture is closer to $0$.
"""),
code(r"""
t, S, X, A = mixed_sources(2000, angle_deg=30, seed=0)
names = ["s1 device output (5 Hz sine)", "s2 supply ripple (13 Hz square)", "s3 noise (uniform)"]
fig, axes = plt.subplots(3, 2, figsize=(13, 6), sharex=True)
for i in range(3):
    axes[i, 0].plot(t, S[:, i], lw=0.8, color=f"C{i}")
    axes[i, 0].set_ylabel(f"s{i + 1}")
    axes[i, 1].plot(t, X[:, i], lw=0.8, color="k")
    axes[i, 1].set_ylabel(f"x{i + 1}")
axes[0, 0].set_title("hidden sources s (never measured)")
axes[0, 1].set_title("measured channels x = A s")
axes[2, 0].set_xlabel("time (s)")
axes[2, 1].set_xlabel("time (s)")
plt.tight_layout()
plt.show()
print("A =\n", A.round(3))
print("excess kurtosis of sources :", stats.kurtosis(S, axis=0).round(2))
print("excess kurtosis of mixtures:", stats.kurtosis(X, axis=0).round(2), " (closer to 0 = more Gaussian)")
""")]
LESSON += [md(r"""
## Part 2. The math, step by step
### 2.1 The model and what can never be recovered
$x = A s$ with $x, s \in \mathbb{R}^m$, $A$ square and invertible, the components $s_1,\dots,s_m$ mutually independent, zero mean. We look for an un-mixing matrix $W$ with $y = W x \approx s$. Three ambiguities are built in:
- **Scale:** $A s = (A D^{-1})(D s)$ for any diagonal $D$, so we fix $\operatorname{Var}(s_i) = 1$.
- **Sign:** $D = -1$ is allowed too: an IC may come out upside down.
- **Order:** $A s = (A P^\top)(P s)$ for any permutation $P$: ICs come in no particular order (unlike PCA, which sorts by variance).
### 2.2 Whitening reduces the problem to a rotation
Centre $x$ and whiten it with PCA (m22, 2.7): $z = V x$ with $V = \Lambda^{-1/2}E^\top$, so $\operatorname{Cov}(z) = I$. Then $z = (VA)s = \tilde A s$, and since $\operatorname{Cov}(s) = I$:
$$I = \operatorname{Cov}(z) = \tilde A\,\operatorname{Cov}(s)\,\tilde A^\top = \tilde A\tilde A^\top,$$
so $\tilde A$ is **orthogonal** (a rotation, possibly with a reflection). Whitening has done half the work ($m^2$ unknowns down to $m(m-1)/2$ angles); ICA only has to find the rotation $W$ ($y = Wz$, $WW^\top = I$).
### 2.3 Why Gaussian sources are unidentifiable
If $s \sim \mathcal N(0, I)$, then for any rotation $R$, $Rs \sim \mathcal N(0, RR^\top) = \mathcal N(0, I)$: the whitened data look **identical** for every rotation, so no statistic of $z$ can tell which rotation is right. Equivalently, the joint density $\prod_i \phi(s_i) \propto e^{-\|s\|^2/2}$ is rotation-invariant. Comon's theorem: the sources are identifiable (up to 2.1) if **at most one** of them is Gaussian. PCA lives entirely in the second moments (covariance), which a rotation of white data never changes; ICA must use **higher-order** information.
### 2.4 Measuring non-Gaussianity
**Kurtosis.** For $y$ with zero mean and unit variance, $\operatorname{kurt}(y) = E[y^4] - 3$ ($0$ for a Gaussian; $< 0$ sub-Gaussian: sine, square, uniform, bimodal; $> 0$ super-Gaussian: spiky, Laplace). For independent $s_1, s_2$ and $y = a s_1 + b s_2$ with $a^2 + b^2 = 1$:
$$\operatorname{kurt}(y) = a^4 \operatorname{kurt}(s_1) + b^4 \operatorname{kurt}(s_2),$$
and since $a^4 + b^4 \le (a^2 + b^2)^2 = 1$, $|\operatorname{kurt}(y)| \le \max_i |\operatorname{kurt}(s_i)|$ with equality only when $y$ is one source. Maximising $|\operatorname{kurt}|$ over unit directions finds a source. Kurtosis is fragile (the 4th power makes it outlier-sensitive), so FastICA uses a robust alternative.
**Negentropy.** Among all distributions with the same variance, the Gaussian has the **largest** entropy (m06). Negentropy $J(y) = H(y_{\text{gauss}}) - H(y) \ge 0$ is zero only for a Gaussian. Hyvarinen's approximation with a smooth non-quadratic $G$:
$$J(y) \approx \big[E\,G(y) - E\,G(\nu)\big]^2,\qquad \nu\sim\mathcal N(0,1),\qquad G(u) = \tfrac{1}{a}\log\cosh(a u),\ a = 1.$$
Its derivative is $g(u) = \tanh(u)$ and $g'(u) = 1 - \tanh^2(u)$: bounded, so robust to outliers.
### 2.5 The FastICA fixed-point update, derived
Maximise $E\,G(w^\top z)$ (for the sign of $E G - E G(\nu)$ found in practice) subject to $\|w\| = 1$. Lagrangian $E\,G(w^\top z) - \frac{\beta}{2}(w^\top w - 1)$; the optimum satisfies
$$F(w) = E[z\,g(w^\top z)] - \beta w = 0.$$
Newton's method (m05) needs the Jacobian $J_F = E[z z^\top g'(w^\top z)] - \beta I$. Because $z$ is white, approximate $E[zz^\top g'(w^\top z)] \approx E[zz^\top]\,E[g'(w^\top z)] = E[g'(w^\top z)]\,I$, which makes $J_F$ diagonal and the Newton step
$$w^+ = w - \frac{E[z\,g(w^\top z)] - \beta w}{E[g'(w^\top z)] - \beta}.$$
Multiply both sides by $\beta - E[g'(w^\top z)]$ (only a scale, removed by the normalisation anyway):
$$\boxed{\,w^+ = E[z\,g(w^\top z)] - E[g'(w^\top z)]\,w,\qquad w^+ \leftarrow w^+/\|w^+\|\,}$$
No step size, cubic-ish convergence: that is why it is called *Fast*ICA.
**All components at once (parallel / symmetric FastICA).** Apply the update to every row of $W$, then restore orthonormality without favouring any row (symmetric decorrelation):
$$W \leftarrow (W W^\top)^{-1/2} W,\qquad (WW^\top)^{-1/2} = E_W\,\Lambda_W^{-1/2}E_W^\top.$$
Stop when every row has stopped turning: $\max_i \big|\,|w_i^{+\top} w_i| - 1\,\big| < \text{tol}$.
""")]
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy only)
We reproduce sklearn's `FastICA(algorithm="parallel", fun="logcosh", whiten="unit-variance", whiten_solver="svd")` exactly, given the same starting matrix `w_init`:
1. **Whitening (sklearn's way):** SVD of the centred data $\tilde X^\top = U D (\cdot)$; sign of each column of $U$ fixed by its first entry; $K = (U D^{-1})^\top$; $z = \sqrt n\,K\tilde x$.
2. **Parallel FastICA** loop of 2.5 on $z$.
3. **Sources** $y = W K \tilde x$, each scaled to unit variance.
"""),
code(r"""
def whiten_sklearn(X):
    Xc = X - X.mean(0)
    U, d = np.linalg.svd(Xc.T, full_matrices=False)[:2]
    U = U * np.sign(U[0])
    K = (U / d).T
    return K, K @ Xc.T * np.sqrt(len(X))
def sym_decorrelation(W):
    s, u = np.linalg.eigh(W @ W.T)
    return (u * (1.0 / np.sqrt(s))) @ u.T @ W
def fastica_par(X, w_init, tol=1e-4, max_iter=200):
    K, Zw = whiten_sklearn(X)
    n = Zw.shape[1]
    W = sym_decorrelation(w_init)
    for it in range(max_iter):
        Y = np.tanh(W @ Zw)                      # g(w'z) for every row of W
        gp = (1.0 - Y ** 2).mean(1)              # E g'(w'z)
        W1 = sym_decorrelation(Y @ Zw.T / n - gp[:, None] * W)
        lim = np.max(np.abs(np.abs(np.einsum("ij,ij->i", W1, W)) - 1.0))
        W = W1
        if lim < tol:
            break
    Sh = (W @ K @ (X - X.mean(0)).T).T
    return Sh / Sh.std(0), W, K, it + 1
W0 = np.random.default_rng(0).normal(size=(3, 3))
S_ours, W_ours, K_ours, n_it = fastica_par(X, W0)
ica = FastICA(n_components=3, w_init=W0, whiten="unit-variance", max_iter=200, tol=1e-4)
S_sk = ica.fit_transform(X)
print("iterations: ours", n_it, " sklearn", ica.n_iter_)
check_array("from-scratch FastICA sources = sklearn FastICA sources", S_ours, S_sk, tol=1e-9)
check_array("whitened data has identity covariance", np.cov(whiten_sklearn(X)[1]) * (len(X) - 1) / len(X), np.eye(3), tol=1e-9)
"""),
md(r"""
**Matching the true sources up to sign, permutation and scale.** Build the $|$correlation$|$ matrix between recovered and true sources: for a perfect separation every row and every column has one entry near 1 and the others near 0 (a permutation matrix). Compare with PCA, which only decorrelates:
"""),
code(r"""
C_ica = abs_corr(S_ours, S)
S_pca = PCA(3, whiten=True).fit_transform(X)
C_pca = abs_corr(S_pca, S)
print("|corr(ICA output, true source)|:\n", C_ica.round(3))
print("|corr(PCA output, true source)|:\n", C_pca.round(3))
perm = C_ica.argmax(1)
check("ICA: each output matches a different source", len(set(perm)), 3)
check("ICA: every source recovered with |r| > 0.99", bool(C_ica.max(0).min() > 0.99), True)
check("PCA: at least one source is NOT recovered (|r| < 0.95)", bool(C_pca.max(0).min() < 0.95), True)
print("Amari-type check, W K A should be a scaled permutation:\n", (W_ours @ K_ours @ A).round(3))
""")]
LESSON += [md(r"""
## Part 4. The statistics behind it
### 4.1 Identifiability: what happens with two Gaussian sources
With one Gaussian among the sources ICA still works (Part 3 used a uniform noise; try `third="gaussian"` below). With **two** Gaussian sources, the rotation inside their plane is arbitrary: whatever rotation FastICA stops at is as good as any other, so the two Gaussian ICs are blends of the two Gaussian sources.
"""),
code(r"""
rng = np.random.default_rng(5)
n = 3000
S_g = np.c_[np.sign(np.sin(2 * np.pi * 13 * np.linspace(0, 1, n))), rng.normal(size=n), rng.normal(size=n)]
S_g = (S_g - S_g.mean(0)) / S_g.std(0)
X_g = S_g @ mixing_matrix(30, 3).T
rows = []
for rs in range(4):
    Sh = FastICA(3, random_state=rs, whiten="unit-variance").fit_transform(X_g)
    rows.append(abs_corr(Sh, S_g).max(0))
display(pd.DataFrame(rows, columns=["square (non-Gaussian)", "Gaussian 1", "Gaussian 2"], index=[f"random_state={r}" for r in range(4)]).round(3))
print("the square wave is always recovered; neither Gaussian source is (|r| about 0.78 = a blend): no statistic of the white data prefers any rotation in their plane")
"""),
md(r"""
### 4.2 Sub- and super-Gaussian sources
`logcosh` works for both signs of kurtosis because FastICA's update finds stationary points of $E\,G$ in either direction. The sign of the kurtosis of a recovered IC is a **fingerprint** of the physical source: sine / square / bimodal (two chambers, two testers) $\to$ negative; spikes, bursts, heavy-tailed drift $\to$ positive.
### 4.3 ICA vs PCA in one table
| | PCA (m22) | ICA |
|---|---|---|
| Goal | uncorrelated outputs, maximum variance | independent outputs, maximum non-Gaussianity |
| Uses | 2nd moments (covariance) | higher moments (kurtosis, negentropy) |
| Order | sorted by variance | none |
| Unique? | yes (if eigenvalues differ) | up to sign / order / scale, if at most one source is Gaussian |
| Typical use | compress, SPC ($T^2$, $Q$) | un-mix sources, find independent causes |
| Gaussian data | fine | nothing to find |
In practice they are used together: PCA to whiten and reduce to $k$ dimensions, ICA to rotate inside those $k$.
### 4.4 Stability across restarts
FastICA starts from a random $W$. When the sources are clearly non-Gaussian every start converges to the same ICs (up to sign / order). Always rerun with several `random_state` values and keep only ICs that reappear (cluster them by $|$correlation$|$).
"""),
code(r"""
ref = FastICA(3, random_state=0, whiten="unit-variance").fit_transform(X)
same = [abs_corr(FastICA(3, random_state=r, whiten="unit-variance").fit_transform(X), ref).max(1).min() for r in range(1, 6)]
print("min |r| of every IC with the reference run, random_state 1..5:", np.round(same, 4))
""")]
LESSON += [md(r"""
## Part 5. Data: what ICA needs
| Topic | What to do | Why |
|---|---|---|
| Number of channels | at least as many measured mixtures as sources you want ($m \ge k$) | with fewer channels the problem is under-determined |
| Centring and whitening | always (sklearn does both with `whiten="unit-variance"`) | turns the problem into a rotation (2.2) |
| Dimension reduction | with many channels, keep the top-$k$ PCs first (`n_components=k`) | ICA on noise PCs produces spiky, meaningless ICs (7.2) |
| Scale of the inputs | standardise test columns in different units before ICA on parametric data | whitening is fitted on the covariance, like PCA |
| Sample size | many samples per parameter: thousands of time points or dies for a handful of ICs | higher moments are noisy: the sd of the sample kurtosis is about $\sqrt{24/n}$ |
| Time order | ignored: ICA treats samples as exchangeable | shuffling the samples gives the same $W$ (check below); for delayed / filtered mixing use convolutive methods (7.3) |
| Stationarity | the mixing must be the same over the whole record | a probe moved mid-capture breaks the model: split the record |
| Outliers | clip or remove tester glitches | kurtosis-like criteria chase single spikes |
"""),
code(r"""
idx = np.random.default_rng(1).permutation(len(X))
S_shuf = FastICA(3, w_init=W0, whiten="unit-variance").fit(X[idx]).transform(X)
print("ICs from shuffled samples vs original: min |r| =", abs_corr(S_shuf, S_sk).max(1).min().round(6))
print("sd of sample excess kurtosis for n = 2000 Gaussian samples ~", np.sqrt(24 / 2000).round(3))
""")]
LESSON += [md(r"""
## Part 6. Library version: `sklearn.decomposition.FastICA` (sklearn 1.9)
| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `n_components` | how many ICs (= how many PCs are kept by the whitening step) | the number of physical sources you expect, or the PCA parallel-analysis $k$ (m22) | more ICs than real sources split noise into spurious components |
| `algorithm` | `"parallel"` (all ICs at once, symmetric decorrelation) or `"deflation"` (one after another, Gram-Schmidt) | `"parallel"` | errors of early components do not accumulate in later ones |
| `whiten` | `"unit-variance"` (whiten, output ICs with variance 1), `"arbitrary-variance"`, or `False` (data already white) | `"unit-variance"` | the scale is undetermined anyway (2.1); unit variance makes ICs comparable |
| `fun` | the contrast $G$: `"logcosh"` ($\tanh$), `"exp"` ($u e^{-u^2/2}$, robust, for super-Gaussian), `"cube"` ($u^3$ = kurtosis, fast but outlier-sensitive) | `"logcosh"` | good general-purpose and robust; try `"exp"` for spiky sources |
| `fun_args` | e.g. `{"alpha": 1.0}` for logcosh | default | $a$ in $\frac1a\log\cosh(au)$, between 1 and 2 |
| `max_iter` | maximum fixed-point iterations | `200`; raise to `1000` if you see a ConvergenceWarning | non-convergence = no clear non-Gaussian direction (often too many components) |
| `tol` | stop when no row of $W$ turns by more than this | `1e-4` | smaller rarely changes the ICs |
| `w_init` | starting un-mixing matrix | `None` (random) and rerun with several seeds (4.4) | a fixed `w_init` is only for reproducing results exactly |
| `whiten_solver` | `"svd"` (stable) or `"eigh"` (faster when samples $\gg$ features) | `"svd"` | numerically safer |
| `random_state` | seed for `w_init` | `0`, plus a stability check over seeds | reproducible ICs |
Fitted attributes: `components_` (the full un-mixing $W K$), `mixing_` (its pseudo-inverse: the estimated $A$, columns = how each IC appears in each channel), `mean_`, `whitening_` ($K$), `n_iter_`. Methods: `transform`, `inverse_transform` (rebuild the channels, optionally from a subset of ICs: that is how you **remove** a source).
"""),
code(r"""
print("estimated mixing matrix (columns = ICs, rows = channels):\n", ica.mixing_.round(3))
print("true A (columns in source order):\n", A.round(3))
check_array("inverse_transform rebuilds the channels", ica.inverse_transform(S_sk), X, tol=1e-8)
""")]
LESSON += [md(r"""
## Part 7. Failure modes, each with a check you can run
| Failure | Symptom | Check |
|---|---|---|
| Gaussian sources | ICs change with `random_state`; kurtosis of ICs near 0 | rerun over seeds (4.1, 4.4); kurtosis of each IC with its $\pm 2\sqrt{24/n}$ band |
| Too many components | extra ICs that are single spikes or pure noise, ConvergenceWarning | reduce `n_components` to the PCA $k$; look at each IC (7.1) |
| Delays / filtering (convolutive mixing) | a source appears in several ICs | ICA assumes instantaneous mixing; check the cross-correlation lag between channels; use frequency-domain ICA |
| Reading the scale or sign | "IC1 is 1.0 V" | ICs have unit variance and random sign: read amplitudes from `mixing_` in channel units |
| Non-stationary mixing | separation good in one half of the record, bad in the other | fit on halves and compare `mixing_` |
| Too few samples | different ICs on two halves of the data | split-half reproducibility |
### 7.1 Asking for more ICs than there are sources
"""),
code(r"""
t2_, S2, X2, A2 = mixed_sources(2000, angle_deg=30, n_sources=2, seed=0)
X2x = np.c_[X2, X2 @ np.array([0.5, -0.3]) + 0.02 * np.random.default_rng(2).normal(size=2000)]
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    S2h = FastICA(3, random_state=0, whiten="unit-variance", max_iter=400).fit_transform(X2x)
print("3 channels, only 2 real sources (third channel = mixture + small noise):")
print("|corr(IC, true source)|:\n", abs_corr(S2h, S2).round(3))
print("excess kurtosis of the ICs:", stats.kurtosis(S2h, axis=0).round(2), " (the extra IC is sensor noise, kurtosis ~ 0)")
"""),
md(r"""
### 7.2 A delay between channels breaks the instantaneous model
"""),
code(r"""
Xd = X.copy()
Xd[:, 1] = np.roll(X[:, 1], 40)                  # channel 2 sees everything 20 ms later
Sd = FastICA(3, random_state=0, whiten="unit-variance", max_iter=400).fit_transform(Xd)
print("with a 40-sample delay, best |r| per true source:", abs_corr(Sd, S).max(0).round(3), " vs without:", C_ica.max(0).round(3))
""")]
LESSON += [md(r"""
## Part 8. Apply to test data
### 8.1 Removing supply ripple from a device-output channel
Channel $x_1$ is the device output as seen by the tester; it carries ripple and noise through the board. Un-mix, identify the ripple IC by its kurtosis ($-2$: square wave) or by its spectrum, then rebuild $x_1$ with only the device-output IC (`inverse_transform` with the other ICs zeroed).
"""),
code(r"""
k_ic = stats.kurtosis(S_sk, axis=0)
i_dev = int(np.argmax(abs_corr(S_sk, S[:, [0]])[:, 0]))      # in practice: pick by spectrum (5 Hz) or kurtosis -1.5
keep = np.zeros_like(S_sk)
keep[:, i_dev] = S_sk[:, i_dev]
x1_clean = ica.inverse_transform(keep)[:, 0] - ica.mean_[0]
x1_true = A[0, 0] * S[:, 0]
ripple_before = abs(np.corrcoef(X[:, 0], S[:, 1])[0, 1])
ripple_after = abs(np.corrcoef(x1_clean, S[:, 1])[0, 1])
rms_err_raw = np.sqrt(np.mean((X[:, 0] - X[:, 0].mean() - x1_true) ** 2))
rms_err_clean = np.sqrt(np.mean((x1_clean - x1_true) ** 2))
print("kurtosis of the ICs:", k_ic.round(2), " device-output IC:", i_dev)
print(f"|corr(x1, ripple)| before {ripple_before:.3f} -> after {ripple_after:.4f}")
print(f"RMS error vs the true device contribution: raw channel {rms_err_raw:.3f} -> cleaned {rms_err_clean:.4f}")
fig, ax = new_figure("Channel x1 before and after removing the ripple and noise ICs", "time (s)", "x1 (a.u.)", figsize=(12, 3.5))
ax.plot(t, X[:, 0] - X[:, 0].mean(), color="grey", lw=0.6, label="measured x1")
ax.plot(t, x1_clean, color="C0", lw=1.5, label="x1 rebuilt from the device-output IC only")
ax.plot(t, x1_true, color="C3", lw=1, ls="--", label="true device contribution")
ax.set_xlim(0, 0.5)
ax.legend(fontsize=8)
plt.show()
"""),
md(r"""
### 8.2 The independent process factors behind 40 correlated WS tests
Back to the m22 WS table. PCA found a 3-D process subspace, but each PC was a blend of the three hidden factors (m22, 7.2). ICA inside the same 3 PCs:
"""),
code(r"""
df = ws_parametric_pca(seed=0)
TESTS = df.attrs["tests"]
train = (df["lot"] != "D").to_numpy()
Xw = df[TESTS].to_numpy()
Zp = (Xw - Xw[train].mean(0)) / Xw[train].std(0, ddof=1)
F = df[["f1", "f2", "f3"]].to_numpy()
pca3 = PCA(3).fit(Zp[train])
ica3 = FastICA(3, random_state=0, whiten="unit-variance").fit(Zp[train])
T_pca, T_ica = pca3.transform(Zp), ica3.transform(Zp)
tab = pd.DataFrame({"PCA best |r|": abs_corr(T_pca[train], F[train]).max(0),
                    "ICA best |r|": abs_corr(T_ica[train], F[train]).max(0)}, index=df.attrs["factors"])
display(tab.round(3))
match = abs_corr(T_ica[train], F[train]).argmax(1)
kurt_ic = stats.kurtosis(T_ica[train], axis=0)
for i in range(3):
    top = np.argsort(-np.abs(ica3.mixing_[:, i]))[:4]
    shiftD = T_ica[~train, i].mean() - T_ica[train, i].mean()
    print(f"IC{i + 1}: kurtosis {kurt_ic[i]:+.2f}  matches {df.attrs['factors'][match[i]]:<40s} lot-D mean shift {shiftD:+.2f} sd"
          f"  top tests {[TESTS[j] for j in top]}")
"""),
md(r"""
**Reading the result.**
- ICA recovers each hidden factor almost perfectly ($|r| \approx 1$), where PCA's best matches are lower: PCA gave a correct *subspace* but the wrong *rotation*.
- The kurtosis of each IC is a physical fingerprint: about $-1.2$ (uniform: a smooth radial gradient), about $+3$ to $+3.5$ (Laplace: occasional large sheet-resistance excursions), about $-1.7$ to $-1.9$ (bimodal: two implant chambers). That tells the process engineer *what kind* of cause each IC is before any loading is read.
- The lot-D excursion shows up as a mean shift on **one** IC (the gate-oxide factor) instead of being smeared over three PCs: monitor ICs per lot when the goal is to name the moving factor.
- The bias of 8.1: we picked the device IC with the true source, which you never have. In practice pick it by its spectrum (5 Hz), its kurtosis, or a known reference capture.
**What this result does and does not support.** It supports "with $m \ge k$ channels, instantaneous linear mixing and at most one Gaussian source, FastICA recovers the sources up to sign, order and scale, and on the WS table it separates the three non-Gaussian process factors that PCA blends". It does **not** support: un-mixing with fewer channels than sources; delayed or filtered coupling (7.2); naming an IC "gate oxide" without a device engineer and a split-lot or DOE confirmation; reading amplitudes from IC values (use `mixing_`); or ICA on Gaussian-looking factors, where the rotation is arbitrary.
### Summary
- Model $x = As$; whiten ($z = Vx$, so the remaining mixing is a rotation), then find the rotation that makes the outputs as non-Gaussian as possible.
- Gaussian sources are rotation-invariant after whitening, hence unidentifiable; mixtures are more Gaussian than sources (CLT), hence "most non-Gaussian = least mixed".
- FastICA: $w^+ = E[z\,g(w^\top z)] - E[g'(w^\top z)]\,w$, normalise; symmetric decorrelation $W \leftarrow (WW^\top)^{-1/2}W$ for all ICs at once.
- ICs are defined up to sign, order and scale; read physical amplitudes from `mixing_`; check stability over seeds.
- PCA to choose $k$ and whiten, ICA to rotate: the pair separates interfering signals and independent process factors.
Now open `assignment.ipynb`.
""")]
SETUP_ASSIGN = r"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA, FastICA
from dslearn.data import mixed_sources, ws_parametric_pca
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m23_ica")
t, S, X, A = mixed_sources(3000, angle_deg=40, n_sources=3, third="laplace", seed=7)
W0 = np.random.default_rng(3).normal(size=(3, 3))
def abs_corr(P, Q):
    k = P.shape[1]
    return np.abs(np.corrcoef(np.c_[P, Q].T)[:k, k:])
print(X.shape, "A =\n", A.round(3))
"""
TASKS = [
    (r"""**Task 1 (excess kurtosis).** Write `kurt(y)` = $\frac{E[(y-\bar y)^4]}{(E[(y-\bar y)^2])^2} - 3$ (population moments, i.e. divide by $n$). Then store `k_src` = kurtosis of each column of `S` and `k_mix` = kurtosis of each column of `X`.""",
     "def kurt(y):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nk_src = None\nk_mix = None",
     "def kurt(y):\n    d = y - y.mean()\n    return np.mean(d ** 4) / np.mean(d ** 2) ** 2 - 3.0\n\n\nk_src = np.array([kurt(S[:, i]) for i in range(3)])\nk_mix = np.array([kurt(X[:, i]) for i in range(3)])",
     r"""check_function("T1 kurt", kurt, [(np.array([1.0, -1.0, 1.0, -1.0]), -2.0), (np.array([0.0, 0.0, 0.0, 4.0]), float(stats.kurtosis(np.array([0.0, 0.0, 0.0, 4.0]))))])
check_array("T1 k_src", k_src, stats.kurtosis(S, axis=0), tol=1e-9)
check_array("T1 k_mix", k_mix, stats.kurtosis(X, axis=0), tol=1e-9)"""),
    (r"""**Task 2 (CLT in action).** Store `more_gaussian` = `True` if the largest $|$kurtosis$|$ among the mixtures is smaller than the largest $|$kurtosis$|$ among the sources (Part 2.4).""",
     "more_gaussian = None  # YOUR CODE HERE",
     "more_gaussian = bool(np.abs(k_mix).max() < np.abs(k_src).max())",
     r"""check("T2 more_gaussian", more_gaussian, bool(np.abs(stats.kurtosis(X, axis=0)).max() < np.abs(stats.kurtosis(S, axis=0)).max()))"""),
    (r"""**Task 3 (PCA whitening).** Centre `X` and store `V` = $\Lambda^{-1/2}E^\top$ from the eigen-decomposition of the sample covariance (`np.cov(X, rowvar=False)`), and `Zw = (X - X.mean(0)) @ V.T`. Its sample covariance must be the identity.""",
     "V = None  # YOUR CODE HERE\nZw = None",
     "_lam, _E = np.linalg.eigh(np.cov(X, rowvar=False))\nV = np.diag(1 / np.sqrt(_lam)) @ _E.T\nZw = (X - X.mean(0)) @ V.T",
     r"""check_array("T3 cov(Zw) = I", np.cov(Zw, rowvar=False), np.eye(3), tol=1e-8)
check_array("T3 V'V = inverse covariance", V.T @ V, np.linalg.inv(np.cov(X, rowvar=False)), tol=1e-7)
_At = V @ A
check_array("T3 the remaining mixing V A is (close to) orthogonal", (_At / np.linalg.norm(_At, axis=0)).T @ (_At / np.linalg.norm(_At, axis=0)), np.eye(3), tol=0.05)"""),
    (r"""**Task 4 (one fixed-point step).** Write `fastica_step(w, Zt)` where `Zt` is white data of shape (m, n) (rows = channels): return $w^+ = E[z\tanh(w^\top z)] - E[1 - \tanh^2(w^\top z)]\,w$, normalised to unit length (Part 2.5).""",
     "def fastica_step(w, Zt):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def fastica_step(w, Zt):\n    y = np.tanh(w @ Zt)\n    w1 = (Zt * y).mean(1) - (1 - y ** 2).mean() * w\n    return w1 / np.linalg.norm(w1)",
     r"""def _step(w, Zt):
    y = np.tanh(w @ Zt)
    w1 = (Zt * y).mean(1) - (1 - y ** 2).mean() * w
    return w1 / np.linalg.norm(w1)
_Zt = Zw.T
_w = np.array([0.6, 0.0, 0.8])
check_array("T4 fastica_step", fastica_step(_w, _Zt), _step(_w, _Zt), tol=1e-9)
_wi = _w.copy()
for _ in range(100):
    _wi = _step(_wi, _Zt)
check("T4 iterating finds one source (max |r| > 0.99)", bool(abs_corr((_wi @ _Zt)[:, None], S).max() > 0.99), True)"""),
    (r"""**Task 5 (symmetric decorrelation).** Write `sym_dec(W)` = $(WW^\top)^{-1/2}W$ via the eigen-decomposition of $WW^\top$. The result must have orthonormal rows.""",
     "def sym_dec(W):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def sym_dec(W):\n    s, u = np.linalg.eigh(W @ W.T)\n    return (u * (1.0 / np.sqrt(s))) @ u.T @ W",
     r"""_Wd = sym_dec(W0)
check_array("T5 rows orthonormal", _Wd @ _Wd.T, np.eye(3), tol=1e-9)
_s, _u = np.linalg.eigh(W0 @ W0.T)
check_array("T5 sym_dec", _Wd, (_u * (1 / np.sqrt(_s))) @ _u.T @ W0, tol=1e-9)"""),
    (r"""**Task 6 (full FastICA, matched to sklearn).** Write `my_fastica(X, w_init, tol=1e-4, max_iter=200)` that reproduces `FastICA(3, w_init=w_init, whiten="unit-variance").fit_transform(X)`: sklearn's whitening (SVD of the centred $X^\top$, columns of $U$ signed by their first entry, $K=(U/d)^\top$, $z = \sqrt n\,K\tilde x$), the parallel loop with `sym_dec`, then sources $WK\tilde x$ scaled to unit variance (Part 3). Store `S_hat = my_fastica(X, W0)`.""",
     "def my_fastica(X, w_init, tol=1e-4, max_iter=200):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nS_hat = None",
     "def my_fastica(X, w_init, tol=1e-4, max_iter=200):\n    Xc = X - X.mean(0)\n    U, d = np.linalg.svd(Xc.T, full_matrices=False)[:2]\n    U = U * np.sign(U[0])\n    K = (U / d).T\n    Z = K @ Xc.T * np.sqrt(len(X))\n    W = sym_dec(w_init)\n    for _ in range(max_iter):\n        Y = np.tanh(W @ Z)\n        W1 = sym_dec(Y @ Z.T / Z.shape[1] - (1 - Y ** 2).mean(1)[:, None] * W)\n        lim = np.max(np.abs(np.abs(np.einsum('ij,ij->i', W1, W)) - 1))\n        W = W1\n        if lim < tol:\n            break\n    Sh = (W @ K @ Xc.T).T\n    return Sh / Sh.std(0)\n\n\nS_hat = my_fastica(X, W0)",
     r"""_Ssk = FastICA(3, w_init=W0, whiten="unit-variance", max_iter=200, tol=1e-4).fit_transform(X)
check_array("T6 S_hat = sklearn FastICA", S_hat, _Ssk, tol=1e-7)"""),
    (r"""**Task 7 (up to sign / permutation / scale).** Store `best_r_ica` = for each true source (column of `S`), the largest $|$correlation$|$ with any column of `S_hat` (an array of 3), and `best_r_pca` = the same for `PCA(3, whiten=True).fit_transform(X)`.""",
     "best_r_ica = None  # YOUR CODE HERE\nbest_r_pca = None",
     "best_r_ica = abs_corr(S_hat, S).max(0)\nbest_r_pca = abs_corr(PCA(3, whiten=True).fit_transform(X), S).max(0)",
     r"""check_array("T7 best_r_ica", best_r_ica, abs_corr(_Ssk, S).max(0), tol=1e-7)
check_array("T7 best_r_pca", best_r_pca, abs_corr(PCA(3, whiten=True).fit_transform(X), S).max(0), tol=1e-7)
check("T7 ICA recovers all sources (min |r| > 0.99)", bool(best_r_ica.min() > 0.99), True)
check("T7 PCA does not", bool(best_r_pca.min() < 0.95), True)"""),
    (r"""**Task 8 (estimated mixing matrix).** Fit `ica = FastICA(3, w_init=W0, whiten="unit-variance").fit(X)`. Store `A_hat = ica.mixing_` and `recon_ok` = `True` if `ica.inverse_transform(ica.transform(X))` equals `X` within `1e-8` (use `np.allclose(..., atol=1e-8)`).""",
     "ica = None  # YOUR CODE HERE\nA_hat = None\nrecon_ok = None",
     "ica = FastICA(3, w_init=W0, whiten=\"unit-variance\").fit(X)\nA_hat = ica.mixing_\nrecon_ok = bool(np.allclose(ica.inverse_transform(ica.transform(X)), X, atol=1e-8))",
     r"""_ica = FastICA(3, w_init=W0, whiten="unit-variance").fit(X)
check_array("T8 A_hat", A_hat, _ica.mixing_, tol=1e-7)
check("T8 recon_ok", recon_ok, True)
_P = np.abs(np.linalg.pinv(A_hat) @ A)
_P = _P / _P.max(1, keepdims=True)
check("T8 pinv(A_hat) A is close to a scaled permutation", bool(np.sort(_P, 1)[:, -2].max() < 0.1), True)"""),
    (r"""**Task 9 (process factors in WS data).** For `df = ws_parametric_pca(seed=4)`, standardise the tests with the lot A-C means / sds (as in m22), fit `FastICA(3, random_state=0, whiten="unit-variance")` on the lot A-C rows, and store `r_factors` = for each hidden factor column `f1, f2, f3` the largest $|$correlation$|$ with any IC (lot A-C rows), and `kurt_ics` = the excess kurtosis (`stats.kurtosis`) of the 3 ICs on lot A-C, **sorted ascending**.""",
     "r_factors = None  # YOUR CODE HERE\nkurt_ics = None",
     "_df = ws_parametric_pca(seed=4)\n_T = _df.attrs['tests']\n_tr = (_df['lot'] != 'D').to_numpy()\n_X = _df[_T].to_numpy()\n_Z = (_X - _X[_tr].mean(0)) / _X[_tr].std(0, ddof=1)\n_ic = FastICA(3, random_state=0, whiten='unit-variance').fit_transform(_Z[_tr])\nr_factors = abs_corr(_ic, _df.loc[_tr, ['f1', 'f2', 'f3']].to_numpy()).max(0)\nkurt_ics = np.sort(stats.kurtosis(_ic, axis=0))",
     r"""_d = ws_parametric_pca(seed=4)
_tt = _d.attrs["tests"]
_m = (_d["lot"] != "D").to_numpy()
_xx = _d[_tt].to_numpy()
_zz = (_xx - _xx[_m].mean(0)) / _xx[_m].std(0, ddof=1)
_icc = FastICA(3, random_state=0, whiten="unit-variance").fit_transform(_zz[_m])
check_array("T9 r_factors", r_factors, abs_corr(_icc, _d.loc[_m, ["f1", "f2", "f3"]].to_numpy()).max(0), tol=1e-6)
check_array("T9 kurt_ics", kurt_ics, np.sort(stats.kurtosis(_icc, axis=0)), tol=1e-6)
check("T9 every factor recovered (|r| > 0.97)", bool(r_factors.min() > 0.97), True)
check("T9 one IC is super-Gaussian (the Laplace factor)", bool(kurt_ics[-1] > 1.0), True)"""),
    (r"""**Task 10 (interpretation).** Answer with `True` / `False`:
- `gaussian_ok`: can ICA separate two independent **Gaussian** sources?
- `order_meaningful`: does the order of the ICs mean "most important first", as in PCA?
- `needs_enough_channels`: do you need at least as many measured channels as sources you want to separate?
- `uncorrelated_means_independent`: are uncorrelated signals always independent?""",
     "gaussian_ok = None  # YOUR CODE HERE\norder_meaningful = None\nneeds_enough_channels = None\nuncorrelated_means_independent = None",
     "gaussian_ok = False\norder_meaningful = False\nneeds_enough_channels = True\nuncorrelated_means_independent = False",
     r"""check("T10 gaussian_ok", gaussian_ok, False)
check("T10 order_meaningful", order_meaningful, False)
check("T10 needs_enough_channels", needs_enough_channels, True)
check("T10 uncorrelated_means_independent", uncorrelated_means_independent, False)"""),
]
def build(kind: str):
    head = (f"# m23 ICA: {kind}\n\n"
            "Data: `mixed_sources(3000, angle_deg=40, third='laplace', seed=7)`: three measured channels `X` that mix a 5 Hz "
            "device output, a 13 Hz square-wave supply ripple and a spiky (Laplace) noise through the crosstalk matrix `A`; "
            "the true sources `S` are given so that you can grade the separation. `W0` is a fixed starting matrix. "
            "Task 9 uses the 40-test WS table of m22. Write your code in the cells marked `# YOUR CODE HERE`, then run the "
            "check cell below it. Tasks build on each other: run them in order.")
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