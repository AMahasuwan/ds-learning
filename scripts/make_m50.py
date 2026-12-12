"""Generate the m50 capstone notebooks (unsupervised / anomaly view): lesson, assignment, solution.
Run: conda run -n ds_learning python scripts/make_m50.py
Idempotent: overwrites the three notebooks in modules/b7_capstones/m50_capstone_unsupervised_anomaly/.
Shared problem: dslearn/capstone.py (never edited here). Label-free helpers: dslearn/anomaly_m50.py.
Running the lesson saves 9 results with save_result and writes assets/m50_page.json for the Streamlit page.
"""
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
OUT = Path(__file__).resolve().parent.parent / "modules" / "b7_capstones" / "m50_capstone_unsupervised_anomaly"
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}
def md(text: str):
    return new_markdown_cell(text.strip("\n"))
def code(text: str):
    return new_code_cell(text.strip("\n"))
SETUP = r"""
import os
import json
import warnings
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")   # share the GPU with other notebooks
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.covariance import EmpiricalCovariance, MinCovDet
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.cluster import DBSCAN
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
import xgboost as xgb
from dslearn import capstone as C
from dslearn import anomaly_m50 as A
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import use_style
set_module("m50_capstone_unsupervised_anomaly")
use_style()
warnings.filterwarnings("ignore", message=".*groups parameter is ignored.*")
warnings.filterwarnings("ignore", message=".*determinant has increased.*")
pd.set_option("display.precision", 4)
MODULE = "m50_capstone_unsupervised_anomaly"
XGB_DEVICE = "cuda" if xgb.build_info().get("USE_CUDA") else "cpu"
print("xgboost", xgb.__version__, "| device for the supervised hybrid:", XGB_DEVICE)
"""
DATA = r"""
tr, va = C.get_train(), C.get_val()
C.assert_no_test_lots(tr); C.assert_no_test_lots(va)
yv = va[C.TARGET].to_numpy()
pre = A.ws_scaler(tr)                      # fitted on the train lots, on X only: no label is read
Ztr, Zva = A.ws_matrix(pre, tr), A.ws_matrix(pre, va)
_reg = C.load_results()
_b46 = _reg[_reg["module_id"] == "m46_capstone_problem_data"] if len(_reg) else _reg
_b46 = _b46[_b46["model_name"] != "no screen"] if len(_b46) else _b46
AP_BAR = float(_b46["ap"].max()) if len(_b46) else 0.118
COST_NO = C.COST_ESCAPE * int(yv.sum())
print(f"train {Ztr.shape}, validation {Zva.shape}; quality bar: AP > {AP_BAR:.4f}, cost < {COST_NO}")
"""
LESSON = [md(r"""
# m50 Capstone: the unsupervised / anomaly view (lesson)
**The capstone question, asked without labels:** *"Which dies look unlike the population of good wafer-sort (WS) dies, and are those the dies that later fail final test (FT)?"*
m47-m49 learned the FT fail from labelled examples. Here every screen is fitted **without the FT label**, on the WS readings of the train lots only; the labels of the validation lots are used afterwards, only to measure how well "unusual" predicts "fails". This is how outlier screens such as part average testing (PAT) run in production, where an FT label for the current lot does not exist yet.
**Recap of the family (earlier modules):**
| Module | Method | What it measures |
|---|---|---|
| m25 anomaly detection | z-scores, robust z, isolation forest, LOF | distance from the bulk, how easy a point is to isolate, local density |
| m22 PCA | principal components | the low-dimensional "normal" subspace: SPE (off-model) and $T^2$ (in-model) |
| m36 autoencoders | non-linear compression | reconstruction error of a network trained on normal data |
| m18-m21 clustering | k-means, GMM, hierarchical, DBSCAN | groups and dense spatial clusters (wafer patterns) |
| m41, m42 | lot-grouped CV, rare-class metrics | honest validation and AP / cost |
| m46 | the shared problem | data, frozen lot split, `score`, `choose_threshold`, registry |
| Part | Content |
|---|---|
| 1 | Data preparation for label-free screens (and why it differs from m47-m49) |
| 2 | PAT: dynamic (per lot) and static limits, robust z from scratch |
| 3 | Robust Mahalanobis distance (MCD) and masking |
| 4 | Isolation forest, the score rebuilt from the trees |
| 5 | Local outlier factor (LOF) from scratch |
| 6 | PCA: SPE and Hotelling $T^2$ from scratch |
| 7 | Autoencoder (Keras, GPU) with a NumPy forward-pass check |
| 8 | Labels come in: evaluation on the validation lots, lot-bootstrap CIs, registry |
| 9 | The anomaly score as an extra feature of a supervised model (lot-CV) |
| 10 | Excursion and cluster detection: lot L06 |
| 11 | When label-free screening is the right tool |
**References used in this module**
- NIST/SEMATECH e-Handbook of Statistical Methods › 1. Exploratory Data Analysis › 1.3.5.17. Detection of Outliers › p.282 (outlier labeling vs accommodation vs identification; robust techniques when outliers are present).
- NIST/SEMATECH e-Handbook of Statistical Methods › 1. Exploratory Data Analysis › 1.3.5.17. Detection of Outliers › p.283 (masking and swamping; the modified z-score with the median and MAD, $|M| > 3.5$ as a potential outlier).
- IC Test Engineering & ATE Methodology › 8. Data analysis and statistical quality in test › 8.3 Outlier detection and production analytics (robust z $0.6745(x-\tilde x)/\text{MAD}$; DPAT/SPAT need stable baselines; small lots confuse noise with abnormality; dies that are outliers on many unrelated parameters point to contact/handling damage; outlier screens complement physics limits).
- Not in the course library: AEC-Q001 Rev-D *Guidelines for part average testing* (Automotive Electronics Council); Rousseeuw & Van Driessen, *A fast algorithm for the minimum covariance determinant estimator* (Technometrics 1999); Liu, Ting & Zhou, *Isolation forest* (ICDM 2008); Breunig et al., *LOF* (SIGMOD 2000).
"""), code(SETUP), md(r"""
## Part 1. Data preparation for label-free screens
| Decision | Choice | Why |
|---|---|---|
| Columns | the 19 WS tests only | the nuisance columns (`chuck_temp_c`, `probe_card`, `test_time_ms`) carry no physics: an anomaly detector would call a whole lot "unusual" because its chuck was 2 °C warmer. `ft_idd_ma` is the leak trap (measured at FT) and is never used |
| Fitted on | the train lots L01-L10, **without** `ft_fail` | a label-free screen must not read a label; it is also what production can do on a new product |
| Pipeline | `C.make_preprocessor(WS_TESTS)`: log10 of the leakages, median imputation, robust clip at 5 robust sd, standard scaling | distances and covariances need comparable units; a 40x contact glitch would otherwise own the covariance |
| Missing flags | dropped (`A.ws_matrix` keeps the first 19 columns) | a 0/1 flag is not a measurement: in a distance it creates fake "anomalies" for every die with a missing gain |
| Clipping | kept at k = 5 | caution: clipping *hides* how extreme an outlier was, but 5 robust sd still lies far beyond any screen limit used below, so the ranking of outliers is kept |
| Twins | kept | covariance-aware methods (Mahalanobis, PCA) handle them correctly and even gain from them: a die whose twins *disagree* is unusual (Part 6). Isolation forest and LOF count the shared direction twice, which is a known weakness |
| Labels | only in Part 8, on the validation lots | so every choice up to Part 7 is honest |
"""), code(DATA + r"""
check("19 WS tests, no nuisance, no leak trap", Ztr.shape[1], 19)
check("no NaN after the pipeline", int(np.isnan(Ztr).sum() + np.isnan(Zva).sum()), 0)
check("the preprocessor never saw a validation lot", sorted(set(tr['lot'])) == C.SPLIT['train'], True)
""")]
LESSON += [md(r"""
## Part 2. Part average testing (PAT)
PAT rejects a die whose test value lies far from the **population of its peers**, even when it is inside the data-sheet limits. The robust z of a value $x$ in a population with median $\tilde x$ is
$$z = \frac{x - \tilde x}{1.4826\,\text{MAD}},\qquad \text{MAD} = \operatorname{median}|x_i - \tilde x|.$$
$1.4826 = 1/\Phi^{-1}(0.75)$ turns the MAD into a standard deviation for Gaussian data, but unlike the sd it is not inflated by the outliers themselves (NIST 1.3.5.17; the modified z of NIST is $0.6745\,(x-\tilde x)/\text{MAD}$, the same quantity).
- **Dynamic PAT** (DPAT): median and MAD are computed **per lot** (or per wafer) on the lot being tested, so the limits move with the process. Label-free and available at WS before ink-out.
- **Static PAT** (SPAT): limits learned once from a baseline (here: all train lots) and frozen.
- **Score of a die**: $\max_j |z_j|$ over the 19 tests; the classic limit is $|z| \ge 6$ (AEC-Q001 uses $\pm 6\sigma$ robust limits).
| Hyperparameter | Plain words | Recommended and why |
|---|---|---|
| `k` | how many robust sd from the median a die may be | 6 for an automotive-style PAT: rejects < 1 % of good parts; 3-4 only on known-sensitive tests |
| population (`by`) | which dies form the peer group | the lot (DPAT); a wafer is too small for stable tails (IC Test 8.3: small lots confuse noise with abnormality) |
| tests | which columns get a PAT limit | all WS tests here; in production only tests with a known reliability link |
"""), code(r"""
x = np.log10(tr.loc[tr["lot"] == "L01", "ileak_vdd_na"].to_numpy())
med = np.median(x)
mad = np.median(np.abs(x - med))
z_hand = (x - med) / (1.4826 * mad)
print(f"L01 log10 ileak_vdd: median {med:.4f}, 1.4826 MAD {1.4826 * mad:.4f}, sd {x.std(ddof=1):.4f}")
check("1.4826 MAD = scipy's normal-scaled MAD", 1.4826 * mad, stats.median_abs_deviation(x, scale="normal"), tol=1e-4)
Zr_tr = A.robust_z_by_lot(tr)
check_array("A.robust_z_by_lot = the hand robust z (L01, ileak_vdd)",
            Zr_tr[(tr["lot"] == "L01").to_numpy(), C.WS_TESTS.index("ileak_vdd_na")], z_hand, tol=1e-9)
K_PAT = 6.0
s_pat, s_pat_tr = A.pat_score(va), A.pat_score(tr)
LIM = A.static_pat_limits(tr, k=K_PAT)
s_spat, s_spat_tr = A.static_pat_score(va, LIM), A.static_pat_score(tr, LIM)
print(f"dies with a |z| >= {K_PAT:.0f} on any test: dynamic PAT train {np.mean(s_pat_tr >= K_PAT):.2%}, "
      f"static PAT train {np.mean(s_spat_tr >= K_PAT):.2%}")
display(LIM.head(6).round(4))
j = C.WS_TESTS.index("rcont_ohm")
fig, axes = plt.subplots(1, 2, figsize=(11, 3))
axes[0].hist(Zr_tr[:, C.WS_TESTS.index("vth_n_mv")], bins=120, color="#0072B2")
axes[0].set(yscale="log", title="dynamic-PAT robust z of vth_n (train)", xlabel="z")
axes[1].hist(np.clip(Zr_tr[:, j], -20, 60), bins=120, color="#D55E00")
axes[1].set(yscale="log", title="rcont_ohm (contact glitches, clipped at 60)", xlabel="z")
for ax in axes:
    ax.axvline(K_PAT, color="k", ls="--", lw=0.8); ax.axvline(-K_PAT, color="k", ls="--", lw=0.8)
plt.tight_layout(); plt.show()
check("the 6-sigma PAT flags well under 2 % of the train dies", bool(np.mean(s_pat_tr >= K_PAT) < 0.02), True)
"""), md(r"""
**Reading the result.** Almost every PAT reject at $k=6$ is a contact glitch of `rcont_ohm`: a univariate screen sees only one test at a time, and on a single test the FT-fail mechanisms of this product are small shifts (Idd, bandgap) or *combinations* (the vth ring, leak AND contact). That is the motivation for the multivariate scores below.
""")]
LESSON += [md(r"""
## Part 3. Robust Mahalanobis distance
For a scaled WS vector $\mathbf z$ with centre $\boldsymbol\mu$ and covariance $\mathbf S$,
$$d^2(\mathbf z) = (\mathbf z-\boldsymbol\mu)^\top \mathbf S^{-1} (\mathbf z-\boldsymbol\mu) \;\sim\; \chi^2_{p}\ \text{for Gaussian data } (p = 19).$$
It measures distance in units of the population's own spread *in every direction*, so a die that breaks a correlation (twins disagree) is far even if each value alone is normal. From scratch: Cholesky $\mathbf S = \mathbf L\mathbf L^\top$, solve $\mathbf L\mathbf w = \mathbf z-\boldsymbol\mu$, then $d^2 = \|\mathbf w\|^2$ (never invert $\mathbf S$).
**Masking** (NIST 1.3.5.17): the outliers inflate the classical covariance, so they look *less* outlying. The **minimum covariance determinant** (MCD) estimator fits $\boldsymbol\mu, \mathbf S$ on the subset of $h$ points whose covariance has the smallest determinant: the tightest core of the data.
| Hyperparameter | Plain words | Recommended and why |
|---|---|---|
| `support_fraction` $h/n$ | share of dies trusted as "the core" | 0.75: tolerates up to 25 % contamination (L06 is 10 % of the train dies) while staying efficient; 0.5 is the most robust but noisier |
| fit sample | dies used to fit | every 3rd train die (6340): MCD is $O(n p^2)$ per iteration, the estimate is stable at this size |
| `random_state` | seed of the random starting subsets | fixed for reproducibility |
"""), code(r"""
ec = EmpiricalCovariance().fit(Ztr)
d2_scratch = A.mahalanobis_scratch(Zva, ec.location_, ec.covariance_)
err_maha = float(np.max(np.abs(d2_scratch - ec.mahalanobis(Zva))))
print(f"from-scratch vs sklearn Mahalanobis: max |diff| = {err_maha:.2e}")
check_array("from-scratch d2 = sklearn EmpiricalCovariance", d2_scratch, ec.mahalanobis(Zva), tol=1e-8)
mcd = MinCovDet(support_fraction=0.75, random_state=0).fit(Ztr[::3])
s_maha, s_maha_tr = mcd.mahalanobis(Zva), mcd.mahalanobis(Ztr)
chi = stats.chi2.ppf(0.999, df=Ztr.shape[1])
share_cls, share_rob = np.mean(ec.mahalanobis(Ztr) > chi), np.mean(s_maha_tr > chi)
print(f"train dies beyond the chi2(19) 0.999 quantile {chi:.1f}: classical {share_cls:.2%}, robust MCD {share_rob:.2%} (Gaussian: 0.10 %)")
fig, ax = plt.subplots(figsize=(7, 3))
bins = np.linspace(0, 8, 100)
ax.hist(np.log(ec.mahalanobis(Ztr)), bins=bins, alpha=0.6, label="classical", color="#0072B2")
ax.hist(np.log(s_maha_tr), bins=bins, alpha=0.6, label="robust (MCD)", color="#D55E00")
ax.axvline(np.log(chi), color="k", ls="--", lw=0.8, label="chi2 0.999")
ax.set(yscale="log", xlabel="log d2", title="Mahalanobis distance of the train dies"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
check("the robust fit unmasks more outliers than the classical one", bool(share_rob > share_cls), True)
""")]
LESSON += [md(r"""
## Part 4. Isolation forest
Build random trees on random sub-samples: each node picks a random test and a random cut between its min and max. An outlier is **isolated in few cuts**. With $h(\mathbf z)$ the depth at which $\mathbf z$ lands in a tree plus $c(n_{leaf})$ for the part of the tree not grown,
$$s(\mathbf z) = 2^{-\,\mathbb E[h(\mathbf z)] / c(\psi)},\qquad c(n) = 2H(n-1) - \tfrac{2(n-1)}{n},\ H(i)\approx \ln i + 0.5772,$$
where $c(\psi)$ is the mean depth of an unsuccessful search in a binary search tree of $\psi$ points: it normalises the depth so $s \to 1$ for clear outliers and $s \approx 0.5$ for ordinary points. sklearn's `score_samples` returns $-s$; we use $+s$ (higher = more anomalous).
| Hyperparameter | Plain words | Recommended and why |
|---|---|---|
| `n_estimators` | number of random trees | 300: the score is an average, its noise falls as $1/\sqrt{T}$; beyond ~300 nothing changes |
| `max_samples` $\psi$ | dies per tree | 256 (the paper's default): small samples avoid *swamping* and *masking*, the tree depth limit is $\log_2 \psi = 8$ |
| `max_features` | tests per tree | 1.0 (all): with 19 tests of which only a few carry the fail signal, sub-sampling would dilute it further |
| `contamination` | only sets `predict`'s cut | unused: the threshold comes from the cost on the validation lots (or a fixed reject budget) |
"""), code(r"""
iso = IsolationForest(n_estimators=300, max_samples=256, random_state=0).fit(Ztr)
s_iso, s_iso_tr = -iso.score_samples(Zva), -iso.score_samples(Ztr)
s_iso_scratch = A.iforest_scores_scratch(iso, Zva[:1000])
err_iso = float(np.max(np.abs(s_iso_scratch - iso.score_samples(Zva[:1000]))))
print(f"isolation-forest score rebuilt from depth + c(n_leaf): max |diff| = {err_iso:.2e}")
check_array("from-scratch path-length score = sklearn score_samples", s_iso_scratch, iso.score_samples(Zva[:1000]), tol=1e-10)
check("c(256) formula", float(A.c_factor([256])[0]), 2 * (np.log(255) + np.euler_gamma) - 2 * 255 / 256, tol=1e-12)
check("c(2) = 1", float(A.c_factor([2])[0]), 1.0)
""")]
LESSON += [md(r"""
## Part 5. Local outlier factor (LOF)
LOF compares the density around a die with the density around its $k$ neighbours. With $N_k(a)$ the $k$ nearest neighbours and $d_k(b)$ the distance of $b$ to its $k$-th neighbour:
$$\text{reach}_k(a,b) = \max\{d_k(b), d(a,b)\},\quad \text{lrd}(a) = \Big[\tfrac1k\textstyle\sum_{b\in N_k(a)} \text{reach}_k(a,b)\Big]^{-1},\quad \text{LOF}(a) = \tfrac1k\textstyle\sum_{b\in N_k(a)} \frac{\text{lrd}(b)}{\text{lrd}(a)}.$$
LOF $\approx 1$ inside a cluster, $\gg 1$ for a die in a sparse region next to a dense one. It is *local*: it finds dies that are unusual for their neighbourhood of the WS space, even where the global density is low.
| Hyperparameter | Plain words | Recommended and why |
|---|---|---|
| `n_neighbors` $k$ | size of the neighbourhood | 20 (the usual default, 10-50): smaller is noisy, larger blurs small dense groups |
| `novelty=True` | fit on train, score new dies | required here: the validation dies are scored against the train-lot population |
| metric | distance | Euclidean on the scaled tests (twins count double: a known bias) |
"""), code(r"""
sub = Ztr[:1500]
lof_s = A.lof_scratch(sub, 20)
lof_sk = -LocalOutlierFactor(n_neighbors=20).fit(sub).negative_outlier_factor_
err_lof = float(np.max(np.abs(lof_s - lof_sk)))
print(f"from-scratch LOF vs sklearn on 1500 train dies: max |diff| = {err_lof:.2e}")
check_array("from-scratch LOF = sklearn", lof_s, lof_sk, tol=1e-8)
lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(Ztr)
s_lof, s_lof_tr = -lof.score_samples(Zva), -lof.score_samples(Ztr)
print(f"LOF on the validation dies: median {np.median(s_lof):.3f}, 99th percentile {np.quantile(s_lof, 0.99):.3f}")
""")]
LESSON += [md(r"""
## Part 6. PCA: SPE and Hotelling $T^2$
PCA (m22) splits every scaled die into a part inside the first $q$ components and a residual. With loadings $\mathbf P_q$, scores $\mathbf t = \mathbf P_q^\top(\mathbf z-\boldsymbol\mu)$ and eigenvalues $\lambda_j$:
$$T^2 = \sum_{j=1}^{q} \frac{t_j^2}{\lambda_j}\ \ (\text{unusual along the normal directions}),\qquad \text{SPE} = Q = \|(\mathbf z-\boldsymbol\mu) - \mathbf P_q\mathbf t\|^2\ \ (\text{unusual off the model}).$$
On this product the twin pairs make three near-zero eigen-directions ("twin A minus twin B"). A die whose twins disagree, for example an I/O leakage raised by a local blob that the supply leakage does not see, has a large SPE and an ordinary $T^2$.
| Hyperparameter | Plain words | Recommended and why |
|---|---|---|
| $q$ | number of components kept as "normal" | the smallest $q$ explaining 80 % of the variance (a label-free rule): fewer puts real variation into SPE, more lets anomalies hide inside the model |
"""), code(r"""
_, _, evr = A.pca_spe_t2(Ztr, Ztr[:2], 1)
Q_PCA = int(np.searchsorted(np.cumsum(evr), 0.80) + 1)
spe_va, t2_va, _ = A.pca_spe_t2(Ztr, Zva, Q_PCA)
spe_tr, t2_tr, _ = A.pca_spe_t2(Ztr, Ztr, Q_PCA)
pca = PCA(Q_PCA).fit(Ztr)
T = pca.transform(Zva); R = Zva - pca.inverse_transform(T)
err_spe = float(np.max(np.abs(spe_va - np.sum(R ** 2, 1))))
err_t2 = float(np.max(np.abs(t2_va - np.sum(T ** 2 / pca.explained_variance_, 1))))
print(f"q = {Q_PCA} components explain {np.cumsum(evr)[Q_PCA - 1]:.1%}; from scratch vs sklearn: SPE {err_spe:.1e}, T2 {err_t2:.1e}")
print("smallest eigenvalue shares (the twin directions):", np.round(evr[-3:], 4))
check_array("from-scratch SPE = sklearn PCA", spe_va, np.sum(R ** 2, 1), tol=1e-8)
check_array("from-scratch T2 = sklearn PCA", t2_va, np.sum(T ** 2 / pca.explained_variance_, 1), tol=1e-8)
check("three twin directions hold < 1 % of the variance each", bool(np.all(evr[-3:] < 0.01)), True)
fig, ax = plt.subplots(figsize=(7, 2.8))
ax.bar(range(1, 20), evr, color="#0072B2"); ax.axvline(Q_PCA + 0.5, color="k", ls="--", lw=0.8)
ax.set(xlabel="component", ylabel="explained variance share", title=f"scree plot (q = {Q_PCA} kept)")
plt.tight_layout(); plt.show()
""")]
LESSON += [md(r"""
## Part 7. Autoencoder (Keras, GPU)
A small dense autoencoder (m36) $19 \to 12 \to 4 \to 12 \to 19$ is trained to reproduce the scaled WS vector of the train dies; its reconstruction error $\|\mathbf z - \hat{\mathbf z}\|^2$ is the anomaly score. It is a non-linear PCA: the 4-unit code can bend along curved structure that a linear subspace cannot.
| Hyperparameter | Plain words | Recommended and why |
|---|---|---|
| widths 12 / code 4 | how much the network may compress | code 4 < 19 forces it to learn the correlations; a code near 19 would copy everything, anomalies included |
| activation | ReLU in the hidden layers, linear code and output | the scaled tests are unbounded and signed |
| L2 `1e-4` | weight decay | keeps the map smooth so rare dies are reconstructed badly, not memorised |
| Adam `lr=3e-3`, batch 256 | optimiser step and batch | converges in ~20-40 epochs on 15k dies |
| early stopping (patience 6) | stop when the reconstruction loss on held-out **lots** L09-L10 stops falling | label-free model selection by whole lots, like the lot-CV of m41 |
TF32 is switched off for the exact NumPy check (on this GPU TF32 is on by default and changes the 4th digit).
"""), code(r"""
import tensorflow as tf
import keras
tf.config.experimental.enable_tensor_float_32_execution(False)
gpus = tf.config.list_physical_devices("GPU")
print("TensorFlow", tf.__version__, "| GPUs:", gpus)
DEVICE = "/GPU:0" if gpus else "/CPU:0"
fit_m = tr["lot"].isin(C.SPLIT["train"][:8]).to_numpy()
keras.utils.set_random_seed(50)
with tf.device(DEVICE):
    ae = A.build_autoencoder(Ztr.shape[1], hidden=12, code=4)
    hist = ae.fit(Ztr[fit_m], Ztr[fit_m], validation_data=(Ztr[~fit_m], Ztr[~fit_m]), epochs=60, batch_size=256,
                  verbose=0, callbacks=[keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True)])
w0 = ae.weights[0]
print("trained on device:", getattr(w0, "value", w0).device, f"| epochs {len(hist.history['loss'])}, "
      f"best held-out-lot MSE {min(hist.history['val_loss']):.4f} (PCA q={Q_PCA}: {np.mean(spe_tr[~fit_m]) / 19:.4f})")
rec_va = ae.predict(Zva, batch_size=2048, verbose=0)
rec_tr = ae.predict(Ztr, batch_size=2048, verbose=0)
err_ae = float(np.max(np.abs(A.autoencoder_numpy(ae, Zva) - rec_va)))
print(f"NumPy forward pass vs Keras: max |diff| = {err_ae:.2e}")
check_array("NumPy forward pass = Keras predict", A.autoencoder_numpy(ae, Zva), rec_va, tol=1e-4)
s_ae, s_ae_tr = np.sum((Zva - rec_va) ** 2, 1), np.sum((Ztr - rec_tr) ** 2, 1)
fig, ax = plt.subplots(figsize=(6, 2.6))
ax.plot(hist.history["loss"], label="train lots L01-L08"); ax.plot(hist.history["val_loss"], label="held-out lots L09-L10")
ax.set(xlabel="epoch", ylabel="MSE", title="autoencoder training (no labels)"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
""")]
LESSON += [md(r"""
## Part 8. Labels come in: evaluation on the validation lots
Now, and only now, the FT label of the validation lots is read. Every score is evaluated exactly like m47-m49: the cost-optimal threshold `C.choose_threshold` on the validation lots, then `C.score`. Two extras:
- **A label-free threshold**: what the screen would cost if it were run with no labels at all: PAT at $|z| \ge 6$, every other score at its train-lot 99th percentile (a 1 % reject budget fixed in advance).
- **Lot-bootstrap 90 % CI**: the validation set has about 75 fails in 3 lots, so a single AP is noisy. `A.lot_bootstrap_ci` draws the 3 lots with replacement, then the 6 wafers inside each drawn lot with replacement, and recomputes AP and the cost at the fixed threshold. (Three lots alone give only 10 distinct resamples; the wafer level makes the interval usable while keeping the lot structure.)
"""), code(r"""
SCORES = {"PAT dynamic (per lot)": (s_pat, K_PAT), "PAT static (train limits)": (s_spat, K_PAT),
          "robust Mahalanobis": (s_maha, np.quantile(s_maha_tr, 0.99)), "isolation forest": (s_iso, np.quantile(s_iso_tr, 0.99)),
          "LOF": (s_lof, np.quantile(s_lof_tr, 0.99)), "PCA SPE": (spe_va, np.quantile(spe_tr, 0.99)),
          "PCA T2": (t2_va, np.quantile(t2_tr, 0.99)), "autoencoder": (s_ae, np.quantile(s_ae_tr, 0.99))}
RES, PRED = {}, {}
def evaluate(name, s, t_label_free=None, n_boot=300):
    s = np.asarray(s, float)
    t = C.choose_threshold(yv, s)
    m = C.score(yv, s, t)
    ci = A.lot_bootstrap_ci(yv, s, va["lot"], va["wafer"], t, n_boot=n_boot)
    m.update({k: ci[k] for k in ["ap_lo", "ap_hi", "cost_lo", "cost_hi"]})
    if t_label_free is not None:
        lf = C.score(yv, s, float(t_label_free))
        m.update({"t_label_free": float(t_label_free), "cost_label_free": lf["cost"], "capture_label_free": lf["capture"],
                  "reject_label_free": lf["reject_rate"]})
    RES[name], PRED[name] = m, s
    return m
for name, (s, t_lf) in SCORES.items():
    evaluate(name, s, t_lf)
cols = ["auc", "ap", "ap_lo", "ap_hi", "cost", "cost_lo", "cost_hi", "capture", "reject_rate", "cost_label_free", "capture_label_free"]
tab = pd.DataFrame(RES).T[cols].astype(float)
display(tab.round(3))
print(f"bar: AP > {AP_BAR:.4f} (best m46 baseline), cost < {COST_NO} (no screen)")
check("every label-free screen ranks better than chance (AUC > 0.5)", bool((tab["auc"] > 0.5).all()), True)
check("every label-free screen costs less than no screen at its validation threshold", bool((tab["cost"] < COST_NO).all()), True)
check("thresholds are the validation cost optimum", all(abs(RES[n]["threshold"] - C.choose_threshold(yv, PRED[n])) < 1e-12 for n in RES), True)
check("no label-free screen reaches the supervised AP bar", bool(tab["ap"].max() < AP_BAR), True)
"""), code(r"""
fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
order = tab.sort_values("ap").index
axes[0].barh(order, tab.loc[order, "ap"], xerr=[tab.loc[order, "ap"] - tab.loc[order, "ap_lo"], tab.loc[order, "ap_hi"] - tab.loc[order, "ap"]],
             color="#0072B2", capsize=3)
axes[0].axvline(AP_BAR, color="#D55E00", ls="--", label=f"m46 bar {AP_BAR:.3f}")
axes[0].axvline(yv.mean(), color="grey", ls=":", label="chance = fail rate")
axes[0].set(xlabel="validation AP (90 % lot-bootstrap CI)"); axes[0].legend(fontsize=8)
for n in ["PAT dynamic (per lot)", "robust Mahalanobis", "PCA SPE", "LOF", "autoencoder"]:
    pr, rc, _ = precision_recall_curve(yv, PRED[n]); axes[1].plot(rc, pr, label=n, lw=1.2)
axes[1].set(xlabel="recall = capture", ylabel="precision", title="precision-recall on the validation lots", ylim=(0, 0.6))
axes[1].legend(fontsize=7)
plt.tight_layout(); plt.show()
"""), md(r"""
**Reading the result.** Every label-free score ranks fails above goods (AUC about 0.75-0.8) and every one saves cost against shipping everything, but none comes near the supervised AP bar: being *unusual* is only loosely the same as *failing FT* on this product. Why, mechanism by mechanism:
| FT-fail mechanism (m46) | Seen by label-free screens? |
|---|---|
| vth ring $z_n^2 + z_p^2$ | yes: a far-out die in the vth plane is far in Mahalanobis / LOF; this is most of what they catch |
| leak AND contact | partly: both are tails, but only their *combination* fails, and contact glitches (harmless) dominate the tails |
| linear Idd / bandgap / PSRR | weakly: the effect is a shift of a few tenths of a sd, inside the normal population |
| local blobs, edge ring | barely per die (the blob raises leakage 0.15 decade on 0.3 decade noise); visible in neighbour averages (Part 10) |
The label-free threshold columns show the practical risk: a 1 % budget fixed in advance costs more than the cost-optimal threshold, because without labels nobody knows how many dies are worth rejecting.
"""), code(r"""
for name, (s, t_lf) in SCORES.items():
    m = RES[name]
    C.save_result(MODULE, name, m, PRED[name], extra={
        "label_free": True, "fitted_on": "train lots L01-L10, WS tests only, no labels",
        "label_free_threshold": m["t_label_free"], "cost_at_label_free_threshold": m["cost_label_free"],
        "ap_ci90": [m["ap_lo"], m["ap_hi"]], "cost_ci90": [m["cost_lo"], m["cost_hi"]],
        "hyperparameters": {"PAT dynamic (per lot)": {"k": K_PAT, "by": "lot"}, "PAT static (train limits)": {"k": K_PAT},
                            "robust Mahalanobis": {"support_fraction": 0.75}, "isolation forest": {"n_estimators": 300, "max_samples": 256},
                            "LOF": {"n_neighbors": 20}, "PCA SPE": {"q": Q_PCA}, "PCA T2": {"q": Q_PCA},
                            "autoencoder": {"layers": [19, 12, 4, 12, 19], "l2": 1e-4, "epochs": len(hist.history["loss"])}}[name]})
reg = C.load_results()
check("8 label-free screens in the registry", int((reg["module_id"] == MODULE).sum()) >= 8, True)
""")]
HYBRID = r"""
NB_COLS = ["ileak_io_na", "ileak_vdd_na", "rcont_ohm", "vth_n_mv"]
def with_neighbours(d):
    d = d.reset_index(drop=True)
    return pd.concat([d, C.neighbour_features(d, NB_COLS)], axis=1)
trn, van = with_neighbours(tr), with_neighbours(va)
F_NB = C.FEATURES + [c + "_nb" for c in NB_COLS]
def xgb_model():
    return xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                             min_child_weight=5, reg_lambda=1.0, tree_method="hist", device=XGB_DEVICE, random_state=0, verbosity=0)
def hybrid(features, add_scores):
    return make_pipeline(A.AnomalyFeatures(features, q=10, add_scores=add_scores), xgb_model())
"""
LESSON += [md(r"""
## Part 9. The anomaly score as an extra feature of a supervised model
Label-free scores are weak screens on their own, but they summarise *all 19 tests at once* in a way a tree needs many splits to rebuild. So feed them to a supervised model. The pipeline is
`AnomalyFeatures` (inside: `make_preprocessor` of the features, plus a robust Mahalanobis $\log d^2$, an isolation-forest score and a PCA $\log$ SPE, all fitted **without labels on the training fold only**) $\to$ XGBoost.
Because the whole pipeline is refitted in every fold of `LotGroupKFold(5)`, the anomaly models never see the held-out lots. Four feature sets are compared by lot-CV AP on the train lots; the winner is refitted on all train lots, thresholded on the validation lots and saved.
| XGBoost hyperparameter | Plain words | Value and why (tuned in m48, fixed here) |
|---|---|---|
| `n_estimators`, `learning_rate` | number of trees, shrinkage per tree | 300 x 0.05: slow learning generalises better on 1.5 % fails |
| `max_depth` | depth of each tree | 4: enough for the leak-AND-contact interaction and the vth ring, shallow enough to resist lot noise |
| `subsample`, `colsample_bytree` | share of dies / columns per tree | 0.8 / 0.8: decorrelates the trees |
| `min_child_weight` | minimum hessian (about $p(1-p)\times$ dies) in a leaf | 5: no leaf built on a handful of fails |
| `device` | where it trains | `cuda` (GPU), printed above |
| `AnomalyFeatures(q=10)` | PCA components behind the SPE feature | 10; MCD `support_fraction=0.75`, 200 isolation trees with 256 dies each |
Neighbour means (`C.neighbour_features`, WS readings of the 8 adjacent dies) are label-free spatial features; they are computed per wafer, not fitted, so they can be built before the split.
"""), code(HYBRID + r"""
splits = C.lot_cv_splits(trn, 5)
C.assert_lot_grouped(splits, trn["lot"])
VARIANTS = {"WS features": (C.FEATURES, False), "WS + anomaly scores": (C.FEATURES, True),
            "WS + neighbours": (F_NB, False), "WS + neighbours + anomaly scores": (F_NB, True)}
cv_rows = {}
for vname, (feats, add) in VARIANTS.items():
    cv_rows[vname] = cross_val_score(hybrid(feats, add), trn[feats], trn[C.TARGET], cv=splits, scoring="average_precision")
cv_tab = pd.DataFrame(cv_rows, index=[f"fold {k + 1} " + "+".join(sorted(set(trn['lot'].to_numpy()[te]))) for k, (_, te) in enumerate(splits)]).T
cv_tab["mean"] = cv_tab.mean(axis=1); cv_tab["sd"] = cv_tab.iloc[:, :5].std(axis=1)
display(cv_tab.round(4))
BEST_VAR = cv_tab["mean"].idxmax()
feats_best, add_best = VARIANTS[BEST_VAR]
print("chosen by lot-CV on the train lots:", BEST_VAR)
check("ft_idd_ma is never a feature", "ft_idd_ma" not in feats_best, True)
check("the anomaly scores raise the lot-CV AP of the WS-only model", bool(cv_tab.loc["WS + anomaly scores", "mean"] > cv_tab.loc["WS features", "mean"]), True)
"""), code(r"""
hyb = hybrid(feats_best, add_best).fit(trn[feats_best], trn[C.TARGET])
p_hyb = hyb.predict_proba(van[feats_best])[:, 1]
m_hyb = evaluate("xgboost + anomaly scores", p_hyb)
p_plain = hybrid(C.FEATURES, False).fit(trn[C.FEATURES], trn[C.TARGET]).predict_proba(van[C.FEATURES])[:, 1]
m_plain = C.score(yv, p_plain, C.choose_threshold(yv, p_plain))
print({k: round(v, 4) if isinstance(v, float) else v for k, v in m_hyb.items()})
print(f"validation AP: hybrid {m_hyb['ap']:.4f} [{m_hyb['ap_lo']:.3f}, {m_hyb['ap_hi']:.3f}] vs the same XGBoost without anomaly scores "
      f"{m_plain['ap']:.4f}; cost {m_hyb['cost']} vs {m_plain['cost']}")
check("hybrid AP above the best m46 baseline", bool(m_hyb["ap"] > AP_BAR), True)
check("hybrid cost below no screen", bool(m_hyb["cost"] < COST_NO), True)
check("threshold from the validation lots", m_hyb["threshold"], C.choose_threshold(yv, p_hyb), tol=1e-12)
imp = pd.Series(hyb[-1].feature_importances_, index=[f"f{i}" for i in range(len(hyb[-1].feature_importances_))])
n_base = len(imp) - (3 if add_best else 0)
if add_best:
    imp.index = list(imp.index[:n_base]) + A.ANOMALY_COLUMNS
    print("gain-share rank of the anomaly features:", {c: int((imp.rank(ascending=False))[c]) for c in A.ANOMALY_COLUMNS}, "of", len(imp))
C.save_result(MODULE, "xgboost + anomaly scores", m_hyb, p_hyb, extra={
    "label_free": False, "features": BEST_VAR, "cv_ap": float(cv_tab.loc[BEST_VAR, "mean"]),
    "cv_table": {k: float(v) for k, v in cv_tab["mean"].items()}, "ap_ci90": [m_hyb["ap_lo"], m_hyb["ap_hi"]],
    "cost_ci90": [m_hyb["cost_lo"], m_hyb["cost_hi"]], "xgb": {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 4,
    "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5, "device": XGB_DEVICE}})
"""), md(r"""
### 9.1 Diagnostics: calibration, per-lot metrics, the escapes
"""), code(r"""
t_h = m_hyb["threshold"]
bins = pd.qcut(p_hyb, 10, duplicates="drop")
calib = pd.DataFrame({"p": p_hyb, "y": yv}).groupby(bins, observed=True).mean()
per_lot = pd.DataFrame({l: C.score(yv[va["lot"].to_numpy() == l], p_hyb[va["lot"].to_numpy() == l], t_h) for l in C.SPLIT["val"]}).T
display(per_lot[["n_fail", "auc", "ap", "capture", "escapes", "overkill", "cost", "dppm"]].astype(float).round(3))
fig, ax = plt.subplots(figsize=(4.5, 3.5))
ax.plot(calib["p"], calib["y"], "o-", color="#0072B2"); ax.plot([0, calib["p"].max()], [0, calib["p"].max()], "k:", lw=0.8)
ax.set(xlabel="mean predicted p (decile)", ylabel="observed FT fail rate", title="calibration on the validation lots")
plt.tight_layout(); plt.show()
esc = (p_hyb < t_h) & (yv == 1); cap = (p_hyb >= t_h) & (yv == 1)
Zr_va = pd.DataFrame(np.abs(A.robust_z_by_lot(va)), columns=C.WS_TESTS)
fa = pd.DataFrame({"escapes": Zr_va[esc].median(), "captured": Zr_va[cap].median(), "good dies": Zr_va[yv == 0].median()})
display(fa.sort_values("captured", ascending=False).head(8).round(2))
r_va = np.sqrt(va["x"] ** 2 + va["y"] ** 2) / 10
print(f"escapes {esc.sum()}: on the edge ring {np.mean(r_va[esc] > 0.92):.0%} | median robust Mahalanobis log d2: escapes "
      f"{np.median(np.log(s_maha[esc])):.2f}, captured {np.median(np.log(s_maha[cap])):.2f}, good {np.median(np.log(s_maha[yv == 0])):.2f}")
check("the captured fails are more anomalous than the escapes", bool(np.median(s_maha[cap]) > np.median(s_maha[esc])), True)
"""), md(r"""
**Reading the escapes.** The fails the hybrid ships look *ordinary* on every single test and in the multivariate distance: they are the fails driven by the hidden lot/wafer effect, the weak linear shifts and the blobs. No outlier method can find a die that is not an outlier, which is the honest limit of the anomaly view.
""")]
LESSON += [md(r"""
## Part 10. Excursion and cluster detection: lot L06
L06 is the excursion lot (m46): its leakage is about 1.2 robust sd higher and vth_n 1 sd higher, *for every die*. Three label-free views:
1. **Lot fingerprint** (`A.lot_fingerprint_t2`): the median of each WS test per lot, scored against the medians of the *other* lots (leave-one-lot-out robust z, summed squares). This is a lot-level SPC chart on 19 tests.
2. **Static vs dynamic PAT.** Dynamic PAT re-centres on each lot, so a whole-lot shift is **invisible** to it by construction; static limits learned on the baseline see it. Here on the shifted tests (leakages, vth_n) at $k = 3$.
3. **Spatial clusters** on each wafer: the robust z of `ileak_io_na` within its wafer is averaged over the 8 neighbours; dies in the top 10 % of that neighbour mean are clustered with DBSCAN (m21) on their x/y. DBSCAN `eps=1.5` (adjacent and diagonal dies are neighbours), `min_samples=5` (a cluster needs a filled 3x3 core, so isolated noisy dies are not "patterns").
Labels are used here only to describe the result (L06 is a train lot).
"""), code(r"""
fp = A.lot_fingerprint_t2(tr)
EXC_COLS = ["ileak_vdd_na", "ileak_io_na", "vth_n_mv"]
lim3 = A.static_pat_limits(tr, 3.0, EXC_COLS)
k3 = 3.0
st_flag, dy_flag = A.static_pat_score(tr, lim3) >= k3, A.pat_score(tr, EXC_COLS) >= k3
lots_tr = tr["lot"].to_numpy()
pat_lot = pd.DataFrame({"static PAT": [st_flag[lots_tr == l].mean() for l in C.SPLIT["train"]],
                        "dynamic PAT": [dy_flag[lots_tr == l].mean() for l in C.SPLIT["train"]],
                        "FT fail rate": [tr.loc[lots_tr == l, C.TARGET].mean() for l in C.SPLIT["train"]]}, index=C.SPLIT["train"])
fig, axes = plt.subplots(1, 2, figsize=(12, 3.2))
axes[0].bar(fp.index, np.log10(fp.values), color=["#D55E00" if l == C.EXCURSION_LOT else "#0072B2" for l in fp.index])
axes[0].set(ylabel="log10 fingerprint T2", title="lot fingerprint vs the other train lots")
pat_lot[["static PAT", "dynamic PAT"]].mul(100).plot.bar(ax=axes[1], color=["#D55E00", "#0072B2"])
axes[1].set(ylabel="% dies flagged", title=f"PAT at k = {k3:.0f} on leakage + vth_n")
plt.tight_layout(); plt.show()
display(pat_lot.round(4).T)
check("the lot fingerprint flags L06", fp.idxmax(), C.EXCURSION_LOT)
check("L06 stands out by more than 10x the next lot", bool(fp.iloc[0] > 10 * fp.iloc[1]), True)
check("static PAT flags L06 far more than dynamic PAT", bool(pat_lot.loc["L06", "static PAT"] > 3 * pat_lot.loc["L06", "dynamic PAT"]), True)
"""), code(r"""
d = tr.copy()
d["z_io"] = A.robust_z_by_lot(tr, ["ileak_io_na"], by="wafer")[:, 0]
d["z_io_nb"] = C.neighbour_features(d, ["z_io"], log_cols=[])["z_io_nb"]
in_cluster = pd.Series(False, index=d.index)
for w, g in d.groupby("wafer"):
    flag = g[g["z_io_nb"] >= g["z_io_nb"].quantile(0.90)]
    lab = DBSCAN(eps=1.5, min_samples=5).fit_predict(flag[["x", "y"]])
    in_cluster.loc[flag.index[lab >= 0]] = True
d["cluster"] = in_cluster
lift = d.loc[d["cluster"], C.TARGET].mean() / d[C.TARGET].mean()
print(f"train dies in a spatial leakage cluster: {d['cluster'].mean():.1%}; their FT fail rate "
      f"{d.loc[d['cluster'], C.TARGET].mean():.2%} vs {d[C.TARGET].mean():.2%} overall (lift {lift:.2f})")
wl6 = d[d["lot"] == C.EXCURSION_LOT].groupby("wafer")["cluster"].sum()
w_show = wl6.idxmax()
g = d[d["wafer"] == w_show]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, (col, title, cmap) in zip(axes, [("z_io", "robust z of ileak_io (one die)", "magma"), ("z_io_nb", "mean of 8 neighbours", "magma"),
                                         ("cluster", "DBSCAN cluster dies (x = FT fail)", "Blues")]):
    G = np.full((21, 21), np.nan); G[g["y"] + 10, g["x"] + 10] = g[col].astype(float)
    ax.imshow(G, origin="lower", cmap=cmap); ax.set(title=f"{w_show}: {title}", xticks=[], yticks=[])
f = g[g[C.TARGET] == 1]; axes[2].plot(f["x"] + 10, f["y"] + 10, "x", color="#D55E00")
plt.tight_layout(); plt.show()
check("dies inside spatial clusters fail more often than average", bool(lift > 1.2), True)
"""), md(r"""
**Reading the result.** The excursion is a *lot-level* event: the fingerprint finds it at once without any label, and only static limits flag its dies; dynamic PAT, the industry default, adapts to the shifted lot and stays quiet. The spatial clusters raise the fail rate only moderately here (the blobs are subtle by design), but they show the GDBN-style idea: judge a die by its neighbourhood, not alone.
""")]
LESSON += [md(r"""
## Part 11. When is label-free screening the right tool?
"""), code(r"""
reg = C.load_results()
cmp = reg[reg["module_id"] != MODULE][["module_id", "model_name", "ap", "cost", "dppm"]].copy()
mine = pd.DataFrame(RES).T[["ap", "cost", "dppm"]].astype(float).reset_index(names="model_name"); mine["module_id"] = MODULE
cmp = pd.concat([cmp, mine[["module_id", "model_name", "ap", "cost", "dppm"]]]).sort_values("ap", ascending=False)
display(cmp.round(4).reset_index(drop=True))
ASSETS = os.path.join(os.getcwd(), "assets")
os.makedirs(ASSETS, exist_ok=True)
with open(os.path.join(ASSETS, "m50_page.json"), "w", encoding="utf-8") as fh:
    json.dump({"ae_loss": hist.history["loss"], "ae_val_loss": hist.history["val_loss"], "q_pca": Q_PCA,
               "cv_table": {k: [float(v) for v in cv_tab.loc[k].iloc[:5]] for k in cv_tab.index}, "best_variant": BEST_VAR,
               "val_scores": {k: [float(v) for v in PRED[k]] for k in PRED},
               "summary": {k: {c: float(RES[k][c]) for c in ["auc", "ap", "ap_lo", "ap_hi", "cost", "cost_lo", "cost_hi", "capture", "threshold"]} for k in RES},
               "label_free_t": {k: float(SCORES[k][1]) for k in SCORES},
               "matches": {"mahalanobis": err_maha, "iforest": err_iso, "lof": err_lof, "pca_spe": err_spe, "pca_t2": err_t2, "autoencoder": err_ae}}, fh)
print("page assets written to", os.path.join(ASSETS, "m50_page.json"))
check("the hybrid is the best m50 model", max(RES, key=lambda k: RES[k]["ap"]), "xgboost + anomaly scores")
"""), md(r"""
| Situation | Use label-free? | Why |
|---|---|---|
| New product, no FT history yet | **yes** | there are no labels to learn from; PAT and multivariate distances protect from day one |
| Reliability / latent defects (automotive) | **yes, as a complement** | the label that matters (field failure) is rare and years late; outliers on many parameters are the known risk population (AEC-Q001, IC Test 8.3) |
| Excursions, new failure modes, tool drift | **yes** | a supervised model only knows the fails it has seen; a lot fingerprint or static limits flag anything new |
| Plenty of FT labels, a stable process (this capstone) | **no, as the screen itself** | the supervised models of m47-m49 rank fails 3-5x better; the anomaly scores are better used as *features* (Part 9) |
| The fail mechanism is "ordinary-looking" (lot effects, small shifts) | no | an anomaly detector cannot find a die that is not anomalous (the escapes of 9.1) |
| Small lots or wafers as the PAT population | careful | median and MAD of a few hundred dies are noisy; pool by lot |
**Rules of thumb.** (1) Fit label-free models on a clean baseline, without nuisance columns. (2) Decide the threshold by a reject budget agreed in advance when labels are missing, by cost when they exist. (3) Use dynamic PAT for die outliers and a lot-level fingerprint (or static limits) for excursions; they answer different questions. (4) When labels exist, feed the anomaly scores to the supervised model rather than replacing it.
## The capstone rules (checked by the grader)
Fitted on train lots only (no labels for the label-free models), CV grouped by lot, threshold from the validation lots, `ft_idd_ma` never a feature, the test lots untouched, AP above the m46 bar and cost below no screen for the module's final model. Now open `assignment.ipynb`.
""")]
SETUP_ASSIGN = SETUP + DATA
TASKS = [
    (r"""**Task 1 (robust z from scratch).** Write `robust_z(x)` returning $(x - \tilde x)/(1.4826\,\text{MAD})$ for a 1-D array, ignoring NaN in the median and MAD (NaN in, NaN out).""",
     "def robust_z(x):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def robust_z(x):\n    x = np.asarray(x, float)\n    med = np.nanmedian(x)\n    mad = np.nanmedian(np.abs(x - med))\n    return (x - med) / (1.4826 * mad)",
     r"""_x = np.array([1.0, 2.0, 3.0, 4.0, 100.0, np.nan])
check_array("T1 toy", robust_z(_x), (_x - 3.0) / (1.4826 * 1.0), tol=1e-9)
_v = tr["vbg_mv"].to_numpy()
check_array("T1 vbg_mv", robust_z(_v), (_v - np.median(_v)) / stats.median_abs_deviation(_v, scale="normal"), tol=1e-3)"""),
    (r"""**Task 2 (dynamic PAT of one test).** Store `z_vthn` = the robust z of `vth_n_mv` computed **within each lot** of the validation frame `va` (use your `robust_z` per lot, keep the row order of `va`), and `n_pat` = the number of validation dies with $|z| \ge 6$ on that test.""",
     "z_vthn = None  # YOUR CODE HERE\nn_pat = None",
     "z_vthn = np.zeros(len(va))\nfor _l, _idx in va.groupby('lot').indices.items():\n    z_vthn[_idx] = robust_z(va['vth_n_mv'].to_numpy()[_idx])\nn_pat = int(np.sum(np.abs(z_vthn) >= 6))",
     r"""_ref = A.robust_z_by_lot(va, ["vth_n_mv"])[:, 0]
check_array("T2 z_vthn", z_vthn, _ref, tol=1e-9)
check("T2 n_pat", n_pat, int(np.sum(np.abs(_ref) >= 6)))"""),
    (r"""**Task 3 (Mahalanobis from scratch).** Write `maha2(X, mu, S)` returning the squared Mahalanobis distance of every row (use `np.linalg.solve` or Cholesky, not `inv`).""",
     "def maha2(X, mu, S):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def maha2(X, mu, S):\n    D = X - mu\n    return np.sum(D * np.linalg.solve(S, D.T).T, axis=1)",
     r"""_ec = EmpiricalCovariance().fit(Ztr)
check_array("T3 maha2 = sklearn", maha2(Zva[:500], _ec.location_, _ec.covariance_), _ec.mahalanobis(Zva[:500]), tol=1e-8)"""),
    (r"""**Task 4 (PCA SPE and T² from scratch).** Write `spe_t2(Zfit, Z, q)` returning `(spe, t2)`: centre with the mean of `Zfit`, loadings from the SVD of the centred `Zfit`, eigenvalues $s^2/(n-1)$.""",
     "def spe_t2(Zfit, Z, q):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def spe_t2(Zfit, Z, q):\n    mu = Zfit.mean(0)\n    _, s, Vt = np.linalg.svd(Zfit - mu, full_matrices=False)\n    lam = s ** 2 / (len(Zfit) - 1)\n    P = Vt[:q].T\n    T = (Z - mu) @ P\n    R = (Z - mu) - T @ P.T\n    return np.sum(R ** 2, 1), np.sum(T ** 2 / lam[:q], 1)",
     r"""_p = PCA(6).fit(Ztr); _T = _p.transform(Zva); _R = Zva - _p.inverse_transform(_T)
_spe, _t2 = spe_t2(Ztr, Zva, 6)
check_array("T4 spe", _spe, np.sum(_R ** 2, 1), tol=1e-8)
check_array("T4 t2", _t2, np.sum(_T ** 2 / _p.explained_variance_, 1), tol=1e-8)"""),
    (r"""**Task 5 (the isolation-forest normaliser).** Write `c_of_n(n)` for a scalar $n \ge 1$: $c(1)=0$, $c(2)=1$, else $2(\ln(n-1)+0.5772156649) - 2(n-1)/n$. Store `c256 = c_of_n(256)`.""",
     "def c_of_n(n):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nc256 = None",
     "def c_of_n(n):\n    if n <= 1:\n        return 0.0\n    if n == 2:\n        return 1.0\n    return 2 * (np.log(n - 1) + np.euler_gamma) - 2 * (n - 1) / n\n\n\nc256 = c_of_n(256)",
     r"""check("T5 c(1)", c_of_n(1), 0.0)
check("T5 c(2)", c_of_n(2), 1.0)
check("T5 c(256)", c256, float(A.c_factor([256])[0]), tol=1e-9)"""),
    (r"""**Task 6 (LOF from scratch).** Write `lof(X, k)` returning the local outlier factor of every row of `X` within `X` (Euclidean; reach-dist $\max\{d_k(b), d(a,b)\}$; a point is not its own neighbour).""",
     "def lof(X, k):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def lof(X, k):\n    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))\n    np.fill_diagonal(D, np.inf)\n    nn = np.argsort(D, axis=1, kind='stable')[:, :k]\n    kd = D[np.arange(len(X)), nn[:, -1]]\n    reach = np.maximum(D[np.arange(len(X))[:, None], nn], kd[nn])\n    lrd = 1 / reach.mean(1)\n    return lrd[nn].mean(1) / lrd",
     r"""_X = Ztr[:400]
check_array("T6 lof = sklearn", lof(_X, 15), -LocalOutlierFactor(n_neighbors=15).fit(_X).negative_outlier_factor_, tol=1e-6)"""),
    (r"""**Task 7 (a label-free screen, judged with labels).** Fit `IsolationForest(n_estimators=200, max_samples=256, random_state=1)` on `Ztr` (no labels!), store `s_iso = -iso.score_samples(Zva)`, then `t_iso = C.choose_threshold(yv, s_iso)` and `m_iso = C.score(yv, s_iso, t_iso)`.""",
     "iso = None  # YOUR CODE HERE\ns_iso = None\nt_iso = None\nm_iso = None",
     "iso = IsolationForest(n_estimators=200, max_samples=256, random_state=1).fit(Ztr)\ns_iso = -iso.score_samples(Zva)\nt_iso = C.choose_threshold(yv, s_iso)\nm_iso = C.score(yv, s_iso, t_iso)",
     r"""_s = -IsolationForest(n_estimators=200, max_samples=256, random_state=1).fit(Ztr).score_samples(Zva)
check_array("T7 s_iso", s_iso, _s, tol=1e-9)
check("T7 threshold from the validation lots", t_iso, C.choose_threshold(yv, _s), tol=1e-12)
check("T7 better than chance", bool(m_iso["auc"] > 0.6), True)
check("T7 cheaper than no screen", bool(m_iso["cost"] < COST_NO), True)"""),
    (r"""**Task 8 (lot bootstrap of AP).** Write `lot_boot_ap(y, s, lots, n_boot, seed)`: with `rng = np.random.default_rng(seed)`, repeat `n_boot` times: `pick = rng.choice(unique_lots, len(unique_lots))` (`unique_lots = np.unique(lots)`), take all rows of the picked lots (concatenated in pick order), and compute `average_precision_score`. Return the array of APs. Store `ci_iso = np.percentile(lot_boot_ap(yv, s_iso, va['lot'].to_numpy(), 200, 0), [5, 95])`.""",
     "def lot_boot_ap(y, s, lots, n_boot, seed):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nci_iso = None",
     "def lot_boot_ap(y, s, lots, n_boot, seed):\n    rng = np.random.default_rng(seed)\n    y, s, lots = np.asarray(y), np.asarray(s), np.asarray(lots)\n    u = np.unique(lots)\n    out = []\n    for _ in range(n_boot):\n        idx = np.concatenate([np.flatnonzero(lots == l) for l in rng.choice(u, len(u))])\n        out.append(average_precision_score(y[idx], s[idx]))\n    return np.array(out)\n\n\nci_iso = np.percentile(lot_boot_ap(yv, s_iso, va['lot'].to_numpy(), 200, 0), [5, 95])",
     r"""_rng = np.random.default_rng(0); _l = va["lot"].to_numpy(); _u = np.unique(_l); _aps = []
for _ in range(200):
    _i = np.concatenate([np.flatnonzero(_l == q) for q in _rng.choice(_u, len(_u))]); _aps.append(average_precision_score(yv[_i], s_iso[_i]))
check_array("T8 ci_iso", ci_iso, np.percentile(_aps, [5, 95]), tol=1e-9)
check("T8 the interval contains the point AP", bool(ci_iso[0] <= m_iso["ap"] <= ci_iso[1]), True)"""),
    (r"""**Task 9 (anomaly scores inside a lot-grouped CV).** Build `pipe = make_pipeline(A.AnomalyFeatures(C.FEATURES), xgb.XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=4, tree_method="hist", device=XGB_DEVICE, random_state=0, verbosity=0))`, `splits = C.lot_cv_splits(tr, 5)`, and `cv_ap = cross_val_score(pipe, tr[C.FEATURES], tr[C.TARGET], cv=splits, scoring="average_precision")`. The anomaly models are refitted inside every training fold.""",
     "pipe = None  # YOUR CODE HERE\nsplits = None\ncv_ap = None",
     "pipe = make_pipeline(A.AnomalyFeatures(C.FEATURES), xgb.XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=4, tree_method='hist', device=XGB_DEVICE, random_state=0, verbosity=0))\nsplits = C.lot_cv_splits(tr, 5)\ncv_ap = cross_val_score(pipe, tr[C.FEATURES], tr[C.TARGET], cv=splits, scoring='average_precision')",
     r"""C.assert_lot_grouped(splits, tr["lot"])
check("T9 5 lot folds", len(splits), 5)
check("T9 AnomalyFeatures is the first pipeline step", type(pipe[0]).__name__, "AnomalyFeatures")
check("T9 lot-CV AP far above the label-free screens", bool(np.mean(cv_ap) > 0.25), True)"""),
    (r"""**Task 10 (your own model: auto-graded).** Build any model that may use label-free anomaly scores. Store `my_features` (list of input columns), `fit_frame` (the frame you fitted on), `p_val` (one score per die of `va`, same order), `t_val = C.choose_threshold(yv, p_val)` and `metrics = C.score(yv, p_val, t_val)`. The grader checks: no test lot, no `ft_idd_ma`, threshold from the validation lots, AP above the best m46 baseline, cost below no screen.""",
     "my_features = None  # YOUR CODE HERE\nfit_frame = None\np_val = None\nt_val = None\nmetrics = None",
     "my_features = list(C.FEATURES)\nfit_frame = tr\n_m = make_pipeline(A.AnomalyFeatures(my_features), xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8, min_child_weight=5, tree_method='hist', device=XGB_DEVICE, random_state=0, verbosity=0)).fit(fit_frame[my_features], fit_frame[C.TARGET])\np_val = _m.predict_proba(va[my_features])[:, 1]\nt_val = C.choose_threshold(yv, p_val)\nmetrics = C.score(yv, p_val, t_val)",
     r"""C.assert_no_test_lots(fit_frame)
check("T10 the leak trap is not a feature", "ft_idd_ma" in my_features, False)
check("T10 one score per validation die", len(np.asarray(p_val)), len(va))
check("T10 threshold from the validation lots", t_val, C.choose_threshold(yv, p_val), tol=1e-12)
check("T10 AP above the best m46 baseline", bool(metrics["ap"] > AP_BAR), True)
check("T10 cost below no screen", bool(metrics["cost"] < COST_NO), True)"""),
    (r"""**Task 11 (the excursion lot without labels).** Using only WS readings of the train lots: store `lot_medians` = DataFrame of the per-lot median of every WS test (index = lot; use log10 for `C.LOG_FEATURES`), then `exc_score` = Series (index = lot) with, for each lot, the sum over tests of $\big((m_{lot} - \operatorname{median}_{other})/(1.4826\,\text{MAD}_{other})\big)^2$ computed against the **other** 9 lots. Store `exc_lot = exc_score.idxmax()`.""",
     "lot_medians = None  # YOUR CODE HERE\nexc_score = None\nexc_lot = None",
     "_X = tr[C.WS_TESTS].copy()\nfor _c in C.LOG_FEATURES:\n    _X[_c] = np.log10(_X[_c])\nlot_medians = _X.groupby(tr['lot']).median()\n_o = {}\nfor _l in lot_medians.index:\n    _r = lot_medians.drop(index=_l)\n    _md = _r.median()\n    _s = 1.4826 * (_r - _md).abs().median()\n    _o[_l] = float((((lot_medians.loc[_l] - _md) / _s) ** 2).sum())\nexc_score = pd.Series(_o)\nexc_lot = exc_score.idxmax()",
     r"""_ref = A.lot_fingerprint_t2(tr)
check("T11 exc_lot", exc_lot, C.EXCURSION_LOT)
check("T11 exc_score of L06", float(exc_score["L06"]), float(_ref["L06"]), tol=1e-6)
check("T11 lot_medians shape", lot_medians.shape, (10, 19))"""),
    (r"""**Task 12 (interpretation).** Answer `True` / `False`:
- `dpat_sees_lot_shift`: does dynamic (per-lot) PAT flag a lot whose every die is shifted by 1 sd?
- `labels_needed_to_fit`: does an isolation forest need the FT label to be fitted?
- `nuisance_in_anomaly`: should the chuck temperature be an input of the label-free screens?
- `scores_as_features`: on this capstone, is the anomaly score more useful as a feature of a supervised model than as the screen itself?
- `new_product_case`: is a label-free screen the right first tool for a new product without FT history?""",
     "dpat_sees_lot_shift = None  # YOUR CODE HERE\nlabels_needed_to_fit = None\nnuisance_in_anomaly = None\nscores_as_features = None\nnew_product_case = None",
     "dpat_sees_lot_shift = False\nlabels_needed_to_fit = False\nnuisance_in_anomaly = False\nscores_as_features = True\nnew_product_case = True",
     r"""check("T12 dpat_sees_lot_shift", dpat_sees_lot_shift, False)
check("T12 labels_needed_to_fit", labels_needed_to_fit, False)
check("T12 nuisance_in_anomaly", nuisance_in_anomaly, False)
check("T12 scores_as_features", scores_as_features, True)
check("T12 new_product_case", new_product_case, True)"""),
]
def build(kind: str):
    head = (f"# m50 Capstone: the unsupervised / anomaly view ({kind})\n\n"
            "Data: the shared capstone problem of `dslearn/capstone.py`: `C.get_train()` (lots L01-L10) and `C.get_val()` "
            "(lots L11-L13); label-free helpers in `dslearn/anomaly_m50.py` (`A`). The test lots stay untouched. "
            "Write your code in the cells marked `# YOUR CODE HERE`, then run the check cell below it. Run the tasks in order.")
    cells = [md(head), code(SETUP_ASSIGN)]
    for text, blank, answer, chk in TASKS:
        cells += [md(text), code(answer if kind == "solution" else blank), code(chk)]
    cells.append(code("from dslearn.grader import summary\nsummary()"))
    return new_notebook(cells=cells, metadata=KERNEL)
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    nbformat.write(new_notebook(cells=LESSON, metadata=KERNEL), OUT / "lesson.ipynb")
    nbformat.write(build("assignment"), OUT / "assignment.ipynb")
    nbformat.write(build("solution"), OUT / "solution.ipynb")
    print("wrote", sorted(p.name for p in OUT.glob("*.ipynb")))
if __name__ == "__main__":
    main()
