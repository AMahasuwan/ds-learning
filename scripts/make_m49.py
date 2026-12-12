"""Generate the m49 capstone notebooks (SVM & kNN on the shared screening problem): lesson, assignment, solution.
Run: conda run -n ds_learning python scripts/make_m49.py
Idempotent: overwrites the three notebooks in modules/b7_capstones/m49_capstone_kernels_neighbours/.
Uses ONLY dslearn/capstone.py for data, split, CV, scoring and the registry (it is not edited here).
Running the lesson saves its models with save_result to modules/b7_capstones/results/.
"""
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
MOD = "m49_capstone_kernels_neighbours"
OUT = Path(__file__).resolve().parent.parent / "modules" / "b7_capstones" / MOD
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}
def md(text: str):
    return new_markdown_cell(text.strip("\n"))
def code(text: str):
    return new_code_cell(text.strip("\n"))
SETUP = r"""
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.kernel_approximation import Nystroem, RBFSampler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.calibration import CalibratedClassifierCV, _sigmoid_calibration
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from dslearn import capstone as C
from dslearn.grader import check, check_array, check_function, set_module
from dslearn.plotting import use_style
MOD = "m49_capstone_kernels_neighbours"
set_module(MOD)
use_style()
warnings.filterwarnings("ignore", message=".*groups parameter is ignored.*")
pd.set_option("display.precision", 4)
tr, va = C.get_train(), C.get_val()
C.assert_no_test_lots(tr)
C.assert_no_test_lots(va)
y, g = tr[C.TARGET].to_numpy(), tr["lot"].to_numpy()
yv = va[C.TARGET].to_numpy()
splits = C.lot_cv_splits(tr, 5)
C.assert_lot_grouped(splits, g)
_reg = C.load_results()
_m46 = _reg[_reg["module_id"] == "m46_capstone_problem_data"] if len(_reg) else _reg
BAR = float(_m46["ap"].max()) if len(_m46) else 0.118
NO_SCREEN = C.COST_ESCAPE * int(yv.sum())
print(f"train {len(tr)} dies ({y.sum()} fails) | validation {len(va)} dies ({yv.sum()} fails)")
print(f"quality bar: validation AP > {BAR:.3f} (best m46 baseline), cost < {NO_SCREEN} (no screen)")
"""
LESSON = [md(r"""
# m49 Capstone: SVM & kNN on the shared screening problem (lesson)
**The capstone question (from m46):** using only the wafer-sort readings of a die, which dies should be inked out at WS so that fewer FT fails reach the customer, at a cost of $20\,n_{esc} + n_{ovk}$?
This capstone attacks it with the two **similarity-based** families of the course:
| Family | Earlier module | Idea | What it can see in this problem |
|---|---|---|---|
| kNN | m13 | a die is as risky as the dies that look most like it | any local shape of the fail region, if the distance is meaningful |
| SVM with the RBF kernel | m14 | a weighted vote of "support" dies, weighted by a Gaussian similarity | smooth curved boundaries, e.g. the ring in the $v_{th,n}$-$v_{th,p}$ plane |
| Platt calibration | m44 | a sigmoid that turns an SVM margin into a probability | gives a threshold that means something |
| Lot-grouped CV, threshold by cost | m41, m42 | honest tuning on new lots | the rules of the capstone |
| Wafer neighbours | m46 Part 3.2 | the mean of the 8 adjacent dies | the local blobs a single die hides |
| Part | Content |
|---|---|
| 1 | Recap: kernels and neighbours are both similarity models |
| 2 | Data preparation decisions: which columns a distance may see, and why scaling is not optional |
| 3 | The RBF kernel from scratch and its $O(n^2)$ cost; Nystroem and random Fourier features |
| 4 | The RBF SVM tuned with lot-grouped CV (every hyperparameter in plain words) |
| 5 | Platt calibration from scratch, checked against sklearn; the Nystroem model |
| 6 | kNN: distance metric and $k$ chosen by lot-grouped CV (with a from-scratch check) |
| 7 | The wafer-spatial neighbour view: neighbour features and neighbour smoothing of the score |
| 8 | Threshold on the validation lots, lot-bootstrap CIs, per-lot metrics, escape analysis, the registry |
**References used in this module**
- Practical Statistics for Data Scientists (Bruce, Bruce & Gedeck) › Chapter 6. Statistical Machine Learning › K-Nearest Neighbors / Choosing K › p.264 (small $K$ overfits the noise, large $K$ oversmooths; for noisy, low signal-to-noise data larger $K$ is better: our data is of that kind).
- Practical Statistics for Data Scientists › Chapter 6. Statistical Machine Learning › K-Nearest Neighbors / KNN as a Feature Engine › p.267 (standardise the predictors so that large-scale variables do not dominate the distance).
- Deep Learning (Goodfellow, Bengio & Courville) › Machine Learning Basics › Supervised Learning Algorithms › p.157 (the kernel trick; the Gaussian / RBF kernel as a template match, a dot product in an infinite-dimensional space).
- Deep Learning › Machine Learning Basics › Challenges Motivating Deep Learning › p.173 (kNN and local kernels are local template matchers: they need examples in every region of input space).
- Not in the course library: Platt, *Probabilistic outputs for support vector machines* (1999); Williams & Seeger, *Using the Nystroem method to speed up kernel machines* (NIPS 2001); Rahimi & Recht, *Random features for large-scale kernel machines* (NIPS 2007).
"""), code(SETUP)]
LESSON += [md(r"""
## Part 1. Recap: two similarity models
**kNN (m13).** The FT-fail score of a die $x$ is the fail share among its $k$ nearest train dies:
$$\hat p(x) = \frac1k\sum_{j\in N_k(x)} y_j .$$
No training at all: the "model" is the whole train table plus a distance.
**RBF SVM (m14).** The score is a weighted sum of Gaussian similarities to the support vectors $x_i$:
$$f(x) = \sum_{i\in SV} \alpha_i y_i\, k(x_i, x) + b,\qquad k(x, x') = \exp\!\big(-\gamma\,\lVert x - x'\rVert^2\big).$$
Both say "a die is risky when it is **close** to risky dies", so both depend entirely on the **distance**: which columns it uses, how they are scaled, and how many dies have to be compared. kNN averages a hard neighbourhood of fixed size $k$. The SVM uses a soft neighbourhood of width $1/\sqrt{\gamma}$ and keeps only the dies near the boundary (the support vectors). $f(x)$ is a margin, not a probability: Platt's sigmoid (m44) maps it to one.
**Why they suit this problem.** m46 showed that the fails sit on a **ring** in the $(v_{th,n}, v_{th,p})$ plane (both too-fast and too-slow silicon fail). No linear score can draw a ring; a Gaussian kernel draws it naturally. The leakage-AND-contact interaction is a corner of the space: neighbours find it if the distance does not drown it in noise columns.
## Part 2. Data preparation decisions
| Decision | Choice | Why |
|---|---|---|
| leak trap `ft_idd_ma` | dropped | measured at FT (m46 3.4) |
| pipeline | `C.make_preprocessor(features)` inside every fold | log of the leakages, median impute + missing flags, robust clip, **scaling** |
| scaling | always on | an unscaled distance is dominated by the column with the largest units (vref in mV vs leakage in decades): Practical Statistics, KNN as a Feature Engine, p.267 |
| outliers | `RobustClipper(k=5)` | one contact glitch at 40x the median would be the "nearest" to nothing and dominate $\lVert x-x'\rVert^2$ |
| which columns | chosen by lot-CV below | every extra column adds its noise to *every* distance |
The last row is the key decision for distance models. A tree ignores a useless column; a distance cannot. Each pure-noise standardised column adds on average $2$ to $\lVert x - x'\rVert^2$ between two random dies, so 11 noise columns blur the neighbourhoods. Four candidate sets, each scored with the same quick kNN ($k=200$) by lot-grouped CV on the train lots:
1. all 22 allowed features;
2. the 19 WS tests (no nuisance columns: chuck temperature, probe card and test time carry no physics, m46 Part 2);
3. the 16 WS tests with one member of each twin pair (a twin counts the same direction twice in the distance);
4. the 11 tests with a physical link to an FT fail mechanism (supply current, leakage, threshold voltages, speed, contacts, PSRR, bandgap, reference). This is the engineering choice a test engineer makes from the data dictionary, with the twins of vref and the oscillator removed.
"""), code(r"""
SIG = [c for c in C.WS_TESTS if "no FT signal" not in C.DATA_DICTIONARY[c][2] and c not in ("vref_trim_mv", "ring_osc_mhz")]
SETS = {"all 22 features": list(C.FEATURES),
        "19 WS tests": list(C.WS_TESTS),
        "16 WS tests, one per twin": [c for c in C.WS_TESTS if c not in ("vref_trim_mv", "ileak_io_na", "ring_osc_mhz")],
        "11 tests with an FT mechanism": SIG}
knn_pipe = lambda cols, k=200, metric="euclidean": make_pipeline(C.make_preprocessor(cols), KNeighborsClassifier(k, metric=metric))
t0 = time.time()
set_ap = pd.Series({name: cross_val_score(knn_pipe(cols), tr[cols], y, groups=g, cv=C.LotGroupKFold(5),
                                           scoring="average_precision", n_jobs=5).mean() for name, cols in SETS.items()})
display(set_ap.round(4).to_frame("lot-CV AP of kNN (k=200)"))
FEAT = SETS[set_ap.idxmax()]
print(f"chosen: {set_ap.idxmax()} -> {FEAT}  ({time.time() - t0:.0f} s)")
check("no leak-trap column in the features", bool(set(FEAT) & set(C.LEAK_COLUMNS)), False)
check("no nuisance column in the features", bool(set(FEAT) & set(C.NUISANCE)), False)
check("dropping noise columns helps a distance model", bool(set_ap[set_ap.idxmax()] > set_ap["all 22 features"] + 0.03), True)
"""), md(r"""
**Reading the result.** The distance models gain a lot from seeing only the columns that carry a fail mechanism: the same kNN scores much better on the 11-test set than on all 22 columns. The choice was made with lot-CV on the train lots only, so it is an honest tuning decision, not a peek at the validation lots. Boosted trees (m48) would hardly care; for kernels and neighbours, **feature selection is part of the model**.
""")]
LESSON += [md(r"""
## Part 3. The RBF kernel from scratch and its $O(n^2)$ cost
With $\lVert a-b\rVert^2 = \lVert a\rVert^2 + \lVert b\rVert^2 - 2\,a^\top b$, the whole kernel matrix is one matrix product:
$$K_{ij} = \exp\!\big(-\gamma\,(\lVert x_i\rVert^2 + \lVert x_j\rVert^2 - 2\,x_i^\top x_j)\big).$$
"""), code(r"""
def rbf_np(A, B, gamma):
    sq = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2.0 * A @ B.T
    return np.exp(-gamma * np.clip(sq, 0.0, None))
pre = C.make_preprocessor(FEAT).fit(tr[FEAT])
Z = pre.transform(tr[FEAT])
A = Z[:300]
err = np.abs(rbf_np(A, A, 0.03) - rbf_kernel(A, A, gamma=0.03)).max()
print(f"scaled input: {Z.shape[1]} columns (features + missing flags); max |K_numpy - K_sklearn| = {err:.2e}")
check("from-scratch RBF kernel matches sklearn", bool(err < 1e-12), True)
"""), md(r"""
**The cost.** An exact kernel SVM needs the similarity of (in the worst case) every pair of train dies. The kernel matrix has $n^2$ entries: for our $n = 19\,020$ train dies that is $3.6\times10^8$ numbers, **2.9 GB** in float64. The SMO solver of libsvm (inside `SVC`) avoids storing it by computing rows on demand and caching them (`cache_size`, in MB), but the training time still grows roughly between $n^2$ and $n^3$; prediction costs $O(n_{SV})$ kernel evaluations per die. Measure it:
"""), code(r"""
rng = np.random.default_rng(0)
ns, secs = [1000, 2000, 4000, 8000], []
for n in ns:
    idx = rng.choice(len(Z), n, replace=False)
    t0 = time.time()
    SVC(C=0.3, gamma=0.03, class_weight="balanced").fit(Z[idx], y[idx])
    secs.append(time.time() - t0)
slope = np.polyfit(np.log(ns), np.log(secs), 1)[0]
print(pd.DataFrame({"n": ns, "fit s": np.round(secs, 3), "kernel matrix GB": [n * n * 8 / 1e9 for n in ns]}).to_string(index=False))
print(f"time ~ n^{slope:.2f}; full train set: kernel matrix {len(Z) ** 2 * 8 / 1e9:.1f} GB; 1e6 dies: {1e12 * 8 / 1e9:.0f} GB")
check("exact SVM fit time grows faster than linearly", bool(slope > 1.2), True)
"""), md(r"""
Three ways out, all used in this module:
1. **Subsample** for tuning: keep every fail and a random 5000 good dies per fold (Part 4). The class weights correct for the changed balance; the grid is 9 fits per fold instead of 9 full fits.
2. **Nystroem** (Williams & Seeger): pick $m$ landmark dies, compute $K_{nm}$ and $K_{mm}$, and use the features $\Phi = K_{nm} K_{mm}^{-1/2}$, so that $\Phi\Phi^\top = K_{nm}K_{mm}^{-1}K_{mn} \approx K$. Cost $O(n m^2)$, memory $O(nm)$. A linear model on $\Phi$ is an approximate kernel machine.
3. **Random Fourier features** (`RBFSampler`, Rahimi & Recht): $\phi(x) = \sqrt{2/m}\cos(Wx + b)$ with $W \sim \mathcal N(0, 2\gamma I)$, because the RBF kernel is the Fourier transform of a Gaussian. Data-independent, so it needs more components than Nystroem for the same accuracy.
How good are the approximations? The relative error $\lVert K - \hat K\rVert_F / \lVert K\rVert_F$ on 1000 train dies:
"""), code(r"""
Zs = Z[rng.choice(len(Z), 1000, replace=False)]
Ks = rbf_kernel(Zs, gamma=0.03)
rows = []
for m in [25, 100, 400]:
    for name, mk in [("Nystroem", Nystroem), ("RBFSampler", RBFSampler)]:
        F = mk(gamma=0.03, n_components=m, random_state=0).fit(Zs).transform(Zs)
        rows.append({"method": name, "m": m, "relative error": np.linalg.norm(Ks - F @ F.T) / np.linalg.norm(Ks)})
approx = pd.DataFrame(rows).pivot(index="m", columns="method", values="relative error")
display(approx.round(4))
check("Nystroem error falls with more landmarks", bool(np.all(np.diff(approx["Nystroem"].to_numpy()) < 0)), True)
check("Nystroem beats random features at m=400", bool(approx.loc[400, "Nystroem"] < approx.loc[400, "RBFSampler"]), True)
"""), md(r"""
## Part 4. The RBF SVM, tuned with lot-grouped CV
`SVC(kernel="rbf")` hyperparameters in plain words:
| Parameter | Plain words | Grid | Recommended and why |
|---|---|---|---|
| `gamma` | how fast the similarity falls with distance: large = each die only "sees" very close dies (wiggly boundary), small = broad smooth boundary | 0.01, 0.03, 0.1 | about $1/(\text{n columns} \times \text{var})$ = 0.03-0.1 on scaled data; the CV decides |
| `C` | the price of a die on the wrong side of the margin: large = fit the train dies hard (overfit), small = wide soft margin | 0.1, 0.3, 1 | 0.3-1 for noisy labels: an FT fail is random given the WS readings (p_true < 1) |
| `class_weight` | multiplies `C` for each class by $n/(2 n_c)$ | "balanced" | with 1.5 % fails an unweighted SVM puts almost no die on the fail side; weighting fixes the margin, Platt fixes the probabilities afterwards |
| `kernel` | the similarity | "rbf" | smooth, local, one width parameter; the ring needs a non-linear kernel |
| `cache_size` | MB of kernel rows kept by the solver | default 200 | raise it for big $n$ if memory allows |
| `probability` | sklearn's internal 5-fold Platt | False | its internal folds are **random die folds**, not lots; we calibrate with lot folds ourselves (Part 5) |
The grid is scored by AP on each held-out lot fold; each fold's training part is subsampled to every fail plus 5000 good dies (the $O(n^2)$ answer of Part 3). The decision function is enough for AP (AP only needs the ranking).
"""), code(r"""
svm_pipe = lambda gam, Cc: make_pipeline(C.make_preprocessor(FEAT), SVC(C=Cc, gamma=gam, class_weight="balanced"))
def sub_idx(trn, k, n_good=5000):
    r = np.random.default_rng(k)
    return np.r_[trn[y[trn] == 1], r.choice(trn[y[trn] == 0], n_good, replace=False)]
t0, rows = time.time(), []
for gam in [0.01, 0.03, 0.1]:
    for Cc in [0.1, 0.3, 1.0]:
        fold_ap = []
        for k, (trn, te) in enumerate(splits):
            s = sub_idx(trn, k)
            m = svm_pipe(gam, Cc).fit(tr.iloc[s][FEAT], y[s])
            fold_ap.append(average_precision_score(y[te], m.decision_function(tr.iloc[te][FEAT])))
        rows.append({"gamma": gam, "C": Cc, "lot-CV AP": np.mean(fold_ap), "sd": np.std(fold_ap)})
svm_grid = pd.DataFrame(rows)
display(svm_grid.pivot(index="gamma", columns="C", values="lot-CV AP").round(4))
best = svm_grid.loc[svm_grid["lot-CV AP"].idxmax()]
G_BEST, C_BEST = float(best["gamma"]), float(best["C"])
print(f"best gamma={G_BEST}, C={C_BEST}: lot-CV AP {best['lot-CV AP']:.3f} +- {best['sd']:.3f} ({time.time() - t0:.0f} s)")
check("the tuned SVM beats the m46 bar in lot-CV", bool(best["lot-CV AP"] > BAR), True)
"""), md(r"""
**Reading the grid.** Too large a `gamma` (0.1) with a large `C` memorises single train dies; too small a `gamma` with a small `C` cannot bend enough to draw the ring. The best cell sits in the middle. AP varies a lot between lot folds (the fold with the excursion lot L06 is the easy one): look at the `sd`, not only the mean.
## Part 5. Platt calibration from scratch (m44), and the Nystroem model
The SVM margin $f$ is not a probability, and with `class_weight="balanced"` it is centred as if half the dies failed. Platt fits
$$p(y=1\mid f) = \frac{1}{1 + \exp(A f + B)}$$
by maximum likelihood on **out-of-fold** margins (a margin on a die the SVM was trained on is over-confident). Platt also smooths the 0/1 targets to $t_+ = \frac{N_+ + 1}{N_+ + 2}$, $t_- = \frac{1}{N_- + 2}$ (a prior that stops $A$ exploding on separable data). With $z = Af + B$ and $p = \sigma(-z)$ the negative log-likelihood $-\sum t\log p + (1-t)\log(1-p)$ has
$$\frac{\partial}{\partial A} = \sum (t_i - p_i) f_i,\qquad \frac{\partial}{\partial B} = \sum (t_i - p_i),\qquad H = \sum p_i(1-p_i)\begin{pmatrix} f_i^2 & f_i\\ f_i & 1\end{pmatrix},$$
so Newton's method converges in a few steps. The out-of-fold margins come from the same 5 lot folds, now with each fold's **full** training part.
"""), code(r"""
def platt_fit(f, yy, iters=100):
    f, yy = np.asarray(f, float), np.asarray(yy).astype(int)
    n1 = yy.sum(); n0 = len(yy) - n1
    t = np.where(yy == 1, (n1 + 1.0) / (n1 + 2.0), 1.0 / (n0 + 2.0))
    ab = np.array([0.0, np.log((n0 + 1.0) / (n1 + 1.0))])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(ab[0] * f + ab[1]))
        grad = np.array([np.sum((t - p) * f), np.sum(t - p)])
        w = p * (1 - p)
        H = np.array([[np.sum(w * f * f), np.sum(w * f)], [np.sum(w * f), np.sum(w)]]) + 1e-12 * np.eye(2)
        step = np.linalg.solve(H, grad)
        ab -= step
        if np.abs(step).max() < 1e-12:
            break
    return float(ab[0]), float(ab[1])
platt = lambda f, a, b: 1.0 / (1.0 + np.exp(a * np.asarray(f) + b))
best_svc = lambda: svm_pipe(G_BEST, C_BEST)
t0 = time.time()
oof = np.zeros(len(tr))
for trn, te in splits:
    oof[te] = best_svc().fit(tr.iloc[trn][FEAT], y[trn]).decision_function(tr.iloc[te][FEAT])
A_P, B_P = platt_fit(oof, y)
a_sk, b_sk = _sigmoid_calibration(oof, y)
svm = best_svc().fit(tr[FEAT], y)
d_val = svm.decision_function(va[FEAT])
p_svm = platt(d_val, A_P, B_P)
cal = CalibratedClassifierCV(best_svc(), method="sigmoid", cv=splits, ensemble=False).fit(tr[FEAT], y)
p_cal = cal.predict_proba(va[FEAT])[:, 1]
print(f"Platt from scratch A={A_P:.5f} B={B_P:.5f} | sklearn A={a_sk:.5f} B={b_sk:.5f} | {svm[-1].n_support_.sum()} support vectors ({time.time() - t0:.0f} s)")
print(f"max |p_scratch - p_CalibratedClassifierCV| on the validation lots = {np.abs(p_svm - p_cal).max():.2e}")
check_array("Platt (A, B) match sklearn", [A_P, B_P], [a_sk, b_sk], tol=1e-4)
check_array("calibrated SVM matches CalibratedClassifierCV(cv=lot folds)", p_svm, p_cal, tol=1e-5)
p_oof = platt(oof, A_P, B_P)
fold_ap = [average_precision_score(y[te], oof[te]) for _, te in splits]
display(pd.DataFrame({"held-out lots": [", ".join(sorted(set(g[te]))) for _, te in splits], "AP": fold_ap}).round(4))
"""), md(r"""
**Is it calibrated?** A reliability table on the validation lots (5 bins by predicted probability; with 75 fails a finer table is mostly noise) and the mean predicted rate vs the observed rate. The uncalibrated alternative, $\sigma(f)$ of the balanced SVM, is shown for contrast.
"""), code(r"""
def reliability(p, yy, bins=5):
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    return pd.DataFrame({"mean p": pd.Series(p).groupby(q).mean(), "observed": pd.Series(yy).groupby(q).mean(),
                         "n": pd.Series(yy).groupby(q).size()})
rel = reliability(p_svm, yv)
display(rel.round(4))
naive = 1 / (1 + np.exp(-d_val))
fig, ax = plt.subplots(figsize=(5, 4))
ax.plot(rel["mean p"], rel["observed"], "o-", label="SVM + Platt (lot folds)")
reln = reliability(naive, yv)
ax.plot(reln["mean p"], reln["observed"], "s--", label="sigmoid(margin), no calibration")
ax.plot([0, 1], [0, 1], "k:", lw=0.8)
ax.set(xscale="log", yscale="symlog", xlabel="predicted FT-fail probability", ylabel="observed fail rate", title="reliability, validation lots")
ax.legend(fontsize=8); plt.tight_layout(); plt.show()
print(f"mean predicted {p_svm.mean():.4f} vs observed {yv.mean():.4f} | uncalibrated mean {naive.mean():.3f}")
check("Platt brings the mean probability near the fail rate", bool(abs(p_svm.mean() - yv.mean()) < 0.01), True)
check("the raw balanced margin is far from a probability", bool(naive.mean() > 5 * yv.mean()), True)
"""), md(r"""
**The Nystroem model.** The scalable alternative: `Nystroem(gamma, n_components=m)` features, then a logistic regression (which is already reasonably calibrated, so no Platt step). Parameters:
| Parameter | Plain words | Value | Why |
|---|---|---|---|
| `n_components` $m$ | number of landmark dies | 300 | error falls like the spectrum of $K$; 300 landmarks keep $n\times m$ = 5.7 M numbers instead of $3.6\times10^8$ |
| `gamma` | kernel width, as in the SVM | CV: 0.03, 0.1 | the best SVM width is the natural start |
| logistic `C` | inverse L2 penalty on the $m$ weights | CV: 0.1, 1 | the landmark features are strongly correlated; some shrinkage stabilises them |
"""), code(r"""
nys_pipe = lambda gam, Cl: make_pipeline(C.make_preprocessor(FEAT), Nystroem(gamma=gam, n_components=300, random_state=0),
                                         LogisticRegression(C=Cl, max_iter=3000))
t0 = time.time()
nys_grid = pd.DataFrame([{"gamma": gam, "C": Cl, "lot-CV AP": cross_val_score(nys_pipe(gam, Cl), tr[FEAT], y, groups=g, cv=C.LotGroupKFold(5),
                                                                              scoring="average_precision", n_jobs=5).mean()}
                         for gam in [0.03, 0.1] for Cl in [0.1, 1.0]])
display(nys_grid.pivot(index="gamma", columns="C", values="lot-CV AP").round(4))
nb_ = nys_grid.loc[nys_grid["lot-CV AP"].idxmax()]
NYS = {"gamma": float(nb_["gamma"]), "C": float(nb_["C"]), "n_components": 300, "cv_ap": float(nb_["lot-CV AP"])}
nys = nys_pipe(NYS["gamma"], NYS["C"]).fit(tr[FEAT], y)
p_nys = nys.predict_proba(va[FEAT])[:, 1]
print(f"Nystroem best {NYS} ({time.time() - t0:.0f} s); validation AP {average_precision_score(yv, p_nys):.3f}")
check("Nystroem model has an honest lot-CV AP above the bar", bool(NYS["cv_ap"] > BAR), True)
"""), md(r"""
**Reading the result.** The approximation trades accuracy for scale: with 300 landmarks it ranks worse than the exact SVM (the ring and the leakage corner need fine detail where few fails live), but it fits the full train set in seconds and would scale to millions of dies. For a production screen with millions of dies per month, that trade is often worth it; here the exact SVM is affordable.
""")]
LESSON += [md(r"""
## Part 6. kNN: the distance metric and $k$ chosen by lot-grouped CV
`KNeighborsClassifier` hyperparameters in plain words:
| Parameter | Plain words | Grid | Recommended and why |
|---|---|---|---|
| `n_neighbors` $k$ | how many look-alike train dies vote | 25 ... 800 | with 1.5 % fails, $k=50$ holds less than one fail on average: the score is mostly 0. Low signal-to-noise data needs a large $k$ (Practical Statistics, Choosing K, p.264) |
| `metric` | the distance: `euclidean` $\sqrt{\sum d_j^2}$ or `manhattan` $\sum \lvert d_j\rvert$ | both | Euclidean lets one large deviation dominate, Manhattan adds all deviations evenly; the CV decides |
| `weights` | `uniform` (each neighbour one vote) or `distance` ($1/d$) | uniform | with rare fails, one very close fail would dominate a distance-weighted vote |
| `algorithm` | how neighbours are searched (kd-tree, ball tree, brute force) | auto | changes only the speed, never the result |
First a from-scratch check: the fail share among the $k$ nearest dies, by brute force in NumPy.
"""), code(r"""
def knn_proba(Ztr, ytr, Zq, k, metric="euclidean"):
    if metric == "euclidean":
        D = (Zq ** 2).sum(1)[:, None] + (Ztr ** 2).sum(1)[None, :] - 2 * Zq @ Ztr.T
    else:
        D = np.abs(Zq[:, None, :] - Ztr[None, :, :]).sum(2)
    nn = np.argsort(D, axis=1, kind="stable")[:, :k]
    return ytr[nn].mean(1)
Zq = pre.transform(va[FEAT].iloc[:200])
for met in ["euclidean", "manhattan"]:
    mine = knn_proba(Z[:3000], y[:3000], Zq, 50, met)
    lib = KNeighborsClassifier(50, metric=met).fit(Z[:3000], y[:3000]).predict_proba(Zq)[:, 1]
    check_array(f"from-scratch kNN = sklearn ({met})", mine, lib, tol=1e-12)
"""), md(r"""
**A fast CV for every $k$ at once.** The uniform kNN score for $k$ is the running mean of the labels of the sorted neighbours, so one `kneighbors` call with $k_{max}$ per fold gives the score for **every** $k \le k_{max}$: $\hat p_k = \frac1k \sum_{j\le k} y_{(j)}$.
"""), code(r"""
KS = [25, 50, 100, 200, 400, 800]
def knn_cv_all_k(cols, metric, kmax=max(KS)):
    out = np.zeros((len(splits), len(KS)))
    for f, (trn, te) in enumerate(splits):
        p_ = C.make_preprocessor(cols).fit(tr.iloc[trn][cols])
        nn = NearestNeighbors(n_neighbors=kmax, metric=metric).fit(p_.transform(tr.iloc[trn][cols]))
        _, ind = nn.kneighbors(p_.transform(tr.iloc[te][cols]))
        run = np.cumsum(y[trn][ind], axis=1) / np.arange(1, kmax + 1)
        out[f] = [average_precision_score(y[te], run[:, k - 1]) for k in KS]
    return out.mean(0)
t0 = time.time()
knn_grid = pd.DataFrame({met: knn_cv_all_k(FEAT, met) for met in ["euclidean", "manhattan"]}, index=pd.Index(KS, name="k"))
display(knn_grid.round(4))
K_BEST = int(knn_grid.stack().idxmax()[0]); MET_BEST = knn_grid.stack().idxmax()[1]
ref = cross_val_score(knn_pipe(FEAT, 200, "euclidean"), tr[FEAT], y, groups=g, cv=C.LotGroupKFold(5), scoring="average_precision").mean()
print(f"best k={K_BEST}, metric={MET_BEST}: lot-CV AP {knn_grid.loc[K_BEST, MET_BEST]:.3f} ({time.time() - t0:.0f} s)")
check("running-mean CV = cross_val_score of KNeighborsClassifier (k=200)", knn_grid.loc[200, "euclidean"], ref, tol=1e-9)
check("a large k wins on rare noisy fails", bool(K_BEST >= 100), True)
knn = knn_pipe(FEAT, K_BEST, MET_BEST).fit(tr[FEAT], y)
p_knn = knn.predict_proba(va[FEAT])[:, 1]
fig, ax = plt.subplots(figsize=(6, 3))
for met in knn_grid:
    ax.plot(KS, knn_grid[met], "o-", label=met)
ax.set(xscale="log", xlabel="k", ylabel="lot-CV AP", title="kNN: k and metric by lot-grouped CV"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
"""), md(r"""
**Reading the result.** AP rises with $k$ until the neighbourhood becomes so wide that it averages the ring away; Euclidean beats Manhattan here, because the fail regions are round (a ring, a Gaussian-like corner) and Euclidean balls match round regions. kNN stays well below the SVM: it gives each of the 11 columns equal say in the distance, while the SVM's margin learns which directions matter through its support vectors. kNN scores are fail shares $j/k$, so they are already probabilities of a sort, but coarse (only $k+1$ distinct values) and biased towards the train fail rate in sparse regions.
## Part 7. The wafer-spatial neighbour view
Two different "neighbours" must not be confused:
- **feature-space neighbours** (kNN above): dies that *measure* alike, from any wafer of the train lots;
- **wafer neighbours**: the up-to-8 dies *physically adjacent* on the same wafer. A local blob defect (a particle, a scratch) raises the fail risk of a whole patch, but shifts the leakage of one die only a little (m46 3.2).
Wafer neighbours may be used only through their **WS readings** (or the screen's own scores, computed from WS readings), never through their FT results: at WS time no FT result exists. Two ways:
1. **Neighbour features**: add `C.neighbour_features(df, cols)` (mean of the 8 adjacent dies) as extra columns. It is computed within each wafer, has no fitted parameters and uses no labels, so it can be built once per frame without leaking across folds.
2. **Neighbour smoothing of the score** (the GDBN "good die in a bad neighbourhood" idea): $q_i = (1-a)\,p_i + a\,\bar p_{N(i)}$. The weight $a$ is chosen on the **out-of-fold** train scores of Part 5 (every train die scored by an SVM that never saw its lot), never on the validation lots.
"""), code(r"""
NB = ["ileak_io_na", "ileak_vdd_na", "rcont_ohm"]
tr_nb = pd.concat([tr, C.neighbour_features(tr, NB)], axis=1)
va_nb = pd.concat([va, C.neighbour_features(va, NB)], axis=1)
FEAT_NB = FEAT + [c + "_nb" for c in NB]
cv_nb = cross_val_score(knn_pipe(FEAT_NB, K_BEST, MET_BEST), tr_nb[FEAT_NB], y, groups=g, cv=C.LotGroupKFold(5),
                        scoring="average_precision", n_jobs=5).mean()
print(f"kNN lot-CV AP: WS features {knn_grid.loc[K_BEST, MET_BEST]:.3f} | + wafer-neighbour means {cv_nb:.3f}")
knn_nb = knn_pipe(FEAT_NB, K_BEST, MET_BEST).fit(tr_nb[FEAT_NB], y)
p_knn_nb = knn_nb.predict_proba(va_nb[FEAT_NB])[:, 1]
def smooth(p, frame, a):
    f = frame[["wafer", "x", "y"]].copy()
    f["p"] = np.asarray(p, float)
    nb = C.neighbour_features(f, ["p"], log_cols=[])["p_nb"].to_numpy()
    nb = np.where(np.isnan(nb), f["p"].to_numpy(), nb)
    return (1 - a) * f["p"].to_numpy() + a * nb
A_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.6]
sm = pd.Series({a: average_precision_score(y, smooth(p_oof, tr, a)) for a in A_GRID}, name="out-of-fold train AP")
display(sm.round(4).to_frame())
A_BEST = float(sm.idxmax())
p_svm_sm = smooth(p_svm, va, A_BEST)
print(f"smoothing weight chosen on the out-of-fold train scores: a = {A_BEST}")
check("the smoothing weight was chosen from the grid on train scores", A_BEST in A_GRID, True)
check("neighbour features keep kNN above the bar", bool(cv_nb > BAR), True)
"""), code(r"""
blob_w = va.groupby("wafer")[C.TARGET].sum().idxmax()
wm = va["wafer"].to_numpy() == blob_w
def grid(v):
    G = np.full((21, 21), np.nan)
    G[va["y"].to_numpy()[wm] + 10, va["x"].to_numpy()[wm] + 10] = np.asarray(v)[wm]
    return G
fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
for ax, (v, title, cmap) in zip(axes, [(yv, f"FT fails on {blob_w}", "Reds"), (p_svm, "SVM + Platt p", "magma"),
                                       (smooth(p_svm, va, 0.4), "smoothed, a = 0.4", "magma"),
                                       (va_nb["ileak_io_na_nb"], "neighbour mean log10 ileak_io", "magma")]):
    im = ax.imshow(grid(v), origin="lower", cmap=cmap); ax.set(title=title, xticks=[], yticks=[]); plt.colorbar(im, ax=ax, shrink=0.8)
plt.tight_layout(); plt.show()
"""), md(r"""
**Reading the spatial view.** On this problem the wafer-neighbour signal is real but small: the blob raises the leakage of a die by 0.15 decade on a 0.3-decade noise, and the fail risk of the blob dies is spread over a few wafers. Adding the neighbour means to kNN, or smoothing the score, changes the AP only a little (the out-of-fold choice of $a$ shows whether it helps at all). That is an honest negative-ish result: the neighbour view is worth a column, not a model. It is still the right tool when blobs are strong (scratches, probe-mark damage), and m51 tries a graph network on the wafer grid.
""")]
LESSON += [md(r"""
## Part 8. Threshold on the validation lots, uncertainty, diagnostics and the registry
Each model's threshold is `C.choose_threshold(y_val, p_val)` (minimum $20\,n_{esc} + n_{ovk}$), then `C.score`. The validation lots hold only about 75 fails, so a single AP or cost is uncertain. A **cluster bootstrap** resamples whole lots (the unit the screen meets in production) with replacement and recomputes AP and cost at the chosen threshold. With 3 validation lots there are only 10 distinct lot resamples, so the lot interval is coarse; resampling the 18 validation **wafers** gives a finer (somewhat optimistic) interval. Both are reported.
"""), code(r"""
def cluster_boot(yy, p, t, clusters, B=500, seed=0):
    yy, p, clusters = np.asarray(yy), np.asarray(p, float), np.asarray(clusters)
    rng_ = np.random.default_rng(seed)
    keys = np.unique(clusters)
    idx = {k: np.flatnonzero(clusters == k) for k in keys}
    aps, costs = [], []
    for _ in range(B):
        pick = np.concatenate([idx[k] for k in rng_.choice(keys, len(keys), replace=True)])
        ys, ps = yy[pick], p[pick]
        if 0 < ys.sum() < len(ys):
            aps.append(average_precision_score(ys, ps))
            rej = ps >= t
            costs.append(C.COST_ESCAPE * np.sum(~rej & (ys == 1)) + C.COST_OVERKILL * np.sum(rej & (ys == 0)))
    return np.percentile(aps, [2.5, 97.5]).tolist(), np.percentile(costs, [2.5, 97.5]).tolist()
models = {"svm rbf platt": p_svm, "nystroem rbf logistic": p_nys, "knn": p_knn, "knn wafer neighbours": p_knn_nb}
if A_BEST > 0:
    models["svm rbf platt neighbour smoothing"] = p_svm_sm
res, ci = {}, {}
for name, p in models.items():
    t = C.choose_threshold(yv, p)
    res[name] = C.score(yv, p, t)
    lot_ci = cluster_boot(yv, p, t, va["lot"])
    waf_ci = cluster_boot(yv, p, t, va["wafer"])
    ci[name] = {"ap_ci_lot": lot_ci[0], "cost_ci_lot": lot_ci[1], "ap_ci_wafer": waf_ci[0], "cost_ci_wafer": waf_ci[1]}
tab = pd.DataFrame(res).T[["auc", "ap", "capture", "overkill", "escapes", "cost", "dppm", "reject_rate", "threshold"]]
tab["AP 95% CI (lots)"] = [f"{ci[n]['ap_ci_lot'][0]:.3f}-{ci[n]['ap_ci_lot'][1]:.3f}" for n in tab.index]
tab["AP 95% CI (wafers)"] = [f"{ci[n]['ap_ci_wafer'][0]:.3f}-{ci[n]['ap_ci_wafer'][1]:.3f}" for n in tab.index]
tab["cost 95% CI (wafers)"] = [f"{ci[n]['cost_ci_wafer'][0]:.0f}-{ci[n]['cost_ci_wafer'][1]:.0f}" for n in tab.index]
display(tab)
print(f"bar: AP > {BAR:.3f}, cost < {NO_SCREEN}")
for name in models:
    check(f"{name}: AP above the m46 bar", bool(res[name]["ap"] > BAR), True)
    check(f"{name}: cost below no screen", bool(res[name]["cost"] < NO_SCREEN), True)
check("the tuned RBF SVM is the best of the family on validation AP", tab["ap"].idxmax().startswith("svm"), True)
"""), md(r"""
**Per-lot metrics** at the chosen threshold of the SVM: a screen must work on every lot, not on average.
"""), code(r"""
T_SVM = res["svm rbf platt"]["threshold"]
per_lot = pd.DataFrame({lot: C.score(yv[m_], p_svm[m_], T_SVM) for lot in C.SPLIT["val"] for m_ in [va["lot"].to_numpy() == lot]}).T
display(per_lot[["n_fail", "auc", "ap", "capture", "overkill", "escapes", "cost", "dppm"]].round(4))
check("the SVM captures fails on every validation lot", bool((per_lot["capture"] > 0.3).all()), True)
"""), md(r"""
**Failure analysis of the escapes.** Which FT fails does the SVM ship? Compare the escapes with the captured fails: median standardised WS readings (z-scores against the good dies of the validation lots), position on the wafer and the neighbour leakage.
"""), code(r"""
rej = p_svm >= T_SVM
grp = np.where(yv == 0, "good", np.where(rej, "captured", "escape"))
Zv = va[FEAT].copy()
for c in C.LOG_FEATURES:
    Zv[c] = np.log10(Zv[c])
Zv = (Zv - Zv[grp == "good"].median()) / Zv[grp == "good"].std()
Zv["|ring| = vth_n^2 + vth_p^2"] = Zv["vth_n_mv"] ** 2 + Zv["vth_p_mv"] ** 2
Zv["radius r"] = np.sqrt(va["x"] ** 2 + va["y"] ** 2) / 10
Zv["nb log ileak_io"] = va_nb["ileak_io_na_nb"]
diag = Zv.groupby(grp).median().T[["good", "captured", "escape"]]
diag.loc["n dies"] = pd.Series(grp).value_counts()
display(diag.round(3))
print("escapes per validation lot:", pd.Series(va["lot"][(grp == "escape")]).value_counts().to_dict())
check("captured fails sit further out on the vth ring than escapes", bool(diag.loc["|ring| = vth_n^2 + vth_p^2", "captured"] > diag.loc["|ring| = vth_n^2 + vth_p^2", "escape"]), True)
"""), md(r"""
**Reading the escapes.** The captured fails are far out on the threshold-voltage ring and high on supply current and leakage: the mechanisms the WS tests measure. The escapes look almost like good dies on every WS test. They are the fails driven by the hidden lot and wafer effects and the random part of the FT outcome, which no WS-only screen can see. Pushing the threshold lower to catch them would cost about 20-50 overkilled dies per extra capture: the cost function says no. Improving on them needs new information (another WS test, a stronger neighbour signal), not a more flexible model.
### Save to the registry
"""), code(r"""
extra_common = {"features": FEAT, "cv": "LotGroupKFold(5) on train lots L01-L10", "threshold_from": "validation lots, choose_threshold"}
extras = {
    "svm rbf platt": {"gamma": G_BEST, "C": C_BEST, "class_weight": "balanced", "cv_ap": float(best["lot-CV AP"]),
                      "tuning": "subsample: all fails + 5000 goods per fold", "platt_A": A_P, "platt_B": B_P,
                      "platt_on": "out-of-fold lot-CV margins", "n_support": int(svm[-1].n_support_.sum())},
    "nystroem rbf logistic": NYS,
    "knn": {"k": K_BEST, "metric": MET_BEST, "weights": "uniform", "cv_ap": float(knn_grid.loc[K_BEST, MET_BEST])},
    "knn wafer neighbours": {"k": K_BEST, "metric": MET_BEST, "neighbour_cols": NB, "cv_ap": float(cv_nb), "features": FEAT_NB},
    "svm rbf platt neighbour smoothing": {"a": A_BEST, "a_chosen_on": "out-of-fold train scores", "gamma": G_BEST, "C": C_BEST},
}
paths = []
for name, p in models.items():
    assert res[name]["threshold"] == C.choose_threshold(yv, p)
    paths.append(C.save_result(MOD, name, res[name], p, extra={**extra_common, **extras[name], **ci[name]}))
print("saved:", [p_.name for p_ in paths])
reg = C.load_results()
mine = reg[reg["module_id"] == MOD]
display(reg[["module_id", "model_name", "ap", "cost", "dppm"]].sort_values("ap", ascending=False).round(4))
check("every model of this module is in the registry", sorted(mine["model_name"]), sorted(models))
check("test lots never touched by this module", "m49" in ((C.results_dir() / "test_access.log").read_text() if (C.results_dir() / "test_access.log").exists() else ""), False)
"""), md(r"""
## Summary and the rules
| Rule | How this lesson meets it |
|---|---|
| No test-lot use | only `get_train` / `get_val`; `assert_no_test_lots` in the setup |
| CV grouped by lot | `C.lot_cv_splits` + `assert_lot_grouped`; every grid, Platt and the smoothing weight use those folds |
| Threshold from the validation lots only | `choose_threshold(y_val, p_val)` asserted before every `save_result` |
| Leak trap dropped | `ft_idd_ma` not in `FEAT` (checked) |
| Quality bar | every saved model: AP above the best m46 baseline and cost below no screen (checked) |
**What to remember.** Kernels and neighbours are similarity models: their quality is decided by the distance (columns, scaling, clipping) before any hyperparameter. The exact RBF SVM is the strongest of the family here because a Gaussian kernel draws the threshold-voltage ring, but its cost grows like $n^2$: subsample to tune, Nystroem to scale. Its margin is not a probability: Platt on lot-grouped out-of-fold margins makes it one. kNN needs a large $k$ on rare noisy fails. The wafer-neighbour view adds a little, honestly measured. Now open `assignment.ipynb`.
""")]
SETUP_ASSIGN = SETUP + r"""
import os
import tempfile
"""
TASKS = [
    (r"""**Task 1 (the columns a distance may see).** Store `feats` = the WS tests (`C.WS_TESTS`, in that order) whose role in `C.DATA_DICTIONARY` does not contain `"no FT signal"`, without the twins `vref_trim_mv` and `ring_osc_mhz`.""",
     "feats = None  # YOUR CODE HERE",
     "feats = [c for c in C.WS_TESTS if 'no FT signal' not in C.DATA_DICTIONARY[c][2] and c not in ('vref_trim_mv', 'ring_osc_mhz')]",
     r"""check("T1 feats", feats, ['vref_ws_mv', 'ileak_vdd_na', 'ileak_io_na', 'idd_q_ma', 'idd_dyn_ma', 'vth_n_mv', 'vth_p_mv', 'fosc_mhz', 'rcont_ohm', 'psrr_db', 'vbg_mv'])
check("T1 no leak trap, no nuisance", bool(set(feats) & set(C.LEAK_COLUMNS + C.NUISANCE)), False)"""),
    (r"""**Task 2 (RBF kernel from scratch).** Write `rbf_np(A, B, gamma)` returning the matrix $K_{ij} = \exp(-\gamma\lVert a_i - b_j\rVert^2)$ with NumPy only (use $\lVert a\rVert^2 + \lVert b\rVert^2 - 2a^\top b$, clipped at 0).""",
     "def rbf_np(A, B, gamma):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def rbf_np(A, B, gamma):\n    sq = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2.0 * A @ B.T\n    return np.exp(-gamma * np.clip(sq, 0.0, None))",
     r"""_r = np.random.default_rng(1); _A, _B = _r.normal(size=(40, 6)), _r.normal(size=(25, 6))
check_array("T2 rbf_np = sklearn rbf_kernel", rbf_np(_A, _B, 0.2), rbf_kernel(_A, _B, gamma=0.2), tol=1e-10)
check_array("T2 diagonal is 1", np.diag(rbf_np(_A, _A, 0.5)), np.ones(40), tol=1e-10)"""),
    (r"""**Task 3 (the $O(n^2)$ cost).** Write `kernel_gb(n)` = memory in GB (1e9 bytes) of a full float64 kernel matrix for $n$ dies, and `nystroem_gb(n, m)` = memory of the $n\times m$ Nystroem feature matrix.""",
     "def kernel_gb(n):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\ndef nystroem_gb(n, m):\n    raise NotImplementedError",
     "def kernel_gb(n):\n    return n * n * 8 / 1e9\n\n\ndef nystroem_gb(n, m):\n    return n * m * 8 / 1e9",
     r"""check_function("T3 kernel_gb", kernel_gb, [(19020, 19020 ** 2 * 8 / 1e9), (100000, 80.0)])
check_function("T3 nystroem_gb", nystroem_gb, [((19020, 300), 19020 * 300 * 8 / 1e9), ((10 ** 6, 500), 4.0)])"""),
    (r"""**Task 4 (Platt from scratch).** Write `platt_fit(f, y)` returning `(A, B)` of $p = 1/(1+\exp(Af+B))$, fitted by maximum likelihood (e.g. Newton's method) on Platt's smoothed targets $t_+ = (N_++1)/(N_++2)$, $t_- = 1/(N_-+2)$.""",
     "def platt_fit(f, y):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def platt_fit(f, y, iters=100):\n    f, y = np.asarray(f, float), np.asarray(y).astype(int)\n    n1 = y.sum(); n0 = len(y) - n1\n    t = np.where(y == 1, (n1 + 1.0) / (n1 + 2.0), 1.0 / (n0 + 2.0))\n    ab = np.array([0.0, np.log((n0 + 1.0) / (n1 + 1.0))])\n    for _ in range(iters):\n        p = 1.0 / (1.0 + np.exp(ab[0] * f + ab[1]))\n        grad = np.array([np.sum((t - p) * f), np.sum(t - p)])\n        w = p * (1 - p)\n        H = np.array([[np.sum(w * f * f), np.sum(w * f)], [np.sum(w * f), np.sum(w)]]) + 1e-12 * np.eye(2)\n        step = np.linalg.solve(H, grad)\n        ab -= step\n        if np.abs(step).max() < 1e-12:\n            break\n    return float(ab[0]), float(ab[1])",
     r"""_r = np.random.default_rng(2); _y = (_r.random(3000) < 0.05).astype(int); _f = _r.normal(size=3000) + 1.5 * _y - 1
check_array("T4 (A, B) match sklearn's _sigmoid_calibration", list(platt_fit(_f, _y)), list(_sigmoid_calibration(_f, _y)), tol=1e-4)"""),
    (r"""**Task 5 (kNN from scratch).** Write `knn_proba(Ztr, ytr, Zq, k)`: for each query row, the share of fails among its `k` nearest rows of `Ztr` by Euclidean distance (brute force, NumPy only).""",
     "def knn_proba(Ztr, ytr, Zq, k):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def knn_proba(Ztr, ytr, Zq, k):\n    D = (Zq ** 2).sum(1)[:, None] + (Ztr ** 2).sum(1)[None, :] - 2 * Zq @ Ztr.T\n    nn = np.argsort(D, axis=1, kind='stable')[:, :k]\n    return np.asarray(ytr)[nn].mean(1)",
     r"""_r = np.random.default_rng(3); _Zt, _Zq = _r.normal(size=(800, 5)), _r.normal(size=(60, 5)); _yt = (_r.random(800) < 0.1).astype(int)
check_array("T5 knn_proba = KNeighborsClassifier", knn_proba(_Zt, _yt, _Zq, 25), KNeighborsClassifier(25).fit(_Zt, _yt).predict_proba(_Zq)[:, 1], tol=1e-12)"""),
    (r"""**Task 6 (k by lot-grouped CV).** For `k` in `[50, 400]`, store `cv_ap[k]` = mean `average_precision` of `make_pipeline(C.make_preprocessor(feats), KNeighborsClassifier(k))` with `cross_val_score(..., groups=tr["lot"], cv=C.LotGroupKFold(5))` on the train lots, and `best_k` = the better `k`.""",
     "cv_ap = {}  # YOUR CODE HERE\nbest_k = None",
     "cv_ap = {k: cross_val_score(make_pipeline(C.make_preprocessor(feats), KNeighborsClassifier(k)), tr[feats], y, groups=tr['lot'], cv=C.LotGroupKFold(5), scoring='average_precision', n_jobs=5).mean() for k in [50, 400]}\nbest_k = max(cv_ap, key=cv_ap.get)",
     r"""_ref = {k: cross_val_score(make_pipeline(C.make_preprocessor(feats), KNeighborsClassifier(k)), tr[feats], y, groups=tr["lot"], cv=C.LotGroupKFold(5), scoring="average_precision", n_jobs=5).mean() for k in [50, 400]}
check("T6 cv_ap[50]", cv_ap[50], _ref[50], tol=1e-9)
check("T6 cv_ap[400]", cv_ap[400], _ref[400], tol=1e-9)
check("T6 best_k", best_k, max(_ref, key=_ref.get))"""),
    (r"""**Task 7 (the calibrated RBF SVM).** Fit `cal = CalibratedClassifierCV(make_pipeline(C.make_preprocessor(feats), SVC(C=0.3, gamma=0.03, class_weight="balanced")), method="sigmoid", cv=C.lot_cv_splits(tr), ensemble=False)` on the train lots and store `p_val` = its FT-fail probability for every die of `va` (row order of `C.get_val()`). The `cv` argument makes Platt use out-of-fold margins from lot folds.""",
     "cal = None  # YOUR CODE HERE\np_val = None",
     "cal = CalibratedClassifierCV(make_pipeline(C.make_preprocessor(feats), SVC(C=0.3, gamma=0.03, class_weight='balanced')), method='sigmoid', cv=C.lot_cv_splits(tr), ensemble=False).fit(tr[feats], y)\np_val = cal.predict_proba(va[feats])[:, 1]",
     r"""check("T7 one probability per validation die", len(p_val), len(C.get_val()))
check("T7 lot-grouped calibration folds", all(not (set(g[a]) & set(g[b])) for a, b in C.lot_cv_splits(tr)), True)
check("T7 AP above the m46 bar", bool(average_precision_score(yv, p_val) > BAR), True)
check("T7 calibrated: mean p near the fail rate", bool(abs(np.mean(p_val) - yv.mean()) < 0.01), True)"""),
    (r"""**Task 8 (threshold on the validation lots).** Store `t_val = C.choose_threshold(yv, p_val)` and `metrics = C.score(yv, p_val, t_val)`.""",
     "t_val = None  # YOUR CODE HERE\nmetrics = None",
     "t_val = C.choose_threshold(yv, p_val)\nmetrics = C.score(yv, p_val, t_val)",
     r"""check("T8 threshold = choose_threshold on the validation lots", t_val, C.choose_threshold(yv, p_val), tol=1e-12)
check("T8 cost below no screen", bool(metrics["cost"] < NO_SCREEN), True)
check("T8 AP above the bar", bool(metrics["ap"] > BAR), True)"""),
    (r"""**Task 9 (lot-bootstrap CI).** Write `lot_boot_ci(yy, p, lots, B=200, seed=0)`: `rng = np.random.default_rng(seed)`; `keys = np.unique(lots)`; repeat `B` times: draw `rng.choice(keys, len(keys), replace=True)`, concatenate the rows of the drawn lots, compute the AP (skip a draw with no fail). Return `(lo, hi)` = the 2.5 and 97.5 percentiles (`np.percentile`). Store `ci = lot_boot_ci(yv, p_val, va["wafer"].to_numpy())` (wafer clusters: finer than 3 lots).""",
     "def lot_boot_ci(yy, p, lots, B=200, seed=0):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nci = None",
     "def lot_boot_ci(yy, p, lots, B=200, seed=0):\n    yy, p, lots = np.asarray(yy), np.asarray(p, float), np.asarray(lots)\n    rng = np.random.default_rng(seed)\n    keys = np.unique(lots)\n    out = []\n    for _ in range(B):\n        pick = np.concatenate([np.flatnonzero(lots == k) for k in rng.choice(keys, len(keys), replace=True)])\n        if yy[pick].sum() > 0:\n            out.append(average_precision_score(yy[pick], p[pick]))\n    lo, hi = np.percentile(out, [2.5, 97.5])\n    return float(lo), float(hi)\n\n\nci = lot_boot_ci(yv, p_val, va['wafer'].to_numpy())",
     r"""def _ref_ci(yy, p, lots, B=200, seed=0):
    yy, p, lots = np.asarray(yy), np.asarray(p, float), np.asarray(lots)
    r = np.random.default_rng(seed); keys = np.unique(lots); out = []
    for _ in range(B):
        pick = np.concatenate([np.flatnonzero(lots == k) for k in r.choice(keys, len(keys), replace=True)])
        if yy[pick].sum() > 0:
            out.append(average_precision_score(yy[pick], p[pick]))
    return list(np.percentile(out, [2.5, 97.5]))
check_array("T9 ci", list(ci), _ref_ci(yv, p_val, va["wafer"].to_numpy()), tol=1e-9)
check("T9 the point AP lies inside its CI", bool(ci[0] <= average_precision_score(yv, p_val) <= ci[1]), True)"""),
    (r"""**Task 10 (wafer-neighbour smoothing).** Write `smooth(p, frame, a)` = $(1-a)\,p_i + a\,\bar p_{N(i)}$, where $\bar p_{N(i)}$ is the mean score of the up-to-8 wafer neighbours from `C.neighbour_features(f, ["p"], log_cols=[])` on a frame `f` holding `wafer`, `x`, `y` and the column `p`; use $p_i$ itself where a die has no neighbour.""",
     "def smooth(p, frame, a):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def smooth(p, frame, a):\n    f = frame[['wafer', 'x', 'y']].copy()\n    f['p'] = np.asarray(p, float)\n    nb = C.neighbour_features(f, ['p'], log_cols=[])['p_nb'].to_numpy()\n    nb = np.where(np.isnan(nb), f['p'].to_numpy(), nb)\n    return (1 - a) * f['p'].to_numpy() + a * nb",
     r"""_f = va[["wafer", "x", "y"]].copy(); _f["p"] = p_val
_nb = C.neighbour_features(_f, ["p"], log_cols=[])["p_nb"].to_numpy(); _nb = np.where(np.isnan(_nb), p_val, _nb)
check_array("T10 smooth a=0.3", smooth(p_val, va, 0.3), 0.7 * p_val + 0.3 * _nb, tol=1e-12)
check_array("T10 smooth a=0 is the identity", smooth(p_val, va, 0.0), p_val, tol=1e-12)"""),
    (r"""**Task 11 (save to a scratch registry, then interpret).** Set `os.environ["DSLEARN_CAPSTONE_RESULTS"] = tempfile.mkdtemp()` (so the course registry is not touched), store `path = C.save_result(MOD, "assignment rbf svm", metrics, p_val, extra={"gamma": 0.03, "C": 0.3})`, then remove the variable again (`os.environ.pop(...)`). Then answer `True` / `False`:
- `margin_is_probability`: is the SVM decision function a calibrated probability?
- `exact_kernel_quadratic`: does the exact kernel matrix grow like $n^2$?
- `knn_needs_scaling`: must the columns be scaled before kNN?
- `choose_k_on_val`: should $k$ be chosen on the validation lots?
- `nb_ws_mean_is_leakage`: is the mean WS leakage of the 8 wafer neighbours target leakage?""",
     "path = None  # YOUR CODE HERE\nmargin_is_probability = None\nexact_kernel_quadratic = None\nknn_needs_scaling = None\nchoose_k_on_val = None\nnb_ws_mean_is_leakage = None",
     "os.environ['DSLEARN_CAPSTONE_RESULTS'] = tempfile.mkdtemp()\npath = C.save_result(MOD, 'assignment rbf svm', metrics, p_val, extra={'gamma': 0.03, 'C': 0.3})\nos.environ.pop('DSLEARN_CAPSTONE_RESULTS')\nmargin_is_probability = False\nexact_kernel_quadratic = True\nknn_needs_scaling = True\nchoose_k_on_val = False\nnb_ws_mean_is_leakage = False",
     r"""import json as _json
_rec = _json.loads(open(path, encoding="utf-8").read())
check("T11 saved outside the course registry", str(C.results_dir()) not in str(path), True)
check("T11 saved threshold = choose_threshold on val", _rec["metrics"]["threshold"], C.choose_threshold(yv, p_val), tol=1e-12)
check("T11 no test predictions", _rec["test_predictions"] is None, True)
check("T11 margin_is_probability", margin_is_probability, False)
check("T11 exact_kernel_quadratic", exact_kernel_quadratic, True)
check("T11 knn_needs_scaling", knn_needs_scaling, True)
check("T11 choose_k_on_val", choose_k_on_val, False)
check("T11 nb_ws_mean_is_leakage", nb_ws_mean_is_leakage, False)"""),
]
def build(kind: str):
    head = (f"# m49 Capstone: SVM & kNN ({kind})\n\n"
            "Data: the shared capstone problem of `dslearn/capstone.py`: `C.get_train()` (lots L01-L10) and `C.get_val()` "
            "(lots L11-L13). The test lots stay untouched. The grader checks the leakage rules (lot-grouped CV, threshold "
            "from the validation lots, no leak column) and the quality bar (validation AP above the best m46 baseline, "
            "cost below no screen). Write your code in the cells marked `# YOUR CODE HERE`, then run the check cell below it.")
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
