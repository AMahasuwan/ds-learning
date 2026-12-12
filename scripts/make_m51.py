"""Generate the m51 capstone notebooks (deep learning): lesson, assignment, solution.
Run: ~/miniforge3/envs/ds_learning/bin/python scripts/make_m51.py
Idempotent: overwrites the three notebooks in modules/b7_capstones/m51_capstone_deep_learning/.
The heavy GPU training runs ONCE in scripts/tune_m51.py (lot-CV grid) and scripts/train_m51.py (OOF scores, seed
ensemble, MC dropout, wafer-map CNNs); both write assets/ that the notebooks load, so each notebook runs in about
one minute. The lessons re-check the saved numbers live (NumPy forward pass vs Keras, MC dropout, one fold refit).
Uses only dslearn/capstone.py (shared problem) and dslearn/dl_m51.py (helpers of this module).
Running the lesson saves two models with save_result; the assignment and solution save to a temporary registry.
"""
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
OUT = Path(__file__).resolve().parent.parent / "modules" / "b7_capstones" / "m51_capstone_deep_learning"
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}
def md(text: str):
    return new_markdown_cell(text.strip("\n"))
def code(text: str):
    return new_code_cell(text.strip("\n"))
SETUP = r"""
import json
import os
import time
import warnings
from pathlib import Path
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import keras
from sklearn.metrics import average_precision_score, brier_score_loss
from dslearn import capstone as C
from dslearn import dl_m51 as D
from dslearn.grader import check, check_array, check_function, set_module
from dslearn.plotting import use_style
set_module("m51_capstone_deep_learning")
use_style()
warnings.filterwarnings("ignore")
pd.set_option("display.precision", 4)
tf.config.experimental.enable_tensor_float_32_execution(False)   # exact float32 matmuls for the NumPy checks
GPUS = tf.config.list_physical_devices("GPU")
print("TensorFlow", tf.__version__, "| GPUs:", GPUS)
assert GPUS, "no GPU visible: start the ds_learning kernel (or source scripts/env/activate_cuda.sh); no CPU fallback"
ASSETS = Path(C.REPO_ROOT) / "modules" / "b7_capstones" / "m51_capstone_deep_learning" / "assets"
A = np.load(ASSETS / "m51_assets.npz")
SUMMARY = json.loads((ASSETS / "m51_summary.json").read_text(encoding="utf-8"))
GRID = pd.DataFrame(json.loads((ASSETS / "m51_cv_grid.json").read_text(encoding="utf-8"))["grid"])
print("assets trained on", SUMMARY["device"], "with TF", SUMMARY["tf"], f"in {SUMMARY['seconds']} s")
tr, va = C.get_train(), C.get_val()                     # never C.get_test(): m52 only
C.assert_no_test_lots(tr); C.assert_no_test_lots(va)
F = D.NUM_FEATURES
y, yv = tr[C.TARGET].to_numpy(), va[C.TARGET].to_numpy()
card, card_v = D.card_index(tr), D.card_index(va)
splits = C.lot_cv_splits(tr, 5)
C.assert_lot_grouped(splits, tr["lot"])
_reg = C.load_results()
_base = _reg[(_reg["module_id"] == "m46_capstone_problem_data") & (_reg["model_name"] != "no screen")] if len(_reg) else _reg
AP_BAR = float(_base["ap"].max()) if len(_base) else 0.118     # best m46 baseline (validation AP)
COST_BAR = C.COST_ESCAPE * int(yv.sum())                        # no screen
print(f"train {len(tr)} dies ({y.sum()} fails) | validation {len(va)} dies ({yv.sum()} fails)")
print(f"pass bar: validation AP > {AP_BAR:.3f} and cost < {COST_BAR}")
"""
LESSON = [md(r"""
# m51 Capstone: deep learning (lesson)
**The capstone question (m46):** using only the wafer-sort (WS) readings of a die, which dies should be rejected at WS so that the cost $20\,n_{esc} + n_{ovk}$ on new lots is as low as possible?
This module solves the shared problem of `dslearn/capstone.py` with the deep-learning family:
1. a **tabular MLP** (m31, m40) with an **embedding** for the probe card, batch normalisation and dropout (m32);
2. **class weights** with the **prior correction** that turns the weighted score back into a probability (m42);
3. **early stopping** whose epoch count is chosen on **lot-grouped folds** of the train lots (m41), then a refit;
4. a **seed ensemble** and **MC dropout** for the uncertainty of each die (m44);
5. a small **wafer-map CNN** (m33) that looks at the 3x3 and 5x5 neighbourhood of each die, the image version of the GNN neighbour messages of m39.
It ends with the cost threshold on the validation lots, a lot-bootstrap interval, diagnostics and the comparison with the m48 XGBoost models in the registry.
**Runtime design.** One Keras fit costs about 10 s on this GPU (graph build + XLA compile), so the 35-fit CV grid and the 16 final fits ran once in `scripts/tune_m51.py` and `scripts/train_m51.py` and wrote `assets/`. This lesson loads them and re-checks the key numbers live.
Citations: Goodfellow, Bengio, Courville, *Deep Learning* › Regularization for Deep Learning › Dropout › p.274; › Bagging and Other Ensemble Methods › p.274; › Early Stopping › p.264 (algorithm 7.2: find the epoch count on a split, then retrain on all data); › Optimization for Training Deep Models › Optimization Strategies and Meta-Algorithms (batch normalisation) › p.335.
""")]
LESSON += [md(r"""
## Part 1. Recap: why a neural network here, and what it must beat
| Earlier module | What it gave | Used here as |
|---|---|---|
| m31 MLP & backprop | $h = \mathrm{ReLU}(Wx)$ layers trained by gradient descent | the hidden blocks |
| m32 training techniques | batch normalisation, dropout, early stopping, Adam | every block, the training loop |
| m40 tabular DL | embeddings for categorical columns, the MLP vs boosting question | the probe-card embedding |
| m42 imbalance | class weights and the prior correction $p' = p/(p + r(1-p))$ | the loss and the probabilities |
| m44 uncertainty | deep ensembles, MC dropout | 5 seeds, $T=30$ passes |
| m33 CNN, m39 GNN | weights shared over neighbours | the wafer-map CNN |
| m48 trees & boosting | XGBoost, the strongest tree model | the comparison |
**Expectation.** On tabular data with about 30 000 rows boosting is usually the one to beat (m40). The FT-fail mechanism (m46) is mostly smooth (a linear part and a ring in $v_{th,n}, v_{th,p}$) plus an AND interaction, which an MLP can draw with a few ReLUs. The local wafer blob is visible only in the *neighbours* of a die, and a CNN on the wafer image can see that.
"""), md(r"""
## Part 2. Data preparation decisions (and why)
| Decision | What we do | Why |
|---|---|---|
| Leak trap `ft_idd_ma` | not in `D.NUM_FEATURES` | measured at FT: partly the outcome (m46 3.4) |
| Inputs | the 19 WS tests through `C.make_preprocessor` (log of the leakages, median impute + missing flags, clip at 5 robust sd, standardise) | a network needs scaled inputs: gradients and the L2 penalty treat every input alike only if they are on one scale; clipping stops a contact glitch from saturating a ReLU |
| Fitted inside each fold | the preprocessor is refitted on the training part of every lot fold | the scaling of a held-out lot must not use that lot (m41) |
| `probe_card` | integer id 0..3 into an **Embedding(4, 2)** | a card is a category, not a number: card 4 is not "twice" card 2; an embedding learns a 2-d vector per card (m40) |
| `chuck_temp_c`, `test_time_ms` | left out | constant per lot = a lot fingerprint; under lot-grouped CV it cannot generalise, and a network would happily memorise it |
| Class imbalance | class weight $r = w_1/w_0$ in the loss, then prior correction | with 1.5 % fails the unweighted network sees almost only good dies per batch; weighting speeds up learning the fails, the correction restores calibrated probabilities |
| Wafer image (CNN) | every wafer as a 21 x 21 image, one channel per scaled input + a "die exists" mask | positions outside the round wafer get weight 0 in the loss, so the edge is learned, not padded |
"""), code(r"""
pre_all = C.make_preprocessor(F).fit(tr[F])
Xt, Xv = pre_all.transform(tr[F]).astype("float32"), pre_all.transform(va[F]).astype("float32")
print("inputs:", len(F), "WS tests ->", Xt.shape[1], "columns (with missing flags); card ids:", np.bincount(card))
check("leak trap not an input", bool(set(F) & set(C.LEAK_COLUMNS)), False)
check("nuisance lot fingerprints not inputs", bool({"chuck_temp_c", "test_time_ms"} & set(F)), False)
check("no NaN after the preprocessor", int(np.isnan(Xv).sum()), 0)
check("train columns standardised (mean ~ 0)", float(np.abs(Xt.mean(0)).max()) < 0.05, True)
""")]
LESSON += [md(r"""
## Part 3. The network, and its forward pass from scratch
For one die with scaled inputs $x \in \mathbb{R}^{22}$ and card id $c$:
$$e = E_{c,:} \in \mathbb{R}^2, \qquad u_0 = [x, e]$$
$$h_k = \mathrm{Dropout}\Big(\mathrm{ReLU}\big(\gamma_k \odot \tfrac{W_k^\top u_{k-1} - \mu_k}{\sqrt{\sigma_k^2 + \epsilon}} + \beta_k\big)\Big), \quad k = 1, 2$$
$$p = \sigma(w^\top h_2 + b)$$
The Dense layers have no bias: batch normalisation subtracts the mean anyway, and $\beta_k$ plays the bias role. At inference BN uses its moving averages $\mu_k, \sigma_k^2$ and dropout is off. The output bias starts at the logit of the weighted fail rate, so the first epoch does not waste time learning the base rate.
| Hyperparameter | Plain words | Value | Recommended and why |
|---|---|---|---|
| `widths` | neurons in the 2 hidden layers | 128, 64 | 64-128: grid in Part 5; the 64-32 net is equal within noise |
| `emb_dim` | length of the learned card vector | 2 | $\approx \min(50, n_{cat}/2)$ = 2 for 4 cards (m40) |
| `dropout` | share of hidden units switched off per step | 0.3 | 0.1-0.5 tried; 0.3 is the usual middle; also drives MC dropout |
| `l2` | weight-decay penalty | 1e-4 | small: dropout + early stopping already regularise |
| `lr` | Adam step size | 2e-3 | a little above the 1e-3 default: BN tolerates it, fewer epochs |
| `batch_size` | dies per gradient step | 512 | with 1.5 % fails a batch holds about 8 fails; smaller batches make BN statistics noisy |
| `epochs`, `patience` | max passes, and how long to wait for a better fold AP | 60, 8 | early stopping on the **PR-AUC** of the held-out lot (not the loss, see `D.fit_mlp`) |
Below: the saved seed-0 network, and a NumPy forward pass with its weights (TF32 off, so float32 matmuls are exact enough to compare).
"""), code(r"""
m0 = keras.saving.load_model(ASSETS / "m51_mlp_seed0.keras")
m0.summary(line_length=90)
with tf.device("/GPU:0"):
    p_keras = D.predict(m0, Xv, card_v)
p_numpy = D.mlp_numpy(m0, Xv, card_v)
dev = float(np.max(np.abs(p_numpy - p_keras)))
print(f"max |NumPy - Keras| over {len(Xv)} validation dies: {dev:.2e}  (training run: {SUMMARY['numpy_vs_keras_max_abs']:.2e})")
check("NumPy forward pass = Keras (dropout off, BN moving averages)", dev < 1e-4, True)
check_array("loaded model reproduces the saved seed-0 raw scores", p_keras, A["seeds_raw"][0], tol=1e-4)
emb = m0.get_layer("card_emb").get_weights()[0]
print("card embedding vectors (rows = card 1..4):\n", emb.round(3))
""")]
LESSON += [md(r"""
## Part 4. Class weights and the prior correction
With class weights $w_0 = 1, w_1 = r$ the network minimises a loss in which every fail counts $r$ times. The optimum of the weighted log-loss is not $P(\text{fail}\mid x)$ but the probability under a world with $r$ times more fails:
$$\frac{p_w}{1-p_w} = r\,\frac{p}{1-p} \quad\Longrightarrow\quad p = \frac{p_w}{p_w + r\,(1 - p_w)}$$
We use $r = \sqrt{n_0/n_1}$ ("sqrt"): fully balanced weights ($r = n_0/n_1 \approx 60$) make the gradient noisy, because about 8 fails per batch then dominate the loss; $r = 1$ learns the fails slowly. The ranking (AP) barely depends on $r$ (Part 5). The **correction** matters for anything that reads $p$ as a probability: calibration, DPPM, MC dropout spread.
"""), code(r"""
r = SUMMARY["r"]
print(f"n0/n1 = {(len(y) - y.sum()) / y.sum():.1f}, sqrt weight r = {r:.3f}")
check("r = sqrt(n0/n1)", r, float(np.sqrt((len(y) - y.sum()) / y.sum())), tol=1e-9)
p_w = A["seeds_raw"][0]
p_c = D.prior_correct(p_w, r)
check_array("prior correction = odds / r", p_c / (1 - p_c), p_w / (1 - p_w) / r, tol=1e-6)
check("ranking unchanged (AP identical)", average_precision_score(yv, p_c), average_precision_score(yv, p_w), tol=1e-12)
tab = pd.DataFrame({"mean score": [p_w.mean(), p_c.mean(), yv.mean()],
                    "Brier": [brier_score_loss(yv, p_w), brier_score_loss(yv, p_c), np.nan]},
                   index=["weighted p_w", "corrected p", "observed fail rate"])
display(tab)
check("correction brings the mean score near the fail rate", abs(p_c.mean() - yv.mean()) < abs(p_w.mean() - yv.mean()), True)
""")]
LESSON += [md(r"""
## Part 5. Tuning with lot-grouped CV and early stopping
`scripts/tune_m51.py` fitted 7 configurations x 5 lot folds of the train lots (35 fits). In every fold the preprocessor is fitted on the training lots, and early stopping watches the PR-AUC of the held-out lots, so each fold also returns its **best epoch**. Then, as in Goodfellow algorithm 7.2, the final models are refitted on all train lots for the **median best epoch** (13). The validation lots are never used for tuning.
"""), code(r"""
show = GRID[["name", "cv_ap", "cv_ap_sd", "best_epochs"]].sort_values("cv_ap", ascending=False)
display(show)
best = SUMMARY["best"]
fig, ax = plt.subplots(figsize=(8, 3))
ax.barh(GRID["name"], GRID["cv_ap"], xerr=GRID["cv_ap_sd"], color="#0072B2")
ax.axvline(best["cv_ap"], color="#D55E00", ls="--", lw=1, label="chosen")
ax.set(xlabel="lot-CV AP (mean +- sd over 5 lot folds)"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
spread = GRID["cv_ap"].max() - GRID["cv_ap"].min()
print(f"spread of the grid: {spread:.3f} AP, fold sd about {GRID['cv_ap_sd'].mean():.3f}: every row is within noise")
check("chosen row keeps the embedding and class weights", bool(best["use_card"] and best["weight"] != "none"), True)
check("chosen row within one fold sd of the best row", GRID["cv_ap"].max() - best["cv_ap"] <= best["cv_ap_sd"], True)
check("refit epochs = median fold best epoch", SUMMARY["epochs"], int(np.median(best["best_epochs"])))
""")
, md(r"""
**Reading the grid.** All seven rows lie within about 0.03 AP of each other, while one fold-to-fold sd is about 0.07: with 10 train lots and roughly 150 train fails the CV cannot tell them apart. The probe-card embedding adds nothing measurable (the generator has no card effect on FT; the network learns near-equal card vectors, Part 3), and the weighting mode barely changes the ranking. We keep the row with the embedding and sqrt weights because those are the techniques this module teaches, and it is within one sd of the top. Picking the top row would be over-fitting the CV.
**Live check: one fold refit.** Fold 0 again, refitted here on the GPU for the fixed epoch count (about 10 s):
"""), code(r"""
a, b = splits[0]
pre = C.make_preprocessor(F).fit(tr.iloc[a][F])          # inside the fold
Af, Bf = pre.transform(tr.iloc[a][F]).astype("float32"), pre.transform(tr.iloc[b][F]).astype("float32")
t0 = time.time()
kw = dict(dropout=best["dropout"], use_card=best["use_card"], widths=tuple(best["widths"]))
m_live, h_live = D.fit_mlp(Af, card[a], y[a], r, seed=0, epochs=SUMMARY["epochs"], **kw)
p_live = D.prior_correct(D.predict(m_live, Bf, card[b]), r)
ap_live = average_precision_score(y[b], p_live)
print(f"fold 0 lots {sorted(set(tr['lot'].iloc[b]))}: live AP {ap_live:.3f} (grid {best['fold_ap'][0]:.3f}, OOF {average_precision_score(y[b], A['oof'][b]):.3f})"
      f"  {time.time() - t0:.0f} s, trained on /GPU:0 ({GPUS[0].name})")
check("no train lot of fold 0 is in its held-out part", bool(set(tr['lot'].iloc[a]) & set(tr['lot'].iloc[b])), False)
check("live fold AP close to the saved OOF fold AP (GPU runs differ slightly)",
      abs(ap_live - average_precision_score(y[b], A["oof"][b])) < 0.12, True)
""")]
LESSON += [md(r"""
## Part 6. Seed ensemble and MC dropout (uncertainty)
**Seed ensemble.** Five networks differ only by their random start and batch order. Each lands in a different minimum; averaging the corrected probabilities removes part of that variance (Goodfellow › Bagging and Other Ensemble Methods › p.274: model averaging works because the members make partly independent errors).
**MC dropout.** Keep dropout ON at prediction time and run $T = 30$ passes (BN stays in inference mode). Every pass samples a sub-network, so dropout is a cheap approximate ensemble (Goodfellow › Dropout › p.274). The spread $s_i$ of die $i$'s 30 scores is its **model uncertainty**: high where the network has seen few similar dies.
$$\bar p_i = \tfrac{1}{T}\sum_t p_i^{(t)}, \qquad s_i = \sqrt{\tfrac{1}{T-1}\sum_t (p_i^{(t)} - \bar p_i)^2}$$
"""), code(r"""
seeds = A["seeds_pc"]
ap_seed = [average_precision_score(yv, s) for s in seeds]
p_ens = seeds.mean(0)
check_array("ensemble = mean of the 5 corrected seeds", p_ens, A["p_ens"], tol=1e-7)
ap_ens = average_precision_score(yv, p_ens)
print("validation AP per seed:", np.round(ap_seed, 3), f"-> ensemble {ap_ens:.3f}")
check("ensemble AP at least the mean seed AP", ap_ens >= np.mean(ap_seed), True)
t0 = time.time()
mc_live = D.prior_correct(D.mc_dropout(m0, Xv, card_v, T=30, seed=0), r)
s_live, s_saved = mc_live.std(0, ddof=1), A["mc"].std(0, ddof=1)
print(f"live MC dropout: {time.time() - t0:.1f} s; mean spread live {s_live.mean():.4f} vs saved {s_saved.mean():.4f}")
check("MC-dropout spread reproduced (same seed, tolerant)", abs(s_live.mean() / s_saved.mean() - 1) < 0.2, True)
pm = A["mc"].mean(0)
q = np.quantile(s_saved, 0.9)
hi = s_saved >= q
print(f"fail rate: top-10 % most uncertain dies {yv[hi].mean():.3f} vs the rest {yv[~hi].mean():.3f}")
check("uncertain dies fail more often", bool(yv[hi].mean() > yv[~hi].mean()), True)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].plot(range(1, 6), [average_precision_score(yv, seeds[:k].mean(0)) for k in range(1, 6)], "o-", color="#0072B2")
ax[0].set(xlabel="number of seeds averaged", ylabel="validation AP", title="seed ensemble")
ax[1].scatter(pm[yv == 0], s_saved[yv == 0], s=3, alpha=0.3, color="#999999", label="FT pass")
ax[1].scatter(pm[yv == 1], s_saved[yv == 1], s=12, color="#D55E00", label="FT fail")
ax[1].set(xscale="log", yscale="log", xlabel="MC mean p", ylabel="MC sd", title="uncertainty grows with risk"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
""")
, md(r"""
**Reading it.** The spread grows with the score: the network is least sure exactly where the decision is made. A practical use: send the high-$s_i$ dies near the threshold to an extra retest instead of inking or shipping them blindly. MC dropout measures only *model* uncertainty, not the true FT randomness, and it is narrower than the seed-to-seed spread (a single network's dropout sub-networks share one minimum).
""")]
LESSON += [md(r"""
## Part 7. Wafer-map CNN: let the network look at the neighbours
Each wafer becomes an image $X \in \mathbb{R}^{21 \times 21 \times c}$: one channel per scaled input plus a die mask. `D.build_cnn` has two branches:
* **per-die branch**: 1x1 convolutions = the same small MLP applied at every die;
* **neighbourhood branch**: two 3x3 convolutions, so a die sees its 8 and then its 24 neighbours: the same message passing as a 2-layer GNN on the grid graph (m39), with weights shared over the wafer (m33).
One sigmoid per position; the loss weight is mask x (1 or $r$), so positions off the wafer count zero. Training: 48 train-lot wafers (the 8 lots of folds 1-4), early stopping on the val-loss of the 12 fold-0 wafers, 3 seeds.
Two versions were trained:
* **plain CNN** on the raw inputs;
* **residual CNN**: channel 0 is the MLP's logit (out-of-fold on the train lots, the ensemble on validation), and the output logit = that channel + a convolutional correction initialised at zero. The network starts at the MLP and learns only what the neighbourhood adds (stacking).
"""), code(r"""
pre_c = C.make_preprocessor(F).fit(tr.iloc[splits[0][0]][F])
Xw, Yw, Mw, idx = D.wafer_tensors(va, pre_c.transform(va[F]).astype("float32"))
print("validation wafer tensor:", Xw.shape, "| dies per wafer:", int(Mw[0].sum()), "| fails in image = fails in rows:", int(Yw.sum()) == int(yv.sum()))
check("image pixels map back to the rows", bool(np.all(Yw[idx[0], idx[1], idx[2], 0] == yv)), True)
p_plain, p_res = A["cnn_plain"], A["cnn_residual"]
rows = []
for name, p in [("MLP seed ensemble", p_ens), ("plain wafer CNN", p_plain), ("MLP + CNN residual", p_res)]:
    rows.append({"model": name, "AP": average_precision_score(yv, p), "Brier": brier_score_loss(yv, p)})
display(pd.DataFrame(rows).set_index("model"))
print("early-stopping epochs:", SUMMARY["cnn_epochs"])
w = int(np.argmax(np.bincount(idx[0], weights=yv)))
fig, ax = plt.subplots(1, 4, figsize=(12, 3))
for k, (t, img) in enumerate([("FT fails", Yw[w, ..., 0]), ("MLP p", None), ("residual CNN p", None), ("CNN - MLP (logit)", None)]):
    G = np.full((21, 21), np.nan)
    sel = idx[0] == w
    v = {0: yv, 1: p_ens, 2: p_res, 3: np.log(p_res / (1 - p_res)) - np.log(p_ens / (1 - p_ens))}[k]
    G[idx[1][sel], idx[2][sel]] = v[sel]
    im = ax[k].imshow(G, cmap="coolwarm" if k == 3 else "viridis", origin="lower"); ax[k].set_title(t, fontsize=9)
    ax[k].set_xticks([]); ax[k].set_yticks([]); plt.colorbar(im, ax=ax[k], fraction=0.046)
plt.suptitle(f"validation wafer {va['wafer'].unique()[w]} (most fails)", fontsize=10); plt.tight_layout(); plt.show()
check("plain CNN fails the AP bar (a failure mode, not saved)", average_precision_score(yv, p_plain) < AP_BAR + 0.05, True)
""")
, md(r"""
**Failure mode: the plain CNN.** With only 48 training wafers (each one image) and about 150 fails, a convolutional network that must learn the per-die mechanism *and* the spatial part from scratch stops early (epoch 5-8) before it has learned the per-die ranking: AP far below the MLP. Data per parameter is the limit, not the idea. The **residual** version fixes this by starting from the MLP; it stops after 3 epochs, and the correction it learns is small and does not improve the validation AP here: the blob signal is weak (+0.15 decade on 0.3 decade noise) and the MLP-OOF channel is noisier on the train lots than the ensemble on validation, so the stacked model is slightly mis-calibrated. Neighbour *features* in a tree (m48) or the kNN wafer model (m49) are the cheaper way to use the same spatial information on this little data.
""")]
LESSON += [md(r"""
## Part 8. Threshold on the validation lots, uncertainty of the result, diagnostics
The threshold minimises $20\,n_{esc} + n_{ovk}$ on the validation lots (`C.choose_threshold`). With about 75 validation fails one AP or cost is noisy, so `D.lot_bootstrap_ci` resamples lots, then wafers inside lots (300 draws), at the fixed threshold.
"""), code(r"""
models = {}
for name, p in [("keras MLP seed ensemble", p_ens), ("keras MLP + wafer CNN residual", p_res)]:
    t = C.choose_threshold(yv, p)
    models[name] = (p, t, C.score(yv, p, t), D.lot_bootstrap_ci(yv, p, va["lot"], va["wafer"], t, n_boot=300, seed=0))
tab = pd.DataFrame({n: {**{k: s[k] for k in ["auc", "ap", "cost", "escapes", "overkill", "capture", "dppm", "threshold"]},
                        "AP 90% CI": f"{ci['ap_lo']:.3f}-{ci['ap_hi']:.3f}", "cost 90% CI": f"{ci['cost_lo']:.0f}-{ci['cost_hi']:.0f}"}
                    for n, (p, t, s, ci) in models.items()}).T
display(tab)
for n, (p, t, s, ci) in models.items():
    check(f"{n}: passes the AP bar", s["ap"] > AP_BAR, True)
    check(f"{n}: passes the cost bar", s["cost"] < COST_BAR, True)
    check(f"{n}: CI contains the point value", bool(ci["ap_lo"] <= s["ap"] <= ci["ap_hi"]), True)
""")
, code(r"""
p, t, s, ci = models["keras MLP seed ensemble"]
rel = D.reliability(yv, p, n_bins=8)
per_lot = pd.DataFrame([{**{"lot": l}, **{k: v for k, v in C.score(yv[m], p[m], t).items() if k in ["ap", "escapes", "overkill", "cost", "n_fail"]}}
                        for l in sorted(va["lot"].unique()) for m in [va["lot"].to_numpy() == l]]).set_index("lot")
display(per_lot)
esc = (yv == 1) & (p < t)
cap = (yv == 1) & (p >= t)
z = pd.DataFrame(Xv[:, :len(F)], columns=F)
diff = (z[cap].mean() - z[esc].mean()).abs().sort_values(ascending=False).head(6)
print("inputs that separate captured fails from escapes most (scaled units):", diff.round(2).to_dict())
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].plot(rel["p_mean"], rel["y_rate"], "o-", color="#0072B2"); lim = max(rel["p_mean"].max(), rel["y_rate"].max())
ax[0].plot([0, lim], [0, lim], "k--", lw=0.8); ax[0].set(xlabel="mean predicted p", ylabel="observed fail rate", title="reliability (8 quantile bins)")
ax[1].hist([p[esc], p[cap]], bins=20, label=[f"escapes ({esc.sum()})", f"captured ({cap.sum()})"], color=["#D55E00", "#0072B2"])
ax[1].axvline(t, color="k", ls="--"); ax[1].set(xscale="linear", xlabel="p", title="scores of the FT fails"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
check("per-lot escapes add up", int(per_lot["escapes"].sum()), int(s["escapes"]))
check("escapes have lower MC mean p than captured fails", bool(pm[esc].mean() < pm[cap].mean()), True)
""")
, md(r"""
**Reading the diagnostics.** The corrected probabilities follow the diagonal within the noise of 8 bins of about 9 fails each. The escapes are the fails whose readings look normal: on the strongest inputs they sit close to the good population, i.e. the same mechanism with weaker readings, or the hidden lot/wafer effect. Per lot the cost moves by a factor of about 2, which is why the bootstrap interval is wide.
""")]
LESSON += [md(r"""
## Part 9. Compare with XGBoost (m48) and save to the registry
"""), code(r"""
paths = []
for n, (p, t, s, ci) in models.items():
    paths.append(C.save_result("m51_capstone_deep_learning", n, s, p, extra={
        "features": F + ["probe_card (embedding)"], "hyperparameters": {**{k: best[k] for k in ["weight", "dropout", "use_card", "widths"]},
        "r": r, "epochs": SUMMARY["epochs"], "n_seeds": SUMMARY["n_seeds"], "T_mc": SUMMARY["T_mc"], "lr": 2e-3, "l2": 1e-4,
        "batch_size": 512, "device": SUMMARY["device"]}, "cv_ap": best["cv_ap"],
        "ap_lot_ci": [ci["ap_lo"], ci["ap_hi"]], "cost_lot_ci": [ci["cost_lo"], ci["cost_hi"]]}))
print("saved:", [p.name for p in paths])
reg = C.load_results()
cmp = reg[(reg["module_id"] == "m51_capstone_deep_learning") | reg["model_name"].str.startswith("xgboost")]
display(cmp[["module_id", "model_name", "ap", "auc", "cost", "escapes", "overkill", "dppm"]].sort_values("cost").round(4))
mine = reg[reg["module_id"] == "m51_capstone_deep_learning"]
check("two m51 models in the registry", len(mine), 2)
check("every saved threshold is the validation cost optimum",
      all(abs(models[r_["model_name"]][1] - r_["threshold"]) < 1e-12 for _, r_ in mine.iterrows()), True)
xg = reg[(reg["module_id"] == "m48_capstone_trees_boosting") & (reg["model_name"] == "xgboost")]
if len(xg):
    print(f"MLP ensemble vs m48 xgboost: AP {models['keras MLP seed ensemble'][2]['ap']:.3f} vs {float(xg['ap'].iloc[0]):.3f}, "
          f"cost {models['keras MLP seed ensemble'][2]['cost']} vs {int(xg['cost'].iloc[0])}")
""")
, md(r"""
**Verdict.** The MLP seed ensemble ranks the validation fails a little better than XGBoost without neighbours, at about the same cost, but the 90 % lot-bootstrap intervals overlap widely: on three validation lots the two families are tied. The deep model costs more to tune (35 GPU fits vs seconds for boosting) and gives an uncertainty per die for free (MC dropout), which boosting does not. m52 compares all families on the untouched test lots once.
| Rule (checked by the grader) | How this module satisfies it |
|---|---|
| No test-lot use before m52 | only `C.get_train()` / `C.get_val()`, `C.assert_no_test_lots` |
| CV grouped by lot | `C.lot_cv_splits` + `C.assert_lot_grouped`; early stopping on held-out lots |
| Preprocessing inside CV | `C.make_preprocessor` refitted in every fold |
| Threshold from the validation lots | `C.choose_threshold(y_val, p_val)`, checked against the saved value |
| Quality bar | validation AP above the best m46 baseline and cost below no screen |
Now open `assignment.ipynb`.
""")]
SETUP_ASSIGN = SETUP + r"""
import tempfile
os.environ["DSLEARN_CAPSTONE_RESULTS"] = tempfile.mkdtemp(prefix="m51_assign_")   # your saves stay out of the course registry
m0 = keras.saving.load_model(ASSETS / "m51_mlp_seed0.keras")
r_saved = SUMMARY["r"]
"""
TASKS = [
    (r"""**Task 1 (inputs).** Store `features` = the list of the 19 WS tests (`C.WS_TESTS`) with neither the leak trap nor the nuisance columns.""",
     "features = None  # YOUR CODE HERE",
     "features = [c for c in C.WS_TESTS if c not in C.LEAK_COLUMNS + C.NUISANCE]",
     r"""check("T1 features = D.NUM_FEATURES", features, D.NUM_FEATURES)
check("T1 no leak trap", bool(set(features) & set(C.LEAK_COLUMNS)), False)"""),
    (r"""**Task 2 (lot folds).** Store `folds = C.lot_cv_splits(tr, 5)` and `overlap` = the number of lots that appear in both the training and the held-out part of any fold.""",
     "folds = None  # YOUR CODE HERE\noverlap = None",
     "folds = C.lot_cv_splits(tr, 5)\noverlap = sum(len(set(tr['lot'].iloc[a]) & set(tr['lot'].iloc[b])) for a, b in folds)",
     r"""check("T2 five folds", len(folds), 5)
check("T2 no lot overlap", overlap, 0)
check("T2 every train die held out once", int(sum(len(b) for _, b in folds)), len(tr))"""),
    (r"""**Task 3 (class weight).** Store `r` = $\sqrt{n_0/n_1}$ on the train lots (the "sqrt" class-weight ratio).""",
     "r = None  # YOUR CODE HERE",
     "r = float(np.sqrt((len(y) - y.sum()) / y.sum()))",
     r"""check("T3 r", r, D.weight_ratio(y, "sqrt"), tol=1e-9)
check("T3 r = saved training r", r, r_saved, tol=1e-9)"""),
    (r"""**Task 4 (prior correction).** Write `prior_correct(p, r)` that undoes a class weight $r$: $p' = p / (p + r(1-p))$.""",
     "def prior_correct(p, r):\n    pass  # YOUR CODE HERE",
     "def prior_correct(p, r):\n    p = np.asarray(p, float)\n    return p / (p + r * (1 - p))",
     r"""check_function("T4 prior_correct", prior_correct, [((0.5, 1.0), 0.5), ((0.5, 3.0), 0.25), ((0.9, 9.0), 0.5), ((0.2, 0.5), 1 / 3)])
check_array("T4 on the seed-0 scores", prior_correct(A["seeds_raw"][0], r_saved), A["seeds_pc"][0], tol=1e-6)"""),
    (r"""**Task 5 (preprocessing inside a fold).** For fold 0 (`a, b = folds[0]`) fit `pre = C.make_preprocessor(features)` on the training dies of the fold only, then store `Xa`, `Xb` = the transformed training / held-out dies as float32.""",
     "a, b = folds[0]\npre = None  # YOUR CODE HERE\nXa = None\nXb = None",
     "a, b = folds[0]\npre = C.make_preprocessor(features).fit(tr.iloc[a][features])\nXa = pre.transform(tr.iloc[a][features]).astype('float32')\nXb = pre.transform(tr.iloc[b][features]).astype('float32')",
     r"""_pre = C.make_preprocessor(D.NUM_FEATURES).fit(tr.iloc[folds[0][0]][D.NUM_FEATURES])
check_array("T5 Xb uses the fold-0 training statistics", Xb, _pre.transform(tr.iloc[folds[0][1]][D.NUM_FEATURES]), tol=1e-5)
check("T5 Xa rows", Xa.shape[0], len(folds[0][0]))"""),
    (r"""**Task 6 (forward pass from scratch).** Write `forward(model, X, card)` in NumPy for the saved network `m0` (layers `card_emb`, `dense0/bn0`, `dense1/bn1`, `out`; Dense without bias, BN at inference $\gamma (h - \mu)/\sqrt{\sigma^2+\epsilon} + \beta$, ReLU, sigmoid output). Use `model.get_layer(name).get_weights()` and `model.get_layer("bn0").epsilon`.""",
     "def forward(model, X, card):\n    pass  # YOUR CODE HERE",
     """def forward(model, X, card):
    g = lambda n: model.get_layer(n).get_weights()
    h = np.c_[np.asarray(X, float), g("card_emb")[0][np.asarray(card).ravel()]]
    for i in range(2):
        h = h @ g(f"dense{i}")[0]
        gam, bet, mu, var = g(f"bn{i}")
        h = np.maximum(gam * (h - mu) / np.sqrt(var + model.get_layer(f"bn{i}").epsilon) + bet, 0)
    W, b0 = g("out")
    return 1 / (1 + np.exp(-(h @ W + b0)))[:, 0]""",
     r"""_Xv = C.make_preprocessor(D.NUM_FEATURES).fit(tr[D.NUM_FEATURES]).transform(va[D.NUM_FEATURES]).astype("float32")
check_array("T6 forward = Keras predict (TF32 off)", forward(m0, _Xv[:500], card_v[:500]), D.predict(m0, _Xv[:500], card_v[:500]), tol=1e-4)"""),
    (r"""**Task 7 (one GPU fit).** Fit a small network on fold 0: `m_small, hist = D.fit_mlp(Xa, card[a], y[a], r, seed=0, epochs=8, widths=(32, 16), dropout=0.3)`. Store `p_b` = its prior-corrected scores of the held-out dies (`D.predict` then your `prior_correct`) and `ap_b` their AP.""",
     "m_small, hist = None, None  # YOUR CODE HERE\np_b = None\nap_b = None",
     "m_small, hist = D.fit_mlp(Xa, card[a], y[a], r, seed=0, epochs=8, widths=(32, 16), dropout=0.3)\np_b = prior_correct(D.predict(m_small, Xb, card[b]), r)\nap_b = average_precision_score(y[b], p_b)",
     r"""print("held-out AP of the small net:", round(ap_b, 3))
check("T7 8 epochs trained", len(hist["loss"]), 8)
check("T7 AP of the held-out lots above the m46 bar", bool(ap_b > AP_BAR), True)
check("T7 AP matches the scores", ap_b, average_precision_score(y[b], p_b), tol=1e-12)"""),
    (r"""**Task 8 (seed ensemble).** From the saved `A["seeds_pc"]` (5 x validation dies) store `p_ens` = their mean, `ap_seeds` = the list of the 5 validation APs and `ap_ens` = the AP of `p_ens`.""",
     "p_ens = None  # YOUR CODE HERE\nap_seeds = None\nap_ens = None",
     "p_ens = A['seeds_pc'].mean(0)\nap_seeds = [average_precision_score(yv, s) for s in A['seeds_pc']]\nap_ens = average_precision_score(yv, p_ens)",
     r"""check_array("T8 p_ens", p_ens, A["p_ens"], tol=1e-7)
check("T8 ensemble beats the mean seed", bool(ap_ens >= np.mean(ap_seeds)), True)"""),
    (r"""**Task 9 (MC dropout uncertainty).** From `A["mc"]` (30 passes x dies) store `sd` = the per-die standard deviation (ddof=1) and `rate_hi`, `rate_lo` = the FT fail rate of the 10 % most uncertain dies and of the rest (use `np.quantile(sd, 0.9)`, `>=`).""",
     "sd = None  # YOUR CODE HERE\nrate_hi = None\nrate_lo = None",
     "sd = A['mc'].std(0, ddof=1)\n_hi = sd >= np.quantile(sd, 0.9)\nrate_hi, rate_lo = yv[_hi].mean(), yv[~_hi].mean()",
     r"""check_array("T9 sd", sd, A["mc"].std(0, ddof=1), tol=1e-7)
check("T9 uncertain dies fail more", bool(rate_hi > rate_lo), True)"""),
    (r"""**Task 10 (threshold on the validation lots).** Store `t = C.choose_threshold(yv, p_ens)` and `metrics = C.score(yv, p_ens, t)`.""",
     "t = None  # YOUR CODE HERE\nmetrics = None",
     "t = C.choose_threshold(yv, p_ens)\nmetrics = C.score(yv, p_ens, t)",
     r"""check("T10 threshold = validation optimum", t, C.choose_threshold(yv, A["p_ens"]), tol=1e-12)
check("T10 AP bar", bool(metrics["ap"] > AP_BAR), True)
check("T10 cost bar", bool(metrics["cost"] < COST_BAR), True)"""),
    (r"""**Task 11 (lot bootstrap).** Store `ci = D.lot_bootstrap_ci(yv, p_ens, va["lot"], va["wafer"], t, n_boot=200, seed=1)`. Then save: `path = C.save_result("m51_capstone_deep_learning", "learner mlp ensemble", metrics, p_ens, extra={"ci": ci})` and `saved = C.load_results()` (temporary registry).""",
     "ci = None  # YOUR CODE HERE\npath = None\nsaved = None",
     "ci = D.lot_bootstrap_ci(yv, p_ens, va['lot'], va['wafer'], t, n_boot=200, seed=1)\npath = C.save_result('m51_capstone_deep_learning', 'learner mlp ensemble', metrics, p_ens, extra={'ci': ci})\nsaved = C.load_results()",
     r"""check("T11 CI brackets the AP", bool(ci["ap_lo"] <= metrics["ap"] <= ci["ap_hi"]), True)
check("T11 one saved model", len(saved), 1)
check("T11 saved threshold", float(saved["threshold"].iloc[0]), C.choose_threshold(yv, p_ens), tol=1e-12)
check("T11 no test predictions", C.load_results(with_predictions=True)["test_predictions"].iloc[0] is None, True)"""),
    (r"""**Task 12 (interpretation).** Answer `True` / `False`:
- `weights_change_ranking`: does a class weight change the AP of the corrected scores compared with the raw weighted scores?
- `card_is_number`: should `probe_card` be fed to the network as a number 1..4?
- `es_on_val_lots`: is it fine to early-stop on the validation lots that also choose the threshold?
- `mc_is_total_uncertainty`: does MC dropout capture all the uncertainty of an FT outcome?
- `cnn_needs_more_wafers`: did the plain wafer CNN fail here mainly because 48 training wafers are too few?""",
     "weights_change_ranking = None  # YOUR CODE HERE\ncard_is_number = None\nes_on_val_lots = None\nmc_is_total_uncertainty = None\ncnn_needs_more_wafers = None",
     "weights_change_ranking = False\ncard_is_number = False\nes_on_val_lots = False\nmc_is_total_uncertainty = False\ncnn_needs_more_wafers = True",
     r"""for _k, _v in [("weights_change_ranking", False), ("card_is_number", False), ("es_on_val_lots", False),
               ("mc_is_total_uncertainty", False), ("cnn_needs_more_wafers", True)]:
    check(f"T12 {_k}", globals()[_k], _v)"""),
]
def build(kind: str):
    head = (f"# m51 Capstone: deep learning ({kind})\n\n"
            "Data: the shared capstone problem of `dslearn/capstone.py` (train lots L01-L10, validation lots L11-L13; "
            "the test lots stay untouched). The heavy GPU fits are in `assets/` (see the lesson); Task 7 runs one small "
            "fit on the GPU. Write your code in the cells marked `# YOUR CODE HERE`, then run the check cell below it. "
            "Tasks build on each other: run them in order.")
    cells = [md(head), code(SETUP_ASSIGN)]
    for text, blank, answer, chk in TASKS:
        cells += [md(text), code(answer if kind == "solution" else blank), code(chk)]
    cells.append(code("from dslearn.grader import summary\nsummary()"))
    return new_notebook(cells=cells, metadata=KERNEL)
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lesson = [LESSON[0], code(SETUP)] + LESSON[1:]
    nbformat.write(new_notebook(cells=lesson, metadata=KERNEL), OUT / "lesson.ipynb")
    nbformat.write(build("assignment"), OUT / "assignment.ipynb")
    nbformat.write(build("solution"), OUT / "solution.ipynb")
    print("wrote", sorted(p.name for p in OUT.glob("*.ipynb")))
if __name__ == "__main__":
    main()
