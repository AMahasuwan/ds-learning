"""Generate the m40 deep learning for tabular data notebooks (lesson, assignment, solution) with nbformat,
and the precomputed benchmark used by app/pages/40_tabular_dl.py.
Run: conda run -n ds_learning python scripts/make_m40.py            (notebooks + assets/benchmark.json, about 1 min on the GPU)
     conda run -n ds_learning python scripts/make_m40.py --no-assets (notebooks only)
Idempotent: overwrites the three notebooks and the asset in modules/b5_deep_learning/m40_tabular_dl/.
Follows the full 8-part model template (course/module_template.md), same structure as make_m22.py.
Data: dslearn.data.ws_ft_ensemble (the m17 WS->FT split, lots A-D / E / F) and dslearn/data_m39_m40.ws_ft_categorical.
"""
import json
import sys
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
OUT = Path(__file__).resolve().parent.parent / "modules" / "b5_deep_learning" / "m40_tabular_dl"
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}
def md(text: str):
    return new_markdown_cell(text.strip("\n"))
def code(text: str):
    return new_code_cell(text.strip("\n"))
# Shared by the lesson and by compute_assets(): the tabular MLP and the m17 split.
MLP_CODE = r"""
FEATS = ["vref_ws_mv", "vref_dup_mv", "ileak_ws_na", "vos_ws_uv", "idd_ws_ma", "chuck_temp_c",
         "noise_1", "noise_2", "noise_3", "noise_4"]
def make_mlp(n_in, units=(64, 32), dropout=0.2, lr=1e-3, batchnorm=True, seed=0):
    tf.keras.utils.set_random_seed(seed)
    inp = tf.keras.Input((n_in,))
    h = inp
    for u in units:
        h = tf.keras.layers.Dense(u, use_bias=not batchnorm)(h)   # BN has its own shift beta, so no bias needed
        if batchnorm:
            h = tf.keras.layers.BatchNormalization()(h)
        h = tf.keras.layers.ReLU()(h)
        h = tf.keras.layers.Dropout(dropout)(h)
    out = tf.keras.layers.Dense(1, activation="sigmoid")(h)
    model = tf.keras.Model(inp, out)
    model.compile(tf.keras.optimizers.Adam(lr), "binary_crossentropy", metrics=[tf.keras.metrics.AUC(name="auc")])
    return model
def fit_mlp(model, Xtr, ytr, Xva, yva, epochs=150, batch_size=512, patience=10, early_stop=True, monitor="val_auc"):
    cbs = [tf.keras.callbacks.EarlyStopping(monitor=monitor, mode="max" if "auc" in monitor else "min", patience=patience,
                                            restore_best_weights=True)] if early_stop else []
    return model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=epochs, batch_size=batch_size, verbose=0, callbacks=cbs)
"""
SETUP_LESSON = r"""
import os
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")   # share the GPU with other notebooks
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import roc_auc_score, average_precision_score
from dslearn.data import ws_ft_ensemble
from dslearn.data_m39_m40 import ws_ft_categorical
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m40_tabular_dl")
use_style()
np.set_printoptions(precision=4, suppress=True)
pd.set_option("display.precision", 4)
tf.config.experimental.enable_tensor_float_32_execution(False)   # exact float32 matmuls (TF32 would round to ~1e-3)
GPUS = tf.config.list_physical_devices("GPU")
print("TensorFlow", tf.__version__, "| GPUs:", GPUS)
if not GPUS:
    print("WARNING: NO GPU VISIBLE - this notebook is running on the CPU (results are the same, only slower).")
""" + MLP_CODE
LESSON = []
# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m40 Deep learning for tabular data: lesson
**Question the model answers:** *"My WS->FT data is a table: one row per die, a few dozen numeric tests and some categorical columns (tester, probe card, site). Should I use a neural network instead of the gradient boosting of m17, and if I do, how do I prepare the columns and build the network so it has a fair chance?"*
Short answer, which this module checks honestly: on small and medium tables (thousands of rows, tens of columns) **gradient-boosted trees usually win or tie**, and a well-built MLP comes close. Neural networks earn their place when the table is huge, when it must be combined with other inputs (wafer maps, waveforms, text) in one model, or when high-cardinality categories benefit from learned **embeddings**.
| Part | Content |
|---|---|
| 1 | How it thinks: why trees often beat NNs on tables (steps, useless columns, rotation) shown on a 1-D step |
| 2 | The math: scaling and conditioning, batch normalisation (forward, backward, running statistics), inverted dropout, entity embeddings = one-hot times a matrix, the embedding size, TabNet and FT-Transformer in brief |
| 3 | Build it from scratch (NumPy): Dense-BN-ReLU-Dense forward pass matched to Keras in inference and training mode, dropout scaling, embedding lookup, the backward pass matched to TensorFlow `GradientTape` and a finite-difference check |
| 4 | Statistics: seed-to-seed variance of an MLP, seed ensembles, conditioning of raw vs standardised inputs |
| 5 | Data: scaling, skewed tests, missing values, categorical columns (one-hot, embeddings, target encoding), rare and unseen levels |
| 6 | Library version: a Keras tabular MLP with embeddings, every parameter explained; numeric-only vs one-hot vs embedding; what the card embedding learned |
| 7 | Failure modes, each with a check: unscaled inputs, no early stopping, lot leakage, tiny batches with batch normalisation |
| 8 | Apply to test data: honest benchmark Keras MLP vs gradient boosting (m17) on the same WS->FT split: AUC, overkill and escapes; graded assignment |
**Prerequisites:** m09 (logistic regression, overkill/escapes), m17 (gradient boosting, the WS->FT split), m31 (MLP, backprop), m32 (Adam, dropout, batch normalisation).
**References used in this module**
- Deep Learning (Goodfellow, Bengio & Courville) › Regularization for Deep Learning › Dropout › p.283 (batch normalisation adds additive and multiplicative noise to the hidden units at training time; its main purpose is better optimisation, and its noise regularises so that dropout is sometimes unnecessary; dropout noise is multiplicative so a unit cannot outgrow it).
- Deep Learning (Goodfellow, Bengio & Courville) › Regularization for Deep Learning › Dropout › p.281 (dropout is less effective with very few labelled examples; for linear regression it is equivalent to an L2 penalty scaled by each feature's variance).
- Not in the course library, cited from the original papers: Grinsztajn, Oyallon & Varoquaux, *Why do tree-based models still outperform deep learning on tabular data?* (NeurIPS 2022); Guo & Berkhahn, *Entity Embeddings of Categorical Variables* (2016); Arik & Pfister, *TabNet* (AAAI 2021); Gorishniy et al., *Revisiting Deep Learning Models for Tabular Data* (FT-Transformer, NeurIPS 2021).
"""),
code(SETUP_LESSON)]
# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks: why trees often beat neural networks on tables
A tree splits one column at a threshold: its building block is a **step**. An MLP adds up smooth ReLU ramps of **linear combinations** of all columns: its building block is a tilted plane. Three properties of typical test tables favour the step (Grinsztajn et al. 2022):
1. **The target is irregular.** FT fails often jump at a threshold (Idd above 5.45 mA in the m17 data, a bin limit, a trim code). Trees fit a jump with one split; an MLP needs many units and much data to make a sharp edge, and gradient descent prefers smooth functions first (spectral bias).
2. **Many columns are useless.** A tree simply never splits on a noise column. An MLP's first layer mixes every column into every unit, so noise columns add variance until the weights learn to ignore them.
3. **Columns have meaning on their own (no rotation invariance).** `ileak` and `vos` are separate physical quantities; a tree treats them separately. An MLP is rotation-invariant: it would do equally well on any rotated mix of the columns, which is a weaker, less helpful prior for tables.
**The picture:** fit a 1-D step (FT fail rate jumps at a vref limit) with a depth-3 tree and with a small MLP, both on 400 noisy points.
"""),
code(r"""
rng = np.random.default_rng(0)
x1 = np.sort(rng.uniform(-3, 3, 400))
f_true = np.where(x1 > 0.8, 1.0, 0.0)
y1 = f_true + rng.normal(0, 0.15, 400)
tree1 = DecisionTreeRegressor(max_depth=3).fit(x1[:, None], y1)
tf.keras.utils.set_random_seed(0)
mlp1 = tf.keras.Sequential([tf.keras.Input((1,)), tf.keras.layers.Dense(32, activation="relu"),
                            tf.keras.layers.Dense(32, activation="relu"), tf.keras.layers.Dense(1)])
mlp1.compile(tf.keras.optimizers.Adam(0.01), "mse")
mlp1.fit(x1[:, None], y1, epochs=150, batch_size=400, verbose=0)
xg = np.linspace(-3, 3, 600)
p_tree, p_mlp = tree1.predict(xg[:, None]), mlp1.predict(xg[:, None], verbose=0)[:, 0]
fig, ax = new_figure("A step in the target: tree vs MLP (400 points)", "vref (sd units)", "FT fail tendency")
ax.scatter(x1, y1, s=5, alpha=0.3, color="grey", label="data")
ax.plot(xg, np.where(xg > 0.8, 1.0, 0.0), "k--", lw=1, label="truth")
ax.plot(xg, p_tree, lw=2, label="tree, depth 3 (steps)")
ax.plot(xg, p_mlp, lw=2, label="MLP 32-32 ReLU, 150 full-batch epochs (smooth)")
ax.legend(fontsize=8)
plt.show()
near = np.abs(xg - 0.8) < 0.3
err_tree, err_mlp = np.abs(p_tree - (xg > 0.8))[near].mean(), np.abs(p_mlp - (xg > 0.8))[near].mean()
print(f"mean |error| within 0.3 sd of the step: tree {err_tree:.3f}, MLP {err_mlp:.3f}")
check("the tree fits the step edge better than the smooth MLP", bool(err_tree < err_mlp), True)
""")]
# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math, step by step
### 2.1 Why scaling matters for a neural network (and not for a tree)
A tree only compares a column with thresholds, so any monotone rescaling gives the same tree. A neural network's first layer computes $z = Wx + b$. For a single linear unit with squared loss the Hessian of the loss in $W$ is $\frac1n X^\top X$; gradient descent converges at a rate set by its **condition number** $\kappa = \lambda_{\max}/\lambda_{\min}$ (m05). Columns in mV around 1250 and in nA around 1 give $\kappa$ in the millions: the learning rate that is safe for the 1250-mV column is far too small for the nA column. **Standardising** $x_j \to (x_j - \bar x_j)/s_j$ with the *training* statistics brings $\kappa$ close to the correlation structure only (Part 4.2).
### 2.2 Batch normalisation (forward)
For one unit and a mini-batch $B$ of $m$ rows with pre-activations $x_1..x_m$:
$$\mu_B = \frac1m\sum_i x_i,\qquad \sigma_B^2 = \frac1m\sum_i (x_i - \mu_B)^2,\qquad \hat x_i = \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \varepsilon}},\qquad y_i = \gamma\,\hat x_i + \beta.$$
$\gamma$ (scale) and $\beta$ (shift) are learned, so the layer can still represent any mean and spread; the bias of the preceding Dense layer is redundant (absorbed by $\beta$). Note the **biased** batch variance ($1/m$).
**Inference.** A single die has no batch, so Keras keeps running estimates, updated after every training batch with `momentum` $\rho$ (default 0.99):
$$\hat\mu \leftarrow \rho\,\hat\mu + (1-\rho)\,\mu_B,\qquad \hat\sigma^2 \leftarrow \rho\,\hat\sigma^2 + (1-\rho)\,\sigma_B^2,\qquad y = \gamma\frac{x - \hat\mu}{\sqrt{\hat\sigma^2 + \varepsilon}} + \beta.$$
After $t$ updates the initial value still has weight $\rho^t$: with $\rho = 0.99$ about 460 batches are needed before the start value $(\hat\mu = 0, \hat\sigma^2 = 1)$ has less than 1 % weight. Short trainings on small tables therefore need a smaller momentum (0.9).
### 2.3 Batch normalisation (backward)
With $g_i = \partial\mathcal L/\partial y_i$: $\partial\mathcal L/\partial\gamma = \sum_i g_i\hat x_i$, $\partial\mathcal L/\partial\beta = \sum_i g_i$. Every $\hat x_i$ depends on all $x_k$ of the batch through $\mu_B$ and $\sigma_B$. Working through the chain rule (with $s = \sqrt{\sigma_B^2+\varepsilon}$, $\partial\mu_B/\partial x_k = 1/m$, $\partial\sigma_B^2/\partial x_k = 2(x_k - \mu_B)/m$):
$$\frac{\partial\mathcal L}{\partial x_k} = \frac{\gamma}{m\,s}\left(m\,g_k - \sum_i g_i - \hat x_k\sum_i g_i\hat x_i\right).$$
The gradient is the incoming gradient with its batch mean and its component along $\hat x$ removed: BN makes the layer insensitive to shifts and rescaling of its input, which is why it eases optimisation. Because $\mu_B, \sigma_B$ depend on which dies share the batch, every die gets a slightly noisy normalisation: the regularising noise of Goodfellow p.283.
### 2.4 Inverted dropout
Training: keep each unit with probability $1-r$ and scale the kept ones up, $\tilde h = h\odot\frac{\text{mask}}{1-r}$, $\text{mask}_j \sim \text{Bernoulli}(1-r)$, so $E[\tilde h] = h$. Inference: $\tilde h = h$ (no rescaling needed, because the training side already did it).
### 2.5 Entity embeddings of categorical columns
A categorical column with $k$ levels (24 probe cards) is first mapped to an integer code $c \in \{0..k\}$ (0 reserved for unseen levels). One-hot encoding gives $e_c \in \{0,1\}^{k+1}$; the first Dense layer then computes $W^\top e_c = W_{c,:}$. An **embedding layer** stores a matrix $E \in \mathbb{R}^{(k+1)\times d}$ and returns its row:
$$\operatorname{Embedding}(c) = E_{c,:} = e_c^\top E.$$
So an embedding is exactly a one-hot input followed by a linear layer without bias, computed as a table lookup (no $k$-wide multiplication). The gain is the bottleneck $d \ll k$: every level is a point in a $d$-dimensional space, levels with a similar effect on the target end up close together, and the parameter count drops from $(k+1)h$ to $(k+1)d + dh$. Gradients only touch the rows of the levels that appear in the batch. Common size rules: $d = \min(50, \lceil (k+1)/2\rceil)$ (fast.ai uses $\min(600, 1.6k^{0.56})$); for 4-24 levels, $d = 2$-$8$.
### 2.6 TabNet and FT-Transformer (the ideas, briefly)
- **TabNet** (Arik & Pfister): several decision *steps*; at each step an attention mask with **sparsemax** (a softmax that can output exact zeros) selects a few columns, a small network processes them, and the steps' outputs are added. It imitates a tree's feature selection and gives per-die feature masks as explanations. In benchmarks it is not reliably better than boosting.
- **FT-Transformer** (Gorishniy et al.): a *feature tokenizer* turns every column into a $d$-vector token (numeric: $x_j w_j + b_j$; categorical: an embedding row), adds a [CLS] token, and runs Transformer layers (m35): attention lets every column interact with every other. It is the strongest general NN for tables in their benchmark, but needs more data and compute, and still ties with tuned boosting on many datasets.
- Also useful: **numeric embeddings** (piecewise-linear or periodic encodings of each numeric column) give an MLP step-like features and close much of the gap to trees.
""")]
# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy only)
Network: $x \to$ Dense($W_1$, no bias) $\to$ BN($\gamma, \beta$) $\to$ ReLU $\to$ Dense($w_2, b_2$) $\to$ sigmoid. First the forward pass, matched to Keras with the same weights, in inference mode (running statistics) and in training mode (batch statistics).
"""),
code(r"""
rng = np.random.default_rng(1)
Xs = rng.normal(size=(64, 5))
W1 = rng.normal(0, 0.5, (5, 8))
gam, bet = rng.uniform(0.5, 1.5, 8), rng.normal(0, 0.3, 8)
mov_mu, mov_var = rng.normal(0, 0.5, 8), rng.uniform(0.5, 2.0, 8)
w2, b2 = rng.normal(0, 0.5, (8, 1)), np.array([0.1])
EPS = 1e-3                                       # Keras BatchNormalization default epsilon
def np_forward(X, training):
    z = X @ W1
    if training:
        mu_b, var_b = z.mean(0), z.var(0)        # biased batch variance (1/m)
    else:
        mu_b, var_b = mov_mu, mov_var
    zh = (z - mu_b) / np.sqrt(var_b + EPS)
    h = np.maximum(gam * zh + bet, 0)
    return 1 / (1 + np.exp(-(h @ w2 + b2)))[:, 0]
kin = tf.keras.Input((5,))
kd1 = tf.keras.layers.Dense(8, use_bias=False)
kbn = tf.keras.layers.BatchNormalization(epsilon=EPS)
kd2 = tf.keras.layers.Dense(1, activation="sigmoid")
kmodel = tf.keras.Model(kin, kd2(tf.keras.layers.ReLU()(kbn(kd1(kin)))))
kd1.set_weights([W1.astype(np.float32)])
kbn.set_weights([a.astype(np.float32) for a in (gam, bet, mov_mu, mov_var)])
kd2.set_weights([w2.astype(np.float32), b2.astype(np.float32)])
X32 = Xs.astype(np.float32)
p_inf = kmodel(X32, training=False).numpy()[:, 0]
p_trn = kmodel(X32, training=True).numpy()[:, 0]
check_array("inference mode: NumPy = Keras", np_forward(Xs, False), p_inf, tol=1e-5)
check_array("training mode (batch statistics): NumPy = Keras", np_forward(Xs, True), p_trn, tol=1e-5)
new_mu = kbn.get_weights()[2]
check_array("Keras updated the moving mean by rho*old + (1-rho)*batch mean", new_mu, 0.99 * mov_mu + 0.01 * (Xs @ W1).mean(0), tol=1e-5)
print("max |NumPy - Keras|: inference", float(np.abs(np_forward(Xs, False) - p_inf).max()),
      " training", float(np.abs(np_forward(Xs, True) - p_trn).max()))
"""),
md(r"""
Inverted dropout and the embedding lookup: Keras `Dropout(r)` in training mode must output either 0 or $h/(1-r)$, and leave $h$ untouched at inference; `Embedding` must equal one-hot times $E$.
"""),
code(r"""
r = 0.3
hh = np.abs(rng.normal(size=(2000, 16))).astype(np.float32) + 0.5
dr = tf.keras.layers.Dropout(r, seed=0)
out = dr(hh, training=True).numpy()
kept = out != 0
check_array("kept units are scaled by 1/(1-r)", out[kept], hh[kept] / (1 - r), tol=1e-5)
check("share of dropped units close to r", float(1 - kept.mean()), r, tol=0.02)
check_array("inference: dropout is the identity", dr(hh, training=False).numpy(), hh, tol=0)
k_lv, d_emb = 24, 4
emb = tf.keras.layers.Embedding(k_lv + 1, d_emb)
codes = rng.integers(0, k_lv + 1, 50)
e_out = emb(codes).numpy()
E = emb.get_weights()[0]
onehot = np.eye(k_lv + 1)[codes]
check_array("Embedding(c) = one_hot(c) @ E", e_out, onehot @ E, tol=1e-6)
print(f"embedding table {E.shape}: {E.size} weights; a one-hot input into a 32-unit layer would need {(k_lv + 1) * 32}")
"""),
md(r"""
The backward pass of Part 2.3 for the whole network in training mode (BN with batch statistics), checked against TensorFlow `GradientTape` with the same weights in float64, and against central finite differences.
"""),
code(r"""
yb = (rng.uniform(size=64) < 0.3).astype(float)
def np_loss_grads(W1_, gam_, bet_, w2_, b2_, X=Xs, y=yb):
    m = len(X)
    z = X @ W1_
    mu_b, var_b = z.mean(0), z.var(0)
    s = np.sqrt(var_b + EPS)
    zh = (z - mu_b) / s
    a = gam_ * zh + bet_
    h = np.maximum(a, 0)
    logit = (h @ w2_ + b2_)[:, 0]
    p = 1 / (1 + np.exp(-logit))
    loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    d_logit = (p - y)[:, None] / m
    dw2, db2 = h.T @ d_logit, d_logit.sum(0)
    da = (d_logit @ w2_.T) * (a > 0)
    dgam, dbet = (da * zh).sum(0), da.sum(0)
    g = da * gam_                                            # dL/d zhat
    dz = (m * g - g.sum(0) - zh * (g * zh).sum(0)) / (m * s) # Part 2.3
    dW1 = X.T @ dz
    return loss, dW1, dgam, dbet, dw2, db2
loss_np, *grads_np = np_loss_grads(W1, gam, bet, w2, b2)
tv = [tf.Variable(v) for v in (W1, gam, bet, w2, b2)]
with tf.GradientTape() as tape:
    zt = tf.constant(Xs) @ tv[0]
    m_t, v_t = tf.nn.moments(zt, axes=[0])
    at = tv[1] * (zt - m_t) / tf.sqrt(v_t + EPS) + tv[2]
    lt = tf.squeeze(tf.nn.relu(at) @ tv[3], 1) + tv[4]
    loss_tf = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(tf.constant(yb), lt))
grads_tf = tape.gradient(loss_tf, tv)
check("loss: NumPy = TensorFlow", loss_np, float(loss_tf), tol=1e-12)
for name, gn, gt in zip(["W1", "gamma", "beta", "w2", "b2"], grads_np, grads_tf):
    check_array(f"dL/d{name}: NumPy backprop = GradientTape", gn, gt.numpy(), tol=1e-10)
fd = []
for (i, j) in [(0, 0), (2, 5), (4, 7)]:
    e = np.zeros_like(W1); e[i, j] = 1e-6
    fd.append((np_loss_grads(W1 + e, gam, bet, w2, b2)[0] - np_loss_grads(W1 - e, gam, bet, w2, b2)[0]) / 2e-6)
check_array("dL/dW1 through batch norm = finite difference", np.array(fd), grads_np[0][[0, 2, 4], [0, 5, 7]], tol=1e-7)
print("max |NumPy - TF| over all gradients:", max(float(np.abs(gn - gt.numpy()).max()) for gn, gt in zip(grads_np, grads_tf)))
""")]
# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. The statistics behind it
### 4.1 The m17 WS->FT data and the split
Same data and split as m17: `ws_ft_ensemble(n=3000, fail_rate=0.08, seed=0)`, train lots A-D, validation lot E (early stopping, threshold choice), test lot F (reported once). Truth: a U-shaped vref window, a leakage x offset interaction, an Idd **step** at 5.45 mA and a lot effect.
### 4.2 Conditioning: raw vs standardised inputs
"""),
code(r"""
df = ws_ft_ensemble(n=3000, fail_rate=0.08, seed=0)
X = df[FEATS].to_numpy(float)
y = df["ft_fail"].to_numpy()
lots = df["lot"].to_numpy()
tr, va, te = lots <= "D", lots == "E", lots == "F"
mu, sd = X[tr].mean(0), X[tr].std(0)
Z = (X - mu) / sd                                   # training statistics only
def kappa(M):
    ev = np.linalg.eigvalsh(M.T @ M / len(M))
    return ev.max() / ev.min()
Xc = X[tr] - X[tr].mean(0)
print(f"train {tr.sum()} dies ({y[tr].sum()} fails), lot E {va.sum()} ({y[va].sum()}), lot F {te.sum()} ({y[te].sum()})")
print(f"condition number of X'X/n: raw (uncentred) {kappa(X[tr]):.2e}, centred {kappa(Xc):.2e}, standardised {kappa(Z[tr]):.1f}")
print("raw column sds:", dict(zip(FEATS[:6], sd[:6].round(3))))
"""),
md(r"""
The raw (uncentred) table has a condition number around $5\times10^{7}$ (the 1250-mV means dominate), centred still about $2.6\times10^{4}$ (sds from 0.3 mA to 39 uV): no single learning rate suits all columns. Standardised, it is about 80, and that remaining value comes only from the vref / vref-duplicate correlation (r about 0.97).
### 4.3 Seed-to-seed variance and seed ensembles
A tree booster with fixed settings is deterministic; an MLP depends on its random initialisation, batch order and dropout masks. Train the same MLP with 3 seeds and look at the spread of the lot-F AUC. Averaging the seeds' probabilities (a **seed ensemble**) removes part of that variance (the m16 argument).
"""),
code(r"""
mlps, p_E_seeds, p_F_seeds, t0 = [], [], [], time.time()
for seed in range(3):
    m = make_mlp(len(FEATS), seed=seed)
    hist = fit_mlp(m, Z[tr], y[tr], Z[va], y[va])
    mlps.append(m)
    p_E_seeds.append(m.predict(Z[va], verbose=0)[:, 0])
    p_F_seeds.append(m.predict(Z[te], verbose=0)[:, 0])
    print(f"seed {seed}: stopped after {len(hist.history['loss'])} epochs, lot-F AUC {roc_auc_score(y[te], p_F_seeds[-1]):.3f}")
print(f"3 MLPs trained in {time.time() - t0:.0f} s on {mlps[0].weights[0].value.device}")
auc_seeds = np.array([roc_auc_score(y[te], p) for p in p_F_seeds])
p_E_ens, p_F_ens = np.mean(p_E_seeds, 0), np.mean(p_F_seeds, 0)
auc_ens = roc_auc_score(y[te], p_F_ens)
print(f"single-seed AUC {auc_seeds.mean():.3f} +- {auc_seeds.std(ddof=1):.3f} (sd over seeds); 3-seed ensemble {auc_ens:.3f}")
check("the seed ensemble is at least as good as the worst seed", bool(auc_ens >= auc_seeds.min()), True)
""")]
# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data: what a tabular neural network needs
| Topic | What to do | Why |
|---|---|---|
| Numeric scaling | standardise with **training** statistics (or a quantile transform to a normal shape for heavy tails); save $\bar x$, $s$ with the model | Part 2.1 / 4.2; trees do not need it, NNs do (7.1) |
| Skewed tests | log-transform leakage, Iddq, ioff before scaling | a few huge values otherwise dominate the first layer |
| Outliers / tester glitches | clip to a robust range (e.g. median +- 8 MAD) after logging | one value of 1e6 saturates the units |
| Missing values (stop-on-fail) | impute the training median **and** add a 0/1 "was missing" column | the missingness itself predicts the outcome; a tree handles NaN natively, an NN cannot take NaN |
| Low-cardinality categories (site, tester: 2-8) | one-hot or a small embedding ($d$ = 2) | both work; one-hot is easier to explain |
| High-cardinality categories (probe card, wafer lot, handler socket: 20-1000) | embedding with $d = \min(50, \lceil (k+1)/2\rceil)$ | one-hot is wide and sparse; embeddings share strength |
| Rare levels | map levels seen fewer than ~20 times in training to one "rare" code | their embedding rows would be fitted to a handful of dies |
| Unseen levels (a new probe card) | reserve code 0 for "unknown"; train it by randomly setting a few percent of training codes to 0 | otherwise the model crashes or uses an untrained row |
| Target encoding | replace a level by its training fail rate **out of fold** only | in-fold target encoding leaks the label (m41) |
| Identity columns | drop columns that only identify the lot (chuck_temp_c in m17) or validate by lot | random splits reward memorising lots (m17 Part 7) |
| Class imbalance | keep the natural rate and move the threshold (Part 8), or `class_weight` | the threshold is chosen from the cost anyway (m09) |
| Size | below a few thousand rows, prefer boosting; NNs need more data per parameter | Part 8 |
""")]
# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library version: a Keras tabular MLP with categorical embeddings
### 6.1 Every parameter of the network
| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `units` per Dense layer | width of the hidden layers | 2-3 layers, e.g. 64-32 | tables rarely need more depth; width over 256 overfits a few thousand dies |
| `use_bias=False` before BN | BN's $\beta$ already shifts | `False` | saves redundant weights |
| `BatchNormalization(momentum, epsilon)` | normalise each unit over the batch; running-average speed; small number against division by 0 | momentum 0.99 (0.9 for short trainings), epsilon 1e-3 | Part 2.2 |
| `Dropout(rate)` | randomly zero units while training | 0.1-0.3 | regularises; with BN often a small rate is enough (Goodfellow p.283) |
| `Embedding(input_dim, output_dim)` | lookup table with one learned row per level | `input_dim` = levels + 1 (unknown), `output_dim` by the rule of 2.5 | Part 2.5 |
| `Adam(learning_rate)` | optimiser step size | 1e-3 | standard and robust for MLPs (m32) |
| `batch_size` | dies per gradient step | 128-512 | small: noisy BN statistics (7.4); large: fewer steps per epoch |
| `epochs` + `EarlyStopping(monitor="val_auc", patience, restore_best_weights=True)` | stop when the validation AUC has not improved for `patience` epochs and go back to the best epoch | patience 10-20 | the most important regulariser on small tables (7.2) |
| loss | binary cross-entropy | `"binary_crossentropy"` | gives calibrated probabilities (m06, m09) |
### 6.2 Numeric only vs one-hot vs embeddings on a table with probe cards
`ws_ft_categorical`: 4000 dies, numeric WS tests plus tester (4 levels), site (4) and probe card (24 levels, some cards cause FT fails, plus a leakage effect only at site 3). Same lot split (A-D / E / F).
"""),
code(r"""
dc = ws_ft_categorical(4000, seed=0)
NUM = ["vref_ws_mv", "ileak_ws_na", "vos_ws_uv", "idd_ws_ma"]
CATS = ["tester", "probe_card", "site"]
lc = dc["lot"].to_numpy()
trc, vac, tec = lc <= "D", lc == "E", lc == "F"
yc = dc["ft_fail"].to_numpy()
Xn = np.array(dc[NUM].to_numpy(float), copy=True)
Xn[:, 1] = np.log(Xn[:, 1])                                  # leakage: log first
Xn = (Xn - Xn[trc].mean(0)) / Xn[trc].std(0)
vocab = {c: sorted(dc.loc[trc, c].astype(str).unique()) for c in CATS}
def encode(col):
    # code 0 = unknown level, 1..k = levels seen in training
    look = {v: i + 1 for i, v in enumerate(vocab[col])}
    return np.array([look.get(str(v), 0) for v in dc[col]])
codes_c = {c: encode(c) for c in CATS}
def emb_dim(k):
    return min(50, (k + 2) // 2)
def make_cat_model(mode, seed=0):
    tf.keras.utils.set_random_seed(seed)
    num_in = tf.keras.Input((len(NUM),), name="numeric")
    cat_in = [tf.keras.Input((1,), dtype="int32", name=c) for c in CATS]
    parts = [num_in]
    for c, ci in zip(CATS, cat_in):
        k = len(vocab[c])
        if mode == "embedding":
            parts.append(tf.keras.layers.Flatten()(tf.keras.layers.Embedding(k + 1, emb_dim(k), name=f"emb_{c}")(ci)))
        elif mode == "onehot":
            parts.append(tf.keras.layers.CategoryEncoding(num_tokens=k + 1, output_mode="one_hot")(ci))
    h = tf.keras.layers.Concatenate()(parts) if len(parts) > 1 else num_in
    for u in (64, 32):
        h = tf.keras.layers.Dense(u, use_bias=False)(h)
        h = tf.keras.layers.BatchNormalization()(h)
        h = tf.keras.layers.ReLU()(h)
        h = tf.keras.layers.Dropout(0.2)(h)
    out = tf.keras.layers.Dense(1, activation="sigmoid")(h)
    model = tf.keras.Model([num_in] + cat_in, out)
    model.compile(tf.keras.optimizers.Adam(1e-3), "binary_crossentropy", metrics=[tf.keras.metrics.AUC(name="auc")])
    return model
def inputs(mask):
    return [Xn[mask]] + [codes_c[c][mask][:, None] for c in CATS]
cat_rows, cat_models = [], {}
for mode in ["numeric only", "onehot", "embedding"]:
    mc = make_cat_model(mode)
    fit_mlp(mc, inputs(trc), yc[trc], inputs(vac), yc[vac], patience=20, monitor="val_loss")
    pc = mc.predict(inputs(tec), verbose=0)[:, 0]
    cat_models[mode] = mc
    cat_rows.append({"categorical handling": mode, "weights": mc.count_params(), "lot-F AUC": roc_auc_score(yc[tec], pc)})
oh = pd.get_dummies(dc[CATS].astype(str)).to_numpy(float)
xgb_c = xgb.XGBClassifier(n_estimators=1000, learning_rate=0.05, max_depth=3, subsample=0.8, colsample_bytree=0.8,
                          tree_method="hist", early_stopping_rounds=50, eval_metric="logloss", random_state=0)
Xx = np.c_[Xn, oh]
xgb_c.fit(Xx[trc], yc[trc], eval_set=[(Xx[vac], yc[vac])], verbose=False)
cat_rows.append({"categorical handling": "XGBoost + one-hot (m17)", "weights": np.nan,
                 "lot-F AUC": roc_auc_score(yc[tec], xgb_c.predict_proba(Xx[tec])[:, 1])})
cat_tab = pd.DataFrame(cat_rows).set_index("categorical handling")
display(cat_tab.round(3))
check("using the categorical columns helps (embedding beats numeric only)",
      bool(cat_tab.loc["embedding", "lot-F AUC"] > cat_tab.loc["numeric only", "lot-F AUC"]), True)
"""),
md(r"""
### 6.3 What did the probe-card embedding learn?
Hold one typical die fixed (numeric inputs 0, tester T1, site 0) and vary only the probe card: the model's log-odds for each card is its **learned card effect**. Compare it with the true `card_effect` used to generate the data.
"""),
code(r"""
me = cat_models["embedding"]
k_card = len(vocab["probe_card"])
card_codes = np.arange(1, k_card + 1)
probe = [np.zeros((k_card, len(NUM))), np.full((k_card, 1), vocab["tester"].index("T1") + 1),
         card_codes[:, None], np.full((k_card, 1), vocab["site"].index("0") + 1)]
p_card = me.predict(probe, verbose=0)[:, 0]
learned = np.log(p_card / (1 - p_card))
true_eff = np.array(dc.attrs["card_effect"])[[int(v[1:]) for v in vocab["probe_card"]]]
r_card = np.corrcoef(learned, true_eff)[0, 1]
fig, ax = new_figure(f"Probe cards: learned vs true effect (r = {r_card:.2f})", "true card effect (log-odds)", "learned log-odds for a typical die")
ax.scatter(true_eff, learned)
for v, a, b in zip(vocab["probe_card"], true_eff, learned):
    ax.annotate(v, (a, b), fontsize=7)
plt.show()
E_card = me.get_layer("emb_probe_card").get_weights()[0]
print(f"embedding table {E_card.shape} (row 0 = unknown card); correlation learned vs true card effect r = {r_card:.2f}")
check("the embedding recovers the probe-card effects (r > 0.6)", bool(r_card > 0.6), True)
"""),
md(r"""
**Reading the table.** Using the categorical columns matters (the numeric-only model cannot see the bad probe cards or the site-3 leakage effect). One-hot and embeddings are close at 24 levels, as Part 2.5 predicts (an embedding *is* a constrained one-hot layer); the embedding uses fewer weights and gives a readable card space (6.3). XGBoost with one-hot columns is still at least as good on this table size. Embeddings pay off more with hundreds of levels and many more dies.
""")]
# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes, each with a check you can run
| Failure | Symptom | Check |
|---|---|---|
| Unscaled inputs | AUC near 0.5, loss flat or erratic | train on raw and on standardised inputs (7.1) |
| No early stopping | training loss keeps falling, validation loss rises | plot both curves (7.2) |
| Lot leakage | random-split AUC far above lot-split AUC | m17 Part 7: always validate by lot |
| Tiny batches with BN | noisy, unstable validation curve; inference differs from training | batch size >= 64; compare `training=True` vs `False` outputs on the training set |
| Moving statistics not converged | good training AUC, poor test AUC right after a short training | Part 2.2: lower `momentum` to 0.9 or train longer |
| One seed reported | the "win" disappears with another seed | report mean +- sd over seeds (4.3) |
| Threshold chosen on the test lot | optimistic overkill / escapes | choose on lot E, report on lot F (Part 8) |
### 7.1 Unscaled inputs
"""),
code(r"""
m_raw = make_mlp(len(FEATS), seed=0)
h_raw = fit_mlp(m_raw, X[tr], y[tr], X[va], y[va])
auc_raw = roc_auc_score(y[te], m_raw.predict(X[te], verbose=0)[:, 0])
print(f"raw inputs: lot-F AUC {auc_raw:.3f} vs standardised (seed 0) {auc_seeds[0]:.3f}")
check("standardising is required for the MLP", bool(auc_seeds[0] > auc_raw + 0.05), True)
"""),
md(r"""
Batch normalisation after the first layer rescues part of the problem (it normalises the *outputs* of the first layer), but the first layer's own gradient is still dominated by the 1250-mV columns.
### 7.2 No early stopping: the validation loss turns up
"""),
code(r"""
m_long = make_mlp(len(FEATS), dropout=0.0, seed=0)
h_long = fit_mlp(m_long, Z[tr], y[tr], Z[va], y[va], epochs=100, batch_size=256, early_stop=False)
tl, vl = np.array(h_long.history["loss"]), np.array(h_long.history["val_loss"])
fig, ax = new_figure("No dropout, no early stopping", "epoch", "binary cross-entropy")
ax.plot(tl, label="training lots A-D")
ax.plot(vl, label="validation lot E")
ax.axvline(int(np.argmin(vl)), color="grey", ls=":", label=f"best epoch {int(np.argmin(vl)) + 1}")
ax.legend()
plt.show()
print(f"validation loss: best {vl.min():.4f} at epoch {int(np.argmin(vl)) + 1}, final {vl[-1]:.4f}; training loss final {tl[-1]:.4f}")
check("without early stopping the final validation loss is worse than its best", bool(vl[-1] > vl.min() * 1.05), True)
""")]
# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to test data: honest benchmark, Keras MLP vs gradient boosting (m17)
**Protocol** (identical to m17 Part 8 so the numbers are comparable): train lots A-D, early stopping and the threshold choice on lot E, report once on lot F. The cost of a threshold is $20\,n_{\text{escapes}} + n_{\text{overkill}}$ (an escape, a bad die shipped, costs 20 times an overkill, a good die scrapped). Models: logistic regression (linear baseline), XGBoost (the m17 settings: learning rate 0.05, depth 3, subsample 0.8, early stopping), a single Keras MLP (64-32, BN, dropout 0.2) and the 3-seed MLP ensemble of Part 4.3.
"""),
code(r"""
gb = xgb.XGBClassifier(n_estimators=1000, learning_rate=0.05, max_depth=3, subsample=0.8, colsample_bytree=0.8,
                       tree_method="hist", early_stopping_rounds=50, eval_metric="logloss", random_state=0)
gb.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
lr_m = LogisticRegression(max_iter=2000).fit(Z[tr], y[tr])
P = {"logistic regression": (lr_m.predict_proba(Z[va])[:, 1], lr_m.predict_proba(Z[te])[:, 1]),
     "XGBoost (m17)": (gb.predict_proba(X[va])[:, 1], gb.predict_proba(X[te])[:, 1]),
     "Keras MLP (seed 0)": (p_E_seeds[0], p_F_seeds[0]),
     "Keras MLP, 3-seed ensemble": (p_E_ens, p_F_ens)}
yE, yF = y[va], y[te]
grid_t = np.linspace(0.01, 0.6, 120)
def screen(p, y_, t):
    rej = p >= t
    return {"capture": rej[y_ == 1].mean(), "overkill": int((rej & (y_ == 0)).sum()), "escapes": int((~rej & (y_ == 1)).sum())}
rows = []
for name, (pE, pF) in P.items():
    cost_E = [20 * np.sum((pE < t) & (yE == 1)) + np.sum((pE >= t) & (yE == 0)) for t in grid_t]
    t_E = grid_t[int(np.argmin(cost_E))]
    s = screen(pF, yF, t_E)
    rows.append({"model": name, "lot-F AUC": roc_auc_score(yF, pF), "lot-F AP": average_precision_score(yF, pF),
                 "threshold (from lot E)": t_E, "capture": s["capture"], "overkill": s["overkill"],
                 "escapes": s["escapes"], "cost 20*esc + ovk": 20 * s["escapes"] + s["overkill"]})
bench = pd.DataFrame(rows).set_index("model")
display(bench.round(3))
print(f"lot F: {len(yF)} dies, {yF.sum()} FT fails; rejecting nothing costs {20 * yF.sum()}")
check("XGBoost ranks lot F at least as well as the single MLP (the usual tabular result)",
      bool(bench.loc["XGBoost (m17)", "lot-F AUC"] >= bench.loc["Keras MLP (seed 0)", "lot-F AUC"] - 0.01), True)
check("the MLP beats the linear baseline (the truth is non-linear)",
      bool(bench.loc["Keras MLP (seed 0)", "lot-F AUC"] > bench.loc["logistic regression", "lot-F AUC"] + 0.05), True)
"""),
code(r"""
fig, ax = new_figure("Lot F: ROC curves on the same split", "false-positive rate (overkill share)", "true-positive rate (capture)", figsize=(6, 5.5))
for name, (_, pF) in P.items():
    order = np.argsort(-pF)
    tp = np.cumsum(yF[order]) / yF.sum()
    fp = np.cumsum(1 - yF[order]) / (1 - yF).sum()
    ax.plot(np.r_[0, fp], np.r_[0, tp], label=f"{name} (AUC {roc_auc_score(yF, pF):.3f})")
ax.plot([0, 1], [0, 1], "k:", lw=1)
ax.legend(fontsize=8, loc="lower right")
plt.show()
"""),
md(r"""
**Reading the result.**
- The linear baseline is far behind: the truth has a U-shaped window, an interaction and a step, which a linear model cannot express.
- **XGBoost wins** on AUC on this table of about 2000 training dies with 10 columns (4 of them pure noise and one lot identifier), as Part 1 predicts: the Idd step and the noise columns suit trees. The MLP comes within a few hundredths, and the seed ensemble closes part of the gap at three times the training cost.
- The screening rows at the lot-E threshold translate the ranking into money: compare overkill and escapes, not only AUC. AUC summarises the whole ranking, the cost judges one operating point, and they need not agree: at its lot-E threshold an MLP can show a similar or even lower cost on lot F than XGBoost although its AUC is lower (the thresholds differ, and lot E chose them). The differences on one lot of about 500 dies and 40 fails are a handful of dies: repeat over several held-out lots (leave-one-lot-out, m17 Part 8) before concluding anything finer than "boosting is at least as good here".
- When would the MLP be the better choice? Many more dies (100 k+), many high-cardinality categories (6.2), or inputs that are not a table (wafer maps, m33; time series, m34), where a single network can combine everything.
**What this result does and does not support.** It supports "on the m17 WS->FT split, a tuned gradient-boosted model is at least as good as a regularised Keras MLP, at a fraction of the tuning effort and with no scaling or seed variance". It does **not** support "neural networks never work on tabular test data" (the embedding result of 6.2 and large-data cases differ), or a production threshold from one lot.
### Summary
- Trees fit steps, ignore useless columns and respect column meaning; MLPs are smooth and rotation-invariant: on small and medium tables boosting is the default, the MLP the challenger.
- An MLP needs standardised (and logged / clipped) inputs; batch normalisation $\gamma\frac{x-\mu_B}{\sqrt{\sigma^2_B+\varepsilon}}+\beta$ with running statistics, inverted dropout $h\,\text{mask}/(1-r)$ and early stopping make it trainable and regularised.
- An embedding is one-hot times a matrix computed as a lookup; with $d \ll k$ it shares strength between levels and learns a meaningful space (probe cards).
- Benchmark honestly: same split as the tree model, threshold from the validation lot, AUC plus overkill and escapes, spread over seeds.
Now open `assignment.ipynb`.
""")]
# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = r"""
import os
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from dslearn.data import ws_ft_ensemble
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m40_tabular_dl")
tf.config.experimental.enable_tensor_float_32_execution(False)
print("GPUs:", tf.config.list_physical_devices("GPU"))
FEATS = ["vref_ws_mv", "vref_dup_mv", "ileak_ws_na", "vos_ws_uv", "idd_ws_ma", "chuck_temp_c",
         "noise_1", "noise_2", "noise_3", "noise_4"]
df = ws_ft_ensemble(n=2500, fail_rate=0.08, seed=11)
X = df[FEATS].to_numpy(float)
y = df["ft_fail"].to_numpy()
lots = df["lot"].to_numpy()
tr, va, te = lots <= "D", lots == "E", lots == "F"
rng = np.random.default_rng(0)
B = rng.normal(2.0, 3.0, size=(32, 6))          # one mini-batch of 32 pre-activations for 6 units
print(X.shape, "train dies:", tr.sum())
"""
TASKS = [
    (r"""**Task 1 (standardise with training statistics).** Store `mu`, `sd` = column means and population sds (`np.std`, ddof 0) of `X[tr]`, and `Z = (X - mu) / sd` for all dies.""",
     "mu = None  # YOUR CODE HERE\nsd = None\nZ = None",
     "mu = X[tr].mean(0)\nsd = X[tr].std(0)\nZ = (X - mu) / sd",
     r"""check_array("T1 mu", mu, X[tr].mean(0), tol=1e-9)
check_array("T1 Z", Z, (X - X[tr].mean(0)) / X[tr].std(0), tol=1e-9)
check_array("T1 Z[tr] has sd 1", Z[tr].std(0), np.ones(len(FEATS)), tol=1e-9)"""),
    (r"""**Task 2 (batch norm, training mode).** Write `bn_train(x, gamma, beta, eps)` for a batch `x` (rows = dies, columns = units): normalise every column with its batch mean and **biased** batch variance, then scale and shift.""",
     "def bn_train(x, gamma, beta, eps=1e-3):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def bn_train(x, gamma, beta, eps=1e-3):\n    return gamma * (x - x.mean(0)) / np.sqrt(x.var(0) + eps) + beta",
     r"""_g, _b = np.linspace(0.5, 1.5, 6), np.linspace(-1, 1, 6)
_bn = tf.keras.layers.BatchNormalization(epsilon=1e-3)
_bn.build((None, 6))
_bn.set_weights([_g.astype(np.float32), _b.astype(np.float32), np.zeros(6, np.float32), np.ones(6, np.float32)])
check_array("T2 bn_train = Keras BatchNormalization(training=True)", bn_train(B, _g, _b), _bn(B.astype(np.float32), training=True).numpy(), tol=1e-4)
check_array("T2 output columns have mean beta", bn_train(B, _g, _b).mean(0), _b, tol=1e-9)"""),
    (r"""**Task 3 (batch norm, inference mode).** Write `bn_infer(x, gamma, beta, mov_mean, mov_var, eps)` that uses the running statistics instead of the batch statistics.""",
     "def bn_infer(x, gamma, beta, mov_mean, mov_var, eps=1e-3):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def bn_infer(x, gamma, beta, mov_mean, mov_var, eps=1e-3):\n    return gamma * (x - mov_mean) / np.sqrt(mov_var + eps) + beta",
     r"""_mm, _mv = np.linspace(1, 3, 6), np.linspace(4, 9, 6)
_bn2 = tf.keras.layers.BatchNormalization(epsilon=1e-3)
_bn2.build((None, 6))
_bn2.set_weights([a.astype(np.float32) for a in (_g, _b, _mm, _mv)])
check_array("T3 bn_infer = Keras BatchNormalization(training=False)", bn_infer(B, _g, _b, _mm, _mv), _bn2(B.astype(np.float32), training=False).numpy(), tol=1e-4)"""),
    (r"""**Task 4 (running mean).** Starting from `mov = 0`, apply the Keras update $\hat\mu \leftarrow \rho\hat\mu + (1-\rho)\mu_B$ with $\rho = 0.99$ for 200 batches whose batch mean is always 5.0. Store `mov_200` (the result) and `n_99` = the smallest number of batches after which the running mean is within 1 % of 5.0 (i.e. $\ge 4.95$).""",
     "mov_200 = None  # YOUR CODE HERE\nn_99 = None",
     "mov, n_99 = 0.0, None\nfor _t in range(1, 1001):\n    mov = 0.99 * mov + 0.01 * 5.0\n    if _t == 200:\n        mov_200 = mov\n    if n_99 is None and mov >= 4.95:\n        n_99 = _t",
     r"""check("T4 mov_200", mov_200, 5.0 * (1 - 0.99 ** 200), tol=1e-9)
check("T4 n_99", n_99, int(np.ceil(np.log(0.01) / np.log(0.99))))"""),
    (r"""**Task 5 (inverted dropout).** Write `dropout_apply(h, mask, rate)` returning $h\odot\text{mask}/(1-r)$ (mask is 0/1). Then store `mean_ratio` = `dropout_apply(H, M, 0.3).mean() / H.mean()` for the given `H` and random `M` (it should be close to 1).""",
     "H = np.abs(np.random.default_rng(3).normal(size=(5000, 8))) + 1\nM = (np.random.default_rng(4).uniform(size=H.shape) > 0.3).astype(float)\ndef dropout_apply(h, mask, rate):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nmean_ratio = None",
     "H = np.abs(np.random.default_rng(3).normal(size=(5000, 8))) + 1\nM = (np.random.default_rng(4).uniform(size=H.shape) > 0.3).astype(float)\ndef dropout_apply(h, mask, rate):\n    return h * mask / (1 - rate)\n\n\nmean_ratio = dropout_apply(H, M, 0.3).mean() / H.mean()",
     r"""check_function("T5 dropout_apply", dropout_apply, [((np.array([1.0, 2.0, 3.0]), np.array([1.0, 0.0, 1.0]), 0.5), np.array([2.0, 0.0, 6.0]))])
check("T5 mean_ratio close to 1", mean_ratio, 1.0, tol=0.02)"""),
    (r"""**Task 6 (embedding = one-hot times E).** For the Keras layer `emb` below and the integer codes `cc`, store `E` = its weight matrix and `via_onehot` = `one_hot(cc) @ E` computed with NumPy. It must equal `emb(cc)`.""",
     "tf.keras.utils.set_random_seed(0)\nemb = tf.keras.layers.Embedding(13, 4)\ncc = np.array([0, 3, 3, 12, 7])\n_ = emb(cc)\nE = None  # YOUR CODE HERE\nvia_onehot = None",
     "tf.keras.utils.set_random_seed(0)\nemb = tf.keras.layers.Embedding(13, 4)\ncc = np.array([0, 3, 3, 12, 7])\n_ = emb(cc)\nE = emb.get_weights()[0]\nvia_onehot = np.eye(13)[cc] @ E",
     r"""check_array("T6 via_onehot = Embedding lookup", via_onehot, emb(cc).numpy(), tol=1e-6)
check("T6 E shape", tuple(E.shape), (13, 4))"""),
    (r"""**Task 7 (embedding size rule).** Write `emb_dim(k)` = $\min(50, \lceil (k+1)/2\rceil)$ for a column with $k$ levels (plus one unknown code).""",
     "def emb_dim(k):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def emb_dim(k):\n    return int(min(50, int(np.ceil((k + 1) / 2))))",
     r"""check_function("T7 emb_dim", emb_dim, [(3, 2), (4, 3), (24, 13), (200, 50), (1, 1)])"""),
    (r"""**Task 8 (parameter count).** A column with $k = 200$ levels (+1 unknown code) feeds a Dense layer of $h = 64$ units (with bias). Store `n_onehot` = weights of one-hot (width $k+1$) into Dense(64), and `n_embed` = weights of Embedding($k+1$, `emb_dim(200)`) followed by Dense(64) on the embedding output. Check them against Keras `count_params()`.""",
     "n_onehot = None  # YOUR CODE HERE\nn_embed = None",
     "n_onehot = 201 * 64 + 64\n_d = emb_dim(200)\nn_embed = 201 * _d + _d * 64 + 64",
     r"""_m1 = tf.keras.Sequential([tf.keras.Input((201,)), tf.keras.layers.Dense(64)])
_m2 = tf.keras.Sequential([tf.keras.Input((1,), dtype="int32"), tf.keras.layers.Embedding(201, 50), tf.keras.layers.Flatten(), tf.keras.layers.Dense(64)])
check("T8 n_onehot", n_onehot, _m1.count_params())
check("T8 n_embed", n_embed, _m2.count_params())"""),
    (r"""**Task 9 (screening metrics).** Write `screen(p, y, t)` returning a tuple `(capture, overkill, escapes)`: capture = share of fails with $p \ge t$; overkill = number of good dies with $p \ge t$; escapes = number of fails with $p < t$.""",
     "def screen(p, y, t):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def screen(p, y, t):\n    rej = p >= t\n    return (float(rej[y == 1].mean()), int((rej & (y == 0)).sum()), int((~rej & (y == 1)).sum()))",
     r"""_p = np.array([0.9, 0.2, 0.6, 0.1, 0.7]); _y = np.array([1, 1, 0, 0, 1])
_r = screen(_p, _y, 0.5)
check("T9 capture", _r[0], 2 / 3)
check("T9 overkill", _r[1], 1)
check("T9 escapes", _r[2], 1)"""),
    (r"""**Task 10 (gradient-boosting benchmark, threshold from lot E).** Fit `gb = xgb.XGBClassifier(n_estimators=150, learning_rate=0.05, max_depth=3, tree_method="hist", random_state=0)` on `X[tr]`. On lot E choose `t_E` = the threshold in `np.linspace(0.01, 0.6, 60)` with the lowest cost $20\,n_{\text{esc}} + n_{\text{ovk}}$ (first if tied). Store `auc_F` (lot-F AUC) and `overkill_F`, `escapes_F` at `t_E` on lot F (use your `screen`).""",
     "t_E = None  # YOUR CODE HERE\nauc_F = None\noverkill_F = None\nescapes_F = None",
     "gb = xgb.XGBClassifier(n_estimators=150, learning_rate=0.05, max_depth=3, tree_method='hist', random_state=0).fit(X[tr], y[tr])\n_pE, _pF = gb.predict_proba(X[va])[:, 1], gb.predict_proba(X[te])[:, 1]\n_grid = np.linspace(0.01, 0.6, 60)\n_cost = [20 * screen(_pE, y[va], t)[2] + screen(_pE, y[va], t)[1] for t in _grid]\nt_E = _grid[int(np.argmin(_cost))]\nauc_F = roc_auc_score(y[te], _pF)\n_, overkill_F, escapes_F = screen(_pF, y[te], t_E)",
     r"""_gb = xgb.XGBClassifier(n_estimators=150, learning_rate=0.05, max_depth=3, tree_method="hist", random_state=0).fit(X[tr], y[tr])
_pe, _pf = _gb.predict_proba(X[va])[:, 1], _gb.predict_proba(X[te])[:, 1]
_gr = np.linspace(0.01, 0.6, 60)
_c = [20 * np.sum((_pe < t) & (y[va] == 1)) + np.sum((_pe >= t) & (y[va] == 0)) for t in _gr]
_t = _gr[int(np.argmin(_c))]
check("T10 t_E", t_E, _t, tol=1e-9)
check("T10 auc_F", auc_F, roc_auc_score(y[te], _pf), tol=1e-6)
check("T10 overkill_F", overkill_F, int(np.sum((_pf >= _t) & (y[te] == 0))))
check("T10 escapes_F", escapes_F, int(np.sum((_pf < _t) & (y[te] == 1))))"""),
    (r"""**Task 11 (interpretation).** Answer with `True` / `False`:
- `trees_need_scaling`: does a gradient-boosted tree model need standardised inputs?
- `embedding_is_onehot_linear`: is an embedding layer equivalent to a one-hot input followed by a linear layer without bias?
- `bn_uses_batch_stats_at_inference`: does Keras batch normalisation use the current batch's mean and variance at inference?
- `report_threshold_from_test`: is it fair to choose the screening threshold on the test lot and report its overkill on the same lot?""",
     "trees_need_scaling = None  # YOUR CODE HERE\nembedding_is_onehot_linear = None\nbn_uses_batch_stats_at_inference = None\nreport_threshold_from_test = None",
     "trees_need_scaling = False\nembedding_is_onehot_linear = True\nbn_uses_batch_stats_at_inference = False\nreport_threshold_from_test = False",
     r"""check("T11 trees_need_scaling", trees_need_scaling, False)
check("T11 embedding_is_onehot_linear", embedding_is_onehot_linear, True)
check("T11 bn_uses_batch_stats_at_inference", bn_uses_batch_stats_at_inference, False)
check("T11 report_threshold_from_test", report_threshold_from_test, False)"""),
]
def build(kind: str):
    head = (f"# m40 Deep learning for tabular data: {kind}\n\n"
            "Data: `ws_ft_ensemble(n=2500, fail_rate=0.08, seed=11)` (the m17 WS->FT table; train lots A-D, "
            "validation lot E, test lot F) and a mini-batch `B` of pre-activations. "
            "Write your code in the cells marked `# YOUR CODE HERE`, then run the check cell below it. "
            "Tasks build on each other: run them in order.")
    cells = [md(head), code(SETUP_ASSIGN)]
    for text, blank, answer, chk in TASKS:
        cells += [md(text), code(answer if kind == "solution" else blank), code(chk)]
    cells.append(code("summary()"))
    return new_notebook(cells=cells, metadata=KERNEL)
def compute_assets() -> None:
    """Train the Part 8 benchmark once and save lot-E / lot-F probabilities for the Streamlit page."""
    import os
    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import numpy as np
    import tensorflow as tf
    import xgboost as xgb
    from sklearn.linear_model import LogisticRegression
    from dslearn.data import ws_ft_ensemble
    tf.config.experimental.enable_tensor_float_32_execution(False)
    ns = {"tf": tf, "np": np}
    exec(MLP_CODE, ns)
    df = ws_ft_ensemble(n=3000, fail_rate=0.08, seed=0)
    X = df[ns["FEATS"]].to_numpy(float)
    y = df["ft_fail"].to_numpy()
    lots = df["lot"].to_numpy()
    tr, va, te = lots <= "D", lots == "E", lots == "F"
    Z = (X - X[tr].mean(0)) / X[tr].std(0)
    gb = xgb.XGBClassifier(n_estimators=1000, learning_rate=0.05, max_depth=3, subsample=0.8, colsample_bytree=0.8,
                           tree_method="hist", early_stopping_rounds=50, eval_metric="logloss", random_state=0)
    gb.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
    lr = LogisticRegression(max_iter=2000).fit(Z[tr], y[tr])
    pe, pf = [], []
    for seed in range(3):
        m = ns["make_mlp"](X.shape[1], seed=seed)
        ns["fit_mlp"](m, Z[tr], y[tr], Z[va], y[va])
        pe.append(m.predict(Z[va], verbose=0)[:, 0])
        pf.append(m.predict(Z[te], verbose=0)[:, 0])
    models = {"logistic regression": (lr.predict_proba(Z[va])[:, 1], lr.predict_proba(Z[te])[:, 1]),
              "XGBoost (m17)": (gb.predict_proba(X[va])[:, 1], gb.predict_proba(X[te])[:, 1]),
              "Keras MLP (seed 0)": (pe[0], pf[0]),
              "Keras MLP, 3-seed ensemble": (np.mean(pe, 0), np.mean(pf, 0))}
    out = {"y_E": y[va].tolist(), "y_F": y[te].tolist(), "device": str(tf.config.list_physical_devices("GPU")),
           "models": {k: {"p_E": np.round(a, 6).tolist(), "p_F": np.round(b, 6).tolist()} for k, (a, b) in models.items()}}
    (OUT / "assets").mkdir(parents=True, exist_ok=True)
    (OUT / "assets" / "benchmark.json").write_text(json.dumps(out))
    print("wrote assets/benchmark.json")
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    nbformat.write(new_notebook(cells=LESSON, metadata=KERNEL), OUT / "lesson.ipynb")
    nbformat.write(build("assignment"), OUT / "assignment.ipynb")
    nbformat.write(build("solution"), OUT / "solution.ipynb")
    print("wrote", sorted(p.name for p in OUT.glob("*.ipynb")))
    if "--no-assets" not in sys.argv:
        compute_assets()
if __name__ == "__main__":
    main()
