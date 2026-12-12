"""Generate the m35 attention & transformers notebooks (lesson, assignment, solution) and the page assets.
Run: PATH=~/miniforge3/envs/ds_learning/bin:$PATH python scripts/make_m35.py   (add --no-assets to skip training)
Idempotent: overwrites the three notebooks and assets/m35_attention.npz in
modules/b5_deep_learning/m35_attention_transformers/.
Follows the 8-part model template (course/module_template.md), same structure as make_m22.py.
"""
import os
import sys
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "modules" / "b5_deep_learning" / "m35_attention_transformers"
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}
def md(text: str):
    return new_markdown_cell(text.strip("\n"))
def code(text: str):
    return new_code_cell(text.strip("\n"))
SETUP_LESSON = r"""
import os
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")   # share the GPU with other notebooks
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import keras
from dslearn.data_m35_m36 import STEP_NAMES, test_step_sequences, toy_qkv
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m35_attention_transformers")
use_style()
np.set_printoptions(precision=4, suppress=True)
tf.config.experimental.enable_tensor_float_32_execution(False)   # exact float32 matmuls for the NumPy-vs-Keras checks
gpus = tf.config.list_physical_devices("GPU")
print("TensorFlow", tf.__version__, "| GPUs:", gpus)
"""
LESSON = []
# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m35 Attention & Transformers: lesson
**Question the model answers:** *"In a sequence (the test steps of one unit, the samples of a waveform, the wafers of a lot), which other elements should each element look at to decide what it means, and how much weight should each one get?"*
An RNN (m34) carries information along the sequence one step at a time, so step 15 only hears about step 2 through 13 hand-overs. **Attention** lets every step look at every other step directly and take a weighted average of what it finds. The weights are computed from the data itself (a *content-based lookup*), so the same layer can attend to "the trim step" whether it ran at step 3 or step 11. A **transformer** stacks attention with a small per-step MLP, residual connections and layer normalisation.
| Part | Content |
|---|---|
| 1 | How it thinks: a soft dictionary lookup (query, key, value) |
| 2 | The math: scaled dot-product attention, why $\sqrt{d}$, softmax Jacobian and backprop, masking, multi-head attention, positional encoding, the transformer block, parameter count and cost |
| 3 | Build it from scratch (NumPy): attention, masks, gradients (finite differences + `tf.GradientTape`), multi-head attention matched to `keras.layers.MultiHeadAttention` with identical weights, layer norm, a full block |
| 4 | Statistics: attention as a kernel smoother, permutation equivariance, entropy of the weights, attention is not explanation |
| 5 | Data: sequence shape, scaling, padding masks, length |
| 6 | Library: Keras `MultiHeadAttention`, `LayerNormalization`, every parameter; a small transformer trained on the GPU |
| 7 | Failure modes with checks: no positional encoding, no $\sqrt{d}$, causal-mask leakage, reading too much into attention maps, $O(T^2)$ cost |
| 8 | Apply to test data: classify trim overshoot from test-step sequences, attention maps, graded assignment |
**Prerequisites:** m01 (matrix products), m02 (chain rule, Jacobians), m06 (softmax, cross-entropy, entropy), m31 (backprop), m34 (sequence models).
**References used in this module**
- The course library search (Goodfellow, Bengio & Courville, *Deep Learning*) returned only its autoencoder / VAE sections (used in m36), none on attention. The attention material follows Vaswani et al. 2017, *Attention is all you need*, sections 3.2-3.5 (not held in the library); every derivation below is self-contained and checked numerically against TensorFlow.
"""),
code(SETUP_LESSON)]
# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks: a soft dictionary lookup
A Python dictionary returns the value whose key **exactly** matches the query. Attention returns a **blend** of all values, weighted by how well each key matches the query:
- every step $j$ offers a **key** $k_j$ ("what I contain") and a **value** $v_j$ ("what I hand over");
- every step $i$ asks with a **query** $q_i$ ("what I am looking for");
- similarity = dot product $q_i^\top k_j$; softmax turns the similarities of one query into weights that sum to 1;
- output of step $i$ = weighted average of the values.
In a test flow: the "post-trim re-measure" step asks *"where is the trim step?"*, the trim step's key says *"I am the trim step"*, and the re-measure step copies the trim reading so it can compare it with its own. Queries, keys and values are all learned linear maps of the step's features.
Below: 6 steps with random 4-d queries and keys; each row of the heatmap is one query's weights.
"""),
code(r"""
Qt, Kt, Vt = toy_qkv(T=6, d=4, seed=0)
S = Qt @ Kt.T / np.sqrt(4)
A = np.exp(S - S.max(1, keepdims=True))
A /= A.sum(1, keepdims=True)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
im = axes[0].imshow(S, cmap="RdBu_r", vmin=-3, vmax=3)
axes[0].set(title=r"scores $q_i^\top k_j/\sqrt{d}$", xlabel="key j", ylabel="query i")
plt.colorbar(im, ax=axes[0])
im = axes[1].imshow(A, cmap="viridis", vmin=0, vmax=1)
axes[1].set(title="attention weights (each row sums to 1)", xlabel="key j", ylabel="query i")
plt.colorbar(im, ax=axes[1])
plt.tight_layout()
plt.show()
print("row sums:", A.sum(1).round(6))
""")]
# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math, step by step
**Notation.** A sequence of $T$ steps, each a row of $X \in \mathbb{R}^{T\times d_{\text{model}}}$. Learned matrices $W_Q, W_K \in \mathbb{R}^{d_{\text{model}}\times d_k}$, $W_V \in \mathbb{R}^{d_{\text{model}}\times d_v}$ give
$$Q = XW_Q,\qquad K = XW_K,\qquad V = XW_V .$$
### 2.1 Scaled dot-product attention
$$S = \frac{QK^\top}{\sqrt{d_k}} \in \mathbb{R}^{T\times T},\qquad A_{ij} = \operatorname{softmax}_j(S_{ij}) = \frac{e^{S_{ij}}}{\sum_{l} e^{S_{il}}},\qquad O = AV .$$
Row $i$ of $A$ is a probability distribution over the keys; row $i$ of $O$ is the expected value $\sum_j A_{ij} v_j$.
**Numerical stability.** $\operatorname{softmax}(s) = \operatorname{softmax}(s - c)$ for any constant $c$ (the $e^{-c}$ cancels), so subtract the row maximum before exponentiating; otherwise $e^{S}$ overflows for scores above about 709 (float64) or 88 (float32).
### 2.2 Why divide by $\sqrt{d_k}$
Assume the entries of $q$ and $k$ are independent with mean 0 and variance 1 (what a good initialisation and layer norm give). The score is a sum of $d_k$ products:
$$q^\top k = \sum_{m=1}^{d_k} q_m k_m,\qquad \mathbb E[q_m k_m] = 0,\qquad \operatorname{Var}(q_m k_m) = \mathbb E[q_m^2]\,\mathbb E[k_m^2] = 1 .$$
Independent terms add their variances, so
$$\operatorname{Var}(q^\top k) = d_k,\qquad \operatorname{sd}(q^\top k) = \sqrt{d_k}.$$
With $d_k = 64$ the raw scores have an sd of 8. Softmax of numbers that far apart is almost one-hot, and its gradient vanishes. The softmax Jacobian (m06) is
$$\frac{\partial A_{i j}}{\partial S_{i l}} = A_{ij}(\delta_{jl} - A_{il}) .$$
If $A_{i\cdot}$ is one-hot, every entry is $1\cdot(1-1)$ or $0$: **no gradient flows** and the query/key weights stop learning. Dividing by $\sqrt{d_k}$ brings the score variance back to 1, whatever the head size, so the softmax stays in its sensitive range. (It is a fixed temperature $\tau = \sqrt{d_k}$.)
### 2.3 Backpropagation through attention
Take any loss $L$ and write the upstream gradient $G = \partial L/\partial O$ ($T\times d_v$). From $O = AV$:
$$\frac{\partial L}{\partial V} = A^\top G,\qquad \frac{\partial L}{\partial A} = G V^\top .$$
Through the row-wise softmax, with $dA = \partial L/\partial A$ (chain rule with the Jacobian of 2.2):
$$\frac{\partial L}{\partial S_{il}} = \sum_j dA_{ij} A_{ij}(\delta_{jl} - A_{il}) = A_{il}\Big(dA_{il} - \sum_j dA_{ij}A_{ij}\Big).$$
In matrix form $dS = A \odot \big(dA - \operatorname{rowsum}(dA\odot A)\big)$. Finally $S = QK^\top/\sqrt{d_k}$ gives
$$\frac{\partial L}{\partial Q} = \frac{dS\,K}{\sqrt{d_k}},\qquad \frac{\partial L}{\partial K} = \frac{dS^\top Q}{\sqrt{d_k}} .$$
### 2.4 Masking
A mask $M_{ij}\in\{0,1\}$ says whether query $i$ may look at key $j$. Implement it by setting the forbidden scores to $-\infty$ (in practice a large negative number) **before** the softmax:
$$\tilde S_{ij} = \begin{cases} S_{ij} & M_{ij}=1\\ -\infty & M_{ij}=0\end{cases}\qquad\Rightarrow\qquad A_{ij} = 0 \text{ where } M_{ij}=0 .$$
- **Padding mask**: sequences of different length are padded to $T$; padded keys must get zero weight.
- **Causal (look-ahead) mask**: $M_{ij} = 1$ only for $j \le i$ (lower triangle). Step $i$ then depends only on steps $1..i$: needed for forecasting or for any on-line decision while the test is still running.
### 2.5 Multi-head attention
One head produces one weighting per query. With $h$ heads, each with its own $W_Q^{(r)}, W_K^{(r)}, W_V^{(r)}$ of width $d_k = d_{\text{model}}/h$, the layer can look for several things at once (head 1 finds the trim step, head 2 the neighbouring step). The heads are concatenated and mixed by $W_O$:
$$\operatorname{head}_r = \operatorname{softmax}\!\Big(\frac{XW_Q^{(r)}(XW_K^{(r)})^\top}{\sqrt{d_k}}\Big)XW_V^{(r)},\qquad \operatorname{MHA}(X) = [\operatorname{head}_1,\dots,\operatorname{head}_h]\,W_O + b_O .$$
Keras stores the projections as tensors: query kernel $W_Q$ of shape $(d_{\text{model}}, h, d_k)$ and bias $(h, d_k)$, the same for key and value, and output kernel $(h, d_v, d_{\text{model}})$ with bias $(d_{\text{model}})$. **Parameter count** (Keras, with biases):
$$P = 3\,(d_{\text{model}} h d_k + h d_k) + h d_v d_{\text{model}} + d_{\text{model}} \;=\; 4d_{\text{model}}^2 + 4d_{\text{model}}\ \text{ when } hd_k = hd_v = d_{\text{model}} .$$
### 2.6 Positional encoding
Attention is a weighted **set** operation: if you shuffle the steps, the outputs are shuffled the same way (permutation equivariance, checked in Part 4). To know *where* a step is, add a position signal to its features. The sinusoidal encoding for position $p$ and channel pair $m$ is
$$PE_{p,2m} = \sin\!\big(p\,\omega_m\big),\qquad PE_{p,2m+1} = \cos\!\big(p\,\omega_m\big),\qquad \omega_m = 10000^{-2m/d_{\text{model}}} .$$
Each pair is a clock hand turning at its own speed. By the angle-addition formulas,
$$\begin{pmatrix}\sin((p+k)\omega)\\ \cos((p+k)\omega)\end{pmatrix} = \begin{pmatrix}\cos k\omega & \sin k\omega\\ -\sin k\omega & \cos k\omega\end{pmatrix}\begin{pmatrix}\sin p\omega\\ \cos p\omega\end{pmatrix},$$
so the encoding of position $p+k$ is a **fixed rotation** of the encoding of $p$ (it depends only on the offset $k$), and $PE_p^\top PE_{p+k} = \sum_m \cos(k\omega_m)$ depends only on $k$. A linear query/key map can therefore learn "look one step back". Learned position embeddings (a trainable $T\times d$ table) are the common alternative.
### 2.7 The transformer block
With layer normalisation (per step, over the $d$ features, $\epsilon$ for stability, learned $\gamma, \beta$)
$$\operatorname{LN}(x) = \gamma\odot\frac{x - \bar x}{\sqrt{\sigma_x^2 + \epsilon}} + \beta,$$
the classic (post-LN) block is
$$H = \operatorname{LN}\big(X + \operatorname{MHA}(X)\big),\qquad Y = \operatorname{LN}\big(H + \operatorname{FFN}(H)\big),\qquad \operatorname{FFN}(h) = \operatorname{ReLU}(hW_1 + b_1)W_2 + b_2 .$$
The **residual** $X + \dots$ keeps an identity path, so gradients reach early layers (m32); layer norm keeps each step's features at a fixed scale, which is the assumption behind 2.2. Pre-LN ($X + \operatorname{MHA}(\operatorname{LN}(X))$) trains more stably for deep stacks.
### 2.8 Cost
$S$ has $T^2$ entries: time and memory $O(T^2 d)$. For 16 test steps that is nothing; for a 100 000-sample waveform it is impossible, so long signals are cut into patches (segments) first.
""")]
# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy only), then match Keras
### 3.1 Softmax, attention and masks
"""),
code(r"""
def softmax(S, axis=-1):
    S = S - S.max(axis=axis, keepdims=True)            # stability shift (2.1)
    E = np.exp(S)
    return E / E.sum(axis=axis, keepdims=True)
def attention(Q, K, V, mask=None):
    # Q (..., T, d), K (..., S, d), V (..., S, dv); mask (T, S) of 1 = allowed
    d = Q.shape[-1]
    S = Q @ np.swapaxes(K, -1, -2) / np.sqrt(d)
    if mask is not None:
        S = np.where(mask.astype(bool), S, -1e9)
    A = softmax(S)
    return A @ V, A
def causal_mask(T):
    return np.tril(np.ones((T, T), dtype=bool))
O, A = attention(Qt, Kt, Vt)
check_array("rows of A sum to 1", A.sum(1), np.ones(6), tol=1e-12)
check("softmax survives huge scores", bool(np.isfinite(softmax(np.array([1000.0, 999.0]))).all()), True)
Oc, Ac = attention(Qt, Kt, Vt, mask=causal_mask(6))
check("causal mask: no weight on future keys", float(np.triu(Ac, 1).sum()), 0.0, tol=1e-12)
check_array("causal output of step 0 = value of step 0", Oc[0], Vt[0], tol=1e-12)
print(Ac.round(3))
"""),
md(r"""
### 3.2 Why $\sqrt{d_k}$: score variance and softmax saturation
Draw random unit-variance queries and keys for several head sizes and measure (a) the variance of the raw score, (b) the average largest attention weight of a 16-key softmax with and without scaling, (c) the size of the softmax gradient.
"""),
code(r"""
rng = np.random.default_rng(0)
rows = []
for d in [4, 16, 64, 256]:
    q = rng.normal(size=(4000, 16, d)); k = rng.normal(size=(4000, 16, d))
    raw = (q * k).sum(-1)                               # 4000 queries x 16 keys (one key per slot)
    A_raw, A_sc = softmax(raw), softmax(raw / np.sqrt(d))
    # mean Frobenius norm of the softmax Jacobian diag(a) - a a^T
    def jac_norm(Am):
        return np.mean(np.sqrt(((Am[:, :, None] * (np.eye(16) - Am[:, None, :])) ** 2).sum((1, 2))))
    rows.append({"d_k": d, "Var(q.k)": raw.var(), "max weight raw": A_raw.max(1).mean(),
                 "max weight scaled": A_sc.max(1).mean(), "|Jacobian| raw": jac_norm(A_raw),
                 "|Jacobian| scaled": jac_norm(A_sc)})
tab = pd.DataFrame(rows)
display(tab.round(3))
check("Var(q.k) is close to d_k for d_k = 64", tab.loc[2, "Var(q.k)"], 64.0, tol=0.05)
check("scaling keeps softmax un-saturated at d_k = 256", bool(tab.loc[3, "max weight scaled"] < 0.6), True)
check("without scaling the gradient collapses at d_k = 256", bool(tab.loc[3, "|Jacobian| raw"] < 0.5 * tab.loc[3, "|Jacobian| scaled"]), True)
"""),
md(r"""
Without the $\sqrt{d_k}$ the largest weight approaches 1 (a hard, random-looking choice) and the Jacobian shrinks as the head gets wider; with it, both stay the same for every $d_k$.
### 3.3 Backprop through attention: derivation (2.3) vs finite differences vs `tf.GradientTape`
Loss $L = \sum O \odot G$ for a fixed random $G$, so $\partial L/\partial O = G$.
"""),
code(r"""
def attention_backward(Q, K, V, G):
    d = Q.shape[-1]
    _, A = attention(Q, K, V)
    dV = A.T @ G
    dA = G @ V.T
    dS = A * (dA - (dA * A).sum(1, keepdims=True))
    return dS @ K / np.sqrt(d), dS.T @ Q / np.sqrt(d), dV
G = np.random.default_rng(1).normal(size=Vt.shape)
dQ, dK, dV = attention_backward(Qt, Kt, Vt, G)
def loss_np(Q, K, V):
    return float((attention(Q, K, V)[0] * G).sum())
def fd_grad(f, M, eps=1e-6):
    g = np.zeros_like(M)
    for idx in np.ndindex(M.shape):
        Mp, Mm = M.copy(), M.copy()
        Mp[idx] += eps; Mm[idx] -= eps
        g[idx] = (f(Mp) - f(Mm)) / (2 * eps)
    return g
fdQ = fd_grad(lambda M: loss_np(M, Kt, Vt), Qt)
fdK = fd_grad(lambda M: loss_np(Qt, M, Vt), Kt)
fdV = fd_grad(lambda M: loss_np(Qt, Kt, M), Vt)
rel = lambda a, b: np.abs(a - b).max() / np.abs(b).max()
print(f"max relative error vs finite differences: dQ {rel(dQ, fdQ):.2e}, dK {rel(dK, fdK):.2e}, dV {rel(dV, fdV):.2e}")
check("dQ = finite differences", rel(dQ, fdQ) < 1e-7, True)
check("dK = finite differences", rel(dK, fdK) < 1e-7, True)
check("dV = finite differences", rel(dV, fdV) < 1e-7, True)
q_, k_, v_ = (tf.Variable(M, dtype=tf.float64) for M in (Qt, Kt, Vt))
with tf.GradientTape() as tape:
    s_ = tf.matmul(q_, k_, transpose_b=True) / np.sqrt(4.0)
    o_ = tf.matmul(tf.nn.softmax(s_, axis=-1), v_)
    l_ = tf.reduce_sum(o_ * G)
gq, gk, gv = tape.gradient(l_, [q_, k_, v_])
check_array("dQ = tf.GradientTape", dQ, gq.numpy(), tol=1e-10)
check_array("dK = tf.GradientTape", dK, gk.numpy(), tol=1e-10)
check_array("dV = tf.GradientTape", dV, gv.numpy(), tol=1e-10)
"""),
md(r"""
### 3.4 Multi-head attention matched to `keras.layers.MultiHeadAttention` with identical weights
We create a Keras layer, copy its (random) weights into NumPy, and run our own forward pass with `einsum`, following the shapes in 2.5. Keras computes in float32, so agreement is to about $10^{-6}$. (On recent NVIDIA GPUs TensorFlow uses TF32 matmuls by default, which keep only 10 mantissa bits and give errors near $10^{-3}$; the setup cell switches TF32 off so the comparison is exact to float32.)
"""),
code(r"""
def mha_numpy(x, ws, num_heads, mask=None):
    Wq, bq, Wk, bk, Wv, bv, Wo, bo = ws                 # Keras order: query, key, value, output
    q = np.einsum("btd,dhk->bhtk", x, Wq) + bq[None, :, None, :]
    k = np.einsum("btd,dhk->bhtk", x, Wk) + bk[None, :, None, :]
    v = np.einsum("btd,dhk->bhtk", x, Wv) + bv[None, :, None, :]
    ctx, A = attention(q, k, v, mask=mask)              # (b, h, T, d_k), (b, h, T, T)
    return np.einsum("bhtk,hkd->btd", ctx, Wo) + bo, A
d_model, heads, key_dim, Tn = 8, 2, 4, 6
keras.utils.set_random_seed(0)
mha = keras.layers.MultiHeadAttention(num_heads=heads, key_dim=key_dim)
xb = np.random.default_rng(2).normal(size=(3, Tn, d_model)).astype("float32")
k_out, k_A = mha(xb, xb, return_attention_scores=True)
ws = [w.astype(np.float64) for w in mha.get_weights()]
print([w.shape for w in ws])
ours, ours_A = mha_numpy(xb.astype(np.float64), ws, heads)
err_mha = np.abs(ours - k_out.numpy()).max()
print(f"max |NumPy - Keras| output: {err_mha:.2e}")
check_array("MHA output = Keras", ours, k_out.numpy(), tol=1e-5)
check_array("attention scores = Keras return_attention_scores", ours_A, k_A.numpy(), tol=1e-5)
cm = causal_mask(Tn)
k_out_m = mha(xb, xb, attention_mask=np.broadcast_to(cm, (3, Tn, Tn)))
check_array("MHA with causal mask = Keras attention_mask", mha_numpy(xb.astype(np.float64), ws, heads, mask=cm)[0], k_out_m.numpy(), tol=1e-5)
check("parameter count formula 4d^2 + 4d", mha.count_params(), 4 * d_model ** 2 + 4 * d_model)
"""),
md(r"""
### 3.5 Positional encoding, layer norm and a full transformer block
"""),
code(r"""
def positional_encoding(T, d):
    p = np.arange(T)[:, None]
    w = 10000.0 ** (-2 * np.arange(d // 2) / d)
    PE = np.zeros((T, d))
    PE[:, 0::2] = np.sin(p * w)
    PE[:, 1::2] = np.cos(p * w)
    return PE
PE = positional_encoding(64, 32)
dots = PE @ PE.T
check_array("PE(p).PE(p+k) depends only on k (p = 5 vs p = 30)", dots[5, 5:25], dots[30, 30:50], tol=1e-10)
w0 = 10000.0 ** (-2 * np.arange(16) / 32)
check_array("closed form sum cos(k w)", dots[0, :10], np.array([np.cos(k * w0).sum() for k in range(10)]), tol=1e-10)
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
im = axes[0].imshow(PE.T, aspect="auto", cmap="RdBu_r")
axes[0].set(title="sinusoidal positional encoding", xlabel="position p", ylabel="channel")
plt.colorbar(im, ax=axes[0])
axes[1].plot(dots[20], color="C0")
axes[1].axvline(20, color="C1", ls="--")
axes[1].set(title=r"$PE_{20}^\top PE_p$: peaks at p = 20 and falls off with |offset|", xlabel="position p")
plt.tight_layout()
plt.show()
def layer_norm(x, gamma, beta, eps=1e-3):              # Keras default epsilon = 1e-3
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return gamma * (x - mu) / np.sqrt(var + eps) + beta
ln = keras.layers.LayerNormalization()
ln.build((None, Tn, d_model))
ln.set_weights([np.linspace(0.5, 1.5, d_model).astype("float32"), np.linspace(-0.2, 0.2, d_model).astype("float32")])
g_, b_ = [w.astype(np.float64) for w in ln.get_weights()]
check_array("layer norm = keras LayerNormalization", layer_norm(xb.astype(np.float64), g_, b_), ln(xb).numpy(), tol=1e-5)
"""),
code(r"""
def keras_block(T, d, heads, d_ff, name="blk"):
    inp = keras.Input((T, d))
    a = keras.layers.MultiHeadAttention(heads, d // heads, name=f"{name}_mha")(inp, inp)
    h = keras.layers.LayerNormalization(name=f"{name}_ln1")(inp + a)
    f = keras.layers.Dense(d_ff, activation="relu", name=f"{name}_ff1")(h)
    f = keras.layers.Dense(d, name=f"{name}_ff2")(f)
    out = keras.layers.LayerNormalization(name=f"{name}_ln2")(h + f)
    return keras.Model(inp, out)
def block_numpy(x, model, heads, name="blk"):
    g = lambda nm: [w.astype(np.float64) for w in model.get_layer(nm).get_weights()]
    a, _ = mha_numpy(x, g(f"{name}_mha"), heads)
    h = layer_norm(x + a, *g(f"{name}_ln1"))
    W1, b1 = g(f"{name}_ff1"); W2, b2 = g(f"{name}_ff2")
    f = np.maximum(h @ W1 + b1, 0) @ W2 + b2
    return layer_norm(h + f, *g(f"{name}_ln2"))
keras.utils.set_random_seed(3)
blk = keras_block(Tn, d_model, heads, 16)
err_blk = np.abs(block_numpy(xb.astype(np.float64), blk, heads) - blk(xb).numpy()).max()
print(f"max |NumPy block - Keras block| = {err_blk:.2e}")
check_array("full transformer block = Keras", block_numpy(xb.astype(np.float64), blk, heads), blk(xb).numpy(), tol=1e-5)
""")]
# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. The statistics behind it
### 4.1 Attention is a kernel smoother
Output $o_i = \sum_j A_{ij}v_j$ with $A_{ij}\propto \exp(q_i^\top k_j/\sqrt{d})$ is the **Nadaraya-Watson** estimator (a weighted local average) with an exponential kernel on a learned similarity. When queries and keys are the same normalised vectors, $\exp(q^\top k/\tau) \propto \exp(-\|q-k\|^2/2\tau)$: a Gaussian kernel (m14, m27). The temperature $\sqrt{d_k}$ plays the role of the bandwidth: small = only the nearest key counts, large = flat average.
### 4.2 Permutation equivariance: why positional encoding is needed
Shuffle the steps with a permutation matrix $P$. Then $\operatorname{Attn}(PX) = P\operatorname{Attn}(X)$: the outputs are shuffled the same way and nothing else changes. A transformer without positional information cannot know the order of the test steps.
"""),
code(r"""
perm = np.random.default_rng(4).permutation(Tn)
x1 = xb[:1].astype(np.float64)
out_a, _ = mha_numpy(x1, ws, heads)
out_b, _ = mha_numpy(x1[:, perm], ws, heads)
check_array("Attn(PX) = P Attn(X) (permutation equivariance)", out_b, out_a[:, perm], tol=1e-10)
pe6 = positional_encoding(Tn, d_model)
out_c, _ = mha_numpy(x1 + pe6, ws, heads)
out_d, _ = mha_numpy(x1[:, perm] + pe6, ws, heads)
print("with positional encoding added, the equivariance is broken: max diff =", np.abs(out_d - out_c[:, perm]).max().round(3))
"""),
md(r"""
### 4.3 Entropy of the attention weights
Each row of $A$ is a distribution; its entropy $H_i = -\sum_j A_{ij}\log A_{ij}$ lies between 0 (all weight on one key) and $\log T$ (uniform). It is a quick summary of how focused a head is; a head with $H \approx \log T$ everywhere is just averaging.
### 4.4 Attention weights are not explanations
A large $A_{ij}$ means value $v_j$ was mixed into step $i$; it does not mean step $j$ *caused* the prediction. Values can be small, later layers and the residual path can ignore the mixed-in value, and different weight patterns can give the same output. Use attention maps to form hypotheses, then test them by intervention (change the input at step $j$ and watch the prediction), as in Part 8 and m43.
""")]
# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data: what a transformer needs
| Topic | What to do | Why |
|---|---|---|
| Shape | a 3-D array (units, steps, features); every step a feature vector | attention mixes rows of a matrix |
| Scaling | standardise every feature (fit on training units only) | dot-product scores assume features of order 1 (2.2) |
| Order | add positional encoding (sinusoidal or learned) if order matters | attention alone is order-blind (4.2) |
| Variable length | pad to a fixed $T$ and pass a padding mask; never let padded zeros be attended | otherwise padding steps dilute the averages |
| Categorical step ids | embed them (`keras.layers.Embedding`) instead of one-hot when there are many | compact, learnable similarity between steps |
| Long signals | cut waveforms into patches (e.g. 32 samples each) and treat each patch as a token | cost is $O(T^2)$ |
| Size | transformers are data hungry; for a few hundred units an RNN, CNN or gradient boosting on hand-made features is often better | no built-in locality bias |
| Leakage | split by unit / lot, never by step; for on-line use a causal mask | a step must not see the future it predicts |
Our data: `test_step_sequences` gives 16 steps x 2 channels (standardised reading, trim-step flag). Label: did the post-trim re-measure come out higher than the trim reading (overshoot)?
"""),
code(r"""
X, y, pos = test_step_sequences(6000, seed=0)
Xv, yv, posv = test_step_sequences(2000, seed=1)
print("X:", X.shape, " share of overshoot units:", y.mean().round(3))
fig, ax = new_figure("Three units: reading per test step (trim step marked)", "test step", "standardised reading", figsize=(10, 3.5))
for i, c in zip(range(3), ["C0", "C1", "C2"]):
    ax.plot(X[i, :, 0], "o-", color=c, ms=4, label=f"unit {i}: y = {y[i]}")
    ax.scatter([pos[i]], [X[i, pos[i], 0]], s=150, facecolors="none", edgecolors=c, lw=2)
ax.set_xticks(range(16), STEP_NAMES, rotation=45)
ax.legend(fontsize=8)
plt.show()
""")]
# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library version: Keras
### 6.1 `keras.layers.MultiHeadAttention`
| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `num_heads` | number of parallel attention patterns | 2-8; $d_{\text{model}}/\text{num\_heads} \ge 8$ | each head needs enough width to form a useful similarity |
| `key_dim` | width $d_k$ of each query/key head | $d_{\text{model}}/\text{num\_heads}$ | keeps the parameter count at $4d^2$ |
| `value_dim` | width of each value head | `None` (= `key_dim`) | rarely worth changing |
| `dropout` | randomly zero attention weights during training | 0.0 for small models, 0.1 for big ones | regularises by forcing several keys to matter |
| `use_bias` | biases on the projections | `True` | default, cheap |
| `output_shape` | width of the output | `None` (= query width) | needed for the residual sum |
| `attention_axes` | which axes are "time" | `None` (the step axis) | set for 2-D attention (images, wafer maps) |
| `kernel_initializer` | starting weights | `"glorot_uniform"` | keeps score variance near 1 at the start |
Call: `mha(query, value, key=None, attention_mask=None, return_attention_scores=False, use_causal_mask=False)`. Self-attention passes the same tensor as query and value. `attention_mask` has shape (batch, T, S) with **True = may attend**; `use_causal_mask=True` builds the lower-triangle mask for you.
### 6.2 `keras.layers.LayerNormalization`
| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `axis` | over which axis to normalise | `-1` (the features of each step) | per-step normalisation, independent of batch size |
| `epsilon` | small number added to the variance | `1e-3` (Keras default; PyTorch uses 1e-5) | avoids division by zero; match it when porting weights |
| `center`, `scale` | learn $\beta$, $\gamma$ | `True` | lets the layer undo the normalisation if useful |
### 6.3 A small transformer for the test-step sequences
Dense embedding (2 -> 32) + sinusoidal position + one post-LN block (2 heads x 16, FFN 64) + global average pooling + sigmoid. Optimiser Adam, learning rate 2e-3 (small model, batch 128). We train it twice: **with** and **without** positional encoding.
"""),
code(r"""
D_MODEL, HEADS, D_FF = 32, 2, 64
def build_transformer(T, use_pe=True, seed=0):
    keras.utils.set_random_seed(seed)
    inp = keras.Input((T, 2), name="steps")
    h = keras.layers.Dense(D_MODEL, name="embed")(inp)
    if use_pe:
        h = h + positional_encoding(T, D_MODEL).astype("float32")
    a, w = keras.layers.MultiHeadAttention(HEADS, D_MODEL // HEADS, name="mha")(h, h, return_attention_scores=True)
    h = keras.layers.LayerNormalization(name="ln1")(h + a)
    f = keras.layers.Dense(D_FF, activation="relu", name="ff1")(h)
    f = keras.layers.Dense(D_MODEL, name="ff2")(f)
    h = keras.layers.LayerNormalization(name="ln2")(h + f)
    out = keras.layers.Dense(1, activation="sigmoid", name="head")(keras.layers.GlobalAveragePooling1D()(h))
    model = keras.Model(inp, out)
    model.compile(keras.optimizers.Adam(2e-3), "binary_crossentropy", metrics=["accuracy"])
    return model, keras.Model(inp, w)
device = "/GPU:0" if gpus else "/CPU:0"
results = {}
with tf.device(device):
    for use_pe in (True, False):
        model, att_model = build_transformer(16, use_pe)
        hist = model.fit(X, y, epochs=20, batch_size=128, validation_data=(Xv, yv), verbose=0)
        results[use_pe] = (model, att_model, hist.history)
model_pe, att_pe, hist_pe = results[True]
w0 = model_pe.get_layer("mha").trainable_weights[0]
print("trained on device:", getattr(w0, "value", w0).device)
acc_pe, acc_nope = hist_pe["val_accuracy"][-1], results[False][2]["val_accuracy"][-1]
print(f"validation accuracy: with PE {acc_pe:.3f}, without PE {acc_nope:.3f}; parameters {model_pe.count_params()}")
fig, ax = new_figure("Validation accuracy per epoch", "epoch", "accuracy", figsize=(7, 3.5))
ax.plot(hist_pe["val_accuracy"], label="with positional encoding")
ax.plot(results[False][2]["val_accuracy"], label="without positional encoding")
ax.axhline(0.5, color="grey", ls=":")
ax.legend()
plt.show()
check("transformer with PE learns the task (val acc > 0.88)", bool(acc_pe > 0.88), True)
check("without PE it cannot find 'the step after' (val acc < 0.85)", bool(acc_nope < 0.85), True)
"""),
md(r"""
### 6.4 The trained Keras layer reproduced by our NumPy code
The same `mha_numpy` with the trained weights reproduces the attention scores Keras returns inside the trained model.
"""),
code(r"""
emb = keras.Model(model_pe.input, model_pe.get_layer("embed").output)
h_in = emb(Xv[:8]).numpy().astype(np.float64) + positional_encoding(16, D_MODEL)
ws_tr = [w.astype(np.float64) for w in model_pe.get_layer("mha").get_weights()]
_, A_np = mha_numpy(h_in, ws_tr, HEADS)
A_keras = att_pe(Xv[:8]).numpy()
print(f"max |NumPy - Keras| attention of the trained model: {np.abs(A_np - A_keras).max():.2e}")
check_array("trained-model attention scores = NumPy", A_np, A_keras, tol=1e-4)
""")]
# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes, each with a check you can run
| Failure | Symptom | Check |
|---|---|---|
| No positional encoding | accuracy stuck when order matters | ablation in 6.3; permutation test 4.2 |
| No $\sqrt{d_k}$ (or huge activations) | training stalls, attention one-hot from the start | entropy of the weights at initialisation (3.2) |
| Causal-mask leakage | great offline accuracy, useless on-line | change a future input: past outputs must not move (7.1) |
| Padding not masked | predictions change with the padded length | pad the same unit to two lengths and compare |
| Over-reading attention maps | a story about "why" that is not causal | intervene on the attended step (8.2) |
| Too little data | val loss rises early, train accuracy 100 % | learning curve; compare with a CNN / GBM on summary features |
| Long sequences | out-of-memory, slow | $T^2$ cost: patch the waveform, or use a CNN / RNN |
### 7.1 Causal-mask leakage test
"""),
code(r"""
x2 = xb[:1].copy()
x3 = x2.copy(); x3[0, 4:] += 5.0                     # change only steps 4 and 5 (the "future")
cm = np.broadcast_to(causal_mask(Tn), (1, Tn, Tn))
o2, o3 = mha(x2, x2, attention_mask=cm).numpy(), mha(x3, x3, attention_mask=cm).numpy()
n2, n3 = mha(x2, x2).numpy(), mha(x3, x3).numpy()
print("causal: max change of steps 0-3 =", np.abs(o3[0, :4] - o2[0, :4]).max().round(8))
print("no mask: max change of steps 0-3 =", np.abs(n3[0, :4] - n2[0, :4]).max().round(4))
check("causal mask: past outputs do not see the future", float(np.abs(o3[0, :4] - o2[0, :4]).max()), 0.0, tol=1e-5)
""")]
# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to test data: where does the model look?
### 8.1 Attention maps
For a few validation units we plot the attention of both heads ($16\times16$: row = query step, column = key step). The circled column is the trim step.
"""),
code(r"""
A_val = att_pe(Xv[:400]).numpy()                         # (400, heads, 16, 16)
fig, axes = plt.subplots(2, 3, figsize=(13, 8))
for c, i in enumerate([0, 1, 2]):
    for hh in range(HEADS):
        ax_ = axes[hh, c]
        ax_.imshow(A_val[i, hh], cmap="viridis", vmin=0, vmax=1)
        ax_.axvline(posv[i], color="w", ls="--", lw=1)
        ax_.axvline(posv[i] + 1, color="orange", ls=":", lw=1)
        ax_.set(title=f"unit {i}, head {hh + 1} (trim at step {posv[i]})", xlabel="key step", ylabel="query step")
plt.tight_layout()
plt.show()
rows_ = np.arange(400)
w_trim = A_val[rows_, :, :, posv[:400]].mean(-1)          # mean weight every query puts on the trim step, per head
w_next = A_val[rows_, :, :, posv[:400] + 1].mean(-1)
print("mean attention on the trim step per head:", w_trim.mean(0).round(3), " uniform would be", round(1 / 16, 3))
print("mean attention on the post-trim step per head:", w_next.mean(0).round(3))
check("some head focuses on the trim step (> 3x uniform)", bool(w_trim.mean(0).max() > 3 / 16), True)
"""),
md(r"""
### 8.2 Intervention: does the attended step really drive the prediction?
Change the reading of the trim step, of the post-trim step and of a random other step by +1 sd and measure how much the predicted probability moves. A step that drives the decision moves it a lot.
"""),
code(r"""
def shift_effect(step_of):
    Xs = Xv[:400].copy()
    Xs[rows_, step_of, 0] += 1.0
    return np.abs(model_pe.predict(Xs, verbose=0) - model_pe.predict(Xv[:400], verbose=0)).mean()
other = (posv[:400] + 5) % 16
eff = {"trim step": shift_effect(posv[:400]), "post-trim step": shift_effect(posv[:400] + 1),
       "an unrelated step": shift_effect(other)}
display(pd.Series(eff, name="mean |change in P(overshoot)|").round(3))
check("intervening on the trim step matters far more than on an unrelated step", bool(eff["trim step"] > 3 * eff["an unrelated step"]), True)
"""),
md(r"""
**Reading the result.** The model learned the rule "compare the post-trim re-measure with the trim reading": a head concentrates on the flagged trim step, and the intervention confirms those steps drive the prediction while an unrelated step barely does. Without positional encoding, accuracy stays around 0.75: the model finds the trim step by its flag but cannot tell which step comes next.
**What this result does and does not support.** It supports "a one-block transformer with positional encoding learns a content-plus-position rule on 16-step sequences from 6000 units". It does **not** support: that attention maps alone explain a model (we needed the intervention), that a transformer beats a simpler model on short test flows in general (a GBM on the two hand-picked features would be perfect here), or anything about sequences much longer than those trained on.
### Summary
- $\operatorname{Attn}(Q,K,V) = \operatorname{softmax}(QK^\top/\sqrt{d_k})V$: a soft, learned lookup; the $\sqrt{d_k}$ keeps the score variance at 1 so the softmax does not saturate.
- Backprop: $dV = A^\top G$, $dS = A\odot(dA - \operatorname{rowsum}(dA\odot A))$, $dQ = dS\,K/\sqrt{d_k}$, $dK = dS^\top Q/\sqrt{d_k}$.
- Masks set forbidden scores to $-\infty$ (padding, causal). Multi-head = several lookups in parallel, $4d^2 + 4d$ parameters.
- Attention is permutation-equivariant: order comes only from positional encoding (sinusoids: offsets are rotations).
- Block = MHA + residual + LayerNorm + FFN + residual + LayerNorm. Our NumPy versions match Keras to ~1e-6.
Now open `assignment.ipynb`.
""")]
# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = r"""
import os
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
import keras
tf.config.experimental.enable_tensor_float_32_execution(False)
from dslearn.data_m35_m36 import toy_qkv
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m35_attention_transformers")
print("GPUs:", tf.config.list_physical_devices("GPU"))
Q, K, V = toy_qkv(T=5, d=8, seed=7)
print(Q.shape, K.shape, V.shape)
"""
TASKS = [
    (r"""**Task 1 (stable softmax).** Write `softmax(S)` that applies a softmax along the **last** axis and does not overflow for scores like 1000 (subtract the row maximum first).""",
     "def softmax(S):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def softmax(S):\n    S = np.asarray(S, dtype=float)\n    E = np.exp(S - S.max(-1, keepdims=True))\n    return E / E.sum(-1, keepdims=True)",
     r"""check_function("T1 softmax", softmax, [
    (np.array([0.0, 0.0]), np.array([0.5, 0.5])),
    (np.array([1000.0, 1000.0 + np.log(3.0)]), np.array([0.25, 0.75])),
    (np.array([[1.0, 2.0, 3.0]]), np.exp([[1.0, 2.0, 3.0]]) / np.exp([1.0, 2.0, 3.0]).sum()),
], tol=1e-9)"""),
    (r"""**Task 2 (scaled dot-product attention).** Write `attention(Q, K, V, mask=None)` returning `(O, A)` with $A = \operatorname{softmax}(QK^\top/\sqrt{d_k})$ and $O = AV$. Where `mask` is False/0 the score must be replaced by `-1e9` before the softmax. Store `O, A = attention(Q, K, V)`.""",
     "def attention(Q, K, V, mask=None):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nO, A = None, None",
     "def attention(Q, K, V, mask=None):\n    S = Q @ np.swapaxes(K, -1, -2) / np.sqrt(Q.shape[-1])\n    if mask is not None:\n        S = np.where(np.asarray(mask).astype(bool), S, -1e9)\n    A = softmax(S)\n    return A @ V, A\n\n\nO, A = attention(Q, K, V)",
     r"""_S = Q @ K.T / np.sqrt(8)
_A = np.exp(_S - _S.max(1, keepdims=True)); _A /= _A.sum(1, keepdims=True)
check_array("T2 A", A, _A, tol=1e-9)
check_array("T2 O", O, _A @ V, tol=1e-9)"""),
    (r"""**Task 3 (causal mask).** Write `causal_mask(T)` returning a boolean $T\times T$ array that is True where key $j \le$ query $i$. Store `Oc, Ac = attention(Q, K, V, mask=causal_mask(5))`.""",
     "def causal_mask(T):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nOc, Ac = None, None",
     "def causal_mask(T):\n    return np.tril(np.ones((T, T), dtype=bool))\n\n\nOc, Ac = attention(Q, K, V, mask=causal_mask(5))",
     r"""check_array("T3 causal_mask(4)", causal_mask(4), np.tril(np.ones((4, 4), dtype=bool)))
check("T3 no weight on future keys", float(np.triu(Ac, 1).sum()), 0.0, tol=1e-12)
check_array("T3 first step only sees itself", Oc[0], V[0], tol=1e-9)
_S = np.where(np.tril(np.ones((5, 5), bool)), Q @ K.T / np.sqrt(8), -1e9)
_A = np.exp(_S - _S.max(1, keepdims=True)); _A /= _A.sum(1, keepdims=True)
check_array("T3 Oc", Oc, _A @ V, tol=1e-9)"""),
    (r"""**Task 4 (why $\sqrt{d_k}$).** With `rng = np.random.default_rng(0)` draw `q = rng.normal(size=(50000, 64))` and then `k = rng.normal(size=(50000, 64))`. Store `var_raw` = variance of the 50 000 raw dot products $q^\top k$ and `var_scaled` = variance after dividing by $\sqrt{64}$.""",
     "var_raw = None  # YOUR CODE HERE\nvar_scaled = None",
     "rng = np.random.default_rng(0)\nq = rng.normal(size=(50000, 64))\nk = rng.normal(size=(50000, 64))\n_s = (q * k).sum(1)\nvar_raw = float(_s.var())\nvar_scaled = float((_s / 8).var())",
     r"""_r = np.random.default_rng(0)
_q = _r.normal(size=(50000, 64)); _k = _r.normal(size=(50000, 64))
_s = (_q * _k).sum(1)
check("T4 var_raw", var_raw, _s.var(), tol=1e-8)
check("T4 var_scaled", var_scaled, (_s / 8).var(), tol=1e-8)
check("T4 var_raw is close to d_k = 64 (theory)", var_raw, 64.0, tol=0.03)"""),
    (r"""**Task 5 (attention gradients).** Write `attention_backward(Q, K, V, G)` returning `(dQ, dK, dV)` for the loss $L = \sum O\odot G$ (no mask), using the formulas of lesson Part 2.3.""",
     "def attention_backward(Q, K, V, G):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def attention_backward(Q, K, V, G):\n    d = Q.shape[-1]\n    _, A = attention(Q, K, V)\n    dV = A.T @ G\n    dA = G @ V.T\n    dS = A * (dA - (dA * A).sum(1, keepdims=True))\n    return dS @ K / np.sqrt(d), dS.T @ Q / np.sqrt(d), dV",
     r"""_G = np.random.default_rng(3).normal(size=V.shape)
_vars = [tf.Variable(M, dtype=tf.float64) for M in (Q, K, V)]
with tf.GradientTape() as _tape:
    _o = tf.matmul(tf.nn.softmax(tf.matmul(_vars[0], _vars[1], transpose_b=True) / np.sqrt(8.0), axis=-1), _vars[2])
    _l = tf.reduce_sum(_o * _G)
_g = _tape.gradient(_l, _vars)
_dQ, _dK, _dV = attention_backward(Q, K, V, _G)
check_array("T5 dQ = tf.GradientTape", _dQ, _g[0].numpy(), tol=1e-9)
check_array("T5 dK = tf.GradientTape", _dK, _g[1].numpy(), tol=1e-9)
check_array("T5 dV = tf.GradientTape", _dV, _g[2].numpy(), tol=1e-9)"""),
    (r"""**Task 6 (positional encoding).** Write `positional_encoding(T, d)`: $PE_{p,2m} = \sin(p\,\omega_m)$, $PE_{p,2m+1} = \cos(p\,\omega_m)$, $\omega_m = 10000^{-2m/d}$. Then store `dot_offsets` = the array $[PE_{10}^\top PE_{10+k}]_{k=0..9}$ for `PE = positional_encoding(40, 16)`.""",
     "def positional_encoding(T, d):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\ndot_offsets = None",
     "def positional_encoding(T, d):\n    p = np.arange(T)[:, None]\n    w = 10000.0 ** (-2 * np.arange(d // 2) / d)\n    PE = np.zeros((T, d))\n    PE[:, 0::2] = np.sin(p * w)\n    PE[:, 1::2] = np.cos(p * w)\n    return PE\n\n\n_PE = positional_encoding(40, 16)\ndot_offsets = np.array([_PE[10] @ _PE[10 + k] for k in range(10)])",
     r"""_w = 10000.0 ** (-2 * np.arange(8) / 16)
_pe = np.zeros((40, 16)); _pe[:, 0::2] = np.sin(np.arange(40)[:, None] * _w); _pe[:, 1::2] = np.cos(np.arange(40)[:, None] * _w)
check_array("T6 positional_encoding(40, 16)", positional_encoding(40, 16), _pe, tol=1e-10)
check_array("T6 dot_offsets = sum_m cos(k w_m) (depends only on k)", dot_offsets, np.array([np.cos(k * _w).sum() for k in range(10)]), tol=1e-9)"""),
    (r"""**Task 7 (layer norm).** Write `layer_norm(x, gamma, beta, eps=1e-3)` normalising over the last axis (population variance, as Keras does).""",
     "def layer_norm(x, gamma, beta, eps=1e-3):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def layer_norm(x, gamma, beta, eps=1e-3):\n    mu = x.mean(-1, keepdims=True)\n    return gamma * (x - mu) / np.sqrt(x.var(-1, keepdims=True) + eps) + beta",
     r"""_ln = keras.layers.LayerNormalization(); _ln.build((None, 5, 8))
_gam, _bet = np.linspace(0.5, 2, 8).astype("float32"), np.linspace(-1, 1, 8).astype("float32")
_ln.set_weights([_gam, _bet])
_x = (Q * 3 + 1).astype("float32")
check_array("T7 layer_norm = keras LayerNormalization", layer_norm(_x.astype(float), _gam.astype(float), _bet.astype(float)), _ln(_x[None]).numpy()[0], tol=1e-5)"""),
    (r"""**Task 8 (multi-head attention with Keras weights).** Write `mha_numpy(x, ws, num_heads)` for self-attention on a batch `x` of shape (batch, T, d_model), where `ws = layer.get_weights()` of a `keras.layers.MultiHeadAttention` in the order query kernel (d_model, h, d_k), query bias (h, d_k), key kernel, key bias, value kernel, value bias, output kernel (h, d_k, d_model), output bias (d_model). Return the output only. Use your `attention` from Task 2 (it works on stacked heads because it uses `np.swapaxes`).""",
     "def mha_numpy(x, ws, num_heads):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def mha_numpy(x, ws, num_heads):\n    Wq, bq, Wk, bk, Wv, bv, Wo, bo = ws\n    q = np.einsum('btd,dhk->bhtk', x, Wq) + bq[None, :, None, :]\n    k = np.einsum('btd,dhk->bhtk', x, Wk) + bk[None, :, None, :]\n    v = np.einsum('btd,dhk->bhtk', x, Wv) + bv[None, :, None, :]\n    ctx, _ = attention(q, k, v)\n    return np.einsum('bhtk,hkd->btd', ctx, Wo) + bo",
     r"""keras.utils.set_random_seed(11)
_mha = keras.layers.MultiHeadAttention(num_heads=2, key_dim=4)
_xb = np.stack([Q, K]).astype("float32")                   # batch of 2 sequences, T = 5, d_model = 8
_ko = _mha(_xb, _xb).numpy()
check_array("T8 mha_numpy = keras MultiHeadAttention (same weights)", mha_numpy(_xb.astype(float), [w.astype(float) for w in _mha.get_weights()], 2), _ko, tol=1e-5)"""),
    (r"""**Task 9 (parameter count).** Write `mha_params(d_model, num_heads, key_dim)` = number of trainable parameters of `keras.layers.MultiHeadAttention(num_heads, key_dim)` used for self-attention on inputs of width `d_model` (value_dim = key_dim, with biases).""",
     "def mha_params(d_model, num_heads, key_dim):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def mha_params(d_model, num_heads, key_dim):\n    hk = num_heads * key_dim\n    return 3 * (d_model * hk + hk) + hk * d_model + d_model",
     r"""def _count(d, h, kd):
    m = keras.layers.MultiHeadAttention(num_heads=h, key_dim=kd)
    z = np.zeros((1, 3, d), "float32"); m(z, z)
    return m.count_params()
check_function("T9 mha_params", mha_params, [((8, 2, 4), _count(8, 2, 4)), ((32, 4, 8), _count(32, 4, 8)), ((12, 3, 6), _count(12, 3, 6))])"""),
    (r"""**Task 10 (permutation equivariance).** Using `mha_numpy` and the Keras weights `_ws = [w.astype(float) for w in _mha.get_weights()]` from Task 8, compute `out = mha_numpy(x1, _ws, 2)` and `out_perm = mha_numpy(x1[:, perm], _ws, 2)` for `x1 = Q[None]` and `perm = np.array([4, 2, 0, 1, 3])`. Store `equivariant = bool(np.allclose(out_perm, out[:, perm]))`.""",
     "equivariant = None  # YOUR CODE HERE",
     "_ws = [w.astype(float) for w in _mha.get_weights()]\nx1 = Q[None]\nperm = np.array([4, 2, 0, 1, 3])\nout = mha_numpy(x1, _ws, 2)\nout_perm = mha_numpy(x1[:, perm], _ws, 2)\nequivariant = bool(np.allclose(out_perm, out[:, perm]))",
     r"""check("T10 attention without positions is permutation-equivariant", equivariant, True)"""),
    (r"""**Task 11 (interpretation).** Answer with `True` / `False`:
- `sqrt_keeps_unit_variance`: does dividing by $\sqrt{d_k}$ keep the score variance near 1 for unit-variance queries and keys?
- `order_without_pe`: can a transformer without positional encoding tell the order of the test steps?
- `attention_is_causal_explanation`: does a large attention weight prove that the attended step caused the prediction?
- `causal_mask_for_online`: should a model that flags a unit while its test is still running use a causal mask?""",
     "sqrt_keeps_unit_variance = None  # YOUR CODE HERE\norder_without_pe = None\nattention_is_causal_explanation = None\ncausal_mask_for_online = None",
     "sqrt_keeps_unit_variance = True\norder_without_pe = False\nattention_is_causal_explanation = False\ncausal_mask_for_online = True",
     r"""check("T11 sqrt_keeps_unit_variance", sqrt_keeps_unit_variance, True)
check("T11 order_without_pe", order_without_pe, False)
check("T11 attention_is_causal_explanation", attention_is_causal_explanation, False)
check("T11 causal_mask_for_online", causal_mask_for_online, True)"""),
]
def build(kind: str):
    head = (f"# m35 Attention & Transformers: {kind}\n\n"
            "Data: `toy_qkv(T=5, d=8, seed=7)`: small query / key / value matrices, plus Keras layers built in the "
            "check cells with fixed seeds so your NumPy code can be compared with Keras on identical weights. "
            "Write your code in the cells marked `# YOUR CODE HERE`, then run the check cell below it. "
            "Tasks build on each other: run them in order.")
    cells = [md(head), code(SETUP_ASSIGN)]
    for text, blank, answer, chk in TASKS:
        cells += [md(text), code(answer if kind == "solution" else blank), code(chk)]
    cells.append(code("summary()"))
    return new_notebook(cells=cells, metadata=KERNEL)
def make_assets() -> None:
    """Train the page's transformer once (GPU) and save attention maps + histories for app/pages/35_*.py."""
    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import numpy as np
    sys.path.insert(0, str(ROOT))
    import tensorflow as tf
    import keras
    from dslearn.data_m35_m36 import test_step_sequences
    gpus = tf.config.list_physical_devices("GPU")
    print("GPUs:", gpus)
    X, y, _ = test_step_sequences(6000, seed=0)
    Xv, yv, posv = test_step_sequences(2000, seed=1)
    T, d, heads = 16, 32, 2
    p = np.arange(T)[:, None]
    w = 10000.0 ** (-2 * np.arange(d // 2) / d)
    pe = np.zeros((T, d), "float32")
    pe[:, 0::2], pe[:, 1::2] = np.sin(p * w), np.cos(p * w)
    out = {}
    for tag, use_pe in (("pe", True), ("nope", False)):
        keras.utils.set_random_seed(0)
        inp = keras.Input((T, 2))
        h = keras.layers.Dense(d)(inp)
        if use_pe:
            h = h + pe
        a, att = keras.layers.MultiHeadAttention(heads, d // heads, name="mha")(h, h, return_attention_scores=True)
        h = keras.layers.LayerNormalization()(h + a)
        f = keras.layers.Dense(64, activation="relu")(h)
        h = keras.layers.LayerNormalization()(h + keras.layers.Dense(d)(f))
        o = keras.layers.Dense(1, activation="sigmoid")(keras.layers.GlobalAveragePooling1D()(h))
        m = keras.Model(inp, o)
        m.compile(keras.optimizers.Adam(2e-3), "binary_crossentropy", metrics=["accuracy"])
        with tf.device("/GPU:0" if gpus else "/CPU:0"):
            hist = m.fit(X, y, epochs=20, batch_size=128, validation_data=(Xv, yv), verbose=0)
        w0 = m.get_layer("mha").trainable_weights[0]
        print(tag, "trained on", getattr(w0, "value", w0).device, "val acc", round(hist.history["val_accuracy"][-1], 3))
        out[f"att_{tag}"] = keras.Model(inp, att).predict(Xv[:300], verbose=0).astype("float32")
        out[f"prob_{tag}"] = m.predict(Xv[:300], verbose=0)[:, 0].astype("float32")
        out[f"val_acc_{tag}"] = np.array(hist.history["val_accuracy"], "float32")
        out[f"train_acc_{tag}"] = np.array(hist.history["accuracy"], "float32")
    (OUT / "assets").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "assets" / "m35_attention.npz", X=Xv[:300], y=yv[:300], pos=posv[:300], **out)
    print("wrote", OUT / "assets" / "m35_attention.npz")
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    nbformat.write(new_notebook(cells=LESSON, metadata=KERNEL), OUT / "lesson.ipynb")
    nbformat.write(build("assignment"), OUT / "assignment.ipynb")
    nbformat.write(build("solution"), OUT / "solution.ipynb")
    print("wrote", sorted(p.name for p in OUT.glob("*.ipynb")))
    if "--no-assets" not in sys.argv:
        make_assets()
if __name__ == "__main__":
    main()
