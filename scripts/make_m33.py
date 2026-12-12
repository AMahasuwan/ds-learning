"""Generate the m33 Convolutional networks (CNN) notebooks (lesson, assignment, solution) and the page assets.
Run (GPU env, the CUDA libs must be on LD_LIBRARY_PATH as the ds_learning kernel does):
    conda run -n ds_learning python scripts/make_m33.py            # notebooks + assets
    conda run -n ds_learning python scripts/make_m33.py --no-assets
Idempotent: overwrites the three notebooks and assets/m33_results.json in modules/b5_deep_learning/m33_cnn/.
Follows the full 8-part model template (course/module_template.md), same structure as make_m22.py / make_m26.py.
"""
import json
import sys
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "modules" / "b5_deep_learning" / "m33_cnn"
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}
def md(text: str):
    return new_markdown_cell(text.strip("\n"))
def code(text: str):
    return new_code_cell(text.strip("\n"))
SETUP_LESSON = r"""
import os
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")   # share the GPU with other notebooks
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import time
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from dslearn.data_m33_m34 import WAFER_CLASSES, WAVE_CLASSES, wafer_pattern_maps, waveform_classes
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m33_cnn")
use_style()
np.set_printoptions(precision=5, suppress=True)
tf.config.experimental.enable_tensor_float_32_execution(False)   # exact float32 matmuls, so NumPy and TF agree
GPUS = tf.config.list_physical_devices("GPU")
print("TensorFlow", tf.__version__, "| GPU devices:", GPUS)
if not GPUS and os.environ.get("DSLEARN_ALLOW_CPU") != "1":
    raise RuntimeError("No GPU visible to TensorFlow. Start the notebook with the 'Python (ds_learning)' kernel "
                       "(it puts the CUDA libraries on LD_LIBRARY_PATH) or set DSLEARN_ALLOW_CPU=1 to run on CPU knowingly.")
DEVICE = "/GPU:0" if GPUS else "/CPU:0"
print("training device:", DEVICE)
"""
LESSON = []
# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m33 Convolutional networks (CNN): lesson
**Question the model answers:** *"This wafer fail map shows a pattern. Is it a centre blob, an edge ring, a scratch, a donut ring, or just random fails? This digitised settling waveform: is it clean, does it have a glitch, does it ring, or is it too slow? I want the answer no matter WHERE on the wafer or WHEN in the record the pattern sits."*
A dense network (m31) gives every input pixel its own weight to every hidden unit. For a 26 x 26 wafer map that is 676 weights per hidden unit, and a scratch moved by one die looks like a completely new input. A **convolutional network** instead slides one small **kernel** (e.g. 3 x 3 weights) over the whole map and takes a dot product at every position. The same few weights are reused everywhere (**parameter sharing**), each output looks only at a small neighbourhood (**sparse connectivity**), and a shifted pattern gives a shifted response (**translation equivariance**). Pooling then summarises "is the feature present nearby", and stacking layers grows the **receptive field** until one unit sees the whole wafer.
| Part | Content |
|---|---|
| 1 | How it thinks: a glitch detector as a sliding dot product |
| 2 | The math: cross-correlation, stride, padding, the output-size formula, channels, parameter count, pooling, receptive field, backprop through a conv layer |
| 3 | Build it from scratch: conv1d, conv2d, max-pool forward and backward, a full conv -> ReLU -> pool -> dense -> softmax network; all matched to `tf.nn.conv2d` / `tf.GradientTape` and a finite-difference check |
| 4 | Statistics behind it: the "infinitely strong prior", equivariance vs invariance, what the parameter budget buys |
| 5 | Data: wafer maps as images, waveforms as 1-channel sequences, scaling, splits, augmentation |
| 6 | Library: Keras `Conv1D` / `Conv2D` / pooling, every parameter explained; same-weights check against part 3; GPU training |
| 7 | Failure modes: receptive field too small, overfitting a small set, the accuracy paradox with imbalanced classes |
| 8 | Apply to test data: wafer defect-pattern classification and waveform shape classification, graded assignment |
**Prerequisites:** m31 (MLP and backprop), m32 (Adam, initialisation, dropout, batch norm).
**References used in this module**
- Goodfellow, Bengio & Courville, *Deep Learning* › Convolutional Networks › Motivation › p.353 (sparse connectivity, parameter sharing: $k$ parameters instead of $m \times n$; receptive field grows with depth, Fig. 9.4; equivariance to translation).
- *Deep Learning* › Convolutional Networks › Pooling › p.356 (max / average pooling make the representation approximately invariant to small translations; the three stages convolution, detector, pooling, Fig. 9.7).
- *Deep Learning* › Convolutional Networks › Convolution and Pooling as an Infinitely Strong Prior › p.361-362 (a conv net = a fully connected net whose weights are forced to be shared and local; Fig. 9.11 architectures, global average pooling head).
- *Deep Learning* › Convolutional Networks › Variants of the Basic Convolution Function › p.372 (convolution is a sparse matrix multiply; the backward pass to the input is multiplication by its transpose; the kernel gradient).
"""),
code(SETUP_LESSON)]
# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks
Take one waveform from the tester: a DUT output settling after a load step, with a short glitch. Slide the 3-tap kernel $w = [-1, 2, -1]$ along it. At each position multiply the three samples under the kernel by the three weights and add. Where the waveform is flat or a straight ramp, $-x_{i-1} + 2x_i - x_{i+1} \approx 0$; where there is a narrow spike the sum is large. That one number per position is the **feature map**: a glitch detector that works wherever the glitch is, with only 3 weights.
A CNN **learns** such kernels from labelled examples instead of you designing them, and stacks many of them.
"""),
code(r"""
Xw, yw = waveform_classes(50, seed=0)
x = Xw[np.where(yw == WAVE_CLASSES.index("glitch"))[0][0]].astype(float)
w = np.array([-1.0, 2.0, -1.0])
fmap = np.array([x[i:i + 3] @ w for i in range(len(x) - 2)])   # sliding dot product, no padding
fig, ax = plt.subplots(2, 1, figsize=(9, 4.5), sharex=True)
ax[0].plot(x, color="#0072B2"); ax[0].set_ylabel("waveform (V)"); ax[0].set_title("Input: settling waveform with a glitch")
ax[1].plot(np.arange(1, len(x) - 1), fmap, color="#D55E00"); ax[1].set_ylabel("feature map")
ax[1].set_xlabel("sample"); ax[1].set_title("Output of the kernel [-1, 2, -1] slid along the waveform")
plt.tight_layout(); plt.show()
print("largest response at sample", int(np.argmax(np.abs(fmap))) + 1)
""")]
# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math
### 2.1 The convolution layer is a cross-correlation
For a 1-D input $x$ (length $n$) and kernel $w$ (length $k$), deep-learning libraries compute the **cross-correlation**
$$y_i = b + \sum_{m=0}^{k-1} w_m\, x_{i s + m - p},\qquad i = 0, 1, \dots, n_{\text{out}}-1,$$
with **stride** $s$ (how far the kernel jumps) and **padding** $p$ (zeros added at each end; $x_j = 0$ outside $0..n-1$). The textbook convolution flips the kernel ($w_{k-1-m}$); since the kernel is learned the flip makes no difference, so libraries skip it. "Convolution" in a CNN always means this cross-correlation.
### 2.2 Output size
The kernel's first tap may sit at positions $0, s, 2s, \dots$ of the padded input of length $n + 2p$, as long as the last tap $i s + k - 1$ stays inside, $i s + k - 1 \le n + 2p - 1$. Solving for the largest $i$:
$$n_{\text{out}} = \Big\lfloor \frac{n + 2p - k}{s} \Big\rfloor + 1 .$$
- `padding="valid"` means $p = 0$: $n_{\text{out}} = \lfloor (n-k)/s \rfloor + 1$.
- `padding="same"` (TensorFlow) chooses the total padding $P = \max\big((\lceil n/s\rceil - 1)s + k - n,\ 0\big)$, puts $\lfloor P/2 \rfloor$ on the left and the rest on the right, so $n_{\text{out}} = \lceil n / s \rceil$. With $s = 1$ and odd $k$ this is $p = (k-1)/2$ on both sides.
In 2-D the same formula applies separately to height and width.
### 2.3 Channels and the parameter count
An image has $C_{\text{in}}$ channels (1 for a fail map, 3 for RGB, or the $F$ feature maps of the previous layer). A 2-D conv layer with $F$ filters has a kernel tensor $W \in \mathbb R^{k_h \times k_w \times C_{\text{in}} \times F}$ and bias $b \in \mathbb R^F$:
$$Y_{n,i,j,f} = b_f + \sum_{u=0}^{k_h-1}\sum_{v=0}^{k_w-1}\sum_{c=0}^{C_{\text{in}}-1} W_{u,v,c,f}\, X_{n,\, i s + u,\, j s + v,\, c}.$$
Parameters: $k_h k_w C_{\text{in}} F + F$, **independent of the image size**. A dense layer mapping the same $H \times W \times C_{\text{in}}$ input to an $H \times W \times F$ output needs $(H W C_{\text{in}})(H W F) + HWF$ weights. That ratio is parameter sharing plus sparse connectivity (Goodfellow p.353).
### 2.4 Pooling
Max pooling with a $q \times q$ window and stride $q$ keeps the largest value of each block: $P_{i,j} = \max_{0\le u,v<q} A_{iq+u,\, jq+v}$. Average pooling keeps the mean. **Global average pooling** averages each whole feature map to one number: $g_f = \frac{1}{H W}\sum_{i,j} A_{i,j,f}$. Pooling has no weights; it trades position detail for robustness to small shifts (Goodfellow p.356).
### 2.5 Receptive field
The receptive field $r_\ell$ of one unit in layer $\ell$ is the number of input samples (per axis) that can influence it. With kernel $k_\ell$, stride $s_\ell$ and the "jump" $j_\ell$ (distance in input samples between neighbouring units of layer $\ell$):
$$r_0 = 1,\ j_0 = 1,\qquad r_\ell = r_{\ell-1} + (k_\ell - 1)\, j_{\ell-1},\qquad j_\ell = j_{\ell-1}\, s_\ell .$$
Pooling counts as a layer with $k = s = q$. Three 3 x 3 convs with 2 x 2 pools between them: $r = 1 \to 3 \to 4 \to 8 \to 10 \to 18$. To tell a ring from an edge the last layer must "see" a good part of the wafer, or a global pooling head must combine the evidence.
### 2.6 Backprop through a conv layer
Let $\delta_{n,i,j,f} = \partial L / \partial Y_{n,i,j,f}$ (the gradient arriving from above). Every weight $W_{u,v,c,f}$ is used at every output position, so its gradient **sums over all positions** (the shared-weight rule):
$$\frac{\partial L}{\partial W_{u,v,c,f}} = \sum_{n,i,j} \delta_{n,i,j,f}\; X_{n,\,is+u,\,js+v,\,c},\qquad \frac{\partial L}{\partial b_f} = \sum_{n,i,j}\delta_{n,i,j,f}.$$
Every input pixel receives gradient from every output whose window covered it:
$$\frac{\partial L}{\partial X_{n,a,b,c}} = \sum_{f}\ \sum_{(i,u):\, is+u=a}\ \sum_{(j,v):\, js+v=b} \delta_{n,i,j,f}\, W_{u,v,c,f}.$$
For $s = 1$ this is a "full" convolution of $\delta$ with the kernel flipped in both axes; in matrix language it is multiplication by the transpose of the sparse convolution matrix (Goodfellow p.372). For the loop implementation we simply **scatter** each $\delta_{i,j}$ back through the window it came from.
**Max pool backward:** the gradient of a block goes entirely to the position that held the maximum (the others did not affect the output). **ReLU backward:** multiply by $[Z > 0]$. **Global average pooling backward:** each of the $HW$ positions gets $\delta_f / (HW)$.
**Softmax cross-entropy** (m09, m31): with logits $z$ and one-hot $t$, $\partial L/\partial z = (\text{softmax}(z) - t)/N$ for the batch-mean loss.
""")]
# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy only)
Every function below uses the channels-last layout of TensorFlow: `(batch, height, width, channels)` in 2-D and `(batch, length, channels)` in 1-D, kernels `(kh, kw, C_in, F)`. Each one is checked against TensorFlow in float64, so the differences should be at rounding level (about 1e-12 or smaller).
"""),
code(r"""
def out_size(n, k, s=1, p=0):
    return (n + 2 * p - k) // s + 1
def conv1d(x, w, b, stride=1, pad=0):
    # x (N, L, C), w (k, C, F), b (F,)
    x = np.pad(x, ((0, 0), (pad, pad), (0, 0)))
    k = w.shape[0]
    Lo = out_size(x.shape[1], k, stride)
    return np.stack([np.tensordot(x[:, i * stride:i * stride + k, :], w, axes=([1, 2], [0, 1]))
                     for i in range(Lo)], axis=1) + b
def conv2d(x, w, b, stride=1, pad=0):
    # x (N, H, W, C), w (kh, kw, C, F), b (F,)
    x = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0)))
    kh, kw, _, F = w.shape
    Ho, Wo = out_size(x.shape[1], kh, stride), out_size(x.shape[2], kw, stride)
    out = np.zeros((x.shape[0], Ho, Wo, F))
    for i in range(Ho):
        for j in range(Wo):
            patch = x[:, i * stride:i * stride + kh, j * stride:j * stride + kw, :]
            out[:, i, j, :] = np.tensordot(patch, w, axes=([1, 2, 3], [0, 1, 2]))
    return out + b
def conv2d_backward(x, w, dout, stride=1, pad=0):
    # returns dL/dx, dL/dw, dL/db given dout = dL/dY
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0)))
    kh, kw = w.shape[:2]
    dxp, dw = np.zeros_like(xp), np.zeros_like(w)
    for i in range(dout.shape[1]):
        for j in range(dout.shape[2]):
            sl = (slice(None), slice(i * stride, i * stride + kh), slice(j * stride, j * stride + kw), slice(None))
            dw += np.tensordot(xp[sl], dout[:, i, j, :], axes=([0], [0]))     # shared weight: sum over positions
            dxp[sl] += np.tensordot(dout[:, i, j, :], w, axes=([1], [3]))     # scatter back through the window
    dx = dxp[:, pad:xp.shape[1] - pad, pad:xp.shape[2] - pad, :]
    return dx, dw, dout.sum(axis=(0, 1, 2))
def maxpool2d(a, q=2):
    N, H, W, C = a.shape
    blocks = a[:, :H // q * q, :W // q * q, :].reshape(N, H // q, q, W // q, q, C)
    return blocks.max(axis=(2, 4))
def maxpool2d_backward(a, dout, q=2):
    N, H, W, C = a.shape
    blocks = a[:, :H // q * q, :W // q * q, :].reshape(N, H // q, q, W // q, q, C)
    is_max = blocks == blocks.max(axis=(2, 4), keepdims=True)
    da = np.zeros_like(a)
    da[:, :H // q * q, :W // q * q, :] = (is_max * dout[:, :, None, :, None, :]).reshape(N, H // q * q, W // q * q, C)
    return da
rng = np.random.default_rng(0)
x1 = rng.normal(size=(2, 20, 3)); w1 = rng.normal(size=(5, 3, 4)); b1 = rng.normal(size=4)
d_c1 = np.abs(conv1d(x1, w1, b1, stride=2) - (tf.nn.conv1d(x1, w1, 2, "VALID") + b1).numpy()).max()
x = rng.normal(size=(2, 9, 9, 3)); w = rng.normal(size=(3, 3, 3, 4)); b = rng.normal(size=4)
match = {}
for s, p in [(1, 0), (2, 1)]:
    ours = conv2d(x, w, b, s, p)
    xt, wt = tf.Variable(x), tf.Variable(w)
    dout = rng.normal(size=ours.shape)
    with tf.GradientTape() as tape:
        y_tf = tf.nn.conv2d(tf.pad(xt, [[0, 0], [p, p], [p, p], [0, 0]]), wt, s, "VALID") + b
        L = tf.reduce_sum(y_tf * dout)
    gx, gw = tape.gradient(L, [xt, wt])
    dx, dw, db = conv2d_backward(x, w, dout, s, p)
    match[(s, p)] = (np.abs(ours - y_tf.numpy()).max(), np.abs(dx - gx.numpy()).max(), np.abs(dw - gw.numpy()).max())
    print(f"stride {s} pad {p}: out shape {ours.shape} (formula {out_size(9, 3, s, p)}), "
          f"max|fwd diff| {match[(s, p)][0]:.1e}, max|dx diff| {match[(s, p)][1]:.1e}, max|dW diff| {match[(s, p)][2]:.1e}")
print(f"conv1d stride 2 vs tf.nn.conv1d: {d_c1:.1e}")
a = rng.normal(size=(2, 8, 8, 3)); dpo = rng.normal(size=(2, 4, 4, 3))
at = tf.Variable(a)
with tf.GradientTape() as tape:
    Lp = tf.reduce_sum(tf.nn.max_pool2d(at, 2, 2, "VALID") * dpo)
d_pool_f = np.abs(maxpool2d(a) - tf.nn.max_pool2d(a, 2, 2, "VALID").numpy()).max()
d_pool_b = np.abs(maxpool2d_backward(a, dpo) - tape.gradient(Lp, at).numpy()).max()
print(f"max pool forward diff {d_pool_f:.1e}, backward diff {d_pool_b:.1e}")
"""),
md(r"""
**Finite-difference check.** Independent of TensorFlow: nudge one weight by $\pm\varepsilon$ and compare the change of the loss with the analytic gradient, $\frac{L(W+\varepsilon e) - L(W-\varepsilon e)}{2\varepsilon} \approx \partial L/\partial W$. The central difference has error $O(\varepsilon^2)$, so with $\varepsilon = 10^{-5}$ the relative error should be below $10^{-6}$.
"""),
code(r"""
def loss_of(wv):
    return float(np.sum(conv2d(x, wv, b, 2, 1) * dout))
_, dw, _ = conv2d_backward(x, w, dout, 2, 1)
eps, worst = 1e-5, 0.0
for idx in [(0, 0, 0, 0), (1, 2, 1, 3), (2, 1, 2, 2), (0, 2, 0, 1)]:
    e = np.zeros_like(w); e[idx] = eps
    fd = (loss_of(w + e) - loss_of(w - e)) / (2 * eps)
    worst = max(worst, abs(fd - dw[idx]) / max(1e-12, abs(dw[idx])))
print(f"worst relative error, finite difference vs analytic dW: {worst:.1e}")
"""),
md(r"""
### 3.2 A complete small CNN, forward and backward, against TensorFlow
conv (3 x 3, valid) -> ReLU -> global average pool -> dense -> softmax cross-entropy. The NumPy backward pass chains the rules of 2.6; TensorFlow's `GradientTape` differentiates the same graph automatically. Same weights in, same loss and same gradients out.
"""),
code(r"""
def tiny_cnn_np(X, W, b, Wd, bd, labels):
    Z = conv2d(X, W, b); A = np.maximum(Z, 0); g = A.mean(axis=(1, 2)); logits = g @ Wd + bd
    P = np.exp(logits - logits.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    N = len(labels); T = np.eye(Wd.shape[1])[labels]
    loss = -np.mean(np.log(P[np.arange(N), labels]))
    dlog = (P - T) / N
    dWd, dbd = g.T @ dlog, dlog.sum(0)
    dg = dlog @ Wd.T
    dA = np.broadcast_to(dg[:, None, None, :] / (A.shape[1] * A.shape[2]), A.shape)
    dZ = dA * (Z > 0)
    _, dW, db = conv2d_backward(X, W, dZ)
    return loss, dW, db, dWd, dbd
Xs, ys, _ = wafer_pattern_maps(4, seed=1)
Xs = Xs[:8, :, :, None].astype(float); ys = ys[:8]
W0 = rng.normal(0, 0.5, (3, 3, 1, 6)); b0 = rng.normal(0, 0.1, 6); Wd0 = rng.normal(0, 0.5, (6, 6)); bd0 = np.zeros(6)
loss_np, *grads_np = tiny_cnn_np(Xs, W0, b0, Wd0, bd0, ys)
vs = [tf.Variable(v) for v in (W0, b0, Wd0, bd0)]
with tf.GradientTape() as tape:
    Z = tf.nn.relu(tf.nn.conv2d(Xs, vs[0], 1, "VALID") + vs[1])
    logits = tf.reduce_mean(Z, axis=[1, 2]) @ vs[2] + vs[3]
    loss_tf = tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(ys, logits))
grads_tf = tape.gradient(loss_tf, vs)
d_net = max(np.abs(a - g.numpy()).max() for a, g in zip(grads_np, grads_tf))
print(f"loss NumPy {loss_np:.10f}  TF {loss_tf.numpy():.10f}; max |gradient diff| over all parameters {d_net:.1e}")
check("Part 3 tiny CNN loss NumPy = TF", loss_np, float(loss_tf.numpy()), tol=1e-10)
check("Part 3 tiny CNN gradients NumPy = TF", bool(d_net < 1e-10), True)
check("Part 3 conv2d forward/backward = tf.nn.conv2d", bool(max(max(v) for v in match.values()) < 1e-10), True)
"""),
md(r"""
### 3.3 Output size and receptive field, checked against TensorFlow shapes
"""),
code(r"""
def same_out(n, s):
    return -(-n // s)          # ceil(n / s)
def receptive_field(layers):
    r, j = 1, 1
    for k, s in layers:
        r, j = r + (k - 1) * j, j * s
    return r
for n, k, s in [(26, 3, 1), (26, 3, 2), (25, 5, 2), (128, 7, 3)]:
    tv = tf.nn.conv1d(np.zeros((1, n, 1)), np.zeros((k, 1, 1)), s, "VALID").shape[1]
    ts = tf.nn.conv1d(np.zeros((1, n, 1)), np.zeros((k, 1, 1)), s, "SAME").shape[1]
    print(f"n={n:3d} k={k} s={s}: valid formula {out_size(n, k, s)} TF {tv} | same formula {same_out(n, s)} TF {ts}")
stack = [(3, 1), (2, 2), (3, 1), (2, 2), (3, 1)]
print("receptive field of conv3-pool2-conv3-pool2-conv3:", receptive_field(stack), "dies (the map is 26 wide)")
""")]
# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. Statistics behind it
**The inductive bias.** Goodfellow (p.361) describes a conv layer as a fully connected layer with an *infinitely strong prior* on its weights: they are zero outside a small window and identical (shifted) at every position. A strong prior means fewer effective parameters, so much less data is needed, **if the prior is true**. For wafer maps it mostly is: a scratch is a scratch wherever it lies. Where the prior is false (a defect class defined by its absolute position, like "notch-side edge"), a pure conv + global pool model cannot learn it; you must give it the position (extra coordinate channels) or keep a flatten head.
**Equivariance vs invariance.** Convolution is *equivariant*: shift the input and the feature map shifts by the same amount, $\text{conv}(\text{shift}(x)) = \text{shift}(\text{conv}(x))$. Pooling, and especially global pooling, turns that into *invariance*: the class score does not move. The cell below checks equivariance numerically.
**What the parameter budget buys.** The three-layer wafer CNN of part 6 has a few thousand weights. A single dense layer from the 676 dies to only 64 hidden units already has 43 000. Fewer parameters with the right structure means lower variance (m07 bias-variance) at the same bias.
"""),
code(r"""
k3 = np.array([-1.0, 2.0, -1.0])[:, None, None]
xa = x1[:1, :, :1]
shifted = np.roll(xa, 4, axis=1)
ya, yb = conv1d(xa, k3, np.zeros(1)), conv1d(shifted, k3, np.zeros(1))
print("equivariance: max |conv(shift x) - shift(conv x)| on the interior =",
      f"{np.abs(yb[:, 4:] - ya[:, :-4]).max():.1e}")
dense_params = 26 * 26 * 64 + 64
conv_params = 3 * 3 * 1 * 8 + 8
print(f"dense 676 -> 64 units: {dense_params} weights; Conv2D(8, 3x3) on the same map: {conv_params} weights")
""")]
# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data
**Wafer maps as images.** One die = one pixel. Channel 1 holds 1 for a failing die and 0 for a passing or off-wafer die (`wafer_pattern_maps`); you can add a second channel with the wafer mask so the model can tell "off-wafer" from "passed". Real maps from different products have different die counts: resample them to one grid (e.g. 26 x 26 or 64 x 64, nearest neighbour so that a fail stays a fail) before training.
**Waveforms as 1-channel sequences.** Shape `(n_records, length, 1)`. Scale by a fixed engineering range (here the step amplitude is already about 1 V) or standardise with the **training** mean and sd only.
**Class balance.** Production data are dominated by "none"; the defect classes you care about may be 1 % each. Report per-class recall (confusion matrix), not only accuracy (part 7), and use class weights or resampling.
**Splits.** Split by wafer, and in production by **lot**: neighbouring wafers of one lot share their signature, so a random split leaks (m41).
**Augmentation.** Wafer signatures do not depend on orientation: rotating by 90 degrees and flipping gives 8 valid copies of each map for free. Waveform shapes do not depend on the step time: random shifts are valid augmentation. Never augment the test set.
"""),
code(r"""
X, y, mask = wafer_pattern_maps(150, seed=0)
print("maps:", X.shape, "labels per class:", np.bincount(y), "fraction of on-wafer dies:", mask.mean().round(3))
fig, axs = plt.subplots(1, 6, figsize=(12, 2.4))
for k, ax in enumerate(axs):
    ax.imshow(np.where(mask, X[np.where(y == k)[0][0]], np.nan), cmap="Reds", vmin=0, vmax=1)
    ax.set_title(WAFER_CLASSES[k]); ax.axis("off")
plt.tight_layout(); plt.show()
n_tr, n_va = 600, 150
Xtr, ytr = X[:n_tr, :, :, None], y[:n_tr]
Xva, yva = X[n_tr:n_tr + n_va, :, :, None], y[n_tr:n_tr + n_va]
Xte, yte = X[n_tr + n_va:, :, :, None], y[n_tr + n_va:]
print("train / validation / test:", len(ytr), len(yva), len(yte))
""")]
# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library version (Keras)
**`tf.keras.layers.Conv2D(filters, kernel_size, strides=1, padding="valid", activation=None, use_bias=True, kernel_initializer="glorot_uniform")`**
- `filters` ($F$): how many different patterns the layer looks for = number of output feature maps. Recommended 8-32 in the first layer for small maps, doubling after each pooling, because pooling halves the positions and you can afford more channels.
- `kernel_size` ($k$): window size. Recommended 3 (x 3): two stacked 3 x 3 convs see 5 x 5 with fewer weights (18 vs 25 per channel pair) and an extra non-linearity.
- `strides` ($s$): jump between windows; 1 keeps full resolution, 2 halves it (an alternative to pooling). Recommended 1 plus explicit pooling while learning.
- `padding`: `"valid"` shrinks the map by $k-1$; `"same"` keeps the size $\lceil n/s \rceil$ and lets edge dies be seen as often as centre dies. Recommended `"same"` for wafer maps, because edge patterns live exactly at the border.
- `activation`: `"relu"` (m31); recommended, cheap and keeps gradients alive.
- `kernel_initializer`: Glorot / He scaling (m32); the default is fine for ReLU at this depth.
**`MaxPooling2D(pool_size=2)`**: keeps the strongest response in each 2 x 2 block; recommended 2 (larger throws away too much position too early). **`GlobalAveragePooling2D()`**: one number per feature map, so the head does not depend on where the pattern is and the model has far fewer weights than with `Flatten()`.
**`Dense(n_classes)`** with no activation outputs logits; pair it with `SparseCategoricalCrossentropy(from_logits=True)` (numerically stable softmax inside the loss) when the labels are integers 0..K-1.
**Training:** `Adam(learning_rate=3e-3)` (m32; 1e-3 to 3e-3 is safe for small CNNs), `batch_size=32` (small batches = more updates per epoch on small data), `epochs` = enough for the validation loss to flatten (here 25), `EarlyStopping(patience=5, restore_best_weights=True)` to stop at the best validation epoch.
**First, same weights = same output:** a Keras `Conv2D` layer is exactly the `conv2d` of part 3.
"""),
code(r"""
tf.keras.utils.set_random_seed(0)
layer = tf.keras.layers.Conv2D(4, 3, strides=2, padding="valid")
xin = rng.normal(size=(2, 11, 11, 3)).astype(np.float32)
y_keras = layer(xin).numpy()
Wk, bk = [v.numpy() for v in layer.weights]
d_layer = np.abs(conv2d(xin.astype(float), Wk.astype(float), bk.astype(float), stride=2) - y_keras).max()
print(f"Keras Conv2D vs NumPy conv2d, same weights: max |diff| = {d_layer:.1e} (float32 rounding)")
check("Part 6 Keras Conv2D = NumPy conv2d", bool(d_layer < 1e-5), True)
"""),
md(r"""
**Train the wafer-map CNN on the GPU.** The training set is augmented with the four 90-degree rotations (orientation does not change the class).
"""),
code(r"""
def wafer_cnn(n_classes=6, size=26):
    return tf.keras.Sequential([
        tf.keras.Input((size, size, 1)),
        tf.keras.layers.Conv2D(8, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(2),
        tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(2),
        tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu"),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(n_classes)])
def compile_fit(model, Xa, ya, Xv, yv, epochs=25, lr=3e-3):
    model.compile(tf.keras.optimizers.Adam(lr), tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=["accuracy"])
    with tf.device(DEVICE):
        h = model.fit(Xa, ya, validation_data=(Xv, yv), epochs=epochs, batch_size=32, verbose=0,
                      callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])
    return h
Xaug = np.concatenate([np.rot90(Xtr, r, axes=(1, 2)) for r in range(4)])
yaug = np.tile(ytr, 4)
tf.keras.utils.set_random_seed(0)
cnn = wafer_cnn()
t0 = time.time()
hist = compile_fit(cnn, Xaug, yaug, Xva, yva)
print("trained on:", cnn.weights[0].value.device, f"in {time.time() - t0:.1f} s; parameters:", cnn.count_params())
pred = cnn.predict(Xte, verbose=0).argmax(1)
acc_cnn = float((pred == yte).mean())
cm = np.zeros((6, 6), int)
np.add.at(cm, (yte, pred), 1)
print(f"test accuracy {acc_cnn:.3f}")
print("confusion matrix (rows = true, columns = predicted):", WAFER_CLASSES)
print(cm)
fig, ax = new_figure("Wafer CNN learning curve", "epoch", "accuracy")
ax.plot(hist.history["accuracy"], label="train"); ax.plot(hist.history["val_accuracy"], label="validation")
ax.legend(); plt.show()
"""),
md(r"""
**Compare with a dense network (MLP) on the flattened map.** Same data, no augmentation for the MLP (rotation would not help it learn a shift-free pattern anyway).
"""),
code(r"""
tf.keras.utils.set_random_seed(0)
mlp = tf.keras.Sequential([tf.keras.Input((26, 26, 1)), tf.keras.layers.Flatten(),
                           tf.keras.layers.Dense(64, activation="relu"), tf.keras.layers.Dense(6)])
compile_fit(mlp, Xtr, ytr, Xva, yva)
acc_mlp = float((mlp.predict(Xte, verbose=0).argmax(1) == yte).mean())
print(f"CNN: {cnn.count_params()} parameters, test accuracy {acc_cnn:.3f}")
print(f"MLP: {mlp.count_params()} parameters, test accuracy {acc_mlp:.3f}")
"""),
md(r"""
**1-D CNN on settling waveforms.** `Conv1D` has the same parameters as `Conv2D` with one spatial axis. `GlobalMaxPooling1D` asks "did the feature fire anywhere in the record", which suits a glitch that can occur at any sample.
"""),
code(r"""
Xv_all, yv_all = waveform_classes(200, seed=0)
Xv_all = Xv_all[:, :, None]
tr, va = 500, 650
tf.keras.utils.set_random_seed(0)
cnn1d = tf.keras.Sequential([
    tf.keras.Input((128, 1)),
    tf.keras.layers.Conv1D(8, 5, padding="same", activation="relu"),
    tf.keras.layers.MaxPooling1D(2),
    tf.keras.layers.Conv1D(16, 5, padding="same", activation="relu"),
    tf.keras.layers.GlobalMaxPooling1D(),
    tf.keras.layers.Dense(4)])
compile_fit(cnn1d, Xv_all[:tr], yv_all[:tr], Xv_all[tr:va], yv_all[tr:va], epochs=30)
acc_1d = float((cnn1d.predict(Xv_all[va:], verbose=0).argmax(1) == yv_all[va:]).mean())
print("trained on:", cnn1d.weights[0].value.device, f"| waveform test accuracy {acc_1d:.3f}", WAVE_CLASSES)
""")]
# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes (each with a check you can run)
1. **Receptive field too small.** One 3 x 3 conv plus global pooling only counts local textures: "edge" and "ring" both look like dense blobs of fails locally, "centre" too. Check: train the shallow model below and read its confusion matrix; compute `receptive_field` for your stack and compare it with the pattern size.
2. **Overfitting a small set.** 60 maps for 3000 weights: training accuracy runs to 1 while validation lags. Check: plot both curves (part 6); fix with augmentation, early stopping, fewer filters, dropout (m32).
3. **The accuracy paradox.** If 94 % of production wafers are "none", a model that always says "none" scores 94 %. Check: per-class recall from the confusion matrix, and the "always majority class" baseline.
4. **Leakage across wafers of one lot.** Check: split by lot ID and compare with a random split; a big drop means leakage (m41).
5. **Absolute-position classes.** Global pooling throws position away; if a class is defined by where it is (notch side), add coordinate channels. Check: shift the test maps and see if predictions change when they should not (or should).
"""),
code(r"""
tf.keras.utils.set_random_seed(0)
shallow = tf.keras.Sequential([tf.keras.Input((26, 26, 1)), tf.keras.layers.Conv2D(8, 3, padding="same", activation="relu"),
                               tf.keras.layers.GlobalAveragePooling2D(), tf.keras.layers.Dense(6)])
compile_fit(shallow, Xaug, yaug, Xva, yva)
p_sh = shallow.predict(Xte, verbose=0).argmax(1)
acc_shallow = float((p_sh == yte).mean())
print(f"shallow (receptive field {receptive_field([(3, 1)])}) test accuracy {acc_shallow:.3f} vs deep CNN {acc_cnn:.3f}")
tf.keras.utils.set_random_seed(0)
small = wafer_cnn()
h_small = compile_fit(small, Xtr[:60], ytr[:60], Xva, yva, epochs=40)
print(f"trained on 60 maps: final train accuracy {h_small.history['accuracy'][-1]:.2f}, "
      f"best validation accuracy {max(h_small.history['val_accuracy']):.2f}")
counts = np.array([940, 12, 15, 10, 8, 15])            # a realistic production mix per 1000 wafers
always_none = counts[0] / counts.sum()
print(f"accuracy of 'always none' on that mix: {always_none:.3f}, its recall for every defect class: 0")
""")]
# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to electronics / test data
**Module -> data science -> electronics.**
- *Sliding dot product with shared weights* -> **pattern detection in grids and sequences** (computer vision, signal classification) -> **wafer-map defect-pattern classification** (centre / edge / scratch / ring / random) that routes wafers to the right fab investigation: a centre blob points at deposition or CMP uniformity, an edge ring at edge bead or clamp, a scratch at handling, a ring at a thermal or etch radial profile, random at particles.
- *1-D convolution* -> **time-series shape classification** -> **waveform screening**: settling, glitches and ringing in ADC/DAC step responses or power-up sequences captured by the digitiser, without hand-tuned thresholds per feature.
- *Receptive field and pooling* -> **multi-scale features** -> scratches (thin, long) need a long receptive field along one axis; spot defects need only a local one.
**Recipe for your own maps:** export bin per die from STDF (x, y, soft bin) -> one 0/1 fail map per wafer and bin group -> resample to a fixed grid -> label a few hundred wafers (or start from WM-811K-style labels) -> train this CNN with rotation augmentation and a lot-wise split -> report per-class recall -> use the predicted class plus its probability to sort wafers for review.
**Results of this lesson:**
"""),
code(r"""
print(f"wafer-map CNN test accuracy {acc_cnn:.3f} ({cnn.count_params()} weights), MLP {acc_mlp:.3f} ({mlp.count_params()} weights), "
      f"shallow 1-layer CNN {acc_shallow:.3f}")
print(f"waveform 1-D CNN test accuracy {acc_1d:.3f}")
check("Part 8 deep CNN beats the shallow CNN", bool(acc_cnn > acc_shallow), True)
check("Part 8 wafer CNN test accuracy above 0.85", bool(acc_cnn > 0.85), True)
check("Part 8 waveform CNN test accuracy above 0.9", bool(acc_1d > 0.9), True)
"""),
md(r"""
**Next:** the assignment (`assignment.ipynb`) rebuilds the pieces: output size, conv1d / conv2d, max pool, the conv backward pass, the receptive field, parameter counts, equivariance, and a trained wafer CNN. Then m34 turns from space to time: recurrent networks for drift and temperature-ramp sequences.
""")]
# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = SETUP_LESSON.replace('set_module("m33_cnn")', 'set_module("m33_cnn")\nfrom dslearn.grader import check_function, summary')
TASKS = [
    (r"""**Task 1 (output size).** Write `out_size(n, k, s, p)` = the number of outputs of a convolution along one axis: input length `n`, kernel `k`, stride `s`, padding `p` on each side.""",
     "def out_size(n, k, s, p):\n    raise NotImplementedError  # YOUR CODE HERE",
     "def out_size(n, k, s, p):\n    return (n + 2 * p - k) // s + 1",
     r"""check_function("T1 out_size", out_size, [((26, 3, 1, 0), 24), ((26, 3, 1, 1), 26), ((26, 3, 2, 1), 13), ((128, 7, 3, 0), 41), ((5, 5, 1, 0), 1)])"""),
    (r"""**Task 2 (1-D sliding dot product).** For the waveform `x2` and kernel `k2` below, store in `y2` the valid cross-correlation $y_i = \sum_m k_m x_{i+m}$ (no padding, stride 1), written with a loop or slicing (not `np.correlate`).
```python
x2 = waveform_classes(5, seed=3)[0][0].astype(float); k2 = np.array([-1.0, 2.0, -1.0])
```""",
     "x2 = waveform_classes(5, seed=3)[0][0].astype(float)\nk2 = np.array([-1.0, 2.0, -1.0])\ny2 = None  # YOUR CODE HERE",
     "x2 = waveform_classes(5, seed=3)[0][0].astype(float)\nk2 = np.array([-1.0, 2.0, -1.0])\ny2 = np.array([x2[i:i + 3] @ k2 for i in range(len(x2) - 2)])",
     r"""check_array("T2 y2", y2, np.correlate(x2, k2, mode="valid"), tol=1e-10)"""),
    (r"""**Task 3 (conv2d from scratch).** Write `conv2d(x, w, b, stride, pad)` for channels-last tensors: `x` (N, H, W, C), `w` (kh, kw, C, F), `b` (F,), zero padding `pad` on each side. It must equal `tf.nn.conv2d` plus the bias.""",
     "def conv2d(x, w, b, stride=1, pad=0):\n    raise NotImplementedError  # YOUR CODE HERE",
     "def conv2d(x, w, b, stride=1, pad=0):\n    x = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0)))\n    kh, kw, _, F = w.shape\n    Ho, Wo = (x.shape[1] - kh) // stride + 1, (x.shape[2] - kw) // stride + 1\n    out = np.zeros((x.shape[0], Ho, Wo, F))\n    for i in range(Ho):\n        for j in range(Wo):\n            out[:, i, j, :] = np.tensordot(x[:, i * stride:i * stride + kh, j * stride:j * stride + kw, :], w, axes=([1, 2, 3], [0, 1, 2]))\n    return out + b",
     r"""_r = np.random.default_rng(7)
_x, _w, _b = _r.normal(size=(2, 10, 9, 3)), _r.normal(size=(3, 2, 3, 5)), _r.normal(size=5)
for _s, _p in [(1, 0), (2, 1), (3, 2)]:
    _e = tf.nn.conv2d(np.pad(_x, ((0, 0), (_p, _p), (_p, _p), (0, 0))), _w, _s, "VALID").numpy() + _b
    check_array(f"T3 conv2d stride {_s} pad {_p}", conv2d(_x, _w, _b, _s, _p), _e, tol=1e-9)"""),
    (r"""**Task 4 (parameter sharing).** Store `p_conv` = the number of parameters (weights + biases) of `Conv2D(16, 3)` applied to an input with 8 channels, and `p_dense` = the parameters of a dense layer mapping a flattened 26 x 26 x 8 input to a flattened 26 x 26 x 16 output (with biases).""",
     "p_conv = None  # YOUR CODE HERE\np_dense = None",
     "p_conv = 3 * 3 * 8 * 16 + 16\np_dense = (26 * 26 * 8) * (26 * 26 * 16) + 26 * 26 * 16",
     r"""_l = tf.keras.layers.Conv2D(16, 3); _l.build((None, 26, 26, 8))
check("T4 p_conv = Keras count_params", p_conv, _l.count_params())
check("T4 p_dense", p_dense, 5408 * 10816 + 10816)"""),
    (r"""**Task 5 (max pooling).** Write `maxpool2d(a, q)`: non-overlapping $q \times q$ max pooling (stride $q$, rows / columns that do not fill a block are dropped) for `a` of shape (N, H, W, C).""",
     "def maxpool2d(a, q=2):\n    raise NotImplementedError  # YOUR CODE HERE",
     "def maxpool2d(a, q=2):\n    N, H, W, C = a.shape\n    return a[:, :H // q * q, :W // q * q, :].reshape(N, H // q, q, W // q, q, C).max(axis=(2, 4))",
     r"""_a = np.random.default_rng(8).normal(size=(2, 9, 8, 3))
check_array("T5 maxpool2d q=2", maxpool2d(_a, 2), tf.nn.max_pool2d(_a, 2, 2, "VALID").numpy())
check_array("T5 maxpool2d q=3", maxpool2d(_a, 3), tf.nn.max_pool2d(_a, 3, 3, "VALID").numpy())"""),
    (r"""**Task 6 (backprop through a conv layer).** Write `conv2d_grads(x, w, dout)` for stride 1 and no padding, returning `(dw, db)`: $\partial L/\partial W_{u,v,c,f} = \sum_{n,i,j}\delta_{n,i,j,f}X_{n,i+u,j+v,c}$ and $\partial L/\partial b_f = \sum_{n,i,j}\delta_{n,i,j,f}$.""",
     "def conv2d_grads(x, w, dout):\n    raise NotImplementedError  # YOUR CODE HERE",
     "def conv2d_grads(x, w, dout):\n    kh, kw = w.shape[:2]\n    dw = np.zeros_like(w)\n    for i in range(dout.shape[1]):\n        for j in range(dout.shape[2]):\n            dw += np.tensordot(x[:, i:i + kh, j:j + kw, :], dout[:, i, j, :], axes=([0], [0]))\n    return dw, dout.sum(axis=(0, 1, 2))",
     r"""_r = np.random.default_rng(9)
_x, _w = _r.normal(size=(3, 8, 8, 2)), _r.normal(size=(3, 3, 2, 4))
_d = _r.normal(size=(3, 6, 6, 4))
_wt, _bt = tf.Variable(_w), tf.Variable(np.zeros(4))
with tf.GradientTape() as _tp:
    _L = tf.reduce_sum((tf.nn.conv2d(_x, _wt, 1, "VALID") + _bt) * _d)
_gw, _gb = _tp.gradient(_L, [_wt, _bt])
_dw, _db = conv2d_grads(_x, _w, _d)
check_array("T6 dW = GradientTape", _dw, _gw.numpy(), tol=1e-9)
check_array("T6 db = GradientTape", _db, _gb.numpy(), tol=1e-9)"""),
    (r"""**Task 7 (receptive field).** Write `receptive_field(layers)` where `layers` is a list of `(kernel, stride)` per layer (pooling = `(q, q)`), using $r_\ell = r_{\ell-1} + (k_\ell - 1)j_{\ell-1}$, $j_\ell = j_{\ell-1}s_\ell$, $r_0 = j_0 = 1$.""",
     "def receptive_field(layers):\n    raise NotImplementedError  # YOUR CODE HERE",
     "def receptive_field(layers):\n    r, j = 1, 1\n    for k, s in layers:\n        r, j = r + (k - 1) * j, j * s\n    return r",
     r"""check_function("T7 receptive_field", receptive_field, [([(3, 1)], 3), ([(3, 1), (3, 1)], 5), ([(3, 1), (2, 2), (3, 1), (2, 2), (3, 1)], 18), ([(7, 2), (3, 2), (3, 1)], 19)])"""),
    (r"""**Task 8 ("same" padding).** TensorFlow `padding="same"` uses total padding $P = \max((\lceil n/s\rceil - 1)s + k - n, 0)$ with $\lfloor P/2\rfloor$ on the left. Write `same_padding(n, k, s)` returning `(left, right, n_out)`.""",
     "def same_padding(n, k, s):\n    raise NotImplementedError  # YOUR CODE HERE",
     "def same_padding(n, k, s):\n    n_out = -(-n // s)\n    P = max((n_out - 1) * s + k - n, 0)\n    return P // 2, P - P // 2, n_out",
     r"""_cases = [(26, 3, 1), (26, 4, 2), (25, 5, 2), (10, 3, 3)]
check_function("T8 same_padding", same_padding, [((n, k, s), np.array((max((-(-n // s) - 1) * s + k - n, 0) // 2, max((-(-n // s) - 1) * s + k - n, 0) - max((-(-n // s) - 1) * s + k - n, 0) // 2, -(-n // s)))) for n, k, s in _cases])
for n, k, s in _cases:
    check(f"T8 n_out = TF 'SAME' shape for n={n} k={k} s={s}", same_padding(n, k, s)[2], tf.nn.conv1d(np.zeros((1, n, 1)), np.zeros((k, 1, 1)), s, "SAME").shape[1])"""),
    (r"""**Task 9 (equivariance).** With your `conv2d` and the kernel `w9` below, store `f_orig` = conv of the wafer map `m9`, and `f_shift` = conv of `m9` rolled by 3 columns to the right (`np.roll(m9, 3, axis=2)`). Then store `max_diff` = max |`f_shift[:, :, 3:, :]` - `f_orig[:, :, :-3, :]`| (valid conv, stride 1).
```python
m9 = wafer_pattern_maps(2, seed=5)[0][:1, :, :, None].astype(float); w9 = np.random.default_rng(1).normal(size=(3, 3, 1, 2))
```""",
     "m9 = wafer_pattern_maps(2, seed=5)[0][:1, :, :, None].astype(float)\nw9 = np.random.default_rng(1).normal(size=(3, 3, 1, 2))\nf_orig = None  # YOUR CODE HERE\nf_shift = None\nmax_diff = None",
     "m9 = wafer_pattern_maps(2, seed=5)[0][:1, :, :, None].astype(float)\nw9 = np.random.default_rng(1).normal(size=(3, 3, 1, 2))\nf_orig = conv2d(m9, w9, np.zeros(2))\nf_shift = conv2d(np.roll(m9, 3, axis=2), w9, np.zeros(2))\nmax_diff = float(np.abs(f_shift[:, :, 3:, :] - f_orig[:, :, :-3, :]).max())",
     r"""check_array("T9 f_orig", f_orig, tf.nn.conv2d(m9, w9, 1, "VALID").numpy(), tol=1e-9)
check("T9 conv is shift-equivariant (max_diff ~ 0)", max_diff, 0.0, tol=1e-9)"""),
    (r"""**Task 10 (train a wafer-map CNN on the GPU).** Using `X10, y10` below (first 600 maps train, rest test), build and train a Keras CNN (e.g. Conv2D 8 -> pool -> Conv2D 16 -> pool -> Conv2D 16 -> GlobalAveragePooling2D -> Dense 6, `padding="same"`, Adam 3e-3, 25 epochs, rotation augmentation). Store `model10` and `acc10` = test accuracy (fraction).
```python
X10, y10, _ = wafer_pattern_maps(130, seed=11); X10 = X10[..., None]
```""",
     "X10, y10, _ = wafer_pattern_maps(130, seed=11)\nX10 = X10[..., None]\ntf.keras.utils.set_random_seed(0)\nmodel10 = None  # YOUR CODE HERE\nacc10 = None",
     "X10, y10, _ = wafer_pattern_maps(130, seed=11)\nX10 = X10[..., None]\ntf.keras.utils.set_random_seed(0)\nmodel10 = tf.keras.Sequential([\n    tf.keras.Input((26, 26, 1)),\n    tf.keras.layers.Conv2D(8, 3, padding=\"same\", activation=\"relu\"), tf.keras.layers.MaxPooling2D(2),\n    tf.keras.layers.Conv2D(16, 3, padding=\"same\", activation=\"relu\"), tf.keras.layers.MaxPooling2D(2),\n    tf.keras.layers.Conv2D(16, 3, padding=\"same\", activation=\"relu\"), tf.keras.layers.GlobalAveragePooling2D(),\n    tf.keras.layers.Dense(6)])\nmodel10.compile(tf.keras.optimizers.Adam(3e-3), tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=[\"accuracy\"])\n_Xa = np.concatenate([np.rot90(X10[:600], r, axes=(1, 2)) for r in range(4)])\nwith tf.device(DEVICE):\n    model10.fit(_Xa, np.tile(y10[:600], 4), epochs=25, batch_size=32, verbose=0)\nprint(\"trained on:\", model10.weights[0].value.device)\nacc10 = float((model10.predict(X10[600:], verbose=0).argmax(1) == y10[600:]).mean())\nprint(\"test accuracy\", acc10)",
     r"""_acc = float((model10.predict(X10[600:], verbose=0).argmax(1) == y10[600:]).mean())
check("T10 acc10 is the test accuracy of model10", acc10, _acc, tol=1e-6)
check("T10 test accuracy above 0.85", bool(acc10 > 0.85), True)"""),
    (r"""**Task 11 (interpretation).** Answer with `True` / `False`:
- `params_grow_with_image`: does the number of weights of a Conv2D layer grow with the image size?
- `pool_has_weights`: does a max-pooling layer have trainable weights?
- `gap_is_shift_invariant`: is the output of global average pooling (on a 'same'-padded feature map, away from borders) unchanged when the pattern is shifted?
- `accuracy_enough`: with 94 % "none" wafers, is 95 % accuracy alone enough to trust the defect classes?""",
     "params_grow_with_image = None  # YOUR CODE HERE\npool_has_weights = None\ngap_is_shift_invariant = None\naccuracy_enough = None",
     "params_grow_with_image = False\npool_has_weights = False\ngap_is_shift_invariant = True\naccuracy_enough = False",
     r"""check("T11 params_grow_with_image", params_grow_with_image, False)
check("T11 pool_has_weights", pool_has_weights, False)
check("T11 gap_is_shift_invariant", gap_is_shift_invariant, True)
check("T11 accuracy_enough", accuracy_enough, False)"""),
]
def build(kind: str):
    head = (f"# m33 Convolutional networks (CNN): {kind}\n\n"
            "Data: `wafer_pattern_maps` (26 x 26 fail maps, 6 classes: none, centre, edge, scratch, ring, random) and "
            "`waveform_classes` (settling waveforms) from `dslearn.data_m33_m34`. "
            "Write your code in the cells marked `# YOUR CODE HERE`, then run the check cell below it. "
            "Tasks build on each other: run them in order.")
    cells = [md(head), code(SETUP_ASSIGN)]
    for text, blank, answer, chk in TASKS:
        cells += [md(text), code(answer if kind == "solution" else blank), code(chk)]
    cells.append(code("summary()"))
    return new_notebook(cells=cells, metadata=KERNEL)
def build_assets() -> None:
    """Train the page's CNNs once (GPU) and save the results the Streamlit page shows (no training on reruns)."""
    import os
    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    sys.path.insert(0, str(REPO))
    import numpy as np
    import tensorflow as tf
    from dslearn.data_m33_m34 import WAFER_CLASSES, WAVE_CLASSES, wafer_pattern_maps, waveform_classes
    gpus = tf.config.list_physical_devices("GPU")
    print("assets: GPU devices", gpus)
    if not gpus and os.environ.get("DSLEARN_ALLOW_CPU") != "1":
        raise RuntimeError("no GPU visible; put the CUDA libs on LD_LIBRARY_PATH or set DSLEARN_ALLOW_CPU=1")
    def fit(model, Xa, ya, Xv, yv, epochs):
        model.compile(tf.keras.optimizers.Adam(3e-3), tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                      metrics=["accuracy"])
        h = model.fit(Xa, ya, validation_data=(Xv, yv), epochs=epochs, batch_size=32, verbose=0,
                      callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])
        return h.history
    L = tf.keras.layers
    X, y, _ = wafer_pattern_maps(150, seed=0)
    X = X[..., None]
    Xtr, ytr, Xva, yva, Xte, yte = X[:600], y[:600], X[600:750], y[600:750], X[750:], y[750:]
    Xaug, yaug = np.concatenate([np.rot90(Xtr, r, axes=(1, 2)) for r in range(4)]), np.tile(ytr, 4)
    out = {"wafer_classes": WAFER_CLASSES, "wave_classes": WAVE_CLASSES, "device": str(gpus[0].name if gpus else "CPU"),
           "models": {}}
    specs = {
        "deep 2-D CNN (3 conv + 2 pool + GAP)": [L.Conv2D(8, 3, padding="same", activation="relu"), L.MaxPooling2D(2),
                                                 L.Conv2D(16, 3, padding="same", activation="relu"), L.MaxPooling2D(2),
                                                 L.Conv2D(16, 3, padding="same", activation="relu"),
                                                 L.GlobalAveragePooling2D(), L.Dense(6)],
        "shallow 2-D CNN (1 conv + GAP)": [L.Conv2D(8, 3, padding="same", activation="relu"),
                                           L.GlobalAveragePooling2D(), L.Dense(6)],
        "dense MLP (Flatten + 64 units)": [L.Flatten(), L.Dense(64, activation="relu"), L.Dense(6)],
    }
    for name, layers in specs.items():
        tf.keras.utils.set_random_seed(0)
        m = tf.keras.Sequential([tf.keras.Input((26, 26, 1))] + layers)
        aug = not name.startswith("dense")
        hist = fit(m, Xaug if aug else Xtr, yaug if aug else ytr, Xva, yva, 25)
        pred = m.predict(Xte, verbose=0).argmax(1)
        cm = np.zeros((6, 6), int)
        np.add.at(cm, (yte, pred), 1)
        rec = {"accuracy": float((pred == yte).mean()), "params": int(m.count_params()), "confusion": cm.tolist(),
               "train_acc": [float(v) for v in hist["accuracy"]], "val_acc": [float(v) for v in hist["val_accuracy"]],
               "kind": "wafer"}
        if name.startswith("deep"):
            rec["kernels"] = m.layers[0].get_weights()[0][:, :, 0, :].transpose(2, 0, 1).round(4).tolist()
        out["models"][name] = rec
        print(f"assets: {name}: accuracy {rec['accuracy']:.3f}, params {rec['params']}")
    Xw, yw = waveform_classes(200, seed=0)
    Xw = Xw[..., None]
    tf.keras.utils.set_random_seed(0)
    m1 = tf.keras.Sequential([tf.keras.Input((128, 1)), L.Conv1D(8, 5, padding="same", activation="relu"),
                              L.MaxPooling1D(2), L.Conv1D(16, 5, padding="same", activation="relu"),
                              L.GlobalMaxPooling1D(), L.Dense(4)])
    hist = fit(m1, Xw[:500], yw[:500], Xw[500:650], yw[500:650], 30)
    pred = m1.predict(Xw[650:], verbose=0).argmax(1)
    cm = np.zeros((4, 4), int)
    np.add.at(cm, (yw[650:], pred), 1)
    out["models"]["1-D CNN on settling waveforms"] = {
        "accuracy": float((pred == yw[650:]).mean()), "params": int(m1.count_params()), "confusion": cm.tolist(),
        "train_acc": [float(v) for v in hist["accuracy"]], "val_acc": [float(v) for v in hist["val_accuracy"]],
        "kind": "wave", "kernels": m1.layers[0].get_weights()[0][:, 0, :].T.round(4).tolist()}
    print(f"assets: 1-D CNN accuracy {out['models']['1-D CNN on settling waveforms']['accuracy']:.3f}")
    (OUT / "assets").mkdir(parents=True, exist_ok=True)
    (OUT / "assets" / "m33_results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", OUT / "assets" / "m33_results.json")
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    nbformat.write(new_notebook(cells=LESSON, metadata=KERNEL), OUT / "lesson.ipynb")
    nbformat.write(build("assignment"), OUT / "assignment.ipynb")
    nbformat.write(build("solution"), OUT / "solution.ipynb")
    print("wrote", sorted(p.name for p in OUT.glob("*.ipynb")))
    if "--no-assets" not in sys.argv:
        build_assets()
if __name__ == "__main__":
    main()

