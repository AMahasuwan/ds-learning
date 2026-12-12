"""Generate the m31 MLP + backprop notebooks (lesson, assignment, solution) with nbformat.
Run: conda run -n ds_learning python scripts/make_m31.py
Idempotent: overwrites the three notebooks in modules/b5_deep_learning/m31_mlp_backprop/.
Follows the full 8-part model template (course/module_template.md), same structure as make_m26.py.
"""
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
OUT = Path(__file__).resolve().parent.parent / "modules" / "b5_deep_learning" / "m31_mlp_backprop"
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
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from dslearn.data_m31_m32 import thermistor_adc_curve, ws_die_bins, standardise, WS_FEATURES, BIN_NAMES
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m31_mlp_backprop")
use_style()
np.set_printoptions(precision=5, suppress=True)
GPUS = tf.config.list_physical_devices("GPU")
print("TensorFlow", tf.__version__, "| GPUs:", GPUS)
assert GPUS, "No GPU visible to TensorFlow: check the kernel's LD_LIBRARY_PATH (scripts/env/install_env_hooks.sh)."
"""
LESSON = []
# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m31 MLP + backpropagation from scratch: lesson
**Question the model answers:** *"Given a die's wafer-sort parametrics (threshold voltage, ring-oscillator speed, supply current, leakage), which final-test bin will it land in?"* and *"Given a raw ADC code from an NTC thermistor, what is the temperature?"* Both answers are **curved** functions of the inputs: a straight line (m07) or a linear boundary (m09) is not enough.
A **multilayer perceptron (MLP)** builds a curved function by stacking many simple pieces: each **neuron** draws one straight line (a weighted sum), bends it with a **nonlinear activation**, and the next layer adds the bent pieces together. **Backpropagation** is the chain rule of calculus organised so that the gradient of the loss with respect to *every* weight costs about as much as one forward pass. You will build both from scratch in NumPy, check the gradient numerically, then show that Keras computes **exactly the same numbers** when given the same weights.
| Part | Content |
|---|---|
| 1 | How it thinks: neurons, activations, layers as bent-and-added lines |
| 2 | The math: forward pass, chain rule on a computational graph, vectorised backprop, softmax + cross-entropy gradient $P - Y$, universal approximation |
| 3 | Build it from scratch: NumPy MLP, finite-difference gradient check, training loop |
| 4 | Statistics: the MLP as maximum likelihood, logistic regression as a 0-hidden-layer MLP, what the hidden units learn |
| 5 | Data: scaling, one-hot targets, train / validation split |
| 6 | Library: Keras `Dense` / `Sequential` with identical weights (forward, gradients, one SGD step), then a GPU-trained model |
| 7 | Failure modes: unscaled inputs, too-large learning rate, zero initialisation (symmetry), dead ReLUs |
| 8 | Apply to test data: thermistor ADC calibration curve and WS-to-FT bin classification, graded assignment |
**Prerequisites:** m02 (chain rule, gradients), m05 (gradient descent), m06 (cross-entropy), m09 (logistic regression, softmax).
**References used in this module**
- Goodfellow, Bengio & Courville, *Deep Learning* › Deep Feedforward Networks › Gradient-Based Learning › p.201 (softmax output unit $\text{softmax}(z)_i = \exp(z_i)/\sum_j \exp(z_j)$; $\log\text{softmax}(z)_i = z_i - \log\sum_j\exp(z_j)$ does not saturate, so maximum likelihood trains well).
- Goodfellow et al. › Deep Feedforward Networks › Back-Propagation and Other Differentiation Algorithms › p.234 (back-propagation for MLP training: $H = \max\{0, XW^{(1)}\}$, cross-entropy cost plus weight decay, the table-filling / dynamic-programming view of backprop).
"""),
code(SETUP_LESSON)]
# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks
**One neuron** takes inputs $x_1..x_d$, forms a weighted sum $z = w_1x_1 + \dots + w_dx_d + b$ (a straight line / plane, exactly linear regression), and passes it through an **activation** $a = \phi(z)$:
- **sigmoid** $\sigma(z) = 1/(1+e^{-z})$: a smooth step from 0 to 1 (logistic regression is one sigmoid neuron);
- **tanh** $\tanh(z)$: a smooth step from -1 to 1, centred at 0;
- **ReLU** $\max(0, z)$: zero then a ramp, a "hinge".
**One hidden layer** = several neurons side by side, each with its own line. The **output layer** adds their bent outputs with new weights. Adding a few shifted, scaled smooth steps can trace almost any curve: that is the whole idea of the universal approximation theorem (Part 2.6).
**Analogy:** a piecewise-linear calibration table for a sensor. Each ReLU neuron is one "kink" in the table (where its line crosses zero); the output adds the kinks with the right slopes. Training finds where to put the kinks and how steep each segment is, instead of you choosing breakpoints by hand.
Below: three activations, and a hand-built sum of two tanh steps that already makes an S-shaped curve.
"""),
code(r"""
z = np.linspace(-5, 5, 400)
fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
axes[0].plot(z, 1 / (1 + np.exp(-z)), label="sigmoid")
axes[0].plot(z, np.tanh(z), label="tanh")
axes[0].plot(z, np.maximum(0, z), label="ReLU")
axes[0].set(ylim=(-1.3, 3), title="Activations phi(z)", xlabel="z = w x + b")
axes[0].legend()
h1, h2 = np.tanh(2 * (z + 2)), np.tanh(1.5 * (z - 1.5))
axes[1].plot(z, h1, "--", label="hidden 1: tanh(2(x+2))")
axes[1].plot(z, h2, "--", label="hidden 2: tanh(1.5(x-1.5))")
axes[1].plot(z, 0.7 * h1 + 1.2 * h2 + 0.3, lw=3, label="output: 0.7 h1 + 1.2 h2 + 0.3")
axes[1].set(title="Two bent lines added = a curve", xlabel="x")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()
""")]
# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math, step by step
### 2.1 Notation and the forward pass
Data matrix $X \in \mathbb R^{m\times d}$ ($m$ dies, $d$ parametrics, one die per row). Layer $l = 1..L$ has $n_l$ units, weights $W^{(l)} \in \mathbb R^{n_{l-1}\times n_l}$, bias $b^{(l)} \in \mathbb R^{n_l}$, with $A^{(0)} = X$:
$$Z^{(l)} = A^{(l-1)}W^{(l)} + \mathbf 1 b^{(l)\top},\qquad A^{(l)} = \phi(Z^{(l)})\quad (l < L),\qquad \hat Y = A^{(L)} = g(Z^{(L)}).$$
$g$ is the output function: identity for regression, softmax for $K$ classes. Number of parameters: $\sum_l (n_{l-1}+1)\,n_l$.
**Why the activation must be nonlinear:** without $\phi$, $A^{(2)} = (XW^{(1)} + b^{(1)})W^{(2)} + b^{(2)} = X(W^{(1)}W^{(2)}) + \text{const}$: still a linear model, however many layers.
### 2.2 Output and loss
- **Regression** ($K$ outputs): $\hat Y = Z^{(L)}$, loss $J = \frac{1}{2m}\sum_i \|\hat y_i - y_i\|^2$ (Gaussian likelihood, m07).
- **Classification**: one-hot targets $Y$ ($y_{ik} = 1$ for the true bin). Softmax $p_{ik} = e^{z_{ik}}/\sum_j e^{z_{ij}}$ and cross-entropy $J = -\frac1m\sum_i\sum_k y_{ik}\log p_{ik}$ (m06; the negative log-likelihood of a categorical distribution).
**Stable softmax:** $e^{z}$ overflows for $z > 709$. Subtracting the row maximum changes nothing, because $\frac{e^{z_k - c}}{\sum_j e^{z_j - c}} = \frac{e^{z_k}}{\sum_j e^{z_j}}$. Equivalently use $\log p_k = z_k - \log\sum_j e^{z_j}$ (Goodfellow et al. p.201).
### 2.3 The chain rule on a computational graph
Write the computation as a graph of small operations. For one example with one hidden unit: $z_1 = w_1 x + b_1 \to h = \tanh(z_1) \to z_2 = w_2 h + b_2 \to J = \frac12(z_2 - y)^2$. The chain rule multiplies the **local derivatives** along the path from $J$ back to each weight:
$$\frac{\partial J}{\partial w_2} = \underbrace{\frac{\partial J}{\partial z_2}}_{z_2 - y}\cdot\underbrace{\frac{\partial z_2}{\partial w_2}}_{h},\qquad
\frac{\partial J}{\partial w_1} = \underbrace{\frac{\partial J}{\partial z_2}}_{z_2-y}\cdot\underbrace{\frac{\partial z_2}{\partial h}}_{w_2}\cdot\underbrace{\frac{\partial h}{\partial z_1}}_{1-h^2}\cdot\underbrace{\frac{\partial z_1}{\partial w_1}}_{x}.$$
**The key saving:** the product $\delta_2 = \partial J/\partial z_2$ is computed once and reused for $w_2$, $b_2$ and everything below; then $\delta_1 = \delta_2\,w_2\,(1-h^2)$ is reused for $w_1, b_1$. Each node stores its "upstream gradient" once (Goodfellow et al. p.234 call this table filling, i.e. dynamic programming). Without that reuse, the cost of the gradient would grow with the number of paths through the network, which is exponential in depth.
**Reverse mode:** go forward once storing every $z$ and $a$, then backward once. Cost ≈ 2-3 forward passes, independent of the number of weights. That is why deep learning can train millions of parameters.
### 2.4 Vectorised backpropagation
Define $\Delta^{(l)} = \partial J/\partial Z^{(l)}$ (same shape as $Z^{(l)}$, one row per example). From $Z^{(l)} = A^{(l-1)}W^{(l)} + \mathbf 1b^\top$, each $W^{(l)}_{jk}$ touches column $k$ of $Z^{(l)}$ in every row with factor $A^{(l-1)}_{ij}$, so
$$\frac{\partial J}{\partial W^{(l)}} = A^{(l-1)\top}\Delta^{(l)},\qquad \frac{\partial J}{\partial b^{(l)}} = \mathbf 1^\top\Delta^{(l)}\ (\text{column sums}),\qquad \frac{\partial J}{\partial A^{(l-1)}} = \Delta^{(l)}W^{(l)\top}.$$
Through the element-wise activation $A^{(l-1)} = \phi(Z^{(l-1)})$:
$$\Delta^{(l-1)} = \big(\Delta^{(l)}W^{(l)\top}\big)\odot\phi'(Z^{(l-1)}),$$
with $\phi'$: sigmoid $\sigma(1-\sigma)$, tanh $1 - \tanh^2$, ReLU $\mathbb 1[z>0]$. **Shape check** (the quickest bug detector): $A^{(l-1)\top}$ is $n_{l-1}\times m$, $\Delta^{(l)}$ is $m\times n_l$, product $n_{l-1}\times n_l$ = shape of $W^{(l)}$.
### 2.5 The gradient at the output: softmax + cross-entropy gives $P - Y$
For one example, $J = -\sum_k y_k\log p_k$ with $\log p_k = z_k - \log\sum_j e^{z_j}$:
$$\frac{\partial \log p_k}{\partial z_c} = \mathbb 1[k=c] - \frac{e^{z_c}}{\sum_j e^{z_j}} = \mathbb 1[k=c] - p_c .$$
$$\frac{\partial J}{\partial z_c} = -\sum_k y_k(\mathbb 1[k=c] - p_c) = -y_c + p_c\underbrace{\sum_k y_k}_{=1} = p_c - y_c .$$
Averaged over the batch: $\Delta^{(L)} = \frac1m(P - Y)$. **The same form appears for identity output + squared error** ($\partial J/\partial \hat y = \frac1m(\hat Y - Y)$) and for sigmoid + binary cross-entropy (m09): the canonical-link result of GLMs (m10). Because the error signal is "prediction minus target" and has no $\phi'$ factor, the output never saturates under maximum likelihood (p.201).
### 2.6 Universal approximation (intuition)
**Theorem (Cybenko 1989, Hornik 1991):** one hidden layer with enough units and any non-polynomial activation can approximate any continuous function on a bounded box to any accuracy $\varepsilon$.
**Why, in one picture:** a steep sigmoid $\sigma(k(x - c))$ is almost a step at $c$. The difference of two steps $\sigma(k(x-c_1)) - \sigma(k(x-c_2))$ is a "bump" on $[c_1, c_2]$. A curve sampled at $N$ bins is a sum of $N$ bumps with heights $f(\text{bin centre})$: $2N$ hidden units. (With ReLU: each unit adds a kink; $N$ kinks give a piecewise-linear interpolant.) The theorem says **it can be represented**; it does not say gradient descent will find it, how many units are needed, or that it generalises. Depth helps in practice: a deep net can reuse features and needs far fewer units than one wide layer for many functions.
"""),
code(r"""
# Universal approximation by construction: sum of sigmoid bumps (no training) approximates f(x)
f = lambda x: np.sin(2 * x) + 0.3 * x
xx = np.linspace(-3, 3, 600)
sig = lambda u: 0.5 * (1 + np.tanh(u / 2))           # numerically safe sigmoid
fig, ax = new_figure("Bumps of steep sigmoids approximate any curve", "x", "f(x)")
ax.plot(xx, f(xx), "k", lw=3, label="target")
for N, k in [(4, 8), (12, 20), (40, 60)]:
    edges = np.linspace(-3, 3, N + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    approx = sum(f(c) * (sig(k * (xx - a)) - sig(k * (xx - b))) for c, a, b in zip(centres, edges[:-1], edges[1:]))
    ax.plot(xx, approx, label=f"{N} bumps = {2 * N} hidden units, max err {np.abs(approx - f(xx))[50:-50].max():.2f}")
ax.legend(fontsize=8)
plt.show()
""")]
# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy only)
### 3.1 The MLP class: forward, loss, backward, minibatch SGD
"""),
code(r"""
def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)            # stability: subtract the row max
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)
ACTS = {   # name: (phi(z), phi'(z) written with z and a = phi(z))
    "tanh": (np.tanh, lambda z, a: 1 - a ** 2),
    "relu": (lambda z: np.maximum(0, z), lambda z, a: (z > 0).astype(float)),
    "sigmoid": (lambda z: 1 / (1 + np.exp(-z)), lambda z, a: a * (1 - a)),
}
class MLP:
    def __init__(self, sizes, act="tanh", out="softmax", seed=0):
        rng = np.random.default_rng(seed)
        self.sizes, self.act, self.out = list(sizes), act, out
        # Glorot / Xavier normal init: sd = sqrt(2 / (fan_in + fan_out)) (m32 explains why)
        self.W = [rng.normal(0, np.sqrt(2 / (a + b)), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
    def n_params(self):
        return sum(W.size + b.size for W, b in zip(self.W, self.b))
    def forward(self, X):
        phi, _ = ACTS[self.act]
        A, Z = [X], []
        for l, (W, b) in enumerate(zip(self.W, self.b)):
            z = A[-1] @ W + b
            Z.append(z)
            last = l == len(self.W) - 1
            A.append((softmax(z) if self.out == "softmax" else z) if last else phi(z))
        return Z, A
    def predict(self, X):
        return self.forward(X)[1][-1]
    def loss(self, X, Y):
        P = self.predict(X)
        if self.out == "softmax":
            return float(-np.mean(np.sum(Y * np.log(np.clip(P, 1e-300, None)), axis=1)))
        return float(0.5 * np.mean(np.sum((P - Y) ** 2, axis=1)))
    def grads(self, X, Y):
        _, dphi = ACTS[self.act]
        Z, A = self.forward(X)
        D = (A[-1] - Y) / len(X)                     # Delta^(L) = (P - Y) / m  (Part 2.5)
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for l in reversed(range(len(self.W))):
            gW[l] = A[l].T @ D                       # dJ/dW = A^(l-1)T Delta
            gb[l] = D.sum(axis=0)                    # dJ/db = column sums
            if l > 0:
                D = (D @ self.W[l].T) * dphi(Z[l - 1], A[l])   # Delta^(l-1)
        return gW, gb
    def fit(self, X, Y, lr=0.1, epochs=100, batch=32, momentum=0.0, seed=0, X_val=None, Y_val=None):
        rng = np.random.default_rng(seed)
        vW = [np.zeros_like(W) for W in self.W]
        vb = [np.zeros_like(b) for b in self.b]
        hist = {"loss": [], "val_loss": []}
        for _ in range(epochs):
            idx = rng.permutation(len(X))
            for s in range(0, len(X), batch):
                j = idx[s:s + batch]
                gW, gb = self.grads(X[j], Y[j])
                for l in range(len(self.W)):
                    vW[l] = momentum * vW[l] - lr * gW[l]
                    vb[l] = momentum * vb[l] - lr * gb[l]
                    self.W[l] += vW[l]
                    self.b[l] += vb[l]
            hist["loss"].append(self.loss(X, Y))
            if X_val is not None:
                hist["val_loss"].append(self.loss(X_val, Y_val))
        return hist
net = MLP([4, 16, 16, 3], act="tanh", seed=1)
print("parameters:", net.n_params(), "= (4+1)*16 + (16+1)*16 + (16+1)*3 =", 5 * 16 + 17 * 16 + 17 * 3)
check("parameter count = sum (n_in + 1) n_out", net.n_params(), 5 * 16 + 17 * 16 + 17 * 3)
"""),
md(r"""
### 3.2 Finite-difference gradient check
Central difference for every parameter $\theta_j$: $\frac{J(\theta + \varepsilon e_j) - J(\theta - \varepsilon e_j)}{2\varepsilon}$ has error $O(\varepsilon^2)$. Compare with backprop using the **relative error** $\frac{\|g_{num} - g_{bp}\|}{\|g_{num} + g_{bp}\|}$: in float64 with $\varepsilon = 10^{-6}$, below $10^{-7}$ means correct; above $10^{-3}$ means a bug. (Use a small net and few rows: the check costs 2 forward passes per parameter. Avoid ReLU kinks: a $z$ within $\varepsilon$ of 0 gives a spurious mismatch.)
"""),
code(r"""
die = ws_die_bins(1500, seed=0)
X_raw = die[WS_FEATURES].to_numpy(dtype=float, copy=True)
X_raw[:, 2:] = np.log(X_raw[:, 2:])                 # idd, leakage are lognormal: log first (Part 5)
y_bin = die["bin"].to_numpy()
Xtr, Xva, mu_x, sd_x = standardise(X_raw[:1000], X_raw[1000:])
Ytr, Yva = np.eye(3)[y_bin[:1000]], np.eye(3)[y_bin[1000:]]
def grad_check(model, X, Y, eps=1e-6):
    gW, gb = model.grads(X, Y)
    num, ana = [], []
    for P, G in zip(model.W + model.b, gW + gb):
        for i in np.ndindex(P.shape):
            old = P[i]
            P[i] = old + eps
            lp = model.loss(X, Y)
            P[i] = old - eps
            lm = model.loss(X, Y)
            P[i] = old
            num.append((lp - lm) / (2 * eps))
            ana.append(G[i])
    num, ana = np.array(num), np.array(ana)
    return float(np.linalg.norm(num - ana) / np.linalg.norm(num + ana)), num, ana
small = MLP([4, 5, 4, 3], act="tanh", seed=3)
rel, g_num, g_bp = grad_check(small, Xtr[:20], Ytr[:20])
print(f"{len(g_num)} parameters, relative error {rel:.2e}")
check("backprop matches finite differences (rel. error < 1e-7)", bool(rel < 1e-7), True)
reg = MLP([1, 6, 1], act="sigmoid", out="identity", seed=4)
rel_r, *_ = grad_check(reg, np.linspace(-1, 1, 15)[:, None], np.sin(np.linspace(-1, 1, 15))[:, None])
check("regression net (sigmoid, MSE) also passes the gradient check", bool(rel_r < 1e-7), True)
"""),
md(r"""
### 3.3 Train it: minibatch SGD with momentum on the WS -> FT bin data
Settings: 2 hidden layers of 16 tanh units, learning rate 0.1, momentum 0.9 (m32 derives it), batch 32, 150 epochs.
"""),
code(r"""
t0 = time.time()
net = MLP([4, 16, 16, 3], act="tanh", seed=1)
hist = net.fit(Xtr, Ytr, lr=0.1, epochs=150, batch=32, momentum=0.9, seed=0, X_val=Xva, Y_val=Yva)
acc_np = float((net.predict(Xva).argmax(1) == y_bin[1000:]).mean())
print(f"NumPy MLP: {time.time() - t0:.1f} s, validation accuracy {acc_np:.3f}, final train loss {hist['loss'][-1]:.4f}")
fig, ax = new_figure("Loss curves (NumPy MLP)", "epoch", "cross-entropy")
ax.plot(hist["loss"], label="train")
ax.plot(hist["val_loss"], label="validation")
ax.legend()
plt.show()
check("NumPy MLP reaches > 93 % validation accuracy", bool(acc_np > 0.93), True)
""")]
# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. Statistics behind it
### 4.1 The MLP is maximum likelihood with learned features
The softmax output defines $P(\text{bin}=k\mid x;\theta) = \text{softmax}(z(x;\theta))_k$, and minimising cross-entropy = maximising the log-likelihood $\sum_i \log P(y_i\mid x_i;\theta)$ (m04, m06). The last layer is **exactly multinomial logistic regression** (m09) on the features $h(x) = A^{(L-1)}$ that the hidden layers learned. So:
- **0 hidden layers** = logistic regression: linear class boundaries;
- **hidden layers** = logistic regression on learned, curved features.
### 4.2 Assumptions and where it breaks
- Rows are independent given $x$ (dies from one wafer are correlated: split by wafer/lot, m41).
- The likelihood is non-convex in $\theta$: different seeds give different weights, often with similar loss. **Weights are not interpretable one by one** (permute the hidden units and you get the same function), unlike m07 coefficients.
- Probabilities can be over-confident far from the training data (an MLP extrapolates its last linear pieces); check calibration (m44) and flag inputs outside the training range.
"""),
code(r"""
logreg = LogisticRegression(max_iter=2000).fit(Xtr, y_bin[:1000])
acc_lr = logreg.score(Xva, y_bin[1000:])
zero_hidden = MLP([4, 3], seed=0)
zero_hidden.fit(Xtr, Ytr, lr=0.5, epochs=300, batch=1000, momentum=0.9)
acc_0h = float((zero_hidden.predict(Xva).argmax(1) == y_bin[1000:]).mean())
print(f"validation accuracy: logistic regression {acc_lr:.3f} | MLP with 0 hidden layers {acc_0h:.3f} | MLP 16-16 {acc_np:.3f}")
check("0-hidden-layer MLP = logistic regression (same accuracy within 1 %)", acc_0h, acc_lr, tol=0.01)
# what does a hidden unit see? activation of 3 first-layer units over the (vth, ring_osc) plane
g1, g2 = np.meshgrid(np.linspace(-3, 3, 150), np.linspace(-3, 3, 150))
grid = np.c_[g1.ravel(), g2.ravel(), np.zeros((g1.size, 2))]
H1 = np.tanh(grid @ net.W[0] + net.b[0])
fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
for j in range(3):
    axes[j].contourf(g1, g2, H1[:, j].reshape(g1.shape), levels=20, cmap="RdBu_r")
    axes[j].set(title=f"hidden unit {j + 1}: one soft line", xlabel="z vth", ylabel="z ring_osc")
P_grid = net.predict(grid).argmax(1).reshape(g1.shape)
axes[3].contourf(g1, g2, P_grid, levels=[-0.5, 0.5, 1.5, 2.5], colors=["#DCEBF7", "#FBE3D3", "#D5F0E6"])
for k, mk in zip(range(3), ["o", "x", "^"]):
    s = y_bin[1000:] == k
    axes[3].scatter(Xva[s, 0], Xva[s, 1], s=8, marker=mk, label=BIN_NAMES[k])
axes[3].set(title="output: curved bin regions", xlabel="z vth", xlim=(-3, 3), ylim=(-3, 3))
axes[3].legend(fontsize=7)
plt.tight_layout()
plt.show()
""")]
# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data: what an MLP needs
| Topic | What to do | Why |
|---|---|---|
| Scale | standardise every input (z-score) with **training** statistics only | gradient steps are shared by all weights; a feature in MHz (~800) next to one in V (~0.45) makes one direction 1000x steeper (Part 7) |
| Skewed inputs | log-transform currents, leakage, resistances before scaling | a lognormal tail puts a few dies at z = 10, saturating tanh units |
| Targets | classification: integer bin -> one-hot $Y$; regression: scale $y$ too (z-score) and undo it at prediction | the output weights then start in a sensible range |
| Missing values | impute (median) **and** add a 0/1 "was missing" column | an MLP has no native missing-value handling, unlike trees |
| Size | rule of thumb: at least ~10 rows per parameter for a plain MLP, otherwise regularise (m32) | the 4-16-16-3 net has 403 parameters for 1000 dies |
| Split | train / validation (/ test) by lot or wafer, never by die when dies are correlated | otherwise validation accuracy is optimistic (m41) |
| Class balance | check bin fractions; rare bins need class weights or resampling (m42) | the loss is dominated by the common bin |
"""),
code(r"""
print(die["bin"].map(dict(enumerate(BIN_NAMES))).value_counts(normalize=True).round(3).to_dict())
print("training-set mean / sd used for scaling:", mu_x.round(3), sd_x.round(3))
check("validation is scaled with training statistics (its mean is not exactly 0)", bool(np.abs(Xva.mean(0)).max() > 1e-6), True)
""")]
# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library version: Keras
### 6.1 Same weights in, same numbers out
Build the identical 4-5-4-3 tanh net in Keras (`float64` so the match is exact), copy our NumPy weights in with `set_weights`, and compare: (1) the predicted probabilities, (2) the loss, (3) all gradients from `tf.GradientTape`, (4) the weights after one SGD step.
| Keras piece | Plain words | Recommended | Why |
|---|---|---|---|
| `Input(shape=(d,))` | declares the number of input columns | number of features | fixes the weight shapes |
| `Dense(units, activation)` | one fully-connected layer: `activation(x @ kernel + bias)` | hidden: 16-128 units, `"relu"` (or `"tanh"` for small smooth problems) | ReLU trains fast in deep nets; tanh is smooth and zero-centred |
| `kernel_initializer` | how the starting weights are drawn | `"glorot_uniform"` (default) for tanh, `"he_normal"` for ReLU | keeps the signal size constant through layers (m32) |
| output `Dense(K)` with no activation + `from_logits=True` | output raw scores $z$, let the loss apply softmax | always | `log softmax` computed inside the loss is stable (Part 2.2); `softmax` + a plain loss clips at 1e-7 |
| `CategoricalCrossentropy` / `SparseCategoricalCrossentropy` | cross-entropy with one-hot / integer labels | sparse for integer bins | no need to build $Y$ |
| `optimizer=SGD(learning_rate, momentum)` | the update rule | `Adam(1e-3)` in practice; SGD here to match Part 3 | m32 compares them |
| `fit(batch_size, epochs, validation_data)` | minibatch training loop | batch 32-256; epochs with early stopping (m32) | |
"""),
code(r"""
tf.keras.utils.set_random_seed(0)
tf.keras.backend.set_floatx("float64")
keras_twin = tf.keras.Sequential([
    tf.keras.Input(shape=(4,)),
    tf.keras.layers.Dense(5, activation="tanh"),
    tf.keras.layers.Dense(4, activation="tanh"),
    tf.keras.layers.Dense(3),                         # logits; softmax applied in the loss
])
keras_twin.set_weights([w for pair in zip(small.W, small.b) for w in pair])
Xs, Ys = Xtr[:64], Ytr[:64]
ce = tf.keras.losses.CategoricalCrossentropy(from_logits=True)
with tf.GradientTape() as tape:
    loss_tf = ce(Ys, keras_twin(Xs, training=True))
g_tf = tape.gradient(loss_tf, keras_twin.trainable_variables)
gW, gb = small.grads(Xs, Ys)
g_np = [w for pair in zip(gW, gb) for w in pair]
d_prob = float(np.abs(tf.nn.softmax(keras_twin(Xs)).numpy() - small.predict(Xs)).max())
d_loss = abs(float(loss_tf) - small.loss(Xs, Ys))
d_grad = max(float(np.abs(a.numpy() - b).max()) for a, b in zip(g_tf, g_np))
sgd = tf.keras.optimizers.SGD(learning_rate=0.1)
sgd.apply_gradients(zip(g_tf, keras_twin.trainable_variables))
w_np_step = [w - 0.1 * g for w, g in zip([w for pair in zip(small.W, small.b) for w in pair], g_np)]
d_step = max(float(np.abs(a - b).max()) for a, b in zip(keras_twin.get_weights(), w_np_step))
print("device of the Keras weights:", keras_twin.layers[0].kernel.value.device)
print(f"max |difference| NumPy vs Keras: probabilities {d_prob:.1e}, loss {d_loss:.1e}, gradients {d_grad:.1e}, after one SGD step {d_step:.1e}")
check("forward pass matches Keras (1e-12)", bool(d_prob < 1e-12), True)
check("loss matches Keras (1e-12)", bool(d_loss < 1e-12), True)
check("backprop gradients match tf.GradientTape (1e-12)", bool(d_grad < 1e-12), True)
check("one SGD step matches Keras SGD (1e-12)", bool(d_step < 1e-12), True)
tf.keras.backend.set_floatx("float32")
"""),
md(r"""
### 6.2 The practical model, trained on the GPU
Standard float32 Keras, ReLU hidden layers with He initialisation, Adam (m32), integer labels.
"""),
code(r"""
tf.keras.utils.set_random_seed(0)
model = tf.keras.Sequential([
    tf.keras.Input(shape=(4,)),
    tf.keras.layers.Dense(32, activation="relu", kernel_initializer="he_normal"),
    tf.keras.layers.Dense(32, activation="relu", kernel_initializer="he_normal"),
    tf.keras.layers.Dense(3),
])
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
t0 = time.time()
with tf.device("/GPU:0"):
    h = model.fit(Xtr.astype("float32"), y_bin[:1000], validation_data=(Xva.astype("float32"), y_bin[1000:]),
                  epochs=80, batch_size=32, verbose=0)
acc_k = float(h.history["val_accuracy"][-1])
print(f"trained on {model.layers[0].kernel.value.device} in {time.time() - t0:.1f} s; validation accuracy {acc_k:.3f}")
print(f"comparison: logistic regression {acc_lr:.3f} | NumPy MLP {acc_np:.3f} | Keras MLP {acc_k:.3f}")
check("Keras MLP within 2 % of the NumPy MLP", acc_k, acc_np, tol=0.02)
model.summary()
""")]
# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes, each with a check you can run
| Failure | Symptom | Check |
|---|---|---|
| Unscaled inputs | loss stalls or explodes; one feature dominates | train on raw vs standardised inputs (7.1) |
| Learning rate too large | loss jumps up / NaN | loss curve for 3 learning rates (7.2) |
| Zero (or identical) initialisation | all hidden units stay identical: the net behaves like 1 unit | compare the hidden columns after training (7.3) |
| Dead ReLUs | some units output 0 for every input, their gradient is 0 forever | fraction of units with zero activation on all rows (7.4) |
| Wrong gradient code | loss decreases slowly or not at all | finite-difference check (3.2) before any long training |
| Over-fitting | train loss falls, validation loss rises | loss curves (3.3); m32 regularisation |
"""),
code(r"""
def val_acc(m):
    return float((m.predict(Xva).argmax(1) == y_bin[1000:]).mean())
# 7.1 raw (unscaled) inputs: same net, same settings
raw_tr, raw_va = X_raw[:1000], X_raw[1000:]
m_raw = MLP([4, 16, 16, 3], seed=1)
m_raw.fit(raw_tr, Ytr, lr=0.1, epochs=30, batch=32, momentum=0.9)
acc_raw = float((m_raw.predict(raw_va).argmax(1) == y_bin[1000:]).mean())
m_sc = MLP([4, 16, 16, 3], seed=1)
m_sc.fit(Xtr, Ytr, lr=0.1, epochs=30, batch=32, momentum=0.9)
print(f"7.1 accuracy after 30 epochs: raw inputs {acc_raw:.3f} vs standardised {val_acc(m_sc):.3f} (majority bin = {np.mean(y_bin[1000:] == 0):.3f})")
check("unscaled inputs train much worse", bool(acc_raw < val_acc(m_sc) - 0.1), True)
# 7.2 learning rate
fig, ax = new_figure("7.2 Learning rate: too small, good, too large", "epoch", "train cross-entropy")
for lr_ in [0.003, 0.1, 3.0]:
    mm = MLP([4, 16, 16, 3], seed=1)
    with np.errstate(all="ignore"):
        hh = mm.fit(Xtr, Ytr, lr=lr_, epochs=30, batch=32, momentum=0.9)
    ax.plot(np.nan_to_num(hh["loss"], nan=5.0), label=f"lr = {lr_}")
ax.set_ylim(0, 3)
ax.legend()
plt.show()
# 7.3 symmetry: zero init
mz = MLP([4, 8, 3], seed=0)
mz.W = [np.zeros_like(W) for W in mz.W]
mz.fit(Xtr, Ytr, lr=0.1, epochs=20, batch=32, momentum=0.9)
spread = float(np.ptp(mz.W[0], axis=1).max())
print(f"7.3 zero init: max difference between the 8 hidden units' weights after training = {spread:.2e} (all identical)")
check("zero init keeps every hidden unit identical", bool(spread < 1e-12), True)
# 7.4 dead ReLUs from a large negative bias start
md_ = MLP([4, 32, 3], act="relu", seed=0)
md_.b[0][:] = -3.0
md_.fit(Xtr, Ytr, lr=0.1, epochs=20, batch=32, momentum=0.9)
dead = float(np.mean((np.maximum(0, Xtr @ md_.W[0] + md_.b[0]) == 0).all(axis=0)))
print(f"7.4 bias start -3: {dead:.0%} of ReLU units are dead (zero on every training die)")
check("a bad bias start leaves many ReLUs dead", bool(dead > 0.2), True)
""")]
# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to test data
### 8.1 Thermistor ADC calibration curve (regression, universal approximation in practice)
An NTC thermistor ($R_{25} = 10\,\text{k}\Omega$, $B = 3950$ K) in a divider is read by a 12-bit ADC; a reference probe gives the temperature with 0.3 °C noise. The code -> temperature curve is S-shaped. Fit a 1-$H$-1 tanh MLP for growing $H$ and compare with a straight line and a cubic polynomial.
"""),
code(r"""
cal = thermistor_adc_curve(n=200, seed=0)
val_cal = thermistor_adc_curve(n=400, seed=1)
x_mu, x_sd, y_mu, y_sd = 0.5, 0.28, 42.5, 48.0          # fixed scaling of code_norm and temperature
xc = ((cal["code_norm"] - x_mu) / x_sd).to_numpy()[:, None]
yc = ((cal["temp_c"] - y_mu) / y_sd).to_numpy()[:, None]
xv = ((val_cal["code_norm"] - x_mu) / x_sd).to_numpy()[:, None]
rows, curves = [], {}
for H in [1, 2, 4, 8, 16]:
    m = MLP([1, H, 1], act="tanh", out="identity", seed=0)
    m.fit(xc, yc, lr=0.05, epochs=3000, batch=32, momentum=0.9)
    pred = m.predict(xv)[:, 0] * y_sd + y_mu
    curves[H] = m
    rows.append({"model": f"MLP 1-{H}-1", "parameters": m.n_params(),
                 "validation RMSE (degC)": float(np.sqrt(np.mean((pred - val_cal["temp_true"]) ** 2)))})
for deg in [1, 3]:
    cf = np.polyfit(xc[:, 0], yc[:, 0], deg)
    pred = np.polyval(cf, xv[:, 0]) * y_sd + y_mu
    rows.append({"model": f"polynomial degree {deg}", "parameters": deg + 1,
                 "validation RMSE (degC)": float(np.sqrt(np.mean((pred - val_cal["temp_true"]) ** 2)))})
cal_table = pd.DataFrame(rows)
display(cal_table.round(3))
rmse_16 = float(cal_table.loc[cal_table.model == "MLP 1-16-1", "validation RMSE (degC)"].iloc[0])
rmse_lin = float(cal_table.loc[cal_table.model == "polynomial degree 1", "validation RMSE (degC)"].iloc[0])
check("16 hidden units calibrate to better than 1.5 degC", bool(rmse_16 < 1.5), True)
check("the MLP beats the straight line by > 5x", bool(rmse_lin / rmse_16 > 5), True)
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].scatter(cal["code"], cal["temp_c"], s=8, color="grey", label="calibration points")
xs_ = np.linspace(xc.min(), xc.max(), 300)[:, None]
for H in [1, 2, 16]:
    axes[0].plot(xs_[:, 0] * x_sd * 4095 + x_mu * 4095, curves[H].predict(xs_)[:, 0] * y_sd + y_mu, label=f"MLP 1-{H}-1")
axes[0].set(xlabel="ADC code", ylabel="temperature (degC)", title="Calibration fits")
axes[0].legend(fontsize=8)
m16 = curves[16]
Hs = np.tanh(xs_ @ m16.W[0] + m16.b[0]) * m16.W[1][:, 0]
axes[1].plot(xs_[:, 0] * x_sd * 4095 + x_mu * 4095, Hs * y_sd, lw=1)
axes[1].set(xlabel="ADC code", ylabel="contribution (degC)", title="The 16 weighted tanh pieces that add up to the curve")
plt.tight_layout()
plt.show()
"""),
md(r"""
### 8.2 WS -> FT bin classifier: what the result supports
The 4-16-16-3 MLP (Part 3.3 / 6.2) reaches about 96 % validation accuracy where logistic regression stops near 88 %: the pass region is curved in (vth, ring_osc), and the MLP learns that curvature.
**What this result does and does not support.** It supports "for dies of this product and test program, a small MLP on standardised, log-transformed WS parametrics predicts the FT bin well, and better than a linear model". It does **not** support: using it on another product, process corner shift or a new probe card without re-validation (an MLP extrapolates badly outside the training range); reading the weights as physical sensitivities (hidden units are interchangeable); or using raw accuracy for a screen decision (with rare fail bins use per-bin recall and the cost of escapes vs overkill, m42).
### Summary
- Neuron = linear score + nonlinear activation; layers = bent lines added; without nonlinearity it collapses to a linear model.
- Backprop = chain rule with reuse: $\Delta^{(L)} = (P - Y)/m$, $\nabla W^{(l)} = A^{(l-1)\top}\Delta^{(l)}$, $\Delta^{(l-1)} = \Delta^{(l)}W^{(l)\top}\odot\phi'(Z^{(l-1)})$.
- Always verify gradients with central finite differences (relative error < 1e-7 in float64).
- With identical weights, our NumPy MLP and Keras agree to ~1e-16 (forward, loss, gradients, SGD step).
- One hidden layer can approximate any continuous curve (bumps / kinks); training, data and regularisation decide whether it does.
Now open `assignment.ipynb`.
""")]
# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = r"""
import os
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
from dslearn.data_m31_m32 import ws_die_bins, thermistor_adc_curve, standardise, WS_FEATURES
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m31_mlp_backprop")
print("GPUs:", tf.config.list_physical_devices("GPU"), "(this assignment is NumPy only; TensorFlow is used only by the checks)")
die = ws_die_bins(1200, seed=5)
X_raw = die[WS_FEATURES].to_numpy(dtype=float, copy=True)
X_raw[:, 2:] = np.log(X_raw[:, 2:])
y_bin = die["bin"].to_numpy()
rng = np.random.default_rng(0)
W1, b1 = rng.normal(0, 0.5, (4, 6)), rng.normal(0, 0.1, 6)
W2, b2 = rng.normal(0, 0.5, (6, 3)), rng.normal(0, 0.1, 3)
print(die.head())
"""
TASKS = [
    (r"""**Task 1 (activations).** Write `tanh_prime(z)` (derivative of tanh) and `relu_prime(z)` (1 where z > 0, else 0) for NumPy arrays.""",
     "def tanh_prime(z):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\ndef relu_prime(z):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def tanh_prime(z):\n    return 1 - np.tanh(z) ** 2\n\n\ndef relu_prime(z):\n    return (np.asarray(z) > 0).astype(float)",
     r"""_z = np.array([-2.0, -0.5, 0.0, 0.3, 4.0])
check_function("T1 tanh_prime", tanh_prime, [(_z, (np.tanh(_z + 1e-6) - np.tanh(_z - 1e-6)) / 2e-6)], tol=1e-8)
check_function("T1 relu_prime", relu_prime, [(_z, np.array([0.0, 0.0, 0.0, 1.0, 1.0]))])"""),
    (r"""**Task 2 (stable softmax).** Write `softmax(Z)` row-wise for a 2-D array; it must not overflow for scores like 1000 (subtract the row maximum).""",
     "def softmax(Z):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def softmax(Z):\n    Z = Z - Z.max(axis=1, keepdims=True)\n    E = np.exp(Z)\n    return E / E.sum(axis=1, keepdims=True)",
     r"""_Z = np.array([[1.0, 2.0, 3.0], [1000.0, 1000.0, 999.0], [-5.0, 0.0, 5.0]])
check_function("T2 softmax", softmax, [(_Z, tf.nn.softmax(_Z).numpy())], tol=1e-12)"""),
    (r"""**Task 3 (cross-entropy).** Write `cross_entropy(P, Y)` = mean over rows of $-\sum_k y_k\log p_k$ (Y one-hot).""",
     "def cross_entropy(P, Y):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def cross_entropy(P, Y):\n    return float(-np.mean(np.sum(Y * np.log(P), axis=1)))",
     r"""_P = np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
_Y = np.array([[1.0, 0, 0], [0, 1.0, 0]])
check_function("T3 cross_entropy", cross_entropy, [((_P, _Y), float(tf.keras.losses.CategoricalCrossentropy()(_Y, _P)))], tol=1e-6)"""),
    (r"""**Task 4 (scaling).** Split `X_raw` into the first 800 rows (train) and the rest (validation). Store `Xtr`, `Xva` standardised with the **training** mean and sd (use `standardise`, or by hand), and one-hot targets `Ytr`, `Yva` from `y_bin`.""",
     "Xtr = None  # YOUR CODE HERE\nXva = None\nYtr = None\nYva = None",
     "Xtr, Xva, _mu, _sd = standardise(X_raw[:800], X_raw[800:])\nYtr, Yva = np.eye(3)[y_bin[:800]], np.eye(3)[y_bin[800:]]",
     r"""_m, _s = X_raw[:800].mean(0), X_raw[:800].std(0)
check_array("T4 Xtr", Xtr, (X_raw[:800] - _m) / _s, tol=1e-10)
check_array("T4 Xva uses the training statistics", Xva, (X_raw[800:] - _m) / _s, tol=1e-10)
check_array("T4 Ytr one-hot", Ytr, np.eye(3)[y_bin[:800]])"""),
    (r"""**Task 5 (forward pass).** For the given 4-6-3 net (`W1, b1, W2, b2`, tanh hidden layer, softmax output) write `forward(X)` returning `(H, P)`: the hidden activations and the class probabilities.""",
     "def forward(X):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def forward(X):\n    H = np.tanh(X @ W1 + b1)\n    P = softmax(H @ W2 + b2)\n    return H, P",
     r"""_k = tf.keras.Sequential([tf.keras.Input((4,)), tf.keras.layers.Dense(6, "tanh", dtype="float64"), tf.keras.layers.Dense(3, "softmax", dtype="float64")])
_k.set_weights([W1, b1, W2, b2])
check_array("T5 P matches Keras with the same weights", forward(Xtr[:50])[1], _k(Xtr[:50]).numpy(), tol=1e-6)
check("T5 hidden shape", str(forward(Xtr[:50])[0].shape), "(50, 6)")"""),
    (r"""**Task 6 (output error).** Write `output_delta(P, Y)` = $\partial J/\partial Z^{(2)}$ for softmax + mean cross-entropy over the $m$ rows.""",
     "def output_delta(P, Y):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def output_delta(P, Y):\n    return (P - Y) / len(Y)",
     r"""_P = np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
_Y = np.array([[1.0, 0, 0], [0, 1.0, 0]])
check_function("T6 output_delta", output_delta, [((_P, _Y), (_P - _Y) / 2)], tol=1e-12)"""),
    (r"""**Task 7 (backprop).** Write `backward(X, Y)` returning the gradients `(dW1, db1, dW2, db2)` of the mean cross-entropy of the Task 5 net (use your `forward`, `output_delta`, `tanh` derivative $1 - H^2$).""",
     "def backward(X, Y):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def backward(X, Y):\n    H, P = forward(X)\n    D2 = output_delta(P, Y)\n    dW2, db2 = H.T @ D2, D2.sum(0)\n    D1 = (D2 @ W2.T) * (1 - H ** 2)\n    dW1, db1 = X.T @ D1, D1.sum(0)\n    return dW1, db1, dW2, db2",
     r"""_v = [tf.Variable(w, dtype=tf.float64) for w in (W1, b1, W2, b2)]
_x, _y = tf.constant(Xtr[:40]), tf.constant(Ytr[:40])
with tf.GradientTape() as _t:
    _logits = tf.tanh(_x @ _v[0] + _v[1]) @ _v[2] + _v[3]
    _L = tf.reduce_mean(tf.nn.softmax_cross_entropy_with_logits(_y, _logits))
_g = _t.gradient(_L, _v)
_ours = backward(Xtr[:40], Ytr[:40])
for _name, _a, _b in zip(["dW1", "db1", "dW2", "db2"], _ours, _g):
    check_array(f"T7 {_name} = tf.GradientTape", _a, _b.numpy(), tol=1e-10)"""),
    (r"""**Task 8 (gradient check).** Write `numeric_grad_W1(X, Y, eps=1e-6)`: the central finite-difference gradient of the loss with respect to every entry of `W1` (perturb `W1` in place and restore it; loss = `cross_entropy(forward(X)[1], Y)`).""",
     "def numeric_grad_W1(X, Y, eps=1e-6):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def numeric_grad_W1(X, Y, eps=1e-6):\n    G = np.zeros_like(W1)\n    for i in np.ndindex(W1.shape):\n        old = W1[i]\n        W1[i] = old + eps\n        lp = cross_entropy(forward(X)[1], Y)\n        W1[i] = old - eps\n        lm = cross_entropy(forward(X)[1], Y)\n        W1[i] = old\n        G[i] = (lp - lm) / (2 * eps)\n    return G",
     r"""_W1_before = W1.copy()
_gn = numeric_grad_W1(Xtr[:30], Ytr[:30])
check_array("T8 W1 restored after the check", W1, _W1_before, tol=0)
_v1 = tf.Variable(W1)
with tf.GradientTape() as _t:
    _L = tf.reduce_mean(tf.nn.softmax_cross_entropy_with_logits(Ytr[:30], tf.tanh(Xtr[:30] @ _v1 + b1) @ W2 + b2))
check_array("T8 numeric gradient = exact gradient", _gn, _t.gradient(_L, _v1).numpy(), tol=1e-7)"""),
    (r"""**Task 9 (train).** Starting from the given weights, run **full-batch** gradient descent with learning rate 0.5 for 300 steps on `Xtr, Ytr` (update `W1, b1, W2, b2` in place with your `backward`). Store `losses` (list of the training loss **before** each step, length 300) and `val_acc` = validation accuracy at the end.""",
     "losses = []\nval_acc = None\n# YOUR CODE HERE",
     "losses = []\nfor _ in range(300):\n    losses.append(cross_entropy(forward(Xtr)[1], Ytr))\n    g = backward(Xtr, Ytr)\n    for p, gp in zip((W1, b1, W2, b2), g):\n        p -= 0.5 * gp\nval_acc = float((forward(Xva)[1].argmax(1) == y_bin[800:]).mean())",
     r"""check("T9 300 losses stored", len(losses), 300)
check("T9 loss decreased by more than half", bool(losses[-1] < 0.5 * losses[0]), True)
check("T9 validation accuracy > 0.85", bool(val_acc > 0.85), True)"""),
    (r"""**Task 10 (parameter count).** Write `n_params(sizes)` for a fully connected net with layer sizes like `[4, 16, 16, 3]` (weights + biases).""",
     "def n_params(sizes):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def n_params(sizes):\n    return int(sum((a + 1) * b for a, b in zip(sizes[:-1], sizes[1:])))",
     r"""def _keras_count(s):
    m = tf.keras.Sequential([tf.keras.Input((s[0],))] + [tf.keras.layers.Dense(u) for u in s[1:]])
    return m.count_params()
check_function("T10 n_params = Keras count_params", n_params, [([4, 16, 16, 3], _keras_count([4, 16, 16, 3])), ([1, 8, 1], _keras_count([1, 8, 1])), ([10, 3], _keras_count([10, 3]))])"""),
    (r"""**Task 11 (interpretation).** Answer with `True` / `False`:
- `linear_without_activation`: is a 3-layer MLP with identity activations still a linear model?
- `zero_init_ok`: is initialising all weights to 0 fine because gradient descent will separate the units?
- `ua_means_easy`: does the universal approximation theorem guarantee that gradient descent finds a good fit?
- `weights_are_sensitivities`: can a hidden-layer weight be read as the physical sensitivity of the bin to one WS parameter?""",
     "linear_without_activation = None  # YOUR CODE HERE\nzero_init_ok = None\nua_means_easy = None\nweights_are_sensitivities = None",
     "linear_without_activation = True\nzero_init_ok = False\nua_means_easy = False\nweights_are_sensitivities = False",
     r"""check("T11 linear_without_activation", linear_without_activation, True)
check("T11 zero_init_ok", zero_init_ok, False)
check("T11 ua_means_easy", ua_means_easy, False)
check("T11 weights_are_sensitivities", weights_are_sensitivities, False)"""),
]
def build(kind: str):
    head = (f"# m31 MLP + backprop from scratch: {kind}\n\n"
            "Data: `ws_die_bins(1200, seed=5)`: WS parametrics per die (vth, ring oscillator, log IDD, log leakage) and the "
            "FT bin (0 pass, 1 leakage fail, 2 speed fail). A small 4-6-3 network `W1, b1, W2, b2` is given. "
            "Write your code in the cells marked `# YOUR CODE HERE`, then run the check cell below it. "
            "Tasks build on each other: run them in order. The checks compare with TensorFlow / Keras on the same weights.")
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
