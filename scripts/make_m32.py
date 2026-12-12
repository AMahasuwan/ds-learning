"""Generate the m32 training-techniques notebooks (lesson, assignment, solution) with nbformat.
Run: conda run -n ds_learning python scripts/make_m32.py
Idempotent: overwrites the three notebooks in modules/b5_deep_learning/m32_training_techniques/.
Follows the full 8-part model template (course/module_template.md), same structure as make_m26.py.
"""
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
OUT = Path(__file__).resolve().parent.parent / "modules" / "b5_deep_learning" / "m32_training_techniques"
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
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from dslearn.data_m31_m32 import ws_die_bins, standardise, WS_FEATURES, BIN_NAMES
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m32_training_techniques")
use_style()
np.set_printoptions(precision=5, suppress=True)
GPUS = tf.config.list_physical_devices("GPU")
print("TensorFlow", tf.__version__, "| GPUs:", GPUS)
assert GPUS, "No GPU visible to TensorFlow: check the kernel's LD_LIBRARY_PATH (scripts/env/install_env_hooks.sh)."
"""
LESSON = []
# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m32 Training techniques: initialisation, optimisers, schedules, regularisation, batch norm, early stopping
**Question this module answers:** *"My network from m31 trains slowly, diverges, or fits the training dies perfectly and the validation dies badly. Which knob do I turn, and why does it work?"*
m31 gave you a network and its gradient. This module is about **getting the training to work**: how to start the weights so the signal neither dies nor explodes through the layers, how the popular optimisers (SGD, momentum, RMSProp, Adam) turn a gradient into a step, how to change the step size over time, and how to stop a flexible network from memorising noise (L2 / weight decay, dropout, batch normalisation, early stopping). Every rule is derived, built in NumPy, and matched to the Keras implementation.
| Part | Content |
|---|---|
| 1 | How it thinks: a ball rolling in a narrow valley; noise you do not want to learn |
| 2 | The math: variance propagation and Xavier/He; vanishing/exploding gradients; SGD -> momentum -> RMSProp -> Adam step by step; schedules; L2 vs decoupled weight decay; dropout as an ensemble; batch normalisation forward and backward; early stopping |
| 3 | Build it from scratch: each technique in NumPy, matched to Keras (`SGD`, `RMSprop`, `Adam`, `AdamW`, schedules, `Dropout`, `BatchNormalization`) |
| 4 | Statistics: regularisation as a prior, bias-variance, why early stopping acts like L2 |
| 5 | Data: batch size, scaling, the validation split that drives early stopping |
| 6 | Library: the same over-fitting problem trained in Keras on the GPU with each technique |
| 7 | Failure modes with checks |
| 8 | Apply to test data: diagnosing under- and over-fitting from loss curves, graded assignment |
**Prerequisites:** m05 (gradient descent), m08 (ridge = L2), m26 (Gaussian prior = ridge), m31 (MLP, backprop).
**References used in this module**
- Goodfellow, Bengio & Courville, *Deep Learning* › Optimization for Training Deep Models › Basic Algorithms › p.311 (SGD convergence; momentum accumulates an exponentially decaying moving average of past gradients and keeps moving in their direction).
- Goodfellow et al. › Optimization for Training Deep Models › Algorithms with Adaptive Learning Rates › p.324-325 (RMSProp, Algorithm 8.5: $r \leftarrow \rho r + (1-\rho) g\odot g$, $\Delta\theta = -\frac{\epsilon}{\sqrt{\delta + r}}\odot g$; Adam = momentum as a first-moment estimate plus bias correction of both moments; no single best optimiser).
- Goodfellow et al. › Optimization for Training Deep Models › Parameter Initialization Strategies › p.320 (treat the initial scale as a hyperparameter; look at the range of activations and gradients on one minibatch).
- Goodfellow et al. › Regularization for Deep Learning › Dropout › p.279 (the dropout ensemble as a renormalised geometric mean over $2^n$ masks; the weight scaling rule is exact for a softmax classifier, eq. 7.58-7.66).
"""),
code(SETUP_LESSON)]
# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks
**Optimisation.** Picture the loss as a landscape and the weights as a ball. Plain gradient descent steps straight downhill. In a long, narrow valley (one direction steep, another flat, which is typical for networks) it zig-zags across the steep walls and crawls along the floor. **Momentum** gives the ball inertia: the zig-zags cancel, the consistent downhill direction accumulates. **RMSProp / Adam** give every weight its own step size: big steps where the slope has been small, small steps where it has been large, so the valley looks round.
**Initialisation.** A signal passing through 20 layers is multiplied 20 times. If each layer shrinks it by 10 %, it ends at $0.9^{20} \approx 12\,\%$; if each grows it by 10 %, at $1.1^{20} \approx 670\,\%$. Gradients flowing back suffer the same fate. Xavier and He initialisation pick the weight scale so that each layer multiplies the signal size by about 1.
**Regularisation.** With 24 WS parameters and 300 training dies, a 128-128 network can memorise every die, including retest noise and the 20 parameters that mean nothing. **L2** keeps weights small (smoother function), **dropout** trains a crowd of thinned networks that must each work alone, **batch norm** keeps every layer's input standardised, and **early stopping** simply stops when the validation loss turns up.
**Analogy (test floor):** tuning a trim DAC with a feedback loop. Too large a gain oscillates (learning rate too large); a low-pass filter on the error smooths the corrections (momentum); normalising each channel by its typical error makes one gain work for all channels (RMSProp / Adam); and stopping the trim once the independent check measurement stops improving avoids chasing noise (early stopping).
"""),
code(r"""
A_demo = np.array([[20.0, 0.0], [0.0, 1.0]])
def gd_path(lr, mom, steps=40):
    w, v, path = np.array([-1.0, 1.5]), np.zeros(2), []
    for _ in range(steps):
        path.append(w.copy())
        v = mom * v - lr * (A_demo @ w)
        w = w + v
    return np.array(path)
g1, g2 = np.meshgrid(np.linspace(-1.3, 1.3, 200), np.linspace(-0.5, 1.8, 200))
L_demo = 0.5 * (20 * g1 ** 2 + g2 ** 2)
fig, ax = new_figure("Narrow valley: plain gradient descent zig-zags, momentum glides", "w1 (steep)", "w2 (flat)")
ax.contour(g1, g2, L_demo, levels=np.logspace(-2, 1.4, 14), colors="#CBD5E1")
for lr, mom, lab in [(0.095, 0.0, "GD lr 0.095"), (0.03, 0.8, "momentum lr 0.03, beta 0.8")]:
    p = gd_path(lr, mom)
    ax.plot(p[:, 0], p[:, 1], "o-", ms=3, label=f"{lab}: loss after 40 steps {0.5 * p[-1] @ A_demo @ p[-1]:.1e}")
ax.legend(fontsize=8)
plt.show()
""")]
# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math, step by step
### 2.1 Variance propagation and initialisation
One layer: $z_j = \sum_{i=1}^{n_{in}} w_{ij}a_i$ with weights drawn independently, $E[w] = 0$, $\operatorname{Var}(w) = \sigma_w^2$, independent of the inputs. For independent zero-mean products, $\operatorname{Var}(w a) = E[w^2]E[a^2] = \sigma_w^2 E[a^2]$, and variances of independent terms add:
$$\operatorname{Var}(z_j) = n_{in}\,\sigma_w^2\,E[a^2].$$
- **tanh / linear (Xavier / Glorot):** near 0, $\tanh(z) \approx z$, so $E[a^2] \approx \operatorname{Var}(z_{prev})$. Constant forward variance needs $n_{in}\sigma_w^2 = 1$; the backward pass (gradients go through $W^\top$) needs $n_{out}\sigma_w^2 = 1$. The compromise: $\boxed{\sigma_w^2 = \frac{2}{n_{in} + n_{out}}}$ (Keras `glorot_normal`; `glorot_uniform` uses $U(-r, r)$ with $r = \sqrt{6/(n_{in}+n_{out})}$, same variance $r^2/3$).
- **ReLU (He / Kaiming):** $a = \max(0, z)$ with $z$ symmetric around 0 keeps half the mass: $E[a^2] = \frac12\operatorname{Var}(z)$. Constant variance needs $n_{in}\sigma_w^2\cdot\frac12 = 1$: $\boxed{\sigma_w^2 = \frac{2}{n_{in}}}$ (Keras `he_normal`).
- Biases start at 0. **Never** start all weights equal (m31 Part 7: identical units stay identical).
### 2.2 Vanishing and exploding gradients
Backprop multiplies one Jacobian per layer: $\frac{\partial J}{\partial A^{(l)}} = \frac{\partial J}{\partial A^{(L)}}\prod_{k=l+1}^{L}\big(\operatorname{diag}\phi'(Z^{(k)})\,W^{(k)\top}\big)$. If the typical gain per layer is $\gamma$, the gradient size at layer $l$ scales like $\gamma^{L-l}$: **vanishing** for $\gamma < 1$ (early layers stop learning), **exploding** for $\gamma > 1$ (NaN). Causes: a wrong weight scale; saturated sigmoid/tanh ($\phi' \approx 0$; the sigmoid's $\phi' \le 0.25$ alone gives $0.25^{L}$); very deep plain stacks. Fixes: Xavier/He init, ReLU-type activations, batch normalisation (2.6), residual connections, gradient clipping (`clipnorm`) against explosions.
### 2.3 From SGD to Adam, one idea at a time
Minibatch gradient $g_t = \frac1{|B|}\sum_{i\in B}\nabla_\theta L_i(\theta_t)$: an unbiased but noisy estimate of the full gradient.
**SGD:** $\theta_{t+1} = \theta_t - \eta\,g_t$. On a quadratic with curvatures $\lambda_{max} \ge \lambda_{min}$ it converges only if $\eta < 2/\lambda_{max}$, and then the flat direction shrinks by only $(1 - \eta\lambda_{min})$ per step: the **condition number** $\kappa = \lambda_{max}/\lambda_{min}$ sets the speed.
**Momentum** (Polyak; Goodfellow p.311): keep a velocity, an exponentially decaying sum of past steps,
$$v_{t+1} = \beta v_t - \eta g_t,\qquad \theta_{t+1} = \theta_t + v_{t+1}\qquad(\text{Keras } \texttt{SGD(momentum=}\beta\texttt{)}).$$
Unrolled: $v_{t+1} = -\eta\sum_{k=0}^{t}\beta^k g_{t-k}$. With a constant gradient $g$ the velocity tends to $-\eta g/(1-\beta)$: a **10x larger effective step** for $\beta = 0.9$ along consistent directions, while alternating components (the zig-zag) cancel.
**RMSProp** (Goodfellow Algorithm 8.5): divide each coordinate by a running root-mean-square of its own gradient,
$$s_t = \rho s_{t-1} + (1-\rho)\,g_t\odot g_t,\qquad \theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{s_t} + \epsilon}\odot g_t .$$
A coordinate whose gradient is consistently 100x larger gets a 100x smaller step: the valley of Part 1 becomes round. The step size is roughly $\eta$ per coordinate, whatever the gradient scale.
**Adam** = momentum on the gradient (first moment) + RMSProp on its square (second moment) + **bias correction**:
$$m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t,\qquad s_t = \beta_2 s_{t-1} + (1-\beta_2)g_t\odot g_t,\qquad m_0 = s_0 = 0 .$$
*Why bias correction:* unroll $m_t = (1-\beta_1)\sum_{k=1}^{t}\beta_1^{t-k}g_k$. If the $g_k$ have a stationary mean $E[g]$, then $E[m_t] = (1-\beta_1)\sum_{k=1}^{t}\beta_1^{t-k}\,E[g] = (1-\beta_1^t)\,E[g]$ (geometric sum). Starting at zero biases $m_t$ toward 0 by the factor $1-\beta_1^t$ (at $t = 1$: only 10 % for $\beta_1 = 0.9$; for $s_t$ with $\beta_2 = 0.999$: only 0.1 %). Divide it out:
$$\hat m_t = \frac{m_t}{1-\beta_1^t},\qquad \hat s_t = \frac{s_t}{1-\beta_2^t},\qquad \theta_{t+1} = \theta_t - \eta\,\frac{\hat m_t}{\sqrt{\hat s_t} + \epsilon}.$$
At $t=1$: $\hat m_1 = g_1$, $\hat s_1 = g_1^2$, so the first step is $\eta\,\text{sign}(g_1)$ per coordinate: **the learning rate is the step size in parameter units**, which is why $\eta = 10^{-3}$ works for most problems. (Keras folds the corrections into the rate, $\eta_t = \eta\sqrt{1-\beta_2^t}/(1-\beta_1^t)$, and adds $\epsilon$ to the uncorrected $\sqrt{s_t}$: identical except for where the tiny $\epsilon$ sits.) Defaults: $\beta_1 = 0.9$ (averages ~10 steps), $\beta_2 = 0.999$ (~1000 steps), $\epsilon = 10^{-7}$ in Keras.
### 2.4 Learning-rate schedules
A constant rate either learns fast and then rattles around the minimum (gradient noise $\propto \eta$) or is small and slow. Schedules use a large rate early and a small one late (step = optimiser update $t$, total $T$):
- **step decay:** $\eta_t = \eta_0\,\gamma^{\lfloor t/s\rfloor}$ (e.g. halve every $s$ steps);
- **exponential:** $\eta_t = \eta_0\,\gamma^{t/s}$ (Keras `ExponentialDecay(eta0, s, gamma)`);
- **cosine:** $\eta_t = \eta_{min} + \frac12(\eta_0 - \eta_{min})\big(1 + \cos\frac{\pi t}{T}\big)$ (Keras `CosineDecay`);
- **linear warm-up** for the first $t_w$ steps, $\eta_t = \eta_0\,t/t_w$, then cosine: avoids huge early Adam steps while $\hat s_t$ is still a poor estimate (Keras `CosineDecay(0, T - t_w, warmup_target=eta0, warmup_steps=t_w)`).
### 2.5 L2 penalty vs decoupled weight decay
Add $\frac{\lambda}{2}\|\theta\|^2$ to the loss: the gradient gains $\lambda\theta$ and the SGD step becomes
$$\theta_{t+1} = \theta_t - \eta(g_t + \lambda\theta_t) = (1 - \eta\lambda)\,\theta_t - \eta g_t :$$
for SGD, "L2 penalty" and "multiply the weights by $(1-\eta\lambda)$ each step" (**weight decay**) are the same thing. For **Adam they differ**: the penalty gradient $\lambda\theta$ is divided by $\sqrt{\hat s}$, so weights with large gradients are decayed *less*. **AdamW** decouples it: $\theta \leftarrow \theta - \eta\lambda_{wd}\theta$, then the usual Adam step on $g_t$ alone (Keras `AdamW(weight_decay=...)`). Statistically L2 is a Gaussian prior on the weights, $\theta \sim N(0, 1/\lambda)$ per unit of data weight, and the MAP estimate is ridge (m08, m26).
### 2.6 Dropout: training a crowd of sub-networks
During training each unit is kept with probability $q = 1 - p$ and zeroed otherwise. **Inverted dropout** scales the survivors by $1/q$: $\tilde a = a\odot d/q$, $d_i \sim \text{Bernoulli}(q)$, so $E[\tilde a] = a$ and nothing changes at inference (Keras `Dropout(rate=p)` does exactly this; `training=False` turns it off).
**Ensemble view** (Goodfellow p.279): each mask $d$ picks one of $2^n$ sub-networks sharing weights; training samples a sub-network per step. The ensemble prediction is the renormalised **geometric mean** $\tilde P(y\mid v) \propto \big(\prod_{d} P(y\mid v; d)\big)^{1/2^n}$. For a softmax layer $P(y\mid v;d) = \text{softmax}(W^\top(d\odot v) + b)_y$, the log of the geometric mean is $\frac1{2^n}\sum_d [W_{:,y}^\top(d\odot v) + b_y] + \text{const} = \frac12 W_{:,y}^\top v + b_y + \text{const}$ (each $d_i$ is 1 in half the masks), so
$$\tilde P_{\text{ensemble}}(y\mid v) = \text{softmax}\big(\tfrac12 W^\top v + b\big)_y :$$
the **weight scaling rule** (multiply by the keep probability at test time; inverted dropout does it during training instead) is *exact* for one softmax layer and an approximation for deep nonlinear nets (checked in 3.4).
### 2.7 Batch normalisation
For one feature over a minibatch of $m$ rows: $\mu_B = \frac1m\sum_i x_i$, $\sigma_B^2 = \frac1m\sum_i(x_i - \mu_B)^2$, then
$$\hat x_i = \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}},\qquad y_i = \gamma\hat x_i + \beta .$$
$\gamma, \beta$ are learned so the layer can undo the normalisation if useful. **Backward** (every $x_i$ affects $\mu_B$ and $\sigma_B^2$, so the gradient has three paths): with upstream $\partial J/\partial y_i$,
$$\frac{\partial J}{\partial\beta} = \sum_i\frac{\partial J}{\partial y_i},\qquad \frac{\partial J}{\partial\gamma} = \sum_i\frac{\partial J}{\partial y_i}\hat x_i,\qquad
\frac{\partial J}{\partial x_i} = \frac{\gamma}{m\sqrt{\sigma_B^2+\epsilon}}\Big(m\frac{\partial J}{\partial y_i} - \sum_j\frac{\partial J}{\partial y_j} - \hat x_i\sum_j\frac{\partial J}{\partial y_j}\hat x_j\Big).$$
(Derivation: $\partial\hat x_i/\partial x_k = \frac{1}{\sqrt{\sigma^2+\epsilon}}\big(\delta_{ik} - \frac1m - \frac1m\hat x_i\hat x_k\big)$, using $\partial\mu/\partial x_k = 1/m$ and $\partial\sigma^2/\partial x_k = \frac2m(x_k - \mu)$.) The gradient is orthogonal to shifting or scaling the whole batch: a layer below cannot blow up the scale. **Inference** uses running averages updated during training, $\mu_{run} \leftarrow \alpha\mu_{run} + (1-\alpha)\mu_B$ (Keras `momentum=0.99`, `epsilon=1e-3`), so a single die gets a deterministic output. Effects: higher usable learning rates, less sensitivity to initialisation, mild regularisation from batch noise; problems with tiny batches (Part 7).
### 2.8 Early stopping and reading loss curves
Train while watching the validation loss; keep the weights of the best epoch; stop after `patience` epochs without improvement. For a quadratic loss, gradient descent stopped after $t$ steps of size $\eta$ behaves like L2 with $\lambda \approx 1/(t\eta)$: fewer steps = stronger regularisation.
| Curves | Diagnosis | What to do |
|---|---|---|
| train high, validation ≈ train | **under-fitting** (high bias) | bigger net, more epochs, larger learning rate, less regularisation |
| train low, validation much higher and rising | **over-fitting** (high variance) | early stopping, L2, dropout, more data, fewer features |
| both low and close | good fit | stop, test once on held-out lots |
| loss jumps up / NaN | step too large or exploding gradients | lower the learning rate, warm-up, clip, check init |
| loss flat from the start | vanishing gradients, dead units, rate far too small | check init, activations, the gradient (m31) |
""")]
# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy) and match Keras
### 3.1 Initialisation: watch the signal and the gradient through 20 layers
"""),
code(r"""
ACT = {"tanh": (np.tanh, lambda z, a: 1 - a ** 2), "relu": (lambda z: np.maximum(0, z), lambda z, a: (z > 0) * 1.0)}
def init_sd(kind, fan_in, fan_out):
    return {"small": 0.01, "xavier": np.sqrt(2 / (fan_in + fan_out)), "he": np.sqrt(2 / fan_in), "large": 1.0}[kind]
def depth_stats(depth=20, width=128, act="tanh", init="xavier", seed=0, n=512):
    rng = np.random.default_rng(seed)
    phi, dphi = ACT[act]
    a = rng.normal(size=(n, width))
    Ws, Zs, As = [], [], [a]
    for _ in range(depth):
        W = rng.normal(0, init_sd(init, width, width), (width, width))
        z = As[-1] @ W
        Ws.append(W)
        Zs.append(z)
        As.append(phi(z))
    g = rng.normal(size=(n, width)) / n          # an arbitrary upstream gradient at the top
    gnorm = np.empty(depth)
    for l in reversed(range(depth)):
        dz = g * dphi(Zs[l], As[l + 1])
        gnorm[l] = np.linalg.norm(As[l].T @ dz)  # ||dJ/dW|| of layer l
        g = dz @ Ws[l].T
    rms = np.array([np.sqrt(np.mean(a_ ** 2)) for a_ in As[1:]])
    sat = float(np.mean(np.abs(As[-1]) > 0.99)) if act == "tanh" else float(np.mean(As[-1] == 0))
    return rms, gnorm, sat
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
rows = []
for act, init in [("tanh", "small"), ("tanh", "xavier"), ("tanh", "large"), ("relu", "xavier"), ("relu", "he")]:
    rms, gn, sat = depth_stats(act=act, init=init)
    axes[0].semilogy(range(1, 21), rms + 1e-30, "o-", ms=3, label=f"{act} + {init}")
    axes[1].semilogy(range(1, 21), gn + 1e-30, "o-", ms=3, label=f"{act} + {init}")
    rows.append({"activation": act, "init": init, "RMS activation layer 1": rms[0], "layer 20": rms[-1],
                 "grad norm layer 1 / layer 20": gn[0] / gn[-1], "saturated or dead at layer 20": sat})
axes[0].set(xlabel="layer", ylabel="RMS of activations", title="Forward signal")
axes[1].set(xlabel="layer", ylabel="||dJ/dW||", title="Gradient reaching each layer")
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.show()
init_table = pd.DataFrame(rows)
display(init_table.round(4))
r = {(a, i): depth_stats(act=a, init=i) for a, i in [("tanh", "small"), ("tanh", "large"), ("relu", "he"), ("relu", "xavier")]}
check("tanh + tiny init: the signal vanishes by layer 20 (RMS < 1e-10)", bool(r[("tanh", "small")][0][-1] < 1e-10), True)
check("tanh + sd 1: most units saturate (|a| > 0.99)", bool(r[("tanh", "large")][2] > 0.5), True)
he_ratio = r[("relu", "he")][0][-1] / r[("relu", "he")][0][0]
check("ReLU + He keeps the RMS within a factor 3 over 20 layers", bool(1 / 3 < he_ratio < 3), True)
check("ReLU + Xavier shrinks it (about 1/sqrt(2) per layer)", bool(r[("relu", "xavier")][0][-1] / r[("relu", "xavier")][0][0] < 0.01), True)
"""),
md(r"""
Reading the table: the tiny init dies geometrically (vanishing signal *and* gradient), sd 1 saturates tanh (gradient through $\phi' \approx 0$), Xavier keeps tanh healthy, and for ReLU only He keeps the scale: Xavier loses a factor $\sqrt 2$ per layer, exactly the $E[a^2] = \frac12\operatorname{Var}(z)$ of 2.1.
### 3.2 The four optimisers in NumPy, matched to Keras
Test problem: a rotated quadratic bowl $J(\theta) = \frac12\theta^\top A\theta$ with condition number 25 (a narrow valley not aligned with the axes).
"""),
code(r"""
rot = np.array([[np.cos(0.5), -np.sin(0.5)], [np.sin(0.5), np.cos(0.5)]])
A_bowl = rot @ np.diag([25.0, 1.0]) @ rot.T
def bowl_grad(w):
    return A_bowl @ w
def bowl_loss(w):
    return 0.5 * w @ A_bowl @ w
def optimise(kind, lr, steps, w0=(1.0, 1.0), beta=0.9, rho=0.9, b1=0.9, b2=0.999, eps=1e-7, wd=0.0, grad=bowl_grad):
    w = np.array(w0, dtype=float)
    v, s, m = np.zeros_like(w), np.zeros_like(w), np.zeros_like(w)
    path = [w.copy()]
    for t in range(1, steps + 1):
        g = grad(w)
        if kind == "sgd":
            w = w - lr * g
        elif kind == "momentum":
            v = beta * v - lr * g
            w = w + v
        elif kind == "rmsprop":
            s = rho * s + (1 - rho) * g * g
            w = w - lr * g / (np.sqrt(s) + eps)
        elif kind in ("adam", "adamw"):
            if kind == "adamw":
                w = w - lr * wd * w                   # decoupled decay first (as Keras does)
            m = b1 * m + (1 - b1) * g
            s = b2 * s + (1 - b2) * g * g
            m_hat, s_hat = m / (1 - b1 ** t), s / (1 - b2 ** t)
            w = w - lr * m_hat / (np.sqrt(s_hat) + eps)
        path.append(w.copy())
    return np.array(path)
def keras_path(opt, steps, w0=(1.0, 1.0)):
    w = tf.Variable(np.array(w0), dtype=tf.float64)
    Ak = tf.constant(A_bowl)
    out = [w.numpy().copy()]
    for _ in range(steps):
        with tf.GradientTape() as tape:
            loss = 0.5 * tf.tensordot(w, tf.linalg.matvec(Ak, w), 1)
        opt.apply_gradients([(tape.gradient(loss, w), w)])
        out.append(w.numpy().copy())
    return np.array(out)
K = tf.keras.optimizers
cases = {
    "sgd": (dict(lr=0.07), K.SGD(learning_rate=0.07)),
    "momentum": (dict(lr=0.02, beta=0.9), K.SGD(learning_rate=0.02, momentum=0.9)),
    "rmsprop": (dict(lr=0.02, rho=0.9), K.RMSprop(learning_rate=0.02, rho=0.9, epsilon=1e-7)),
    "adam": (dict(lr=0.05), K.Adam(learning_rate=0.05, beta_1=0.9, beta_2=0.999, epsilon=1e-7)),
    "adamw": (dict(lr=0.05, wd=0.1), K.AdamW(learning_rate=0.05, weight_decay=0.1, epsilon=1e-7)),
}
paths, match = {}, {}
for name, (hp, kopt) in cases.items():
    paths[name] = optimise(name, steps=60, **hp)
    match[name] = float(np.abs(paths[name] - keras_path(kopt, 60)).max())
print("max |NumPy - Keras| over 60 steps:", {k: f"{v:.1e}" for k, v in match.items()})
for name, d in match.items():
    check(f"{name}: NumPy update = Keras over 60 steps (1e-5; Keras keeps lr in float32)", bool(d < 1e-5), True)
"""),
code(r"""
def steps_to(path, tol=1e-6):
    L = np.array([bowl_loss(w) for w in path])
    hit = np.nonzero(L < tol)[0]
    return int(hit[0]) if len(hit) else None
# momentum tuned for kappa = 25: lr = (2/(sqrt(25)+1))^2 ~ 0.1, beta = ((sqrt(25)-1)/(sqrt(25)+1))^2 ~ 0.45
race = {"sgd": optimise("sgd", 0.07, 400), "momentum": optimise("momentum", 0.1, 400, beta=0.5),
        "rmsprop": optimise("rmsprop", 0.02, 400), "adam": optimise("adam", 0.05, 400)}
display(pd.DataFrame({k: {"steps to loss < 1e-6": steps_to(p), "final loss": bowl_loss(p[-1])} for k, p in race.items()}).T)
g1, g2 = np.meshgrid(np.linspace(-1.5, 1.5, 200), np.linspace(-1.5, 1.5, 200))
LL = 0.5 * (A_bowl[0, 0] * g1 ** 2 + 2 * A_bowl[0, 1] * g1 * g2 + A_bowl[1, 1] * g2 ** 2)
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
axes[0].contour(g1, g2, LL, levels=np.logspace(-3, 1.5, 15), colors="#CBD5E1")
for k, p in race.items():
    axes[0].plot(p[:80, 0], p[:80, 1], "o-", ms=2, lw=1, label=k)
    axes[1].semilogy([bowl_loss(w) + 1e-16 for w in p], label=k)
axes[0].set(title="First 80 steps on the rotated valley", xlabel="w1", ylabel="w2")
axes[1].set(title="Loss vs step", xlabel="step", ylabel="loss")
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.show()
check("momentum reaches 1e-6 in fewer steps than plain SGD", bool(steps_to(race["momentum"]) < steps_to(race["sgd"])), True)
"""),
md(r"""
On this noiseless bowl every method converges; momentum (tuned for the condition number) and the adaptive methods need far fewer steps than plain SGD. With **noisy** minibatch gradients a constant rate leaves every optimiser rattling around the minimum at a noise floor proportional to the step size: that is what learning-rate schedules fix (3.3).
**Bias correction, numerically:** with a constant gradient $g = 1$, the uncorrected first moment after $t$ steps is $1 - 0.9^t$:
"""),
code(r"""
m_, s_ = 0.0, 0.0
rows = []
for t in range(1, 6):
    m_ = 0.9 * m_ + 0.1 * 1.0
    s_ = 0.999 * s_ + 0.001 * 1.0
    rows.append({"t": t, "m_t": m_, "1 - 0.9^t": 1 - 0.9 ** t, "m_hat": m_ / (1 - 0.9 ** t),
                 "uncorrected step m/sqrt(s)": m_ / np.sqrt(s_), "corrected step": (m_ / (1 - 0.9 ** t)) / np.sqrt(s_ / (1 - 0.999 ** t))})
display(pd.DataFrame(rows).round(4))
check("bias-corrected first moment equals the true mean gradient", rows[-1]["m_hat"], 1.0, tol=1e-12)
"""),
md(r"""
Without correction the first steps would be $m/\sqrt s \approx 3.2$ times too large ($0.1/\sqrt{0.001}$) and decay erratically; with correction every step is exactly $\eta$.
### 3.3 Learning-rate schedules vs Keras
"""),
code(r"""
def step_decay(t, eta0, gamma, every):
    return eta0 * gamma ** np.floor(t / every)
def exp_decay(t, eta0, gamma, every):
    return eta0 * gamma ** (t / every)
def cosine(t, eta0, T, eta_min=0.0):
    t = np.minimum(t, T)
    return eta_min + 0.5 * (eta0 - eta_min) * (1 + np.cos(np.pi * t / T))
def warmup_cosine(t, eta0, warm, T):
    t = np.asarray(t, dtype=float)
    return np.where(t < warm, eta0 * t / warm, cosine(t - warm, eta0, T - warm))
ts = np.arange(0, 201)
sched = K.schedules
k_exp = np.array([float(sched.ExponentialDecay(0.1, 20, 0.5)(t)) for t in ts])
k_step = np.array([float(sched.ExponentialDecay(0.1, 50, 0.5, staircase=True)(t)) for t in ts])
k_cos = np.array([float(sched.CosineDecay(0.1, 200)(t)) for t in ts])
k_wc = np.array([float(sched.CosineDecay(0.0, 180, warmup_target=0.1, warmup_steps=20)(t)) for t in ts])
check_array("exponential decay = Keras ExponentialDecay", exp_decay(ts, 0.1, 0.5, 20), k_exp, tol=1e-6)
check_array("step decay = Keras ExponentialDecay(staircase=True)", step_decay(ts, 0.1, 0.5, 50), k_step, tol=1e-6)
check_array("cosine = Keras CosineDecay", cosine(ts, 0.1, 200), k_cos, tol=1e-6)
check_array("warm-up + cosine = Keras CosineDecay(warmup_target, warmup_steps)", warmup_cosine(ts, 0.1, 20, 200), k_wc, tol=1e-6)
fig, ax = new_figure("Learning-rate schedules", "optimiser step t", "learning rate")
for lab, y_ in [("step (halve every 50)", k_step), ("exponential", k_exp), ("cosine", k_cos), ("warm-up 20 + cosine", k_wc)]:
    ax.plot(ts, y_, label=lab)
ax.legend()
plt.show()
def adam_noisy(sched_fn, steps=400, seed=0, noise=1.0):
    # minibatch-like noisy gradient: true gradient + N(0, noise^2) per coordinate
    rng_ = np.random.default_rng(seed)
    w, m, s = np.array([1.0, 1.0]), np.zeros(2), np.zeros(2)
    for t in range(1, steps + 1):
        g = bowl_grad(w) + rng_.normal(0, noise, 2)
        m = 0.9 * m + 0.1 * g
        s = 0.999 * s + 0.001 * g * g
        w = w - sched_fn(t) * (m / (1 - 0.9 ** t)) / (np.sqrt(s / (1 - 0.999 ** t)) + 1e-7)
    return bowl_loss(w)
L_const = np.mean([adam_noisy(lambda t: 0.05, seed=s_) for s_ in range(20)])
L_cos = np.mean([adam_noisy(lambda t: cosine(t, 0.05, 400), seed=s_) for s_ in range(20)])
print(f"Adam with noisy gradients, mean final loss over 20 seeds: constant lr {L_const:.2e}, cosine schedule {L_cos:.2e}")
check("with noisy gradients a cosine schedule ends at least 2x lower than a constant rate", bool(L_cos < 0.5 * L_const), True)
"""),
md(r"""
### 3.4 L2 vs weight decay, and dropout as an ensemble
"""),
code(r"""
lam, lr_ = 0.1, 0.05
sgd_l2 = optimise("sgd", lr_, 50, grad=lambda w: bowl_grad(w) + lam * w)
w, path_wd = np.array([1.0, 1.0]), [np.array([1.0, 1.0])]
for _ in range(50):
    w = (1 - lr_ * lam) * w - lr_ * bowl_grad(w)
    path_wd.append(w)
check_array("SGD: L2 penalty = weight decay (1 - lr lambda)", sgd_l2, np.array(path_wd), tol=1e-12)
adam_l2 = optimise("adam", lr_, 50, grad=lambda w: bowl_grad(w) + lam * w)
adamw = optimise("adamw", lr_, 50, wd=lam)
print("Adam + L2 vs AdamW after 50 steps:", adam_l2[-1].round(5), adamw[-1].round(5), "-> not the same update")
check("Adam: L2 penalty differs from decoupled weight decay", bool(np.abs(adam_l2[-1] - adamw[-1]).max() > 1e-3), True)
"""),
code(r"""
# Dropout ensemble = weight scaling, exactly, for one softmax layer (Goodfellow eq. 7.58-7.66)
rng = np.random.default_rng(0)
n_in = 10
W_s, b_s, v_s = rng.normal(size=(n_in, 3)), rng.normal(size=3), rng.normal(size=n_in)
def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)
masks = np.array(list(itertools.product([0, 1], repeat=n_in)), dtype=float)      # all 2^10 = 1024 sub-networks
logp = np.log(softmax((masks * v_s) @ W_s + b_s))
geo = np.exp(logp.mean(axis=0))
geo /= geo.sum()
check_array("geometric-mean ensemble of 1024 masks = softmax(W v / 2 + b)", geo, softmax(0.5 * v_s @ W_s + b_s), tol=1e-12)
arith = softmax((masks * v_s) @ W_s + b_s).mean(axis=0)
print("geometric ensemble:", geo.round(4), " weight scaling:", softmax(0.5 * v_s @ W_s + b_s).round(4), " arithmetic mean:", arith.round(4))
# inverted dropout vs Keras Dropout
a_in = np.ones((2000, 50))
d_k = tf.keras.layers.Dropout(0.3, seed=1)
out_k = d_k(a_in, training=True).numpy()
print("Keras Dropout(0.3) training=True: kept values", np.unique(out_k).round(4), "mean", out_k.mean().round(4))
check("Keras scales survivors by 1/(1-p) (inverted dropout)", float(out_k.max()), 1 / 0.7, tol=1e-6)
check("expected activation is preserved", float(out_k.mean()), 1.0, tol=0.02)
check_array("training=False is the identity", d_k(a_in[:5], training=False).numpy(), a_in[:5], tol=0)
"""),
md(r"""
### 3.5 Batch normalisation forward and backward vs Keras (+ finite-difference check)
"""),
code(r"""
def bn_forward(x, gamma, beta, eps=1e-3):
    mu, var = x.mean(axis=0), x.var(axis=0)
    xh = (x - mu) / np.sqrt(var + eps)
    return gamma * xh + beta, (xh, var, gamma, eps)
def bn_backward(dy, cache):
    xh, var, gamma, eps = cache
    m = len(dy)
    dbeta, dgamma = dy.sum(axis=0), (dy * xh).sum(axis=0)
    dxh = dy * gamma
    dx = (m * dxh - dxh.sum(axis=0) - xh * (dxh * xh).sum(axis=0)) / (m * np.sqrt(var + eps))
    return dx, dgamma, dbeta
rng = np.random.default_rng(3)
xb = rng.normal(5.0, 3.0, (32, 6))
gam, bet = rng.uniform(0.5, 2, 6), rng.normal(size=6)
G = rng.normal(size=xb.shape)                      # upstream gradient dJ/dy (J = sum(G * y))
bn = tf.keras.layers.BatchNormalization(momentum=0.99, epsilon=1e-3, dtype="float64")
bn.build((None, 6))
bn.gamma.assign(gam)
bn.beta.assign(bet)
xv = tf.Variable(xb)
with tf.GradientTape() as tape:
    y_k = bn(xv, training=True)
    J_k = tf.reduce_sum(y_k * G)
dx_k, dg_k, db_k = tape.gradient(J_k, [xv, bn.gamma, bn.beta])
y_np, cache = bn_forward(xb, gam, bet)
dx_np, dg_np, db_np = bn_backward(G, cache)
print("max |NumPy - Keras|: y", f"{np.abs(y_np - y_k.numpy()).max():.1e}", " dx", f"{np.abs(dx_np - dx_k.numpy()).max():.1e}",
      " dgamma", f"{np.abs(dg_np - dg_k.numpy()).max():.1e}", " dbeta", f"{np.abs(db_np - db_k.numpy()).max():.1e}")
check_array("BN forward = Keras BatchNormalization(training=True)", y_np, y_k.numpy(), tol=1e-12)
check_array("BN dx = tf.GradientTape", dx_np, dx_k.numpy(), tol=1e-12)
check_array("BN dgamma, dbeta = tf.GradientTape", np.r_[dg_np, db_np], np.r_[dg_k.numpy(), db_k.numpy()], tol=1e-12)
check_array("Keras moving mean = 0.99 * 0 + 0.01 * batch mean", bn.moving_mean.numpy(), 0.01 * xb.mean(0), tol=1e-12)
num = np.zeros_like(xb)
for i in np.ndindex(xb.shape):
    xp, xm = xb.copy(), xb.copy()
    xp[i] += 1e-6
    xm[i] -= 1e-6
    num[i] = (np.sum(G * bn_forward(xp, gam, bet)[0]) - np.sum(G * bn_forward(xm, gam, bet)[0])) / 2e-6
rel = np.linalg.norm(num - dx_np) / np.linalg.norm(num + dx_np)
check("BN backward passes the finite-difference check (rel < 1e-7)", bool(rel < 1e-7), True)
check("dx sums to zero per feature (shifting the batch changes nothing)", float(np.abs(dx_np.sum(0)).max()), 0.0, tol=1e-10)
""")]
# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. Statistics behind it
- **L2 = Gaussian prior, MAP estimate** (m26 2.8): minimising $\text{NLL} + \frac\lambda2\|\theta\|^2$ is maximising the posterior with $\theta \sim N(0, \lambda^{-1}I)$ (per unit of the averaged loss). Larger $\lambda$ = stronger belief in small weights = smoother function = more bias, less variance.
- **Bias-variance:** a 128-128 net on 300 dies has ~20 000 parameters: very low bias, very high variance. Each technique trades a little bias for much less variance; the validation loss tells you whether the trade paid.
- **Early stopping ≈ L2:** near a minimum, $t$ gradient steps of size $\eta$ shrink the components with curvature $\lambda_i \ll 1/(t\eta)$ toward the start (0), like ridge with $\lambda \approx 1/(t\eta)$. The number of epochs is a regularisation hyperparameter chosen on validation data.
- **Dropout = approximate model averaging** (2.6) and multiplicative noise: units cannot co-adapt to rely on one specific partner.
- **Batch norm** changes the optimisation geometry (smoother loss surface, scale-invariant weights) more than it regularises; its noise from batch statistics is a weak regulariser.
- **Optimiser choice is empirical** (Goodfellow p.325: no single best algorithm). Adam with default betas is robust to its hyperparameters; SGD + momentum with a tuned schedule often generalises equally well or better on large problems.
- **Stochasticity:** two seeds give different curves. Compare techniques over several seeds (Part 6 uses one seed for speed; the checks use tolerant thresholds).
""")]
# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data: what these techniques need
| Topic | What to do | Why |
|---|---|---|
| Validation split | hold out whole lots / wafers (not random dies) for early stopping and tuning; keep a separate test set | early stopping *selects* on validation: its score is optimistic; report the untouched test set |
| Scaling | standardise inputs (train statistics) | Xavier/He assume unit-variance inputs; Adam is less sensitive but not immune |
| Batch size | 32-256; BN needs at least ~16 rows per batch | small batches = noisy gradients (some regularisation), large batches = fewer, more accurate steps (raise the learning rate roughly in proportion) |
| Learning rate | Adam $10^{-3}$; SGD+momentum $10^{-2}$-$10^{-1}$; use a range test on a log grid | the most important hyperparameter |
| Epochs | set high, let early stopping choose (patience 10-30 epochs, `restore_best_weights=True`) | removes one hyperparameter |
| Nuisance inputs | drop parameters that are constant, duplicated or known to be irrelevant | each useless input adds weights the net can over-fit with |
| Class imbalance | per-bin recall; class weights (m42) | regularisation does not fix imbalance |
""")]
# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library version: the same over-fitting problem in Keras, on the GPU
**The problem:** 300 training dies, 24 inputs (the 4 real WS parametrics + 20 nuisance parametrics with no link to the bin), 3 FT bins; validation 500 dies, test 500 dies. A 128-128 ReLU net (19 715 parameters) can memorise it.
| Keras parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `kernel_initializer="he_normal"` | weight start scale $\sqrt{2/n_{in}}$ | ReLU layers | 2.1 |
| `optimizers.Adam(learning_rate, beta_1, beta_2, epsilon)` | adaptive step per weight | `1e-3, 0.9, 0.999, 1e-7` | robust defaults (2.3) |
| `optimizers.AdamW(weight_decay=...)` | Adam + decoupled decay | `1e-4`-`1e-2` | 2.5; preferred over L2 inside Adam |
| `kernel_regularizer=regularizers.L2(l2)` | adds `l2 * sum(w^2)` to the loss (note: no 1/2, so the gradient is `2 l2 w`) | `1e-4`-`1e-2` | 2.5 |
| `layers.Dropout(rate)` | drop fraction `rate` of units in training | 0.1-0.5 after dense layers | 2.6 |
| `layers.BatchNormalization(momentum, epsilon)` | standardise per batch, learn $\gamma, \beta$ | defaults `0.99, 1e-3`; place between `Dense` and the activation | 2.7 |
| `callbacks.EarlyStopping(monitor, patience, restore_best_weights)` | stop when validation stops improving | `"val_loss"`, 20, `True` | 2.8 |
| `optimizers.schedules.CosineDecay` | decaying learning rate | total steps = epochs x batches | 2.4 |
"""),
code(r"""
die = ws_die_bins(1300, seed=2, n_noise=20)
feat = WS_FEATURES + [f"noise_{j}" for j in range(1, 21)]
Xall = die[feat].to_numpy(dtype=float, copy=True)
Xall[:, 2:4] = np.log(Xall[:, 2:4])
yall = die["bin"].to_numpy()
Xtr, Xva, Xte, mu_, sd_ = standardise(Xall[:300], Xall[300:800], Xall[800:])
ytr, yva, yte = yall[:300], yall[300:800], yall[800:]
Xtr, Xva, Xte = (a.astype("float32") for a in (Xtr, Xva, Xte))
L2_ = tf.keras.regularizers.L2
def make_model(width=128, depth=2, dropout=0.0, l2=0.0, bn=False, seed=0):
    tf.keras.utils.set_random_seed(seed)
    layers = [tf.keras.Input(shape=(Xtr.shape[1],))]
    for _ in range(depth):
        layers.append(tf.keras.layers.Dense(width, kernel_initializer="he_normal",
                                            kernel_regularizer=L2_(l2) if l2 else None, use_bias=not bn))
        if bn:
            layers.append(tf.keras.layers.BatchNormalization())
        layers.append(tf.keras.layers.Activation("relu"))
        if dropout:
            layers.append(tf.keras.layers.Dropout(dropout))
    layers.append(tf.keras.layers.Dense(3))
    m = tf.keras.Sequential(layers)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
    return m
def ce(m, X, y):
    return float(tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)(y, m(X, training=False)))
configs = {
    "plain 128-128": dict(),
    "L2 1e-3": dict(l2=1e-3),
    "dropout 0.4": dict(dropout=0.4),
    "batch norm": dict(bn=True),
    "early stopping (patience 20)": dict(es=True),
    "dropout + L2 + early stopping": dict(dropout=0.4, l2=1e-3, es=True),
    "too small: 2 units": dict(width=2, depth=1),
}
results, curves = [], {}
t0 = time.time()
for name, cfg in configs.items():
    cfg = dict(cfg)
    es = cfg.pop("es", False)
    m = make_model(**cfg)
    cbs = [tf.keras.callbacks.EarlyStopping("val_loss", patience=20, restore_best_weights=True)] if es else []
    with tf.device("/GPU:0"):
        h = m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=120, batch_size=64, verbose=0, callbacks=cbs)
    curves[name] = h.history
    results.append({"config": name, "epochs run": len(h.history["loss"]), "train loss": ce(m, Xtr, ytr),
                    "val loss (final weights)": ce(m, Xva, yva), "min val loss": min(h.history["val_loss"]),
                    "test accuracy": float((m(Xte, training=False).numpy().argmax(1) == yte).mean())})
print(f"7 configurations trained on {m.layers[0].kernel.value.device} in {time.time() - t0:.0f} s")
res = pd.DataFrame(results).set_index("config")
display(res.round(3))
"""),
code(r"""
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, name in zip(axes, ["too small: 2 units", "plain 128-128", "dropout + L2 + early stopping"]):
    hh = curves[name]
    ax.plot(hh["loss"], label="train (with dropout / L2 active)")
    ax.plot(hh["val_loss"], label="validation")
    ax.set(title=name, xlabel="epoch", ylabel="cross-entropy", ylim=(0, 1.5))
    ax.legend(fontsize=8)
plt.tight_layout()
plt.show()
plain = res.loc["plain 128-128"]
best = res.loc["dropout + L2 + early stopping"]
small_ = res.loc["too small: 2 units"]
check("plain net over-fits: final val loss > 1.5 x its minimum", bool(plain["val loss (final weights)"] > 1.5 * plain["min val loss"]), True)
check("plain net: train loss far below validation loss", bool(plain["train loss"] < 0.3 * plain["val loss (final weights)"]), True)
check("regularised + early stopping beats the plain net on validation loss", bool(best["val loss (final weights)"] < plain["val loss (final weights)"]), True)
check("early stopping stopped before 120 epochs", bool(res.loc["early stopping (patience 20)", "epochs run"] < 120), True)
check("2-unit net under-fits: its train loss stays high (> 0.25)", bool(small_["train loss"] > 0.25), True)
"""),
md(r"""
### 6.2 Optimisers on the real problem (1000 dies, 4 real inputs, 32-32 ReLU)
"""),
code(r"""
die2 = ws_die_bins(1500, seed=0)
X2 = die2[WS_FEATURES].to_numpy(dtype=float, copy=True)
X2[:, 2:] = np.log(X2[:, 2:])
X2tr, X2va, *_ = standardise(X2[:1000], X2[1000:])
y2tr, y2va = die2["bin"].to_numpy()[:1000], die2["bin"].to_numpy()[1000:]
opt_curves = {}
for name, make_opt in {"SGD 0.01": lambda: K.SGD(0.01), "SGD + momentum 0.9": lambda: K.SGD(0.01, momentum=0.9),
                       "RMSprop 1e-3": lambda: K.RMSprop(1e-3), "Adam 1e-3": lambda: K.Adam(1e-3)}.items():
    tf.keras.utils.set_random_seed(0)
    m = tf.keras.Sequential([tf.keras.Input((4,)), tf.keras.layers.Dense(32, "relu", kernel_initializer="he_normal"),
                             tf.keras.layers.Dense(32, "relu", kernel_initializer="he_normal"), tf.keras.layers.Dense(3)])
    m.compile(make_opt(), tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    with tf.device("/GPU:0"):
        opt_curves[name] = m.fit(X2tr.astype("float32"), y2tr, validation_data=(X2va.astype("float32"), y2va),
                                 epochs=30, batch_size=32, verbose=0).history["val_loss"]
fig, ax = new_figure("Validation loss per epoch, same net and seed", "epoch", "validation cross-entropy")
for k, v in opt_curves.items():
    ax.plot(v, label=f"{k}: final {v[-1]:.3f}")
ax.legend()
plt.show()
check("Adam reaches a lower validation loss than plain SGD in 30 epochs", bool(opt_curves["Adam 1e-3"][-1] < opt_curves["SGD 0.01"][-1]), True)
check("momentum speeds up plain SGD", bool(opt_curves["SGD + momentum 0.9"][-1] < opt_curves["SGD 0.01"][-1]), True)
""")]
# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes, each with a check you can run
| Failure | Symptom | Check |
|---|---|---|
| Learning rate too large | loss oscillates or NaN | loss curve on a log-spaced rate grid (7.1) |
| Wrong init scale | flat loss from the start (vanishing) or NaN (exploding) | activation RMS and gradient norm per layer on one batch (3.1, Goodfellow p.320) |
| Dropout left on at inference | predictions change between two calls on the same die | call the model twice with `training=False` (7.2) |
| Batch norm with tiny batches | noisy batch statistics, train/inference mismatch | spread of the batch mean vs batch size (7.3) |
| L2 inside Adam expected to act like weight decay | decay weaker on high-gradient weights | use `AdamW` (3.4) |
| Early stopping on the test set | optimistic reported accuracy | monitor a validation split; touch the test lots once |
| Comparing techniques on one seed | conclusions flip with the seed | repeat over 3-5 seeds and compare means |
"""),
code(r"""
# 7.1 Adam learning-rate range on the bowl
fig, ax = new_figure("7.1 Adam learning rate: too small, good, too large", "step", "loss")
for lr_try in [1e-3, 5e-2, 1.5]:
    p = optimise("adam", lr_try, 200)
    ax.semilogy([bowl_loss(w) + 1e-16 for w in p], label=f"lr = {lr_try}")
ax.legend()
plt.show()
# 7.2 dropout at inference
md_ = make_model(dropout=0.5)
x1 = Xva[:3]
same_eval = np.allclose(md_(x1, training=False).numpy(), md_(x1, training=False).numpy())
same_train = np.allclose(md_(x1, training=True).numpy(), md_(x1, training=True).numpy())
print("7.2 two calls equal? training=False:", same_eval, " training=True:", same_train)
check("dropout is deterministic only with training=False", bool(same_eval and not same_train), True)
# 7.3 batch-mean noise vs batch size
xs_ = np.random.default_rng(0).normal(0, 1, 100000)
for B in [2, 8, 32, 128]:
    print(f"7.3 batch size {B:4d}: sd of the batch mean {xs_[:len(xs_) // B * B].reshape(-1, B).mean(1).std():.3f} (theory 1/sqrt(B) = {1 / np.sqrt(B):.3f})")
""")]
# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to test data: reading the loss curves of the WS -> FT model
The three panels of 6.1 are the three diagnoses of 2.8:
- **2 units (under-fitting):** train and validation loss stay high and close together. More capacity is needed; regularisation would make it worse.
- **plain 128-128 (over-fitting):** the training loss goes toward 0 while the validation loss reaches its minimum after a few tens of epochs and then climbs: the net is memorising the 300 dies, including retest noise and the 20 nuisance parametrics.
- **dropout + L2 + early stopping:** the training loss stays above the validation loss (dropout and the penalty are active only in training), the validation loss flattens, and the run stops near the best epoch with the best weights restored.
"""),
code(r"""
display(res[["epochs run", "train loss", "val loss (final weights)", "test accuracy"]].round(3))
gap = res["val loss (final weights)"] - res["train loss"]
print("generalisation gap (val - train loss):", gap.round(3).to_dict())
check("the plain net has the largest generalisation gap", gap.idxmax(), "plain 128-128")
"""),
md(r"""
**What this result does and does not support.** It supports "for a small labelled set (hundreds of dies) with many candidate WS parameters, an unregularised wide MLP over-fits within tens of epochs; early stopping on a lot-held-out validation set, plus dropout or weight decay, recovers most of the validation loss". It does **not** support: a ranking of techniques in general (one seed, one data set: rerun over seeds before choosing); claims about the test accuracy of the early-stopped model as an unbiased estimate when the same validation set was used to tune several configurations (use a final untouched test set, as here); or that regularisation fixes missing information (if the real WS parameters do not explain an FT bin, no technique will).
### Summary
- Xavier $\sigma_w^2 = 2/(n_{in}+n_{out})$ for tanh, He $2/n_{in}$ for ReLU: keep activations and gradients the same size through depth.
- Momentum = exponential average of steps; RMSProp = per-weight scaling by the RMS gradient; Adam = both + bias correction $1/(1-\beta^t)$. All matched to Keras over 60 steps.
- Schedules (step, exponential, cosine, warm-up) let adaptive optimisers settle; matched to Keras schedules exactly.
- L2 = weight decay for SGD, not for Adam (use AdamW). Dropout's geometric-mean ensemble = weight scaling, exactly, for a softmax layer.
- Batch norm: normalise with batch statistics, learn $\gamma, \beta$, use running averages at inference; its gradient matched Keras to 1e-16.
- Early stopping picks the epoch count on validation data; read the train/validation curves to tell under- from over-fitting.
Now open `assignment.ipynb`.
""")]
# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = r"""
import os
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m32_training_techniques")
print("GPUs:", tf.config.list_physical_devices("GPU"), "(this assignment is NumPy only; TensorFlow is used only by the checks)")
A = np.array([[8.0, 2.0], [2.0, 1.0]])            # a small ill-conditioned quadratic bowl J = 0.5 w'Aw
def grad(w):
    return A @ w
def keras_run(opt, steps, w0=(1.0, -1.0)):
    w = tf.Variable(np.array(w0), dtype=tf.float64)
    for _ in range(steps):
        with tf.GradientTape() as tape:
            loss = 0.5 * tf.tensordot(w, tf.linalg.matvec(tf.constant(A), w), 1)
        opt.apply_gradients([(tape.gradient(loss, w), w)])
    return w.numpy()
"""
TASKS = [
    (r"""**Task 1 (initialisation).** Write `init_std(fan_in, fan_out, kind)` returning the weight standard deviation for `kind = "xavier"` ($\sqrt{2/(n_{in}+n_{out})}$) or `"he"` ($\sqrt{2/n_{in}}$).""",
     "def init_std(fan_in, fan_out, kind):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def init_std(fan_in, fan_out, kind):\n    return float(np.sqrt(2 / (fan_in + fan_out)) if kind == \"xavier\" else np.sqrt(2 / fan_in))",
     r"""def _keras_sd(init, a, b):
    return float(np.std(init(seed=0)((a, b)).numpy()))
check("T1 xavier = std of Keras glorot_normal (sampled)", init_std(400, 600, "xavier"), _keras_sd(tf.keras.initializers.GlorotNormal, 400, 600), tol=0.02)
check("T1 he = std of Keras he_normal (sampled)", init_std(400, 600, "he"), _keras_sd(tf.keras.initializers.HeNormal, 400, 600), tol=0.02)
check_function("T1 exact values", init_std, [((100, 50, "xavier"), np.sqrt(2 / 150)), ((64, 64, "he"), np.sqrt(2 / 64))], tol=1e-12)"""),
    (r"""**Task 2 (momentum).** Write `momentum_step(w, v, g, lr, beta)` returning the new `(w, v)` in the Keras convention $v \leftarrow \beta v - \eta g$, $w \leftarrow w + v$. Then run 30 steps on the bowl from `w = [1, -1]`, `v = 0`, `lr = 0.05`, `beta = 0.9`; store `w_mom`.""",
     "def momentum_step(w, v, g, lr, beta):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nw_mom = None",
     "def momentum_step(w, v, g, lr, beta):\n    v = beta * v - lr * g\n    return w + v, v\n\n\nw_mom, _v = np.array([1.0, -1.0]), np.zeros(2)\nfor _ in range(30):\n    w_mom, _v = momentum_step(w_mom, _v, grad(w_mom), 0.05, 0.9)",
     r"""check_array("T2 w_mom = Keras SGD(momentum=0.9)", w_mom, keras_run(tf.keras.optimizers.SGD(0.05, momentum=0.9), 30), tol=1e-5)"""),
    (r"""**Task 3 (RMSProp).** Write `rmsprop_step(w, s, g, lr, rho, eps)` returning `(w, s)`: $s \leftarrow \rho s + (1-\rho)g^2$, $w \leftarrow w - \eta g/(\sqrt s + \epsilon)$. Run 30 steps from `w = [1, -1]`, `s = 0`, `lr = 0.01`, `rho = 0.9`, `eps = 1e-7`; store `w_rms`.""",
     "def rmsprop_step(w, s, g, lr, rho, eps):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nw_rms = None",
     "def rmsprop_step(w, s, g, lr, rho, eps):\n    s = rho * s + (1 - rho) * g * g\n    return w - lr * g / (np.sqrt(s) + eps), s\n\n\nw_rms, _s = np.array([1.0, -1.0]), np.zeros(2)\nfor _ in range(30):\n    w_rms, _s = rmsprop_step(w_rms, _s, grad(w_rms), 0.01, 0.9, 1e-7)",
     r"""check_array("T3 w_rms = Keras RMSprop", w_rms, keras_run(tf.keras.optimizers.RMSprop(0.01, rho=0.9, epsilon=1e-7), 30), tol=1e-5)"""),
    (r"""**Task 4 (Adam with bias correction).** Write `adam_step(w, m, s, g, t, lr, b1=0.9, b2=0.999, eps=1e-7)` returning `(w, m, s)` (paper form: $\hat m = m/(1-\beta_1^t)$, $\hat s = s/(1-\beta_2^t)$, $w \leftarrow w - \eta\hat m/(\sqrt{\hat s} + \epsilon)$; `t` starts at 1). Run 50 steps from `w = [1, -1]` with `lr = 0.05`; store `w_adam`.""",
     "def adam_step(w, m, s, g, t, lr, b1=0.9, b2=0.999, eps=1e-7):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nw_adam = None",
     "def adam_step(w, m, s, g, t, lr, b1=0.9, b2=0.999, eps=1e-7):\n    m = b1 * m + (1 - b1) * g\n    s = b2 * s + (1 - b2) * g * g\n    w = w - lr * (m / (1 - b1 ** t)) / (np.sqrt(s / (1 - b2 ** t)) + eps)\n    return w, m, s\n\n\nw_adam, _m, _s = np.array([1.0, -1.0]), np.zeros(2), np.zeros(2)\nfor _t in range(1, 51):\n    w_adam, _m, _s = adam_step(w_adam, _m, _s, grad(w_adam), _t, 0.05)",
     r"""check_array("T4 w_adam = Keras Adam over 50 steps", w_adam, keras_run(tf.keras.optimizers.Adam(0.05, epsilon=1e-7), 50), tol=1e-5)
_w1, _m1, _s1 = adam_step(np.array([0.0, 0.0]), np.zeros(2), np.zeros(2), np.array([3.0, -0.01]), 1, 0.1)
check_array("T4 first Adam step has size lr in every coordinate", _w1, np.array([-0.1, 0.1]), tol=1e-5)"""),
    (r"""**Task 5 (schedule).** Write `warmup_cosine(t, eta0, warm, total)`: linear warm-up $\eta_0 t/t_w$ for $t < t_w$, then cosine decay $\frac12\eta_0(1 + \cos(\pi (t - t_w)/(T - t_w)))$, and 0 after $T$. Scalar `t`.""",
     "def warmup_cosine(t, eta0, warm, total):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def warmup_cosine(t, eta0, warm, total):\n    if t < warm:\n        return eta0 * t / warm\n    u = min(t - warm, total - warm) / (total - warm)\n    return 0.5 * eta0 * (1 + np.cos(np.pi * u))",
     r"""_k = tf.keras.optimizers.schedules.CosineDecay(0.0, 80, warmup_target=0.2, warmup_steps=20)
check_function("T5 warmup_cosine = Keras CosineDecay with warm-up", warmup_cosine,
               [((t, 0.2, 20, 100), float(_k(t))) for t in [0, 5, 19, 20, 33, 60, 99, 100, 130]], tol=1e-6)"""),
    (r"""**Task 6 (L2 = weight decay for SGD).** Write `sgd_l2_step(w, g, lr, lam)` = one SGD step on the loss plus $\frac\lambda2\|w\|^2$, and store `decay_factor` = the number that multiplies `w` in that step (for `lr = 0.1`, `lam = 0.01`).""",
     "def sgd_l2_step(w, g, lr, lam):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\ndecay_factor = None",
     "def sgd_l2_step(w, g, lr, lam):\n    return w - lr * (g + lam * w)\n\n\ndecay_factor = 1 - 0.1 * 0.01",
     r"""_w, _g = np.array([2.0, -1.0, 0.5]), np.array([0.3, 0.1, -0.2])
check_function("T6 sgd_l2_step", sgd_l2_step, [((_w, _g, 0.1, 0.01), (1 - 0.001) * _w - 0.1 * _g)], tol=1e-12)
check("T6 decay_factor", decay_factor, 0.999, tol=1e-12)"""),
    (r"""**Task 7 (inverted dropout).** Write `dropout(a, rate, rng)`: zero each element with probability `rate` (use `rng.random(a.shape) >= rate` as the keep mask) and scale the kept ones by `1 / (1 - rate)`.""",
     "def dropout(a, rate, rng):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def dropout(a, rate, rng):\n    keep = rng.random(a.shape) >= rate\n    return a * keep / (1 - rate)",
     r"""_a = np.ones((400, 500))
_o = dropout(_a, 0.25, np.random.default_rng(0))
_keep = np.random.default_rng(0).random(_a.shape) >= 0.25
check_array("T7 exact mask and scaling", _o, _keep / 0.75, tol=1e-12)
check("T7 expected activation preserved", float(_o.mean()), 1.0, tol=0.01)"""),
    (r"""**Task 8 (batch norm forward).** Write `bn_forward(x, gamma, beta, eps=1e-3)` (training mode: batch mean and **biased** variance per column) returning `y`.""",
     "def bn_forward(x, gamma, beta, eps=1e-3):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def bn_forward(x, gamma, beta, eps=1e-3):\n    return gamma * (x - x.mean(0)) / np.sqrt(x.var(0) + eps) + beta",
     r"""_r = np.random.default_rng(2)
_x, _gm, _bt = _r.normal(3, 2, (20, 4)), _r.uniform(0.5, 2, 4), _r.normal(size=4)
_bn = tf.keras.layers.BatchNormalization(epsilon=1e-3, dtype="float64")
_bn.build((None, 4))
_bn.gamma.assign(_gm)
_bn.beta.assign(_bt)
check_array("T8 bn_forward = Keras BatchNormalization(training=True)", bn_forward(_x, _gm, _bt), _bn(_x, training=True).numpy(), tol=1e-10)"""),
    (r"""**Task 9 (batch norm backward).** Write `bn_backward(dy, x, gamma, eps=1e-3)` returning `(dx, dgamma, dbeta)` (formula of Part 2.7 in the lesson).""",
     "def bn_backward(dy, x, gamma, eps=1e-3):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def bn_backward(dy, x, gamma, eps=1e-3):\n    m = len(x)\n    var = x.var(0)\n    xh = (x - x.mean(0)) / np.sqrt(var + eps)\n    dxh = dy * gamma\n    dx = (m * dxh - dxh.sum(0) - xh * (dxh * xh).sum(0)) / (m * np.sqrt(var + eps))\n    return dx, (dy * xh).sum(0), dy.sum(0)",
     r"""_dy = _r.normal(size=_x.shape)
_xv = tf.Variable(_x)
with tf.GradientTape() as _t:
    _J = tf.reduce_sum(_bn(_xv, training=True) * _dy)
_gx, _gg, _gb = _t.gradient(_J, [_xv, _bn.gamma, _bn.beta])
_dx, _dg, _db = bn_backward(_dy, _x, _gm)
check_array("T9 dx = tf.GradientTape", _dx, _gx.numpy(), tol=1e-10)
check_array("T9 dgamma", _dg, _gg.numpy(), tol=1e-10)
check_array("T9 dbeta", _db, _gb.numpy(), tol=1e-10)"""),
    (r"""**Task 10 (early stopping).** Write `early_stop(val_losses, patience)` returning `(best_epoch, stop_epoch)` (0-based): `best_epoch` = index of the lowest loss seen before stopping; training stops at the first epoch where `patience` consecutive epochs have passed without a new minimum (`stop_epoch` = that epoch's index), or at the last epoch if that never happens. A new minimum must be strictly lower.""",
     "def early_stop(val_losses, patience):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def early_stop(val_losses, patience):\n    best, best_i, wait = np.inf, 0, 0\n    for i, v in enumerate(val_losses):\n        if v < best:\n            best, best_i, wait = v, i, 0\n        else:\n            wait += 1\n            if wait >= patience:\n                return best_i, i\n    return best_i, len(val_losses) - 1",
     r"""def _keras_es(vals, patience):
    cb = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience)
    class _M:
        stop_training = False
    cb.set_model(_M())
    cb.on_train_begin()
    for i, v in enumerate(vals):
        cb.on_epoch_end(i, {"val_loss": v})
        if cb.model.stop_training:
            return int(np.argmin(vals[:i + 1])), i
    return int(np.argmin(vals)), len(vals) - 1
_c1 = [1.0, 0.8, 0.7, 0.72, 0.71, 0.75, 0.69, 0.7, 0.71, 0.72, 0.73]
_c2 = [1.0, 0.9, 0.8, 0.7, 0.6]
_c3 = [0.5, 0.6, 0.7, 0.8]
check_function("T10 early_stop = Keras EarlyStopping", early_stop,
               [((_c1, 3), np.array(_keras_es(_c1, 3))), ((_c1, 2), np.array(_keras_es(_c1, 2))),
                ((_c2, 2), np.array(_keras_es(_c2, 2))), ((_c3, 3), np.array(_keras_es(_c3, 3)))])"""),
    (r"""**Task 11 (interpretation).** Answer with `True` / `False`:
- `he_for_relu`: is He initialisation ($2/n_{in}$) the right scale for ReLU layers because ReLU zeroes half of a symmetric input?
- `l2_equals_wd_in_adam`: is an L2 penalty inside Adam the same as decoupled weight decay?
- `dropout_at_inference`: should dropout stay active when predicting the bin of a production die?
- `val_rising_means_overfit`: training loss falling while validation loss rises for many epochs: is that over-fitting?
- `bn_tiny_batch_ok`: does batch normalisation work well with a batch size of 2?""",
     "he_for_relu = None  # YOUR CODE HERE\nl2_equals_wd_in_adam = None\ndropout_at_inference = None\nval_rising_means_overfit = None\nbn_tiny_batch_ok = None",
     "he_for_relu = True\nl2_equals_wd_in_adam = False\ndropout_at_inference = False\nval_rising_means_overfit = True\nbn_tiny_batch_ok = False",
     r"""check("T11 he_for_relu", he_for_relu, True)
check("T11 l2_equals_wd_in_adam", l2_equals_wd_in_adam, False)
check("T11 dropout_at_inference", dropout_at_inference, False)
check("T11 val_rising_means_overfit", val_rising_means_overfit, True)
check("T11 bn_tiny_batch_ok", bn_tiny_batch_ok, False)"""),
]
def build(kind: str):
    head = (f"# m32 Training techniques: {kind}\n\n"
            "You implement the update rules of the optimisers, a learning-rate schedule, L2, dropout, batch "
            "normalisation and early stopping in NumPy. The checks run the Keras implementation on the same inputs "
            "and compare. Test problem: the quadratic bowl `J = 0.5 w'Aw` defined in the setup cell. "
            "Write your code in the cells marked `# YOUR CODE HERE`, then run the check cell below it. Run the tasks in order.")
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
