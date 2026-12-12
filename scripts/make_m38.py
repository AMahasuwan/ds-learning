"""Generate the m38 diffusion-basics notebooks (lesson, assignment, solution) and the page assets with nbformat.
Run: ~/miniforge3/envs/ds_learning/bin/python scripts/make_m38.py
Idempotent: overwrites the three notebooks in modules/b5_deep_learning/m38_diffusion_basics/ and assets/m38_assets.npz.
The asset build trains the same Keras noise predictor as the lesson (shared code strings), on the GPU.
Follows the full 8-part model template (course/module_template.md), same structure as make_m26.py.
"""
import os
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
NV = Path(sys.prefix) / "lib" / "python3.12" / "site-packages" / "nvidia"
if NV.is_dir() and "nvidia" not in os.environ.get("LD_LIBRARY_PATH", "") and "--no-assets" not in sys.argv:
    # TensorFlow finds the GPU only if the pip CUDA libraries are on the loader path: re-exec once with it set.
    libs = ":".join(str(p) for p in sorted(NV.glob("*/lib")))
    os.environ["LD_LIBRARY_PATH"] = libs + (":" + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else "")
    os.execv(sys.executable, [sys.executable, *sys.argv])
import nbformat  # noqa: E402
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook  # noqa: E402
OUT = REPO / "modules" / "b5_deep_learning" / "m38_diffusion_basics"
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}
def md(text: str):
    return new_markdown_cell(text.strip("\n"))
def code(text: str):
    return new_code_cell(text.strip("\n"))
GPU_HEAD = r"""
import os
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf
GPUS = tf.config.list_physical_devices("GPU")
print("GPUs visible to TensorFlow:", GPUS)
"""
SETUP_LESSON = GPU_HEAD + r"""
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score
from dslearn.data_m37_m38 import (OFFSET_MIX, mixture_pdf, mixture_cdf, offset_two_lines, device_params, standardise,
                                  unstandardise, wafer_pattern_map)
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m38_diffusion_basics")
use_style()
np.set_printoptions(precision=5, suppress=True)
pd.set_option("display.precision", 4)
"""
# ---------------------------------------------------------------- shared code strings (lesson cells + asset build)
DIFF_CORE = r"""
def linear_betas(T, b1=1e-4, bT=0.02):
    # Ho et al. (2020) used 1e-4 .. 0.02 for T = 1000; scale by 1000 / T so other T give a similar total noise.
    s = 1000 / T
    return np.clip(np.linspace(b1 * s, bT * s, T), 1e-8, 0.999)
def cosine_betas(T, s=0.008):
    # Nichol & Dhariwal (2021): alpha_bar(t) = cos^2(((t/T + s)/(1 + s)) pi/2) / same at t = 0
    f = lambda t: np.cos((t / T + s) / (1 + s) * np.pi / 2) ** 2
    abar = f(np.arange(T + 1)) / f(0)
    return np.clip(1 - abar[1:] / abar[:-1], 1e-8, 0.999)
def schedule(betas):
    alphas = 1 - betas
    abar = np.cumprod(alphas)
    abar_prev = np.r_[1.0, abar[:-1]]
    beta_tilde = betas * (1 - abar_prev) / (1 - abar)          # variance of q(x_{t-1} | x_t, x_0)
    return {"beta": betas, "alpha": alphas, "abar": abar, "abar_prev": abar_prev, "beta_tilde": beta_tilde, "T": len(betas)}
def q_sample(x0, t, eps, S):
    # closed form q(x_t | x_0) = N(sqrt(abar_t) x_0, (1 - abar_t) I); t is a 0-based index (t = 0 is the first noisy step)
    ab = S["abar"][t]
    ab = ab.reshape(ab.shape + (1,) * (np.ndim(x0) - np.ndim(ab))) if np.ndim(ab) else ab
    return np.sqrt(ab) * x0 + np.sqrt(1 - ab) * eps
def posterior_mean_coefs(t, S):
    # mu_tilde(x_t, x_0) = c0 * x_0 + ct * x_t
    c0 = np.sqrt(S["abar_prev"][t]) * S["beta"][t] / (1 - S["abar"][t])
    ct = np.sqrt(S["alpha"][t]) * (1 - S["abar_prev"][t]) / (1 - S["abar"][t])
    return c0, ct
def ddpm_step(x_t, t, eps_hat, z, S, var="beta"):
    # one reverse step x_t -> x_{t-1}: mean from the predicted noise, plus sigma_t z (no noise at the last step)
    mean = (x_t - S["beta"][t] / np.sqrt(1 - S["abar"][t]) * eps_hat) / np.sqrt(S["alpha"][t])
    if t == 0:
        return mean
    sigma = np.sqrt(S["beta"][t] if var == "beta" else S["beta_tilde"][t])
    return mean + sigma * z
def ddpm_sample(eps_fn, shape, S, seed=0, var="beta", keep=()):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=shape)
    kept = {S["T"]: x.copy()}
    for t in range(S["T"] - 1, -1, -1):
        x = ddpm_step(x, t, eps_fn(x, t), rng.normal(size=shape), S, var)
        if t in keep:
            kept[t] = x.copy()
    return x, kept
def mixture_eps_star(x, t, S, w=OFFSET_MIX["w"], mu=OFFSET_MIX["mu"], sd=OFFSET_MIX["sd"]):
    # exact optimal noise prediction for a 1-D Gaussian-mixture data distribution:
    # q_t(x) = sum_k w_k N(x; sqrt(abar) mu_k, abar sd_k^2 + 1 - abar),  eps* = -sqrt(1 - abar) d/dx log q_t(x)
    ab = S["abar"][t]
    m = np.sqrt(ab) * np.asarray(mu)
    v = ab * np.asarray(sd) ** 2 + 1 - ab
    xx = np.asarray(x)[..., None]
    logr = np.log(w) - 0.5 * np.log(v) - 0.5 * (xx - m) ** 2 / v
    r = np.exp(logr - logr.max(-1, keepdims=True))
    r /= r.sum(-1, keepdims=True)
    score = (r * (-(xx - m) / v)).sum(-1)
    return -np.sqrt(1 - ab) * score
"""
NP_NET = r"""
N_FREQ = 4
def time_embed(t, T):
    # sinusoidal embedding of the step: [sin(pi f t/T), cos(pi f t/T)] for f = 1, 2, 4, 8
    f = np.pi * 2.0 ** np.arange(N_FREQ)
    tt = np.asarray(t, dtype=float).reshape(-1, 1) / T
    return np.concatenate([np.sin(tt * f), np.cos(tt * f)], 1)
class EpsMLP:
    # eps_theta(x_t, t): input [x_t, embed(t)] -> ReLU hidden layers -> noise estimate of the same size as x_t
    def __init__(self, sizes, rng=None, weights=None):
        if weights is not None:
            self.W, self.b = [np.asarray(w, float) for w in weights[0::2]], [np.asarray(b, float) for b in weights[1::2]]
        else:
            self.W = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
            self.b = [np.zeros(b) for b in sizes[1:]]
    def forward(self, h):
        self.pre = [h]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            a = h @ W + b
            self.pre.append(a)
            h = np.maximum(a, 0) if i < len(self.W) - 1 else a
        return h
    def backward(self, g):
        n = len(self.W)
        gW, gb = [None] * n, [None] * n
        for i in range(n - 1, -1, -1):
            h_prev = self.pre[0] if i == 0 else np.maximum(self.pre[i], 0)
            gW[i], gb[i] = h_prev.T @ g, g.sum(0)
            g = g @ self.W[i].T
            if i > 0:
                g = g * (self.pre[i] > 0)
        return gW, gb
def simple_loss_and_grads(net, x0, t, eps, S):
    # L_simple = mean over batch and dims of (eps - eps_theta(x_t, t))^2
    xt = q_sample(x0, t, eps, S)
    out = net.forward(np.c_[xt, time_embed(t, S["T"])])
    r = out - eps
    loss = np.mean(r ** 2)
    gW, gb = net.backward(2 * r / r.size)
    return loss, gW, gb
"""
KERAS_DIFF = r"""
cols = ["vth_mv", "log10_ioff"]
X_tr = device_params(4000, seed=0)[cols].to_numpy()
X_va = device_params(4000, seed=1)[cols].to_numpy()
X_te = device_params(4000, seed=2)[cols].to_numpy()
Z_tr, mu_s, sd_s = standardise(X_tr)
T = 200
S = schedule(linear_betas(T))
tf.keras.utils.set_random_seed(0)
KL = tf.keras.layers
x_in, t_in = KL.Input((2,), name="x_t"), KL.Input((2 * N_FREQ,), name="t_embed")
h = KL.Concatenate()([x_in, t_in])
for _ in range(3):
    h = KL.Dense(128, activation="relu")(h)
eps_model = tf.keras.Model([x_in, t_in], KL.Dense(2)(h), name="eps_theta")
opt = tf.keras.optimizers.Adam(learning_rate=1e-3)
opt.build(eps_model.trainable_variables)
BATCH, N_TR = 256, len(Z_tr)
Z_tf = tf.constant(Z_tr, tf.float32)
abar_tf = tf.constant(S["abar"], tf.float32)
freq_tf = tf.constant(np.pi * 2.0 ** np.arange(N_FREQ), tf.float32)
def time_embed_tf(t):
    tt = tf.cast(t, tf.float32)[:, None] / T
    return tf.concat([tf.sin(tt * freq_tf), tf.cos(tt * freq_tf)], 1)
@tf.function
def diff_chunk(k):
    loss = tf.constant(0.0)
    for _ in tf.range(k):
        x0 = tf.gather(Z_tf, tf.random.uniform((BATCH,), 0, N_TR, dtype=tf.int32))
        t = tf.random.uniform((BATCH,), 0, T, dtype=tf.int32)       # a random step per die
        eps = tf.random.normal(tf.shape(x0))
        ab = tf.gather(abar_tf, t)[:, None]
        xt = tf.sqrt(ab) * x0 + tf.sqrt(1 - ab) * eps              # closed-form forward process
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean((eps - eps_model([xt, time_embed_tf(t)], training=True)) ** 2)
        opt.apply_gradients(zip(tape.gradient(loss, eps_model.trainable_variables), eps_model.trainable_variables))
    return loss
t0 = time.time()
loss_hist = []
for chunk in range(24):
    loss_hist.append(float(diff_chunk(tf.constant(250))))
train_seconds = time.time() - t0
print(f"trained {int(opt.iterations)} steps in {train_seconds:.1f} s on device {eps_model.weights[0].value.device}")
net_np = EpsMLP(None, weights=eps_model.get_weights())        # the same weights in the NumPy MLP
eps_np = lambda x, t: net_np.forward(np.c_[x, time_embed(np.full(len(x), t), T)])
t0 = time.time()
Z_gen, traj = ddpm_sample(eps_np, (4000, 2), S, seed=3, keep=(150, 100, 50, 20, 5, 0))
X_gen = unstandardise(Z_gen, mu_s, sd_s)
sample_seconds = time.time() - t0
print(f"sampled 4000 dies x {T} reverse steps in {sample_seconds:.1f} s (NumPy sampler, Keras weights)")
"""
LESSON = []
# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m38 Diffusion models: the basics (DDPM)
**Goal.** Learn to *generate* realistic device-parameter populations by reversing a noising process. You will derive the forward process $q(x_t\mid x_0)$ in closed form, compare noise schedules, derive the reverse posterior and the **simplified loss** (predict the noise), write the DDPM reverse sampling step, and check every formula numerically in NumPy, including a sampler driven by the *exact* noise predictor of a known mixture. Then you train a tiny noise predictor in Keras on 2-D WS parameters and judge the samples with KS, quantiles, correlation and a classifier two-sample test.

**Order:** lesson -> page `app/pages/38_diffusion_basics.py` -> assignment -> solution. Before this: m37 (GANs and how to evaluate generated samples), m36 (VAE, ELBO), m03 (Gaussians).

**Sources.** Goodfellow, Bengio & Courville, *Deep Learning*: diffusion inversion, gradually destroying structure with a diffusion process and training a model to undo **one step** at a time (Deep Learning › DeepGenerativeModels › OtherGenerationSchemes › p.732); denoising autoencoders estimate the score $\nabla_x\log p(x)$ (Deep Learning › Autoencoders › DenoisingAutoencoders › p.530); a Markov chain that samples with a trained denoiser (Deep Learning › DeepGenerativeModels › DrawingSamplesfromAutoencoders › p.727). Papers: Sohl-Dickstein et al. 2015, Ho, Jain & Abbeel 2020 (DDPM), Nichol & Dhariwal 2021 (cosine schedule), Song et al. 2021 (score SDEs).
"""),
code(SETUP_LESSON)]
# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks (intuition)
Take a real die's parameters and add a little Gaussian noise, again and again, for $T$ steps. After enough steps every die is pure $N(0, I)$ noise: the structure is destroyed. That **forward process** needs no learning. A network then learns to undo **one small step** at a time: given a noisy die $x_t$ and the step $t$, predict the noise that was added. To generate, start from pure noise and apply the learned "denoise one step" $T$ times.

**Analogy.** A drop of ink in water spreads until the glass is uniformly grey (forward). Filming that and playing it backwards, frame by frame, recreates the drop. Each backward frame is easy to predict from the previous one, even though going from grey water to a drop in one jump is impossible. Or in test terms: you know exactly how much tester noise you add each step, so you can learn to remove it step by step.

**Why this works better than one big jump** (p.732): a denoiser trained at a small noise level only sees points near the data; at a huge noise level its job is impossibly multi-modal. Diffusion trains a whole family of easy one-step denoisers, one per noise level.
"""),
code(DIFF_CORE),
code(r"""
S1 = schedule(linear_betas(200))
x0 = offset_two_lines(20000, seed=1)
rng = np.random.default_rng(0)
fig, axes = plt.subplots(1, 5, figsize=(15, 2.8), sharey=True)
for ax, t in zip(axes, [0, 20, 50, 100, 199]):
    xt = q_sample(x0, t, rng.normal(size=x0.shape), S1)
    ax.hist(xt, bins=80, range=(-4, 4), density=True, alpha=0.6)
    ax.set_title(f"t = {t + 1}, abar = {S1['abar'][t]:.3f}")
    ax.set_xlabel("x_t")
axes[0].set_ylabel("density")
plt.tight_layout()
plt.show()
""")]
# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math (derived step by step)
### 2.1 The forward process and its closed form
Choose a **noise schedule** $\beta_1, \dots, \beta_T \in (0, 1)$ and define one noising step
$$q(x_t\mid x_{t-1}) = N\big(\sqrt{1-\beta_t}\,x_{t-1},\ \beta_t I\big),\qquad\text{i.e.}\quad x_t = \sqrt{\alpha_t}\,x_{t-1} + \sqrt{\beta_t}\,\varepsilon_t,\quad \alpha_t = 1-\beta_t .$$
The $\sqrt{1-\beta_t}$ shrink keeps the variance bounded: if $\mathrm{Var}(x_{t-1}) = 1$ then $\mathrm{Var}(x_t) = \alpha_t + \beta_t = 1$.
Unroll two steps: $x_t = \sqrt{\alpha_t\alpha_{t-1}}\,x_{t-2} + \sqrt{\alpha_t\beta_{t-1}}\,\varepsilon_{t-1} + \sqrt{\beta_t}\,\varepsilon_t$. The two noise terms are independent Gaussians, so their sum is Gaussian with variance $\alpha_t(1-\alpha_{t-1}) + 1 - \alpha_t = 1 - \alpha_t\alpha_{t-1}$. By induction, with $\bar\alpha_t = \prod_{s=1}^t \alpha_s$:
$$\boxed{q(x_t\mid x_0) = N\big(\sqrt{\bar\alpha_t}\,x_0,\ (1-\bar\alpha_t) I\big)}\qquad\Longleftrightarrow\qquad x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\varepsilon,\ \ \varepsilon\sim N(0,I).$$
So any noise level can be sampled **in one shot** during training. The signal-to-noise ratio is $\mathrm{SNR}(t) = \bar\alpha_t/(1-\bar\alpha_t)$, falling from very large to almost 0; we need $\bar\alpha_T \approx 0$ so that $x_T \approx N(0, I)$, the distribution we will start sampling from.
### 2.2 Noise schedules
- **Linear** (Ho et al.): $\beta_t$ from $10^{-4}$ to $0.02$ over $T=1000$ steps (we scale both ends by $1000/T$ for smaller $T$).
- **Cosine** (Nichol & Dhariwal): $\bar\alpha_t = f(t)/f(0)$, $f(t) = \cos^2\!\big(\frac{t/T + s}{1+s}\frac{\pi}{2}\big)$, $s = 0.008$: destroys information more evenly; the linear schedule wastes many late steps on almost pure noise.
### 2.3 The reverse posterior when $x_0$ is known
By Bayes, $q(x_{t-1}\mid x_t, x_0) \propto q(x_t\mid x_{t-1})\,q(x_{t-1}\mid x_0)$, a product of two Gaussians in $x_{t-1}$. Collect the quadratic and linear terms of the exponent:
$$-\tfrac12\Big[\Big(\frac{\alpha_t}{\beta_t} + \frac{1}{1-\bar\alpha_{t-1}}\Big)x_{t-1}^2 - 2\Big(\frac{\sqrt{\alpha_t}}{\beta_t}x_t + \frac{\sqrt{\bar\alpha_{t-1}}}{1-\bar\alpha_{t-1}}x_0\Big)x_{t-1}\Big].$$
The precision is $\frac{\alpha_t(1-\bar\alpha_{t-1}) + \beta_t}{\beta_t(1-\bar\alpha_{t-1})} = \frac{1-\bar\alpha_t}{\beta_t(1-\bar\alpha_{t-1})}$, hence
$$q(x_{t-1}\mid x_t,x_0) = N(\tilde\mu_t, \tilde\beta_t I),\qquad \tilde\beta_t = \frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t,\qquad \tilde\mu_t = \frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1-\bar\alpha_t}x_0 + \frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}x_t .$$
### 2.4 Predict the noise instead of $x_0$
From 2.1, $x_0 = (x_t - \sqrt{1-\bar\alpha_t}\,\varepsilon)/\sqrt{\bar\alpha_t}$. Substitute into $\tilde\mu_t$ and simplify (use $\bar\alpha_t = \alpha_t\bar\alpha_{t-1}$):
$$\tilde\mu_t = \frac{1}{\sqrt{\alpha_t}}\Big(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\varepsilon\Big).$$
The only unknown at sampling time is $\varepsilon$. So the model is a **noise predictor** $\varepsilon_\theta(x_t, t)$ and the reverse step uses $\mu_\theta = \frac{1}{\sqrt{\alpha_t}}\big(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\varepsilon_\theta(x_t,t)\big)$.
### 2.5 The training objective and the simplified loss
The model $p_\theta(x_{0:T}) = p(x_T)\prod_t p_\theta(x_{t-1}\mid x_t)$ is trained by maximising the ELBO (as for the VAE, m36). It splits into one KL term per step, $\mathrm{KL}\big(q(x_{t-1}\mid x_t,x_0)\,\|\,p_\theta(x_{t-1}\mid x_t)\big)$. Both are Gaussians with the same fixed variance $\sigma_t^2$, so each KL is $\frac{1}{2\sigma_t^2}\|\tilde\mu_t - \mu_\theta\|^2$, and with 2.4
$$\|\tilde\mu_t - \mu_\theta\|^2 = \frac{\beta_t^2}{\alpha_t(1-\bar\alpha_t)}\,\|\varepsilon - \varepsilon_\theta(x_t,t)\|^2 .$$
Ho et al. drop the weight in front and sample $t$ uniformly: the **simplified loss**
$$\boxed{L_{simple}(\theta) = \mathbb{E}_{t\sim U\{1..T\},\ x_0,\ \varepsilon\sim N(0,I)}\Big[\big\|\varepsilon - \varepsilon_\theta\big(\sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\varepsilon,\ t\big)\big\|^2\Big]}$$
It is plain mean-squared regression: noise a real die to a random level, ask the net for the noise.
### 2.6 The link to the score (why this is a denoising autoencoder)
The optimal regression answer is $\varepsilon^*(x_t,t) = \mathbb{E}[\varepsilon\mid x_t] = -\sqrt{1-\bar\alpha_t}\,\nabla_{x_t}\log q_t(x_t)$ (Tweedie's formula), with $q_t$ the marginal of $x_t$. The noise predictor is a scaled **score**: it points from a noisy point back toward high data density, exactly what a denoising autoencoder learns (p.530). For a Gaussian-mixture data distribution $q_t$ is again a mixture with means $\sqrt{\bar\alpha_t}\mu_k$ and variances $\bar\alpha_t\sigma_k^2 + 1-\bar\alpha_t$, so $\varepsilon^*$ is known exactly: we use it to test the sampler in Part 3.
### 2.7 The DDPM sampler
Start $x_T \sim N(0, I)$; for $t = T, \dots, 1$:
$$x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\Big(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\varepsilon_\theta(x_t, t)\Big) + \sigma_t z,\qquad z\sim N(0,I),\quad \sigma_t^2 \in\{\beta_t,\ \tilde\beta_t\},$$
and no noise at the last step. $\sigma_t^2 = \beta_t$ and $\tilde\beta_t$ are the two extreme valid choices (Ho et al. found both work). Cost: $T$ network evaluations per sample, the price for stable training (faster samplers such as DDIM skip steps).
""")]
# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy only) and check every formula
`DIFF_CORE` above already holds the schedules, `q_sample`, the posterior coefficients, one DDPM step, the sampler and the exact $\varepsilon^*$ of a mixture.
### 3.1 Closed form vs iterating the one-step process
"""),
code(r"""
S1 = schedule(linear_betas(200))
rng = np.random.default_rng(1)
x0 = offset_two_lines(200000, seed=2)
x_iter = x0.copy()
for t in range(60):                                   # 60 one-step updates x_t = sqrt(alpha) x_{t-1} + sqrt(beta) eps
    x_iter = np.sqrt(S1["alpha"][t]) * x_iter + np.sqrt(S1["beta"][t]) * rng.normal(size=x0.shape)
x_closed = q_sample(x0, 59, rng.normal(size=x0.shape), S1)
print(f"abar_60 = {S1['abar'][59]:.4f}")
print(f"mean  iterated {x_iter.mean():+.4f}   closed form {x_closed.mean():+.4f}   theory {np.sqrt(S1['abar'][59]) * x0.mean():+.4f}")
print(f"var   iterated {x_iter.var():.4f}   closed form {x_closed.var():.4f}   theory {S1['abar'][59] * x0.var() + 1 - S1['abar'][59]:.4f}")
ks = stats.ks_2samp(x_iter, x_closed)
print(f"KS iterated vs closed form: {ks.statistic:.4f} (p = {ks.pvalue:.2f})")
check("iterated variance = closed form", x_iter.var(), S1["abar"][59] * x0.var() + 1 - S1["abar"][59], tol=0.01)
check("iterated and closed-form samples have the same distribution (KS p > 0.01)", ks.pvalue > 0.01, True)
for name, S_ in [("linear", schedule(linear_betas(200))), ("cosine", schedule(cosine_betas(200)))]:
    print(f"{name:6s}: abar_T = {S_['abar'][-1]:.2e},  steps with SNR > 1: {(S_['abar'] / (1 - S_['abar']) > 1).sum()} of 200")
check("linear schedule ends near pure noise", S1["abar"][-1] < 1e-3, True)
""")]
LESSON += [md(r"""
### 3.2 The reverse posterior $q(x_{t-1}\mid x_t, x_0)$ checked on a grid
Multiply the two Gaussians on a fine grid, normalise, and compare the numerical mean and variance with $\tilde\mu_t$ and $\tilde\beta_t$; also check the $\varepsilon$ form of 2.4.
"""),
code(r"""
t, x0v, xtv = 80, 1.4, 0.3
grid = np.linspace(-6, 6, 400001)
dg = grid[1] - grid[0]
log_post = (stats.norm.logpdf(xtv, np.sqrt(S1["alpha"][t]) * grid, np.sqrt(S1["beta"][t]))
            + stats.norm.logpdf(grid, np.sqrt(S1["abar_prev"][t]) * x0v, np.sqrt(1 - S1["abar_prev"][t])))
w = np.exp(log_post - log_post.max())
w /= w.sum() * dg
m_num = (grid * w).sum() * dg
v_num = ((grid - m_num) ** 2 * w).sum() * dg
c0, ct = posterior_mean_coefs(t, S1)
eps_true = (xtv - np.sqrt(S1["abar"][t]) * x0v) / np.sqrt(1 - S1["abar"][t])
mu_eps = (xtv - S1["beta"][t] / np.sqrt(1 - S1["abar"][t]) * eps_true) / np.sqrt(S1["alpha"][t])
print(f"mean: grid {m_num:.8f}  formula {c0 * x0v + ct * xtv:.8f}  eps-form {mu_eps:.8f}")
print(f"var : grid {v_num:.8f}  beta_tilde {S1['beta_tilde'][t]:.8f}")
check("posterior mean = mu_tilde", m_num, c0 * x0v + ct * xtv, tol=1e-6)
check("posterior variance = beta_tilde", v_num, S1["beta_tilde"][t], tol=1e-6)
check("eps form of mu_tilde", mu_eps, c0 * x0v + ct * xtv, tol=1e-12)
""")]
LESSON += [md(r"""
### 3.3 The sampler with the *exact* noise predictor reproduces the data
For the two-fab-line offsets the data density is a known mixture, so $\varepsilon^*(x_t, t)$ is exact (2.6). If our sampler is right, running it with $\varepsilon^*$ must give the real distribution. We check with the one-sample KS test against the exact CDF, for both variance choices, and show that too few steps (a coarse discretisation) degrades it.
"""),
code(r"""
rows = []
for T_, sched in [(200, "linear"), (200, "cosine"), (50, "cosine"), (10, "cosine")]:
    S_ = schedule(linear_betas(T_) if sched == "linear" else cosine_betas(T_))
    for var in ["beta", "beta_tilde"]:
        xs, _ = ddpm_sample(lambda x, t: mixture_eps_star(x, t, S_), (20000,), S_, seed=4, var=var)
        k = stats.kstest(xs, mixture_cdf)
        rows.append({"T": T_, "schedule": sched, "sigma^2": var, "KS": k.statistic, "p": k.pvalue,
                     "share line B": (xs > 0.2).mean()})
tab = pd.DataFrame(rows)
display(tab)
print("KS 5 % critical value for n = 20000:", round(1.36 / np.sqrt(20000), 4))
check("exact-eps DDPM sampler (T=200, linear, sigma^2=beta) matches the data (KS < 0.015)", tab.loc[0, "KS"] < 0.015, True)
check("very few steps (T=10) is worse than T=200", tab.query("T == 10")["KS"].min() > tab.query("T == 200")["KS"].min(), True)
""")]
LESSON += [md(r"""
### 3.4 A NumPy noise-predictor MLP: simplified-loss gradients vs finite differences and TensorFlow
"""),
code(NP_NET),
code(r"""
rng = np.random.default_rng(5)
netc = EpsMLP([2 + 2 * N_FREQ, 32, 32, 2], rng)
x0c = rng.normal(size=(64, 2))
tc = rng.integers(0, 200, 64)
epsc = rng.normal(size=(64, 2))
loss_np, gW, gb = simple_loss_and_grads(netc, x0c, tc, epsc, S1)
fd = []
for (i, j, k) in [(0, 0, 0), (0, 5, 7), (1, 3, 2), (2, 10, 1)]:
    old = netc.W[i][j, k]
    netc.W[i][j, k] = old + 1e-6
    lp = simple_loss_and_grads(netc, x0c, tc, epsc, S1)[0]
    netc.W[i][j, k] = old - 1e-6
    lm = simple_loss_and_grads(netc, x0c, tc, epsc, S1)[0]
    netc.W[i][j, k] = old
    fd.append(abs((lp - lm) / 2e-6 - gW[i][j, k]))
print(f"max |finite difference - backprop| = {max(fd):.2e}")
check("finite-difference gradient check", max(fd) < 1e-7, True)
km = tf.keras.Sequential([tf.keras.layers.Input((2 + 2 * N_FREQ,), dtype="float64")] +
                         [tf.keras.layers.Dense(32, activation="relu", dtype="float64") for _ in range(2)] +
                         [tf.keras.layers.Dense(2, dtype="float64")])
km.set_weights([w for pair in zip(netc.W, netc.b) for w in pair])
inp = tf.constant(np.c_[q_sample(x0c, tc, epsc, S1), time_embed(tc, 200)])
with tf.GradientTape() as tape:
    loss_tf = tf.reduce_mean((tf.constant(epsc) - km(inp)) ** 2)
g_tf = tape.gradient(loss_tf, km.trainable_variables)
dmax = max(float(np.abs(a - b.numpy()).max()) for a, b in zip([w for pair in zip(gW, gb) for w in pair], g_tf))
print(f"loss numpy {loss_np:.12f}  tf {float(loss_tf):.12f}   max |grad numpy - grad tf| = {dmax:.2e}")
check("simplified loss numpy = TF", loss_np, float(loss_tf), tol=1e-7)
check("simplified-loss gradients numpy = TF", dmax < 1e-7, True)
""")]
# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. Statistics behind it
- **What is learned:** a family of conditional expectations $\varepsilon^*(x_t,t) = \mathbb{E}[\varepsilon\mid x_t]$, i.e. the score of every noised marginal $q_t$. The data density is never written down, but the ELBO gives a likelihood bound (unlike a GAN).
- **Loss per step is not comparable:** at small $t$ the added noise is tiny compared with the spread of the dies, so telling which part of $x_t$ is noise is hard (high loss); at large $t$ $x_t$ is almost pure noise, so $\varepsilon \approx x_t$ and the loss is low. Look at the loss per $t$ bucket, not only the average.
- **Mode coverage:** the reverse chain starts from noise that covers the whole space and each step is a small Gaussian move, so modes are not dropped the way a GAN drops them; training is plain regression, so it is stable. The price is $T$ network calls per sample.
- **Discretisation error:** fewer, larger steps make the Gaussian reverse step a poorer approximation (3.3, $T = 10$).
- **Evaluation:** exactly the m37 toolkit: KS, quantiles (tails!), correlation, Wasserstein, classifier two-sample test, memorisation check, all against the real-vs-real noise floor.
"""),
code(r"""
def eval_report(Xg, Xref, Xtrain=None, names=("vth_mv", "log10_ioff")):
    out = {}
    for j, nm in enumerate(names):
        out[f"KS {nm}"] = stats.ks_2samp(Xg[:, j], Xref[:, j]).statistic
        for q in (0.001, 0.01, 0.99, 0.999):
            out[f"q{q:g} err/sd {nm}"] = (np.quantile(Xg[:, j], q) - np.quantile(Xref[:, j], q)) / Xref[:, j].std()
    out["pearson gen"], out["pearson real"] = np.corrcoef(Xg.T)[0, 1], np.corrcoef(Xref.T)[0, 1]
    y = np.r_[np.zeros(len(Xref)), np.ones(len(Xg))]
    out["C2ST AUC"] = cross_val_score(HistGradientBoostingClassifier(max_iter=100, random_state=0),
                                      np.r_[Xref, Xg], y, cv=3, scoring="roc_auc").mean()
    if Xtrain is not None:
        sc = Xtrain.std(0)
        nn = lambda A: np.sqrt((((A[:500, None, :] - Xtrain[None, :, :]) / sc) ** 2).sum(-1)).min(1).mean()
        out["NN dist ratio fake/real"] = nn(Xg) / nn(Xref)
    return pd.Series(out)
""")]
# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data: what a diffusion model needs
- **Standardise** every parameter with training statistics. The forward process ends at $N(0, I)$, so the data must live on the same scale (mean 0, sd 1); otherwise $x_T$ is not close to $N(0,I)$ and the first reverse steps are wrong. Log-transform currents first.
- **Continuous columns.** Discrete bins need a discrete diffusion variant or an embedding.
- **One population** per model, or pass a condition (lot, product, temperature) as an extra input next to the time embedding.
- **The step $t$ is an input:** a sinusoidal embedding $[\sin(\pi f t/T), \cos(\pi f t/T)]$ lets one network serve all noise levels.
- **Size:** thousands of rows for a few parameters; the tails still need many real dies to learn and to check.
- **Clean first** (glitches, open/short codes, retests) and keep validation / test sets apart, as in m37.
- **Images (wafer maps):** the same maths applies per pixel; a binary fail map is mapped to $\{-1, +1\}$ and the net becomes a small U-Net (convolutions, m33).
""")]
# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library version: a tiny DDPM in Keras on WS device parameters
Same data as m37: `vth_mv` and `log10_ioff`, train / validation / test from seeds 0 / 1 / 2.

| parameter | value | plain words | recommended and why |
|---|---|---|---|
| `T` | 200 | number of noise steps | 100-1000; more steps = smaller, more accurate reverse steps but slower sampling |
| schedule | linear $10^{-4}..0.02$ scaled by $1000/T$ | how fast noise is added | linear is the classic; cosine for small $T$ or images |
| network | `[x_t, embed(t)]` -> 3 x Dense(128, ReLU) -> Dense(2) | the noise predictor | an MLP is enough for tabular data; U-Net for images |
| `N_FREQ` | 4 (8 embedding numbers) | resolution of the time input | 4-16 |
| loss | mean $(\varepsilon - \varepsilon_\theta)^2$ | simplified loss | as derived in 2.5 |
| `learning_rate` | 1e-3, Adam | step size | 1e-4 to 1e-3; plain regression is stable |
| `BATCH` | 256 | dies per step, each with its own random $t$ | 128-1024 |
| steps | 6000 (24 chunks of 250 inside `tf.function`) | training length | until the loss per $t$ stops falling |
| $\sigma_t^2$ | $\beta_t$ | sampler noise | $\beta_t$ or $\tilde\beta_t$, both valid |

Sampling uses the NumPy sampler of Part 3 with the Keras weights copied into the NumPy MLP (no Python overhead per step); the next cell checks it is the same function as the Keras model.
"""),
code(KERAS_DIFF),
code(r"""
# The GPU runs float32 matmuls in TF32 (10-bit mantissa, ~1e-3 relative error) by default: fast for training, but
# for an exactness check switch it off, compare, and switch it back on.
tf.config.experimental.enable_tensor_float_32_execution(False)
# 1) the NumPy forward with the Keras weights equals the Keras model
xt_chk = np.random.default_rng(6).normal(size=(500, 2))
t_chk = np.random.default_rng(7).integers(0, T, 500)
out_tf = eps_model([tf.constant(xt_chk, tf.float32), time_embed_tf(tf.constant(t_chk))]).numpy()
out_np = net_np.forward(np.c_[xt_chk, time_embed(t_chk, T)])
print(f"max |eps numpy - eps keras| = {np.abs(out_tf - out_np).max():.2e} (Keras runs in float32)")
check("NumPy forward = Keras forward (float32 tol)", np.abs(out_tf - out_np).max() < 1e-4, True)
# 2) the same reverse chain run entirely in TensorFlow from the same noise gives the same samples
rng_c = np.random.default_rng(8)
x_np = x_tf = rng_c.normal(size=(300, 2))
zs = rng_c.normal(size=(T, 300, 2))
x_tf = tf.constant(x_tf, tf.float32)
for t in range(T - 1, -1, -1):
    x_np = ddpm_step(x_np, t, eps_np(x_np, t), zs[t], S)
    e = eps_model([x_tf, time_embed_tf(tf.fill([300], t))])
    x_tf = (x_tf - S["beta"][t] / np.sqrt(1 - S["abar"][t]) * e) / np.sqrt(S["alpha"][t]) + (np.sqrt(S["beta"][t]) * zs[t] if t > 0 else 0)
    x_tf = tf.cast(x_tf, tf.float32)
print(f"max |sample numpy - sample tf| after {T} steps = {np.abs(x_np - x_tf.numpy()).max():.2e}")
check("NumPy sampler = TF sampler on the same noise", np.abs(x_np - x_tf.numpy()).max() < 1e-2, True)
check("model trained on the GPU", ("GPU" in eps_model.weights[0].value.device) == bool(GPUS), True)
tf.config.experimental.enable_tensor_float_32_execution(True)
"""),
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
axes[0].plot(np.arange(1, len(loss_hist) + 1) * 250, loss_hist, marker="o")
axes[0].set_xlabel("training step")
axes[0].set_ylabel("batch L_simple")
# loss per t bucket on validation dies
Zva = standardise(X_va, mu_s, sd_s)[0]
rng_v = np.random.default_rng(9)
buckets = [(0, 10), (10, 50), (50, 100), (100, 150), (150, 200)]
per_t = []
for lo, hi in buckets:
    tt = rng_v.integers(lo, hi, len(Zva))
    ee = rng_v.normal(size=Zva.shape)
    pred = net_np.forward(np.c_[q_sample(Zva, tt, ee, S), time_embed(tt, T)])
    per_t.append(np.mean((pred - ee) ** 2))
axes[1].bar([f"{lo}-{hi}" for lo, hi in buckets], per_t)
axes[1].set_xlabel("t bucket")
axes[1].set_ylabel("validation L_simple")
plt.tight_layout()
plt.show()
print("validation loss per t bucket:", np.round(per_t, 3))
floor = eval_report(X_va[:2000], X_te[:2000], Xtrain=X_tr)
rep = pd.concat([eval_report(X_gen[:2000], X_te[:2000], Xtrain=X_tr).rename("DDPM vs test"), floor.rename("real vs real (floor)")], axis=1)
display(rep)
fig, axes = plt.subplots(1, 4, figsize=(16, 3.6), sharex=True, sharey=True)
for ax, t in zip(axes, [T, 100, 20, 0]):
    P = unstandardise(traj[t], mu_s, sd_s)
    ax.scatter(X_te[:2000, 0], X_te[:2000, 1], s=2, alpha=0.25, label="real (test)")
    ax.scatter(P[:2000, 0], P[:2000, 1], s=2, alpha=0.35, label="reverse chain")
    ax.set_title(f"x_t at t = {t}")
    ax.set_xlim(380, 520)
    ax.set_ylim(-10.5, -6.5)
axes[0].legend()
axes[0].set_ylabel("log10 ioff")
for ax in axes:
    ax.set_xlabel("vth (mV)")
plt.tight_layout()
plt.show()
check("validation loss at small t is highest (hardest to read off the noise)", per_t[0] == max(per_t), True)
check("DDPM marginal KS below 0.1", bool(rep.loc[["KS vth_mv", "KS log10_ioff"], "DDPM vs test"].max() < 0.1), True)
check("DDPM correlation within 0.08 of real", abs(rep.loc["pearson gen", "DDPM vs test"] - rep.loc["pearson real", "DDPM vs test"]) < 0.08, True)
check("C2ST AUC below 0.6 (hard to tell apart)", rep.loc["C2ST AUC", "DDPM vs test"] < 0.6, True)
"""),
md(r"""
**Compare with Part 3 and with m37.** The Keras model is the same $L_{simple}$ regression whose gradients matched TensorFlow in 3.4, and sampling is the sampler that reproduced the exact mixture in 3.3. On the same data, read its table against the m37 GAN table: diffusion usually lands much closer to the noise floor (lower KS, correlation error and C2ST AUC) with no snapshot picking, at the cost of $T = 200$ network calls per sample.
""")]
# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes (each with a check you can run)
1. **$\bar\alpha_T$ not near 0** (too little total noise) -> the sampler starts from $N(0,I)$ but training never saw it; check `S["abar"][-1]` (< 1e-3).
2. **Data not standardised** -> the end of the forward process is not $N(0,I)$; check that training data have mean 0 and sd 1.
3. **Too few steps** -> discretisation error (3.3, $T = 10$); check KS vs $T$, or use a better sampler.
4. **Average loss hides problems** -> look at the loss per $t$ bucket (Part 6).
5. **Memorisation** with small data and a big net -> nearest-neighbour ratio (Part 6 table, `NN dist ratio`).
6. **Out-of-physics samples / tails** -> share beyond spec or physical limits, compared with real.
"""),
code(r"""
# Failure mode 1 demo: a schedule with too little noise, sampled with the exact eps*, misses the data
S_bad = schedule(np.full(50, 0.01))                # abar_T = 0.99^50 = 0.61: x_T is far from N(0, 1)
xs_bad, _ = ddpm_sample(lambda x, t: mixture_eps_star(x, t, S_bad), (20000,), S_bad, seed=4)
k_bad = stats.kstest(xs_bad, mixture_cdf).statistic
print(f"abar_T = {S_bad['abar'][-1]:.3f}: KS = {k_bad:.3f} (vs {tab.loc[0, 'KS']:.3f} with the full schedule)")
check("too little total noise breaks the sampler", k_bad > 5 * tab.loc[0, "KS"], True)
print("standardised training data: mean", Z_tr.mean(0).round(6), " sd", Z_tr.std(0).round(6))
""")]
# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to electronics / test data
**Trace: module -> data science -> electronics.**
- *Reverse diffusion sampler* -> **synthetic data / simulation** -> realistic WS parametric populations (this lesson), with better mode and correlation coverage than a GAN.
- *Noise predictor = score* -> **data augmentation for images** -> wafer-map augmentation: noise a real rare-pattern map part-way (e.g. to $t = 30$) and denoise it back, giving a new map with the same signature (SDEdit idea); needs a conv net (m33) trained on maps.
- *Conditional denoising* -> **imputation / inpainting** -> fill a missing test (e.g. a skipped parametric) from the others by fixing the known coordinates at every reverse step.
- *Denoising error* -> **anomaly scoring** -> dies whose noise is badly predicted at small $t$ are far from the learned distribution.

The forward process on a wafer map (fail = +1, pass = -1), with the same $\bar\alpha_t$:
"""),
code(r"""
wm = wafer_pattern_map("edge_ring", 24, seed=0)
on = ~np.isnan(wm)
x0w = np.where(on, 2 * np.nan_to_num(wm) - 1, 0.0)
fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
rng_w = np.random.default_rng(10)
for ax, t in zip(axes, [0, 30, 80, 199]):
    xtw = q_sample(x0w, t, rng_w.normal(size=x0w.shape), S1) if t > 0 else x0w
    ax.imshow(np.where(on, xtw, np.nan), cmap="coolwarm", vmin=-2.5, vmax=2.5)
    ax.set_title(f"t = {t}, abar = {S1['abar'][t] if t else 1.0:.2f}")
    ax.axis("off")
plt.tight_layout()
plt.show()
limit = np.quantile(X_tr[:, 1], 0.995)
print(f"tail check, log10_ioff above the training 99.5 % point: real test {100 * (X_te[:, 1] > limit).mean():.2f} %, DDPM {100 * (X_gen[:, 1] > limit).mean():.2f} %")
check("tail fraction computed", 0 <= (X_gen[:, 1] > limit).mean() <= 1, True)
"""),
md(r"""
**Honest caveats (the same as m37).** Generated dies add no information: never compute DPPM, Cpk or test limits from them; validate any augmented classifier only on real held-out data; check memorisation before sharing synthetic data; ship the evaluation table with every synthetic dataset. Diffusion is slower to sample than a GAN ($T$ network calls) but trains as plain regression and covers modes better.

**Assignment:** `assignment.ipynb` (12 graded tasks). Solution: `solution.ipynb`.
""")]
# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = GPU_HEAD + r"""
import numpy as np
import pandas as pd
from scipy import stats
from dslearn.data_m37_m38 import OFFSET_MIX, mixture_cdf, offset_two_lines
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m38_diffusion_basics")
offs = offset_two_lines(4000, seed=1)
T = 1000
betas = np.linspace(1e-4, 0.02, T)          # the classic DDPM linear schedule; index 0 = step t = 1
print(offs[:5].round(3), betas[:3])
"""
TASKS = [
    (r"""**Task 1 (schedule).** From `betas`, store `alphas`, `abar` (cumulative product) and `abar_T` = the last element.""",
     "alphas = None  # YOUR CODE HERE\nabar = None\nabar_T = None",
     "alphas = 1 - betas\nabar = np.cumprod(alphas)\nabar_T = abar[-1]",
     r"""_ab = np.cumprod(1 - np.linspace(1e-4, 0.02, 1000))
check_array("T1 abar", abar, _ab, tol=1e-12)
check("T1 abar_T", abar_T, _ab[-1], tol=1e-9)
check("T1 abar_T is close to 0 (x_T is pure noise)", abar_T < 1e-3, True)"""),
    (r"""**Task 2 (cosine schedule).** Write `cosine_abar(T, s=0.008)` returning the array $\bar\alpha_t = f(t)/f(0)$ for $t = 1..T$ with $f(t) = \cos^2\big(\frac{t/T + s}{1+s}\frac{\pi}{2}\big)$.""",
     "def cosine_abar(T, s=0.008):\n    raise NotImplementedError  # YOUR CODE HERE",
     "def cosine_abar(T, s=0.008):\n    f = lambda t: np.cos((t / T + s) / (1 + s) * np.pi / 2) ** 2\n    return f(np.arange(1, T + 1)) / f(0)",
     r"""_f = lambda t, T, s=0.008: np.cos((t / T + s) / (1 + s) * np.pi / 2) ** 2
check_function("T2 cosine_abar", cosine_abar, [((10,), _f(np.arange(1, 11), 10) / _f(0, 10)), ((200,), _f(np.arange(1, 201), 200) / _f(0, 200))], tol=1e-12)"""),
    (r"""**Task 3 (closed-form forward sample).** Write `q_sample(x0, t, eps)` = $\sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\varepsilon$ using your `abar` (0-based index `t`).""",
     "def q_sample(x0, t, eps):\n    raise NotImplementedError  # YOUR CODE HERE",
     "def q_sample(x0, t, eps):\n    return np.sqrt(abar[t]) * x0 + np.sqrt(1 - abar[t]) * eps",
     r"""_ab = np.cumprod(1 - np.linspace(1e-4, 0.02, 1000))
check_function("T3 q_sample", q_sample, [((1.0, 0, 0.5), np.sqrt(_ab[0]) + np.sqrt(1 - _ab[0]) * 0.5), ((np.array([1.0, -2.0]), 499, np.array([0.3, 0.1])), np.sqrt(_ab[499]) * np.array([1.0, -2.0]) + np.sqrt(1 - _ab[499]) * np.array([0.3, 0.1]))], tol=1e-12)"""),
    (r"""**Task 4 (iterate vs closed form).** With `rng = np.random.default_rng(4)`, iterate $x_t = \sqrt{\alpha_t}x_{t-1} + \sqrt{\beta_t}\varepsilon_t$ for the first 300 steps starting from `offs`, and store `var_iter` = the variance of the result and `var_theory` = $\bar\alpha_{300}\mathrm{Var}(x_0) + 1 - \bar\alpha_{300}$ (use `abar[299]`).""",
     "rng = np.random.default_rng(4)\nvar_iter = None  # YOUR CODE HERE\nvar_theory = None",
     "rng = np.random.default_rng(4)\n_x = offs.copy()\nfor _t in range(300):\n    _x = np.sqrt(alphas[_t]) * _x + np.sqrt(betas[_t]) * rng.normal(size=_x.shape)\nvar_iter = _x.var()\nvar_theory = abar[299] * offs.var() + 1 - abar[299]",
     r"""_ab = np.cumprod(1 - np.linspace(1e-4, 0.02, 1000))
check("T4 var_theory", var_theory, _ab[299] * offs.var() + 1 - _ab[299], tol=1e-10)
check("T4 var_iter close to theory (Monte Carlo, 4000 dies)", var_iter, var_theory, tol=0.06)"""),
    (r"""**Task 5 (reverse posterior).** Write `posterior(t, x_t, x0)` returning `(mu_tilde, beta_tilde)` of $q(x_{t-1}\mid x_t, x_0)$ for a 0-based index `t >= 1` (so $\bar\alpha_{t-1}$ = `abar[t-1]`).""",
     "def posterior(t, x_t, x0):\n    raise NotImplementedError  # YOUR CODE HERE",
     "def posterior(t, x_t, x0):\n    ab, abp, b, a = abar[t], abar[t - 1], betas[t], alphas[t]\n    mu = np.sqrt(abp) * b / (1 - ab) * x0 + np.sqrt(a) * (1 - abp) / (1 - ab) * x_t\n    return mu, (1 - abp) / (1 - ab) * b",
     r"""def _num(t, xt, x0):
    _b = np.linspace(1e-4, 0.02, 1000); _ab = np.cumprod(1 - _b)
    g = np.linspace(-8, 8, 400001); dg = g[1] - g[0]
    lp = stats.norm.logpdf(xt, np.sqrt(1 - _b[t]) * g, np.sqrt(_b[t])) + stats.norm.logpdf(g, np.sqrt(_ab[t - 1]) * x0, np.sqrt(1 - _ab[t - 1]))
    w = np.exp(lp - lp.max()); w /= w.sum() * dg
    m = (g * w).sum() * dg
    return np.array([m, ((g - m) ** 2 * w).sum() * dg])
check_function("T5 posterior = numerical product of Gaussians", lambda t, xt, x0: np.array(posterior(t, xt, x0)), [((100, 0.4, 1.0), _num(100, 0.4, 1.0)), ((600, -0.8, 1.4), _num(600, -0.8, 1.4))], tol=1e-6)"""),
    (r"""**Task 6 (recover $x_0$).** Write `x0_from_eps(x_t, t, eps)` inverting the closed form, and store `x0_rec` = `x0_from_eps(q_sample(offs, 700, e6), 700, e6)` for `e6 = np.random.default_rng(6).normal(size=offs.shape)`.""",
     "def x0_from_eps(x_t, t, eps):\n    raise NotImplementedError  # YOUR CODE HERE\ne6 = np.random.default_rng(6).normal(size=offs.shape)\nx0_rec = None",
     "def x0_from_eps(x_t, t, eps):\n    return (x_t - np.sqrt(1 - abar[t]) * eps) / np.sqrt(abar[t])\ne6 = np.random.default_rng(6).normal(size=offs.shape)\nx0_rec = x0_from_eps(q_sample(offs, 700, e6), 700, e6)",
     r"""check_array("T6 x0_rec = offs", x0_rec, offs, tol=1e-8)"""),
    (r"""**Task 7 (simplified loss).** Write `l_simple(eps, eps_hat)` = mean of $(\varepsilon - \hat\varepsilon)^2$ over all elements. Then store `loss_zero` = the loss of the trivial predictor $\hat\varepsilon = 0$ on `e7 = np.random.default_rng(7).normal(size=(5000, 2))` (about 1: the variance of the noise).""",
     "def l_simple(eps, eps_hat):\n    raise NotImplementedError  # YOUR CODE HERE\ne7 = np.random.default_rng(7).normal(size=(5000, 2))\nloss_zero = None",
     "def l_simple(eps, eps_hat):\n    return np.mean((np.asarray(eps) - np.asarray(eps_hat)) ** 2)\ne7 = np.random.default_rng(7).normal(size=(5000, 2))\nloss_zero = l_simple(e7, 0 * e7)",
     r"""_e = np.random.default_rng(7).normal(size=(5000, 2))
check_function("T7 l_simple", l_simple, [((np.array([1.0, -1.0]), np.array([0.5, 0.0])), 0.625), ((_e, _e), 0.0)], tol=1e-12)
check("T7 loss_zero", loss_zero, np.mean(_e ** 2), tol=1e-12)"""),
    (r"""**Task 8 (one DDPM step).** Write `ddpm_step(x_t, t, eps_hat, z)` = $\frac{1}{\sqrt{\alpha_t}}\big(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\hat\varepsilon\big) + \sqrt{\beta_t}\,z$, with no noise term when `t == 0`.""",
     "def ddpm_step(x_t, t, eps_hat, z):\n    raise NotImplementedError  # YOUR CODE HERE",
     "def ddpm_step(x_t, t, eps_hat, z):\n    mean = (x_t - betas[t] / np.sqrt(1 - abar[t]) * eps_hat) / np.sqrt(alphas[t])\n    return mean if t == 0 else mean + np.sqrt(betas[t]) * z",
     r"""_b = np.linspace(1e-4, 0.02, 1000); _ab = np.cumprod(1 - _b)
_st = lambda x, t, e, z: (x - _b[t] / np.sqrt(1 - _ab[t]) * e) / np.sqrt(1 - _b[t]) + (np.sqrt(_b[t]) * z if t else 0)
check_function("T8 ddpm_step", ddpm_step, [((0.5, 500, 0.2, -1.0), _st(0.5, 500, 0.2, -1.0)), ((0.5, 0, 0.2, -1.0), _st(0.5, 0, 0.2, -1.0)), ((-1.2, 999, 0.9, 0.3), _st(-1.2, 999, 0.9, 0.3))], tol=1e-12)"""),
    (r"""**Task 9 (exact noise predictor of a Gaussian).** If the data are $N(m, s^2)$ then $x_t \sim N(\sqrt{\bar\alpha_t}m,\ \bar\alpha_t s^2 + 1 - \bar\alpha_t)$ and $\varepsilon^*(x_t, t) = \sqrt{1-\bar\alpha_t}\,\frac{x_t - \sqrt{\bar\alpha_t}m}{\bar\alpha_t s^2 + 1 - \bar\alpha_t}$. Write `eps_star_gauss(x_t, t, m, s)`.""",
     "def eps_star_gauss(x_t, t, m, s):\n    raise NotImplementedError  # YOUR CODE HERE",
     "def eps_star_gauss(x_t, t, m, s):\n    ab = abar[t]\n    return np.sqrt(1 - ab) * (x_t - np.sqrt(ab) * m) / (ab * s ** 2 + 1 - ab)",
     r"""_ab = np.cumprod(1 - np.linspace(1e-4, 0.02, 1000))
_es = lambda x, t, m, s: np.sqrt(1 - _ab[t]) * (x - np.sqrt(_ab[t]) * m) / (_ab[t] * s ** 2 + 1 - _ab[t])
check_function("T9 eps_star_gauss", eps_star_gauss, [((0.3, 10, 1.0, 0.5), _es(0.3, 10, 1.0, 0.5)), ((-2.0, 900, 1.0, 0.5), _es(-2.0, 900, 1.0, 0.5))], tol=1e-12)
check("T9 with s = 1 and m = 0 the optimal eps is sqrt(1-abar) x_t", eps_star_gauss(0.7, 400, 0.0, 1.0), np.sqrt(1 - _ab[400]) * 0.7, tol=1e-12)"""),
    (r"""**Task 10 (full sampler).** Run the DDPM sampler with `eps_star_gauss(x, t, m=1.0, s=0.5)`: `rng = np.random.default_rng(10)`, start `x = rng.normal(size=5000)`, then for `t` from 999 down to 0 apply `ddpm_step(x, t, eps_star_gauss(x, t, 1.0, 0.5), rng.normal(size=5000))`. Store the samples in `x_gen`. They should be $N(1, 0.5^2)$.""",
     "rng = np.random.default_rng(10)\nx_gen = None  # YOUR CODE HERE",
     "rng = np.random.default_rng(10)\nx_gen = rng.normal(size=5000)\nfor _t in range(999, -1, -1):\n    x_gen = ddpm_step(x_gen, _t, eps_star_gauss(x_gen, _t, 1.0, 0.5), rng.normal(size=5000))",
     r"""check("T10 sample mean ~ 1.0", x_gen.mean(), 1.0, tol=0.03)
check("T10 sample sd ~ 0.5", x_gen.std(), 0.5, tol=0.03)
check("T10 KS test vs N(1, 0.5^2) does not reject (p > 0.01)", stats.kstest(x_gen, stats.norm(1.0, 0.5).cdf).pvalue > 0.01, True)"""),
    (r"""**Task 11 (signal-to-noise).** Store `snr` = $\bar\alpha_t/(1-\bar\alpha_t)$ for every step and `t_half` = the first 0-based index where SNR drops below 1 (noise variance exceeds signal variance).""",
     "snr = None  # YOUR CODE HERE\nt_half = None",
     "snr = abar / (1 - abar)\nt_half = int(np.argmax(snr < 1))",
     r"""_ab = np.cumprod(1 - np.linspace(1e-4, 0.02, 1000)); _s = _ab / (1 - _ab)
check_array("T11 snr", snr, _s, tol=1e-9)
check("T11 t_half", t_half, int(np.argmax(_s < 1)))"""),
    (r"""**Task 12 (interpretation).** Answer with `True` / `False`:
- `needs_standardising`: should the data be standardised before training, because $x_T$ is assumed $N(0, I)$?
- `predicts_x0_only`: is the DDPM network trained to predict the clean die $x_0$ directly in $L_{simple}$?
- `fewer_steps_free`: can you cut $T$ from 200 to 5 with the plain DDPM sampler at no loss of quality?
- `synthetic_for_dppm`: may DPPM be estimated from diffusion-generated dies?""",
     "needs_standardising = None  # YOUR CODE HERE\npredicts_x0_only = None\nfewer_steps_free = None\nsynthetic_for_dppm = None",
     "needs_standardising = True\npredicts_x0_only = False\nfewer_steps_free = False\nsynthetic_for_dppm = False",
     r"""check("T12 needs_standardising", needs_standardising, True)
check("T12 predicts_x0_only", predicts_x0_only, False)
check("T12 fewer_steps_free", fewer_steps_free, False)
check("T12 synthetic_for_dppm", synthetic_for_dppm, False)"""),
]
def build(kind: str):
    head = (f"# m38 Diffusion basics: {kind}\n\n"
            "Data: `offset_two_lines(4000, seed=1)`: amplifier offset (mV) of two fab lines; the classic DDPM linear "
            "schedule with T = 1000 steps (`betas[0]` belongs to step t = 1). "
            "Write your code in the cells marked `# YOUR CODE HERE`, then run the check cell below it. "
            "Tasks build on each other: run them in order.")
    cells = [md(head), code(SETUP_ASSIGN)]
    for text, blank, answer, chk in TASKS:
        cells += [md(text), code(answer if kind == "solution" else blank), code(chk)]
    cells.append(code("summary()"))
    return new_notebook(cells=cells, metadata=KERNEL)
def build_assets() -> None:
    """Train the lesson's Keras noise predictor once; save reverse-chain snapshots and weights for the page."""
    import contextlib
    import io
    import linecache
    ns: dict = {"display": print}
    def run(src: str, name: str) -> None:
        fn = f"<m38_{name}>"
        linecache.cache[fn] = (len(src), None, src.splitlines(True), fn)
        exec(compile(src, fn, "exec"), ns)
    with contextlib.redirect_stdout(io.StringIO()):
        run(SETUP_LESSON.replace("use_style()", ""), "setup")
    assert ns["GPUS"], "no GPU visible to TensorFlow: refusing to build assets on CPU silently"
    run(DIFF_CORE, "core")
    run(NP_NET, "net")
    run(KERAS_DIFF, "keras")
    traj, unst = ns["traj"], ns["unstandardise"]
    keys = sorted(traj, reverse=True)
    (OUT / "assets").mkdir(parents=True, exist_ok=True)
    w = ns["eps_model"].get_weights()
    np.savez_compressed(
        OUT / "assets" / "m38_assets.npz",
        traj_t=np.array(keys), traj=np.stack([unst(traj[k][:2000], ns["mu_s"], ns["sd_s"]) for k in keys]).astype("float32"),
        loss_hist=np.array(ns["loss_hist"]), train_seconds=ns["train_seconds"], T=ns["T"],
        mu_s=ns["mu_s"], sd_s=ns["sd_s"], **{f"w{i}": a for i, a in enumerate(w)})
    print("assets:", OUT / "assets" / "m38_assets.npz")
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    nbformat.write(new_notebook(cells=LESSON, metadata=KERNEL), OUT / "lesson.ipynb")
    nbformat.write(build("assignment"), OUT / "assignment.ipynb")
    nbformat.write(build("solution"), OUT / "solution.ipynb")
    print("wrote", sorted(p.name for p in OUT.glob("*.ipynb")))
    if "--no-assets" not in sys.argv:
        build_assets()
if __name__ == "__main__":
    import numpy as np
    main()
