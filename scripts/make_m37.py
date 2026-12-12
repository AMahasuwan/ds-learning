"""Generate the m37 GAN notebooks (lesson, assignment, solution) and the page assets with nbformat.
Run: ~/miniforge3/envs/ds_learning/bin/python scripts/make_m37.py
Idempotent: overwrites the three notebooks in modules/b5_deep_learning/m37_gan/ and assets/m37_assets.npz.
The asset build trains the same NumPy and Keras GANs as the lesson (the code strings are shared), on the GPU.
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
OUT = REPO / "modules" / "b5_deep_learning" / "m37_gan"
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
from scipy import stats, integrate
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score
from dslearn.data_m37_m38 import OFFSET_MIX, mixture_pdf, mixture_cdf, offset_two_lines, device_params, standardise, unstandardise
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m37_gan")
use_style()
np.set_printoptions(precision=5, suppress=True)
pd.set_option("display.precision", 4)
"""
# ---------------------------------------------------------------- shared code strings (lesson cells + asset build)
NP_CORE = r"""
class MLP:
    # Tiny fully connected net: hidden layers use ReLU ("relu") or leaky ReLU with slope 0.2 ("leaky").
    def __init__(self, sizes, act, rng, dtype=float):
        self.W = [rng.normal(0, np.sqrt(2 / a), (a, b)).astype(dtype) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b, dtype) for b in sizes[1:]]
        self.act = act
    def params(self):
        return self.W + self.b
    def _f(self, a):
        return np.maximum(a, 0) if self.act == "relu" else np.where(a > 0, a, 0.2 * a)
    def _df(self, a):
        return (a > 0).astype(a.dtype) if self.act == "relu" else np.where(a > 0, 1.0, 0.2)
    def forward(self, x):
        self.pre = [x]                      # pre[0] = input, pre[i] = pre-activation of layer i
        h = x
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            a = h @ W + b
            self.pre.append(a)
            h = self._f(a) if i < len(self.W) - 1 else a
        return h
    def backward(self, g):
        # g = dLoss/d(output). Returns (grads in params() order, dLoss/d(input)).
        n = len(self.W)
        gW, gb = [None] * n, [None] * n
        for i in range(n - 1, -1, -1):
            h_prev = self.pre[0] if i == 0 else self._f(self.pre[i])
            gW[i] = h_prev.T @ g
            gb[i] = g.sum(0)
            g = g @ self.W[i].T
            if i > 0:
                g = g * self._df(self.pre[i])
        return gW + gb, g
class Adam:
    def __init__(self, params, lr, b1=0.5, b2=0.999, eps=1e-8):
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.lr, self.b1, self.b2, self.eps, self.t = lr, b1, b2, eps, 0
    def step(self, params, grads):
        self.t += 1
        for p, g, m, v in zip(params, grads, self.m, self.v):
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            p -= self.lr * (m / (1 - self.b1 ** self.t)) / (np.sqrt(v / (1 - self.b2 ** self.t)) + self.eps)
def sigmoid(a):
    return 0.5 * (1 + np.tanh(0.5 * a))
def softplus(a):
    return np.logaddexp(0, a)
def d_loss_grad_out(a_real, a_fake, loss):
    # dLoss_D / d(logit). GAN: L_D = mean softplus(-a_r) + mean softplus(a_f). WGAN critic: L = mean a_f - mean a_r.
    n = len(a_real)
    if loss == "wgan":
        return -np.ones_like(a_real) / n, np.ones_like(a_fake) / n
    return -(1 - sigmoid(a_real)) / n, sigmoid(a_fake) / n
def g_loss_grad_out(a_fake, loss):
    # saturating: minimise mean log(1 - D) = -mean softplus(a);  non-saturating: minimise -mean log D = mean softplus(-a)
    n = len(a_fake)
    if loss == "saturating":
        return -sigmoid(a_fake) / n
    if loss == "nonsat":
        return -(1 - sigmoid(a_fake)) / n
    return -np.ones_like(a_fake) / n            # WGAN generator: minimise -mean critic(G(z))
def train_np_gan(data, loss="nonsat", steps=4000, seed=0, batch=128, lr=1e-3, n_critic=1, clip=None,
                 width=32, snap_every=250, n_snap=2000):
    rng = np.random.default_rng(seed)
    G = MLP([1, width, width, 1], "relu", rng)
    D = MLP([1, width, width, 1], "leaky", rng)
    oG, oD = Adam(G.params(), lr), Adam(D.params(), lr)
    z_fixed = rng.normal(size=(n_snap, 1))     # same z for every snapshot, so snapshots are comparable
    snaps, gnorm = [], []
    for s in range(steps + 1):
        if s % snap_every == 0:
            snaps.append(G.forward(z_fixed)[:, 0].copy())
        for _ in range(n_critic):
            xr = rng.choice(data, batch)[:, None]
            xf = G.forward(rng.normal(size=(batch, 1)))
            gr, gf = d_loss_grad_out(D.forward(xr), D.forward(xf), loss)
            D.forward(xr)                       # re-run forward so the cache matches the backward pass
            grads_r, _ = D.backward(gr)
            D.forward(xf)
            grads_f, _ = D.backward(gf)
            oD.step(D.params(), [a + b for a, b in zip(grads_r, grads_f)])
            if clip is not None:                # WGAN weight clipping keeps the critic (roughly) Lipschitz
                for W in D.W:
                    np.clip(W, -clip, clip, out=W)
        af = D.forward(G.forward(rng.normal(size=(batch, 1))))
        _, gx = D.backward(g_loss_grad_out(af, loss))
        gG, _ = G.backward(gx)
        gnorm.append(float(np.sqrt(sum((g ** 2).sum() for g in gG))))
        oG.step(G.params(), gG)
    return {"snaps": np.array(snaps), "steps": np.arange(0, steps + 1, snap_every), "gnorm": np.array(gnorm), "G": G, "D": D}
"""
NP_RUNS = r"""
offs = offset_two_lines(4000, seed=1)
RUNS = {"saturating": dict(loss="saturating"), "nonsat": dict(loss="nonsat"),
        "wgan": dict(loss="wgan", lr=5e-4, n_critic=5, clip=0.1)}
res1d = {}
for name, kw in RUNS.items():
    t0 = time.time()
    res1d[name] = train_np_gan(offs, steps=4000, seed=0, **kw)
    res1d[name]["ks"] = np.array([stats.kstest(x, mixture_cdf).statistic for x in res1d[name]["snaps"]])
    print(f"{name:10s}  {time.time() - t0:5.1f} s   KS final {res1d[name]['ks'][-1]:.3f}   best {res1d[name]['ks'].min():.3f}")
"""
KERAS_GAN = r"""
cols = ["vth_mv", "log10_ioff"]
X_tr = device_params(4000, seed=0)[cols].to_numpy()     # training dies
X_va = device_params(4000, seed=1)[cols].to_numpy()     # validation dies: used to pick the snapshot
X_te = device_params(4000, seed=2)[cols].to_numpy()     # test dies: only for the final report
Z_tr, mu_s, sd_s = standardise(X_tr)
tf.keras.utils.set_random_seed(0)
LATENT, BATCH, N_TR = 4, 256, len(Z_tr)
KL = tf.keras.layers
G2 = tf.keras.Sequential([KL.Input((LATENT,)), KL.Dense(64, activation="relu"), KL.Dense(64, activation="relu"),
                          KL.Dense(2)], name="generator")
D2 = tf.keras.Sequential([KL.Input((2,)), KL.Dense(64, activation="leaky_relu"), KL.Dense(64, activation="leaky_relu"),
                          KL.Dense(1)], name="discriminator")        # outputs a logit, not a probability
opt_G = tf.keras.optimizers.Adam(learning_rate=1e-3, beta_1=0.5)
opt_D = tf.keras.optimizers.Adam(learning_rate=1e-3, beta_1=0.5)
opt_G.build(G2.trainable_variables)
opt_D.build(D2.trainable_variables)
bce = tf.keras.losses.BinaryCrossentropy(from_logits=True)
Z_tf = tf.constant(Z_tr, tf.float32)
@tf.function
def gan_chunk(k):
    ld = lg = tf.constant(0.0)
    for _ in tf.range(k):
        xr = tf.gather(Z_tf, tf.random.uniform((BATCH,), 0, N_TR, dtype=tf.int32))
        with tf.GradientTape() as tape:
            ar = D2(xr, training=True)
            af = D2(G2(tf.random.normal((BATCH, LATENT)), training=True), training=True)
            ld = bce(tf.ones_like(ar), ar) + bce(tf.zeros_like(af), af)
        opt_D.apply_gradients(zip(tape.gradient(ld, D2.trainable_variables), D2.trainable_variables))
        with tf.GradientTape() as tape:
            af = D2(G2(tf.random.normal((BATCH, LATENT)), training=True), training=True)
            lg = bce(tf.ones_like(af), af)              # non-saturating generator loss -log D(G(z))
        opt_G.apply_gradients(zip(tape.gradient(lg, G2.trainable_variables), G2.trainable_variables))
    return ld, lg
def val_score(Xg, Xref):
    # One number to rank snapshots: worst marginal KS + correlation error (lower is better).
    ks = max(stats.ks_2samp(Xg[:, j], Xref[:, j]).statistic for j in range(2))
    return ks + abs(np.corrcoef(Xg.T)[0, 1] - np.corrcoef(Xref.T)[0, 1])
z_eval = tf.random.normal((2000, LATENT), seed=7)
snaps2d, steps2d, score2d, losses2d, best = [], [], [], [], (np.inf, None, -1)
t0 = time.time()
for chunk in range(13):
    if chunk > 0:
        ld, lg = gan_chunk(tf.constant(250))
        losses2d.append((float(ld), float(lg)))
    Xg = unstandardise(G2(z_eval).numpy(), mu_s, sd_s)
    sc = val_score(Xg, X_va)
    snaps2d.append(Xg)
    steps2d.append(int(opt_G.iterations))
    score2d.append(sc)
    if sc < best[0]:
        best = (sc, [w.copy() for w in G2.get_weights()], int(opt_G.iterations))
gan_seconds = time.time() - t0
print(f"trained {int(opt_G.iterations)} steps in {gan_seconds:.1f} s on device {G2.weights[0].value.device}")
"""
LESSON = []
# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m37 Generative adversarial networks (GANs)
**Goal.** Learn a *distribution* of device parameters, not a prediction: after training, a generator turns random numbers into new, realistic dies. A GAN does this with a game between two networks. You will derive the game (minimax value, the optimal discriminator, the Jensen-Shannon link), see why the practical generator loss is *non-saturating*, meet mode collapse and the Wasserstein idea, build a 1-D GAN from scratch in NumPy (gradients matched to TensorFlow), then train a 2-D Keras GAN on WS parameters and judge it with distribution tests: KS, quantiles, correlation and a classifier two-sample test.

**Order:** lesson -> page `app/pages/37_gan.py` -> assignment -> solution. Before this: m36 (autoencoders/VAE), m06 (cross-entropy, KL), m31 (backprop).

**Sources.** Goodfellow, Bengio & Courville, *Deep Learning*: generator networks as differentiable maps of noise (Deep Learning › DeepGenerativeModels › DirectedGenerativeNets › p.709); the link between noise-contrastive estimation and GANs, "a good generative model should be able to generate samples that no classifier can distinguish from data" (Deep Learning › ConfrontingthePartition Function › Noise-ContrastiveEstimation › p.638). Original papers: Goodfellow et al. 2014 (GAN), Arjovsky et al. 2017 (WGAN), Gulrajani et al. 2017 (gradient penalty).
"""),
code(SETUP_LESSON)]
# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks (intuition)
A **generator** $G$ takes a random vector $z$ (for example 4 standard normal numbers) and outputs a fake die $x = G(z)$. A **discriminator** $D$ looks at one die and outputs the probability that it is real. They train in turns:
- $D$ is trained like any classifier: real dies -> label 1, generated dies -> label 0.
- $G$ is trained to make $D$ say "real" on its fakes. Its gradient comes **through** $D$: $D$ tells $G$ in which direction to move each fake to look more real.

**Analogy.** A counterfeiter of components and an incoming inspection station. Every time the inspector learns a new tell (wrong marking font, wrong leakage), the counterfeiter fixes exactly that. At the end the inspector can only guess 50/50, and the counterfeits have the real parts' statistics.

**What question it answers:** "give me more samples that look like these", with no formula for the density. It never gives you $p(x)$ itself; it is an **implicit** model (you can sample it, not evaluate it).

The picture: real offset density of two fab lines (bimodal), a poor generator (one wide bump) and the discriminator that would be best against it: $D^*(x) > 0.5$ where real dies are more likely than fakes.
"""),
code(r"""
xg = np.linspace(-3.5, 3.5, 1401)
p_data = mixture_pdf(xg)
p_gen = stats.norm.pdf(xg, 0.0, 1.3)
D_star = p_data / (p_data + p_gen)
fig, ax = new_figure(9, 3.6)
ax.plot(xg, p_data, label="real offsets $p_{data}$ (two fab lines)")
ax.plot(xg, p_gen, label="generator $p_g$ = N(0, 1.3^2)")
ax2 = ax.twinx()
ax2.plot(xg, D_star, color="k", ls="--", label="$D^*(x)$")
ax2.axhline(0.5, color="grey", lw=0.8)
ax2.set_ylim(0, 1)
ax2.set_ylabel("$D^*(x)$")
ax.set_xlabel("offset (mV)")
ax.set_ylabel("density")
ax.legend(loc="upper left")
ax2.legend(loc="upper right")
plt.show()
print(f"D* at the dip between the modes (x = 0.2): {np.interp(0.2, xg, D_star):.3f}  -> the generator puts too much mass there")
""")]
# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math (derived step by step)
### 2.1 The generator defines a distribution
$z \sim p_z$ (e.g. $N(0, I)$), $x = G(z;\theta_g)$. The distribution of $x$ is the **push-forward** $p_g$. Example from Goodfellow p.709: $G(z) = \mu + Lz$ with $L$ the Cholesky factor of $\Sigma$ turns $N(0,I)$ into $N(\mu, \Sigma)$; a neural net $G$ can bend $N(0, I)$ into curved, skewed shapes.
### 2.2 The minimax game
$D(x) \in (0,1)$. The value function is the (negative) binary cross-entropy of $D$ on a 50/50 mix of real and fake:
$$V(D, G) = \mathbb{E}_{x\sim p_{data}}[\log D(x)] + \mathbb{E}_{z\sim p_z}[\log(1 - D(G(z)))],\qquad \min_G \max_D V(D,G).$$
$D$ maximises $V$ (classify well); $G$ minimises it (fool $D$).
### 2.3 The optimal discriminator
For fixed $G$, write the second term over $x$: $V = \int \big[p_{data}(x)\log D(x) + p_g(x)\log(1-D(x))\big]dx$. Maximise the integrand **pointwise**. With $a = p_{data}(x)$, $b = p_g(x)$ and $y = D(x)$:
$$f(y) = a\log y + b\log(1-y),\qquad f'(y) = \frac{a}{y} - \frac{b}{1-y} = 0 \;\Rightarrow\; y = \frac{a}{a+b}, \qquad f''(y) = -\frac{a}{y^2}-\frac{b}{(1-y)^2} < 0 .$$
$$\boxed{D^*(x) = \frac{p_{data}(x)}{p_{data}(x) + p_g(x)}}$$
Equivalently the **logit** of $D^*$ is the log density ratio: $\log\frac{D^*}{1-D^*} = \log p_{data}(x) - \log p_g(x)$. A classifier between real and fake therefore *estimates a density ratio*, the idea behind noise-contrastive estimation (p.638).
### 2.4 Plugging $D^*$ back in: the Jensen-Shannon divergence
Let $m = \tfrac12(p_{data} + p_g)$. Then $D^* = p_{data}/(2m)$ and $1-D^* = p_g/(2m)$, so
$$C(G) = V(D^*,G) = \int p_{data}\log\frac{p_{data}}{2m} + \int p_g\log\frac{p_g}{2m} = -\log 4 + \mathrm{KL}(p_{data}\|m) + \mathrm{KL}(p_g\|m) = -\log 4 + 2\,\mathrm{JSD}(p_{data}\|p_g).$$
$\mathrm{JSD} \ge 0$ with equality only when $p_g = p_{data}$. So, **if** $D$ were always optimal, training $G$ would minimise the JS divergence, and the global optimum is $p_g = p_{data}$, $D^* = \tfrac12$ everywhere, $V = -\log 4 \approx -1.386$. (In code the discriminator loss is $-V$, so a balanced GAN shows $L_D \approx \log 4 = 1.386$ and the non-saturating $L_G \approx \log 2 = 0.693$.)
### 2.5 Saturating vs non-saturating generator loss
Write $D = \sigma(a)$ with logit $a$. The minimax generator loss is $\log(1 - \sigma(a))$, whose derivative is
$$\frac{d}{da}\log(1-\sigma(a)) = -\sigma(a) = -D .$$
Early in training $D$ rejects the fakes easily: $D(G(z)) \approx 0$, so the gradient is $\approx 0$: the generator **saturates** and learns nothing. The **non-saturating** loss minimises $-\log D(G(z))$ instead:
$$\frac{d}{da}\big(-\log\sigma(a)\big) = -(1-\sigma(a)) = -(1 - D)\;\approx -1 \text{ when } D\approx 0 .$$
Same fixed point (both push $D(G(z))$ up), strong gradients exactly where the generator is bad. This is what everybody uses; Keras code writes it as `bce(ones, D(G(z)))`.
### 2.6 Mode collapse
The generator is updated against the *current* $D$, not $D^*$. If one region of $x$ fools $D$ best, all of $G$'s mass moves there; $D$ then learns that region is fake, $G$ hops to another one, and so on. The result covers only some modes (for example only fab line A). The minimax order matters: $\min_G\max_D$ (good) is not the same as $\max_D\min_G$ (where $G$ maps everything to the single point $D$ likes best). Checks: mode coverage, KS against real data, and a classifier two-sample test.
### 2.7 Why JS fails for separated distributions, and the Wasserstein idea
If $p_{data}$ and $p_g$ do not overlap (early training, data on a thin manifold), $\mathrm{JSD} = \log 2$ **whatever** their distance, so its gradient is zero. The **Wasserstein-1** (earth mover's) distance keeps measuring how far mass must move:
$$W_1(p, q) = \inf_{\gamma\in\Pi(p,q)} \mathbb{E}_{(x,y)\sim\gamma}\|x - y\| = \sup_{\|f\|_L\le 1}\ \mathbb{E}_{p}[f(x)] - \mathbb{E}_{q}[f(x)]$$
(the second form is the Kantorovich-Rubinstein duality; $\|f\|_L \le 1$ means $|f(x)-f(y)|\le\|x-y\|$). WGAN replaces $D$ by a **critic** $f$ with an unbounded real output, trains it to maximise $\mathbb{E}_{data}f - \mathbb{E}_g f$, and keeps it Lipschitz by **weight clipping** (original WGAN) or a **gradient penalty** $\lambda(\|\nabla_x f(\hat x)\|-1)^2$ on points between real and fake (WGAN-GP). The generator minimises $-\mathbb{E}_z f(G(z))$. In 1-D, $W_1 = \int|F_p(x) - F_q(x)|dx$ = mean $|$sorted $x$ - sorted $y|$ for equal sample sizes.
""")]
# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy only)
### 3.1 The optimal discriminator is a density-ratio estimator: check it numerically
Real $N(0, 1)$, fake $N(1, 1.5^2)$. The log ratio of two Gaussians is quadratic in $x$, so a logistic regression on $[x, x^2]$ can represent $D^*$ **exactly**. Fit it on samples and compare with the analytic coefficients
$\log p_d - \log p_g = c_0 + c_1x + c_2x^2$ with $c_2 = -\tfrac12(1/\sigma_d^2 - 1/\sigma_g^2)$, $c_1 = \mu_d/\sigma_d^2 - \mu_g/\sigma_g^2$, $c_0 = -\tfrac{\mu_d^2}{2\sigma_d^2} + \tfrac{\mu_g^2}{2\sigma_g^2} + \log\tfrac{\sigma_g}{\sigma_d}$.
"""),
code(r"""
def log_ratio_coefs(mu_d, s_d, mu_g, s_g):
    c2 = -0.5 * (1 / s_d ** 2 - 1 / s_g ** 2)
    c1 = mu_d / s_d ** 2 - mu_g / s_g ** 2
    c0 = -mu_d ** 2 / (2 * s_d ** 2) + mu_g ** 2 / (2 * s_g ** 2) + np.log(s_g / s_d)
    return np.array([c0, c1, c2])
rng = np.random.default_rng(0)
n = 200_000
x_real, x_fake = rng.normal(0, 1, n), rng.normal(1, 1.5, n)
Xlr = np.r_[x_real, x_fake]
Xlr = np.c_[Xlr, Xlr ** 2]
ylr = np.r_[np.ones(n), np.zeros(n)]
lr = LogisticRegression(C=1e6, max_iter=1000).fit(Xlr, ylr)
fitted = np.r_[lr.intercept_, lr.coef_[0]]
exact = log_ratio_coefs(0, 1, 1, 1.5)
print("fitted logit coefs:", fitted.round(4), "\nanalytic          :", exact.round(4))
check_array("logistic D on [x, x^2] recovers log p_data/p_g", fitted, exact, tol=0.03)
""")]
LESSON += [md(r"""
### 3.2 $V(D^*, G) = -\log 4 + 2\,\mathrm{JSD}$ on a grid, and the disjoint-support failure
"""),
code(r"""
def jsd_grid(p, q, dx):
    m = 0.5 * (p + q)
    kl = lambda a, b: np.sum(np.where(a > 0, a * np.log(np.where(a > 0, a, 1) / np.where(b > 0, b, 1)), 0)) * dx
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)
def value_at_optimum(p, q, dx):
    d = p / (p + q + 1e-300)
    term = np.where(p > 0, p * np.log(np.clip(d, 1e-300, 1)), 0) + np.where(q > 0, q * np.log(np.clip(1 - d, 1e-300, 1)), 0)
    return term.sum() * dx
xx = np.linspace(-8, 8, 160001)
dx = xx[1] - xx[0]
for mu_g, s_g in [(0.0, 1.3), (1.0, 0.5), (-1.0, 0.35)]:
    p, q = mixture_pdf(xx), stats.norm.pdf(xx, mu_g, s_g)
    J, V = jsd_grid(p, q, dx), value_at_optimum(p, q, dx)
    print(f"p_g = N({mu_g:+.1f}, {s_g}^2):  JSD = {J:.4f}   V(D*,G) = {V:.4f}   -log4 + 2 JSD = {-np.log(4) + 2 * J:.4f}")
check("V(D*,G) = -log 4 + 2 JSD", V, -np.log(4) + 2 * J, tol=1e-8)
check("JSD(p, p) = 0 -> V = -log 4", value_at_optimum(mixture_pdf(xx), mixture_pdf(xx), dx), -np.log(4), tol=1e-6)
print("\nTwo uniforms U(0,1) and U(theta, theta+1) with no overlap:")
rows = []
for theta in [1.5, 3.0, 6.0]:
    p = ((xx >= 0) & (xx < 1)).astype(float)
    q = ((xx >= theta) & (xx < theta + 1)).astype(float)
    rows.append({"theta": theta, "JSD": jsd_grid(p, q, dx), "log 2": np.log(2), "W1": stats.wasserstein_distance(xx, xx, p, q)})
display(pd.DataFrame(rows))
check("disjoint supports: JSD = log 2 regardless of distance", rows[2]["JSD"], np.log(2), tol=1e-6)
check("W1 still measures the distance (theta)", rows[2]["W1"], 6.0, tol=1e-3)
""")]
LESSON += [md(r"""
### 3.3 A NumPy MLP with backprop, both GAN losses, and an optimiser
The generator gradient flows **through** the discriminator: $\partial L_G/\partial\theta_g = \sum_i \frac{\partial L_G}{\partial a_i}\,\frac{\partial a_i}{\partial x_i}\,\frac{\partial x_i}{\partial\theta_g}$, so `D.backward` must return the gradient with respect to its *input* as well as its weights. With $a$ the discriminator logit:
- $L_D = \overline{\mathrm{softplus}(-a_{real})} + \overline{\mathrm{softplus}(a_{fake})}$ (this is BCE with labels 1 / 0), $\partial/\partial a_{real} = -(1-\sigma)/n$, $\partial/\partial a_{fake} = \sigma/n$.
- non-saturating $L_G = \overline{\mathrm{softplus}(-a_{fake})}$, $\partial/\partial a = -(1-\sigma)/n$; saturating $L_G = -\overline{\mathrm{softplus}(a)} = \overline{\log(1-\sigma(a))}$, $\partial/\partial a = -\sigma/n$.
- WGAN critic $L = \bar a_{fake} - \bar a_{real}$; generator $-\bar a_{fake}$.
"""),
code(NP_CORE)]
LESSON += [md(r"""
### 3.4 Finite-difference check and the match with TensorFlow (same weights)
Both nets in float64. The TensorFlow side uses Keras `Dense` layers with the NumPy weights copied in, and `tf.GradientTape` for the gradients.
"""),
code(r"""
rng = np.random.default_rng(3)
Gc, Dc = MLP([1, 16, 16, 1], "relu", rng), MLP([1, 16, 16, 1], "leaky", rng)
xr_c, z_c = rng.normal(size=(64, 1)), rng.normal(size=(64, 1))
def losses_np():
    ar, af = Dc.forward(xr_c), Dc.forward(Gc.forward(z_c))
    return softplus(-ar).mean() + softplus(af).mean(), softplus(-af).mean()
def grads_np():
    xf = Gc.forward(z_c)
    gr, gf = d_loss_grad_out(Dc.forward(xr_c), Dc.forward(xf), "nonsat")
    Dc.forward(xr_c)
    g1, _ = Dc.backward(gr)
    Dc.forward(xf)
    g2, _ = Dc.backward(gf)
    gD = [a + b for a, b in zip(g1, g2)]
    af = Dc.forward(Gc.forward(z_c))
    _, gx = Dc.backward(g_loss_grad_out(af, "nonsat"))
    gG, _ = Gc.backward(gx)
    return gD, gG
gD_np, gG_np = grads_np()
# finite differences on a few weights of each net
fd_err = []
for net, grads, which in [(Dc, gD_np, 0), (Gc, gG_np, 1)]:
    for (i, j, k) in [(0, 0, 3), (1, 2, 5), (2, 4, 0)]:
        P = net.params()[i]
        old = P[j, k]
        P[j, k] = old + 1e-6
        lp = losses_np()[which]
        P[j, k] = old - 1e-6
        lm = losses_np()[which]
        P[j, k] = old
        fd_err.append(abs((lp - lm) / 2e-6 - grads[i][j, k]))
print(f"max |finite difference - backprop| = {max(fd_err):.2e}")
check("finite-difference gradient check", max(fd_err) < 1e-7, True)
def keras_copy(net, act):
    layers = [tf.keras.layers.Input((1,), dtype="float64")]
    for i in range(len(net.W)):
        a = None if i == len(net.W) - 1 else ("relu" if act == "relu" else "leaky_relu")
        layers.append(tf.keras.layers.Dense(net.W[i].shape[1], activation=a, dtype="float64"))
    m = tf.keras.Sequential(layers)
    m.set_weights([w for pair in zip(net.W, net.b) for w in pair])
    return m
Gk, Dk = keras_copy(Gc, "relu"), keras_copy(Dc, "leaky")
xr_t, z_t = tf.constant(xr_c), tf.constant(z_c)
with tf.GradientTape(persistent=True) as tape:
    ar, af = Dk(xr_t), Dk(Gk(z_t))
    ld_tf = tf.reduce_mean(tf.nn.softplus(-ar)) + tf.reduce_mean(tf.nn.softplus(af))
    lg_tf = tf.reduce_mean(tf.nn.softplus(-af))
gD_tf = tape.gradient(ld_tf, Dk.trainable_variables)
gG_tf = tape.gradient(lg_tf, Gk.trainable_variables)
order = lambda g, nl: [g[2 * i] for i in range(nl)] + [g[2 * i + 1] for i in range(nl)]   # Keras order W0,b0,W1,b1 -> ours W..., b...
ld_np, lg_np = losses_np()
dD = max(float(np.abs(a - b.numpy()).max()) for a, b in zip(gD_np, order(gD_tf, 3)))
dG = max(float(np.abs(a - b.numpy()).max()) for a, b in zip(gG_np, order(gG_tf, 3)))
print(f"loss D: numpy {ld_np:.10f}  tf {float(ld_tf):.10f}\nloss G: numpy {lg_np:.10f}  tf {float(lg_tf):.10f}")
print(f"max |grad numpy - grad tf|: discriminator {dD:.2e}, generator {dG:.2e}")
check("D loss numpy = TF", ld_np, float(ld_tf), tol=1e-7)
check("G loss numpy = TF", lg_np, float(lg_tf), tol=1e-7)
check("D gradients numpy = TF (float64 nets, tol 1e-7)", dD < 1e-7, True)
check("G gradients numpy = TF (through D, tol 1e-7)", dG < 1e-7, True)
""")]
LESSON += [md(r"""
### 3.5 Train the 1-D GAN from scratch on the two-fab-line offsets
Three versions, same nets and seed: minimax (**saturating**) loss, **non-saturating** loss, and **WGAN** with weight clipping (critic trained 5 times per generator step, smaller learning rate, as in the WGAN paper). The generator sees one noise number $z$ per die. We judge each snapshot with the one-sample KS statistic against the exact mixture CDF ($0$ = perfect; with 2000 samples the 5 % critical value is about $1.36/\sqrt{2000} = 0.030$).
"""),
code(NP_RUNS),
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for name, r in res1d.items():
    axes[0].plot(r["steps"], r["ks"], marker="o", ms=3, label=name)
axes[0].axhline(1.36 / np.sqrt(2000), color="grey", ls=":", label="KS 5 % critical value")
axes[0].set_xlabel("generator step")
axes[0].set_ylabel("KS vs exact CDF")
axes[0].legend()
best_name = min(res1d, key=lambda k: res1d[k]["ks"].min())
r = res1d[best_name]
xs_best = r["snaps"][np.argmin(r["ks"])]
axes[1].hist(xs_best, bins=80, density=True, alpha=0.5, label=f"{best_name}, best snapshot")
axes[1].plot(xg, mixture_pdf(xg), "k", label="real density")
axes[1].set_xlabel("offset (mV)")
axes[1].legend()
plt.tight_layout()
plt.show()
for name, r in res1d.items():
    g = r["gnorm"]
    print(f"{name:10s} generator gradient norm, first 50 steps {g[:50].mean():.4f}, last 500 steps {g[-500:].mean():.4f}")
check("the from-scratch GAN gets much closer than the start (KS halved)", min(r["ks"].min() for r in res1d.values()) < 0.5 * res1d["nonsat"]["ks"][0], True)
check("fraction of fakes above the dip (line B) is near 0.40", abs((xs_best > 0.2).mean() - 0.40) < 0.08, True)
"""),
md(r"""
**Read the plot.** The KS curve does **not** fall smoothly: a GAN is a two-player game, not a loss minimisation, so it oscillates. A single continuous generator from one normal $z$ must also "bridge" the two modes, leaving a little mass in the dip. That is why (i) you keep the snapshot with the best *validation* metric, not the last one, and (ii) you never accept a GAN without a distribution test. Here the discriminator never becomes perfect, so the saturating loss still trains; its weakness shows when $D$ wins early (see the page, part B, and Part 7).
""")]
# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. Statistics behind it: how to judge a generative model
A GAN has no likelihood to report, so **evaluation is a separate statistical problem**: are the generated dies and held-out real dies samples from the same distribution?
| check | what it tests | how to read it |
|---|---|---|
| two-sample **KS** per parameter | largest gap between the two CDFs | $D_{KS} < 1.36\sqrt{(n+m)/(nm)}$ = not distinguishable at 5 % |
| **quantiles** 0.1 %, 1 %, 50 %, 99 %, 99.9 % | the tails, where spec limits live | error in units of the real sd |
| Pearson and Spearman **correlation** | the joint, not just marginals | must match within sampling noise |
| **Wasserstein-1** | average distance mass must move | in the parameter's units |
| **classifier two-sample test (C2ST)** | anything a flexible classifier can see | AUC 0.5 = indistinguishable; 0.6+ = visible difference |
| nearest-neighbour **memorisation** ratio | is it copying training dies? | distance fake->train vs real holdout->train |

**Always compute the noise floor:** the same metrics between two *real* samples of the same size. A generated sample cannot be judged "good" or "bad" without it. Marginal tests can all pass while the joint is wrong (correlation, curvature), so include a joint test (correlation, C2ST).
"""),
code(r"""
def eval_report(Xg, Xref, Xtrain=None, names=("vth_mv", "log10_ioff")):
    out = {}
    for j, nm in enumerate(names):
        out[f"KS {nm}"] = stats.ks_2samp(Xg[:, j], Xref[:, j]).statistic
        out[f"W1/sd {nm}"] = stats.wasserstein_distance(Xg[:, j], Xref[:, j]) / Xref[:, j].std()
        for q in (0.001, 0.01, 0.99, 0.999):
            out[f"q{q:g} err/sd {nm}"] = (np.quantile(Xg[:, j], q) - np.quantile(Xref[:, j], q)) / Xref[:, j].std()
    out["pearson gen"], out["pearson real"] = np.corrcoef(Xg.T)[0, 1], np.corrcoef(Xref.T)[0, 1]
    out["spearman gen"], out["spearman real"] = stats.spearmanr(Xg).statistic, stats.spearmanr(Xref).statistic
    y = np.r_[np.zeros(len(Xref)), np.ones(len(Xg))]
    out["C2ST AUC"] = cross_val_score(HistGradientBoostingClassifier(max_iter=100, random_state=0),
                                      np.r_[Xref, Xg], y, cv=3, scoring="roc_auc").mean()
    if Xtrain is not None:
        sc = Xtrain.std(0)
        nn = lambda A: np.sqrt((((A[:500, None, :] - Xtrain[None, :, :]) / sc) ** 2).sum(-1)).min(1).mean()
        out["NN dist ratio fake/real"] = nn(Xg) / nn(Xref)
    return pd.Series(out)
cols = ["vth_mv", "log10_ioff"]
Xa = device_params(4000, seed=1)[cols].to_numpy()
Xb = device_params(4000, seed=2)[cols].to_numpy()
floor = eval_report(Xa[:2000], Xb[:2000], Xtrain=device_params(4000, seed=0)[cols].to_numpy())
print("noise floor: two REAL samples of 2000 dies")
display(floor.to_frame("real vs real"))
print("KS 5 % critical value for n = m = 2000:", round(1.36 * np.sqrt(2 / 2000), 4))
check("noise-floor C2ST AUC is about 0.5", abs(floor["C2ST AUC"] - 0.5) < 0.04, True)
""")]
# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data: what a GAN needs
- **Continuous, scaled inputs.** Standardise every parameter (mean 0, sd 1) with *training* statistics and undo it on the output. Currents spanning decades are modelled as $\log_{10} I$ (here `log10_ioff`); a GAN on raw amps sees only the largest dies.
- **One population.** Mix only dies from the same product, test program and temperature. If lots differ on purpose, either model them separately or give the lot as a **condition** (conditional GAN: append a one-hot lot code to $z$ and to $D$'s input).
- **Size.** Thousands of rows for 2-10 parameters. The tails (0.1 %) need $\gg 1000$ real dies to be learned at all, and even more to be *checked*.
- **Clean first.** Remove tester glitches, open/short codes (e.g. 9.9E37) and retests; the GAN copies whatever it sees, including garbage.
- **Hold out** a validation set (to choose the snapshot) and a test set (to report): the same as any model.
- Discrete columns (bins, pass/fail) are hard for a plain GAN (no gradient through a discrete output): use a softmax output or treat them with a different model.
- **Physical bounds:** a generator can produce impossible values (negative current). Check the share outside physical limits; clip or reparameterise (log) rather than hide it.
""")]
# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library version: a 2-D GAN in Keras on WS device parameters
Data: `device_params` gives per die the threshold voltage `vth_mv` and `log10_ioff`, which falls with Vth, bends slightly and has a right-skewed residual: correlated, curved, non-Gaussian. Three independent samples: train (seed 0), validation (seed 1, picks the snapshot), test (seed 2, final report).

| parameter | value | plain words | recommended and why |
|---|---|---|---|
| `LATENT` | 4 | length of the noise vector $z$ | a few more than the data dimension (2): enough freedom, not too much |
| hidden layers | 2 x 64, ReLU in $G$, leaky ReLU in $D$ | size of each net | small data -> small nets; leaky ReLU keeps $D$'s gradient alive for negative inputs |
| $D$ output | `Dense(1)`, no sigmoid | a **logit** | use `BinaryCrossentropy(from_logits=True)`: numerically stable |
| generator loss | `bce(ones, D(G(z)))` | non-saturating $-\log D(G(z))$ | always, see 2.5 |
| `learning_rate` | 1e-3 both | step size | 1e-4 to 1e-3; equal rates for $G$ and $D$ are a good start |
| `beta_1` | 0.5 | Adam momentum | 0.5 (not 0.9): less momentum is more stable in a two-player game (DCGAN advice) |
| `BATCH` | 256 | dies per step | 64-512; larger batches show $D$ more of the distribution |
| steps | 3000 in 12 chunks of 250 | training length | watch the validation score; keep the best snapshot |
| `tf.function` chunk | 250 steps per call | runs the loop on the GPU without Python overhead | needed for tiny nets: otherwise Python dominates |

The training loop is custom (two optimisers, two tapes), which is the standard Keras way for GANs.
"""),
code(KERAS_GAN),
code(r"""
print(f"best validation score {best[0]:.3f} at generator step {best[2]}")
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
axes[0].plot(steps2d, score2d, marker="o")
axes[0].set_xlabel("generator step")
axes[0].set_ylabel("val score = max KS + |corr error|")
axes[0].axvline(best[2], color="grey", ls=":")
ld_, lg_ = np.array(losses2d).T
axes[1].plot(steps2d[1:], ld_, marker="o", label="L_D (balanced: log 4 = 1.386)")
axes[1].plot(steps2d[1:], lg_, marker="o", label="L_G (balanced: log 2 = 0.693)")
axes[1].set_xlabel("generator step")
axes[1].legend()
plt.tight_layout()
plt.show()
G2.set_weights(best[1])
X_gen = unstandardise(G2(tf.random.normal((4000, LATENT), seed=11)).numpy(), mu_s, sd_s)
rep = pd.concat([eval_report(X_gen[:2000], X_te[:2000], Xtrain=X_tr).rename("GAN vs test"), floor.rename("real vs real (floor)")], axis=1)
display(rep)
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
axes[0].scatter(X_te[:2000, 0], X_te[:2000, 1], s=3, alpha=0.4, label="real (test)")
axes[0].scatter(X_gen[:2000, 0], X_gen[:2000, 1], s=3, alpha=0.4, label="GAN")
axes[0].set_xlabel("vth (mV)")
axes[0].set_ylabel("log10 ioff")
axes[0].legend()
for j in range(2):
    qq = np.linspace(0.001, 0.999, 200)
    axes[j + 1].plot(np.quantile(X_te[:, j], qq), np.quantile(X_gen[:, j], qq), ".")
    lim = np.quantile(X_te[:, j], [0.001, 0.999])
    axes[j + 1].plot(lim, lim, "k--")
    axes[j + 1].set_title(f"Q-Q {cols[j]}")
    axes[j + 1].set_xlabel("real quantile")
    axes[j + 1].set_ylabel("GAN quantile")
plt.tight_layout()
plt.show()
check("losses stay near the balanced values (|L_D - log 4| < 0.15)", abs(np.mean(ld_[-4:]) - np.log(4)) < 0.15, True)
check("GAN correlation within 0.1 of real", abs(rep.loc["pearson gen", "GAN vs test"] - rep.loc["pearson real", "GAN vs test"]) < 0.1, True)
check("marginal KS below 0.15 for both parameters", bool(rep.loc[["KS vth_mv", "KS log10_ioff"], "GAN vs test"].max() < 0.15), True)
check("model trained on the GPU", ("GPU" in G2.weights[0].value.device) == bool(GPUS), True)
"""),
md(r"""
**Compare with Part 3.** The Keras GAN is the same algorithm as the NumPy one (same losses, same Adam with $\beta_1 = 0.5$; Part 3.4 showed the losses and gradients agree to better than 1e-7). What Keras adds is the GPU, automatic differentiation and a compiled loop. Read the table against the **noise floor**: a C2ST AUC clearly above the floor's 0.5 means a classifier can still tell the fakes apart, usually in the tails (look at the 0.1 % / 99.9 % quantile rows) or in the curvature of the joint.
""")]
# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes (each with a check you can run)
1. **Mode collapse** -> count generated samples per mode / per known cluster (e.g. per fab line) and compare with real shares; a C2ST AUC near 1 on one region.
2. **Oscillation / no convergence** -> plot the validation metric per snapshot (Part 6); keep the best; lower the learning rate or use WGAN-GP if it never settles.
3. **Saturation (discriminator too strong)** -> generator gradient norm near 0 with the minimax loss; switch to the non-saturating loss (shown below).
4. **Tails under-represented** -> 0.1 % / 99.9 % quantile errors and the share beyond a spec limit; GANs smooth tails away. Never set limits from synthetic tails.
5. **Memorisation** -> nearest-neighbour distance of fakes to training dies much smaller than holdout-to-training (ratio well below 1).
6. **Out-of-physics samples** -> share of values outside physical bounds.
"""),
code(r"""
# Saturation demo: a strong, fixed discriminator that rejects the current fakes (D(G(z)) ~ 0.002)
a_fake = np.full(1000, np.log(0.002 / 0.998))
for loss in ["saturating", "nonsat"]:
    g = g_loss_grad_out(a_fake, loss) * len(a_fake)
    print(f"{loss:10s}: dL_G/d(logit) per sample = {g.mean():+.4f}")
check("saturating gradient is ~D (tiny)", -g_loss_grad_out(a_fake, "saturating").sum(), 0.002, tol=1e-6)
check("non-saturating gradient is ~1-D (strong)", -g_loss_grad_out(a_fake, "nonsat").sum(), 0.998, tol=1e-6)
# Mode coverage of the best 1-D snapshot per loss: real share of line B (offset > 0.2) is 0.40
cov = {name: float((r["snaps"][np.argmin(r["ks"])] > 0.2).mean()) for name, r in res1d.items()}
print("share of fakes on fab line B (real 0.40):", {k: round(v, 3) for k, v in cov.items()})
# Memorisation check of the 2-D GAN
print("NN distance ratio fake/real (1 = no copying):", round(rep.loc["NN dist ratio fake/real", "GAN vs test"], 3))
check("2-D GAN is not memorising training dies (ratio > 0.7)", rep.loc["NN dist ratio fake/real", "GAN vs test"] > 0.7, True)
""")]
# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to electronics / test data
**Trace: module -> data science -> electronics.**
- *Generator as a learned sampler* -> **synthetic data / simulation** -> generate realistic WS parameter populations for what-if studies (e.g. how a new correlation-based screen behaves), for load-testing a test-data pipeline, or for sharing a product's *shape* of data without real dies.
- *Discriminator = density ratio* -> **two-sample testing / drift detection** -> a classifier between last month's and this month's dies (C2ST) is a multivariate drift test for a tester or a fab line.
- *Conditional GAN* -> **data augmentation** -> extra samples of a rare wafer-map pattern for a classifier (with care, see below).

**Example: the tail question.** A spec limit on off-current at the real 99.5 % point of the training dies. What fraction of test dies, and of GAN dies, are beyond it?
"""),
code(r"""
limit = np.quantile(X_tr[:, 1], 0.995)
frac_real = (X_te[:, 1] > limit).mean()
frac_gan = (X_gen[:, 1] > limit).mean()
se = np.sqrt(0.005 * 0.995 / len(X_te))
print(f"log10_ioff limit {limit:.3f}:  real test {100 * frac_real:.2f} %   GAN {100 * frac_gan:.2f} %   (+-1 se of a 4000-die estimate: {100 * se:.2f} %)")
vth_lo, vth_hi = np.quantile(X_tr[:, 0], [0.01, 0.99])
both = lambda X: ((X[:, 0] > vth_lo) & (X[:, 0] < vth_hi) & (X[:, 1] < limit)).mean()
print(f"joint yield (vth in 1-99 %, ioff below limit): real {100 * both(X_te):.2f} %   GAN {100 * both(X_gen):.2f} %")
check("tail fraction computed", 0 <= frac_gan <= 1, True)
"""),
md(r"""
**Honest caveats on synthetic data for test engineering.**
- A GAN can only reproduce what it saw. It **cannot create information**: synthetic dies never reduce the uncertainty of a yield, Cpk or a tail fraction; at best they reproduce the real estimate, at worst they bias it (GANs shrink tails and can drop modes).
- **Never** set or guard-band test limits, or compute DPPM, from synthetic dies. Use real data with confidence intervals (m04, m26).
- Augmenting a rare fail class with GAN samples can help a classifier's decision boundary, but **validate only on real held-out fails**, otherwise the score measures how well the model recognises the GAN.
- Synthetic data is not automatically anonymous: check memorisation (nearest-neighbour ratio) before sharing.
- Always ship the evaluation table (KS, quantiles, correlation, C2ST, floor) with any synthetic dataset.

**When to prefer something simpler:** 1-3 parameters with a known shape -> fit a parametric model (Gaussian copula, mixture, m19 GMM) with a likelihood and confidence intervals. When you need likelihoods or stable training -> VAE (m36), normalising flows, or diffusion (m38), which today usually beats GANs on sample quality and mode coverage.

**Assignment:** `assignment.ipynb` (11 graded tasks). Solution: `solution.ipynb`.
""")]
# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = GPU_HEAD + r"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from dslearn.data_m37_m38 import OFFSET_MIX, mixture_pdf, mixture_cdf, offset_two_lines, device_params
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m37_gan")
offs = offset_two_lines(4000, seed=1)
dev = device_params(2000, seed=0)
print(offs[:5].round(3), dev.head(3))
"""
TASKS = [
    (r"""**Task 1 (value function).** For discriminator outputs `d_real` on real dies and `d_fake` on fakes, store `V_emp` = $\overline{\log D(x)} + \overline{\log(1 - D(G(z)))}$.
```python
_r = np.random.default_rng(1); d_real = _r.uniform(0.4, 0.9, 500); d_fake = _r.uniform(0.1, 0.6, 500)
```""",
     "_r = np.random.default_rng(1)\nd_real = _r.uniform(0.4, 0.9, 500)\nd_fake = _r.uniform(0.1, 0.6, 500)\nV_emp = None  # YOUR CODE HERE",
     "_r = np.random.default_rng(1)\nd_real = _r.uniform(0.4, 0.9, 500)\nd_fake = _r.uniform(0.1, 0.6, 500)\nV_emp = np.log(d_real).mean() + np.log(1 - d_fake).mean()",
     r"""_r = np.random.default_rng(1)
_a = _r.uniform(0.4, 0.9, 500); _b = _r.uniform(0.1, 0.6, 500)
check("T1 V_emp", V_emp, np.log(_a).mean() + np.log(1 - _b).mean(), tol=1e-10)
check("T1 V_emp is below 0", V_emp < 0, True)"""),
    (r"""**Task 2 (optimal discriminator).** Write `d_star(x, mu_d, s_d, mu_g, s_g)` = $p_{data}(x)/(p_{data}(x)+p_g(x))$ for Gaussian $p_{data} = N(\mu_d, s_d^2)$ and $p_g = N(\mu_g, s_g^2)$.""",
     "def d_star(x, mu_d, s_d, mu_g, s_g):\n    raise NotImplementedError  # YOUR CODE HERE",
     "def d_star(x, mu_d, s_d, mu_g, s_g):\n    pd_, pg_ = stats.norm.pdf(x, mu_d, s_d), stats.norm.pdf(x, mu_g, s_g)\n    return pd_ / (pd_ + pg_)",
     r"""_f = lambda x, a, b, c, d: stats.norm.pdf(x, a, b) / (stats.norm.pdf(x, a, b) + stats.norm.pdf(x, c, d))
check_function("T2 d_star", d_star, [((0.0, 0, 1, 1, 1.5), _f(0.0, 0, 1, 1, 1.5)), ((2.0, 0, 1, 1, 1.5), _f(2.0, 0, 1, 1, 1.5)),
                                      ((0.3, 0.5, 1, 0.5, 1), 0.5)], tol=1e-10)"""),
    (r"""**Task 3 (JSD link).** On the grid `xx = np.linspace(-8, 8, 40001)`, with $p$ = `mixture_pdf(xx)` and $q = N(0.5, 1^2)$, store `jsd` = $\tfrac12\mathrm{KL}(p\|m) + \tfrac12\mathrm{KL}(q\|m)$ (Riemann sum) and `V_star` = $\int p\log D^* + q\log(1-D^*)$. They must satisfy $V^* = -\log 4 + 2\,\mathrm{JSD}$.""",
     "xx = np.linspace(-8, 8, 40001)\ndx = xx[1] - xx[0]\njsd = None  # YOUR CODE HERE\nV_star = None",
     "xx = np.linspace(-8, 8, 40001)\ndx = xx[1] - xx[0]\n_p, _q = mixture_pdf(xx), stats.norm.pdf(xx, 0.5, 1)\n_m = 0.5 * (_p + _q)\njsd = 0.5 * np.sum(_p * np.log(_p / _m)) * dx + 0.5 * np.sum(_q * np.log(_q / _m)) * dx\n_d = _p / (_p + _q)\nV_star = np.sum(_p * np.log(_d) + _q * np.log(1 - _d)) * dx",
     r"""_x = np.linspace(-8, 8, 40001); _dx = _x[1] - _x[0]
_p, _q = mixture_pdf(_x), stats.norm.pdf(_x, 0.5, 1); _m = 0.5 * (_p + _q)
_j = 0.5 * np.sum(_p * np.log(_p / _m)) * _dx + 0.5 * np.sum(_q * np.log(_q / _m)) * _dx
check("T3 jsd", jsd, _j, tol=1e-6)
check("T3 V_star = -log 4 + 2 JSD", V_star, -np.log(4) + 2 * _j, tol=1e-6)
check("T3 0 <= JSD <= log 2", 0 <= jsd <= np.log(2), True)"""),
    (r"""**Task 4 (saturation).** With $D = \sigma(a)$, write `gen_grads(a)` returning the tuple (derivative of $\log(1-\sigma(a))$, derivative of $-\log\sigma(a)$) with respect to the logit $a$. Then store `ratio` = |non-saturating| / |saturating| at $D = 0.01$.""",
     "def gen_grads(a):\n    raise NotImplementedError  # YOUR CODE HERE\nratio = None",
     "def gen_grads(a):\n    s = 1 / (1 + np.exp(-a))\n    return -s, -(1 - s)\n_a = np.log(0.01 / 0.99)\nratio = abs(gen_grads(_a)[1]) / abs(gen_grads(_a)[0])",
     r"""_s = lambda a: 1 / (1 + np.exp(-a))
check_function("T4 gen_grads", gen_grads, [(0.0, np.array([-0.5, -0.5])), (2.0, np.array([-_s(2.0), -(1 - _s(2.0))])), (-3.0, np.array([-_s(-3.0), -(1 - _s(-3.0))]))], tol=1e-10)
check("T4 ratio = (1-D)/D = 99", ratio, 99.0, tol=1e-8)"""),
    (r"""**Task 5 (D as density-ratio estimator).** Draw `x_r = rng.normal(0, 1, 100000)` (label 1) and `x_f = rng.normal(1, 1.5, 100000)` (label 0) with `rng = np.random.default_rng(5)`, fit `LogisticRegression(C=1e6, max_iter=1000)` on features $[x, x^2]$ and store `coefs` = `[intercept, coef_x, coef_x2]`.""",
     "rng = np.random.default_rng(5)\ncoefs = None  # YOUR CODE HERE",
     "rng = np.random.default_rng(5)\nx_r, x_f = rng.normal(0, 1, 100000), rng.normal(1, 1.5, 100000)\n_x = np.r_[x_r, x_f]\n_lr = LogisticRegression(C=1e6, max_iter=1000).fit(np.c_[_x, _x ** 2], np.r_[np.ones(100000), np.zeros(100000)])\ncoefs = np.r_[_lr.intercept_, _lr.coef_[0]]",
     r"""_c2 = -0.5 * (1 - 1 / 1.5 ** 2); _c1 = -1 / 1.5 ** 2; _c0 = 1 / (2 * 1.5 ** 2) + np.log(1.5)
check_array("T5 coefs match the analytic log density ratio", coefs, np.array([_c0, _c1, _c2]), tol=0.04)"""),
    (r"""**Task 6 (KS from scratch).** Write `ks_two_sample(a, b)` = $\max_x |F_a(x) - F_b(x)|$ using the empirical CDFs evaluated at all pooled points (`np.searchsorted(..., side="right")`).""",
     "def ks_two_sample(a, b):\n    raise NotImplementedError  # YOUR CODE HERE",
     "def ks_two_sample(a, b):\n    a, b = np.sort(a), np.sort(b)\n    allx = np.r_[a, b]\n    Fa = np.searchsorted(a, allx, side=\"right\") / len(a)\n    Fb = np.searchsorted(b, allx, side=\"right\") / len(b)\n    return np.abs(Fa - Fb).max()",
     r"""_r = np.random.default_rng(6)
_cases = [((_r.normal(size=300), _r.normal(0.3, 1, 200)),), ((offs[:500], _r.normal(size=700)),)]
check_function("T6 ks_two_sample = scipy", ks_two_sample, [(c[0], stats.ks_2samp(*c[0]).statistic) for c in _cases], tol=1e-12)"""),
    (r"""**Task 7 (quantile check).** A generated sample `fake` is given. Store `q_err` = (quantiles of `fake` - quantiles of `offs`) / `offs.std()` at levels `[0.01, 0.05, 0.5, 0.95, 0.99]`, and `worst` = the level (float) with the largest absolute error.
```python
fake = np.random.default_rng(7).normal(offs.mean(), offs.std(), 4000)   # a 'GAN' that learned only mean and sd
```""",
     "fake = np.random.default_rng(7).normal(offs.mean(), offs.std(), 4000)\nlevels = [0.01, 0.05, 0.5, 0.95, 0.99]\nq_err = None  # YOUR CODE HERE\nworst = None",
     "fake = np.random.default_rng(7).normal(offs.mean(), offs.std(), 4000)\nlevels = [0.01, 0.05, 0.5, 0.95, 0.99]\nq_err = (np.quantile(fake, levels) - np.quantile(offs, levels)) / offs.std()\nworst = float(levels[int(np.argmax(np.abs(q_err)))])",
     r"""_fk = np.random.default_rng(7).normal(offs.mean(), offs.std(), 4000); _lv = [0.01, 0.05, 0.5, 0.95, 0.99]
_qe = (np.quantile(_fk, _lv) - np.quantile(offs, _lv)) / offs.std()
check_array("T7 q_err", q_err, _qe, tol=1e-10)
check("T7 worst level", worst, float(_lv[int(np.argmax(np.abs(_qe)))]))"""),
    (r"""**Task 8 (mode coverage).** A collapsed generator produced `collapsed` below. Store `share_B_real` and `share_B_fake` = fraction of `offs` / `collapsed` above 0.2 mV (fab line B), and `collapsed_flag` = True if the fake share is less than half the real share.
```python
collapsed = np.random.default_rng(8).normal(-1.0, 0.4, 4000)
```""",
     "collapsed = np.random.default_rng(8).normal(-1.0, 0.4, 4000)\nshare_B_real = None  # YOUR CODE HERE\nshare_B_fake = None\ncollapsed_flag = None",
     "collapsed = np.random.default_rng(8).normal(-1.0, 0.4, 4000)\nshare_B_real = (offs > 0.2).mean()\nshare_B_fake = (collapsed > 0.2).mean()\ncollapsed_flag = bool(share_B_fake < 0.5 * share_B_real)",
     r"""_cl = np.random.default_rng(8).normal(-1.0, 0.4, 4000)
check("T8 share_B_real", share_B_real, (offs > 0.2).mean(), tol=1e-12)
check("T8 share_B_fake", share_B_fake, (_cl > 0.2).mean(), tol=1e-12)
check("T8 collapsed_flag", collapsed_flag, True)"""),
    (r"""**Task 9 (Wasserstein-1 in 1-D).** Write `w1_sorted(a, b)` for equal-size samples = mean of |sorted a - sorted b|. Then store `w1_shift` = $W_1$ between `offs` and `offs + 0.5` (it should equal the shift).""",
     "def w1_sorted(a, b):\n    raise NotImplementedError  # YOUR CODE HERE\nw1_shift = None",
     "def w1_sorted(a, b):\n    return np.abs(np.sort(a) - np.sort(b)).mean()\nw1_shift = w1_sorted(offs, offs + 0.5)",
     r"""_r = np.random.default_rng(9); _a, _b = _r.normal(size=500), _r.exponential(size=500)
check_function("T9 w1_sorted = scipy", w1_sorted, [((_a, _b), stats.wasserstein_distance(_a, _b)), ((offs, offs[::-1] * 2), stats.wasserstein_distance(offs, offs * 2))], tol=1e-10)
check("T9 w1_shift", w1_shift, 0.5, tol=1e-10)"""),
    (r"""**Task 10 (generator gradient through D).** Affine generator $G(z) = \theta_0 + \theta_1 z$ and a fixed logistic discriminator $D(x) = \sigma(w x + c)$ with $w = -1.2$, $c = 0.4$. Write `grad_nonsat(theta, z)` returning the gradient (array of 2) of $L_G = \overline{\mathrm{softplus}(-(w\,G(z) + c))}$ with respect to $(\theta_0, \theta_1)$. Hint: $\partial L/\partial a = -(1-\sigma(a))/n$, $\partial a/\partial x = w$, $\partial x/\partial\theta = (1, z)$.""",
     "w_d, c_d = -1.2, 0.4\ndef grad_nonsat(theta, z):\n    raise NotImplementedError  # YOUR CODE HERE",
     "w_d, c_d = -1.2, 0.4\ndef grad_nonsat(theta, z):\n    a = w_d * (theta[0] + theta[1] * z) + c_d\n    g = -(1 - 1 / (1 + np.exp(-a))) / len(z) * w_d\n    return np.array([g.sum(), (g * z).sum()])",
     r"""_z = np.random.default_rng(10).normal(size=200)
def _L(th):
    a = -1.2 * (th[0] + th[1] * _z) + 0.4
    return np.logaddexp(0, -a).mean()
def _fd(th, h=1e-6):
    th = np.asarray(th, float)
    return np.array([(_L(th + h * e) - _L(th - h * e)) / (2 * h) for e in np.eye(2)])
check_function("T10 grad_nonsat = finite differences", grad_nonsat, [((np.array([0.5, 1.0]), _z), _fd([0.5, 1.0])), ((np.array([-1.0, 0.3]), _z), _fd([-1.0, 0.3]))], tol=1e-6)"""),
    (r"""**Task 11 (interpretation).** Answer with `True` / `False`:
- `limits_from_synthetic`: may test limits / DPPM be set from GAN-generated dies when real dies are few?
- `marginal_ks_proves_joint`: do passing KS tests on every parameter prove the joint distribution is right?
- `critic_lipschitz`: must the WGAN critic be (approximately) 1-Lipschitz for its objective to estimate $W_1$?
- `equilibrium_half`: at the global optimum of the original GAN game, is $D^*(x) = 1/2$ everywhere?""",
     "limits_from_synthetic = None  # YOUR CODE HERE\nmarginal_ks_proves_joint = None\ncritic_lipschitz = None\nequilibrium_half = None",
     "limits_from_synthetic = False\nmarginal_ks_proves_joint = False\ncritic_lipschitz = True\nequilibrium_half = True",
     r"""check("T11 limits_from_synthetic", limits_from_synthetic, False)
check("T11 marginal_ks_proves_joint", marginal_ks_proves_joint, False)
check("T11 critic_lipschitz", critic_lipschitz, True)
check("T11 equilibrium_half", equilibrium_half, True)"""),
]
def build(kind: str):
    head = (f"# m37 Generative adversarial networks: {kind}\n\n"
            "Data: `offset_two_lines(4000, seed=1)`: amplifier offset (mV) from two fab lines (60 % / 40 %); "
            "`device_params(2000, seed=0)`: vth_mv and log10_ioff per die. "
            "Write your code in the cells marked `# YOUR CODE HERE`, then run the check cell below it. "
            "Tasks build on each other: run them in order.")
    cells = [md(head), code(SETUP_ASSIGN)]
    for text, blank, answer, chk in TASKS:
        cells += [md(text), code(answer if kind == "solution" else blank), code(chk)]
    cells.append(code("summary()"))
    return new_notebook(cells=cells, metadata=KERNEL)
def build_assets() -> None:
    """Train the lesson's NumPy and Keras GANs once and save snapshots for the page (no training on page reruns)."""
    import io
    import contextlib
    import linecache
    ns: dict = {"display": print}
    def run(src: str, name: str) -> None:
        # AutoGraph (tf.function with tf.range) needs the source: register it in linecache first.
        fn = f"<m37_{name}>"
        linecache.cache[fn] = (len(src), None, src.splitlines(True), fn)
        exec(compile(src, fn, "exec"), ns)
    with contextlib.redirect_stdout(io.StringIO()):
        exec(SETUP_LESSON.replace("use_style()", ""), ns)
    assert ns["GPUS"], "no GPU visible to TensorFlow: refusing to build assets on CPU silently"
    run(NP_CORE, "np_core")
    run(NP_RUNS, "np_runs")
    run(KERAS_GAN, "keras_gan")
    res1d = ns["res1d"]
    names = list(res1d)
    (OUT / "assets").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT / "assets" / "m37_assets.npz",
        np_names=np.array(names), np_steps=res1d[names[0]]["steps"],
        np_snaps=np.stack([res1d[k]["snaps"] for k in names]).astype("float32"),
        np_ks=np.stack([res1d[k]["ks"] for k in names]),
        np_gnorm=np.stack([res1d[k]["gnorm"] for k in names]).astype("float32"),
        gan_steps=np.array(ns["steps2d"]), gan_snaps=np.stack(ns["snaps2d"]).astype("float32"),
        gan_score=np.array(ns["score2d"]), gan_losses=np.array(ns["losses2d"]),
        gan_best_step=ns["best"][2], gan_seconds=ns["gan_seconds"])
    print("assets:", OUT / "assets" / "m37_assets.npz")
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
