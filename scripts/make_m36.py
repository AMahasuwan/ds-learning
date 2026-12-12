"""Generate the m36 autoencoders / VAE notebooks (lesson, assignment, solution) and the page assets.
Run: PATH=~/miniforge3/envs/ds_learning/bin:$PATH python scripts/make_m36.py   (add --no-assets to skip training)
Idempotent: overwrites the three notebooks and assets/m36_scores.npz in modules/b5_deep_learning/m36_autoencoders_vae/.
Follows the 8-part model template (course/module_template.md), same structure as make_m22.py.
"""
import os
import sys
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "modules" / "b5_deep_learning" / "m36_autoencoders_vae"
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}
def md(text: str):
    return new_markdown_cell(text.strip("\n"))
def code(text: str):
    return new_code_cell(text.strip("\n"))
# Shared model code: used by the lesson AND by make_assets(), so the page shows exactly the lesson's models.
MODELS = r"""
def dense_ae(p, k, hidden=(32, 16), noise_sd=0.0, seed=0):
    # undercomplete MLP autoencoder p -> 32 -> 16 -> k -> 16 -> 32 -> p (tanh), optional input noise (denoising AE)
    keras.utils.set_random_seed(seed)
    inp = keras.Input((p,))
    h = keras.layers.GaussianNoise(noise_sd)(inp) if noise_sd > 0 else inp
    for u in hidden:
        h = keras.layers.Dense(u, activation="tanh")(h)
    z = keras.layers.Dense(k, name="code")(h)
    h = z
    for u in hidden[::-1]:
        h = keras.layers.Dense(u, activation="tanh")(h)
    model = keras.Model(inp, keras.layers.Dense(p)(h))
    model.compile(keras.optimizers.Adam(3e-3), "mse")
    return model
class VAE(keras.Model):
    # Gaussian VAE: encoder -> (mu, log sigma^2), reparameterised z, decoder -> x mean; loss = -ELBO per die
    def __init__(self, p, k=2, hidden=(32, 16), sigma_x=0.1, beta=1.0, seed=0, **kw):
        super().__init__(**kw)
        keras.utils.set_random_seed(seed)
        self.k, self.sigma_x, self.beta = k, sigma_x, beta
        self.enc = keras.Sequential([keras.layers.Dense(u, activation="tanh") for u in hidden] + [keras.layers.Dense(2 * k)])
        self.dec = keras.Sequential([keras.layers.Dense(u, activation="tanh") for u in hidden[::-1]] + [keras.layers.Dense(p)])
        self.tracker = keras.metrics.Mean(name="loss")
        self.kl_tracker = keras.metrics.Mean(name="kl")
    def encode(self, x):
        h = self.enc(x)
        return h[:, :self.k], h[:, self.k:]
    def call(self, x):
        mu, _ = self.encode(x)
        return self.dec(mu)
    def losses_of(self, x, training=True):
        mu, logvar = self.encode(x)
        eps = tf.random.normal(tf.shape(mu))
        z = mu + tf.exp(0.5 * logvar) * eps                     # reparameterisation trick
        xhat = self.dec(z)
        rec = 0.5 * tf.reduce_sum(tf.square(x - xhat), 1) / self.sigma_x ** 2
        kl = 0.5 * tf.reduce_sum(tf.square(mu) + tf.exp(logvar) - 1.0 - logvar, 1)
        return rec, kl
    def train_step(self, data):
        x = data[0] if isinstance(data, tuple) else data
        with tf.GradientTape() as tape:
            rec, kl = self.losses_of(x)
            loss = tf.reduce_mean(rec + self.beta * kl)
        grads = tape.gradient(loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        self.tracker.update_state(loss)
        self.kl_tracker.update_state(tf.reduce_mean(kl))
        return {"loss": self.tracker.result(), "kl": self.kl_tracker.result()}
    @property
    def metrics(self):
        return [self.tracker, self.kl_tracker]
"""
SETUP_LESSON = r"""
import os
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")   # share the GPU with other notebooks
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.linalg import subspace_angles
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score
from sklearn.neighbors import LocalOutlierFactor
import tensorflow as tf
import keras
from dslearn.data_m35_m36 import ws_parametric_ae
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m36_autoencoders_vae")
use_style()
tf.config.experimental.enable_tensor_float_32_execution(False)   # exact float32 matmuls for the NumPy-vs-Keras checks
np.set_printoptions(precision=4, suppress=True)
pd.set_option("display.precision", 4)
gpus = tf.config.list_physical_devices("GPU")
print("TensorFlow", tf.__version__, "| GPUs:", gpus)
DEVICE = "/GPU:0" if gpus else "/CPU:0"
"""
LESSON = []
# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m36 Autoencoders & variational autoencoders (VAE): lesson
**Question the model answers:** *"What does a normal die look like, in all its tests at once, and how far is this die from anything the process normally produces?"*
An **autoencoder** (AE) is a network trained to copy its input to its output through a narrow **bottleneck** (the code $z$). To pass the copy through a 2-number code, it must learn the few hidden process factors behind the 12 tests. A die the AE cannot rebuild well (large **reconstruction error**) does not follow the learned structure: an anomaly candidate. A **variational autoencoder** (VAE) adds probability: the code is a distribution, the model is a generative model of the dies, and it is trained by maximising a lower bound (the ELBO) on the log-likelihood.
| Part | Content |
|---|---|
| 1 | How it thinks: compress and rebuild; a curved cloud that PCA cannot follow |
| 2 | The math: the AE objective; the linear AE spans the PCA subspace (m22); denoising AE; VAE: latent-variable model, ELBO derivation (two ways), reparameterisation trick, closed-form KL |
| 3 | Build it from scratch (NumPy): linear AE by gradient descent vs PCA; an MLP AE with hand backprop vs finite differences and `tf.GradientTape` on identical weights; KL and the reparameterisation gradient checked by Monte Carlo |
| 4 | Statistics: reconstruction error as a score, thresholds, the ELBO as a bound, posterior collapse |
| 5 | Data: scaling, clean training lots, size |
| 6 | Library: Keras AE, denoising AE, VAE (custom `train_step`), every parameter |
| 7 | Failure modes with checks: overcomplete identity, contamination, too-small code, posterior collapse, unscaled tests |
| 8 | Apply to WS parametric data: AE / DAE / VAE reconstruction error vs the m22 and m25 methods, graded assignment |
**Prerequisites:** m22 (PCA, SPE), m25 (isolation forest, LOF, Mahalanobis), m06 (KL divergence), m31 (backprop), m32 (Adam).
**References used in this module**
- Deep Learning (Goodfellow, Bengio & Courville) › Autoencoders › Undercomplete Autoencoders › p.519 (an undercomplete code forces salient features; a linear decoder with MSE spans the PCA subspace; too much capacity learns to copy without useful information).
- Deep Learning › Autoencoders › Regularized Autoencoders › p.520 (overcomplete codes copy the input unless regularised; the VAE as a latent-variable relative of the autoencoder), p.523 (denoising criterion $L(x, g(f(\tilde x)))$, eq. 14.9).
- Deep Learning › Autoencoders › Denoising Autoencoders › p.529-530 (Gaussian corruption $\mathcal N(\tilde x; x, \sigma^2 I)$ with squared error estimates the score; $g(f(x)) - x$ points toward higher density).
- Deep Learning › Deep Generative Models › Directed Generative Nets › p.713-714 (VAE properties: blurry reconstructions under Gaussian likelihood, unused latent dimensions; the importance-weighted bound; the VAE as a manifold learner).
"""),
code(SETUP_LESSON),
code(MODELS)]
# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks: compress and rebuild
Two hidden process factors drive 12 WS tests, partly through **curved** relations (a test depends on $u_1^2$, another on $\sin u_2$). The good dies therefore live near a curved 2-D surface inside the 12-D test space. PCA (m22) fits the best **flat** plane: it needs extra components for the bends, and a die can lie *inside* that plane but *off* the curved surface without PCA noticing. An autoencoder learns a curved surface: encoder $f$ maps a die to a 2-number code, decoder $g$ maps the code back; training makes $g(f(x)) \approx x$ for normal dies.
**Analogy:** describing a die to a colleague over the phone in two numbers. If the colleague can rebuild all 12 readings from them, the die is ordinary; if not, something about it is unusual.
"""),
code(r"""
df = ws_parametric_ae(seed=0)
TESTS = df.attrs["tests"]
X = df[TESTS].to_numpy()
train = (df["lot"] != "D").to_numpy()
mu_tr, sd_tr = X[train].mean(0), X[train].std(0, ddof=1)
Z = ((X - mu_tr) / sd_tr).astype("float32")            # standardise with the training lots only
otype = df["outlier_type"].to_numpy()
y_out = df["is_outlier"].to_numpy()
print(f"{len(df)} dies x {len(TESTS)} tests; training dies {train.sum()}; planted outliers:",
      pd.Series(otype[otype != 'none']).value_counts().to_dict())
fig, ax = new_figure("Two tests against hidden factor u1: a curved relation", "hidden factor u1", "standardised test", figsize=(8, 4))
for j, c in [(0, "C0"), (4, "C1")]:
    ax.scatter(df["u1"], Z[:, j], s=3, alpha=0.4, color=c, label=TESTS[j])
m = otype == "manifold"
ax.scatter(df["u1"][m], Z[m, 0], s=60, facecolors="none", edgecolors="k", label="planted 'manifold' dies (vref)")
ax.legend(fontsize=8)
plt.show()
""")]
# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math, step by step
### 2.1 The autoencoder objective
Encoder $f_\phi:\mathbb R^p\to\mathbb R^k$, decoder $g_\theta:\mathbb R^k\to\mathbb R^p$, $k < p$ (undercomplete). Minimise the mean squared reconstruction error over the $n$ training dies:
$$\mathcal L(\phi,\theta) = \frac1n\sum_{i=1}^n \|x_i - g_\theta(f_\phi(x_i))\|^2 .$$
Anomaly score of a die: $r(x) = \|x - g(f(x))\|^2$ (the non-linear analogue of PCA's SPE / $Q$).
### 2.2 The linear autoencoder is PCA
Take $f(x) = W_e^\top x$, $g(z) = W_d^\top z$ with $W_e\in\mathbb R^{p\times k}$, $W_d\in\mathbb R^{k\times p}$, on centred data $\tilde X$. The reconstruction is $\tilde X W_eW_d$, a matrix of **rank at most $k$**. By the Eckart-Young theorem the best rank-$k$ approximation of $\tilde X$ in squared error is the truncated SVD $U_k\Sigma_kV_k^\top = \tilde X V_kV_k^\top$, so at the optimum
$$W_eW_d = V_kV_k^\top,\qquad \min \frac{1}{n-1}\sum_i\|\tilde x_i - \hat x_i\|^2 = \sum_{j>k}\lambda_j \quad\text{(m22, 2.3)} .$$
The product is unique, the factors are not: $W_e \to W_eR$, $W_d\to R^{-1}W_d$ for any invertible $R$ gives the same reconstruction. So the linear AE learns the **same subspace** as PCA, but its code axes are an arbitrary basis of that subspace, not the ordered, orthogonal PCs. (Baldi & Hornik 1989: the squared-error surface of the linear AE has no local minima other than this one; all other critical points are saddles, so gradient descent finds it.) With non-linear $f$ and $g$ the AE can learn a curved surface: a non-linear generalisation of PCA (Goodfellow et al., p.519).
### 2.3 Denoising autoencoder (DAE)
Corrupt the input, $\tilde x = x + \varepsilon$, $\varepsilon\sim\mathcal N(0,\sigma^2 I)$, and ask for the **clean** output:
$$\mathcal L_{\text{DAE}} = \mathbb E_{x}\,\mathbb E_{\varepsilon}\,\|x - g(f(x+\varepsilon))\|^2 .$$
The network cannot copy (the input is noisy), so it must learn where the data lives: for small $\sigma$, $g(f(x)) - x \approx \sigma^2\nabla_x\log p(x)$, a vector pointing back toward high density (Goodfellow et al., p.529-530). In Keras this is just a `GaussianNoise` layer in front of the encoder (active only during training).
### 2.4 VAE: a latent-variable model
Generative story for one die: draw a code $z\sim p(z) = \mathcal N(0, I_k)$, then the tests $x\mid z\sim p_\theta(x\mid z) = \mathcal N(g_\theta(z), \sigma_x^2 I_p)$. The likelihood of a die needs an integral that has no closed form for a neural $g$:
$$p_\theta(x) = \int p_\theta(x\mid z)\,p(z)\,dz .$$
Introduce an **encoder** $q_\phi(z\mid x) = \mathcal N(\mu_\phi(x), \operatorname{diag}\sigma^2_\phi(x))$, an approximation of the true posterior $p_\theta(z\mid x)$.
### 2.5 The ELBO, derivation 1 (Jensen)
$$\log p_\theta(x) = \log\int q_\phi(z\mid x)\frac{p_\theta(x\mid z)p(z)}{q_\phi(z\mid x)}dz = \log\mathbb E_{q}\Big[\frac{p_\theta(x\mid z)p(z)}{q_\phi(z\mid x)}\Big] \ \ge\ \mathbb E_{q}\Big[\log\frac{p_\theta(x\mid z)p(z)}{q_\phi(z\mid x)}\Big]$$
because $\log$ is concave (Jensen). Split the last expectation:
$$\boxed{\ \text{ELBO}(x) = \underbrace{\mathbb E_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]}_{\text{reconstruction}} - \underbrace{D_{\text{KL}}\big(q_\phi(z\mid x)\,\|\,p(z)\big)}_{\text{stay close to the prior}}\ }$$
### 2.6 The ELBO, derivation 2 (the gap is a KL)
Use $p_\theta(x) = p_\theta(x\mid z)p(z)/p_\theta(z\mid x)$ for any $z$, take logs and the expectation under $q$:
$$\log p_\theta(x) = \mathbb E_q\Big[\log\frac{p_\theta(x\mid z)p(z)}{q(z\mid x)}\Big] + \mathbb E_q\Big[\log\frac{q(z\mid x)}{p_\theta(z\mid x)}\Big] = \text{ELBO}(x) + D_{\text{KL}}\big(q_\phi(z\mid x)\,\|\,p_\theta(z\mid x)\big).$$
The KL is $\ge 0$ (m06), so the ELBO is a lower bound, tight exactly when the encoder equals the true posterior. Maximising the ELBO over $\phi$ and $\theta$ both raises the likelihood and improves the posterior approximation.
### 2.7 The Gaussian reconstruction term is a scaled MSE
$\log\mathcal N(x; g(z), \sigma_x^2 I) = -\frac{\|x - g(z)\|^2}{2\sigma_x^2} - \frac p2\log(2\pi\sigma_x^2)$. The last term is a constant, so
$$-\text{ELBO}(x) = \frac{1}{2\sigma_x^2}\mathbb E_q\|x - g(z)\|^2 + D_{\text{KL}} + \text{const}.$$
$\sigma_x$ (the assumed test noise in standardised units) sets the balance between fitting and the prior: small $\sigma_x$ = sharp reconstructions, large = a blurry, prior-dominated model. A $\beta$-VAE multiplies the KL by $\beta$ instead, which is the same knob ($\beta = 2\sigma_x^2$ up to the overall scale).
### 2.8 The KL term in closed form
For $q = \mathcal N(\mu, \sigma^2)$ and $p = \mathcal N(0, 1)$ in one dimension:
$$D_{\text{KL}}(q\|p) = \mathbb E_q[\log q - \log p] = \mathbb E_q\Big[-\tfrac12\log(2\pi\sigma^2) - \tfrac{(z-\mu)^2}{2\sigma^2} + \tfrac12\log(2\pi) + \tfrac{z^2}{2}\Big].$$
With $\mathbb E_q[(z-\mu)^2] = \sigma^2$ and $\mathbb E_q[z^2] = \mu^2 + \sigma^2$:
$$D_{\text{KL}} = -\tfrac12\log\sigma^2 - \tfrac12 + \tfrac12(\mu^2+\sigma^2) = \tfrac12\big(\mu^2 + \sigma^2 - 1 - \log\sigma^2\big).$$
Independent dimensions add: $D_{\text{KL}} = \frac12\sum_{m=1}^k(\mu_m^2 + \sigma_m^2 - 1 - \log\sigma_m^2)$. It is 0 only for $\mu = 0, \sigma = 1$. The encoder outputs $\log\sigma^2$ (any real number) so $\sigma^2 = e^{\log\sigma^2}$ is always positive.
### 2.9 The reparameterisation trick
We need $\nabla_\phi\,\mathbb E_{q_\phi(z\mid x)}[h(z)]$ with $h(z) = \log p_\theta(x\mid z)$, but the distribution we average over depends on $\phi$, so we cannot simply push the gradient inside a sample. Write the sample as a deterministic function of $\phi$ and parameter-free noise:
$$z = \mu_\phi(x) + \sigma_\phi(x)\odot\varepsilon,\qquad \varepsilon\sim\mathcal N(0, I)\quad\Rightarrow\quad \nabla_\phi\,\mathbb E_q[h(z)] = \mathbb E_{\varepsilon}\big[\nabla_\phi\, h(\mu_\phi + \sigma_\phi\odot\varepsilon)\big].$$
Now the expectation is over a fixed distribution and ordinary backprop goes through $\mu$ and $\sigma$; one sample per die per step is an unbiased (and in practice low-variance) estimate. Example (checked in 3.4): $h(z) = z^2$ gives $\mathbb E[h] = \mu^2 + \sigma^2$, so $\partial/\partial\mu = 2\mu$ and $\partial/\partial\sigma = 2\sigma$; the reparameterised estimator is $\frac1S\sum_s 2(\mu + \sigma\varepsilon_s)$ and $\frac1S\sum_s 2(\mu+\sigma\varepsilon_s)\varepsilon_s$.
### 2.10 Anomaly scores from a VAE
Either the reconstruction error of the mean code, $\|x - g(\mu_\phi(x))\|^2$, or the full $-\text{ELBO}(x)$ (reconstruction plus how unusual the code is). A die with an ordinary code but a bad reconstruction is off the surface; a die with a far-out code is at the edge of the process.
""")]
# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy only), then match Keras
### 3.1 A linear autoencoder trained by gradient descent finds the PCA subspace
Full-batch gradient descent on $\mathcal L = \frac1n\|\tilde Z - \tilde Z W_eW_d\|_F^2$ with the gradients
$$\nabla_{W_d}\mathcal L = -\tfrac2n (\tilde ZW_e)^\top R,\qquad \nabla_{W_e}\mathcal L = -\tfrac2n \tilde Z^\top R\,W_d^\top,\qquad R = \tilde Z - \tilde ZW_eW_d .$$
"""),
code(r"""
Ztr = Z[train].astype(np.float64)
Zc = Ztr - Ztr.mean(0)
n, p = Zc.shape
k = 3
rng = np.random.default_rng(0)
We, Wd = 0.1 * rng.normal(size=(p, k)), 0.1 * rng.normal(size=(k, p))
lr, hist_lin = 0.05, []
for it in range(4000):
    H = Zc @ We
    R = Zc - H @ Wd
    gWd = -2 / n * H.T @ R
    gWe = -2 / n * Zc.T @ R @ Wd.T
    We -= lr * gWe
    Wd -= lr * gWd
    if it % 50 == 0:
        hist_lin.append((R ** 2).sum() / n)
pca = PCA().fit(Ztr)
lam = pca.explained_variance_
err_lin = ((Zc - Zc @ We @ Wd) ** 2).sum() / (n - 1)
ang = np.degrees(subspace_angles(Wd.T, pca.components_[:k].T))
print(f"linear AE error {err_lin:.5f} vs sum of discarded eigenvalues {lam[k:].sum():.5f}")
print("principal angles between the AE decoder rows and PC1-3 (deg):", ang.round(3))
check("linear AE error = sum of discarded PCA eigenvalues", err_lin, lam[k:].sum(), tol=1e-3)
check("linear AE spans the PCA subspace (largest angle < 1 deg)", bool(ang.max() < 1.0), True)
print("code axes are NOT the PCs: corr(code 1, PC1 score) =",
      np.corrcoef((Zc @ We)[:, 0], pca.transform(Ztr)[:, 0])[0, 1].round(3))
fig, ax = new_figure("Linear AE training curve", "iteration", "mean squared error per die", figsize=(7, 3.2))
ax.plot(np.arange(len(hist_lin)) * 50, hist_lin)
ax.axhline(lam[k:].sum() * (n - 1) / n, color="C1", ls="--", label="PCA optimum (sum of discarded eigenvalues)")
ax.set_yscale("log"); ax.legend()
plt.show()
"""),
md(r"""
### 3.2 An MLP autoencoder with hand-written backprop
Architecture $12 \to 8\ (\tanh) \to 2 \to 8\ (\tanh) \to 12$. Forward pass, loss $\mathcal L = \frac{1}{nB}\sum\|x - \hat x\|^2$ divided also by $p$ (Keras `"mse"` averages over the features too), and backprop layer by layer ($\tanh' = 1 - \tanh^2$, m31).
"""),
code(r"""
def init_ae(sizes, seed=0):
    r = np.random.default_rng(seed)
    return [(r.normal(0, np.sqrt(1 / a), (a, b)), r.normal(0, 0.1, b)) for a, b in zip(sizes[:-1], sizes[1:])]
ACT = ["tanh", "linear", "tanh", "linear"]              # activation after each Dense layer
def ae_forward(x, params):
    cache = [x]
    h = x
    for (W, b), act in zip(params, ACT):
        h = h @ W + b
        if act == "tanh":
            h = np.tanh(h)
        cache.append(h)
    return h, cache
def ae_loss_grad(x, params):
    xhat, cache = ae_forward(x, params)
    B, P = x.shape
    loss = ((xhat - x) ** 2).mean()
    g = 2 * (xhat - x) / (B * P)                        # dL/dxhat
    grads = [None] * len(params)
    for li in range(len(params) - 1, -1, -1):
        W, b = params[li]
        if ACT[li] == "tanh":
            g = g * (1 - cache[li + 1] ** 2)            # through tanh
        grads[li] = (cache[li].T @ g, g.sum(0))
        g = g @ W.T                                     # to the previous layer
    return loss, grads
params = init_ae([12, 8, 2, 8, 12], seed=1)
xb = Ztr[:64]
loss0, grads = ae_loss_grad(xb, params)
def fd(li, which, idx, eps=1e-6):
    P1 = [(W.copy(), b.copy()) for W, b in params]
    P2 = [(W.copy(), b.copy()) for W, b in params]
    P1[li][which][idx] += eps
    P2[li][which][idx] -= eps
    return (ae_loss_grad(xb, P1)[0] - ae_loss_grad(xb, P2)[0]) / (2 * eps)
rels = []
for li in range(4):
    for which in (0, 1):
        arr = grads[li][which]
        for idx in list(np.ndindex(arr.shape))[:: max(1, arr.size // 6)]:
            num = fd(li, which, idx)
            rels.append(abs(num - arr[idx]) / max(1e-8, abs(num) + abs(arr[idx])))
print(f"finite-difference check on {len(rels)} weights: max relative error {max(rels):.2e}")
check("hand backprop = finite differences", bool(max(rels) < 1e-6), True)
"""),
code(r"""
inp = keras.Input((12,))
h = inp
for u, act in zip([8, 2, 8, 12], ACT):
    h = keras.layers.Dense(u, activation=None if act == "linear" else act)(h)
kae = keras.Model(inp, h)
kae.set_weights([a.astype("float32") for W, b in params for a in (W, b)])
xb32 = xb.astype("float32")
out_err = np.abs(kae(xb32).numpy() - ae_forward(xb, params)[0]).max()
with tf.GradientTape() as tape:
    l_k = keras.losses.MeanSquaredError()(xb32, kae(xb32))
g_k = tape.gradient(l_k, kae.trainable_weights)
ours = [a for W, b in grads for a in (W, b)]
grad_err = max(np.abs(gk.numpy() - go).max() / np.abs(go).max() for gk, go in zip(g_k, ours))
print(f"Keras vs NumPy (identical weights): output max |diff| {out_err:.2e}, gradient max relative diff {grad_err:.2e}")
check("AE forward pass = Keras", bool(out_err < 1e-5), True)
check("AE gradients = tf.GradientTape", bool(grad_err < 1e-4), True)
check("loss = Keras mse", float(l_k.numpy()), loss0, tol=1e-5)
"""),
md(r"""
### 3.3 The KL term: closed form vs Monte Carlo, and NumPy vs the TensorFlow loss of our VAE class
"""),
code(r"""
def kl_gauss(mu, logvar):
    return 0.5 * np.sum(mu ** 2 + np.exp(logvar) - 1.0 - logvar, axis=-1)
r = np.random.default_rng(5)
mu_t, logvar_t = np.array([0.8, -0.3]), np.log(np.array([0.5, 1.7]))
z_s = mu_t + np.exp(0.5 * logvar_t) * r.normal(size=(400000, 2))
log_q = -0.5 * (((z_s - mu_t) ** 2) / np.exp(logvar_t) + logvar_t + np.log(2 * np.pi)).sum(1)
log_p = -0.5 * (z_s ** 2 + np.log(2 * np.pi)).sum(1)
kl_mc = (log_q - log_p).mean()
print(f"KL closed form {kl_gauss(mu_t, logvar_t):.5f}  Monte Carlo (400k samples) {kl_mc:.5f}")
check("closed-form KL = Monte Carlo estimate", kl_mc, kl_gauss(mu_t, logvar_t), tol=0.01)
check("KL is 0 for the prior itself", float(kl_gauss(np.zeros(2), np.zeros(2))), 0.0, tol=1e-12)
vae_probe = VAE(12, k=2)
vae_probe(Z[:4])
mu_k, lv_k = [t.numpy() for t in vae_probe.encode(Z[:64])]
_, kl_tf = vae_probe.losses_of(Z[:64])
check_array("KL in the Keras VAE loss = NumPy closed form", kl_tf.numpy(), kl_gauss(mu_k.astype(float), lv_k.astype(float)), tol=1e-5)
"""),
md(r"""
### 3.4 The reparameterisation gradient
Estimate $\partial\,\mathbb E[z^2]/\partial\mu$ and $\partial\,\mathbb E[z^2]/\partial\sigma$ by sampling $\varepsilon$ and differentiating through $z = \mu + \sigma\varepsilon$, by hand and with `tf.GradientTape`. Truth: $2\mu$ and $2\sigma$.
"""),
code(r"""
mu0, s0 = 0.7, 1.3
eps = np.random.default_rng(6).normal(size=200000)
z0 = mu0 + s0 * eps
g_mu_hand, g_s_hand = np.mean(2 * z0), np.mean(2 * z0 * eps)
mu_v, s_v = tf.Variable(mu0, dtype=tf.float64), tf.Variable(s0, dtype=tf.float64)
with tf.GradientTape() as tape:
    obj = tf.reduce_mean(tf.square(mu_v + s_v * eps))
g_mu_tf, g_s_tf = [g.numpy() for g in tape.gradient(obj, [mu_v, s_v])]
print(f"d/dmu: hand {g_mu_hand:.4f}  tape {g_mu_tf:.4f}  truth {2 * mu0:.4f};  d/dsigma: hand {g_s_hand:.4f}  tape {g_s_tf:.4f}  truth {2 * s0:.4f}")
check("reparameterised d/dmu = 2 mu", g_mu_hand, 2 * mu0, tol=0.01)
check("reparameterised d/dsigma = 2 sigma", g_s_hand, 2 * s0, tol=0.01)
check("hand estimator = tf.GradientTape (same eps)", g_s_hand, float(g_s_tf), tol=1e-9)
""")]
# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. The statistics behind it
### 4.1 Reconstruction error as a score, and its threshold
The score $r(x) = \|x - g(f(x))\|^2$ has no textbook distribution (unlike PCA's $Q$ with its Jackson-Mudholkar limit). Set the threshold **empirically**: the $1-\alpha$ quantile of the scores of clean training dies (or better, of a held-out clean set, because training dies are reconstructed slightly better than new ones). The false-alarm rate is then about $\alpha$ by construction; check it on a clean lot that was not used for training.
### 4.2 What the AE captures that PCA does not
With $k$ codes, PCA's residual is orthogonal to a flat $k$-plane; the AE's residual is the distance to a curved $k$-surface. A die that sits inside the flat plane but off the surface (our `manifold` dies) has a small $Q$ but a large AE error. The price: no closed-form limits, training noise (refit with another seed and compare), and capacity to tune.
### 4.3 The ELBO as a bound and as a score
$-\text{ELBO}(x) \ge -\log p(x)$: a die with a large $-$ELBO is unlikely under the model, up to the gap $D_{\text{KL}}(q\|p(z\mid x))$. The KL part per latent dimension tells you which code dimensions are used: a dimension with KL $\approx 0$ for every die is **collapsed** (the decoder ignores it; Goodfellow et al. p.713 note that VAEs often use only a subset of the dimensions of $z$).
### 4.4 Randomness
Two AEs trained from different seeds give different codes (any rotation or warp of the code space is equally good), but similar reconstruction errors. Compare scores, not codes, across refits.
""")]
# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data: what an autoencoder needs
| Topic | What to do | Why |
|---|---|---|
| Types | numeric tests; log-transform leakage-type tests first | MSE assumes roughly symmetric errors |
| Scaling | standardise every test with the training-lot mean and sd | otherwise the test with the largest units dominates the MSE (same as PCA) |
| Training set | known-good lots, gross tester errors removed; a few unknown outliers are tolerable | the AE learns to rebuild whatever it sees, including excursions |
| Missing values | impute with the training median, or mask the loss | the network cannot take NaN |
| Size | thousands of dies for a 12-test AE; more tests need more dies or a smaller network | small data + big network = memorises (val loss rises) |
| Validation | hold out a clean lot; early stopping on its reconstruction loss | thresholds from training scores are optimistic |
| Code size $k$ | start at the PCA parallel-analysis number (m22), then try $k-1$, $k+1$ | too large = copies anomalies too; too small = normal dies reconstruct badly |
""")]
# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library versions: Keras
### 6.1 The models (code cell above `dense_ae` and `VAE`)
| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `k` (code size) | numbers in the bottleneck | number of hidden process factors (here 2) | the bottleneck is what forces learning |
| `hidden` | widths of the encoder layers (decoder mirrors them) | (32, 16) for 10-50 tests | 2-3x the number of tests is enough for smooth bends |
| activation | non-linearity | `tanh` (smooth surfaces); `relu` for big networks | tanh gives smooth reconstructions on small tabular data |
| `noise_sd` | sd of the `GaussianNoise` corruption (denoising AE), in standardised units | 0.1-0.3 | about the test repeatability: too large blurs real structure |
| optimizer | `Adam(learning_rate=3e-3)` | 1e-3 to 3e-3 | standard for small MLPs (m32) |
| `epochs`, `batch_size` | passes over the data, dies per update | 100-200, 64-128 | watch the validation loss; use `EarlyStopping` in production |
| `sigma_x` (VAE) | assumed test noise in standardised units | the repeatability of the tests (about 0.1 here) | sets the weight of the reconstruction vs the KL term (2.7) |
| `beta` (VAE) | weight of the KL term | 1 | > 1 smoother but blurrier, risk of collapse; < 1 closer to a plain AE |
`GaussianNoise` is only active when `training=True`, so `model.predict` reconstructs the clean input. The VAE overrides `train_step` because its loss needs the sampled code; `call` returns the reconstruction of the mean code, so `predict` gives a deterministic score.
### 6.2 Train the three models on the GPU
"""),
code(r"""
Ztr32 = Z[train]
fits = {}
with tf.device(DEVICE):
    ae = dense_ae(12, 2, seed=0)
    fits["AE"] = ae.fit(Ztr32, Ztr32, epochs=120, batch_size=128, verbose=0).history["loss"]
    dae = dense_ae(12, 2, noise_sd=0.2, seed=0)
    fits["DAE"] = dae.fit(Ztr32, Ztr32, epochs=120, batch_size=128, verbose=0).history["loss"]
    vae = VAE(12, k=2, sigma_x=0.1, beta=1.0, seed=0)
    vae.compile(keras.optimizers.Adam(3e-3))
    hv = vae.fit(Ztr32, epochs=120, batch_size=128, verbose=0).history
w0 = ae.trainable_weights[0]
print("trained on device:", getattr(w0, "value", w0).device)
def recon_err(model, Zm):
    return ((Zm - model.predict(Zm, verbose=0)) ** 2).sum(1)
r_ae, r_dae, r_vae = recon_err(ae, Z), recon_err(dae, Z), recon_err(vae, Z)
mu_v_, lv_v_ = [t.numpy() for t in vae.encode(Z)]
kl_dim = 0.5 * (mu_v_ ** 2 + np.exp(lv_v_) - 1 - lv_v_).mean(0)
print("final training MSE per test: AE %.4f, DAE %.4f;  VAE loss %.2f, mean KL %.2f" % (fits["AE"][-1], fits["DAE"][-1], hv["loss"][-1], hv["kl"][-1]))
print("VAE mean KL per latent dimension:", kl_dim.round(3), "(both > 0: no collapse)")
check("AE reconstructs the clean training dies well (MSE per test < 0.1)", bool(fits["AE"][-1] < 0.1), True)
check("VAE uses both latent dimensions", bool(kl_dim.min() > 0.1), True)
""")]
# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes, each with a check you can run
| Failure | Symptom | Check |
|---|---|---|
| Overcomplete / too much capacity | everything reconstructs, anomalies too | score AP falls when $k$ grows (7.1) |
| Contaminated training lots | the excursion is learned as normal | train with and without a suspect lot; compare its scores |
| Code too small | normal dies have large errors, many false alarms | reconstruction MSE vs $k$ (elbow) |
| Unscaled tests | the score is one test's units | per-test contribution of the score |
| Posterior collapse (VAE) | KL per dimension $\approx 0$, VAE = average die | KL per dimension (6.2), lower $\beta$ (7.2) |
| Threshold from training scores | false-alarm rate higher than planned on new lots | alarm rate on a clean held-out lot |
| Training randomness | scores change after a refit | refit with 2-3 seeds; average or check the rank correlation |
### 7.1 Too much capacity: a 12-unit code learns the identity
"""),
code(r"""
with tf.device(DEVICE):
    ae12 = dense_ae(12, 12, seed=0)
    ae12.fit(Ztr32, Ztr32, epochs=120, batch_size=128, verbose=0)
r12 = recon_err(ae12, Z)
ap2, ap12 = average_precision_score(y_out, r_ae), average_precision_score(y_out, r12)
print(f"average precision of the reconstruction error: k = 2: {ap2:.3f},  k = 12: {ap12:.3f}")
check("an overcomplete code loses most of the anomaly signal", bool(ap12 < ap2), True)
"""),
md(r"""
### 7.2 Posterior collapse with a large $\beta$
"""),
code(r"""
with tf.device(DEVICE):
    vae_b = VAE(12, k=2, sigma_x=0.1, beta=200.0, seed=0)
    vae_b.compile(keras.optimizers.Adam(3e-3))
    vae_b.fit(Ztr32, epochs=60, batch_size=128, verbose=0)
mb, lb = [t.numpy() for t in vae_b.encode(Z)]
kl_b = 0.5 * (mb ** 2 + np.exp(lb) - 1 - lb).mean(0)
print("beta = 200: KL per latent dimension", kl_b.round(3), " vs beta = 1:", kl_dim.round(3))
print("reconstruction MSE per test: beta = 200 %.3f vs beta = 1 %.3f" % (recon_err(vae_b, Z[train]).mean() / 12, r_vae[train].mean() / 12))
check("a large beta squeezes the code toward the prior (less KL used)", bool(kl_b.sum() < kl_dim.sum()), True)
""")]
# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to WS parametric data: AE / DAE / VAE vs the m22 and m25 methods
Every method scores all 3000 dies; it was fitted on lots A-C (which contain unknown planted outliers, like real production). The threshold of each method = 99 % quantile of its scores on the **non-outlier** lot-D dies (a held-out clean reference, so the false-alarm rate is about 1 % for every method). We report the average precision (AP, threshold-free, m25) and the share of each outlier type caught at that threshold.
"""),
code(r"""
pca3 = PCA(3).fit(Ztr)                                   # m22: k = 3 PCs (the scree / parallel-analysis choice)
R3 = Z - pca3.inverse_transform(pca3.transform(Z))
Ci = np.linalg.inv(np.cov(Ztr, rowvar=False))
Zc_all = Z - Ztr.mean(0)
scores = {
    "PCA SPE (k=3, m22)": (R3 ** 2).sum(1),
    "Mahalanobis (m25)": np.einsum("ij,jk,ik->i", Zc_all, Ci, Zc_all),
    "Isolation forest (m25)": -IsolationForest(n_estimators=200, random_state=0).fit(Ztr).score_samples(Z),
    "LOF k=20 (m25)": -LocalOutlierFactor(n_neighbors=20, novelty=True).fit(Ztr).score_samples(Z),
    "AE recon (k=2)": r_ae,
    "DAE recon (k=2)": r_dae,
    "VAE recon (k=2)": r_vae,
}
ref = (~train) & (y_out == 0)
rows = []
for name, s in scores.items():
    thr = np.quantile(s[ref], 0.99)
    row = {"method": name, "AP": average_precision_score(y_out, s), "false alarm (clean A-C)": (s[train & (y_out == 0)] > thr).mean()}
    for t in ["tail", "corr", "manifold"]:
        row[f"caught {t}"] = (s[otype == t] > thr).mean()
    rows.append(row)
res = pd.DataFrame(rows).set_index("method")
display(res.round(3))
check("AE beats PCA SPE on the curved 'manifold' dies", bool(res.loc["AE recon (k=2)", "caught manifold"] > res.loc["PCA SPE (k=3, m22)", "caught manifold"]), True)
check("AE average precision > PCA SPE", bool(res.loc["AE recon (k=2)", "AP"] > res.loc["PCA SPE (k=3, m22)", "AP"]), True)
"""),
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
die = np.arange(len(Z))
for ax_, (name, s) in zip(axes, [("PCA SPE (k=3, m22)", scores["PCA SPE (k=3, m22)"]), ("AE recon (k=2)", r_ae)]):
    thr = np.quantile(s[ref], 0.99)
    ax_.scatter(die[otype == "none"], s[otype == "none"], s=3, color="grey", alpha=0.4, label="normal")
    for t, c, mk in [("tail", "C1", "^"), ("corr", "C2", "s"), ("manifold", "C3", "D")]:
        ax_.scatter(die[otype == t], s[otype == t], s=40, color=c, marker=mk, edgecolors="k", label=t)
    ax_.axhline(thr, color="r", ls="--", label="99 % threshold")
    ax_.set(yscale="log", title=name, xlabel="die index", ylabel="score")
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.show()
i_m = int(np.flatnonzero(otype == "manifold")[0])
contrib = (Z[i_m] - ae.predict(Z[i_m:i_m + 1], verbose=0)[0]) ** 2
print(f"die {i_m} (manifold): AE score {r_ae[i_m]:.2f}; top-3 tests:", [(TESTS[j], round(float(contrib[j]), 2)) for j in np.argsort(-contrib)[:3]])
"""),
md(r"""
**Reading the result.**
- `tail` dies (one test moved 6-8 sd on its own) and `corr` dies (two tests pushed against their correlation) break the joint pattern of the tests: every reconstruction / distance method catches them. They are **not** extreme per test: the curved $u_1^2$ terms give normal dies heavy tails up to about 9 sd, so a univariate limit would miss many of them.
- `manifold` dies sit **inside** the flat 3-PC plane (their value along every PC is ordinary), so PCA SPE and Mahalanobis catch none of them; the 2-code AE / DAE / VAE learned the curved surface and catch about a quarter of them at a 1 % false-alarm rate (and rank them higher: the AP rises from 0.56 to 0.71).
- LOF (m25) also does well here: with 2250 training dies in 12 dimensions, local density is well estimated. The AE's advantages appear when the test count grows (LOF's distances lose contrast in high dimensions, m13) and when you want per-test contributions (which tests could not be rebuilt) and a model that scores new dies in microseconds.
- The isolation forest, with axis-parallel random splits, is weak on this strongly correlated, curved data: it isolates the extreme corners of the heavy-tailed normal cloud as easily as the outliers (the planted dies land at the 50th-90th percentile of its scores).
**What this result does and does not support.** It supports "on this 12-test table with a curved 2-factor structure, a 2-code AE trained on lots A-C finds correlation-breaking and off-surface dies that a 3-PC SPE model misses, at a 1 % false-alarm rate set on a clean held-out lot". It does **not** support: that AEs beat LOF in general, the same thresholds on another product or test program, or reading the code dimensions as named physical factors (they are an arbitrary warp of the factors, 4.4).
### Summary
- AE: minimise $\|x - g(f(x))\|^2$ through a bottleneck; the score is the reconstruction error (non-linear SPE).
- A linear AE learns the PCA subspace (Eckart-Young), not the PCs themselves.
- DAE: rebuild the clean input from a noisy copy; learns where the data lives.
- VAE: maximise $\text{ELBO} = \mathbb E_q[\log p(x\mid z)] - D_{\text{KL}}(q(z\mid x)\|p(z))$, with $D_{\text{KL}} = \frac12\sum(\mu^2 + \sigma^2 - 1 - \log\sigma^2)$ and $z = \mu + \sigma\varepsilon$.
- Thresholds are empirical quantiles on a clean held-out lot; check capacity, contamination and collapse.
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
from scipy.linalg import subspace_angles
from sklearn.decomposition import PCA
from dslearn.data_m35_m36 import ws_parametric_ae
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m36_autoencoders_vae")
tf.config.experimental.enable_tensor_float_32_execution(False)
print("GPUs:", tf.config.list_physical_devices("GPU"))
df = ws_parametric_ae(seed=2)
TESTS = df.attrs["tests"]
X = df[TESTS].to_numpy()
train = (df["lot"] != "D").to_numpy()
otype = df["outlier_type"].to_numpy()
print(X.shape, "training dies:", train.sum())
"""
TASKS = [
    (r"""**Task 1 (standardise with the training lots).** Store `Z = (X - mean) / sd` for **all** dies, with the column means and sample sds (`ddof=1`) of `X[train]`.""",
     "Z = None  # YOUR CODE HERE",
     "Z = (X - X[train].mean(0)) / X[train].std(0, ddof=1)",
     r"""_Z = (X - X[train].mean(0)) / X[train].std(0, ddof=1)
check_array("T1 Z", Z, _Z, tol=1e-9)"""),
    (r"""**Task 2 (PCA reconstruction error = linear AE optimum).** Write `pca_recon_error(Ztr, k)` returning the mean squared reconstruction error $\frac{1}{n-1}\sum_i\|\tilde z_i - \hat z_i\|^2$ of the centred training data with the top-`k` PCs (use `np.linalg.svd`). It must equal the sum of the discarded eigenvalues.""",
     "def pca_recon_error(Ztr, k):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def pca_recon_error(Ztr, k):\n    Zc = Ztr - Ztr.mean(0)\n    _, _, Vt = np.linalg.svd(Zc, full_matrices=False)\n    P = Vt[:k].T\n    return float(((Zc - Zc @ P @ P.T) ** 2).sum() / (len(Zc) - 1))",
     r"""_ev = PCA().fit(_Z[train]).explained_variance_
check_function("T2 pca_recon_error", pca_recon_error, [((_Z[train], 1), _ev[1:].sum()), ((_Z[train], 3), _ev[3:].sum())], tol=1e-8)"""),
    (r"""**Task 3 (subspace angle).** Write `max_angle_deg(A, B)` = the largest principal angle (degrees) between the column spaces of `A` and `B` (both $p\times k$): orthonormalise each with `np.linalg.qr`, take the singular values $s$ of $Q_A^\top Q_B$, angle = $\arccos(\min s)$. Clip to [0, 1] first.""",
     "def max_angle_deg(A, B):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def max_angle_deg(A, B):\n    Qa, _ = np.linalg.qr(A)\n    Qb, _ = np.linalg.qr(B)\n    s = np.linalg.svd(Qa.T @ Qb, compute_uv=False)\n    return float(np.degrees(np.arccos(np.clip(s.min(), 0.0, 1.0))))",
     r"""_r = np.random.default_rng(0)
_A, _B = _r.normal(size=(12, 3)), _r.normal(size=(12, 3))
check_function("T3 max_angle_deg", max_angle_deg, [((_A, _B), float(np.degrees(subspace_angles(_A, _B).max()))),
                                                     ((_A, _A @ _r.normal(size=(3, 3))), 0.0)], tol=1e-5)"""),
    (r"""**Task 4 (MLP AE forward pass).** Write `ae_forward(x, params)` for `params = [(W1, b1), (W2, b2), (W3, b3), (W4, b4)]` with activations tanh, linear, tanh, linear (12 -> 8 -> 2 -> 8 -> 12). Return the reconstruction.""",
     "def ae_forward(x, params):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def ae_forward(x, params):\n    h = x\n    for (W, b), act in zip(params, ['tanh', 'linear', 'tanh', 'linear']):\n        h = h @ W + b\n        if act == 'tanh':\n            h = np.tanh(h)\n    return h",
     r"""keras.utils.set_random_seed(4)
_inp = keras.Input((12,)); _h = _inp
for _u, _a in zip([8, 2, 8, 12], ["tanh", None, "tanh", None]):
    _h = keras.layers.Dense(_u, activation=_a)(_h)
_kae = keras.Model(_inp, _h)
_w = _kae.get_weights()
_params = [(_w[i].astype(float), _w[i + 1].astype(float)) for i in range(0, 8, 2)]
_xb = _Z[:32].astype("float32")
check_array("T4 ae_forward = Keras (same weights)", ae_forward(_xb.astype(float), _params), _kae(_xb).numpy(), tol=1e-5)"""),
    (r"""**Task 5 (AE gradient of the last layer).** For the loss $\mathcal L = \operatorname{mean}((\hat x - x)^2)$ over all $B\times 12$ entries, write `last_layer_grads(x, params)` returning `(dW4, db4)`. Hint: $\partial\mathcal L/\partial\hat x = 2(\hat x - x)/(12B)$ and $\hat x = h_3W_4 + b_4$ where $h_3$ is the output of the third layer.""",
     "def last_layer_grads(x, params):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def last_layer_grads(x, params):\n    h = x\n    for (W, b), act in zip(params[:3], ['tanh', 'linear', 'tanh']):\n        h = h @ W + b\n        if act == 'tanh':\n            h = np.tanh(h)\n    xhat = h @ params[3][0] + params[3][1]\n    g = 2 * (xhat - x) / x.size\n    return h.T @ g, g.sum(0)",
     r"""with tf.GradientTape() as _tape:
    _l = keras.losses.MeanSquaredError()(_xb, _kae(_xb))
_g = _tape.gradient(_l, _kae.trainable_weights)
_dW4, _db4 = last_layer_grads(_xb.astype(float), _params)
check_array("T5 dW4 = tf.GradientTape", _dW4, _g[6].numpy(), tol=1e-5)
check_array("T5 db4 = tf.GradientTape", _db4, _g[7].numpy(), tol=1e-5)"""),
    (r"""**Task 6 (closed-form KL).** Write `kl_gauss(mu, logvar)` = $\frac12\sum_m(\mu_m^2 + e^{\log\sigma_m^2} - 1 - \log\sigma_m^2)$ summed over the **last** axis.""",
     "def kl_gauss(mu, logvar):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def kl_gauss(mu, logvar):\n    mu, logvar = np.asarray(mu, float), np.asarray(logvar, float)\n    return 0.5 * np.sum(mu ** 2 + np.exp(logvar) - 1.0 - logvar, axis=-1)",
     r"""check_function("T6 kl_gauss", kl_gauss, [((np.zeros(2), np.zeros(2)), 0.0), ((np.array([1.0]), np.array([0.0])), 0.5),
                                       ((np.array([0.0]), np.array([np.log(2.0)])), 0.5 * (2 - 1 - np.log(2.0))),
                                       ((np.array([[0.5, -1.0], [0.0, 0.0]]), np.array([[0.2, -0.3], [0.0, 0.0]])),
                                        np.array([0.5 * (0.25 + np.exp(0.2) - 1 - 0.2 + 1 + np.exp(-0.3) - 1 + 0.3), 0.0]))], tol=1e-9)"""),
    (r"""**Task 7 (Monte Carlo KL).** With `rng = np.random.default_rng(1)`, `eps = rng.normal(size=(300000, 1))`, $\mu = 0.6$, $\sigma^2 = 0.4$: draw $z = \mu + \sigma\varepsilon$ and store `kl_mc` = the mean of $\log q(z) - \log p(z)$ with $q = \mathcal N(\mu, \sigma^2)$, $p = \mathcal N(0,1)$.""",
     "kl_mc = None  # YOUR CODE HERE",
     "rng = np.random.default_rng(1)\neps = rng.normal(size=(300000, 1))\n_m, _v = 0.6, 0.4\nz = _m + np.sqrt(_v) * eps\nlog_q = -0.5 * ((z - _m) ** 2 / _v + np.log(2 * np.pi * _v))\nlog_p = -0.5 * (z ** 2 + np.log(2 * np.pi))\nkl_mc = float((log_q - log_p).mean())",
     r"""_e = np.random.default_rng(1).normal(size=(300000, 1)); _zz = 0.6 + np.sqrt(0.4) * _e
_mc = float((-0.5 * ((_zz - 0.6) ** 2 / 0.4 + np.log(2 * np.pi * 0.4)) + 0.5 * (_zz ** 2 + np.log(2 * np.pi))).mean())
check("T7 kl_mc", kl_mc, _mc, tol=1e-9)
check("T7 kl_mc agrees with the closed form", kl_mc, 0.5 * (0.36 + 0.4 - 1 - np.log(0.4)), tol=0.01)"""),
    (r"""**Task 8 (reparameterisation trick).** Write `reparam(mu, logvar, eps)` = $\mu + e^{\frac12\log\sigma^2}\varepsilon$. Then, with `eps = np.random.default_rng(2).normal(size=200000)`, $\mu = -0.4$, $\log\sigma^2 = \log 1.5$, store `g_mu` = the reparameterised Monte Carlo estimate of $\partial\,\mathbb E[z^2]/\partial\mu$ (the mean of $2z$).""",
     "def reparam(mu, logvar, eps):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\ng_mu = None",
     "def reparam(mu, logvar, eps):\n    return mu + np.exp(0.5 * logvar) * eps\n\n\n_eps = np.random.default_rng(2).normal(size=200000)\ng_mu = float(np.mean(2 * reparam(-0.4, np.log(1.5), _eps)))",
     r"""check_function("T8 reparam", reparam, [((0.0, 0.0, 1.0), 1.0), ((1.0, np.log(4.0), -0.5), 0.0), ((np.array([0.5, -1.0]), np.zeros(2), np.array([2.0, 0.0])), np.array([2.5, -1.0]))], tol=1e-9)
_ee = np.random.default_rng(2).normal(size=200000)
check("T8 g_mu", g_mu, float(np.mean(2 * (-0.4 + np.sqrt(1.5) * _ee))), tol=1e-9)
check("T8 g_mu is close to 2 mu", g_mu, -0.8, tol=0.02)"""),
    (r"""**Task 9 (negative ELBO per die).** Write `neg_elbo(x, xhat, mu, logvar, sigma_x)` = $\frac{\|x - \hat x\|^2}{2\sigma_x^2} + \frac p2\log(2\pi\sigma_x^2) + D_{\text{KL}}$ per row (use your `kl_gauss`), where $p$ = number of columns of `x`.""",
     "def neg_elbo(x, xhat, mu, logvar, sigma_x):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def neg_elbo(x, xhat, mu, logvar, sigma_x):\n    p = x.shape[-1]\n    rec = ((x - xhat) ** 2).sum(-1) / (2 * sigma_x ** 2) + 0.5 * p * np.log(2 * np.pi * sigma_x ** 2)\n    return rec + kl_gauss(mu, logvar)",
     r"""_x = np.array([[0.0, 1.0], [1.0, 1.0]]); _xh = np.array([[0.1, 0.9], [1.0, 1.0]])
_mu = np.array([[0.5], [0.0]]); _lv = np.array([[0.0], [0.0]])
_exp = np.array([0.02 / 0.02 + np.log(2 * np.pi * 0.01) + 0.125, np.log(2 * np.pi * 0.01)])
check_array("T9 neg_elbo", neg_elbo(_x, _xh, _mu, _lv, 0.1), _exp, tol=1e-9)"""),
    (r"""**Task 10 (threshold and recall of a reconstruction score).** Using `pca3 = PCA(3).fit(Z[train])`, compute the SPE score `spe` of every die (squared residual after `inverse_transform(transform(Z))`). Store `thr` = the 99 % quantile of `spe` on the clean lot-D dies (`(~train) & (otype == "none")`), and `recall` = a dict with the share of `"tail"`, `"corr"` and `"manifold"` dies whose `spe > thr`.""",
     "spe = None  # YOUR CODE HERE\nthr = None\nrecall = None",
     "pca3 = PCA(3).fit(Z[train])\nspe = ((Z - pca3.inverse_transform(pca3.transform(Z))) ** 2).sum(1)\nthr = float(np.quantile(spe[(~train) & (otype == 'none')], 0.99))\nrecall = {t: float((spe[otype == t] > thr).mean()) for t in ['tail', 'corr', 'manifold']}",
     r"""_p3 = PCA(3).fit(_Z[train])
_spe = ((_Z - _p3.inverse_transform(_p3.transform(_Z))) ** 2).sum(1)
_thr = float(np.quantile(_spe[(~train) & (otype == "none")], 0.99))
check_array("T10 spe", spe, _spe, tol=1e-8)
check("T10 thr", thr, _thr, tol=1e-9)
for _t in ["tail", "corr", "manifold"]:
    check(f"T10 recall[{_t}]", recall[_t], float((_spe[otype == _t] > _thr).mean()), tol=1e-9)
check("T10 a flat PCA model misses most off-surface dies", bool(recall["manifold"] < 0.5), True)"""),
    (r"""**Task 11 (interpretation).** Answer with `True` / `False`:
- `linear_ae_equals_pcs`: does a linear AE learn the individual principal components (ordered, orthogonal) rather than just their subspace?
- `bigger_code_better_detector`: does a larger code size always give a better anomaly detector?
- `elbo_lower_bound`: is the ELBO a lower bound on $\log p(x)$?
- `reparam_needed_for_backprop`: is the reparameterisation trick what lets gradients flow from the sampled code back into the encoder?""",
     "linear_ae_equals_pcs = None  # YOUR CODE HERE\nbigger_code_better_detector = None\nelbo_lower_bound = None\nreparam_needed_for_backprop = None",
     "linear_ae_equals_pcs = False\nbigger_code_better_detector = False\nelbo_lower_bound = True\nreparam_needed_for_backprop = True",
     r"""check("T11 linear_ae_equals_pcs", linear_ae_equals_pcs, False)
check("T11 bigger_code_better_detector", bigger_code_better_detector, False)
check("T11 elbo_lower_bound", elbo_lower_bound, True)
check("T11 reparam_needed_for_backprop", reparam_needed_for_backprop, True)"""),
]
def build(kind: str):
    head = (f"# m36 Autoencoders & VAE: {kind}\n\n"
            "Data: `ws_parametric_ae(seed=2)`: 3000 dies x 12 WS tests driven by 2 hidden process factors through "
            "curved relations. Lots A-C train, lot D is the held-out reference. Column `outlier_type` marks planted "
            "`tail`, `corr` and `manifold` dies. "
            "Write your code in the cells marked `# YOUR CODE HERE`, then run the check cell below it. "
            "Tasks build on each other: run them in order.")
    cells = [md(head), code(SETUP_ASSIGN)]
    for text, blank, answer, chk in TASKS:
        cells += [md(text), code(answer if kind == "solution" else blank), code(chk)]
    cells.append(code("summary()"))
    return new_notebook(cells=cells, metadata=KERNEL)
def make_assets() -> None:
    """Train the lesson's models once (GPU) and save scores / reconstructions for app/pages/36_*.py."""
    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import tensorflow as tf
    import keras
    from sklearn.decomposition import PCA
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor
    from dslearn.data_m35_m36 import ws_parametric_ae
    ns = {"keras": keras, "tf": tf, "np": np}
    exec(MODELS, ns)
    gpus = tf.config.list_physical_devices("GPU")
    print("GPUs:", gpus)
    df = ws_parametric_ae(seed=0)
    T = df.attrs["tests"]
    X = df[T].to_numpy()
    tr = (df["lot"] != "D").to_numpy()
    Z = ((X - X[tr].mean(0)) / X[tr].std(0, ddof=1)).astype("float32")
    Ztr = Z[tr]
    out = {"Z": Z, "train": tr, "otype": df["outlier_type"].to_numpy().astype("U8"), "tests": np.array(T),
           "u1": df["u1"].to_numpy(), "u2": df["u2"].to_numpy()}
    ev = PCA().fit(Ztr.astype(float)).explained_variance_
    out["pca_eigen"] = ev
    ks = np.array([1, 2, 3, 4, 6])
    ae_mse = []
    dev = "/GPU:0" if gpus else "/CPU:0"
    with tf.device(dev):
        for k in ks:
            m = ns["dense_ae"](12, int(k), seed=0)
            m.fit(Ztr, Ztr, epochs=120, batch_size=128, verbose=0)
            rec = m.predict(Z, verbose=0)
            ae_mse.append(float(((Ztr - rec[tr]) ** 2).sum(1).mean()))
            if k == 2:
                w0 = m.trainable_weights[0]
                print("AE trained on", getattr(w0, "value", w0).device)
                out["rec_ae"] = rec.astype("float32")
                out["code_ae"] = keras.Model(m.input, m.get_layer("code").output).predict(Z, verbose=0)
        dae = ns["dense_ae"](12, 2, noise_sd=0.2, seed=0)
        dae.fit(Ztr, Ztr, epochs=120, batch_size=128, verbose=0)
        out["rec_dae"] = dae.predict(Z, verbose=0).astype("float32")
        vae = ns["VAE"](12, k=2, sigma_x=0.1, beta=1.0, seed=0)
        vae.compile(keras.optimizers.Adam(3e-3))
        vae.fit(Ztr, epochs=120, batch_size=128, verbose=0)
        out["rec_vae"] = vae.predict(Z, verbose=0).astype("float32")
        mu, lv = [t.numpy() for t in vae.encode(Z)]
        out["vae_mu"], out["vae_logvar"] = mu, lv
    out["ks"], out["ae_mse"] = ks, np.array(ae_mse)
    out["pca_mse"] = np.array([float(ev[k:].sum() * (tr.sum() - 1) / tr.sum()) for k in ks])
    p3 = PCA(3).fit(Ztr)
    out["rec_pca3"] = p3.inverse_transform(p3.transform(Z)).astype("float32")
    Ci = np.linalg.inv(np.cov(Ztr.astype(float), rowvar=False))
    Zc = Z - Ztr.mean(0)
    out["s_maha"] = np.einsum("ij,jk,ik->i", Zc, Ci, Zc)
    out["s_iforest"] = -IsolationForest(n_estimators=200, random_state=0).fit(Ztr).score_samples(Z)
    out["s_lof"] = -LocalOutlierFactor(n_neighbors=20, novelty=True).fit(Ztr).score_samples(Z)
    (OUT / "assets").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "assets" / "m36_scores.npz", **out)
    print("wrote", OUT / "assets" / "m36_scores.npz", "AE mse by k", np.round(ae_mse, 3), "PCA", out["pca_mse"].round(3))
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
