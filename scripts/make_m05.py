"""Generate the m05 notebooks (optimisation & gradient descent) with nbformat.

Run: conda run -n ds_learning python scripts/make_m05.py
Idempotent: overwrites lesson / assignment / solution in
modules/b0_foundations/m05_optimisation_gradient_descent/.
Expected values for the iterative exercises (Adam, momentum, Newton) are computed
here at build time with a reference implementation and hard-coded into the check cells.
"""
from pathlib import Path

import nbformat
import numpy as np
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

MID = "m05_optimisation_gradient_descent"
OUT = Path(__file__).resolve().parent.parent / "modules" / "b0_foundations" / MID
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}

CITE_GD = "Deep Learning (Goodfellow, Bengio, Courville) › Numerical Computation › Gradient-Based Optimization › p.108"
CITE_SGD = "Deep Learning (Goodfellow, Bengio, Courville) › Machine Learning Basics › Stochastic Gradient Descent › p.167"
CITE_BASIC = "Deep Learning (Goodfellow, Bengio, Courville) › Optimization for Training Deep Models › Basic Algorithms › p.310, p.312"
CITE_ILL = "Deep Learning (Goodfellow, Bengio, Courville) › Optimization for Training Deep Models › Challenges in Neural Network Optimization › p.298"
CITE_ADA = "Deep Learning (Goodfellow, Bengio, Courville) › Optimization for Training Deep Models › Algorithms with Adaptive Learning Rates › p.323"
CITE_2ND = "Deep Learning (Goodfellow, Bengio, Courville) › Optimization for Training Deep Models › Approximate Second-Order Methods › p.329"


def md(text):
    return new_markdown_cell(text.strip("\n"))


def code(text):
    return new_code_cell(text.strip("\n"))


SETUP = r"""
import numpy as np
import matplotlib.pyplot as plt
from scipy import optimize
from dslearn.grader import check, check_array, check_function, set_module, summary
from dslearn.plotting import new_figure
set_module("m05_optimisation_gradient_descent")
rng = np.random.default_rng(5)
"""

# ---------------------------------------------------------------- lesson
LESSON = [
    md(r"""
# m05 Optimisation & gradient descent: lesson

Almost every model in this course is trained the same way: write down a number that says *how bad* the
model is (the **loss**), then turn the knobs (the **parameters**) until that number is as small as possible.
This module is about the second half: how to turn the knobs.

Structure (Block 0 foundation variant): **1 Intuition → 2 Math → 3 Code it (NumPy) → 4 Worked example →
5 Where it is used in ML → 6 Assignment** (separate notebook).

References (textbook library):
- """ + CITE_GD + r"""
- """ + CITE_SGD + r"""
- """ + CITE_BASIC + r"""
- """ + CITE_ILL + r"""
- """ + CITE_ADA + r"""
- """ + CITE_2ND + r"""
"""),
    code(SETUP),
    md(r"""
## 1 Intuition

### 1.1 The objective (loss) function
Suppose you measure the same 1 kΩ resistor $n$ times and get $x_1,\dots,x_n$. What single number $\theta$ best
describes it? One answer: the $\theta$ that makes the squared errors smallest,
$$L(\theta) = \frac{1}{n}\sum_{i=1}^{n}(x_i-\theta)^2 .$$
$L$ is the **objective** (also called loss or cost). Its input is the parameter, its output is "badness".
Training a model = **finding the $\theta$ at the bottom of $L$**.

Think of $L$ as a landscape and yourself standing on it in fog. You cannot see the valley, but you can feel the
slope under your feet. Gradient descent says: *take a small step downhill, repeat.*

### 1.2 Convex vs non-convex
A function is **convex** if the straight line between any two points of its graph lies on or above the graph:
$$L(\lambda a + (1-\lambda) b) \le \lambda L(a) + (1-\lambda) L(b),\qquad 0\le\lambda\le 1 .$$
For a twice-differentiable function this is the same as $L''(\theta)\ge 0$ everywhere (in many dimensions:
the Hessian is positive semi-definite). Convex functions are friendly: **every local minimum is the global
minimum** and there are no saddle points. Least squares, ridge, logistic regression and SVM are convex. Neural
networks are not.
"""),
    code(r"""
t = np.linspace(-2.5, 2.5, 400)
convex = t**2
nonconvex = t**4 - 3 * t**2 + 0.5 * t
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
axes[0].plot(t, convex); axes[0].set_title("convex: one bowl, one minimum")
axes[1].plot(t, nonconvex); axes[1].set_title("non-convex: two valleys + a hump")
for ax in axes:
    ax.set_xlabel(r"$\theta$"); ax.set_ylabel(r"$L(\theta)$"); ax.grid(alpha=0.3)
plt.tight_layout()
"""),
    md(r"""
### 1.3 Closed form vs iterative
For the resistor example we can solve exactly: set the derivative to zero,
$$\frac{dL}{d\theta} = \frac{1}{n}\sum_i -2(x_i-\theta) = -2(\bar{x}-\theta) = 0 \;\Rightarrow\; \theta^\star=\bar{x}.$$
That is a **closed form**. Linear least squares also has one (the normal equations
$\hat{\beta}=(X^\top X)^{-1}X^\top y$, module m07). Most models do **not** (logistic regression, neural
networks, the diode below with a series resistor...), so we need an **iterative** method that improves a
guess step by step. Iterative methods are also used when a closed form exists but is too expensive
(inverting a $10^6\times10^6$ matrix).
"""),
    md(r"""
## 2 The math

### 2.1 Gradient descent derived from Taylor's theorem
Near a point $\theta$, a smooth function is approximately its first-order Taylor expansion (module m02):
$$L(\theta + d) \approx L(\theta) + \nabla L(\theta)^\top d .$$
We want to choose a small step $d$ of fixed length $\lVert d\rVert=\varepsilon$ that makes $L$ drop the most.
The change is $\nabla L^\top d = \lVert\nabla L\rVert\,\lVert d\rVert\cos\phi$, smallest when $\cos\phi=-1$, i.e.
$d$ points **opposite the gradient**. Write the step as $d=-\eta\,\nabla L(\theta)$ with a small $\eta>0$:
$$\boxed{\theta_{k+1} = \theta_k - \eta\,\nabla L(\theta_k)}$$
$\eta$ is the **learning rate** (step size). Plugging back in, the predicted decrease is
$L(\theta_{k+1})\approx L(\theta_k) - \eta\lVert\nabla L\rVert^2 \le L(\theta_k)$: downhill, as long as the
first-order approximation is valid, i.e. as long as $\eta$ is small enough.

### 2.2 How small? Use the second-order term
Add the next Taylor term with the Hessian $H$ (matrix of second derivatives), $g=\nabla L(\theta)$:
$$L(\theta-\eta g) \approx L(\theta) - \eta\, g^\top g + \tfrac{1}{2}\eta^2\, g^\top H g .$$
The last term is the curvature fighting back. Take the simplest case, a 1-D bowl $L(\theta)=\tfrac{a}{2}\theta^2$
with $a>0$. Then $\nabla L = a\theta$ and
$$\theta_{k+1} = \theta_k - \eta a \theta_k = (1-\eta a)\,\theta_k \;\Rightarrow\; \theta_k=(1-\eta a)^k\theta_0 .$$
- $0<\eta a<1$: factor in $(0,1)$, smooth convergence.
- $1<\eta a<2$: factor in $(-1,0)$, converges while **oscillating** (jumps over the bottom each step).
- $\eta a = 1$: one step to the minimum ($\eta = 1/a$ is Newton's step, section 2.6).
- $\eta a>2$: $|1-\eta a|>1$, **diverges**.

In many dimensions, with $H$ having eigenvalues $\lambda_{\min}\le\dots\le\lambda_{\max}$, each eigen-direction
behaves like its own 1-D bowl, so the stable range is
$$0<\eta<\frac{2}{\lambda_{\max}} .$$
But the slowest direction shrinks by $(1-\eta\lambda_{\min})$ per step. With the best $\eta$ the speed is
governed by the **condition number** $\kappa=\lambda_{\max}/\lambda_{\min}$: a long narrow valley (large
$\kappa$) makes gradient descent zig-zag across it and crawl along it. This *ill-conditioning* is the
central practical problem of first-order optimisation (""" + CITE_ILL + r""").
"""),
    md(r"""
## 3 Code it (NumPy)

### 3.1 Gradient descent on a 1-D bowl: converge, oscillate, diverge
"""),
    code(r"""
def gradient_descent(grad, theta0, lr, n_steps):
    # Plain gradient descent; returns the whole path (n_steps+1, dim) so we can plot it.
    theta = np.array(theta0, dtype=float)
    path = [theta.copy()]
    for _ in range(n_steps):
        theta = theta - lr * grad(theta)
        path.append(theta.copy())
    return np.array(path)

a = 4.0                       # curvature of L = a/2 * theta^2, so 2/a = 0.5 is the stability limit
grad_bowl = lambda th: a * th
fig, ax = new_figure("GD on L = 2 theta^2 (limit lr < 2/a = 0.5)", "step k", "theta_k")
for lr in [0.05, 0.2, 0.25, 0.4, 0.52]:
    p = gradient_descent(grad_bowl, [1.0], lr, 25)[:, 0]
    ax.plot(p, marker=".", label=f"lr={lr}  (1-lr*a={1 - lr * a:+.2f})")
ax.set_ylim(-3, 3); ax.legend(fontsize=8);
"""),
    md(r"""
`lr=0.05` creeps, `lr=0.2` is fast and smooth, `lr=0.25` lands in one step ($\eta=1/a$), `lr=0.4` oscillates
but converges, `lr=0.52` explodes. Always plot the loss curve: a loss that goes *up* means the learning rate is
too large, never "the model needs more epochs".

### 3.2 An ill-conditioned 2-D bowl
$L(w)=\tfrac12 w^\top A w$ with $A=\mathrm{diag}(1, 20)$, so $\kappa=20$ and the limit is $\eta<2/20=0.1$.
"""),
    code(r"""
A = np.diag([1.0, 20.0])
loss_q = lambda w: 0.5 * w @ A @ w
grad_q = lambda w: A @ w
w0 = np.array([-4.0, 1.5])

def contour(ax, f, xlim=(-5, 5), ylim=(-2.5, 2.5)):
    gx, gy = np.meshgrid(np.linspace(*xlim, 200), np.linspace(*ylim, 200))
    z = np.array([[f(np.array([x, y])) for x, y in zip(rx, ry)] for rx, ry in zip(gx, gy)])
    ax.contour(gx, gy, z, levels=np.logspace(-2, 2.5, 18), cmap="Greys", linewidths=0.7)

fig, ax = new_figure("GD on an ill-conditioned bowl (kappa = 20)", "w1", "w2")
contour(ax, loss_q)
for lr, c in [(0.02, "C0"), (0.09, "C1")]:
    p = gradient_descent(grad_q, w0, lr, 60)
    ax.plot(p[:, 0], p[:, 1], marker=".", color=c, label=f"lr={lr}: final L={loss_q(p[-1]):.2e}")
ax.legend();
print("stable limit 2/lambda_max =", 2 / np.linalg.eigvalsh(A).max())
"""),
    md(r"""
Small `lr`: smooth but slow along $w_1$. Large `lr` (close to the limit): bounces across the steep $w_2$ axis.
No single learning rate is good for both directions. The rest of the module is about fixing that.

### 3.3 Batch, mini-batch and stochastic gradient descent
Most losses are an **average over examples**: $L(\theta)=\frac1n\sum_i \ell_i(\theta)$, so the gradient is
an average too. Computing it on all $n$ rows (**batch GD**) costs $O(n)$ per step. The key insight
(""" + CITE_SGD + r"""): the gradient is an *expectation*, so a random **mini-batch** of $m\ll n$ rows gives an
unbiased, noisy estimate
$$\hat g = \frac1m\sum_{i\in B}\nabla\ell_i(\theta),\qquad \mathbb{E}[\hat g]=\nabla L(\theta).$$
- $m=n$: batch GD (smooth, expensive per step).
- $m=1$: stochastic GD (SGD): very noisy, cheap.
- $m=32\ldots512$: mini-batch, the deep-learning default (`batch_size` in Keras).

Because the noise does not vanish at the minimum, SGD needs a **decaying** learning rate to settle
(sufficient conditions $\sum_k\eta_k=\infty$, $\sum_k\eta_k^2<\infty$; """ + CITE_BASIC + r""").
Below: fit a line $y = \beta_0 + \beta_1 x$ (a sensor gain/offset calibration) with the three variants.
One **epoch** = one pass over the data.
"""),
    code(r"""
n = 1000
x_cal = rng.uniform(-1, 1, n)                       # normalised input stimulus
y_cal = 0.3 + 2.0 * x_cal + rng.normal(0, 0.2, n)    # offset 0.3, gain 2.0, noise 0.2
X_cal = np.column_stack([np.ones(n), x_cal])
beta_exact = np.linalg.lstsq(X_cal, y_cal, rcond=None)[0]

def mse(beta):
    return np.mean((X_cal @ beta - y_cal) ** 2)

def minibatch_gd(batch_size, lr, epochs, seed=0):
    r = np.random.default_rng(seed)
    beta = np.zeros(2)
    hist = [mse(beta)]
    for _ in range(epochs):
        idx = r.permutation(n)
        for start in range(0, n, batch_size):
            b = idx[start:start + batch_size]
            g = 2 / len(b) * X_cal[b].T @ (X_cal[b] @ beta - y_cal[b])
            beta = beta - lr * g
            hist.append(mse(beta))
    return beta, np.array(hist)

fig, ax = new_figure("Loss vs number of updates", "update", "MSE")
for bs, lr in [(n, 0.3), (32, 0.05), (1, 0.01)]:
    beta, hist = minibatch_gd(bs, lr, epochs=5)
    ax.plot(hist[:400], label=f"batch={bs}, lr={lr}: beta={np.round(beta, 3)}")
ax.axhline(mse(beta_exact), color="k", ls="--", label=f"closed form {np.round(beta_exact, 3)}")
ax.set_yscale("log"); ax.legend(fontsize=8);
"""),
    md(r"""
Per *update*, mini-batch and SGD descend almost as fast as full batch while touching far fewer rows; the price
is a noisy floor above the true minimum (visible for `batch=1`).

### 3.4 Momentum
Idea (a heavy ball rolling downhill): keep a **velocity** $v$ that is an exponentially decaying average of past
gradients (""" + CITE_BASIC + r"""):
$$v_{k+1} = \beta v_k - \eta\,\nabla L(\theta_k),\qquad \theta_{k+1}=\theta_k+v_{k+1},\qquad 0\le\beta<1 .$$
Across the narrow valley the gradient flips sign each step, so those components **cancel** in $v$; along the
valley they point the same way and **add up**. Unrolling: $v_{k+1}=-\eta\sum_{j\le k}\beta^{k-j}\nabla L(\theta_j)$,
so in a constant-gradient region the step is amplified by $1/(1-\beta)$ ($=10\times$ for $\beta=0.9$).

### 3.5 RMSProp: a learning rate per parameter
Divide each coordinate's step by a running RMS of its own gradient (""" + CITE_ADA + r"""):
$$s_{k+1}=\rho s_k+(1-\rho)\,g_k^2,\qquad \theta_{k+1}=\theta_k-\frac{\eta}{\sqrt{s_{k+1}}+\epsilon}\,g_k$$
(element-wise). Steep directions (large $g^2$) get small steps, flat directions get large ones: a cheap,
diagonal fix for ill-conditioning.

### 3.6 Adam = momentum + RMSProp + bias correction
$$m_k=\beta_1 m_{k-1}+(1-\beta_1)g_k,\qquad v_k=\beta_2 v_{k-1}+(1-\beta_2)g_k^2$$
Both start at 0, so early on they are biased towards 0. Since $\mathbb{E}[m_k]\approx(1-\beta_1^k)\,\mathbb{E}[g]$,
divide that factor out:
$$\hat m_k=\frac{m_k}{1-\beta_1^k},\qquad \hat v_k=\frac{v_k}{1-\beta_2^k},\qquad
\theta_k=\theta_{k-1}-\eta\,\frac{\hat m_k}{\sqrt{\hat v_k}+\epsilon}$$
Defaults (Keras, PyTorch): $\eta=10^{-3}$, $\beta_1=0.9$, $\beta_2=0.999$, $\epsilon=10^{-7}\ldots10^{-8}$.
In plain words: `beta_1` = how much the step remembers previous directions (0.9: about the last 10 steps);
`beta_2` = how long the "typical size" of each gradient is remembered (0.999: about 1000 steps); `epsilon`
only prevents division by zero. Note that the Adam step size is roughly $\eta$ per coordinate regardless of the
gradient scale, which makes $\eta$ much easier to choose.
"""),
    code(r"""
def momentum_gd(grad, theta0, lr, beta, n_steps):
    theta = np.array(theta0, dtype=float); v = np.zeros_like(theta); path = [theta.copy()]
    for _ in range(n_steps):
        v = beta * v - lr * grad(theta)
        theta = theta + v
        path.append(theta.copy())
    return np.array(path)

def rmsprop(grad, theta0, lr, rho, n_steps, eps=1e-8):
    theta = np.array(theta0, dtype=float); s = np.zeros_like(theta); path = [theta.copy()]
    for _ in range(n_steps):
        g = grad(theta)
        s = rho * s + (1 - rho) * g**2
        theta = theta - lr * g / (np.sqrt(s) + eps)
        path.append(theta.copy())
    return np.array(path)

def adam(grad, theta0, lr, n_steps, beta1=0.9, beta2=0.999, eps=1e-8):
    theta = np.array(theta0, dtype=float); m = np.zeros_like(theta); v = np.zeros_like(theta)
    path = [theta.copy()]
    for k in range(1, n_steps + 1):
        g = grad(theta)
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g**2
        m_hat = m / (1 - beta1**k)
        v_hat = v / (1 - beta2**k)
        theta = theta - lr * m_hat / (np.sqrt(v_hat) + eps)
        path.append(theta.copy())
    return np.array(path)

runs = {
    "GD lr=0.09": gradient_descent(grad_q, w0, 0.09, 60),
    "momentum lr=0.02 beta=0.8": momentum_gd(grad_q, w0, 0.02, 0.8, 60),
    "RMSProp lr=0.1 rho=0.9": rmsprop(grad_q, w0, 0.1, 0.9, 60),
    "Adam lr=0.3": adam(grad_q, w0, 0.3, 60),
}
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
contour(axes[0], loss_q)
for name, p in runs.items():
    axes[0].plot(p[:, 0], p[:, 1], marker=".", ms=3, label=name)
    axes[1].semilogy([loss_q(w) + 1e-16 for w in p], label=name)
axes[0].set_title("paths"); axes[1].set_title("loss vs step"); axes[0].legend(fontsize=7)
axes[1].set_xlabel("step"); plt.tight_layout()
for name, p in runs.items():
    print(f"{name:28s} final loss {loss_q(p[-1]):.2e}")
"""),
    md(r"""
Read the numbers honestly: on this tiny, *deterministic* convex bowl Adam ends with the **highest** loss. Its step
is about $\eta$ per coordinate no matter how small the gradient gets, so with a constant learning rate it hovers
around the minimum instead of settling. Adam earns its place on noisy, non-convex, badly scaled deep-learning
losses, usually together with a decaying learning rate; it is not "always best".

### 3.7 Compare with `scipy.optimize`
SciPy has no Adam, but it has the classical batch optimisers. On this smooth convex problem quasi-Newton
methods (BFGS) and Newton-CG reach machine precision in a handful of iterations because they use curvature.
"""),
    code(r"""
for method in ["CG", "BFGS", "Newton-CG"]:
    kw = {"hess": lambda w: A} if method == "Newton-CG" else {}
    res = optimize.minimize(loss_q, w0, jac=grad_q, method=method, **kw)
    print(f"{method:10s} x={np.round(res.x, 8)}  iterations={res.nit}  f evaluations={res.nfev}")
"""),
    md(r"""
### 3.8 Newton's method (second order)
Use the **second-order** Taylor model and jump straight to *its* minimum:
$$L(\theta+d)\approx L(\theta)+g^\top d+\tfrac12 d^\top H d,\qquad
\frac{\partial}{\partial d}=g+Hd=0\;\Rightarrow\; d=-H^{-1}g$$
$$\boxed{\theta_{k+1}=\theta_k-H(\theta_k)^{-1}\nabla L(\theta_k)}$$
- On a quadratic, the model is exact: **one step** reaches the minimum, whatever $\kappa$ is. Newton rescales
  every eigen-direction by $1/\lambda_i$, which is exactly the fix GD lacks.
- Near a minimum it converges *quadratically* (the number of correct digits doubles per step).
- Costs: forming $H$ ($p^2$ numbers) and solving with it ($O(p^3)$). For a network with $10^6$ weights that is
  impossible, hence BFGS / L-BFGS (approximate $H^{-1}$), conjugate gradients, and Adam's diagonal
  "poor man's curvature" (""" + CITE_2ND + r""").
- Danger: at a saddle point $H$ has negative eigenvalues and Newton is *attracted* to it.

1-D example: $L(\theta)=\theta-\ln\theta$ (minimum at $\theta=1$): $L'=1-1/\theta$, $L''=1/\theta^2$,
so $\theta_{k+1}=\theta_k-\theta_k^2(1-1/\theta_k)=2\theta_k-\theta_k^2$.
"""),
    code(r"""
th = 0.3
print("Newton iterations for L = theta - ln(theta):")
for k in range(6):
    print(f"  k={k}  theta={th:.15f}  error={abs(th - 1):.2e}")
    th = 2 * th - th**2
p_newton = [w0, w0 - np.linalg.solve(A, grad_q(w0))]
print("Newton on the ill-conditioned bowl, after 1 step:", p_newton[1])
"""),
    md(r"""
### 3.9 Local minima and saddle points
At a **critical point** $\nabla L=0$. The Hessian eigenvalues classify it:
all $>0$ minimum, all $<0$ maximum, mixed signs **saddle**. Example $L=x^2-y^2$: $H=\mathrm{diag}(2,-2)$.
In high dimensions saddles vastly outnumber minima (each eigenvalue would have to be positive "by luck"), and
plain GD slows down near them because the gradient is tiny. Momentum and noise (SGD) help to escape.
Below: GD on a double well $L(\theta)=\theta^4-3\theta^2+0.5\theta$: the start point decides which valley you end
in. That is non-convexity in one picture.
"""),
    code(r"""
Lw = lambda t: t**4 - 3 * t**2 + 0.5 * t
dLw = lambda t: 4 * t**3 - 6 * t + 0.5
fig, ax = new_figure("Double well: the start point decides the answer", "theta", "L")
ax.plot(t, Lw(t), color="0.5")
for start in [-2.0, -0.2, 0.2, 2.0]:
    p = gradient_descent(dLw, [start], 0.02, 200)[:, 0]
    ax.plot(p, Lw(p), marker=".", ms=3, label=f"start {start:+.1f} -> {p[-1]:+.3f}, L={Lw(p[-1]):.3f}")
ax.legend(fontsize=8)
H_saddle = np.diag([2.0, -2.0])
print("eigenvalues of the Hessian of x^2 - y^2:", np.linalg.eigvalsh(H_saddle), "-> saddle")
"""),
    md(r"""
### 3.10 Constrained optimisation and Lagrange multipliers
Sometimes the parameters must satisfy a constraint $c(\theta)=0$. Example: the smallest-norm weight vector
that satisfies a linear condition,
$$\min_{w}\; \tfrac12\lVert w\rVert^2\quad\text{s.t.}\quad a^\top w=b .$$
At the solution you cannot move along the constraint surface and still decrease $L$, so $\nabla L$ must be
perpendicular to the surface, i.e. parallel to $\nabla c$: $\nabla L=\lambda\nabla c$. Package this as the
**Lagrangian**
$$\mathcal{L}(w,\lambda)=\tfrac12\lVert w\rVert^2-\lambda(a^\top w-b)$$
and set all partial derivatives to zero:
$$\frac{\partial\mathcal{L}}{\partial w}=w-\lambda a=0\Rightarrow w=\lambda a,\qquad
\frac{\partial\mathcal{L}}{\partial\lambda}=0\Rightarrow a^\top w=b\Rightarrow\lambda\,a^\top a=b$$
$$\Rightarrow\;\lambda=\frac{b}{\lVert a\rVert^2},\qquad w^\star=\frac{b}{\lVert a\rVert^2}\,a .$$
**Why it matters later.**
- **Ridge (m08):** $\min\lVert y-X\beta\rVert^2$ s.t. $\lVert\beta\rVert^2\le t$ has the Lagrangian
  $\lVert y-X\beta\rVert^2+\lambda\lVert\beta\rVert^2$: the penalty strength *is* the multiplier.
- **SVM (m14):** maximise the margin subject to every point being on the right side, an inequality-constrained
  problem solved through its Lagrangian (Karush-Kuhn-Tucker conditions, $\lambda_i\ge0$, support vectors are the
  points with $\lambda_i>0$).
"""),
    code(r"""
a_vec = np.array([1.0, 2.0, 2.0]); b_val = 6.0
w_lagrange = b_val / (a_vec @ a_vec) * a_vec
res = optimize.minimize(lambda w: 0.5 * w @ w, np.zeros(3), jac=lambda w: w, method="SLSQP",
                        constraints=[{"type": "eq", "fun": lambda w: a_vec @ w - b_val}])
print("Lagrange closed form:", w_lagrange)
print("scipy SLSQP        :", np.round(res.x, 6))
"""),
    md(r"""
### 3.11 Feature scaling and why it speeds up convergence
For linear least squares $L(\beta)=\frac1n\lVert X\beta-y\rVert^2$ the Hessian is $H=\frac2n X^\top X$. If one column
is a temperature in °C (values 25 to 125) and another a supply voltage in V (values 3.0 to 3.6), the
diagonal entries of $X^\top X$ differ by $\sim10^3$, so $\kappa$ is huge and GD crawls. **Standardising** each
column, $z=(x-\bar x)/s$, makes the columns comparable and centred, so $X^\top X/n$ is close to a correlation matrix
and $\kappa$ drops to a small number. Rules:
- Fit $\bar x$ and $s$ on the **training** data only and reuse them on test data (otherwise leakage, m41).
- Tree models do not care about scale; GD-trained models, kNN, SVM, PCA and regularised models do.
"""),
    code(r"""
m = 400
temp = rng.uniform(25, 125, m)        # degC
vdd = rng.uniform(3.0, 3.6, m)        # V
leak = 5 + 0.08 * temp + 10 * (vdd - 3.3) + rng.normal(0, 0.5, m)    # leakage in nA
X_raw = np.column_stack([np.ones(m), temp, vdd])
Z = np.column_stack([np.ones(m), (temp - temp.mean()) / temp.std(), (vdd - vdd.mean()) / vdd.std()])

def gd_lstsq(X, y, n_steps):
    H = 2 / len(y) * X.T @ X
    lr = 1.0 / np.linalg.eigvalsh(H).max()          # safe step: half the stability limit
    beta = np.zeros(X.shape[1]); hist = []
    for _ in range(n_steps):
        beta = beta - lr * 2 / len(y) * X.T @ (X @ beta - y)
        hist.append(np.mean((X @ beta - y) ** 2))
    return beta, np.array(hist), np.linalg.cond(H)

fig, ax = new_figure("Same model, raw vs standardised features", "step", "MSE")
for name, X in [("raw", X_raw), ("standardised", Z)]:
    beta, hist, kappa = gd_lstsq(X, leak, 500)
    best = np.mean((X @ np.linalg.lstsq(X, leak, rcond=None)[0] - leak) ** 2)
    ax.semilogy(hist - best + 1e-12, label=f"{name}: kappa={kappa:.3g}")
    print(f"{name:13s} kappa={kappa:10.4g}  excess MSE after 500 steps = {hist[-1] - best:.3e}")
ax.set_ylabel("MSE - best MSE"); ax.legend();
"""),
    md(r"""
## 4 Worked example: fitting a diode model by gradient descent

The Shockley diode equation (ignoring series resistance) is
$$I = I_s\left(e^{V/(nV_T)}-1\right)\approx I_s\,e^{V/(nV_T)}\quad(V\gg V_T),\qquad V_T=kT/q\approx25.85\ \text{mV at }300\ \text{K}.$$
Unknowns: saturation current $I_s$ (around $10^{-14}$ A) and ideality factor $n$ (1 to 2).

**Data preparation thinking.**
1. Current spans many decades and the measurement error is roughly *relative* (a fixed percentage), so fit in
   **log space**: $\ln I=\ln I_s+\frac{1}{nV_T}V$. Fitting raw amps would let the largest currents dominate.
2. Parameters of wildly different size ($\ln I_s\approx-32$, slope $\approx 30$/V) and an un-centred input
   (0.45 to 0.75 V) give an ill-conditioned problem. So **centre and scale $V$**: $z=(V-\bar V)/s_V$, fit
   $\ln I=c_0+c_1 z$, then convert back: slope $=c_1/s_V$, $\ln I_s=c_0-c_1\bar V/s_V$.
3. Keep only forward-bias points well above $V_T$ so the $-1$ term is negligible.

The loss is $L(c)=\frac1N\sum_j(c_0+c_1z_j-\ln I_j)^2$, gradient $\nabla L=\frac2N Z^\top(Zc-\ln I)$.
"""),
    code(r"""
VT = 0.025852
Is_true, n_true = 2e-14, 1.6
V = np.linspace(0.45, 0.75, 31)
I_meas = Is_true * (np.exp(V / (n_true * VT)) - 1) * np.exp(rng.normal(0, 0.03, V.size))   # 3 % noise
y_log = np.log(I_meas)
Vbar, sV = V.mean(), V.std()
Zd = np.column_stack([np.ones_like(V), (V - Vbar) / sV])

c = np.zeros(2); lr = 0.4; hist = []
for k in range(200):
    resid = Zd @ c - y_log
    c = c - lr * 2 / V.size * Zd.T @ resid
    hist.append(np.mean(resid**2))
slope = c[1] / sV
lnIs = c[0] - c[1] * Vbar / sV
n_fit, Is_fit = 1 / (slope * VT), np.exp(lnIs)
print(f"GD          : n = {n_fit:.4f}, Is = {Is_fit:.3e} A  (true n={n_true}, Is={Is_true:.1e})")
pf = np.polyfit(V, y_log, 1)
print(f"np.polyfit  : n = {1 / (pf[0] * VT):.4f}, Is = {np.exp(pf[1]):.3e} A")
popt, _ = optimize.curve_fit(lambda v, lnis, nn: lnis + v / (nn * VT), V, y_log, p0=[-30, 1.5])
print(f"curve_fit   : n = {popt[1]:.4f}, Is = {np.exp(popt[0]):.3e} A")
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].semilogy(V, I_meas, "o", ms=4, label="measured")
axes[0].semilogy(V, Is_fit * np.exp(V / (n_fit * VT)), label="GD fit")
axes[0].set_xlabel("V (V)"); axes[0].set_ylabel("I (A)"); axes[0].legend()
axes[1].semilogy(hist); axes[1].set_xlabel("step"); axes[1].set_ylabel("MSE in ln I")
plt.tight_layout()
"""),
    md(r"""
Try it yourself: replace `Zd` with the *unscaled* design `np.column_stack([np.ones_like(V), V])` and see what
learning rate is stable and how many steps it needs (hint: compute `np.linalg.cond` of both).

## 5 Where it is used in ML

| Model (module) | Loss | Optimiser used in practice |
|---|---|---|
| Linear regression (m07) | squared error, convex | closed form / QR; GD for huge data |
| Ridge, lasso (m08) | penalised squared error, convex | closed form (ridge), coordinate descent (lasso) |
| Logistic regression, GLMs (m09, m10) | negative log-likelihood (cross-entropy, m06), convex | Newton / IRLS, L-BFGS (`lbfgs` is sklearn's default) |
| SVM (m14) | hinge + constraint, convex | Lagrangian dual (SMO) |
| Gradient boosting (m17) | any differentiable loss | gradient (and Newton, in XGBoost) steps in *function space* |
| Neural networks (m31+) | cross-entropy / MSE, non-convex | mini-batch SGD with momentum, Adam |

Practical checklist for any GD-trained model: (1) scale the features, (2) plot the training loss per epoch,
(3) if the loss rises or becomes NaN, divide the learning rate by 3 to 10, (4) if it plateaus early,
try momentum/Adam or a larger learning rate, (5) keep a validation curve to see over-fitting (m32).

**What this lesson does not show:** convergence guarantees for non-convex problems (there are essentially
none: GD finds *a* critical point), learning-rate schedules and warm-up (m32), and automatic differentiation,
which is how Keras gets $\nabla L$ for you (m31).
"""),
]

# ---------------------------------------------------------------- assignment tasks
# reference implementations used to compute hard-coded expected values


def _adam_ref(grad, theta0, lr, n_steps, beta1=0.9, beta2=0.999, eps=1e-8):
    theta = np.array(theta0, dtype=float)
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    for k in range(1, n_steps + 1):
        g = grad(theta)
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g**2
        theta = theta - lr * (m / (1 - beta1**k)) / (np.sqrt(v / (1 - beta2**k)) + eps)
    return theta


def _mom_ref(grad, theta0, lr, beta, n_steps):
    theta = np.array(theta0, dtype=float)
    v = np.zeros_like(theta)
    for _ in range(n_steps):
        v = beta * v - lr * grad(theta)
        theta = theta + v
    return theta


A_T = np.array([[3.0, 1.0], [1.0, 2.0]])
B_T = np.array([1.0, -1.0])
g_t = lambda w: A_T @ w - B_T
ADAM_1 = _adam_ref(g_t, [0.0, 0.0], 0.1, 5)
ADAM_2 = _adam_ref(g_t, [2.0, -3.0], 0.05, 50)
MOM_1 = _mom_ref(g_t, [0.0, 0.0], 0.1, 0.9, 10)
MOM_2 = _mom_ref(g_t, [1.0, 1.0], 0.05, 0.5, 30)


def _fmt(a):
    return "[" + ", ".join(repr(float(x)) for x in a) + "]"


TASKS = [
    (r"""
**Task 1 (gradient of a quadratic).** For $L(w)=\tfrac12 w^\top A w-b^\top w$ with symmetric $A$, the gradient is
$\nabla L=Aw-b$. Write `grad_quad(w, A, b)` returning it as a NumPy array.
""",
     "def grad_quad(w, A, b):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def grad_quad(w, A, b):\n    return np.asarray(A, float) @ np.asarray(w, float) - np.asarray(b, float)",
     "A_t = np.array([[3.0, 1.0], [1.0, 2.0]]); b_t = np.array([1.0, -1.0])\n"
     "check_function(\"grad_quad\", grad_quad, [((np.array([0.0, 0.0]), A_t, b_t), [-1.0, 1.0]),\n"
     "                                         ((np.array([1.0, 2.0]), A_t, b_t), [4.0, 6.0])])"),
    (r"""
**Task 2 (gradient descent).** Write `gd(grad, theta0, lr, n_steps)` that applies
$\theta\leftarrow\theta-\eta\nabla L(\theta)$ `n_steps` times and returns the **final** $\theta$ (array).
""",
     "def gd(grad, theta0, lr, n_steps):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def gd(grad, theta0, lr, n_steps):\n    theta = np.array(theta0, dtype=float)\n    for _ in range(n_steps):\n        theta = theta - lr * grad(theta)\n    return theta",
     "# 1-D bowl L = 2 theta^2: theta_k = (1 - 4 lr)^k theta_0\n"
     "check_function(\"gd\", gd, [((lambda t: 4 * t, np.array([1.0]), 0.1, 10), [0.6**10]),\n"
     "                             ((lambda t: 4 * t, np.array([1.0]), 0.4, 7), [(-0.6)**7])])"),
    (r"""
**Task 3 (stability limit).** For $A=\begin{pmatrix}3&1\\1&2\end{pmatrix}$ compute the largest learning rate for which
plain GD on $\tfrac12w^\top Aw-b^\top w$ still converges, $\eta_{\max}=2/\lambda_{\max}(A)$, and store it in `lr_max`.
Also store the condition number $\kappa=\lambda_{\max}/\lambda_{\min}$ in `kappa`.
""",
     "A_t = np.array([[3.0, 1.0], [1.0, 2.0]])\nlr_max = None  # YOUR CODE HERE\nkappa = None  # YOUR CODE HERE",
     "A_t = np.array([[3.0, 1.0], [1.0, 2.0]])\nlam = np.linalg.eigvalsh(A_t)\nlr_max = 2 / lam.max()\nkappa = lam.max() / lam.min()",
     "lam_ref = (5 + np.sqrt(5)) / 2, (5 - np.sqrt(5)) / 2   # eigenvalues from the characteristic polynomial\n"
     "check(\"lr_max\", lr_max, 2 / lam_ref[0])\ncheck(\"kappa\", kappa, lam_ref[0] / lam_ref[1])"),
    (r"""
**Task 4 (momentum).** Write `momentum(grad, theta0, lr, beta, n_steps)` using
$v\leftarrow\beta v-\eta\nabla L(\theta)$, $\theta\leftarrow\theta+v$, starting from $v=0$. Return the final $\theta$.
""",
     "def momentum(grad, theta0, lr, beta, n_steps):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def momentum(grad, theta0, lr, beta, n_steps):\n    theta = np.array(theta0, dtype=float)\n    v = np.zeros_like(theta)\n    for _ in range(n_steps):\n        v = beta * v - lr * grad(theta)\n        theta = theta + v\n    return theta",
     "A_t = np.array([[3.0, 1.0], [1.0, 2.0]]); b_t = np.array([1.0, -1.0])\ng_t = lambda w: A_t @ w - b_t\n"
     f"check_function(\"momentum\", momentum, [((g_t, [0.0, 0.0], 0.1, 0.9, 10), {_fmt(MOM_1)}),\n"
     f"                                       ((g_t, [1.0, 1.0], 0.05, 0.5, 30), {_fmt(MOM_2)})])"),
    (r"""
**Task 5 (Adam from scratch).** Write `adam(grad, theta0, lr, n_steps, beta1=0.9, beta2=0.999, eps=1e-8)`
with bias correction (lesson section 3.6; the step counter $k$ starts at 1). Return the final $\theta$.
""",
     "def adam(grad, theta0, lr, n_steps, beta1=0.9, beta2=0.999, eps=1e-8):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def adam(grad, theta0, lr, n_steps, beta1=0.9, beta2=0.999, eps=1e-8):\n    theta = np.array(theta0, dtype=float)\n    m = np.zeros_like(theta); v = np.zeros_like(theta)\n    for k in range(1, n_steps + 1):\n        g = grad(theta)\n        m = beta1 * m + (1 - beta1) * g\n        v = beta2 * v + (1 - beta2) * g**2\n        m_hat = m / (1 - beta1**k)\n        v_hat = v / (1 - beta2**k)\n        theta = theta - lr * m_hat / (np.sqrt(v_hat) + eps)\n    return theta",
     "A_t = np.array([[3.0, 1.0], [1.0, 2.0]]); b_t = np.array([1.0, -1.0])\ng_t = lambda w: A_t @ w - b_t\n"
     "# first Adam step moves every coordinate by about lr, opposite the sign of the gradient\n"
     "check_function(\"adam first step\", adam, [((g_t, [0.0, 0.0], 0.1, 1), [0.1, -0.1])], tol=1e-6)\n"
     f"check_function(\"adam\", adam, [((g_t, [0.0, 0.0], 0.1, 5), {_fmt(ADAM_1)}),\n"
     f"                               ((g_t, [2.0, -3.0], 0.05, 50), {_fmt(ADAM_2)})])"),
    (r"""
**Task 6 (Newton's method).** Write `newton_1d(d1, d2, theta0, n_steps)` that applies
$\theta\leftarrow\theta-L'(\theta)/L''(\theta)$ and returns the final $\theta$ (a float). Then use it to find the
minimum of $L(\theta)=e^{\theta}-2\theta$ starting at $\theta_0=0$ with 8 steps; store it in `theta_newton`.
""",
     "def newton_1d(d1, d2, theta0, n_steps):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\ntheta_newton = None  # YOUR CODE HERE",
     "def newton_1d(d1, d2, theta0, n_steps):\n    th = float(theta0)\n    for _ in range(n_steps):\n        th = th - d1(th) / d2(th)\n    return th\n\ntheta_newton = newton_1d(lambda t: np.exp(t) - 2, lambda t: np.exp(t), 0.0, 8)",
     "# L' = e^theta - 2 = 0  ->  theta* = ln 2\ncheck(\"theta_newton\", theta_newton, np.log(2.0), tol=1e-10)\n"
     "check_function(\"newton_1d on a quadratic (one step is exact)\", newton_1d,\n"
     "               [((lambda t: 2 * (t - 3), lambda t: 2.0, 10.0, 1), 3.0)])"),
    (r"""
**Task 7 (Lagrange multipliers).** Minimise $x^2+y^2$ subject to $x+2y=5$. Using the Lagrangian
$\mathcal{L}=x^2+y^2-\lambda(x+2y-5)$, solve by hand, then store the solution as `w_star = np.array([x, y])` and
the multiplier in `lam_star`.
""",
     "w_star = None  # YOUR CODE HERE\nlam_star = None  # YOUR CODE HERE",
     "# 2x = lam, 2y = 2 lam -> x = lam/2, y = lam; x + 2y = 5 -> 5 lam / 2 = 5 -> lam = 2\nlam_star = 2.0\nw_star = np.array([lam_star / 2, lam_star])",
     "res = optimize.minimize(lambda w: w @ w, np.zeros(2), method=\"SLSQP\",\n"
     "                        constraints=[{\"type\": \"eq\", \"fun\": lambda w: w[0] + 2 * w[1] - 5}])\n"
     "check_array(\"w_star\", w_star, res.x, tol=1e-5)\ncheck(\"lam_star\", lam_star, 2 * res.x[0], tol=1e-5)"),
    (r"""
**Task 8 (feature scaling).** The design below has an intercept, a temperature in °C and a voltage in V. Build
`Z` = the same design with the two feature columns standardised (subtract the column mean, divide by the column
`std()` with the default `ddof=0`; keep the intercept column of ones). Store the condition numbers of
$X^\top X$ and $Z^\top Z$ in `kappa_raw` and `kappa_std` (use `np.linalg.cond`).
""",
     "r8 = np.random.default_rng(8)\ntemp = r8.uniform(25, 125, 300); vdd = r8.uniform(3.0, 3.6, 300)\nX = np.column_stack([np.ones(300), temp, vdd])\n"
     "Z = None  # YOUR CODE HERE\nkappa_raw = None  # YOUR CODE HERE\nkappa_std = None  # YOUR CODE HERE",
     "r8 = np.random.default_rng(8)\ntemp = r8.uniform(25, 125, 300); vdd = r8.uniform(3.0, 3.6, 300)\nX = np.column_stack([np.ones(300), temp, vdd])\n"
     "Z = X.copy()\nZ[:, 1:] = (X[:, 1:] - X[:, 1:].mean(axis=0)) / X[:, 1:].std(axis=0)\n"
     "kappa_raw = np.linalg.cond(X.T @ X)\nkappa_std = np.linalg.cond(Z.T @ Z)",
     "Z_ref = np.column_stack([np.ones(300), (temp - temp.mean()) / temp.std(), (vdd - vdd.mean()) / vdd.std()])\n"
     "check_array(\"Z\", Z, Z_ref)\ncheck(\"kappa_raw\", kappa_raw, np.linalg.cond(X.T @ X), tol=1e-4)\n"
     "check(\"kappa_std\", kappa_std, np.linalg.cond(Z_ref.T @ Z_ref), tol=1e-6)\n"
     "check(\"scaling helps by > 1000x\", bool(kappa_raw / kappa_std > 1e3), True)"),
    (r"""
**Task 9 (diode fit by gradient descent).** Using the diode data below, fit $\ln I=c_0+c_1z$ with $z=(V-\bar V)/s_V$
by **gradient descent** (MSE loss, start at $c=0$, any stable learning rate, enough steps to converge), convert back
to the ideality factor $n$ and saturation current $I_s$ and store them in `n_fit` and `Is_fit`. ($V_T$ = `VT`.)
""",
     "VT = 0.025852\nr9 = np.random.default_rng(9)\nV = np.linspace(0.40, 0.70, 25)\n"
     "I_meas = 5e-15 * np.exp(V / (1.3 * VT)) * np.exp(r9.normal(0, 0.05, V.size))\n"
     "n_fit = None  # YOUR CODE HERE\nIs_fit = None  # YOUR CODE HERE",
     "VT = 0.025852\nr9 = np.random.default_rng(9)\nV = np.linspace(0.40, 0.70, 25)\n"
     "I_meas = 5e-15 * np.exp(V / (1.3 * VT)) * np.exp(r9.normal(0, 0.05, V.size))\n"
     "y = np.log(I_meas); Vbar, sV = V.mean(), V.std()\nZd = np.column_stack([np.ones_like(V), (V - Vbar) / sV])\n"
     "c = np.zeros(2)\nfor _ in range(500):\n    c = c - 0.4 * 2 / V.size * Zd.T @ (Zd @ c - y)\n"
     "slope = c[1] / sV\nn_fit = 1 / (slope * VT)\nIs_fit = np.exp(c[0] - c[1] * Vbar / sV)",
     "pf = np.polyfit(V, np.log(I_meas), 1)   # closed-form least squares reference\n"
     "check(\"n_fit\", n_fit, 1 / (pf[0] * VT), tol=1e-6)\ncheck(\"ln Is_fit\", np.log(Is_fit), pf[1], tol=1e-6)"),
]


def build(kind: str):
    cells = [md(f"# m05 Optimisation & gradient descent: {kind}\n\nWrite your code in the cells marked "
                "`# YOUR CODE HERE`, then run the check cell below it. Each check prints PASS or FAIL with a hint."),
             code(SETUP)]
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
