"""Generate the m02 calculus & gradients notebooks (lesson, assignment, solution) with nbformat.

Run: conda run -n ds_learning python scripts/make_m02.py
Idempotent: overwrites the three notebooks in modules/b0_foundations/m02_calculus_gradients/.
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

OUT = Path(__file__).resolve().parent.parent / "modules" / "b0_foundations" / "m02_calculus_gradients"
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}

REFS = r"""**References (course library)**
- Goodfellow, Bengio, Courville, *Deep Learning* › Numerical Computation › Gradient-Based Optimization › p.100 (partial derivatives, gradient, directional derivative, steepest descent)
- Goodfellow, Bengio, Courville, *Deep Learning* › Numerical Computation › Gradient-Based Optimization › p.101 (Jacobian and Hessian matrices, curvature)
- Goodfellow, Bengio, Courville, *Deep Learning* › Numerical Computation › Example: Linear Least Squares › p.112 (gradient of the squared error)
- Nield, *Essential Math for Data Science* › Ch. 5-7 (gradient descent, logistic function, backpropagation) › p.8 (table of contents)"""

SETUP = """import numpy as np
import matplotlib.pyplot as plt
from dslearn.data import resistor_values
from dslearn.grader import check, check_array, check_function, set_module, summary
from dslearn.plotting import new_figure
set_module("m02_calculus_gradients")
np.set_printoptions(precision=6, suppress=True)

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

# Small regression / classification data used for the gradient checks (fixed seed)
rng = np.random.default_rng(2)
Xd = np.column_stack([rng.normal(size=40), rng.normal(size=40), np.ones(40)])
yd = Xd @ np.array([0.7, -1.2, 0.3]) + rng.normal(0, 0.1, 40)
labels = (Xd @ np.array([1.5, -1.0, 0.2]) + rng.normal(0, 0.5, 40) > 0).astype(float)"""

LESSON = [
    new_markdown_cell(r"""# m02 Calculus & gradients: lesson

**Why this module.** "Training" a model means *changing its parameters so the loss goes down*. To know which way is
down you need the derivative (one parameter) or the gradient (many parameters). Every fit in this course,
from logistic regression to a Transformer, is "compute the gradient, take a step". This module builds that
machinery from the definition of a limit.

**Plan (foundation variant):** 1 intuition, 2 math, 3 code it in NumPy, 4 worked example (sensitivity of a voltage
divider to its resistors, and tolerance stack-up), 5 where it is used in ML (MSE and sigmoid/cross-entropy gradients),
6 assignment (separate notebook).

""" + REFS),
    new_code_cell(SETUP),
    new_markdown_cell(r"""## 1. Functions and limits

A function $f:\mathbb{R}\to\mathbb{R}$ maps an input to one output, e.g. the output of a voltage divider as a function
of $R_2$. The **limit** $\lim_{h\to0} g(h) = L$ means: you can make $g(h)$ as close to $L$ as you like by taking $h$
small enough, *without ever setting $h=0$*. That is how we handle expressions such as $\frac{0}{0}$.

**Derivative = slope of the tangent.** The slope of the chord between $x$ and $x+h$ is the *difference quotient*
$\frac{f(x+h)-f(x)}{h}$. Let the chord shrink:
$$f'(x) = \frac{df}{dx} = \lim_{h\to0}\frac{f(x+h)-f(x)}{h}.$$
Reading: if the input moves by a small $\Delta x$, the output moves by about $f'(x)\,\Delta x$.

**Example from the definition.** $f(x)=x^2$:
$$\frac{(x+h)^2-x^2}{h} = \frac{x^2+2xh+h^2-x^2}{h} = 2x + h \;\xrightarrow{h\to0}\; 2x .$$
The table below shows the quotient approaching $2x=3$ at $x=1.5$ as $h$ shrinks."""),
    new_code_cell("""f = lambda x: x ** 2
x0 = 1.5
for h in [1.0, 0.1, 0.01, 0.001, 1e-6]:
    print(f"h = {h:<8g} (f(x+h)-f(x))/h = {(f(x0 + h) - f(x0)) / h:.8f}")
print("exact f'(1.5) = 2 * 1.5 =", 2 * x0)"""),
    new_markdown_cell(r"""## 2. Rules you will use all the time

Each follows from the limit definition:

| Rule | Formula |
|---|---|
| constant multiple, sum | $(cf)' = cf'$, $(f+g)'=f'+g'$ |
| power | $\frac{d}{dx}x^n = n x^{n-1}$ |
| exponential, log | $\frac{d}{dx}e^x = e^x$, $\frac{d}{dx}\ln x = \frac1x$ |
| product | $(fg)' = f'g + fg'$ |
| quotient | $\left(\frac fg\right)' = \frac{f'g-fg'}{g^2}$ |
| **chain** | $\frac{d}{dx}f(g(x)) = f'(g(x))\,g'(x)$ |

**Chain rule, why.** If $u=g(x)$ moves by $\Delta u\approx g'(x)\Delta x$, then $f$ moves by
$\Delta f\approx f'(u)\Delta u \approx f'(u)g'(x)\Delta x$: sensitivities multiply along a chain. Backpropagation (m31) is
nothing more than the chain rule applied layer by layer.

**Example.** $\frac{d}{dx}e^{-x^2/2}$: outer $f(u)=e^u$, inner $u=-x^2/2$, so the derivative is $e^{-x^2/2}\cdot(-x)$."""),
    new_markdown_cell(r"""## 3. Numerical derivatives (code it)

On a computer we cannot take $h\to0$. Two finite-difference formulas:
$$\text{forward: } \frac{f(x+h)-f(x)}{h},\qquad \text{central: } \frac{f(x+h)-f(x-h)}{2h}.$$
**Error, from Taylor (section 7).** $f(x\pm h) = f(x) \pm hf'(x) + \tfrac{h^2}{2}f''(x) \pm \tfrac{h^3}{6}f'''(x)+\dots$
- forward: $\frac{f(x+h)-f(x)}{h} = f'(x) + \tfrac h2 f''(x)+\dots$, error $\propto h$;
- central: the even terms cancel, $\frac{f(x+h)-f(x-h)}{2h} = f'(x) + \tfrac{h^2}{6}f'''(x)+\dots$, error $\propto h^2$.

But a too-small $h$ subtracts two almost equal floating-point numbers (*round-off*, about $10^{-16}/h$). The best
$h$ balances both: about $10^{-8}$ for forward and $10^{-5}$ for central differences. The plot shows the V shape."""),
    new_code_cell("""def forward_diff(f, x, h=1e-8):
    return (f(x + h) - f(x)) / h

def central_diff(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)

g = np.sin
x0, exact = 1.0, np.cos(1.0)
hs = np.logspace(-14, -1, 60)
err_f = [abs(forward_diff(g, x0, h) - exact) for h in hs]
err_c = [abs(central_diff(g, x0, h) - exact) for h in hs]
fig, ax = new_figure("Finite-difference error for d/dx sin(x) at x = 1", "step h", "|error|")
ax.loglog(hs, err_f, label="forward (error ~ h)")
ax.loglog(hs, err_c, label="central (error ~ h^2)")
ax.legend();
print("forward h=1e-8:", forward_diff(g, x0), " central h=1e-5:", central_diff(g, x0), " exact:", exact)"""),
    new_markdown_cell(r"""## 4. Worked example: sensitivity of a voltage divider

$$V_{out}(R_1,R_2) = V_{in}\,\frac{R_2}{R_1+R_2}.$$
**Partial derivatives** hold every other input fixed and differentiate with respect to one
(Goodfellow et al. › Numerical Computation › Gradient-Based Optimization › p.100). Quotient rule:
$$\frac{\partial V_{out}}{\partial R_1} = V_{in}\,\frac{0\cdot(R_1+R_2) - R_2\cdot 1}{(R_1+R_2)^2} = -\frac{V_{in}R_2}{(R_1+R_2)^2},\qquad
\frac{\partial V_{out}}{\partial R_2} = V_{in}\,\frac{1\cdot(R_1+R_2) - R_2\cdot 1}{(R_1+R_2)^2} = \frac{V_{in}R_1}{(R_1+R_2)^2}.$$
Units: volts per ohm. Engineers prefer the **normalised sensitivity** $S_R = \frac{R}{V}\frac{\partial V}{\partial R}$ (% change of
output per % change of the part). For $R_1=R_2$: $S_{R_1}=-\tfrac12$, $S_{R_2}=+\tfrac12$: a +1 % error in $R_2$ moves
$V_{out}$ by about +0.5 %."""),
    new_code_cell("""VIN, R1, R2 = 5.0, 10e3, 10e3
vout = lambda r1, r2: VIN * r2 / (r1 + r2)
dV_dR1 = -VIN * R2 / (R1 + R2) ** 2
dV_dR2 = VIN * R1 / (R1 + R2) ** 2
print("analytic  dV/dR1 = %.6e V/ohm, dV/dR2 = %.6e V/ohm" % (dV_dR1, dV_dR2))
print("numerical dV/dR1 = %.6e V/ohm, dV/dR2 = %.6e V/ohm" % (
    central_diff(lambda r: vout(r, R2), R1, h=1.0), central_diff(lambda r: vout(R1, r), R2, h=1.0)))
V0 = vout(R1, R2)
print("normalised sensitivities S_R1 = %.3f, S_R2 = %.3f" % (R1 / V0 * dV_dR1, R2 / V0 * dV_dR2))"""),
    new_markdown_cell(r"""## 5. Gradient, directional derivative, steepest descent

For $f:\mathbb{R}^n\to\mathbb{R}$ the **gradient** collects all partial derivatives:
$$\nabla f(\mathbf{x}) = \begin{bmatrix}\partial f/\partial x_1 \\ \vdots \\ \partial f/\partial x_n\end{bmatrix}.$$
**Directional derivative.** The slope in the direction of a unit vector $\mathbf{u}$ is
$\frac{d}{d\alpha}f(\mathbf{x}+\alpha\mathbf{u})\big|_{\alpha=0} = \mathbf{u}^\top\nabla f(\mathbf{x})$ (chain rule). With m01:
$\mathbf{u}^\top\nabla f = \lVert\nabla f\rVert\cos\theta$, which is most negative when $\mathbf{u}$ points **opposite** the gradient.
So the gradient points straight uphill, $-\nabla f$ straight downhill, and the step
$$\mathbf{x}' = \mathbf{x} - \epsilon\,\nabla f(\mathbf{x})$$
is *steepest descent / gradient descent* with learning rate $\epsilon$ (Goodfellow et al. › Numerical Computation › Gradient-Based Optimization › p.100-101).
The gradient is also perpendicular to the contour lines. The plot shows the field $-\nabla f$ on an elongated bowl
$f(x,y) = x^2 + 3xy/2 + 2y^2$, with $\nabla f = [2x + 1.5y,\; 1.5x + 4y]^\top$, and a short descent path."""),
    new_code_cell("""def loss(w):
    x, y = w
    return x ** 2 + 1.5 * x * y + 2 * y ** 2

def grad_loss(w):
    x, y = w
    return np.array([2 * x + 1.5 * y, 1.5 * x + 4 * y])

gx, gy = np.meshgrid(np.linspace(-3, 3, 121), np.linspace(-3, 3, 121))
fig, ax = new_figure("Contours of the loss and the downhill field -grad f", "w1", "w2")
ax.contour(gx, gy, loss((gx, gy)), levels=15, cmap="viridis")
qx, qy = np.meshgrid(np.linspace(-3, 3, 13), np.linspace(-3, 3, 13))
G = grad_loss((qx, qy))
ax.quiver(qx, qy, -G[0], -G[1], color="0.4")
w = np.array([-2.5, 2.5]); path = [w]
for _ in range(25):
    w = w - 0.15 * grad_loss(w); path.append(w)
path = np.array(path)
ax.plot(path[:, 0], path[:, 1], "o-", color="C3", ms=3, label="gradient descent, lr = 0.15")
ax.set_aspect("equal"); ax.legend(loc="upper right");
print("loss start %.3f -> after 25 steps %.6f" % (loss(path[0]), loss(path[-1])))"""),
    new_markdown_cell(r"""## 6. Jacobian and Hessian

**Jacobian.** For a vector-valued $\mathbf{f}:\mathbb{R}^m\to\mathbb{R}^n$, $J_{ij} = \partial f_i/\partial x_j$ ($n\times m$): one row per output,
one column per input (Goodfellow et al. › Numerical Computation › Beyond the Gradient: Jacobian and Hessian Matrices › p.101).
It is the best *linear* approximation: $\mathbf{f}(\mathbf{x}+\Delta\mathbf{x})\approx\mathbf{f}(\mathbf{x}) + J\,\Delta\mathbf{x}$.
Example: the divider outputs $(V_{out}, I)$ with $I = V_{in}/(R_1+R_2)$ as functions of $(R_1,R_2)$:
$$J = \begin{bmatrix} -\frac{V_{in}R_2}{(R_1+R_2)^2} & \frac{V_{in}R_1}{(R_1+R_2)^2} \\[4pt] -\frac{V_{in}}{(R_1+R_2)^2} & -\frac{V_{in}}{(R_1+R_2)^2}\end{bmatrix}.$$

**Hessian.** For a scalar $f$, $H_{ij} = \frac{\partial^2 f}{\partial x_i\partial x_j}$: the Jacobian of the gradient, i.e. the
**curvature**. For the bowl above $H=\begin{bmatrix}2&1.5\\1.5&4\end{bmatrix}$ (constant, because $f$ is quadratic).
Its eigenvalues (m01) are the curvatures along the principal axes: all positive means a bowl (a minimum); mixed signs
means a saddle. A large ratio $\lambda_{\max}/\lambda_{\min}$ makes gradient descent zig-zag, which is why we scale
features and why m05 / m32 introduce momentum and Adam."""),
    new_code_cell("""def numerical_jacobian(f, x, h=1e-5):
    x = np.asarray(x, dtype=float)
    f0 = np.asarray(f(x))
    J = np.zeros((f0.size, x.size))
    for j in range(x.size):
        e = np.zeros_like(x); e[j] = h
        J[:, j] = (np.asarray(f(x + e)) - np.asarray(f(x - e))) / (2 * h)
    return J

div = lambda r: np.array([VIN * r[1] / (r[0] + r[1]), VIN / (r[0] + r[1])])
s2 = (R1 + R2) ** 2
J_exact = np.array([[-VIN * R2 / s2, VIN * R1 / s2], [-VIN / s2, -VIN / s2]])
print("Jacobian numerical:\\n", numerical_jacobian(div, [R1, R2], h=1.0), "\\nexact:\\n", J_exact)
H_num = numerical_jacobian(grad_loss, [0.3, -0.7])
print("Hessian of the bowl (numerical):\\n", H_num, "\\neigenvalues:", np.linalg.eigvalsh(H_num))"""),
    new_markdown_cell(r"""## 7. Taylor approximation and tolerance stack-up

Near a point $a$, a smooth function looks like a polynomial:
$$f(x)\approx f(a) + f'(a)(x-a) + \tfrac12 f''(a)(x-a)^2,$$
and in many variables
$$f(\mathbf{x}+\Delta)\approx f(\mathbf{x}) + \nabla f^\top\Delta + \tfrac12\Delta^\top H\Delta .$$
The first-order term is the tangent line / plane; the second adds curvature. Gradient descent trusts the first-order
model, Newton's method the second.

**Test-engineering use: error propagation.** If the resistors vary independently with standard deviations
$\sigma_1,\sigma_2$, the first-order Taylor model gives
$$\Delta V \approx \frac{\partial V}{\partial R_1}\Delta R_1 + \frac{\partial V}{\partial R_2}\Delta R_2
\;\Rightarrow\; \sigma_V^2 \approx \Big(\frac{\partial V}{\partial R_1}\Big)^2\sigma_1^2 + \Big(\frac{\partial V}{\partial R_2}\Big)^2\sigma_2^2$$
(in matrix form $\Sigma_V \approx J\Sigma_R J^\top$). Below it is compared with a Monte Carlo of 200 000 dividers built
from 1 % resistors (`dslearn.data.resistor_values`; 1 % treated as 3 sigma)."""),
    new_code_cell("""xs = np.linspace(-1.5, 1.5, 200)
fig, ax = new_figure("Taylor approximations of exp(x) around 0", "x", "f(x)")
ax.plot(xs, np.exp(xs), "k", lw=2, label="exp(x)")
ax.plot(xs, 1 + xs, label="1st order: 1 + x")
ax.plot(xs, 1 + xs + xs ** 2 / 2, label="2nd order: 1 + x + x^2/2")
ax.legend();
r1 = resistor_values(200_000, nominal=R1, tol_pct=1.0, seed=11)
r2 = resistor_values(200_000, nominal=R2, tol_pct=1.0, seed=12)
sig = R1 * 0.01 / 3
sigma_taylor = np.sqrt(dV_dR1 ** 2 * sig ** 2 + dV_dR2 ** 2 * sig ** 2)
print("sigma(Vout) Taylor     : %.4f mV" % (1e3 * sigma_taylor))
print("sigma(Vout) Monte Carlo: %.4f mV" % (1e3 * vout(r1, r2).std(ddof=1)))"""),
    new_markdown_cell(r"""## 8. Gradient check: never trust an analytic gradient you have not tested

Derive the gradient by hand, code it, then compare with central differences using the **relative error**
$$\text{rel} = \frac{\lVert \mathbf{g}_{\text{analytic}} - \mathbf{g}_{\text{numeric}}\rVert}{\lVert\mathbf{g}_{\text{analytic}}\rVert + \lVert\mathbf{g}_{\text{numeric}}\rVert}.$$
Rule of thumb in double precision: $<10^{-7}$ correct, $10^{-7}$-$10^{-4}$ suspicious, $>10^{-4}$ almost surely a bug.
The relative form matters because gradients can be tiny or huge."""),
    new_code_cell("""def numerical_gradient(f, w, h=1e-5):
    w = np.asarray(w, dtype=float)
    g = np.zeros_like(w)
    for j in range(w.size):
        e = np.zeros_like(w); e[j] = h
        g[j] = (f(w + e) - f(w - e)) / (2 * h)
    return g

def rel_error(a, b):
    return np.linalg.norm(a - b) / (np.linalg.norm(a) + np.linalg.norm(b))

w0 = np.array([0.4, -1.1])
print("analytic :", grad_loss(w0))
print("numerical:", numerical_gradient(loss, w0))
print("relative error: %.2e" % rel_error(grad_loss(w0), numerical_gradient(loss, w0)))
wrong = lambda w: np.array([2 * w[0] + 1.5 * w[1], 1.5 * w[0] + 2 * w[1]])    # bug: 2y instead of 4y
print("relative error of a buggy gradient: %.2e" % rel_error(wrong(w0), numerical_gradient(loss, w0)))"""),
    new_markdown_cell(r"""## 9. Where it is used in ML: the two gradients you will meet first

### 9.1 Mean squared error (linear regression, m07)
Model $\hat{\mathbf{y}} = X\mathbf{w}$, loss $L(\mathbf{w}) = \frac1n\lVert X\mathbf{w}-\mathbf{y}\rVert^2 = \frac1n\sum_i (\mathbf{x}_i^\top\mathbf{w} - y_i)^2$.
For one weight, chain rule on each term: $\frac{\partial}{\partial w_j}(\mathbf{x}_i^\top\mathbf{w}-y_i)^2 = 2(\mathbf{x}_i^\top\mathbf{w}-y_i)\,x_{ij}$.
Summing and stacking over $j$:
$$\boxed{\nabla_{\mathbf{w}} L = \frac2n X^\top(X\mathbf{w}-\mathbf{y})}$$
the residual vector, projected back onto the features. Setting it to zero gives the m01 normal equations
(Goodfellow et al. › Numerical Computation › Example: Linear Least Squares › p.112).

### 9.2 Sigmoid and binary cross-entropy (logistic regression, m09; every classifier net)
$\sigma(z) = \frac{1}{1+e^{-z}}$. Derivative by the chain rule, with $u = 1+e^{-z}$:
$$\sigma'(z) = -u^{-2}\cdot(-e^{-z}) = \frac{e^{-z}}{(1+e^{-z})^2} = \underbrace{\frac{1}{1+e^{-z}}}_{\sigma}\cdot\underbrace{\frac{e^{-z}}{1+e^{-z}}}_{1-\sigma} = \sigma(z)\,(1-\sigma(z)).$$
Maximum $\tfrac14$ at $z=0$, nearly 0 for large $|z|$: the *vanishing-gradient* problem of m31.

Cross-entropy for one example with label $y\in\{0,1\}$ and $p=\sigma(z)$: $\ell = -[y\ln p + (1-y)\ln(1-p)]$. Chain rule:
$$\frac{\partial\ell}{\partial p} = -\frac yp + \frac{1-y}{1-p},\qquad
\frac{\partial\ell}{\partial z} = \frac{\partial\ell}{\partial p}\,p(1-p) = -y(1-p) + (1-y)p = \boxed{p - y}.$$
The ugly pieces cancel: the gradient is just "prediction minus label". With $z = \mathbf{x}^\top\mathbf{w}$ and the mean over
$n$ examples, $\nabla_{\mathbf{w}} = \frac1n X^\top(\mathbf{p}-\mathbf{y})$, the same shape as the MSE gradient. m06 explains why
cross-entropy is the right loss."""),
    new_code_cell("""def mse(w):
    return np.mean((Xd @ w - yd) ** 2)

def mse_grad(w):
    return 2 / len(yd) * Xd.T @ (Xd @ w - yd)

def bce(w):
    p = sigmoid(Xd @ w)
    return -np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p))

def bce_grad(w):
    return Xd.T @ (sigmoid(Xd @ w) - labels) / len(labels)

w_test = np.array([0.1, 0.2, -0.3])
print("MSE grad rel error: %.2e" % rel_error(mse_grad(w_test), numerical_gradient(mse, w_test)))
print("BCE grad rel error: %.2e" % rel_error(bce_grad(w_test), numerical_gradient(bce, w_test)))
zs = np.linspace(-8, 8, 400)
fig, ax = new_figure("Sigmoid and its derivative", "z", "")
ax.plot(zs, sigmoid(zs), label="sigma(z)")
ax.plot(zs, sigmoid(zs) * (1 - sigmoid(zs)), label="sigma'(z) = sigma (1 - sigma)")
ax.plot(zs, [central_diff(sigmoid, z) for z in zs], "k:", label="central difference")
ax.legend();"""),
    new_markdown_cell(r"""## 10. Summary

| Concept | Where it comes back |
|---|---|
| derivative, chain rule | backpropagation (m31), every custom loss |
| gradient, steepest descent | gradient descent, SGD, Adam (m05, m32) |
| Hessian, curvature | Newton / IRLS for logistic regression and GLMs (m09, m10), feature scaling, learning-rate choice |
| Jacobian, Taylor | error propagation, Laplace approximation (m26), linearised Kalman filter (m29) |
| gradient check | debugging any model you write from scratch (m31) |
| MSE / BCE gradients | linear regression (m07), logistic regression (m09), neural networks (m31+) |

**Not covered here:** integrals (m03 probability uses them as areas under a density), constrained optimisation
(Lagrange multipliers, used in SVMs, m14), automatic differentiation (TensorFlow does the chain rule for you, m31).

Next: do `assignment.ipynb`, then m03 probability."""),
]

TASKS = [
    (r"**Task 1.** Write `central_diff(f, x, h=1e-5)` returning $\frac{f(x+h)-f(x-h)}{2h}$.",
     "def central_diff(f, x, h=1e-5):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def central_diff(f, x, h=1e-5):\n    return (f(x + h) - f(x - h)) / (2 * h)",
     "check_function(\"central_diff\", central_diff, [((np.sin, 1.0), np.cos(1.0)), ((np.exp, 0.5), np.exp(0.5)),\n    ((lambda x: x ** 3, 2.0), 12.0)], tol=1e-7)"),
    (r"**Task 2.** By hand, differentiate $f(x)=x^3-2x+\ln x$ and store the exact slope at $x=1.5$ in `slope` (a number, not a numerical difference).",
     "slope = None  # YOUR CODE HERE",
     "slope = 3 * 1.5 ** 2 - 2 + 1 / 1.5",
     "check(\"slope\", slope, 3 * 2.25 - 2 + 2 / 3)"),
    (r"**Task 3.** By the chain rule, write `dgauss(x)` = $\frac{d}{dx}e^{-x^2/2}$.",
     "def dgauss(x):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def dgauss(x):\n    return -x * np.exp(-x ** 2 / 2)",
     "_gau = lambda x: np.exp(-x ** 2 / 2)\ncheck_function(\"dgauss\", dgauss, [((x,), (_gau(x + 1e-6) - _gau(x - 1e-6)) / 2e-6) for x in [-2.0, -0.5, 0.0, 1.0, 3.0]], tol=1e-7)"),
    (r"**Task 4.** Write `divider_grad(vin, r1, r2)` returning `np.array([dV/dR1, dV/dR2])` for $V=V_{in}R_2/(R_1+R_2)$ (analytic formulas).",
     "def divider_grad(vin, r1, r2):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def divider_grad(vin, r1, r2):\n    s = (r1 + r2) ** 2\n    return np.array([-vin * r2 / s, vin * r1 / s])",
     "# resistances in kohm here so the gradients are O(0.1-1) and the tolerance is meaningful\n_v = lambda vin, r1, r2: vin * r2 / (r1 + r2)\n_h = 1e-6\n_cases = [(5.0, 10.0, 10.0), (3.3, 4.7, 1.0), (1.0, 2.0, 3.0)]\ncheck_function(\"divider_grad\", divider_grad, [(a, np.array([(_v(a[0], a[1] + _h, a[2]) - _v(a[0], a[1] - _h, a[2])) / (2 * _h),\n    (_v(a[0], a[1], a[2] + _h) - _v(a[0], a[1], a[2] - _h)) / (2 * _h)])) for a in _cases], tol=1e-7)"),
    (r"**Task 5.** Write `numerical_gradient(f, w, h=1e-5)` for $f:\mathbb{R}^n\to\mathbb{R}$ (central differences, one coordinate at a time).",
     "def numerical_gradient(f, w, h=1e-5):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def numerical_gradient(f, w, h=1e-5):\n    w = np.asarray(w, dtype=float)\n    g = np.zeros_like(w)\n    for j in range(w.size):\n        e = np.zeros_like(w); e[j] = h\n        g[j] = (f(w + e) - f(w - e)) / (2 * h)\n    return g",
     "_q = lambda w: w[0] ** 2 + 3 * w[0] * w[1] + 2 * w[1] ** 2\ncheck_function(\"numerical_gradient\", numerical_gradient, [((_q, [1.0, 2.0]), np.array([8.0, 11.0])),\n    ((lambda w: np.sum(np.sin(w)), [0.0, 1.0, 2.0]), np.cos([0.0, 1.0, 2.0]))], tol=1e-7)"),
    (r"**Task 6.** Store the Hessian `H` ($2\times2$) of $f(x,y)=x^2+3xy+2y^2$ (derive it by hand).",
     "H = None  # YOUR CODE HERE",
     "H = np.array([[2.0, 3.0], [3.0, 4.0]])",
     "check_array(\"H\", H, [[2.0, 3.0], [3.0, 4.0]])\ncheck(\"H is a saddle (one negative eigenvalue)\", bool(np.linalg.eigvalsh(H).min() < 0), True)"),
    (r"**Task 7.** Second-order Taylor approximation of $e^x$ around $a=0$, evaluated at $x=0.3$: store in `taylor2`.",
     "taylor2 = None  # YOUR CODE HERE",
     "taylor2 = 1 + 0.3 + 0.3 ** 2 / 2",
     "check(\"taylor2\", taylor2, 1.345)\nprint(\"true exp(0.3) =\", np.exp(0.3))"),
    (r"**Task 8.** Write `mse_grad(X, y, w)` = $\frac2n X^\top(X\mathbf{w}-\mathbf{y})$.",
     "def mse_grad(X, y, w):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def mse_grad(X, y, w):\n    X = np.asarray(X, dtype=float); y = np.asarray(y, dtype=float); w = np.asarray(w, dtype=float)\n    return 2 / len(y) * X.T @ (X @ w - y)",
     "_w = np.array([0.1, 0.2, -0.3])\n_mse = lambda w: np.mean((Xd @ w - yd) ** 2)\n_num = np.array([(_mse(_w + e) - _mse(_w - e)) / 2e-6 for e in np.eye(3) * 1e-6])\ncheck_function(\"mse_grad\", mse_grad, [((Xd, yd, _w), _num), ((Xd, yd, np.zeros(3)), -2 / 40 * Xd.T @ yd)], tol=1e-6)"),
    (r"**Task 9.** Write `sigmoid_grad(z)` = $\sigma(z)(1-\sigma(z))$ (use the `sigmoid` defined in the setup cell).",
     "def sigmoid_grad(z):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def sigmoid_grad(z):\n    s = sigmoid(z)\n    return s * (1 - s)",
     "check_function(\"sigmoid_grad\", sigmoid_grad, [((0.0,), 0.25), ((np.array([-3.0, 1.0, 5.0]),),\n    (sigmoid(np.array([-3.0, 1.0, 5.0]) + 1e-6) - sigmoid(np.array([-3.0, 1.0, 5.0]) - 1e-6)) / 2e-6)], tol=1e-7)"),
    (r"**Task 10.** Write `bce_grad(X, y, w)` = $\frac1n X^\top(\sigma(X\mathbf{w})-\mathbf{y})$, then compute `rel_err` between it and `numerical_gradient` of the mean BCE at `w = [0.1, 0.2, -0.3]` on `Xd`, `labels`.",
     "def bce_grad(X, y, w):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\nrel_err = None  # YOUR CODE HERE",
     "def bce_grad(X, y, w):\n    return X.T @ (sigmoid(X @ w) - y) / len(y)\n\ndef _bce(w):\n    p = sigmoid(Xd @ w)\n    return -np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p))\n\nw = np.array([0.1, 0.2, -0.3])\nga, gn = bce_grad(Xd, labels, w), numerical_gradient(_bce, w)\nrel_err = np.linalg.norm(ga - gn) / (np.linalg.norm(ga) + np.linalg.norm(gn))",
     "_w = np.array([0.1, 0.2, -0.3])\ncheck_function(\"bce_grad\", bce_grad, [((Xd, labels, _w), Xd.T @ (1 / (1 + np.exp(-Xd @ _w)) - labels) / 40)])\ncheck(\"rel_err below 1e-7\", bool(rel_err is not None and rel_err < 1e-7), True)"),
]


def build(kind: str):
    cells = [new_markdown_cell(f"# m02 Calculus & gradients: {kind}\n\nWrite your code in the cells marked `# YOUR CODE HERE`, "
                               "then run the check cell below it. Re-read the matching lesson section if a check fails."),
             new_code_cell(SETUP)]
    for text, blank, answer, chk in TASKS:
        cells += [new_markdown_cell(text), new_code_cell(answer if kind == "solution" else blank), new_code_cell(chk)]
    cells.append(new_code_cell("summary()"))
    return new_notebook(cells=cells, metadata=KERNEL)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    nbformat.write(new_notebook(cells=LESSON, metadata=KERNEL), OUT / "lesson.ipynb")
    nbformat.write(build("assignment"), OUT / "assignment.ipynb")
    nbformat.write(build("solution"), OUT / "solution.ipynb")
    print("wrote", sorted(p.name for p in OUT.glob("*.ipynb")))


if __name__ == "__main__":
    main()
