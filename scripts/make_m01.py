"""Generate the m01 linear algebra notebooks (lesson, assignment, solution) with nbformat.

Run: conda run -n ds_learning python scripts/make_m01.py
Idempotent: overwrites the three notebooks in modules/b0_foundations/m01_linear_algebra/.
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

OUT = Path(__file__).resolve().parent.parent / "modules" / "b0_foundations" / "m01_linear_algebra"
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}

REFS = r"""**References (course library)**
- Goodfellow, Bengio, Courville, *Deep Learning* › Linear Algebra › Scalars, Vectors, Matrices and Tensors › p.47 and p.49
- Goodfellow, Bengio, Courville, *Deep Learning* › Numerical Computation › Example: Linear Least Squares › p.112
- NIST/SEMATECH e-Handbook of Statistical Methods › 6.5.3 Elements of Matrix Algebra › p.1895
- Downey, *Think Stats* › Linear least squares › Least squares fit › p.158
- Nield, *Essential Math for Data Science* › Ch. 4 Linear Algebra (vectors, linear transformations, determinants, inverse, eigenvectors) › p.8 (table of contents)"""

SETUP = """import numpy as np
import matplotlib.pyplot as plt
from dslearn.grader import check, check_array, check_function, set_module, summary
from dslearn.plotting import new_figure
set_module("m01_linear_algebra")
np.set_printoptions(precision=4, suppress=True)

# Data used by the worked example and the assignment (fixed seed, same numbers for everyone).
rng = np.random.default_rng(1)
v_applied = np.linspace(0.0, 2.5, 11)                 # calibrator voltages (V)
TRUE_GAIN, TRUE_OFFSET = 1.0125, -0.0183               # the instrument's real (unknown) error
v_read = TRUE_GAIN * v_applied + TRUE_OFFSET + rng.normal(0, 0.002, v_applied.size)
# Two correlated parametric tests on 500 dies: Vref (V) and Idd (mA)
z = rng.normal(size=(500, 2))
tests = np.column_stack([1.20 + 0.010 * z[:, 0], 3.0 + 0.08 * (0.8 * z[:, 0] + 0.6 * z[:, 1])])"""

LESSON = [
    new_markdown_cell(r"""# m01 Linear algebra for ML: lesson

**Why this module.** Almost every model in this course stores data as a matrix, its parameters as a vector, and
"fits" by solving a linear-algebra problem. Linear regression is a least-squares system, PCA is an eigen/SVD
decomposition, a neural network layer is a matrix multiply followed by a non-linearity. If you can *see* what a
matrix does to space, the models stop being black boxes.

**Plan (foundation variant):** 1 intuition, 2 math, 3 code it in NumPy, 4 worked example (gain/offset calibration),
5 where it is used in ML, 6 assignment (separate notebook).

**Topics:** vectors, dot product, projection, cosine similarity, matrices as transformations, matrix multiply,
determinant, inverse, rank, solving $A\mathbf{x}=\mathbf{b}$, least squares and the normal equations,
eigen-decomposition, SVD, norms.

""" + REFS),
    new_code_cell(SETUP),
    # ---------------- 1 vectors
    new_markdown_cell(r"""## 1. Vectors: a list of numbers with a direction

**Intuition.** One die on the tester gives you a row of results: Vref, Idd, offset, ... That row *is* a vector
$\mathbf{x}\in\mathbb{R}^n$: a point in $n$-dimensional "test space". A data set of $m$ dies is $m$ points, stacked as
the rows of a matrix $X\in\mathbb{R}^{m\times n}$ (Goodfellow et al. › Linear Algebra › Scalars, Vectors, Matrices and Tensors › p.47).

We write vectors as columns:
$$\mathbf{x} = \begin{bmatrix} x_1 \\ x_2 \\ \vdots \\ x_n \end{bmatrix}, \qquad \mathbf{x}^\top = [x_1, x_2, \dots, x_n].$$

Adding vectors and multiplying by a scalar work element by element:
$(\mathbf{a}+\mathbf{b})_i = a_i + b_i$, $(c\,\mathbf{a})_i = c\,a_i$. NumPy also *broadcasts*: `X + b` adds the vector
$\mathbf{b}$ to every row of $X$ (Goodfellow et al. › Linear Algebra › p.49). That is exactly how you subtract the
column means before PCA.

### 1.1 Dot product
$$\mathbf{a}\cdot\mathbf{b} = \mathbf{a}^\top\mathbf{b} = \sum_{i=1}^{n} a_i b_i .$$
The geometric meaning comes from the law of cosines. For the triangle with sides $\mathbf{a}$, $\mathbf{b}$ and
$\mathbf{a}-\mathbf{b}$:
$$\lVert\mathbf{a}-\mathbf{b}\rVert^2 = \lVert\mathbf{a}\rVert^2 + \lVert\mathbf{b}\rVert^2 - 2\lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert\cos\theta .$$
Expanding the left side with the dot product,
$\lVert\mathbf{a}-\mathbf{b}\rVert^2 = (\mathbf{a}-\mathbf{b})^\top(\mathbf{a}-\mathbf{b}) = \lVert\mathbf{a}\rVert^2 - 2\mathbf{a}^\top\mathbf{b} + \lVert\mathbf{b}\rVert^2$.
Setting both equal and cancelling gives
$$\boxed{\mathbf{a}^\top\mathbf{b} = \lVert\mathbf{a}\rVert\,\lVert\mathbf{b}\rVert\cos\theta}$$
so the dot product measures *how much two vectors point the same way*.

### 1.2 Cosine similarity
$$\cos\theta = \frac{\mathbf{a}^\top\mathbf{b}}{\lVert\mathbf{a}\rVert\,\lVert\mathbf{b}\rVert}\in[-1,1].$$
$+1$: same direction, $0$: orthogonal (unrelated), $-1$: opposite. If you centre two columns (subtract their means)
first, the cosine of the angle between them **is the Pearson correlation**. Correlation is geometry.

### 1.3 Projection
The part of $\mathbf{a}$ that lies along $\mathbf{b}$ is $\hat{\mathbf{a}} = c\,\mathbf{b}$. Choose $c$ so that the
leftover $\mathbf{a}-c\mathbf{b}$ is orthogonal to $\mathbf{b}$:
$$\mathbf{b}^\top(\mathbf{a}-c\,\mathbf{b}) = 0 \;\Rightarrow\; c = \frac{\mathbf{b}^\top\mathbf{a}}{\mathbf{b}^\top\mathbf{b}}
\;\Rightarrow\; \operatorname{proj}_{\mathbf{b}}\mathbf{a} = \frac{\mathbf{b}^\top\mathbf{a}}{\mathbf{b}^\top\mathbf{b}}\,\mathbf{b}.$$
Keep this picture: **least squares is projection** of the measurements onto the space the model can reach (section 6)."""),
    new_code_cell("""def dot(a, b):
    \"\"\"Dot product from scratch: sum of element-wise products.\"\"\"
    total = 0.0
    for ai, bi in zip(a, b):
        total += ai * bi
    return total

def norm2(a):
    return dot(a, a) ** 0.5

def cosine(a, b):
    return dot(a, b) / (norm2(a) * norm2(b))

def project(a, b):
    return (dot(b, a) / dot(b, b)) * np.asarray(b, dtype=float)

a = np.array([3.0, 1.0])
b = np.array([2.0, 2.0])
print("dot       scratch", dot(a, b), " numpy", a @ b)
print("norm      scratch", norm2(a), " numpy", np.linalg.norm(a))
print("cosine    ", cosine(a, b), " angle (deg)", np.degrees(np.arccos(cosine(a, b))))
p = project(a, b)
print("proj_b a  ", p, " residual . b =", dot(a - p, b), "(orthogonal: should be 0)")"""),
    new_code_cell("""fig, ax = new_figure("Projection of a onto b", "x1", "x2")
for vec, lab, col in [(a, "a", "C0"), (b, "b", "C1"), (p, "proj_b a", "C2")]:
    ax.annotate("", xy=vec, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=col, lw=2))
    ax.text(*(vec * 1.05), lab, color=col)
ax.plot([a[0], p[0]], [a[1], p[1]], "k--", lw=1)
ax.set_xlim(-0.5, 3.5); ax.set_ylim(-0.5, 3.0); ax.set_aspect("equal");"""),
    new_markdown_cell(r"""**Correlation is a cosine.** Check it on the two correlated tests (Vref, Idd) of 500 dies."""),
    new_code_cell("""vc = tests - tests.mean(axis=0)          # broadcasting: subtract column means from every row
print("cosine of centred columns:", cosine(vc[:, 0], vc[:, 1]))
print("np.corrcoef              :", np.corrcoef(tests.T)[0, 1])"""),
    # ---------------- 2 matrices as transformations
    new_markdown_cell(r"""## 2. Matrices as transformations

**Intuition.** A matrix $A\in\mathbb{R}^{m\times n}$ is a *machine* that takes a vector $\mathbf{x}\in\mathbb{R}^n$ and
returns $A\mathbf{x}\in\mathbb{R}^m$. It is *linear*: $A(c\mathbf{x}+\mathbf{y}) = cA\mathbf{x}+A\mathbf{y}$.

**Key fact.** Write $\mathbf{x} = x_1\mathbf{e}_1 + x_2\mathbf{e}_2$ with the basis vectors
$\mathbf{e}_1=[1,0]^\top$, $\mathbf{e}_2=[0,1]^\top$. By linearity
$$A\mathbf{x} = x_1 (A\mathbf{e}_1) + x_2 (A\mathbf{e}_2),$$
and $A\mathbf{e}_j$ is simply column $j$ of $A$. So: **the columns of $A$ are where the basis vectors land**, and
$A\mathbf{x}$ is a weighted mix of the columns. Element by element,
$$(A\mathbf{x})_i = \sum_{j=1}^{n} A_{ij}x_j \quad\text{(row $i$ dotted with $\mathbf{x}$).}$$

Below: the unit circle is mapped to an ellipse. Rotation, scaling and shear are all matrices. Try the interactive
version on the Streamlit page **01 linear algebra**."""),
    new_code_cell("""t = np.linspace(0, 2 * np.pi, 200)
circle = np.vstack([np.cos(t), np.sin(t)])          # 2 x 200, one point per column
A = np.array([[2.0, 1.0],
              [0.5, 1.0]])
ellipse = A @ circle
fig, ax = new_figure("A maps the unit circle to an ellipse", "x1", "x2")
ax.plot(*circle, label="unit circle")
ax.plot(*ellipse, label="A @ circle")
for j, col in enumerate(["C2", "C3"]):
    ax.annotate("", xy=A[:, j], xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=col, lw=2))
    ax.text(*(A[:, j] * 1.08), f"A e{j + 1} = column {j + 1}", color=col)
ax.set_aspect("equal"); ax.legend(loc="lower right");"""),
    # ---------------- 3 matmul
    new_markdown_cell(r"""## 3. Matrix multiplication = doing one transformation after another

If $B$ acts first and $A$ second, $A(B\mathbf{x}) = (AB)\mathbf{x}$. The product $C=AB$ (needs
$A\in\mathbb{R}^{m\times k}$, $B\in\mathbb{R}^{k\times n}$) is
$$C_{ij} = \sum_{p=1}^{k} A_{ip}B_{pj} \qquad\text{(row $i$ of $A$ dotted with column $j$ of $B$).}$$

Rules that trip people up:
- $AB \neq BA$ in general (rotate-then-shear is not shear-then-rotate).
- $(AB)^\top = B^\top A^\top$ (order reverses).
- `A * B` in NumPy is the **element-wise** product; the matrix product is `A @ B`."""),
    new_code_cell("""def matmul(A, B):
    \"\"\"Matrix product from scratch with three loops (slow, but shows the formula).\"\"\"
    A = np.asarray(A, dtype=float); B = np.asarray(B, dtype=float)
    m, k = A.shape
    k2, n = B.shape
    assert k == k2, "inner dimensions must match"
    C = np.zeros((m, n))
    for i in range(m):
        for j in range(n):
            for p in range(k):
                C[i, j] += A[i, p] * B[p, j]
    return C

theta = np.radians(30)
R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])   # rotation
S = np.array([[1.0, 0.8], [0.0, 1.0]])                                            # shear
print("scratch R S:\\n", matmul(R, S))
print("numpy   R @ S:\\n", R @ S)
print("R @ S == S @ R ?", np.allclose(R @ S, S @ R))
print("(R S)^T == S^T R^T ?", np.allclose((R @ S).T, S.T @ R.T))"""),
    # ---------------- 4 det / inverse / rank
    new_markdown_cell(r"""## 4. Determinant, inverse, rank

**Determinant = area scale factor.** The unit square spanned by $\mathbf{e}_1,\mathbf{e}_2$ is mapped to the
parallelogram spanned by the columns of $A=\begin{bmatrix}a&b\\c&d\end{bmatrix}$. Its signed area is
$$\det A = ad - bc .$$
$|\det A|$ is how much areas are stretched; a negative sign means the orientation flips (a mirror).
$\det A = 0$ means the parallelogram is flat: two columns point along the same line and the map squashes 2-D space
onto a line. Information is lost, so the map cannot be undone.

**Inverse.** $A^{-1}$ undoes $A$: $A^{-1}A = I$. For $2\times2$, solve $A X = I$ by hand and you get
$$A^{-1} = \frac{1}{ad-bc}\begin{bmatrix} d & -b \\ -c & a\end{bmatrix},$$
which visibly blows up when $\det A\to 0$. There is no matrix "division"; you multiply by an inverse
(NIST/SEMATECH › 6.5.3 Elements of Matrix Algebra › p.1895).

**Rank** = number of linearly independent columns = dimension of the space $A$ can reach (its *column space*).
A $2\times2$ matrix with $\det A=0$ (but not all zeros) has rank 1. In test data, rank deficiency means a
**redundant measurement**: e.g. you logged `Idd_mA` and `Idd_uA`, or `Vout` and `Vin - Vdrop` that you also logged.
A regression on such columns has no unique answer.

**Condition number** $\kappa(A)=\sigma_{\max}/\sigma_{\min}$ (section 8) tells how close to singular a matrix is: a
relative error $\varepsilon$ in $\mathbf{b}$ can become an error of up to $\kappa\,\varepsilon$ in $\mathbf{x}$."""),
    new_code_cell("""def det2(A):
    return A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]

def inv2(A):
    d = det2(A)
    if abs(d) < 1e-12:
        raise ValueError("matrix is singular (det = 0): no inverse")
    return np.array([[A[1, 1], -A[0, 1]], [-A[1, 0], A[0, 0]]]) / d

print("det  scratch", det2(A), " numpy", np.linalg.det(A))
print("inv  scratch\\n", inv2(A), "\\n numpy\\n", np.linalg.inv(A))
print("A^-1 A =\\n", inv2(A) @ A)

redundant = np.column_stack([tests[:, 1], tests[:, 1] * 1000.0, tests[:, 0]])   # Idd in mA, Idd in uA, Vref
print("rank of [Idd_mA, Idd_uA, Vref] =", np.linalg.matrix_rank(redundant), "of", redundant.shape[1], "columns")
near_singular = np.array([[1.0, 1.0], [1.0, 1.0001]])
print("condition number of a nearly singular matrix:", np.linalg.cond(near_singular))"""),
    # ---------------- 5 Ax=b
    new_markdown_cell(r"""## 5. Solving $A\mathbf{x}=\mathbf{b}$

**Question:** which mix $\mathbf{x}$ of the columns of $A$ produces $\mathbf{b}$? If $A$ is square with
$\det A\neq0$ there is exactly one answer, $\mathbf{x}=A^{-1}\mathbf{b}$.

In practice we **never form $A^{-1}$**: Gaussian elimination is cheaper and more accurate. The idea:
1. *Forward elimination:* subtract multiples of row $k$ from the rows below so that column $k$ becomes zero under the
   diagonal. Swap in the row with the largest $|a_{ik}|$ first (*partial pivoting*) to avoid dividing by tiny numbers.
2. *Back substitution:* the system is now upper-triangular; solve the last equation, then go upwards:
$$x_i = \frac{1}{u_{ii}}\Big(c_i - \sum_{j>i} u_{ij}x_j\Big).$$
`np.linalg.solve` does the same (LU factorisation via LAPACK)."""),
    new_code_cell("""def gauss_solve(A, b):
    \"\"\"Solve A x = b by Gaussian elimination with partial pivoting (from scratch).\"\"\"
    M = np.column_stack([np.asarray(A, dtype=float), np.asarray(b, dtype=float)])   # augmented matrix [A | b]
    n = M.shape[0]
    for k in range(n):
        piv = k + np.argmax(np.abs(M[k:, k]))
        M[[k, piv]] = M[[piv, k]]                    # row swap
        for i in range(k + 1, n):
            M[i, k:] -= (M[i, k] / M[k, k]) * M[k, k:]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (M[i, -1] - M[i, i + 1:n] @ x[i + 1:]) / M[i, i]
    return x

# Kirchhoff example: 3 mesh currents in a resistor network (ohm, V)
A3 = np.array([[15.0, -5.0, 0.0],
               [-5.0, 20.0, -10.0],
               [0.0, -10.0, 25.0]])
b3 = np.array([10.0, 0.0, 5.0])
print("mesh currents scratch (A):", gauss_solve(A3, b3))
print("mesh currents numpy   (A):", np.linalg.solve(A3, b3))"""),
    # ---------------- 6 least squares
    new_markdown_cell(r"""## 6. Least squares and the normal equations (worked example: gain/offset calibration)

**The test problem.** A DMM channel reads $v_{\text{read}} = g\,v_{\text{applied}} + o + \text{noise}$. We apply 11
known calibrator voltages and want the gain $g$ and offset $o$. Unknowns $\boldsymbol\theta = [g, o]^\top$; one equation
per measurement:
$$\underbrace{\begin{bmatrix} v_1 & 1 \\ v_2 & 1 \\ \vdots & \vdots \\ v_{11} & 1\end{bmatrix}}_{X\;(11\times2)}
\begin{bmatrix} g \\ o\end{bmatrix} \approx
\underbrace{\begin{bmatrix} r_1 \\ r_2 \\ \vdots \\ r_{11}\end{bmatrix}}_{\mathbf{y}} .$$
The column of ones is how an *intercept* enters every linear model. 11 equations, 2 unknowns: no exact solution
because of noise. So we pick $\boldsymbol\theta$ that makes the residual $\mathbf{y}-X\boldsymbol\theta$ as short as possible.

**Derivation.** Minimise $J(\boldsymbol\theta) = \lVert \mathbf{y}-X\boldsymbol\theta\rVert^2 = (\mathbf{y}-X\boldsymbol\theta)^\top(\mathbf{y}-X\boldsymbol\theta)$.

*Geometric route.* $X\boldsymbol\theta$ can only reach the column space of $X$. The closest reachable point is the
projection of $\mathbf{y}$ (section 1.3), so the residual must be orthogonal to every column of $X$:
$$X^\top(\mathbf{y}-X\hat{\boldsymbol\theta}) = \mathbf{0}\;\Longrightarrow\;\boxed{X^\top X\,\hat{\boldsymbol\theta} = X^\top\mathbf{y}}\qquad\text{(normal equations)}.$$

*Calculus route (preview of m02).* Expand $J = \mathbf{y}^\top\mathbf{y} - 2\boldsymbol\theta^\top X^\top\mathbf{y} + \boldsymbol\theta^\top X^\top X\boldsymbol\theta$;
its gradient is $\nabla J = -2X^\top\mathbf{y} + 2X^\top X\boldsymbol\theta$; setting it to zero gives the same equation.
Goodfellow et al. (› Numerical Computation › Example: Linear Least Squares › p.112) use exactly this gradient,
$X^\top X\boldsymbol\theta - X^\top\mathbf{y}$ (for $\tfrac12 J$), to solve the problem by gradient descent; that is module m05.

**Numerics.** Solve the $2\times2$ normal equations with `solve`, not `inv`. Library routines (`np.linalg.lstsq`) use
QR/SVD instead, because forming $X^\top X$ squares the condition number. Least squares is fast and usually good
enough, but it is a *choice* of cost: one large outlier pulls the fit hard (Downey, *Think Stats* › Linear least squares › Least squares fit › p.158)."""),
    new_code_cell("""X = np.column_stack([v_applied, np.ones_like(v_applied)])    # design matrix, 11 x 2
y = v_read
XtX = X.T @ X
Xty = X.T @ y
theta_ne = gauss_solve(XtX, Xty)                               # normal equations, our own solver
theta_ls, *_ = np.linalg.lstsq(X, y, rcond=None)               # library (SVD based)
print("normal equations : gain = %.5f, offset = %+.5f V" % tuple(theta_ne))
print("np.linalg.lstsq  : gain = %.5f, offset = %+.5f V" % tuple(theta_ls))
print("true (unknown)   : gain = %.5f, offset = %+.5f V" % (TRUE_GAIN, TRUE_OFFSET))
resid = y - X @ theta_ne
print("residual . columns of X (should be ~0):", X.T @ resid)
print("RMS residual = %.2f mV" % (1e3 * np.sqrt(np.mean(resid ** 2))))
g, o = theta_ne
corrected = (v_read - o) / g                                   # apply the calibration
print("max error before cal: %.2f mV, after cal: %.2f mV" % (1e3 * np.abs(v_read - v_applied).max(),
                                                              1e3 * np.abs(corrected - v_applied).max()))"""),
    new_code_cell("""fig, ax = new_figure("Calibration residuals", "applied (V)", "error (mV)")
ax.plot(v_applied, 1e3 * (v_read - v_applied), "o-", label="raw reading - applied")
ax.plot(v_applied, 1e3 * (corrected - v_applied), "s-", label="after gain/offset correction")
ax.axhline(0, color="k", lw=0.8); ax.legend();"""),
    # ---------------- 7 eigen
    new_markdown_cell(r"""## 7. Eigen-decomposition: the directions a matrix only stretches

**Intuition.** Most vectors are rotated by $A$. A few special directions are only stretched:
$$A\mathbf{v} = \lambda\mathbf{v},\qquad \mathbf{v}\neq\mathbf{0}.$$
$\mathbf{v}$ is an *eigenvector*, $\lambda$ its *eigenvalue* (the stretch factor).

**Finding them (2x2).** $A\mathbf{v}=\lambda\mathbf{v} \iff (A-\lambda I)\mathbf{v}=\mathbf{0}$. A non-zero solution exists
only if $A-\lambda I$ is singular, i.e.
$$\det(A-\lambda I) = (a-\lambda)(d-\lambda)-bc = \lambda^2 - (a+d)\lambda + (ad-bc) = 0,$$
so $\lambda = \tfrac12\big[\operatorname{tr}A \pm \sqrt{(\operatorname{tr}A)^2 - 4\det A}\big]$. Note
$\lambda_1\lambda_2=\det A$ and $\lambda_1+\lambda_2=\operatorname{tr}A$.

**Symmetric matrices** ($A=A^\top$, e.g. every covariance matrix) are the nice case: real eigenvalues and
orthogonal eigenvectors, so $A = Q\Lambda Q^\top$. For a covariance matrix $C$ of test data:
- eigenvectors = the principal axes of the data cloud,
- eigenvalues = the variance of the data along each axis.
That is **PCA** (m22).

**Power iteration (from scratch).** Repeatedly apply $A$ and normalise: $\mathbf{v}\leftarrow A\mathbf{v}/\lVert A\mathbf{v}\rVert$.
Writing the start vector as a mix of eigenvectors, each step multiplies component $i$ by $\lambda_i$, so the largest
$|\lambda|$ wins. Then $\lambda \approx \mathbf{v}^\top A\mathbf{v}$ (the Rayleigh quotient, for unit $\mathbf{v}$)."""),
    new_code_cell("""def power_iteration(A, n_iter=500, seed=0):
    v = np.random.default_rng(seed).normal(size=A.shape[0])
    for _ in range(n_iter):
        v = A @ v
        v /= np.linalg.norm(v)
    return v @ A @ v, v

C = np.cov(tests.T)                         # 2 x 2 covariance of (Vref, Idd)
lam_p, v_p = power_iteration(C)
evals, evecs = np.linalg.eigh(C)            # eigh: for symmetric matrices, eigenvalues ascending
print("covariance C =\\n", C)
print("power iteration: lambda_max =", lam_p, " v =", v_p)
print("np.linalg.eigh : eigenvalues =", evals, "\\n eigenvectors (columns) =\\n", evecs)
print("check C v = lambda v:", np.allclose(C @ evecs[:, 1], evals[1] * evecs[:, 1]))
print("check C = Q L Q^T   :", np.allclose(evecs @ np.diag(evals) @ evecs.T, C))"""),
    new_code_cell("""ts = (tests - tests.mean(0)) / tests.std(0)          # standardise so both axes are comparable
evals_s, evecs_s = np.linalg.eigh(np.cov(ts.T))
fig, ax = new_figure("Eigenvectors of the covariance = principal axes", "Vref (z)", "Idd (z)")
ax.scatter(ts[:, 0], ts[:, 1], s=6, alpha=0.4)
for lam, v in zip(evals_s, evecs_s.T):
    ax.annotate("", xy=2 * np.sqrt(lam) * v, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="C3", lw=2.5))
ax.set_aspect("equal");"""),
    # ---------------- 8 SVD
    new_markdown_cell(r"""## 8. Singular value decomposition (SVD): every matrix is rotate, stretch, rotate

Eigen-decomposition needs a square (and ideally symmetric) matrix. The SVD works for **any** $A\in\mathbb{R}^{m\times n}$:
$$A = U\,\Sigma\,V^\top,$$
$V$ ($n\times n$, orthogonal): a rotation of the input space; $\Sigma$: non-negative stretches
$\sigma_1\ge\sigma_2\ge\dots\ge0$ along the axes; $U$ ($m\times m$, orthogonal): a rotation in the output space.
The unit circle becomes an ellipse whose semi-axes have lengths $\sigma_i$ along the columns of $U$.

**Link to eigen.** $A^\top A = V\Sigma^\top U^\top U\Sigma V^\top = V(\Sigma^\top\Sigma)V^\top$, so the columns of $V$ are the
eigenvectors of $A^\top A$ and $\sigma_i^2$ are its eigenvalues.

**Link to PCA.** If $X_c$ is the column-centred data matrix ($m$ dies $\times$ $n$ tests), then
$C = X_c^\top X_c/(m-1)$, so the right singular vectors of $X_c$ are the principal directions and
$\sigma_i^2/(m-1)$ are the PCA variances. sklearn's `PCA` computes exactly this SVD.

**Low-rank approximation.** Keeping only the $k$ largest terms, $A_k = \sum_{i=1}^{k}\sigma_i\mathbf{u}_i\mathbf{v}_i^\top$, gives
the best rank-$k$ approximation (Eckart-Young). This is compression, denoising and PCA in one line.

**Condition number** $\kappa = \sigma_1/\sigma_n$; the pseudo-inverse $A^+ = V\Sigma^+U^\top$ gives the least-squares
solution $\hat{\boldsymbol\theta} = X^+\mathbf{y}$, even when $X$ is rank deficient (minimum-norm solution)."""),
    new_code_cell("""Xc = tests - tests.mean(0)
U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
print("singular values:", s)
print("PCA variances from SVD   :", s ** 2 / (len(Xc) - 1))
print("eigenvalues of covariance:", np.sort(np.linalg.eigvalsh(np.cov(tests.T)))[::-1])
print("rank-1 approximation error (Frobenius):", np.linalg.norm(Xc - s[0] * np.outer(U[:, 0], Vt[0])),
      "= sigma_2 =", s[1])
print("pinv least squares for the calibration:", np.linalg.pinv(X) @ y)
print("condition number of X:", np.linalg.cond(X), "  of X^T X:", np.linalg.cond(X.T @ X), "(~ squared)")"""),
    # ---------------- 9 norms
    new_markdown_cell(r"""## 9. Norms: how big is a vector?

$$\lVert\mathbf{x}\rVert_1=\sum_i|x_i|,\qquad \lVert\mathbf{x}\rVert_2=\sqrt{\textstyle\sum_i x_i^2},\qquad
\lVert\mathbf{x}\rVert_\infty=\max_i|x_i|,\qquad \lVert A\rVert_F=\sqrt{\textstyle\sum_{ij}A_{ij}^2}.$$
Test-engineering reading of a residual vector: $L_\infty$ = worst-case error (what a spec limit checks),
$L_2$ = RMS-type error (what least squares minimises), $L_1$ = total absolute error (robust to outliers).
In ML: ridge regression penalises $\lVert\mathbf{w}\rVert_2^2$, lasso penalises $\lVert\mathbf{w}\rVert_1$ (m08); the unit
"balls" of the two norms (circle vs diamond) explain why lasso sets coefficients exactly to zero."""),
    new_code_cell("""e = 1e3 * (corrected - v_applied)      # residual after calibration, mV
print("L1   =", np.abs(e).sum(), "  numpy", np.linalg.norm(e, 1))
print("L2   =", np.sqrt((e ** 2).sum()), "  numpy", np.linalg.norm(e))
print("Linf =", np.abs(e).max(), "  numpy", np.linalg.norm(e, np.inf))
print("Frobenius of A:", np.sqrt((A ** 2).sum()), " numpy", np.linalg.norm(A, "fro"))"""),
    # ---------------- 10 where used
    new_markdown_cell(r"""## 10. Where this is used in ML

| Concept | Where it comes back |
|---|---|
| Data matrix $X$, broadcasting | every module: rows = dies, columns = tests; centring/scaling (m07+) |
| Dot product, cosine | linear model score $\mathbf{w}^\top\mathbf{x}+b$ (m07, m09, m14), kNN distances (m13), attention scores (m35) |
| Projection, normal equations | linear regression (m07), ridge $= (X^\top X+\lambda I)^{-1}X^\top\mathbf{y}$ (m08) |
| Rank, condition number | collinear / redundant tests, unstable coefficients, why we regularise (m08) |
| Matrix multiply | every neural-network layer $\mathbf{h}=\sigma(W\mathbf{x}+\mathbf{b})$ (m31) |
| Eigen-decomposition | PCA (m22), LDA (m12), Gaussian covariances (m19, m27) |
| SVD | PCA, pseudo-inverse least squares, low-rank denoising (m22) |
| Norms | loss functions, L1/L2 regularisation (m08, m32) |

**What this module does not cover:** numerical stability beyond the condition number, sparse matrices, complex
eigenvalues (non-symmetric matrices can rotate, e.g. a pure rotation has no real eigenvectors).

Next: **m02 calculus & gradients**, then do `assignment.ipynb`."""),
]

TASKS = [
    (r"**Task 1.** Write `cosine_similarity(a, b)` returning $\mathbf{a}^\top\mathbf{b}/(\lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert)$. Use `@` and `np.sqrt` (not `np.linalg.norm`).",
     "def cosine_similarity(a, b):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def cosine_similarity(a, b):\n    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)\n    return (a @ b) / (np.sqrt(a @ a) * np.sqrt(b @ b))",
     "check_function(\"cosine_similarity\", cosine_similarity, [\n    (([1.0, 0.0], [0.0, 2.0]), 0.0),\n    (([1.0, 1.0], [2.0, 2.0]), 1.0),\n    (([3.0, 1.0], [2.0, 2.0]), 8.0 / (np.sqrt(10) * np.sqrt(8))),\n    (([1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]), -1.0)])"),
    (r"**Task 2.** Write `project(a, b)` returning the projection of $\mathbf{a}$ onto $\mathbf{b}$: $\frac{\mathbf{b}^\top\mathbf{a}}{\mathbf{b}^\top\mathbf{b}}\mathbf{b}$.",
     "def project(a, b):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def project(a, b):\n    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)\n    return (b @ a) / (b @ b) * b",
     "check_function(\"project\", project, [\n    (([3.0, 1.0], [2.0, 2.0]), np.array([2.0, 2.0])),\n    (([1.0, 5.0], [1.0, 0.0]), np.array([1.0, 0.0])),\n    (([1.0, 2.0, 2.0], [0.0, 0.0, 3.0]), np.array([0.0, 0.0, 2.0]))])"),
    (r"**Task 3.** Write `matmul(A, B)` **with loops** (no `@`, no `np.dot`): $C_{ij}=\sum_p A_{ip}B_{pj}$. Return a NumPy array.",
     "def matmul(A, B):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def matmul(A, B):\n    A = np.asarray(A, dtype=float); B = np.asarray(B, dtype=float)\n    C = np.zeros((A.shape[0], B.shape[1]))\n    for i in range(A.shape[0]):\n        for j in range(B.shape[1]):\n            for p in range(A.shape[1]):\n                C[i, j] += A[i, p] * B[p, j]\n    return C",
     "_r = np.random.default_rng(5)\n_A, _B = _r.normal(size=(3, 4)), _r.normal(size=(4, 2))\ncheck_function(\"matmul\", matmul, [((_A, _B), _A @ _B), (([[1, 2], [3, 4]], [[0, 1], [1, 0]]), np.array([[2.0, 1.0], [4.0, 3.0]]))])"),
    (r"**Task 4.** Write `inv2(A)` for a $2\times2$ matrix using $A^{-1}=\frac{1}{ad-bc}\begin{bmatrix}d&-b\\-c&a\end{bmatrix}$ (no `np.linalg`).",
     "def inv2(A):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def inv2(A):\n    A = np.asarray(A, dtype=float)\n    (a, b), (c, d) = A\n    return np.array([[d, -b], [-c, a]]) / (a * d - b * c)",
     "check_function(\"inv2\", inv2, [(([[2.0, 1.0], [0.5, 1.0]],), np.linalg.inv([[2.0, 1.0], [0.5, 1.0]])),\n                               (([[4.0, 7.0], [2.0, 6.0]],), np.linalg.inv([[4.0, 7.0], [2.0, 6.0]]))])"),
    (r"**Task 5.** Build the calibration design matrix `X_cal` ($11\times2$): first column `v_applied`, second column ones.",
     "X_cal = None  # YOUR CODE HERE",
     "X_cal = np.column_stack([v_applied, np.ones_like(v_applied)])",
     "check_array(\"X_cal\", X_cal, np.vstack([v_applied, np.ones(11)]).T)"),
    (r"**Task 6.** Solve the normal equations $X^\top X\boldsymbol\theta = X^\top\mathbf{y}$ with `np.linalg.solve` for `theta_hat = [gain, offset]` (use `y = v_read`).",
     "theta_hat = None  # YOUR CODE HERE",
     "theta_hat = np.linalg.solve(X_cal.T @ X_cal, X_cal.T @ v_read)",
     "check_array(\"theta_hat\", theta_hat, np.polyfit(v_applied, v_read, 1), tol=1e-8)"),
    (r"**Task 7.** Compute the worst-case ($L_\infty$) error in **mV** after correcting the readings with your fit: `corrected = (v_read - offset) / gain`, store `worst_mV = max |corrected - v_applied| * 1000`.",
     "worst_mV = None  # YOUR CODE HERE",
     "gain, offset = theta_hat\ncorrected = (v_read - offset) / gain\nworst_mV = np.abs(corrected - v_applied).max() * 1000",
     "_g, _o = np.polyfit(v_applied, v_read, 1)\ncheck(\"worst_mV\", worst_mV, 1000 * np.max(np.abs((v_read - _o) / _g - v_applied)), tol=1e-6)"),
    (r"**Task 8.** Write `power_iteration(A, n_iter=500)` returning the dominant eigenvalue $\mathbf{v}^\top A\mathbf{v}$ (start from `np.ones`, normalise every step). It is tested on the covariance of `tests`.",
     "def power_iteration(A, n_iter=500):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def power_iteration(A, n_iter=500):\n    A = np.asarray(A, dtype=float)\n    v = np.ones(A.shape[0])\n    for _ in range(n_iter):\n        v = A @ v\n        v /= np.linalg.norm(v)\n    return v @ A @ v",
     "_C = np.cov(tests.T)\ncheck_function(\"power_iteration\", power_iteration, [((_C,), np.linalg.eigvalsh(_C).max()),\n    (([[2.0, 1.0], [1.0, 2.0]],), 3.0)], tol=1e-8)"),
    (r"**Task 9.** Using `np.linalg.svd`, build the best **rank-1** approximation `M1` of `M = tests - tests.mean(0)`: $\sigma_1\mathbf{u}_1\mathbf{v}_1^\top$.",
     "M = tests - tests.mean(0)\nM1 = None  # YOUR CODE HERE",
     "M = tests - tests.mean(0)\nU, s, Vt = np.linalg.svd(M, full_matrices=False)\nM1 = s[0] * np.outer(U[:, 0], Vt[0])",
     "_U, _s, _Vt = np.linalg.svd(tests - tests.mean(0), full_matrices=False)\ncheck_array(\"M1\", M1, _s[0] * np.outer(_U[:, 0], _Vt[0]), tol=1e-8)"),
    (r"**Task 10.** How many independent columns does `D = np.column_stack([tests[:, 0], tests[:, 1], 2 * tests[:, 0] - tests[:, 1]])` have? Store `rank_D` (use `np.linalg.matrix_rank`) and think about why.",
     "D = np.column_stack([tests[:, 0], tests[:, 1], 2 * tests[:, 0] - tests[:, 1]])\nrank_D = None  # YOUR CODE HERE",
     "D = np.column_stack([tests[:, 0], tests[:, 1], 2 * tests[:, 0] - tests[:, 1]])\nrank_D = int(np.linalg.matrix_rank(D))",
     "check(\"rank_D\", rank_D, 2)"),
]


def build(kind: str):
    cells = [new_markdown_cell(f"# m01 Linear algebra: {kind}\n\nWrite your code in the cells marked `# YOUR CODE HERE`, "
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
