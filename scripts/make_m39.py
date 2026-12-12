"""Generate the m39 graph neural network notebooks (lesson, assignment, solution) with nbformat.
Run: conda run -n ds_learning python scripts/make_m39.py
Idempotent: overwrites the three notebooks in modules/b5_deep_learning/m39_gnn/.
Follows the full 8-part model template (course/module_template.md), same structure as make_m22.py.
Data: dslearn/data_m39_m40.py (wafer_die_graph, netlist_graph, block_adjacency, norm_adj, laplacian).
"""
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
OUT = Path(__file__).resolve().parent.parent / "modules" / "b5_deep_learning" / "m39_gnn"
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
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import roc_auc_score
from dslearn.data_m39_m40 import wafer_die_graph, die_adjacency, block_adjacency, netlist_graph, norm_adj, laplacian
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m39_gnn")
use_style()
np.set_printoptions(precision=4, suppress=True)
pd.set_option("display.precision", 4)
tf.config.experimental.enable_tensor_float_32_execution(False)   # exact float32 matmuls (TF32 would round to ~1e-3)
GPUS = tf.config.list_physical_devices("GPU")
print("TensorFlow", tf.__version__, "| GPUs:", GPUS)
if not GPUS:
    print("WARNING: NO GPU VISIBLE - this notebook is running on the CPU (results are the same, only slower).")
"""
LESSON = []
# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m39 Graph neural networks (GNN): lesson
**Question the model answers:** *"My data is not a flat table: the rows are connected. Nets in a netlist share devices, dies on a wafer touch their neighbours. How do I let each row borrow evidence from the rows it is connected to, learn how much to borrow, and still predict for a graph I have never seen?"*
A **graph neural network** keeps the table of node features $X$ (one row per net or die) and adds the **graph** (who is connected to whom). Each layer lets every node collect the features of its neighbours (**message passing**), mix them with its own, and transform them with a learned weight matrix. After $L$ layers a node "sees" everything within $L$ hops. The **graph convolutional network** (GCN) is the simplest and most used version:
$$H' = \sigma\!\left(\tilde D^{-1/2}(A + I)\tilde D^{-1/2}\, H\, W\right).$$
| Part | Content |
|---|---|
| 1 | How it thinks: a small netlist, one round of message passing by hand |
| 2 | The math: adjacency, degree, Laplacian and its quadratic form, normalised Laplacian spectrum, why the GCN propagation matrix is $\tilde D^{-1/2}\tilde A\tilde D^{-1/2}$, the layer, its backprop, over-smoothing as a power iteration |
| 3 | Build it from scratch (NumPy): Laplacian facts, 2-layer GCN forward + backward, matched to TensorFlow `GradientTape` and a finite-difference check; a Keras `GCNConv` layer with the same weights |
| 4 | Statistics: homophily, the "is the graph useful?" permutation test, over-smoothing measured with the Dirichlet energy |
| 5 | Data: building the graph (netlist, wafer grid), node features, scaling, transductive vs inductive splits |
| 6 | Library version: a GCN in TensorFlow trained on the GPU, every hyperparameter explained; depth sweep |
| 7 | Failure modes, each with a check: over-smoothing, heterophily (wrong graph), feature scale, leakage through the split |
| 8 | Apply to test data: wafer die-neighbour graph for FT-fail prediction, compared with m13 kNN and the m25 neighbour residual; graded assignment |
**Prerequisites:** m01 (eigenvectors, power iteration), m02 (chain rule), m13 (kNN, wafer neighbourhood smoothing), m25 (spatial nearest-neighbour residual, NNR), m31 (MLP and backprop), m32 (Adam, dropout).
**References used in this module**
- Deep Learning (Goodfellow, Bengio & Courville) › Convolutional Networks › Structured Outputs › p.375 (refining per-pixel predictions with the interactions between neighbouring pixels, repeating the same refinement step with shared weights: the grid special case of message passing on a graph).
- Deep Learning (Goodfellow, Bengio & Courville) › Regularization for Deep Learning › Dropout › p.281 (dropout is less effective when very few labelled examples are available, and for linear models it acts like an L2 penalty: relevant to semi-supervised node classification with 20 % labelled nets).
- Kipf & Welling, *Semi-Supervised Classification with Graph Convolutional Networks* (ICLR 2017) for the GCN layer (not in the course library; cited from the original paper).
"""),
code(SETUP_LESSON)]
# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks
Take a tiny netlist: 6 nets, an edge where two nets share a device. Net 0 has a weak fault signature (say an IDDQ delta of 1.0, while the test noise is about 1). On its own that is not convincing. But nets 1 and 2, which are wired to it, also read high: a defect disturbs a whole **logic cone**, so faulty nets come in connected groups. A human diagnoser would say "the neighbourhood of net 0 looks bad". A GNN layer does exactly this, for every net at once:
1. **message:** every neighbour sends its feature vector;
2. **aggregate:** the node averages the messages (plus its own vector, the *self loop*);
3. **update:** multiply by a learned weight matrix $W$ and apply a non-linearity.
The weights $W$ are shared by all nodes (like a convolution kernel is shared by all pixels), so the same layer works on a graph of any size and shape: a 400-net block or a 441-die wafer.
**Analogy:** a rumour network. After one round every person knows the average opinion of their friends; after two rounds, of their friends' friends. After many rounds everybody has the same opinion: that is **over-smoothing** (Part 2.6).
"""),
code(r"""
edges = [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (4, 5), (3, 5)]
A6 = np.zeros((6, 6))
for i, j in edges:
    A6[i, j] = A6[j, i] = 1.0
x6 = np.array([1.0, 0.9, 1.1, -0.2, 0.1, -0.4])          # IDDQ signature per net (noise sd about 1)
A6_hat = norm_adj(A6)                                     # D^-1/2 (A + I) D^-1/2
pos = np.array([[0, 1], [-0.8, 0.3], [0.6, 0.2], [0.2, -0.8], [-0.6, -1.6], [1.0, -1.6]])
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, vals, ttl in [(axes[0], x6, "raw signature x"), (axes[1], A6_hat @ x6, r"after one round: $\hat A x$")]:
    for i, j in edges:
        ax.plot(*pos[[i, j]].T, color="grey", lw=1.5, zorder=1)
    sc = ax.scatter(*pos.T, c=vals, cmap="coolwarm", vmin=-1.2, vmax=1.2, s=900, zorder=2, edgecolors="k")
    for k in range(6):
        ax.text(*pos[k], f"{k}\n{vals[k]:.2f}", ha="center", va="center", fontsize=9)
    ax.set_title(ttl)
    ax.axis("off")
plt.tight_layout()
plt.show()
print("A_hat (rows = how much each net listens to every other net):\n", A6_hat.round(3))
""")]
# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math, step by step
### 2.1 Graph, adjacency, degree
A graph $G = (V, E)$ has $n$ nodes and a set of edges. The **adjacency matrix** $A \in \{0,1\}^{n\times n}$ has $A_{ij} = 1$ if $i$ and $j$ are connected (undirected: $A = A^\top$; no self edges: $A_{ii} = 0$). Edge weights (e.g. 1/distance) are allowed: $A_{ij} \ge 0$. The **degree** $d_i = \sum_j A_{ij}$ is the number of neighbours, $D = \operatorname{diag}(d)$. Node features: $X \in \mathbb{R}^{n\times p}$.
### 2.2 The Laplacian and its quadratic form
$L = D - A$. For any signal $x \in \mathbb{R}^n$ on the nodes,
$$x^\top L x = \sum_i d_i x_i^2 - \sum_{i,j} A_{ij}x_i x_j = \tfrac12\sum_{i,j} A_{ij}\,(x_i - x_j)^2 \;\ge 0.$$
(Expand $\tfrac12\sum_{ij}A_{ij}(x_i^2 - 2x_ix_j + x_j^2)$: the two squared terms each give $\tfrac12\sum_i d_ix_i^2$.) So $x^\top L x$, the **Dirichlet energy**, measures how much the signal *changes across edges*: 0 for a signal that is constant on every connected component, large for a signal that jumps between neighbours. Consequences:
- $L$ is symmetric positive semi-definite; its eigenvalues are $0 = \mu_1 \le \mu_2 \le \dots$.
- $L\mathbf 1 = 0$; the **number of zero eigenvalues = the number of connected components** (one constant vector per component).
- Eigenvectors with small $\mu$ are smooth on the graph (low "graph frequency"), those with large $\mu$ oscillate: the graph Fourier basis.
### 2.3 The normalised Laplacian
High-degree nodes dominate $L$. Normalising by the degrees gives
$$L_{\text{sym}} = D^{-1/2} L D^{-1/2} = I - D^{-1/2} A D^{-1/2},\qquad 0 \le \mu_k(L_{\text{sym}}) \le 2.$$
(The upper bound: $x^\top D^{-1/2}(D + A)D^{-1/2}x = \tfrac12\sum A_{ij}(y_i + y_j)^2 \ge 0$ with $y = D^{-1/2}x$, so $I + D^{-1/2}AD^{-1/2} \succeq 0$, i.e. $\mu \le 2$; equality only for a bipartite component.)
### 2.4 From a spectral filter to the GCN layer
A **graph convolution** filters a signal in the graph Fourier basis: $g_\theta(L_{\text{sym}})\,x$. Approximate the filter by a first-order polynomial, $g_\theta(L_{\text{sym}}) \approx \theta_0 I + \theta_1(L_{\text{sym}} - I) = \theta_0 I - \theta_1 D^{-1/2}AD^{-1/2}$ (using $\mu_{\max}\approx 2$), and tie $\theta = \theta_0 = -\theta_1$: $\theta\,(I + D^{-1/2}AD^{-1/2})$. Its eigenvalues lie in $[0, 2]$, so stacking layers can blow signals up. Kipf & Welling's **renormalisation trick** adds the self loop *before* normalising:
$$\tilde A = A + I,\qquad \tilde d_i = d_i + 1,\qquad \hat A = \tilde D^{-1/2}\tilde A\,\tilde D^{-1/2},\qquad \hat A_{ij} = \frac{\tilde A_{ij}}{\sqrt{\tilde d_i\,\tilde d_j}}.$$
$\hat A$ is symmetric with eigenvalues in $(-1, 1]$; the largest is exactly 1 with eigenvector $\propto \tilde D^{1/2}\mathbf 1$. With $p$ input and $h$ output channels, $\theta$ becomes a matrix $W \in \mathbb{R}^{p\times h}$:
$$\boxed{H^{(l+1)} = \sigma\!\left(\hat A\, H^{(l)} W^{(l)} + b^{(l)}\right)},\qquad H^{(0)} = X.$$
Row $i$: $h_i' = \sigma\big(\sum_{j \in N(i)\cup\{i\}} \frac{1}{\sqrt{\tilde d_i\tilde d_j}}\, h_j W\big)$: a **degree-weighted mean of the neighbours and itself**, then the same linear map for every node. A generalised self-loop weight $s$ ($\tilde A = A + sI$) controls how much a node trusts itself vs its neighbours; $s = 1$ is the standard GCN.
### 2.5 Message passing (the general family)
$$m_i = \operatorname{AGG}\{\,\phi(h_i, h_j, e_{ij}) : j \in N(i)\,\},\qquad h_i' = \psi(h_i, m_i).$$
GCN: $\phi = h_j W/\sqrt{\tilde d_i\tilde d_j}$, AGG = sum, self loop inside. GraphSAGE: AGG = mean, $\psi$ = concatenate own and mean, then a dense layer. GAT: weights $\alpha_{ij}$ learned by attention (m35). GIN: AGG = sum, $\psi$ = an MLP (as expressive as the Weisfeiler-Lehman graph test).
### 2.6 Backprop through a GCN layer
Two-layer GCN for a binary node label: $Z_1 = \hat A X W_1$, $H_1 = \operatorname{ReLU}(Z_1)$, $z = \hat A H_1 W_2$ ($n\times 1$), $p = \sigma(z)$, loss $\mathcal L = -\frac1{|M|}\sum_{i\in M}[y_i\log p_i + (1-y_i)\log(1-p_i)]$ over the labelled set $M$. Chain rule (m02, m31), using $\partial\mathcal L/\partial z_i = (p_i - y_i)/|M|$ for $i\in M$ (0 otherwise) $=: \delta$:
$$\frac{\partial\mathcal L}{\partial W_2} = (\hat A H_1)^\top \delta,\qquad \frac{\partial\mathcal L}{\partial H_1} = \hat A^\top \delta\, W_2^\top,\qquad \frac{\partial\mathcal L}{\partial Z_1} = \frac{\partial\mathcal L}{\partial H_1}\odot \mathbb 1[Z_1 > 0],\qquad \frac{\partial\mathcal L}{\partial W_1} = (\hat A X)^\top \frac{\partial\mathcal L}{\partial Z_1}.$$
The only new piece versus an MLP is the extra multiplication by $\hat A^\top$ ($= \hat A$): **the gradient also flows along the edges**, so an unlabelled node still shapes the weights through its labelled neighbours. That is why GCNs work well semi-supervised.
### 2.7 Over-smoothing = a power iteration
Without weights and non-linearities, $L$ layers compute $\hat A^L X$. Write $\hat A = \sum_k \lambda_k u_k u_k^\top$ with $\lambda_1 = 1 > |\lambda_k|$ (connected graph):
$$\hat A^L X = u_1 u_1^\top X + \sum_{k\ge 2} \lambda_k^L\, u_k u_k^\top X \;\xrightarrow{L\to\infty}\; u_1 u_1^\top X,\qquad u_1 \propto \tilde D^{1/2}\mathbf 1.$$
Every row becomes $\sqrt{\tilde d_i}\times$ (the same vector): the nodes become indistinguishable except for their degree. This is the power iteration of m01 applied to $\hat A$. The normalised Dirichlet energy $\operatorname{tr}(H^\top L_{\text{sym}}' H)/\|H\|_F^2$ (with $L' = I - \hat A$) falls towards 0. A few layers (2-3) smooth away noise; many layers smooth away the signal. Weights and ReLUs slow this down but do not stop it.
### 2.8 Links to earlier modules
- **m13 kNN wafer smoothing** = one round of $D^{-1}A\,x$ (mean of the neighbours, no learned weights, no self loop).
- **m25 neighbour residual (NNR)** = $x - \operatorname{median}_{N(i)}x$: a *high-pass* filter ($\approx L$ applied to $x$), the opposite of the GCN's low-pass $\hat A$. It finds a die that disagrees with its neighbours; the GCN finds a neighbourhood that is bad as a whole.
- **SGC (simplified graph convolution)**: drop the non-linearities, $p = \sigma(\hat A^K X w)$: a logistic regression on pre-smoothed features. A strong baseline (Part 4, Part 8).
""")]
# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy only)
First the Laplacian facts of Part 2 on the 400-net netlist graph (8 blocks of 50 nets, 3 defect roots, nets within 2 hops of a root are faulty).
"""),
code(r"""
G = netlist_graph(seed=0)
A = G["A"]
Xraw, y = G["X"], G["y"]
n = len(y)
X = (Xraw - Xraw.mean(0)) / Xraw.std(0)                  # standardise every node feature
print(f"{n} nets, {int(A.sum() / 2)} edges, mean degree {A.sum(1).mean():.2f}, faulty nets {y.sum()} ({y.mean():.1%})")
L = laplacian(A)
mu = np.linalg.eigvalsh(L)
n_comp, _ = connected_components(sparse.csr_matrix(A), directed=False)
check("L 1 = 0 (rows of the Laplacian sum to 0)", float(np.abs(L @ np.ones(n)).max()), 0.0, tol=1e-12)
check("number of zero eigenvalues of L = number of connected components", int((mu < 1e-9).sum()), int(n_comp))
xs = np.random.default_rng(0).normal(size=n)
check("x'Lx = 1/2 sum_ij A_ij (x_i - x_j)^2 (Dirichlet energy)", xs @ L @ xs, 0.5 * (A * (xs[:, None] - xs[None, :]) ** 2).sum(), tol=1e-10)
mu_sym = np.linalg.eigvalsh(laplacian(A, normalised=True))
check("normalised Laplacian eigenvalues lie in [0, 2]", bool(mu_sym.min() > -1e-10 and mu_sym.max() < 2 + 1e-10), True)
A_hat = norm_adj(A)
lam_hat = np.linalg.eigvalsh(A_hat)
check("A_hat eigenvalues in (-1, 1]", bool(lam_hat.min() > -1 and abs(lam_hat.max() - 1) < 1e-10), True)
u1 = np.linalg.eigh(A_hat)[1][:, -1]
dt = A.sum(1) + 1
check_array("top eigenvector of A_hat is proportional to sqrt(degree + 1)", np.abs(u1), np.sqrt(dt) / np.linalg.norm(np.sqrt(dt)), tol=1e-8)
print(f"connected components: {n_comp}; A_hat eigenvalues from {lam_hat.min():.3f} to {lam_hat.max():.3f}")
"""),
md(r"""
Now the 2-layer GCN: forward pass, loss on a labelled mask (20 % of the nets), the manual backward pass of Part 2.6, and three independent checks: TensorFlow `GradientTape` with the same weights (float64), and central finite differences on a few weights.
"""),
code(r"""
rng = np.random.default_rng(1)
labelled = rng.uniform(size=n) < 0.20                    # semi-supervised: only 20 % of the nets have a label
W1 = rng.normal(0, 0.5, (4, 8))
W2 = rng.normal(0, 0.5, (8, 1))
def gcn_forward(W1, W2, A_hat=A_hat, X=X):
    Z1 = A_hat @ X @ W1
    H1 = np.maximum(Z1, 0.0)
    z = (A_hat @ H1 @ W2)[:, 0]
    return Z1, H1, z
def gcn_loss(W1, W2, mask=labelled):
    z = gcn_forward(W1, W2)[2]
    p = 1 / (1 + np.exp(-z))
    return -np.mean(y[mask] * np.log(p[mask]) + (1 - y[mask]) * np.log(1 - p[mask]))
def gcn_backward(W1, W2, mask=labelled):
    Z1, H1, z = gcn_forward(W1, W2)
    p = 1 / (1 + np.exp(-z))
    delta = np.where(mask, (p - y) / mask.sum(), 0.0)[:, None]   # dL/dz, zero for unlabelled nets
    dW2 = (A_hat @ H1).T @ delta
    dH1 = A_hat.T @ delta @ W2.T                                  # the gradient flows back along the edges
    dZ1 = dH1 * (Z1 > 0)
    dW1 = (A_hat @ X).T @ dZ1
    return dW1, dW2
dW1, dW2 = gcn_backward(W1, W2)
At, Xt = tf.constant(A_hat), tf.constant(X)
w1, w2 = tf.Variable(W1), tf.Variable(W2)
with tf.GradientTape() as tape:
    zt = tf.squeeze(At @ tf.nn.relu(At @ Xt @ w1) @ w2, 1)
    lt = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(tf.constant(y[labelled], tf.float64), tf.boolean_mask(zt, labelled)))
g1, g2 = tape.gradient(lt, [w1, w2])
check("loss: NumPy = TensorFlow", gcn_loss(W1, W2), float(lt), tol=1e-12)
check_array("dL/dW1: NumPy backprop = TF GradientTape", dW1, g1.numpy(), tol=1e-12)
check_array("dL/dW2: NumPy backprop = TF GradientTape", dW2, g2.numpy(), tol=1e-12)
fd = []
for (a, b) in [(0, 0), (1, 3), (3, 7)]:
    e = np.zeros_like(W1); e[a, b] = 1e-6
    fd.append((gcn_loss(W1 + e, W2) - gcn_loss(W1 - e, W2)) / 2e-6)
check_array("dL/dW1 = central finite difference", np.array(fd), dW1[[0, 1, 3], [0, 3, 7]], tol=1e-7)
print("max |NumPy - TF| gradient:", float(np.abs(dW1 - g1.numpy()).max()), float(np.abs(dW2 - g2.numpy()).max()),
      "| TF ran on:", w1.device)
"""),
md(r"""
The NumPy and TensorFlow gradients agree to machine precision (about 1e-17), and the finite differences to about 1e-9 (limited by the step size). Finally, the same layer as a reusable **Keras layer**: `GCNConv(units)([H, A_hat])`. We copy the NumPy weights into it and compare outputs (float32, so the tolerance is 1e-5). Note: on recent NVIDIA GPUs TensorFlow uses **TF32** for float32 matrix products by default (10-bit mantissa, errors near 1e-4); the setup cell turns it off so the match is exact to float32 precision.
"""),
code(r"""
class GCNConv(tf.keras.layers.Layer):
    # H' = activation(A_hat @ H @ W + b); A_hat is passed in as the second input (dense or tf.sparse)
    def __init__(self, units, activation=None, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.activation = tf.keras.activations.get(activation)
    def build(self, input_shape):
        p = int(input_shape[0][-1])
        self.w = self.add_weight(shape=(p, self.units), initializer="glorot_uniform", name="w")
        self.b = self.add_weight(shape=(self.units,), initializer="zeros", name="b")
    def call(self, inputs):
        H, Ah = inputs
        HW = tf.matmul(H, self.w)
        out = tf.sparse.sparse_dense_matmul(Ah, HW) if isinstance(Ah, tf.SparseTensor) else tf.matmul(Ah, HW)
        return self.activation(out + self.b)
lay1, lay2 = GCNConv(8, "relu"), GCNConv(1)
A32, X32 = tf.constant(A_hat, tf.float32), tf.constant(X, tf.float32)
_ = lay2([lay1([X32, A32]), A32])                        # build the layers
lay1.set_weights([W1.astype(np.float32), np.zeros(8, np.float32)])
lay2.set_weights([W2.astype(np.float32), np.zeros(1, np.float32)])
z_keras = lay2([lay1([X32, A32]), A32]).numpy()[:, 0]
check_array("Keras GCNConv layers = NumPy forward pass", z_keras, gcn_forward(W1, W2)[2], tol=1e-5)
print("max |Keras - NumPy|:", float(np.abs(z_keras - gcn_forward(W1, W2)[2]).max()))
""")]
# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. The statistics behind it
### 4.1 Homophily: does the graph agree with the label?
A GCN averages neighbours, so it helps when **connected nodes tend to share the label** (homophily). The edge homophily $h = $ share of edges whose two ends have the same label. Compare it with the value expected if labels were placed at random with the same class shares, $\pi^2 + (1-\pi)^2$.
"""),
code(r"""
iu, ju = np.nonzero(np.triu(A, 1))
h_edge = float(np.mean(y[iu] == y[ju]))
pi = y.mean()
h_rand = pi ** 2 + (1 - pi) ** 2
print(f"edge homophily h = {h_edge:.3f}  vs  {h_rand:.3f} expected with random labels")
check("the netlist graph is homophilous (h above the random level)", bool(h_edge > h_rand + 0.1), True)
"""),
md(r"""
### 4.2 Is the graph carrying the information? A permutation test
Fit the simplest graph model, **SGC**: logistic regression on $[X, \hat A^2 X]$ (own features and their 2-hop smoothed version), train on the labelled 20 %, judge the ROC-AUC on the other 80 %. Then destroy the link between graph and nodes by **shuffling the node order of the adjacency** (same degree distribution, random wiring relative to the labels) and refit 30 times. If the real AUC is far above all permuted AUCs, the graph structure, not just the features, carries the signal.
"""),
code(r"""
def sgc_auc(A_hat_, K=2, Xm=X, y_=y, mask=labelled):
    H = Xm.copy()
    for _ in range(K):
        H = A_hat_ @ H
    F = np.c_[Xm, H] if K > 0 else Xm
    m = LogisticRegression(max_iter=2000).fit(F[mask], y_[mask])
    return roc_auc_score(y_[~mask], m.predict_proba(F[~mask])[:, 1])
auc_real = sgc_auc(A_hat)
auc_own = sgc_auc(A_hat, K=0)
rp = np.random.default_rng(7)
auc_perm = []
for _ in range(30):
    pm = rp.permutation(n)
    auc_perm.append(sgc_auc(norm_adj(A[np.ix_(pm, pm)])))
auc_perm = np.array(auc_perm)
p_value = (1 + np.sum(auc_perm >= auc_real)) / (1 + len(auc_perm))
print(f"own features only AUC {auc_own:.3f} | SGC on the real graph {auc_real:.3f} | permuted graphs {auc_perm.mean():.3f} +- {auc_perm.std():.3f}")
print(f"permutation p-value = {p_value:.3f} (smallest possible with 30 permutations: {1 / 31:.3f})")
check("the real graph beats every permuted graph", bool(auc_real > auc_perm.max()), True)
"""),
md(r"""
### 4.3 Over-smoothing, measured
Propagate $K$ times, $H_K = \hat A^K X$, and track (a) the **normalised Dirichlet energy** $E_K = \operatorname{tr}(H_K^\top (I-\hat A) H_K)/\|H_K\|_F^2$ (0 = every node has the same features up to the degree factor) and (b) the AUC of a logistic regression on $H_K$ alone. The energy falls monotonically (Part 2.7: every eigen-component except $u_1$ is damped by $\lambda_k^K$); the AUC first rises (noise is averaged away) and then falls (the signal is averaged away too).
"""),
code(r"""
Ks = list(range(0, 21))
E_K, auc_K = [], []
H = X.copy()
Lp = np.eye(n) - A_hat
for K in Ks:
    if K > 0:
        H = A_hat @ H
    E_K.append(float(np.trace(H.T @ Lp @ H) / (H ** 2).sum()))
    m = LogisticRegression(max_iter=2000).fit(H[labelled], y[labelled])
    auc_K.append(roc_auc_score(y[~labelled], m.predict_proba(H[~labelled])[:, 1]))
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(Ks, E_K, "o-")
axes[0].set(xlabel="propagation steps K", ylabel="normalised Dirichlet energy", title="Signals become flat on the graph", yscale="log")
axes[1].plot(Ks, auc_K, "o-", color="C1")
axes[1].set(xlabel="propagation steps K", ylabel="ROC-AUC on unlabelled nets", title="Smoothing helps, then hurts")
plt.tight_layout()
plt.show()
K_best = Ks[int(np.argmax(auc_K))]
print(f"best K = {K_best} (AUC {max(auc_K):.3f}); K = 0: {auc_K[0]:.3f}; K = 20: {auc_K[-1]:.3f}")
check("Dirichlet energy decreases with every propagation step", bool(np.all(np.diff(E_K) < 0)), True)
check("over-smoothing: K = 20 is worse than the best K", bool(auc_K[-1] < max(auc_K) - 0.02), True)
""")]
# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data: what a GNN needs
| Topic | What to do | Why |
|---|---|---|
| The graph | Netlist: node = net, edge = two nets on the same device (or a bipartite net-device graph). Wafer: node = die, edge = 8 (or 4) grid neighbours; optionally same reticle position across wafers. | The edges encode *your* prior about who should influence whom; a wrong graph hurts (7.2) |
| Edge weights | 0/1 first; weights (1/distance, shared device count) only if they have a physical meaning | $\hat A$ handles weights directly |
| Self loops | always (the $+I$); tune the weight $s$ if a node's own reading is much more reliable than its neighbours' | without them a node forgets its own features |
| Node features | same preparation as for an MLP: numeric, log-transform skewed tests (leakage), **standardise with the training nodes' statistics** | the layer is linear in $H$; unscaled features dominate (7.3) |
| Missing nodes | dies not tested / edge dies: leave them out of the graph, or keep them with a "missing" indicator and imputed features | a missing neighbour changes the degree normalisation, not the formula |
| Size | a dense $\hat A$ is $n^2$ memory: up to about 5 000 nodes; above that use `tf.sparse` (Part 6) | a wafer of 441 dies is tiny; a full-chip netlist (millions of nets) needs sparse and mini-batch sampling (GraphSAGE) |
| Transductive split | one graph, some nodes labelled: train on labelled nodes, predict the rest; features of test nodes **are** used (that is allowed, their labels are not) | netlist diagnosis: a few nets confirmed by physical failure analysis |
| Inductive split | many graphs: train on some wafers, test on **other wafers** | the WS->FT use case: the model must work on the next wafer |
| Leakage | never split dies of one wafer at random when the label is spatially clustered: neighbours in train "tell" the test die its label | split by wafer or lot (m41) |
"""),
code(r"""
wdf = wafer_die_graph(n_wafers=8, seed=0)
FEATS = wdf.attrs["features"]
one = wdf[wdf["wafer"] == 0]
Aw = die_adjacency(one["x"], one["y"], 8)
deg = Aw.sum(1)
print(f"{len(wdf)} dies on {wdf['wafer'].nunique()} wafers ({len(one)} per wafer), FT fail rate {wdf['ft_fail'].mean():.3f}")
print("degree counts on one wafer (8-neighbour grid):", dict(zip(*np.unique(deg, return_counts=True))))
print("edge dies have fewer neighbours: the degree normalisation of A_hat makes their average comparable to an inner die's")
""")]
# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library version: a GCN in TensorFlow on the GPU
Keras has no built-in graph layer; we use the `GCNConv` layer of Part 3 inside a small `tf.Module` with an explicit training loop (TF-GNN and Spektral exist as libraries, but a 30-line model is easier to understand and to check). $\hat A$ is stored as a `tf.SparseTensor` so memory grows with the number of edges, not $n^2$.
| Hyperparameter | Plain words | Recommended | Why |
|---|---|---|---|
| layers $L$ | how many hops a node can see | **2** (sometimes 3) | Part 4.3 / 6.2: more layers over-smooth |
| hidden units | width of each layer's feature vector | 16-64 | graphs of a few hundred labelled nodes overfit wide layers |
| self-loop weight $s$ | trust in the node's own features vs its neighbours | 1 (standard GCN) | raise it when the node's own test is precise |
| dropout rate | randomly zero a share of the input features of each layer while training | 0.3-0.5 | few labels: strong regularisation is needed (Goodfellow p.281) |
| L2 weight decay | penalty $\lambda\sum\|W\|^2$ on the weights | 5e-4 | the original GCN value; also controls overfitting |
| learning rate (Adam) | step size | 0.01 | full-batch training on a small graph is stable at this rate |
| epochs + early stopping | training steps; stop when the validation AUC stops improving | 200-400, keep the best epoch | the loss on the labelled nodes keeps falling long after the test AUC peaks |
| class weight | weight of the rare class in the loss | only if the positive rate is < 5 % | here 26 % of the nets are faulty |
"""),
code(r"""
def to_sparse(M):
    M = sparse.coo_matrix(M)
    return tf.sparse.reorder(tf.SparseTensor(np.c_[M.row, M.col].astype(np.int64), M.data.astype(np.float32), M.shape))
class GCN(tf.Module):
    def __init__(self, dims, seed=0):
        super().__init__()
        self.layers = [GCNConv(d, "relu" if i < len(dims) - 2 else None) for i, d in enumerate(dims[1:])]
        self.n_in = dims[0]
    def __call__(self, A_sp, H, training=False, rate=0.0):
        for lay in self.layers:
            if training and rate > 0:
                H = tf.nn.dropout(H, rate)
            H = lay([H, A_sp])
        return tf.squeeze(H, 1)
    @property
    def weights(self):
        # Keras 3 layers are not tf.Modules, so collect their weights explicitly
        return [v for lay in self.layers for v in lay.trainable_weights]
def train_gcn(A_sp, Xn, y_, train_mask, val_mask, depth=2, hidden=16, rate=0.3, l2=5e-4, lr=0.01, epochs=300, seed=0):
    tf.keras.utils.set_random_seed(seed)
    model = GCN([Xn.shape[1]] + [hidden] * (depth - 1) + [1])
    Xf, yf = tf.constant(Xn, tf.float32), tf.constant(y_, tf.float32)
    model(A_sp, Xf)                                          # build the weights
    opt = tf.keras.optimizers.Adam(lr)
    tm = tf.constant(train_mask)
    @tf.function
    def step():
        with tf.GradientTape() as tape:
            z = model(A_sp, Xf, training=True, rate=rate)
            loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(tf.boolean_mask(yf, tm), tf.boolean_mask(z, tm)))
            loss += l2 * tf.add_n([tf.nn.l2_loss(lay.w) for lay in model.layers])
        grads = tape.gradient(loss, [v.value for v in model.weights])
        opt.apply_gradients(zip(grads, model.weights))
        return loss
    best, best_w, hist = -1.0, None, []
    for ep in range(epochs):
        step()
        if ep % 10 == 9:
            zv = model(A_sp, Xf).numpy()
            auc_v = roc_auc_score(y_[val_mask], zv[val_mask])
            hist.append((ep + 1, auc_v))
            if auc_v > best:
                best, best_w = auc_v, [v.numpy() for v in model.weights]
    for v, w in zip(model.weights, best_w):
        v.assign(w)
    return model, best, hist
rs = np.random.default_rng(3)
u = rs.uniform(size=n)
val_m = (~labelled) & (u < 0.25)                              # a validation share of the unlabelled nets for early stopping
test_m = (~labelled) & ~val_m
A_sp = to_sparse(A_hat)
t0 = time.time()
gcn, best_val, hist = train_gcn(A_sp, X, y, labelled, val_m)
z_net = gcn(A_sp, tf.constant(X, tf.float32)).numpy()
auc_gcn_net = roc_auc_score(y[test_m], z_net[test_m])
print(f"trained in {time.time() - t0:.1f} s on {gcn.layers[0].w.value.device}; best validation AUC {best_val:.3f}")
lr_own = LogisticRegression(max_iter=2000).fit(X[labelled], y[labelled])
auc_own_net = roc_auc_score(y[test_m], lr_own.predict_proba(X[test_m])[:, 1])
print(f"test nets: own-feature logistic AUC {auc_own_net:.3f}  |  2-layer GCN AUC {auc_gcn_net:.3f}")
check("GCN beats the own-feature model on the netlist", bool(auc_gcn_net > auc_own_net + 0.05), True)
"""),
md(r"""
### 6.2 Depth sweep: over-smoothing in a trained network
Same data, 1, 2, 4 and 8 GCN layers (16 hidden units each), same training budget.
"""),
code(r"""
depth_rows = []
for depth in [1, 2, 4, 8]:
    m_d, bv, _ = train_gcn(A_sp, X, y, labelled, val_m, depth=depth)
    zd = m_d(A_sp, tf.constant(X, tf.float32)).numpy()
    depth_rows.append({"layers": depth, "receptive field (hops)": depth, "best val AUC": bv,
                       "test AUC": roc_auc_score(y[test_m], zd[test_m])})
depth_tab = pd.DataFrame(depth_rows).set_index("layers")
display(depth_tab.round(3))
check("2 layers beat 8 layers (over-smoothing)", bool(depth_tab.loc[2, "test AUC"] > depth_tab.loc[8, "test AUC"]), True)
""")]
# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes, each with a check you can run
| Failure | Symptom | Check |
|---|---|---|
| Over-smoothing | deeper = worse; all node outputs nearly equal | Dirichlet energy and AUC vs depth (4.3, 6.2); keep 2-3 layers, add residual / skip connections |
| Heterophily (wrong graph) | the GCN is *worse* than an MLP on the node features | edge homophily (4.1) and the permutation test (4.2); if neighbours disagree, use the features alone or a high-pass feature (m25 NNR) |
| Unscaled features | one feature dominates, training stalls | standardise with training statistics (Part 5) |
| Leakage through the split | random die split on a clustered wafer: great validation, poor next wafer | split by wafer / lot (Part 8) |
| Degree bias | hubs (clock / power nets) get over-smoothed, leaves under-informed | look at the error rate by degree bucket; exclude global nets (clock, VDD) from the graph |
| Too few labels | validation AUC jumps between runs | repeat with several seeds and report the spread; use early stopping on a separate validation set |
### 7.1 Heterophily: wire the nets at random
Rewire the netlist so that every net keeps its features and label but its neighbours are random (the permuted graph of 4.2). The graph now carries no information, and averaging over neighbours only dilutes each net's own signal.
"""),
code(r"""
pm = np.random.default_rng(11).permutation(n)
A_bad = norm_adj(A[np.ix_(pm, pm)])
m_bad, _, _ = train_gcn(to_sparse(A_bad), X, y, labelled, val_m)
z_bad = m_bad(to_sparse(A_bad), tf.constant(X, tf.float32)).numpy()
auc_bad = roc_auc_score(y[test_m], z_bad[test_m])
iu2, ju2 = np.nonzero(np.triu(A[np.ix_(pm, pm)], 1))
print(f"random wiring: edge homophily {np.mean(y[iu2] == y[ju2]):.3f} (random level {h_rand:.3f}); GCN AUC {auc_bad:.3f} vs own features {auc_own_net:.3f}")
check("with a meaningless graph the GCN is no better than the own features", bool(auc_bad < auc_own_net + 0.03), True)
""")]
# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to test data: a wafer die-neighbour graph for FT-fail prediction
**Engineering question.** FT fails on this product cluster on the wafer (particles, scratches, local implant problems). Each die's WS tests (vref, iq, leakage, offset) see the hidden defect field only through test noise. Can a model that also looks at the *neighbouring* dies' WS tests predict FT fails on wafers it has never seen better than a die-by-die model?
**Protocol (inductive).** 8 wafers of 441 dies: train on wafers 0-4, early-stop on wafer 5, report once on wafers 6-7. Features standardised with the training dies. One block-diagonal graph over all wafers (no edges between wafers), so the propagation never mixes wafers. Models:
1. logistic regression on the die's own 4 tests (the die-by-die baseline);
2. **m13 kNN** classifier ($k = 25$) in the space of the 4 tests (neighbours in *test space*, not on the wafer);
3. **m13 wafer smoothing**: own tests + the mean of the 8 grid neighbours, logistic regression;
4. **m25 NNR**: robust $z$ of the leakage residual vs the median of the $5\times5$ neighbourhood, used as a score (it is a high-pass filter);
5. **SGC**: own tests + $\hat A^2 X$, logistic regression;
6. **GCN**: 2 layers, 16 units, trained on the GPU.
"""),
code(r"""
wf = wdf["wafer"].to_numpy()
yw = wdf["ft_fail"].to_numpy()
Xw_raw = wdf[FEATS].to_numpy()
tr_w, va_w, te_w = wf <= 4, wf == 5, wf >= 6
Xw = (Xw_raw - Xw_raw[tr_w].mean(0)) / Xw_raw[tr_w].std(0)
Aw_all = block_adjacency(wdf, 8)                          # scipy sparse, block diagonal over wafers
Aw_hat = norm_adj(Aw_all)
def logit_auc(F):
    m = LogisticRegression(max_iter=2000).fit(F[tr_w], yw[tr_w])
    return roc_auc_score(yw[te_w], m.predict_proba(F[te_w])[:, 1]), m
res = {}
res["1 own tests (logistic)"] = logit_auc(Xw)[0]
knn = KNeighborsClassifier(25).fit(Xw[tr_w], yw[tr_w])
res["2 m13 kNN in test space (k=25)"] = roc_auc_score(yw[te_w], knn.predict_proba(Xw[te_w])[:, 1])
deg_w = np.asarray(Aw_all.sum(1)).ravel()
nb_mean = (Aw_all @ Xw) / deg_w[:, None]
res["3 m13 own + neighbour mean"] = logit_auc(np.c_[Xw, nb_mean])[0]
def nnr_z(df, col, radius=2):
    out = np.zeros(len(df))
    for _, g in df.groupby("wafer"):
        pos = {(a, b): i for i, a, b in zip(g.index, g["x"], g["y"])}
        for i, a, b in zip(g.index, g["x"], g["y"]):
            nb = [pos[(a + dx, b + dy)] for dx in range(-radius, radius + 1) for dy in range(-radius, radius + 1)
                  if (dx or dy) and (a + dx, b + dy) in pos]
            out[i] = df.at[i, col] - np.median(df.loc[nb, col])
    med = np.median(out[tr_w]); mad = 1.4826 * np.median(np.abs(out[tr_w] - med))
    return (out - med) / mad
z_nnr = nnr_z(wdf, "log_ileak")
res["4 m25 NNR leakage residual (score)"] = roc_auc_score(yw[te_w], z_nnr[te_w])
H2 = Aw_hat @ (Aw_hat @ Xw)
auc_sgc, sgc_model = logit_auc(np.c_[Xw, H2])
res["5 SGC own + A_hat^2 X"] = auc_sgc
Aw_sp = to_sparse(Aw_hat)
t0 = time.time()
gcn_w, bv_w, hist_w = train_gcn(Aw_sp, Xw, yw, tr_w, va_w, depth=2, hidden=16, rate=0.2, epochs=400)
z_w = gcn_w(Aw_sp, tf.constant(Xw, tf.float32)).numpy()
res["6 GCN 2 layers (TF)"] = roc_auc_score(yw[te_w], z_w[te_w])
print(f"GCN trained in {time.time() - t0:.1f} s on {gcn_w.layers[0].w.value.device}, best validation AUC {bv_w:.3f}")
res["(ceiling) true defect field"] = roc_auc_score(yw[te_w], wdf["defect_field"].to_numpy()[te_w])
res_tab = pd.Series(res, name="ROC-AUC on wafers 6-7").to_frame()
display(res_tab.round(3))
check("GCN beats the die-by-die model", bool(res["6 GCN 2 layers (TF)"] > res["1 own tests (logistic)"] + 0.03), True)
check("neighbour aggregation (SGC) beats kNN in test space", bool(res["5 SGC own + A_hat^2 X"] > res["2 m13 kNN in test space (k=25)"]), True)
"""),
code(r"""
w_show = 6
mk = (wf == w_show)
fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
panels = [(wdf["defect_field"].to_numpy(), "hidden defect field (truth)", "viridis"),
          (Xw[:, 2], "WS log leakage (standardised): noisy", "viridis"),
          (z_w, "GCN fail score (logit)", "magma"),
          (yw.astype(float), "FT result (1 = fail)", "Reds")]
for ax, (v, ttl, cm) in zip(axes, panels):
    ax.scatter(wdf.loc[mk, "x"], wdf.loc[mk, "y"], c=v[mk], cmap=cm, s=38, marker="s")
    ax.set(title=ttl, aspect="equal")
    ax.axis("off")
plt.suptitle(f"Wafer {w_show} (never seen in training)")
plt.tight_layout()
plt.show()
"""),
md(r"""
**Reading the result.**
- The die-by-die logistic regression is limited by the test noise: one die's leakage is a noisy view of the defect field.
- **kNN in test space** (m13 classifier) is worse still: neighbours in feature space are dies with similar noisy readings, possibly on the other side of the wafer. The *physical* neighbourhood is what matters here.
- **Own + neighbour mean** (m13 wafer smoothing), **SGC** and the **GCN** all use the wafer graph and gain clearly; they come close to the ceiling (the AUC of the true field itself, which no model can see). On this data the GCN's non-linearity adds little over SGC: the truth is close to linear in the smoothed field. That is a common, honest finding: try SGC first.
- **m25 NNR** scores *low*: it subtracts the neighbourhood, i.e. it removes exactly the clustered signal that predicts FT fails here. NNR is the right tool for a die that disagrees with good neighbours (a local outlier), the GCN for a bad neighbourhood. They are complementary features, not competitors.
**What this result does and does not support.** It supports "for a spatially clustered FT-fail mechanism, aggregating the WS tests of the 8 grid neighbours (by SGC or a 2-layer GCN) ranks FT-fail risk on new wafers better than die-by-die or test-space kNN models, at the AUCs in the table". It does **not** support: using the model on a product whose fails are not clustered (check homophily on the FT map first), random die splits (they leak through the neighbours), or reading the GCN weights as a physical cause.
### Summary
- A graph is $A$ (+ degrees $D$); the Laplacian $L = D - A$ measures roughness, $x^\top Lx = \tfrac12\sum A_{ij}(x_i-x_j)^2$; zero eigenvalues = connected components.
- GCN layer: $H' = \sigma(\hat A H W)$ with $\hat A = \tilde D^{-1/2}(A+I)\tilde D^{-1/2}$, a degree-weighted neighbour mean followed by a shared linear map; its gradient also flows along the edges.
- Repeated propagation is a power iteration toward $u_1 \propto \tilde D^{1/2}\mathbf 1$: 2-3 layers denoise, many layers over-smooth.
- Use a GNN when the label is homophilous on a graph you trust; check it (homophily, permutation test) and compare with SGC and with plain neighbour features.
Now open `assignment.ipynb`.
""")]
# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = r"""
import os
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from dslearn.data_m39_m40 import wafer_die_graph, die_adjacency, block_adjacency, netlist_graph
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m39_gnn")
tf.config.experimental.enable_tensor_float_32_execution(False)
print("GPUs:", tf.config.list_physical_devices("GPU"))
G = netlist_graph(n_blocks=6, nets_per_block=40, seed=5)
A, y = G["A"], G["y"]
X = (G["X"] - G["X"].mean(0)) / G["X"].std(0)
n = len(y)
lab = np.random.default_rng(0).uniform(size=n) < 0.25          # labelled nets
wdf = wafer_die_graph(radius=10, n_wafers=6, seed=4)
FEATS = wdf.attrs["features"]
print(n, "nets |", len(wdf), "dies")
"""
TASKS = [
    (r"""**Task 1 (adjacency from an edge list).** Write `adjacency(edges, n)` that returns the dense symmetric 0/1 adjacency matrix ($n\times n$, zero diagonal) of an undirected graph given as a list of `(i, j)` pairs.""",
     "def adjacency(edges, n):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def adjacency(edges, n):\n    M = np.zeros((n, n))\n    for i, j in edges:\n        M[i, j] = M[j, i] = 1.0\n    return M",
     r"""check_function("T1 adjacency", adjacency, [(([(0, 1), (1, 2)], 3), np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float)),
                                         (([(0, 3)], 4), np.array([[0, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]], float))])"""),
    (r"""**Task 2 (degree and Laplacian).** For the netlist `A` store `deg` (degree of every net) and `L = D - A`.""",
     "deg = None  # YOUR CODE HERE\nL = None",
     "deg = A.sum(1)\nL = np.diag(deg) - A",
     r"""check_array("T2 deg", deg, A.sum(1))
check_array("T2 L", L, np.diag(A.sum(1)) - A)
check("T2 rows of L sum to 0", float(np.abs(L.sum(1)).max()), 0.0)"""),
    (r"""**Task 3 (connected components from the spectrum).** Store `n_zero` = the number of eigenvalues of `L` below `1e-9` (use `np.linalg.eigvalsh`). It must equal the number of connected components.""",
     "n_zero = None  # YOUR CODE HERE",
     "n_zero = int((np.linalg.eigvalsh(L) < 1e-9).sum())",
     r"""check("T3 n_zero = connected components", n_zero, int(connected_components(sparse.csr_matrix(A), directed=False)[0]))"""),
    (r"""**Task 4 (Dirichlet energy).** Write `dirichlet(x, A)` = $\tfrac12\sum_{ij}A_{ij}(x_i - x_j)^2$ (no Laplacian). It must equal $x^\top L x$.""",
     "def dirichlet(x, A):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def dirichlet(x, A):\n    return 0.5 * float((A * (x[:, None] - x[None, :]) ** 2).sum())",
     r"""_x = np.random.default_rng(1).normal(size=n)
check("T4 dirichlet = x'Lx", dirichlet(_x, A), float(_x @ (np.diag(A.sum(1)) - A) @ _x), tol=1e-9)
check_function("T4 small case", dirichlet, [((np.array([0.0, 1.0, 3.0]), np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float)), 5.0)])"""),
    (r"""**Task 5 (GCN propagation matrix).** Write `norm_adj_s(A, s)` = $\tilde D^{-1/2}(A + sI)\tilde D^{-1/2}$ with $\tilde D$ the degrees of $A + sI$. Store `A_hat = norm_adj_s(A, 1.0)`.""",
     "def norm_adj_s(A, s):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nA_hat = None",
     "def norm_adj_s(A, s):\n    At = A + s * np.eye(len(A))\n    d = At.sum(1)\n    return At / np.sqrt(np.outer(d, d))\n\n\nA_hat = norm_adj_s(A, 1.0)",
     r"""_At = A + np.eye(n); _d = _At.sum(1)
_Ah = _At / np.sqrt(np.outer(_d, _d))
check_array("T5 A_hat", A_hat, _Ah, tol=1e-12)
check("T5 largest eigenvalue of A_hat is 1", float(np.linalg.eigvalsh(A_hat).max()), 1.0, tol=1e-9)
_A2 = A + 2.0 * np.eye(n); _d2 = _A2.sum(1)
check_array("T5 self-loop weight s = 2", norm_adj_s(A, 2.0), _A2 / np.sqrt(np.outer(_d2, _d2)), tol=1e-12)"""),
    (r"""**Task 6 (one GCN layer).** Write `gcn_layer(A_hat, H, W)` = $\operatorname{ReLU}(\hat A H W)$. Store `H1 = gcn_layer(A_hat, X, W0)` with the given `W0`.""",
     "W0 = np.random.default_rng(2).normal(0, 0.5, (4, 6))\ndef gcn_layer(A_hat, H, W):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nH1 = None",
     "W0 = np.random.default_rng(2).normal(0, 0.5, (4, 6))\ndef gcn_layer(A_hat, H, W):\n    return np.maximum(A_hat @ H @ W, 0.0)\n\n\nH1 = gcn_layer(A_hat, X, W0)",
     r"""_W0 = np.random.default_rng(2).normal(0, 0.5, (4, 6))
check_array("T6 H1", H1, np.maximum(_Ah @ X @ _W0, 0.0), tol=1e-12)
_tf = tf.nn.relu(tf.constant(_Ah) @ tf.constant(X) @ tf.constant(_W0)).numpy()
check_array("T6 H1 = TensorFlow", H1, _tf, tol=1e-10)"""),
    (r"""**Task 7 (gradient of a one-layer GCN logistic model).** Model $z = \hat A X w$ ($w$ of length 4), $p = \sigma(z)$, mean binary cross-entropy over the labelled nets `lab`. Write `grad_w(w)` returning $\partial\mathcal L/\partial w = (\hat A X)^\top\delta$ with $\delta_i = (p_i - y_i)/|M|$ on labelled nets and 0 elsewhere.""",
     "def grad_w(w):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def grad_w(w):\n    S = A_hat @ X\n    p = 1 / (1 + np.exp(-(S @ w)))\n    delta = np.where(lab, (p - y) / lab.sum(), 0.0)\n    return S.T @ delta",
     r"""_S = _Ah @ X
def _loss(w):
    p = 1 / (1 + np.exp(-(_S @ w)))
    return -np.mean(y[lab] * np.log(p[lab]) + (1 - y[lab]) * np.log(1 - p[lab]))
_w = np.array([0.3, -0.2, 0.5, 0.1])
_fd = np.array([(_loss(_w + 1e-6 * e) - _loss(_w - 1e-6 * e)) / 2e-6 for e in np.eye(4)])
check_array("T7 grad_w = finite difference", grad_w(_w), _fd, tol=1e-7)"""),
    (r"""**Task 8 (over-smoothing).** Store `energy` = array of the normalised Dirichlet energy $\operatorname{tr}(H^\top(I-\hat A)H)/\|H\|_F^2$ of $H_K = \hat A^K X$ for $K = 0, 1, \dots, 10$ (11 values).""",
     "energy = None  # YOUR CODE HERE",
     "energy = []\n_H = X.copy()\nfor _k in range(11):\n    if _k:\n        _H = A_hat @ _H\n    energy.append(np.trace(_H.T @ (np.eye(n) - A_hat) @ _H) / (_H ** 2).sum())\nenergy = np.array(energy)",
     r"""_e, _H = [], X.copy()
for _k in range(11):
    if _k:
        _H = _Ah @ _H
    _e.append(np.trace(_H.T @ (np.eye(n) - _Ah) @ _H) / (_H ** 2).sum())
check_array("T8 energy", energy, np.array(_e), tol=1e-9)
check("T8 energy falls with K", bool(np.all(np.diff(energy) < 0)), True)"""),
    (r"""**Task 9 (SGC on the netlist).** Fit `LogisticRegression(max_iter=2000)` on the labelled nets with features `np.c_[X, A_hat @ A_hat @ X]`, store `auc_sgc` = ROC-AUC on the unlabelled nets; and `auc_own` = the same with features `X` only.""",
     "auc_sgc = None  # YOUR CODE HERE\nauc_own = None",
     "_F = np.c_[X, A_hat @ A_hat @ X]\nauc_sgc = roc_auc_score(y[~lab], LogisticRegression(max_iter=2000).fit(_F[lab], y[lab]).predict_proba(_F[~lab])[:, 1])\nauc_own = roc_auc_score(y[~lab], LogisticRegression(max_iter=2000).fit(X[lab], y[lab]).predict_proba(X[~lab])[:, 1])",
     r"""_F = np.c_[X, _Ah @ _Ah @ X]
_a1 = roc_auc_score(y[~lab], LogisticRegression(max_iter=2000).fit(_F[lab], y[lab]).predict_proba(_F[~lab])[:, 1])
_a0 = roc_auc_score(y[~lab], LogisticRegression(max_iter=2000).fit(X[lab], y[lab]).predict_proba(X[~lab])[:, 1])
check("T9 auc_sgc", auc_sgc, _a1, tol=1e-9)
check("T9 auc_own", auc_own, _a0, tol=1e-9)
check("T9 the graph helps", bool(auc_sgc > auc_own), True)"""),
    (r"""**Task 10 (wafer graph, inductive split).** On `wdf` (6 wafers): train = wafers 0-3, test = wafers 4-5. Standardise `FEATS` with the training dies, build `Aw_hat` = the GCN matrix of `block_adjacency(wdf, 8)` (use `.toarray()` and your `norm_adj_s`), and store `auc_die` (logistic on own features) and `auc_graph` (logistic on own + $\hat A^2 X$), both judged on the test wafers.""",
     "auc_die = None  # YOUR CODE HERE\nauc_graph = None",
     "_w = wdf['wafer'].to_numpy(); _yw = wdf['ft_fail'].to_numpy(); _tr, _te = _w <= 3, _w >= 4\n_X = wdf[FEATS].to_numpy(); _X = (_X - _X[_tr].mean(0)) / _X[_tr].std(0)\nAw_hat = norm_adj_s(block_adjacency(wdf, 8).toarray(), 1.0)\n_F = np.c_[_X, Aw_hat @ Aw_hat @ _X]\nauc_die = roc_auc_score(_yw[_te], LogisticRegression(max_iter=2000).fit(_X[_tr], _yw[_tr]).predict_proba(_X[_te])[:, 1])\nauc_graph = roc_auc_score(_yw[_te], LogisticRegression(max_iter=2000).fit(_F[_tr], _yw[_tr]).predict_proba(_F[_te])[:, 1])",
     r"""_w = wdf["wafer"].to_numpy(); _yw = wdf["ft_fail"].to_numpy(); _tr, _te = _w <= 3, _w >= 4
_X = wdf[FEATS].to_numpy(); _X = (_X - _X[_tr].mean(0)) / _X[_tr].std(0)
_Ab = block_adjacency(wdf, 8).toarray() + np.eye(len(wdf)); _db = _Ab.sum(1); _Awh = _Ab / np.sqrt(np.outer(_db, _db))
_F = np.c_[_X, _Awh @ _Awh @ _X]
check("T10 auc_die", auc_die, roc_auc_score(_yw[_te], LogisticRegression(max_iter=2000).fit(_X[_tr], _yw[_tr]).predict_proba(_X[_te])[:, 1]), tol=1e-9)
check("T10 auc_graph", auc_graph, roc_auc_score(_yw[_te], LogisticRegression(max_iter=2000).fit(_F[_tr], _yw[_tr]).predict_proba(_F[_te])[:, 1]), tol=1e-9)
check("T10 neighbour aggregation helps on new wafers", bool(auc_graph > auc_die), True)"""),
    (r"""**Task 11 (interpretation).** Answer with `True` / `False`:
- `more_layers_always_better`: does adding GCN layers always improve accuracy?
- `random_die_split_ok`: is a random split of dies (within the same wafers) a fair test when FT fails cluster on the wafer?
- `nnr_is_low_pass`: is the m25 neighbour residual a low-pass (smoothing) filter like $\hat A$?
- `needs_homophily`: does a GCN help mainly when connected nodes tend to share the label?""",
     "more_layers_always_better = None  # YOUR CODE HERE\nrandom_die_split_ok = None\nnnr_is_low_pass = None\nneeds_homophily = None",
     "more_layers_always_better = False\nrandom_die_split_ok = False\nnnr_is_low_pass = False\nneeds_homophily = True",
     r"""check("T11 more_layers_always_better", more_layers_always_better, False)
check("T11 random_die_split_ok", random_die_split_ok, False)
check("T11 nnr_is_low_pass", nnr_is_low_pass, False)
check("T11 needs_homophily", needs_homophily, True)"""),
]
def build(kind: str):
    head = (f"# m39 Graph neural networks: {kind}\n\n"
            "Data: `netlist_graph(n_blocks=6, nets_per_block=40, seed=5)` (240 nets, faulty nets within 2 hops of a "
            "defect root; 25 % of the nets labelled) and `wafer_die_graph(radius=10, n_wafers=6, seed=4)` (dies of 6 "
            "wafers, FT fails clustered on the wafer). "
            "Write your code in the cells marked `# YOUR CODE HERE`, then run the check cell below it. "
            "Tasks build on each other: run them in order.")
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
