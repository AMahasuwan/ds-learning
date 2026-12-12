"""Generate the m34 RNN / LSTM / GRU notebooks (lesson, assignment, solution) and the page assets.
Run (GPU env, the CUDA libs must be on LD_LIBRARY_PATH as the ds_learning kernel does):
    conda run -n ds_learning python scripts/make_m34.py            # notebooks + assets
    conda run -n ds_learning python scripts/make_m34.py --no-assets
Idempotent: overwrites the three notebooks and assets/m34_results.json in modules/b5_deep_learning/m34_rnn_lstm_gru/.
Follows the full 8-part model template (course/module_template.md), same structure as make_m22.py / make_m26.py.
"""
import json
import sys
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "modules" / "b5_deep_learning" / "m34_rnn_lstm_gru"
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
import warnings
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from statsmodels.tsa.arima.model import ARIMA
from dslearn.data import tester_drift_spc
from dslearn.data_m33_m34 import temp_ramp_response, drift_windows
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m34_rnn_lstm_gru")
use_style()
warnings.filterwarnings("ignore")          # statsmodels start-value chatter
np.set_printoptions(precision=5, suppress=True)
tf.config.experimental.enable_tensor_float_32_execution(False)   # exact float32 matmuls, so NumPy and TF agree
GPUS = tf.config.list_physical_devices("GPU")
print("TensorFlow", tf.__version__, "| GPU devices:", GPUS)
if not GPUS and os.environ.get("DSLEARN_ALLOW_CPU") != "1":
    raise RuntimeError("No GPU visible to TensorFlow. Start the notebook with the 'Python (ds_learning)' kernel "
                       "(it puts the CUDA libraries on LD_LIBRARY_PATH) or set DSLEARN_ALLOW_CPU=1 to run on CPU knowingly.")
DEVICE = "/GPU:0" if GPUS else "/CPU:0"
print("training device:", DEVICE)
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))
"""
DRIFT = r"""
drift = tester_drift_spc(n=800, phi=0.5, sigma=0.5, drift_per_100=0.4, shift_period=60, shift_amp=1.0, seed=2).vref_mv.to_numpy()
N_TRAIN, WIN = 600, 24
"""
LESSON = []
# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m34 Recurrent networks (RNN, LSTM, GRU): lesson
**Question the model answers:** *"The chuck ramps from -40 C to 125 C and back; my on-chip temperature sensor lags behind because the die heats up slowly. Given the chuck temperature history, what does the sensor read now? My tester's reference voltage drifts and cycles with the handler: what will the next touchdown read?"*
Rows of a time series are not independent: the present depends on the past. A **recurrent neural network** keeps a **hidden state** $h_t$, a running summary of everything it has seen, and updates it with the same weights at every time step: $h_t = \tanh(W x_t + U h_{t-1} + b)$. Training unrolls the loop over time and backpropagates through it (**BPTT**). Plain RNNs forget fast because the gradient is multiplied by the same Jacobian at every step and **vanishes** (or explodes). The **LSTM** adds a memory cell with a nearly linear self-loop controlled by a **forget gate**; the **GRU** is a lighter version with two gates.
| Part | Content |
|---|---|
| 1 | How it thinks: thermal lag is a one-unit linear RNN |
| 2 | The math: recurrence, unrolling, BPTT, the Jacobian product and vanishing gradients, LSTM and GRU equations, parameter counts |
| 3 | Build it from scratch: SimpleRNN forward + BPTT, LSTM and GRU forward; all matched to Keras with identical weights, plus a finite-difference check |
| 4 | Statistics behind it: memory length, the RNN as a non-linear AR model, link to ARIMA (m28) |
| 5 | Data: sequences, windows, scaling, predicting changes, chronological splits |
| 6 | Library: Keras `SimpleRNN` / `LSTM` / `GRU`, every parameter explained; temperature-ramp sequence model on the GPU; tester-drift forecast vs the m28 ARIMA baseline |
| 7 | Failure modes: vanishing memory, extrapolating a level, shuffled time splits, exploding gradients |
| 8 | Apply to test data, graded assignment |
**Prerequisites:** m28 (ARIMA), m31 (backprop), m32 (Adam, gradient clipping).
**References used in this module**
- Goodfellow, Bengio & Courville, *Deep Learning* › Sequence Modeling: Recurrent and Recursive Nets › The Long Short-Term Memory and Other Gated RNNs › p.426 (the LSTM cell: a state unit with a linear self-loop whose weight is set by the forget gate $f_i^{(t)} = \sigma(b^f_i + \sum_j U^f_{ij}x_j^{(t)} + \sum_j W^f_{ij}h_j^{(t-1)})$, so the time scale of integration can change with the input; eq. 10.40 onward).
- *Deep Learning* › Convolutional Networks › Motivation › p.353 (parameter sharing: here the same weights are shared across **time steps** instead of positions).
"""),
code(SETUP_LESSON)]
# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks
The die temperature follows the chuck with a first-order lag: every sample it moves a fraction $1-a$ of the way toward the chuck, $T^{die}_t = a\,T^{die}_{t-1} + (1-a)\,T_t$ with $a = e^{-1/\tau}$. That is **exactly** a recurrent network with one hidden unit, no non-linearity, recurrent weight $a$ and input weight $1-a$. The state $T^{die}$ is the memory: the sensor reading now depends on the whole chuck history, weighted by $a^k$ for a sample $k$ steps ago.
A static model $v = f(T_t)$ that only sees the current chuck temperature cannot be right on a ramp: it sees the same $T_t$ on the way up and on the way down, while the die is colder on the way up and hotter on the way down (hysteresis). An RNN learns the lag from data.
"""),
code(r"""
T, Tdie, V = temp_ramp_response(400, seed=0)
tau = 6.0
a = np.exp(-1 / tau)
h = np.zeros(T.shape[1]); h[0] = T[0, 0]
for t in range(1, T.shape[1]):
    h[t] = a * h[t - 1] + (1 - a) * T[0, t]          # a one-unit linear RNN
print(f"a = exp(-1/tau) = {a:.4f}; max |linear RNN state - true die temperature| = {np.abs(h - Tdie[0]).max():.1e} C")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(T[0], label="chuck T_t", color="#0072B2"); ax[0].plot(h, label="die (RNN state)", color="#D55E00")
ax[0].set_xlabel("sample"); ax[0].set_ylabel("deg C"); ax[0].legend(); ax[0].set_title("Thermal lag = recurrence")
ax[1].scatter(T[:20].ravel(), V[:20].ravel(), s=3, alpha=0.4, color="#009E73")
ax[1].set_xlabel("chuck temperature (C)"); ax[1].set_ylabel("sensor (mV)"); ax[1].set_title("Same T, different V: hysteresis")
plt.tight_layout(); plt.show()
""")]
# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math
### 2.1 The simple RNN and its unrolled graph
Inputs $x_1, \dots, x_T \in \mathbb R^d$, hidden state $h_t \in \mathbb R^u$, $h_0 = 0$ (Keras convention, row vectors):
$$a_t = x_t W + h_{t-1} U + b,\qquad h_t = \tanh(a_t),\qquad \hat y = h_T V + c .$$
$W \in \mathbb R^{d\times u}$ (Keras `kernel`), $U \in \mathbb R^{u\times u}$ (`recurrent_kernel`), $b \in \mathbb R^u$. The **same** $W, U, b$ are used at every step: parameter sharing across time, so the model works for any sequence length. Parameters: $du + u^2 + u$.
### 2.2 Backpropagation through time (BPTT)
Unroll the loop into a deep feed-forward graph with $T$ layers that share weights, and apply the chain rule. Let $g_t = \partial L/\partial h_t$. At the end $g_T = \frac{\partial L}{\partial \hat y} V^\top$. Going back one step through $h_t = \tanh(a_t)$ and $a_t = \dots + h_{t-1}U$:
$$\delta_t = g_t \odot (1 - h_t^2),\qquad g_{t-1} = \delta_t\, U^\top \ (+\ \text{any direct loss term at } t-1).$$
Because the weights are shared, their gradients **sum over time**:
$$\frac{\partial L}{\partial W} = \sum_t x_t^\top \delta_t,\qquad \frac{\partial L}{\partial U} = \sum_t h_{t-1}^\top \delta_t,\qquad \frac{\partial L}{\partial b} = \sum_t \delta_t .$$
### 2.3 Why gradients vanish or explode
Chaining the recursion from step $T$ back to step $k$:
$$\frac{\partial h_T}{\partial h_k} = \prod_{t=k+1}^{T} \operatorname{diag}(1-h_t^2)\, U^\top \quad (\text{as a product of Jacobians}).$$
Its norm is at most $\prod_t \|\operatorname{diag}(1-h_t^2)\|\,\|U\| \le \|U\|^{T-k}$ because $0 < 1-h^2 \le 1$. If the largest singular value of $U$ is below 1, the influence of step $k$ decays **geometrically** with the lag $T-k$: the network cannot learn dependencies longer than a few tens of steps. If it is above 1 (and the units are not saturated), the gradient can **explode**; the cure is gradient clipping (`clipnorm`, m32). For a scalar linear RNN $h_t = w h_{t-1} + x_t$ the factor is exactly $w^{T-k}$.
### 2.4 LSTM
The LSTM (Goodfellow p.426) keeps a **cell state** $c_t$ with a gated linear self-loop. In Keras order (input, forget, candidate, output), with $z_t = x_t W + h_{t-1} U + b \in \mathbb R^{4u}$ split into four blocks:
$$i_t = \sigma(z^{(i)}_t),\quad f_t = \sigma(z^{(f)}_t),\quad g_t = \tanh(z^{(g)}_t),\quad o_t = \sigma(z^{(o)}_t),$$
$$c_t = f_t \odot c_{t-1} + i_t \odot g_t,\qquad h_t = o_t \odot \tanh(c_t).$$
- forget gate $f$: how much of the old memory to keep (1 = keep all);
- input gate $i$: how much of the new candidate $g$ to write;
- output gate $o$: how much of the memory to expose as $h$.
The key derivative: along the cell path $\partial c_t/\partial c_{t-1} = \operatorname{diag}(f_t)$, **no squashing non-linearity and no matrix multiply**. With $f \approx 1$ the gradient flows over hundreds of steps (the "constant error carousel"). Keras initialises the forget bias to 1 (`unit_forget_bias=True`) so that $f \approx 0.73$ at the start and memory is kept by default. Parameters: $4(du + u^2 + u)$.
### 2.5 GRU
The GRU merges cell and hidden state and uses two gates. Keras default `reset_after=True` (the cuDNN form) has an input bias $b^{x}$ and a recurrent bias $b^{h}$ ($3u$ each), gate order (update $z$, reset $r$, candidate):
$$z_t = \sigma(x_tW_z + b^x_z + h_{t-1}U_z + b^h_z),\qquad r_t = \sigma(x_tW_r + b^x_r + h_{t-1}U_r + b^h_r),$$
$$\tilde h_t = \tanh\big(x_tW_h + b^x_h + r_t \odot (h_{t-1}U_h + b^h_h)\big),\qquad h_t = z_t \odot h_{t-1} + (1-z_t)\odot \tilde h_t .$$
$z_t$ plays the role of the forget gate (keep the old state), $1 - z_t$ of the input gate. Parameters: $3(du + u^2) + 6u$. Compared with the leaky integrator of part 1: $h_t = z\,h_{t-1} + (1-z)\,\tilde h_t$ **is** $T^{die}_t = a\,T^{die}_{t-1} + (1-a)T_t$ with a learned, input-dependent $a$.
""")]
# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy only)
### 3.1 SimpleRNN forward and BPTT, against Keras and `tf.GradientTape`
"""),
code(r"""
def rnn_forward(X, W, U, b):
    hs = [np.zeros((X.shape[0], U.shape[0]))]
    for t in range(X.shape[1]):
        hs.append(np.tanh(X[:, t] @ W + hs[-1] @ U + b))
    return hs                                    # [h_0, h_1, ..., h_T]
def rnn_bptt(X, W, U, b, V, c, y):
    hs = rnn_forward(X, W, U, b)
    yhat = hs[-1] @ V + c
    N = len(y)
    loss = 0.5 * np.mean((yhat - y) ** 2)
    dy = (yhat - y) / N
    dV, dc = hs[-1].T @ dy, dy.sum(0)
    g = dy @ V.T
    dW, dU, db = np.zeros_like(W), np.zeros_like(U), np.zeros_like(b)
    for t in range(X.shape[1], 0, -1):
        delta = g * (1 - hs[t] ** 2)
        dW += X[:, t - 1].T @ delta; dU += hs[t - 1].T @ delta; db += delta.sum(0)
        g = delta @ U.T
    return loss, dW, dU, db, dV, dc
rng = np.random.default_rng(0)
X = rng.normal(size=(6, 15, 3)); y = rng.normal(size=(6, 1))
W, U, b = rng.normal(0, 0.5, (3, 5)), rng.normal(0, 0.4, (5, 5)), rng.normal(0, 0.1, 5)
Vo, co = rng.normal(0, 0.5, (5, 1)), np.zeros(1)
tf.keras.utils.set_random_seed(0)
srnn = tf.keras.layers.SimpleRNN(5)
srnn.build((None, 15, 3)); srnn.set_weights([W.astype(np.float32), U.astype(np.float32), b.astype(np.float32)])
d_rnn = np.abs(rnn_forward(X, W, U, b)[-1] - srnn(X.astype(np.float32)).numpy()).max()
print(f"SimpleRNN: NumPy vs Keras (same weights) max |h_T diff| = {d_rnn:.1e}")
loss_np, *g_np = rnn_bptt(X, W, U, b, Vo, co, y)
vs = [tf.Variable(v) for v in (W, U, b, Vo, co)]
with tf.GradientTape() as tape:
    h = tf.zeros((6, 5), tf.float64)
    for t in range(15):
        h = tf.tanh(X[:, t] @ vs[0] + h @ vs[1] + vs[2])
    loss_tf = 0.5 * tf.reduce_mean((h @ vs[3] + vs[4] - y) ** 2)
g_tf = tape.gradient(loss_tf, vs)
d_bptt = max(np.abs(a_ - g_.numpy()).max() for a_, g_ in zip(g_np, g_tf))
print(f"BPTT: loss NumPy {loss_np:.12f} TF {loss_tf.numpy():.12f}; max |gradient diff| = {d_bptt:.1e}")
eps, worst = 1e-6, 0.0
for idx in [(0, 0), (2, 3), (4, 1)]:
    e = np.zeros_like(U); e[idx] = eps
    fd = (rnn_bptt(X, W, U + e, b, Vo, co, y)[0] - rnn_bptt(X, W, U - e, b, Vo, co, y)[0]) / (2 * eps)
    worst = max(worst, abs(fd - g_np[1][idx]) / max(1e-12, abs(g_np[1][idx])))
print(f"finite difference vs BPTT dL/dU: worst relative error {worst:.1e}")
check("Part 3 SimpleRNN forward = Keras", bool(d_rnn < 1e-5), True)
check("Part 3 BPTT gradients = GradientTape", bool(d_bptt < 1e-10), True)
check("Part 3 BPTT finite-difference check", bool(worst < 1e-5), True)
"""),
md(r"""
### 3.2 Vanishing and exploding gradients, measured
Build $U$ with a chosen spectral radius $\rho$ (largest absolute eigenvalue), run the RNN and multiply the Jacobians $\operatorname{diag}(1-h_t^2)U^\top$ backwards. The norm of $\partial h_T/\partial h_{T-k}$ against the lag $k$ is the "memory" of the network.
"""),
code(r"""
def jacobian_norms(rho, T=60, u=16, seed=0):
    r = np.random.default_rng(seed)
    U0 = r.normal(size=(u, u)); U0 *= rho / np.max(np.abs(np.linalg.eigvals(U0)))
    W0 = r.normal(0, 0.5, (1, u))
    hs = rnn_forward(r.normal(size=(1, T, 1)), W0, U0, np.zeros(u))
    J, out = np.eye(u), []
    for t in range(T, 0, -1):
        J = (np.diag(1 - hs[t][0] ** 2) @ U0.T) @ J
        out.append(np.linalg.norm(J, 2))
    return np.array(out)
fig, ax = new_figure("Gradient memory of a tanh RNN", "lag k (steps back)", "||dh_T / dh_(T-k)||", figsize=(8, 4))
for rho in [0.5, 0.9, 1.2, 2.0]:
    nk = jacobian_norms(rho)
    ax.semilogy(np.arange(1, 61), nk, label=f"spectral radius {rho}")
    print(f"rho {rho}: norm at lag 10 = {nk[9]:.2e}, lag 50 = {nk[49]:.2e}")
ax.legend(); plt.show()
"""),
md(r"""
With $\rho < 1$ the influence of the past falls geometrically. With $\rho > 1$ tanh saturation usually caps the growth ($1-h^2 \to 0$), but on the way it can explode for a few steps; both make long-range learning unreliable.
### 3.3 LSTM and GRU cells, against Keras with identical weights
"""),
code(r"""
def lstm_forward(X, K, U, bb, return_all=False):
    u = U.shape[0]; h = np.zeros((X.shape[0], u)); c = np.zeros_like(h); gates = []
    for t in range(X.shape[1]):
        z = X[:, t] @ K + h @ U + bb
        i, f, g, o = sigmoid(z[:, :u]), sigmoid(z[:, u:2 * u]), np.tanh(z[:, 2 * u:3 * u]), sigmoid(z[:, 3 * u:])
        c = f * c + i * g
        h = o * np.tanh(c)
        gates.append(f)
    return (h, c, np.stack(gates, 1)) if return_all else h
def gru_forward(X, K, U, bb):
    u = U.shape[0]; h = np.zeros((X.shape[0], u)); bx, bh = bb
    for t in range(X.shape[1]):
        xz, hz = X[:, t] @ K + bx, h @ U + bh
        z = sigmoid(xz[:, :u] + hz[:, :u]); r = sigmoid(xz[:, u:2 * u] + hz[:, u:2 * u])
        hh = np.tanh(xz[:, 2 * u:] + r * hz[:, 2 * u:])
        h = z * h + (1 - z) * hh
    return h
Xs = rng.normal(size=(5, 20, 3)).astype(np.float32)
tf.keras.utils.set_random_seed(1)
lstm = tf.keras.layers.LSTM(8); h_k = lstm(Xs).numpy()
Kl, Ul, bl = [v.numpy().astype(float) for v in lstm.weights]
d_lstm = np.abs(lstm_forward(Xs.astype(float), Kl, Ul, bl) - h_k).max()
gru = tf.keras.layers.GRU(8); hg_k = gru(Xs).numpy()
Kg, Ug, bg = [v.numpy().astype(float) for v in gru.weights]
d_gru = np.abs(gru_forward(Xs.astype(float), Kg, Ug, bg) - hg_k).max()
print("Keras LSTM weights:", [tuple(v.shape) for v in lstm.weights], "| GRU weights:", [tuple(v.shape) for v in gru.weights])
print(f"LSTM NumPy vs Keras max |h_T diff| = {d_lstm:.1e}; GRU = {d_gru:.1e} (float32 rounding)")
print("LSTM forget-gate bias at init (unit_forget_bias):", bl[8:16].round(2), "-> f approx", sigmoid(1.0).round(3))
check("Part 3 LSTM forward = Keras", bool(d_lstm < 1e-5), True)
check("Part 3 GRU forward = Keras", bool(d_gru < 1e-5), True)
"""),
md(r"""
**The cell path keeps memory.** Along $c_t$ the Jacobian is $\operatorname{diag}(f_t)$; its product over $k$ steps is $\prod f$. With the Keras initial forget bias the typical $f$ is about 0.7, so already at initialisation the memory decays more slowly than the $\rho = 0.5$ RNN above, and training can push $f$ toward 1 for the units that need long memory.
""")]
# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. Statistics behind it
**Memory length.** A leaky state with self-weight $a$ forgets a fraction $1-a$ per step; after $k$ steps a sample still weighs $a^k$. The time constant is $\tau = -1/\ln a$ steps (the weight falls to $e^{-1} = 37\%$), and the 1 % memory length is $\ln(0.01)/\ln a$. An LSTM / GRU learns one such $a$ per unit, **and changes it with the input** (a gate is a function of $x_t$ and $h_{t-1}$).
**An RNN is a non-linear autoregressive model.** A linear RNN with one unit and output $\hat y_t = h_t$, input $x_t = y_{t-1}$, is the AR(1) model $\hat y_t = a y_{t-1} + b$ of m28; a linear state-space model is the Kalman filter of m29. Adding tanh and gates lets the dynamics change with the operating point (e.g. a sensor whose lag depends on temperature). The price: no closed-form likelihood, no confidence intervals out of the box, many more parameters, and a non-convex fit.
**When ARIMA wins.** If the series really is linear AR + trend + noise, ARIMA estimates the few right parameters by maximum likelihood and is already optimal; a GRU can at best match it. RNNs pay off with non-linear dynamics, several interacting input channels, or many related series trained together.
**Noise floor.** No model can forecast the innovation $\varepsilon_t$: the one-step RMSE is bounded below by $\sigma$. Always compare with that and with the naive "last value" forecast.
""")]
# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data
- **Shape.** Keras recurrent layers take `(batch, time, features)`. The temperature task is sequence-to-sequence: input `(n_seq, 100, 1)` chuck temperature, target `(n_seq, 100, 1)` sensor mV (`return_sequences=True`). The drift task is window-to-one: the last `WIN` touchdowns predict the next.
- **Scale** inputs and targets to about unit range with **training** statistics: tanh and sigmoid saturate for large inputs, which kills the gradient. Here: $(T - 40)/50$ and $(V - 550)/80$.
- **Predict changes, not levels, when there is a trend.** A trend takes the test period outside the training range of levels; a network extrapolates badly (its outputs saturate). Feed `window - last value` and predict `next - last` (the "I" of ARIMA, differencing).
- **Chronological split, no shuffling across the split.** Train on the first 600 touchdowns, test on the last 200. Shuffling windows **inside** the training part is fine.
- **Windows overlap**, so neighbouring samples are not independent: do not trust a naive standard error from them.
"""),
code(DRIFT + r"""
Xw, nxt = drift_windows(drift, WIN)
tgt_idx = np.arange(WIN, len(drift))
train, test = tgt_idx < N_TRAIN, tgt_idx >= N_TRAIN
last = Xw[:, -1]
scale = np.std(np.diff(drift[:N_TRAIN]))
Xd = ((Xw - last[:, None]) / scale)[..., None].astype(np.float32)     # window relative to its last value
yd = ((nxt - last) / scale).astype(np.float32)                           # next change
print("windows:", Xd.shape, "train", train.sum(), "test", test.sum(), f"| scale (sd of train differences) {scale:.3f} mV")
fig, ax = new_figure("Tester reference voltage per touchdown", "touchdown", "vref (mV)", figsize=(10, 3.4))
ax.plot(drift, lw=0.8); ax.axvline(N_TRAIN, color="#D55E00", ls="--", label="train | test"); ax.legend(); plt.show()
""")]
# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library version (Keras)
**`tf.keras.layers.LSTM(units, activation="tanh", recurrent_activation="sigmoid", return_sequences=False, return_state=False, dropout=0.0, recurrent_dropout=0.0, unit_forget_bias=True, stateful=False)`**
- `units` ($u$): size of the hidden state = how much the network can remember. Recommended 16-64 for one or a few sensor channels; parameters grow as $4u^2$.
- `return_sequences`: `True` outputs $h_t$ at every step (sequence-to-sequence, e.g. the sensor reading at each sample, or to stack another recurrent layer); `False` only $h_T$ (one forecast per window).
- `return_state`: also return the final $h_T$ (and $c_T$) to seed another network (encoder-decoder).
- `dropout` / `recurrent_dropout`: drop inputs / recurrent connections during training. Keep `recurrent_dropout=0`: any non-zero value disables the fast cuDNN GPU kernel. Use `dropout` 0.1-0.2 only if the model overfits.
- `unit_forget_bias=True`: forget bias starts at 1, so memory is kept by default; keep it.
- `activation` / `recurrent_activation`: keep the defaults (tanh / sigmoid): the cuDNN kernel requires them.
- `stateful`: carry the state between batches for one very long sequence. Keep `False` unless you know you need it.
**`GRU(units, reset_after=True, ...)`**: same arguments; `reset_after=True` is the cuDNN-compatible form of part 2.5. About 3/4 of the LSTM's parameters, often equally accurate on short sensor sequences. **`SimpleRNN`**: the plain tanh RNN; use it only for teaching or very short memory.
**Training:** `Adam(1e-2)` for these small models (1e-3 for bigger ones), `clipnorm=1.0` to tame exploding gradients, `batch_size=32`, epochs until the validation loss flattens.
### 6.1 Temperature-ramp sensor response (sequence to sequence)
"""),
code(r"""
Tn, Vn = (T - 40) / 50, (V - 550) / 80
Tn, Vn = Tn[..., None].astype(np.float32), Vn[..., None].astype(np.float32)
def seq_model(cell):
    return tf.keras.Sequential([tf.keras.Input((None, 1)), cell(16, return_sequences=True), tf.keras.layers.Dense(1)])
results = {}
for name, cell in [("LSTM", tf.keras.layers.LSTM), ("GRU", tf.keras.layers.GRU), ("SimpleRNN", tf.keras.layers.SimpleRNN)]:
    tf.keras.utils.set_random_seed(0)
    m = seq_model(cell)
    m.compile(tf.keras.optimizers.Adam(1e-2, clipnorm=1.0), "mse")
    t0 = time.time()
    with tf.device(DEVICE):
        m.fit(Tn[:300], Vn[:300], validation_data=(Tn[300:350], Vn[300:350]), epochs=40, batch_size=32, verbose=0)
    pred = m.predict(Tn[350:], verbose=0)[..., 0] * 80 + 550
    results[name] = (m, pred, float(np.sqrt(np.mean((pred - V[350:]) ** 2))))
    print(f"{name:9s}: {m.count_params():4d} params, trained on {m.weights[0].value.device} in {time.time() - t0:.1f} s, "
          f"test RMSE {results[name][2]:.2f} mV")
co = np.polyfit(T[:300].ravel(), V[:300].ravel(), 2)
rmse_static = float(np.sqrt(np.mean((np.polyval(co, T[350:]) - V[350:]) ** 2)))
co_d = np.polyfit(Tdie[:300].ravel(), V[:300].ravel(), 2)
rmse_floor = float(np.sqrt(np.mean((np.polyval(co_d, Tdie[350:]) - V[350:]) ** 2)))
print(f"static quadratic on the chuck temperature: {rmse_static:.2f} mV; noise floor (quadratic on the true die T): {rmse_floor:.2f} mV")
fig, ax = new_figure("Sensor reading on a test sequence", "sample", "mV", figsize=(10, 3.8))
ax.plot(V[350], color="#555555", lw=1, label="measured")
ax.plot(np.polyval(co, T[350]), color="#E69F00", ls="--", label="static quadratic")
ax.plot(results["LSTM"][1][0], color="#0072B2", label="LSTM")
ax.plot(results["GRU"][1][0], color="#D55E00", ls=":", label="GRU")
ax.legend(); plt.show()
"""),
md(r"""
### 6.2 Tester drift: GRU vs the m28 ARIMA baseline (one-step-ahead forecasts)
ARIMA$(3,0,0)$ with a constant and a linear trend (`trend="ct"`) is fitted on the first 600 touchdowns by maximum likelihood; `res.apply(full_series)` then produces one-step-ahead forecasts over the test period **with the parameters frozen** (no refit on test data). The GRU sees the same information: the last 24 values relative to the last one.
"""),
code(r"""
res = ARIMA(drift[:N_TRAIN], order=(3, 0, 0), trend="ct").fit()
pred_arima = res.apply(drift).predict(start=N_TRAIN, end=len(drift) - 1)
pred_naive = drift[N_TRAIN - 1:-1]
tf.keras.utils.set_random_seed(0)
gru_f = tf.keras.Sequential([tf.keras.Input((WIN, 1)), tf.keras.layers.GRU(16), tf.keras.layers.Dense(1)])
gru_f.compile(tf.keras.optimizers.Adam(3e-3, clipnorm=1.0), "mse")
with tf.device(DEVICE):
    gru_f.fit(Xd[train], yd[train], epochs=60, batch_size=32, verbose=0, validation_split=0.15)
pred_gru = last[test] + gru_f.predict(Xd[test], verbose=0)[:, 0] * scale
truth = drift[N_TRAIN:]
rmse = lambda p: float(np.sqrt(np.mean((p - truth) ** 2)))
rmse_naive, rmse_arima, rmse_gru = rmse(pred_naive), rmse(pred_arima), rmse(pred_gru)
print(f"one-step RMSE on the last 200 touchdowns: naive {rmse_naive:.3f}, ARIMA {rmse_arima:.3f}, GRU {rmse_gru:.3f} mV "
      f"(noise floor sigma = 0.5)")
print("ARIMA parameters:", dict(zip(res.model.param_names, np.round(res.params, 3))))
fig, ax = new_figure("One-step forecasts, test period", "touchdown", "vref (mV)", figsize=(10, 3.6))
tt = np.arange(N_TRAIN, len(drift))
ax.plot(tt, truth, color="#555555", lw=1, label="measured")
ax.plot(tt, pred_arima, color="#009E73", label=f"ARIMA {rmse_arima:.3f}")
ax.plot(tt, pred_gru, color="#D55E00", ls="--", label=f"GRU {rmse_gru:.3f}")
ax.legend(); plt.show()
""")]
# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes (each with a check you can run)
1. **Vanishing memory of a plain RNN.** Check: the Jacobian-norm plot of 3.2 and the SimpleRNN row of 6.1 (higher error than LSTM / GRU when the lag is long relative to its memory).
2. **Extrapolating a level.** A network trained on raw levels with a trend sees test levels it never saw. Check below: the same GRU trained on standardised **levels** instead of changes.
3. **Shuffled time split (leakage).** Random train / test windows overlap with each other in time and the test error looks too good. Check: compare a random split with the chronological one.
4. **Exploding gradients.** Loss suddenly jumps to NaN or huge values. Check: train without `clipnorm` at a high learning rate and watch the loss; fix with `clipnorm=1.0`.
5. **Beating a weak baseline only.** Always report the naive and ARIMA forecasts next to the network (6.2): if the GRU does not beat ARIMA, use ARIMA (simpler, with intervals).
"""),
code(r"""
mu_l, sd_l = drift[:N_TRAIN].mean(), drift[:N_TRAIN].std()
Xl = ((Xw - mu_l) / sd_l)[..., None].astype(np.float32); yl = ((nxt - mu_l) / sd_l).astype(np.float32)
tf.keras.utils.set_random_seed(0)
gru_l = tf.keras.Sequential([tf.keras.Input((WIN, 1)), tf.keras.layers.GRU(16), tf.keras.layers.Dense(1)])
gru_l.compile(tf.keras.optimizers.Adam(3e-3, clipnorm=1.0), "mse")
with tf.device(DEVICE):
    gru_l.fit(Xl[train], yl[train], epochs=60, batch_size=32, verbose=0, validation_split=0.15)
rmse_level = rmse(gru_l.predict(Xl[test], verbose=0)[:, 0] * sd_l + mu_l)
print(f"train levels span {drift[:N_TRAIN].min():.2f}..{drift[:N_TRAIN].max():.2f}, test reaches {truth.max():.2f} mV")
print(f"GRU on levels: test RMSE {rmse_level:.3f} vs GRU on changes {rmse_gru:.3f} mV")
""")]
# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to electronics / test data
**Module -> data science -> electronics.**
- *Hidden state with a learned, gated time constant* -> **sequence modelling of dynamic systems** -> **temperature-ramp sensor characterisation**: predict (or correct) a temperature sensor, bandgap or oscillator reading during a ramp, where the die lags the chuck; flag units whose response deviates from the learned dynamics.
- *Recurrent forecasting* -> **time-series forecasting with a strong classical baseline** -> **tester / handler drift**: forecast the next reference reading and alarm when the measured value leaves the forecast band; recalibrate before the drift causes yield loss. Use ARIMA first; move to GRU/LSTM with several channels (temperature, site, contact count) or non-linear effects.
- *BPTT and the vanishing-gradient analysis* -> **choosing the model's memory** -> how many touchdowns or samples of history matter (window length, LSTM vs plain RNN).
**Results of this lesson:**
"""),
code(r"""
print(f"temperature ramp test RMSE: LSTM {results['LSTM'][2]:.2f}, GRU {results['GRU'][2]:.2f}, SimpleRNN {results['SimpleRNN'][2]:.2f}, "
      f"static quadratic {rmse_static:.2f}, noise floor {rmse_floor:.2f} mV")
print(f"tester drift one-step RMSE: naive {rmse_naive:.3f}, ARIMA {rmse_arima:.3f}, GRU {rmse_gru:.3f} mV")
check("Part 8 LSTM beats the static model by 2x on the ramp", bool(results["LSTM"][2] < rmse_static / 2), True)
check("Part 8 GRU beats the static model by 2x on the ramp", bool(results["GRU"][2] < rmse_static / 2), True)
check("Part 8 ARIMA beats the naive forecast", bool(rmse_arima < rmse_naive), True)
"""),
md(r"""
**Next:** the assignment (`assignment.ipynb`) rebuilds the SimpleRNN, LSTM and GRU cells against Keras, the parameter counts, BPTT for a scalar RNN, the memory length, the ARIMA baseline and a trained sequence model. Then m35 replaces recurrence by attention.
""")]
# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = SETUP_LESSON.replace('set_module("m34_rnn_lstm_gru")',
                                    'set_module("m34_rnn_lstm_gru")\nfrom dslearn.grader import check_function, summary')
TASKS = [
    (r"""**Task 1 (SimpleRNN forward).** Write `rnn_last(X, W, U, b)` returning $h_T$ for $h_t = \tanh(x_tW + h_{t-1}U + b)$, $h_0 = 0$; `X` has shape (N, T, d).""",
     "def rnn_last(X, W, U, b):\n    raise NotImplementedError  # YOUR CODE HERE",
     "def rnn_last(X, W, U, b):\n    h = np.zeros((X.shape[0], U.shape[0]))\n    for t in range(X.shape[1]):\n        h = np.tanh(X[:, t] @ W + h @ U + b)\n    return h",
     r"""_r = np.random.default_rng(3)
_X = _r.normal(size=(4, 12, 2)).astype(np.float32)
_l = tf.keras.layers.SimpleRNN(6); _e = _l(_X).numpy()
_W, _U, _b = [v.numpy().astype(float) for v in _l.weights]
check_array("T1 rnn_last = Keras SimpleRNN", rnn_last(_X.astype(float), _W, _U, _b), _e, tol=1e-5)"""),
    (r"""**Task 2 (LSTM parameter count).** Write `lstm_params(d, u)` = trainable parameters of `LSTM(u)` on `d` input features.""",
     "def lstm_params(d, u):\n    raise NotImplementedError  # YOUR CODE HERE",
     "def lstm_params(d, u):\n    return 4 * (d * u + u * u + u)",
     r"""def _count(layer, d):
    m = tf.keras.Sequential([tf.keras.Input((None, d)), layer]); return m.count_params()
check_function("T2 lstm_params", lstm_params, [((d, u), _count(tf.keras.layers.LSTM(u), d)) for d, u in [(1, 16), (3, 8), (10, 32)]])"""),
    (r"""**Task 3 (GRU parameter count).** Write `gru_params(d, u)` for Keras `GRU(u)` with the default `reset_after=True` (two bias vectors).""",
     "def gru_params(d, u):\n    raise NotImplementedError  # YOUR CODE HERE",
     "def gru_params(d, u):\n    return 3 * (d * u + u * u) + 6 * u",
     r"""check_function("T3 gru_params", gru_params, [((d, u), _count(tf.keras.layers.GRU(u), d)) for d, u in [(1, 16), (3, 8), (10, 32)]])"""),
    (r"""**Task 4 (LSTM from scratch).** Write `lstm_last(X, K, U, b)` returning $h_T$ with the Keras gate order (i, f, g, o) of part 2.4. `K` (d, 4u), `U` (u, 4u), `b` (4u,).""",
     "def lstm_last(X, K, U, b):\n    raise NotImplementedError  # YOUR CODE HERE",
     "def lstm_last(X, K, U, b):\n    u = U.shape[0]\n    h = np.zeros((X.shape[0], u)); c = np.zeros_like(h)\n    for t in range(X.shape[1]):\n        z = X[:, t] @ K + h @ U + b\n        i, f, g, o = sigmoid(z[:, :u]), sigmoid(z[:, u:2 * u]), np.tanh(z[:, 2 * u:3 * u]), sigmoid(z[:, 3 * u:])\n        c = f * c + i * g\n        h = o * np.tanh(c)\n    return h",
     r"""_X = np.random.default_rng(4).normal(size=(3, 10, 2)).astype(np.float32)
tf.keras.utils.set_random_seed(4)
_l = tf.keras.layers.LSTM(5); _e = _l(_X).numpy()
check_array("T4 lstm_last = Keras LSTM", lstm_last(_X.astype(float), *[v.numpy().astype(float) for v in _l.weights]), _e, tol=1e-5)"""),
    (r"""**Task 5 (GRU from scratch).** Write `gru_last(X, K, U, b)` returning $h_T$ for Keras `GRU` (`reset_after=True`, gate order z, r, h; `b` has shape (2, 3u): row 0 input bias, row 1 recurrent bias).""",
     "def gru_last(X, K, U, b):\n    raise NotImplementedError  # YOUR CODE HERE",
     "def gru_last(X, K, U, b):\n    u = U.shape[0]\n    h = np.zeros((X.shape[0], u))\n    for t in range(X.shape[1]):\n        xz, hz = X[:, t] @ K + b[0], h @ U + b[1]\n        z = sigmoid(xz[:, :u] + hz[:, :u]); r = sigmoid(xz[:, u:2 * u] + hz[:, u:2 * u])\n        hh = np.tanh(xz[:, 2 * u:] + r * hz[:, 2 * u:])\n        h = z * h + (1 - z) * hh\n    return h",
     r"""_X = np.random.default_rng(5).normal(size=(3, 10, 2)).astype(np.float32)
tf.keras.utils.set_random_seed(5)
_l = tf.keras.layers.GRU(5); _e = _l(_X).numpy()
check_array("T5 gru_last = Keras GRU", gru_last(_X.astype(float), *[v.numpy().astype(float) for v in _l.weights]), _e, tol=1e-5)"""),
    (r"""**Task 6 (BPTT by hand).** For the scalar linear RNN $h_t = w h_{t-1} + x_t$, $h_0 = 0$, and loss $L = h_T$, unrolling gives $\partial L/\partial w = \sum_{t=1}^{T} h_{t-1}\, w^{T-t}$. Write `dL_dw(x, w)` for a 1-D array `x`.""",
     "def dL_dw(x, w):\n    raise NotImplementedError  # YOUR CODE HERE",
     "def dL_dw(x, w):\n    T = len(x)\n    h = np.zeros(T + 1)\n    for t in range(1, T + 1):\n        h[t] = w * h[t - 1] + x[t - 1]\n    return float(sum(h[t - 1] * w ** (T - t) for t in range(1, T + 1)))",
     r"""def _tf_grad(x, w):
    wv = tf.Variable(float(w), dtype=tf.float64)
    with tf.GradientTape() as tp:
        h = tf.constant(0.0, tf.float64)
        for xt in x:
            h = wv * h + xt
    return float(tp.gradient(h, wv).numpy())
_x6 = np.random.default_rng(6).normal(size=12)
check_function("T6 dL_dw = GradientTape", dL_dw, [((_x6, w), _tf_grad(_x6, w)) for w in (0.5, 0.9, 1.1)], tol=1e-9)"""),
    (r"""**Task 7 (vanishing memory).** For a self-weight $|w| < 1$ the gradient factor after $k$ steps is $|w|^k$. Write `memory_lag(w, eps)` = the smallest integer $k$ with $|w|^k < \varepsilon$.""",
     "def memory_lag(w, eps=0.01):\n    raise NotImplementedError  # YOUR CODE HERE",
     "def memory_lag(w, eps=0.01):\n    k = int(np.ceil(np.log(eps) / np.log(abs(w))))\n    return k if abs(w) ** k < eps else k + 1",
     r"""check_function("T7 memory_lag", memory_lag, [((0.9, 0.01), 44), ((0.5, 0.01), 7), ((0.99, 0.01), 459), ((-0.8, 0.001), 31)])"""),
    (r"""**Task 8 (thermal lag as an RNN).** For the die time constant $\tau = 6$ samples store `a8` = the recurrent weight $e^{-1/\tau}$ and `Tdie8` = the die temperature sequence for the chuck profile `T8` below ($T^{die}_0 = T_0$, $T^{die}_t = aT^{die}_{t-1} + (1-a)T_t$).
```python
T8, Tdie_true8, _ = temp_ramp_response(3, seed=8); T8 = T8[0].astype(float)
```""",
     "T8, Tdie_true8, _ = temp_ramp_response(3, seed=8)\nT8 = T8[0].astype(float)\na8 = None  # YOUR CODE HERE\nTdie8 = None",
     "T8, Tdie_true8, _ = temp_ramp_response(3, seed=8)\nT8 = T8[0].astype(float)\na8 = np.exp(-1 / 6)\nTdie8 = np.zeros_like(T8)\nTdie8[0] = T8[0]\nfor t in range(1, len(T8)):\n    Tdie8[t] = a8 * Tdie8[t - 1] + (1 - a8) * T8[t]",
     r"""check("T8 a8", a8, float(np.exp(-1 / 6)), tol=1e-12)
check_array("T8 Tdie8 = generator's die temperature", Tdie8, Tdie_true8[0], tol=1e-4)"""),
    (r"""**Task 9 (the ARIMA baseline).** On the drift series below, fit `ARIMA(order=(3, 0, 0), trend="ct")` on the first 600 points and store `rmse_arima9` = RMSE of its one-step forecasts on points 600..799 with frozen parameters (`res.apply(series).predict(start=600, end=799)`), and `rmse_naive9` = RMSE of the "last value" forecast.
```python
s9 = tester_drift_spc(n=800, phi=0.5, sigma=0.5, drift_per_100=0.4, shift_period=60, shift_amp=1.0, seed=9).vref_mv.to_numpy()
```""",
     "s9 = tester_drift_spc(n=800, phi=0.5, sigma=0.5, drift_per_100=0.4, shift_period=60, shift_amp=1.0, seed=9).vref_mv.to_numpy()\nrmse_arima9 = None  # YOUR CODE HERE\nrmse_naive9 = None",
     "s9 = tester_drift_spc(n=800, phi=0.5, sigma=0.5, drift_per_100=0.4, shift_period=60, shift_amp=1.0, seed=9).vref_mv.to_numpy()\n_res9 = ARIMA(s9[:600], order=(3, 0, 0), trend=\"ct\").fit()\n_p9 = _res9.apply(s9).predict(start=600, end=799)\nrmse_arima9 = float(np.sqrt(np.mean((_p9 - s9[600:]) ** 2)))\nrmse_naive9 = float(np.sqrt(np.mean((s9[599:-1] - s9[600:]) ** 2)))",
     r"""_rr = ARIMA(s9[:600], order=(3, 0, 0), trend="ct").fit()
check("T9 rmse_arima9", rmse_arima9, float(np.sqrt(np.mean((_rr.apply(s9).predict(start=600, end=799) - s9[600:]) ** 2))), tol=1e-4)
check("T9 rmse_naive9", rmse_naive9, float(np.sqrt(np.mean(np.diff(s9)[599:] ** 2))), tol=1e-9)
check("T9 ARIMA beats naive", bool(rmse_arima9 < rmse_naive9), True)"""),
    (r"""**Task 10 (train a GRU sequence model on the GPU).** Train a Keras model `GRU(16, return_sequences=True) -> Dense(1)` that maps the scaled chuck temperature to the scaled sensor reading on the first 150 sequences of the data below (Adam 1e-2 with `clipnorm=1.0`, 40 epochs). Store `rmse10` = test RMSE in mV on sequences 150..199 and `rmse_static10` = RMSE of a quadratic `np.polyfit` of V on the chuck T (fit on the training sequences).
```python
T10, _, V10 = temp_ramp_response(200, seed=10); Tn10, Vn10 = ((T10 - 40) / 50)[..., None], ((V10 - 550) / 80)[..., None]
```""",
     "T10, _, V10 = temp_ramp_response(200, seed=10)\nTn10, Vn10 = ((T10 - 40) / 50)[..., None], ((V10 - 550) / 80)[..., None]\ntf.keras.utils.set_random_seed(0)\nmodel10 = None  # YOUR CODE HERE\nrmse10 = None\nrmse_static10 = None",
     "T10, _, V10 = temp_ramp_response(200, seed=10)\nTn10, Vn10 = ((T10 - 40) / 50)[..., None], ((V10 - 550) / 80)[..., None]\ntf.keras.utils.set_random_seed(0)\nmodel10 = tf.keras.Sequential([tf.keras.Input((None, 1)), tf.keras.layers.GRU(16, return_sequences=True), tf.keras.layers.Dense(1)])\nmodel10.compile(tf.keras.optimizers.Adam(1e-2, clipnorm=1.0), \"mse\")\nwith tf.device(DEVICE):\n    model10.fit(Tn10[:150], Vn10[:150], epochs=40, batch_size=32, verbose=0)\nprint(\"trained on:\", model10.weights[0].value.device)\n_p10 = model10.predict(Tn10[150:], verbose=0)[..., 0] * 80 + 550\nrmse10 = float(np.sqrt(np.mean((_p10 - V10[150:]) ** 2)))\n_co = np.polyfit(T10[:150].ravel(), V10[:150].ravel(), 2)\nrmse_static10 = float(np.sqrt(np.mean((np.polyval(_co, T10[150:]) - V10[150:]) ** 2)))\nprint(rmse10, rmse_static10)",
     r"""_p = model10.predict(Tn10[150:], verbose=0)[..., 0] * 80 + 550
check("T10 rmse10 matches model10", rmse10, float(np.sqrt(np.mean((_p - V10[150:]) ** 2))), tol=1e-4)
_c = np.polyfit(T10[:150].ravel(), V10[:150].ravel(), 2)
check("T10 rmse_static10", rmse_static10, float(np.sqrt(np.mean((np.polyval(_c, T10[150:]) - V10[150:]) ** 2))), tol=1e-6)
check("T10 GRU at least 2x better than the static model", bool(rmse10 < rmse_static10 / 2), True)"""),
    (r"""**Task 11 (interpretation).** Answer with `True` / `False`:
- `weights_per_step`: does an RNN have different weights for each time step?
- `cell_path_no_matmul`: is $\partial c_t / \partial c_{t-1}$ of an LSTM (along the cell path) just $\operatorname{diag}(f_t)$, with no weight matrix?
- `shuffle_across_split`: is it fine to split windows of a drift series into train / test at random?
- `gru_always_beats_arima`: will a GRU always beat ARIMA on a linear AR series with trend?""",
     "weights_per_step = None  # YOUR CODE HERE\ncell_path_no_matmul = None\nshuffle_across_split = None\ngru_always_beats_arima = None",
     "weights_per_step = False\ncell_path_no_matmul = True\nshuffle_across_split = False\ngru_always_beats_arima = False",
     r"""check("T11 weights_per_step", weights_per_step, False)
check("T11 cell_path_no_matmul", cell_path_no_matmul, True)
check("T11 shuffle_across_split", shuffle_across_split, False)
check("T11 gru_always_beats_arima", gru_always_beats_arima, False)"""),
]
def build(kind: str):
    head = (f"# m34 Recurrent networks (RNN, LSTM, GRU): {kind}\n\n"
            "Data: `temp_ramp_response` (chuck temperature in, lagged sensor mV out) from `dslearn.data_m33_m34` and "
            "`tester_drift_spc` (m28 tester drift) from `dslearn.data`. "
            "Write your code in the cells marked `# YOUR CODE HERE`, then run the check cell below it. "
            "Tasks build on each other: run them in order.")
    cells = [md(head), code(SETUP_ASSIGN)]
    for text, blank, answer, chk in TASKS:
        cells += [md(text), code(answer if kind == "solution" else blank), code(chk)]
    cells.append(code("summary()"))
    return new_notebook(cells=cells, metadata=KERNEL)
def build_assets() -> None:
    """Train the page's sequence models once (GPU) and save their test predictions (no training on page reruns)."""
    import os
    import warnings
    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    sys.path.insert(0, str(REPO))
    import numpy as np
    import tensorflow as tf
    from statsmodels.tsa.arima.model import ARIMA
    from dslearn.data import tester_drift_spc
    from dslearn.data_m33_m34 import drift_windows, temp_ramp_response
    warnings.filterwarnings("ignore")
    gpus = tf.config.list_physical_devices("GPU")
    print("assets: GPU devices", gpus)
    if not gpus and os.environ.get("DSLEARN_ALLOW_CPU") != "1":
        raise RuntimeError("no GPU visible; put the CUDA libs on LD_LIBRARY_PATH or set DSLEARN_ALLOW_CPU=1")
    L = tf.keras.layers
    T, Tdie, V = temp_ramp_response(400, seed=0)
    Tn, Vn = ((T - 40) / 50)[..., None], ((V - 550) / 80)[..., None]
    out = {"device": str(gpus[0].name if gpus else "CPU"), "ramp": {"T": T[350:356].round(3).tolist(),
           "V": V[350:356].round(3).tolist(), "Tdie": Tdie[350:356].round(3).tolist(), "pred": {}, "rmse": {}}}
    co = np.polyfit(T[:300].ravel(), V[:300].ravel(), 2)
    out["ramp"]["pred"]["static quadratic"] = np.polyval(co, T[350:356]).round(3).tolist()
    out["ramp"]["rmse"]["static quadratic"] = float(np.sqrt(np.mean((np.polyval(co, T[350:]) - V[350:]) ** 2)))
    for name, cell in [("LSTM", L.LSTM), ("GRU", L.GRU), ("SimpleRNN", L.SimpleRNN)]:
        tf.keras.utils.set_random_seed(0)
        m = tf.keras.Sequential([tf.keras.Input((None, 1)), cell(16, return_sequences=True), L.Dense(1)])
        m.compile(tf.keras.optimizers.Adam(1e-2, clipnorm=1.0), "mse")
        m.fit(Tn[:300], Vn[:300], epochs=40, batch_size=32, verbose=0)
        p = m.predict(Tn[350:], verbose=0)[..., 0] * 80 + 550
        out["ramp"]["pred"][name] = p[:6].round(3).tolist()
        out["ramp"]["rmse"][name] = float(np.sqrt(np.mean((p - V[350:]) ** 2)))
        print(f"assets: ramp {name} RMSE {out['ramp']['rmse'][name]:.2f} mV")
    s = tester_drift_spc(n=800, phi=0.5, sigma=0.5, drift_per_100=0.4, shift_period=60, shift_amp=1.0,
                         seed=2).vref_mv.to_numpy()
    n_tr, win = 600, 24
    Xw, nxt = drift_windows(s, win)
    idx = np.arange(win, len(s))
    tr, te = idx < n_tr, idx >= n_tr
    last = Xw[:, -1]
    sc = np.std(np.diff(s[:n_tr]))
    Xd, yd = ((Xw - last[:, None]) / sc)[..., None], (nxt - last) / sc
    res = ARIMA(s[:n_tr], order=(3, 0, 0), trend="ct").fit()
    p_ar = res.apply(s).predict(start=n_tr, end=len(s) - 1)
    tf.keras.utils.set_random_seed(0)
    g = tf.keras.Sequential([tf.keras.Input((win, 1)), L.GRU(16), L.Dense(1)])
    g.compile(tf.keras.optimizers.Adam(3e-3, clipnorm=1.0), "mse")
    g.fit(Xd[tr], yd[tr], epochs=60, batch_size=32, verbose=0, validation_split=0.15)
    p_g = last[te] + g.predict(Xd[te], verbose=0)[:, 0] * sc
    truth = s[n_tr:]
    preds = {"naive (last value)": s[n_tr - 1:-1], "ARIMA(3,0,0)+trend (m28)": p_ar, "GRU(16) on changes": p_g}
    out["drift"] = {"series": s.round(4).tolist(), "n_train": n_tr,
                    "pred": {k: np.asarray(v).round(4).tolist() for k, v in preds.items()},
                    "rmse": {k: float(np.sqrt(np.mean((np.asarray(v) - truth) ** 2))) for k, v in preds.items()}}
    print("assets: drift RMSE", {k: round(v, 3) for k, v in out["drift"]["rmse"].items()})
    (OUT / "assets").mkdir(parents=True, exist_ok=True)
    (OUT / "assets" / "m34_results.json").write_text(json.dumps(out), encoding="utf-8")
    print("wrote", OUT / "assets" / "m34_results.json")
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
