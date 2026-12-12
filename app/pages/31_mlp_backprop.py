"""m31 MLP + backprop: one neuron and its activation, the chain rule on a tiny computational graph (with a
finite-difference check), universal approximation on a thermistor ADC calibration curve, and a WS -> FT bin
classifier with a live softmax. All models are tiny NumPy nets trained once per setting and cached."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.data_m31_m32 import BIN_NAMES, standardise, thermistor_adc_curve, ws_die_bins  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import new_figure, use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import key_formula, module_nav, page_header  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402
page_header("m31_mlp_backprop", "m31 MLP + backpropagation explorer", est_time="60 min")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "A **multilayer perceptron (MLP)** is a stack of layers. Each **neuron** computes a weighted sum "
        r"$z = w^\top x + b$ (a straight line, like linear regression) and bends it with an **activation** "
        r"$a = \phi(z)$ (tanh, sigmoid or ReLU). The next layer adds the bent pieces with new weights, so the "
        "network can draw curved functions and curved class boundaries.\n\n"
        "**Backpropagation** computes the gradient of the loss with respect to every weight by the chain rule, "
        "walking backwards through the network once and reusing each intermediate product. Gradient descent then "
        "moves every weight a little downhill.\n\n"
        "**Analogy:** a piecewise calibration table for a sensor. Each hidden unit is one kink or smooth step; "
        "training decides where the kinks go and how steep each segment is.\n\n"
        "**The data here.** B: one calibration point through a 1-1-1 net. C: an NTC thermistor (10 kOhm, "
        "B = 3950 K) read by a 12-bit ADC, reference temperature with 0.3 degC noise. D: wafer-sort "
        "parametrics per die (threshold voltage, ring-oscillator frequency) and the final-test bin "
        "(pass / leakage fail / speed fail).")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        "1. Part A, switch the activation to ReLU and set the bias to -2 -> the unit is zero for most inputs and its "
        "derivative is 0 there -> that is a 'dead' region where no gradient flows.\n"
        "2. Part B, move the weight $w_1$ -> every factor of the chain rule updates live, and the backprop gradient "
        "always equals the finite-difference estimate -> backprop is just the chain rule, organised.\n"
        "3. Part C, set 1 hidden unit -> the fit is one S-curve and misses the thermistor shape by about 12 degC; "
        "raise to 4-16 -> the error falls near the 0.3 degC noise -> universal approximation in practice.\n"
        "4. Part C, raise the learning rate to its maximum -> the loss curve becomes erratic -> too large a step.\n"
        "5. Part D, choose 0 hidden layers -> straight class boundaries (logistic regression); 2 layers -> curved "
        "regions and higher accuracy.\n"
        "6. Part D, move the probe die -> the live softmax shows its logits turned into bin probabilities.")
use_style()
ACTS = {
    "tanh": (np.tanh, lambda z, a: 1 - a ** 2),
    "relu": (lambda z: np.maximum(0, z), lambda z, a: (z > 0).astype(float)),
    "sigmoid": (lambda z: 0.5 * (1 + np.tanh(z / 2)), lambda z, a: a * (1 - a)),
}
ACT_TEX = {"tanh": r"\tanh(z)", "relu": r"\max(0, z)", "sigmoid": r"\frac{1}{1+e^{-z}}"}
DACT_TEX = {"tanh": r"1-\tanh^2(z)", "relu": r"\mathbb{1}[z>0]", "sigmoid": r"\sigma(z)(1-\sigma(z))"}
def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)
def init(sizes, seed):
    rng = np.random.default_rng(seed)
    W = [rng.normal(0, np.sqrt(2 / (a + b)), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
    return W, [np.zeros(b) for b in sizes[1:]]
def forward(W, b, X, act, out):
    phi, _ = ACTS[act]
    A, Z = [X], []
    for l in range(len(W)):
        z = A[-1] @ W[l] + b[l]
        Z.append(z)
        A.append((softmax(z) if out == "softmax" else z) if l == len(W) - 1 else phi(z))
    return Z, A
def train(sizes, X, Y, act, out, lr, epochs, batch, seed=0, momentum=0.9):
    W, b = init(sizes, seed)
    _, dphi = ACTS[act]
    rng = np.random.default_rng(seed)
    vW = [np.zeros_like(w) for w in W]
    vb = [np.zeros_like(c) for c in b]
    hist = []
    for _ in range(epochs):
        idx = rng.permutation(len(X))
        for s in range(0, len(X), batch):
            j = idx[s:s + batch]
            Z, A = forward(W, b, X[j], act, out)
            D = (A[-1] - Y[j]) / len(j)
            for l in reversed(range(len(W))):
                gW, gb = A[l].T @ D, D.sum(0)
                if l > 0:
                    D = (D @ W[l].T) * dphi(Z[l - 1], A[l])
                vW[l] = momentum * vW[l] - lr * gW
                vb[l] = momentum * vb[l] - lr * gb
                W[l] += vW[l]
                b[l] += vb[l]
        P = forward(W, b, X, act, out)[1][-1]
        L = (-np.mean(np.sum(Y * np.log(np.clip(P, 1e-300, None)), 1)) if out == "softmax"
             else 0.5 * np.mean(np.sum((P - Y) ** 2, 1)))
        hist.append(float(L) if np.isfinite(L) else np.nan)
    return W, b, np.array(hist)
# ---------------------------------------------------------------- part A
st.header("A. One neuron: weighted sum, then a bend")
_chart1, _ctl1, _notes1 = demo_block("31_mlp_backprop_1")
a1 = a2 = a3 = _ctl1
act_a = a1.selectbox("activation", ["tanh", "sigmoid", "relu"], index=0,
                     help="tanh: smooth step -1..1, zero-centred (good default for small smooth problems). sigmoid: "
                          "step 0..1 (output of binary classifiers). ReLU: max(0, z), the default in deep nets "
                          "because its slope does not shrink for large z.")
w_a = a2.slider("weight w", -5.0, 5.0, 1.5, step=0.1, help="Steepness and direction of the line z = w x + b.")
b_a = a3.slider("bias b", -5.0, 5.0, 0.0, step=0.1, help="Shifts where the line crosses zero (where the bend sits).")
x_probe = a3.slider("probe input x", -4.0, 4.0, 1.0, step=0.1, help="The input at which the neuron is evaluated live.")
phi_a, dphi_a = ACTS[act_a]
z_p = w_a * x_probe + b_a
a_p = float(phi_a(np.array(z_p)))
da_p = float(dphi_a(np.array(z_p), np.array(a_p)))
live_equation(
    symbolic=(rf"z = {sym('w', 'w', 0)}\,{sym('x', 'x', 2)} + {sym('b', 'b', 1)},\quad a = \phi(z) = {ACT_TEX[act_a]},"
              rf"\quad \phi'(z) = {DACT_TEX[act_a]}"),
    substituted=(rf"z = {val(w_a, '.1f', 0)}\cdot{val(x_probe, '.1f', 2)} + {val(b_a, '.1f', 1)} = {val(z_p, '.2f')}"),
    result=rf"a = {a_p:.4f},\qquad \phi'(z) = {da_p:.4f}",
    title=f"Neuron with {act_a} activation (blue = weight, vermillion = bias, green = input)",
)
param_legend([("w", "weight: slope of the line before the bend", f"{w_a:.1f}", 0),
              ("b", "bias: position of the bend (z = 0 at x = -b/w)", f"{b_a:.1f}", 1),
              ("x", "probe input (green marker)", f"{x_probe:.1f}", 2)])
if da_p < 1e-3:
    st.warning(f"At this input the slope phi'(z) = {da_p:.1e}: almost no gradient flows back through this neuron "
               "(saturated tanh/sigmoid or a ReLU on its zero side).")
else:
    st.info(f"At this input the neuron passes {da_p:.2f} of any upstream gradient back to w and b.")
xs = np.linspace(-4, 4, 400)
zs = w_a * xs + b_a
as_ = phi_a(zs)
fig, axs = plt.subplots(1, 2, figsize=(13, 3.6))
axs[0].plot(xs, zs, color=PARAM_COLORS[7], ls="--", lw=1, label="z = w x + b (before the bend)")
axs[0].plot(xs, as_, color=PARAM_COLORS[0], lw=2.5, label="a = phi(z)")
axs[0].scatter([x_probe], [a_p], color=PARAM_COLORS[2], s=80, zorder=5, edgecolors="k")
axs[0].set(ylim=(-2, 3), xlabel="x", ylabel="output", title="Neuron output")
axs[0].legend(fontsize=8)
axs[1].plot(xs, dphi_a(zs, as_), color=PARAM_COLORS[1], lw=2.5, label="phi'(z)")
axs[1].scatter([x_probe], [da_p], color=PARAM_COLORS[2], s=80, zorder=5, edgecolors="k")
axs[1].set(xlabel="x", ylabel="local slope", title="Derivative: how much gradient passes back")
axs[1].legend(fontsize=8)
plt.tight_layout()
_chart1.pyplot(fig)
plt.close(fig)
_notes1.caption("How to read these charts: left, the dashed grey line is the weighted sum before the activation and the "
           "blue curve is the neuron's output; right, the slope of the activation. Where the right curve is near 0 "
           "the neuron is saturated and learns slowly.")
# ---------------------------------------------------------------- part B
st.header("B. Backpropagation on a tiny computational graph")
st.markdown("Graph: $x \\to z_1 = w_1x + b_1 \\to h = \\tanh(z_1) \\to z_2 = w_2h + b_2 \\to J = \\tfrac12(z_2 - y)^2$. "
            "One calibration point: input $x$ (scaled ADC code), target $y$ (scaled temperature).")
_chart2, _ctl2, _notes2 = demo_block("31_mlp_backprop_2")
b1c = b2c = b3c = _ctl2
xb = b1c.slider("input x", -2.0, 2.0, 0.8, step=0.05, help="Scaled input of the single example.")
yb = b1c.slider("target y", -2.0, 2.0, -0.5, step=0.05, help="Scaled target of the single example.")
w1 = b2c.slider("w1 (hidden weight)", -3.0, 3.0, 1.2, step=0.05, help="Weight into the hidden tanh unit.")
bb1 = b2c.slider("b1 (hidden bias)", -2.0, 2.0, 0.1, step=0.05, help="Bias of the hidden unit.")
w2 = b3c.slider("w2 (output weight)", -3.0, 3.0, 0.9, step=0.05, help="Weight from the hidden unit to the output.")
bb2 = b3c.slider("b2 (output bias)", -2.0, 2.0, 0.0, step=0.05, help="Bias of the output.")
def tiny_loss(w1_, b1_, w2_, b2_):
    return 0.5 * (w2_ * np.tanh(w1_ * xb + b1_) + b2_ - yb) ** 2
z1 = w1 * xb + bb1
h = np.tanh(z1)
z2 = w2 * h + bb2
J = 0.5 * (z2 - yb) ** 2
d2 = z2 - yb
d1 = d2 * w2 * (1 - h ** 2)
g_w1, g_b1, g_w2, g_b2 = d1 * xb, d1, d2 * h, d2
eps = 1e-6
fd_w1 = (tiny_loss(w1 + eps, bb1, w2, bb2) - tiny_loss(w1 - eps, bb1, w2, bb2)) / (2 * eps)
fd_w2 = (tiny_loss(w1, bb1, w2 + eps, bb2) - tiny_loss(w1, bb1, w2 - eps, bb2)) / (2 * eps)
st.markdown("**Live equation: the chain rule, factor by factor**")
live_equation(
    symbolic=(rf"\frac{{\partial J}}{{\partial w_1}} = \underbrace{{{sym('d2', '(z_2 - y)', 1)}}}_{{\delta_2}}\cdot"
              rf"{sym('w2', 'w_2', 2)}\cdot\underbrace{{{sym('th', '(1-h^2)', 3)}}}_{{\tanh'}}\cdot{sym('x', 'x', 0)},"
              rf"\qquad \frac{{\partial J}}{{\partial w_2}} = {sym('d2', r'\delta_2', 1)}\cdot {sym('h', 'h', 3)}"),
    substituted=(rf"= {val(d2, '.4f', 1)}\cdot{val(w2, '.2f', 2)}\cdot{val(1 - h ** 2, '.4f', 3)}\cdot{val(xb, '.2f', 0)},"
                 rf"\qquad = {val(d2, '.4f', 1)}\cdot{val(h, '.4f', 3)}"),
    result=(rf"\partial J/\partial w_1 = {g_w1:.6f}\ (\text{{finite diff. }} {fd_w1:.6f}),\quad "
            rf"\partial J/\partial w_2 = {g_w2:.6f}\ (\text{{finite diff. }} {fd_w2:.6f})"),
    title="Forward values are computed once; delta_2 is reused for w2, b2 and everything below (vermillion)",
)
param_legend([("z_1,\\ h", "hidden pre-activation and activation", f"{z1:.4f},\\ {h:.4f}", 3),
              ("z_2", "network output", f"{z2:.4f}", 7),
              (r"\delta_2", "output error dJ/dz2 = z2 - y", f"{d2:.4f}", 1),
              (r"\delta_1", "hidden error dJ/dz1 = delta2 w2 (1 - h^2)", f"{d1:.4f}", 2),
              ("J", "loss", f"{J:.5f}", 0)])
rel = abs(g_w1 - fd_w1) / max(1e-12, abs(g_w1) + abs(fd_w1))
st.success(f"Backprop and finite differences agree: relative difference {rel:.1e} for w1. "
           f"All four gradients: dJ/dw1 = {g_w1:.4f}, dJ/db1 = {g_b1:.4f}, dJ/dw2 = {g_w2:.4f}, dJ/db2 = {g_b2:.4f}.")
dot = f"""digraph g {{ rankdir=LR; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, fillcolor="#F8FAFC", color="#475569"];
x [label="x = {xb:.2f}"]; z1 [label="z1 = w1 x + b1\\n{z1:.3f}"]; h [label="h = tanh(z1)\\n{h:.3f}"];
z2 [label="z2 = w2 h + b2\\n{z2:.3f}"]; J [label="J = (z2 - y)^2 / 2\\n{J:.4f}"];
x -> z1; z1 -> h; h -> z2; z2 -> J;
J -> z2 [label="delta2 = {d2:.3f}", color="#D55E00", fontcolor="#D55E00", style=dashed, constraint=false];
h -> z1 [label="delta1 = {d1:.3f}", color="#D55E00", fontcolor="#D55E00", style=dashed, constraint=false];
}}"""
_chart2.graphviz_chart(dot, width="stretch")
_notes2.caption("How to read this graph: solid arrows are the forward pass with the value stored at each node; dashed "
           "vermillion arrows are the backward pass carrying the error signal delta. Each weight's gradient is the "
           "delta arriving at its node times the value that entered it.")
# ---------------------------------------------------------------- part C
st.header("C. Universal approximation: calibrate a thermistor ADC curve")
_chart3, _ctl3, _notes3 = demo_block("31_mlp_backprop_3")
c1c = c2c = c3c = _ctl3
H = c1c.slider("hidden units H", 1, 32, 8, help="Width of the single hidden layer. Each unit adds one smooth step "
               "(or kink for ReLU). Recommended: the smallest H whose validation error reaches the noise level.")
act_c = c1c.selectbox("hidden activation", ["tanh", "sigmoid", "relu"], index=0, key="act_c",
                      help="tanh gives smooth curves; ReLU gives a piecewise-linear fit with H kinks.")
lr_c = c2c.select_slider("learning rate", options=[0.003, 0.01, 0.03, 0.05, 0.1, 0.2], value=0.05,
                         help="Step size of SGD with momentum 0.9. Too small: slow; too large: erratic or diverging.")
ep_c = c2c.slider("epochs", 100, 2000, 1000, step=100, help="Passes over the 200 calibration points (batch 32).")
seed_c = c3c.number_input("init seed", value=0, step=1, help="Different random start = different local solution.")
@st.cache_data(show_spinner=False)
def fit_curve(H_, act_, lr_, ep_, seed_):
    cal = thermistor_adc_curve(200, seed=0)
    vcal = thermistor_adc_curve(400, seed=1)
    x = ((cal["code_norm"] - 0.5) / 0.28).to_numpy()[:, None]
    y = ((cal["temp_c"] - 42.5) / 48.0).to_numpy()[:, None]
    with np.errstate(all="ignore"):
        W, b, hist = train([1, int(H_), 1], x, y, act_, "identity", float(lr_), int(ep_), 32, int(seed_))
    xv = ((vcal["code_norm"] - 0.5) / 0.28).to_numpy()[:, None]
    with np.errstate(all="ignore"):
        pv = forward(W, b, xv, act_, "identity")[1][-1][:, 0] * 48 + 42.5
    rmse = float(np.sqrt(np.mean((pv - vcal["temp_true"]) ** 2)))
    lin = np.polyfit(x[:, 0], y[:, 0], 1)
    rmse_lin = float(np.sqrt(np.mean((np.polyval(lin, xv[:, 0]) * 48 + 42.5 - vcal["temp_true"]) ** 2)))
    return cal, W, b, hist, rmse, rmse_lin
cal, Wc, bc, hist_c, rmse_c, rmse_lin = fit_curve(H, act_c, lr_c, ep_c, seed_c)
code_probe = c3c.slider("probe ADC code", 200, 3950, 2000, step=10, help="ADC code at which the fitted curve is evaluated live.")
xp = (code_probe / 4095 - 0.5) / 0.28
with np.errstate(all="ignore"):
    hp = ACTS[act_c][0](xp * Wc[0][0] + bc[0])
    contrib = hp * Wc[1][:, 0]
    t_probe = float((contrib.sum() + bc[1][0]) * 48 + 42.5)
r25, beta, rfix = 1e4, 3950.0, 1e4
ratio = code_probe / 4095
r_th = rfix * ratio / (1 - ratio)
t_true = 1 / (1 / 298.15 + np.log(r_th / r25) / beta) - 273.15
top = np.argsort(-np.abs(contrib))[:3]
st.markdown("**Live equation: the network output is a weighted sum of H bent pieces**")
live_equation(
    symbolic=(rf"\hat T(x) = 48\Big[\sum_{{j=1}}^{{{sym('H', 'H', 0)}}} {sym('v', 'v_j', 1)}\,\phi({sym('w', 'w_j', 2)}x + "
              rf"{sym('c', 'c_j', 3)}) + b\Big] + 42.5,\qquad x = \frac{{\text{{code}}/4095 - 0.5}}{{0.28}}"),
    substituted=(rf"x = {val(xp, '.3f')},\ \text{{largest 3 terms: }}" + " + ".join(
        rf"{val(Wc[1][j, 0], '.2f', 1)}\,\phi({val(Wc[0][0, j], '.2f', 2)}x + {val(bc[0][j], '.2f', 3)})" for j in top)
        + (r" + \dots" if H > 3 else "")),
    result=rf"\hat T = {t_probe:.2f}\ ^\circ\mathrm{{C}}\quad(\text{{physics: }} {t_true:.2f}\ ^\circ\mathrm{{C}}),\quad H = {H}",
    title="Blue = number of hidden units, vermillion = output weights, green = input weights, purple = hidden biases",
)
param_legend([("H", "hidden units (one bent piece each)", f"{H}", 0),
              ("v_j", "output weight of piece j (height)", f"{Wc[1][top[0], 0]:.3f}", 1),
              ("w_j", "input weight of piece j (steepness)", f"{Wc[0][0, top[0]]:.3f}", 2),
              ("c_j", "bias of piece j (position)", f"{bc[0][top[0]]:.3f}", 3)])
if not np.isfinite(rmse_c) or rmse_c > 50:
    st.error("Training diverged (loss overflow): the learning rate is too large for this setting. Lower it.")
elif rmse_c < 1.5:
    st.success(f"Validation RMSE {rmse_c:.2f} degC with {H} hidden units (straight line: {rmse_lin:.1f} degC). "
               "Close to the 0.3 degC reference noise.")
else:
    st.info(f"Validation RMSE {rmse_c:.2f} degC with {H} hidden units (straight line: {rmse_lin:.1f} degC). "
            "Add units or epochs.")
xs_c = np.linspace(-1.75, 1.75, 300)[:, None]
with np.errstate(all="ignore"):
    Hs = ACTS[act_c][0](xs_c @ Wc[0] + bc[0])
    yfit = (Hs @ Wc[1] + bc[1])[:, 0] * 48 + 42.5
codes = (xs_c[:, 0] * 0.28 + 0.5) * 4095
fig, axs = plt.subplots(1, 3, figsize=(16, 3.8))
axs[0].scatter(cal["code"], cal["temp_c"], s=7, color=PARAM_COLORS[7], label="calibration points")
axs[0].plot(codes, np.clip(yfit, -100, 250), color=PARAM_COLORS[0], lw=2.5, label=f"MLP 1-{H}-1")
axs[0].axvline(code_probe, color=PARAM_COLORS[3], lw=1)
axs[0].set(xlabel="ADC code", ylabel="temperature (degC)", title="Fit", ylim=(-60, 140))
axs[0].legend(fontsize=8)
axs[1].plot(codes, np.clip(Hs * Wc[1][:, 0] * 48, -300, 300), lw=1)
axs[1].set(xlabel="ADC code", ylabel="contribution (degC)", title=f"The {H} weighted pieces v_j phi(w_j x + c_j)")
axs[2].plot(np.arange(1, len(hist_c) + 1), hist_c, color=PARAM_COLORS[1])
axs[2].set(yscale="log", xlabel="epoch", ylabel="train loss (scaled MSE)", title="Loss curve")
plt.tight_layout()
_chart3.pyplot(fig)
plt.close(fig)
_notes3.caption("How to read these charts: left, the fitted calibration curve (blue) over the reference points; middle, "
           "the individual hidden-unit pieces that sum to the curve (with ReLU they are ramps, with tanh smooth "
           "steps); right, the training loss per epoch on a log scale. A flat loss early means too few units or "
           "too small a learning rate; a jagged one means the step is too large.")
# ---------------------------------------------------------------- part D
st.header("D. WS -> FT bin classifier: curved boundaries and the softmax")
_chart4, _ctl4, _notes4 = demo_block("31_mlp_backprop_4")
d1c = d2c = d3c = _ctl4
depth = d1c.radio("hidden layers", [0, 1, 2], index=2, horizontal=True,
                  help="0 = multinomial logistic regression (straight boundaries). 1-2 = learned curved features.")
width = d1c.slider("units per hidden layer", 2, 32, 16, help="More units = more flexible boundary. 8-32 is plenty "
                   "for two inputs.")
act_d = d2c.selectbox("activation", ["tanh", "relu", "sigmoid"], index=0, key="act_d",
                      help="tanh trains reliably at this size; sigmoid is slower (not zero-centred).")
ep_d = d2c.slider("epochs ", 5, 80, 40, step=5, help="Passes over 1000 training dies (batch 32, lr 0.1, momentum 0.9).")
@st.cache_data(show_spinner=False)
def fit_dies(depth_, width_, act_, ep_):
    d = ws_die_bins(1500, seed=0)
    X = d[["vth_mv", "ring_osc_mhz"]].to_numpy(dtype=float)
    y = d["bin"].to_numpy()
    Xtr, Xva, mu, sd = standardise(X[:1000], X[1000:])
    sizes = [2] + [int(width_)] * int(depth_) + [3]
    with np.errstate(all="ignore"):
        W, b, hist = train(sizes, Xtr, np.eye(3)[y[:1000]], act_, "softmax", 0.1, int(ep_), 32, 1)
        acc = float((forward(W, b, Xva, act_, "softmax")[1][-1].argmax(1) == y[1000:]).mean())
    return Xva, y[1000:], mu, sd, W, b, hist, acc
Xva_d, yva_d, mu_d, sd_d, Wd, bd, hist_d, acc_d = fit_dies(depth, width, act_d, ep_d)
probe = d3c.slider("probe die (validation index)", 0, len(Xva_d) - 1, 7, help="Die whose softmax is computed live.")
with np.errstate(all="ignore"):
    Zp, Ap = forward(Wd, bd, Xva_d[probe:probe + 1], act_d, "softmax")
logit = Zp[-1][0]
prob = Ap[-1][0]
n_par = sum(w.size + c.size for w, c in zip(Wd, bd))
st.markdown("**Live equation: softmax turns the probe die's output scores into bin probabilities**")
live_equation(
    symbolic=(rf"p_k = \frac{{e^{{z_k}}}}{{\sum_j e^{{z_j}}}},\quad z = ({sym('z0', 'z_{pass}', 0)},\ "
              rf"{sym('z1', 'z_{leak}', 1)},\ {sym('z2', 'z_{speed}', 2)})"),
    substituted=(rf"z = ({val(logit[0], '.2f', 0)},\ {val(logit[1], '.2f', 1)},\ {val(logit[2], '.2f', 2)}),\quad "
                 rf"p = \frac{{({val(np.exp(logit[0] - logit.max()), '.3f', 0)},\ {val(np.exp(logit[1] - logit.max()), '.3f', 1)},\ "
                 rf"{val(np.exp(logit[2] - logit.max()), '.3f', 2)})}}{{{np.exp(logit - logit.max()).sum():.3f}}}"),
    result=(rf"p = ({prob[0]:.3f},\ {prob[1]:.3f},\ {prob[2]:.3f}),\ \text{{predicted: {BIN_NAMES[int(prob.argmax())]}, "
            rf"true: {BIN_NAMES[int(yva_d[probe])]}}}"),
    title="Scores are shifted by their maximum before exp (numerically stable softmax)",
)
param_legend([("z_{pass}", "score of bin 0 pass (blue region)", f"{logit[0]:.2f}", 0),
              ("z_{leak}", "score of bin 1 leakage fail (vermillion region)", f"{logit[1]:.2f}", 1),
              ("z_{speed}", "score of bin 2 speed fail (green region)", f"{logit[2]:.2f}", 2)])
majority = float(np.mean(yva_d == 0))
msg = (f"Validation accuracy {acc_d:.3f} with {n_par} parameters ({depth} hidden layer(s)); always predicting pass "
       f"gives {majority:.3f}.")
(st.success if acc_d > 0.93 else st.info)(msg)
g1, g2 = np.meshgrid(np.linspace(-3, 3, 160), np.linspace(-3, 3, 160))
with np.errstate(all="ignore"):
    Pg = forward(Wd, bd, np.c_[g1.ravel(), g2.ravel()], act_d, "softmax")[1][-1]
fig, axs = plt.subplots(1, 2, figsize=(14, 4.4))
axs[0].contourf(g1 * sd_d[0] + mu_d[0], g2 * sd_d[1] + mu_d[1], Pg.argmax(1).reshape(g1.shape),
                levels=[-0.5, 0.5, 1.5, 2.5], colors=PARAM_COLORS[:3], alpha=0.18)
for k, mk in enumerate(["o", "x", "^"]):
    s = yva_d == k
    axs[0].scatter(Xva_d[s, 0] * sd_d[0] + mu_d[0], Xva_d[s, 1] * sd_d[1] + mu_d[1], s=9, marker=mk,
                   color=PARAM_COLORS[k], label=BIN_NAMES[k])
axs[0].scatter([Xva_d[probe, 0] * sd_d[0] + mu_d[0]], [Xva_d[probe, 1] * sd_d[1] + mu_d[1]], s=220,
               facecolors="none", edgecolors="k", lw=2, label="probe die")
axs[0].set(xlabel="vth (mV)", ylabel="ring oscillator (MHz)", title="Predicted bin regions (validation dies)")
axs[0].legend(fontsize=8, loc="upper right")
axs[1].bar(BIN_NAMES, prob, color=PARAM_COLORS[:3])
axs[1].set(ylim=(0, 1), ylabel="probability", title="Softmax of the probe die")
plt.tight_layout()
_chart4.pyplot(fig)
plt.close(fig)
_notes4.caption("How to read these charts: left, each shaded region is the bin the network predicts there, dots are "
           "validation dies coloured by their true FT bin; with 0 hidden layers the borders are straight lines, "
           "with hidden layers they bend around the low-vth (leakage) and slow corners. Right: the probability the "
           "network gives each bin for the circled die.")
# ---------------------------------------------------------------- trace
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m31 MLP + backprop", [
        {"concept": "Backpropagation (chain rule with reuse)",
         "formula": r"\Delta^{(l-1)} = \Delta^{(l)}W^{(l)\top}\odot\phi'(Z^{(l-1)})",
         "ds_role": "Gradient-based training of any differentiable model",
         "ds_detail": "Every deep-learning framework (Keras, PyTorch) runs this reverse pass automatically; knowing "
                      "it explains vanishing gradients, dead units and why gradient checks work.",
         "elec": "Custom loss for a test screen",
         "elec_detail": "Data: WS parametrics, FT bins. Decision: weight escapes more than overkill in the loss and "
                        "still train it. Pitfall: a hand-written gradient bug; always run a finite-difference check."},
        {"concept": "Hidden layers = learned nonlinear features",
         "formula": r"P(y\mid x) = \text{softmax}(W^{(L)\top}h(x) + b)",
         "ds_role": "Nonlinear classification",
         "ds_detail": "Logistic regression on features the network learns itself; curved class boundaries without "
                      "hand-made interaction terms.",
         "elec": "WS -> FT bin prediction per die",
         "elec_detail": "Data: one row per die, scaled and log-transformed parametrics. Decision: which dies to "
                        "flag before assembly. Pitfall: split by lot/wafer, not by die."},
        {"concept": "Universal approximation",
         "formula": r"f(x) \approx \sum_j v_j\,\phi(w_jx + c_j)",
         "ds_role": "Nonlinear regression / function approximation",
         "ds_detail": "Fits smooth curves without choosing a functional form; a flexible alternative to polynomials "
                      "and splines.",
         "elec": "Sensor and ADC calibration curves",
         "elec_detail": "Data: raw code vs reference temperature/voltage. Decision: the calibration table burned to "
                        "OTP. Pitfall: extrapolation outside the calibrated range is unreliable."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        "1. Build one row per die: WS parametrics (log-transform currents and leakage) and the FT bin.\n"
        "2. Split by lot or wafer; standardise with the training statistics only.\n"
        "3. Fit a 2-layer MLP in Keras (16-32 units, Adam 1e-3, early stopping, m32) and compare with logistic "
        "regression on the same split.\n"
        "4. Report per-bin recall, not just accuracy; check dies outside the training range separately.")
    st.markdown("#### When NOT to use it")
    st.markdown(
        "- A few hundred dies and a handful of parameters: logistic regression or gradient boosting (m17) is "
        "simpler, as accurate and easier to explain.\n"
        "- You need each parameter's effect for a physics review: use an interpretable model or SHAP (m43).\n"
        "- The calibration must be exact at a few points: use a lookup table or spline through them.")
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(
        "- **Speech and vision**: the same layers, deeper and with convolutions (m33).\n"
        "- **Finance**: credit scoring with MLPs on tabular features (m40).\n"
        "- **Control**: neural-network models of nonlinear plants in model-predictive control.\n"
        "- **Physics**: surrogate models of slow simulators (e.g. SPICE or TCAD sweeps).")
st.subheader("Key takeaways")
st.markdown(
    "- A neuron is a linear score bent by a nonlinear activation; without the bend, any depth stays linear.\n"
    "- Backprop is the chain rule with reuse: one forward pass, one backward pass, all gradients.\n"
    r"- Softmax + cross-entropy gives the output error $P - Y$; verify gradients with finite differences."
    "\n"
    "- One hidden layer can approximate any smooth curve; enough units, data and training decide if it does.\n"
    "- With identical weights, the NumPy network and Keras give identical numbers.")
key_formula(r"\frac{\partial J}{\partial W^{(l)}} = A^{(l-1)\top}\Delta^{(l)},\qquad "
            r"\Delta^{(l-1)} = \big(\Delta^{(l)}W^{(l)\top}\big)\odot\phi'(Z^{(l-1)}),\qquad \Delta^{(L)} = \tfrac1m(P - Y)",
            "Weight gradient = input to the layer times the error arriving at it; the error moves one layer back "
            "through the transposed weights and the activation slope.")
st.markdown("**Go deeper:** `modules/b5_deep_learning/m31_mlp_backprop/lesson.ipynb`")
module_nav("m31_mlp_backprop")
