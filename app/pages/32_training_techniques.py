"""m32 Training techniques: initialisation through depth, an optimiser race with the live Adam / RMSProp /
momentum update, learning-rate schedules, regularisation (L2, dropout) with early stopping on WS -> FT data, and
batch normalisation of one batch. All computations are small NumPy models, cached per setting."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.data_m31_m32 import WS_FEATURES, standardise, ws_die_bins  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import new_figure, use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import key_formula, module_nav, page_header  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402
page_header("m32_training_techniques", "m32 Training techniques explorer", est_time="75 min")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "Training a network means turning gradients (m31) into good weights. Four groups of techniques decide "
        "whether that works:\n\n"
        "- **Initialisation** (Xavier, He): start the weights at a scale that keeps the signal and the gradient the "
        "same size through every layer, so they neither vanish nor explode.\n"
        "- **Optimisers** (SGD, momentum, RMSProp, Adam): how a gradient becomes a step. Momentum averages past "
        "steps; RMSProp gives each weight its own step size; Adam does both and corrects the start-up bias.\n"
        "- **Learning-rate schedules**: big steps early, small steps late.\n"
        "- **Regularisation** (L2 / weight decay, dropout, batch norm, early stopping): stop a flexible network "
        "from memorising noise.\n\n"
        "**Analogy:** trimming a DAC with a feedback loop. Too high a loop gain oscillates (learning rate too "
        "large), a filter on the error smooths corrections (momentum), normalising each channel by its typical "
        "error lets one gain fit all channels (RMSProp / Adam), and you stop trimming when an independent check "
        "measurement stops improving (early stopping).\n\n"
        "**The data here.** A and B: synthetic signals and a quadratic loss bowl. D: 300 training dies with the 4 "
        "real WS parametrics plus 20 nuisance parametrics, 500 validation dies, 3 FT bins. E: one batch of a "
        "simulated parametric.")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        "1. Part A, choose ReLU and Xavier, depth 30 -> the signal shrinks by about 1/sqrt(2) per layer; switch to "
        "He -> it stays flat -> He's factor 2 compensates for ReLU zeroing half the inputs.\n"
        "2. Part A, tanh with the 'large' init -> almost every unit is saturated and the gradient collapses.\n"
        "3. Part B, raise the condition number to 100 with SGD -> zig-zag and slow progress; switch to Adam -> the "
        "valley looks round to it.\n"
        "4. Part B, step through the probe step -> the live equation shows m, s and the bias corrections; at t = 1 "
        "the Adam step is exactly the learning rate in each coordinate.\n"
        "5. Part B, add gradient noise -> constant-rate optimisers hover at a noise floor; Part C shows the cure.\n"
        "6. Part D, set dropout 0 and L2 0 -> validation loss turns up after a few epochs (over-fitting); add "
        "dropout 0.4 or L2 -> the gap closes; patience decides where early stopping cuts.\n"
        "7. Part E, set batch size 2 -> the normalised values jump around: batch norm needs reasonable batches.")
use_style()
# ---------------------------------------------------------------- part A
st.header("A. Initialisation: signal and gradient through depth")
_chart1, _ctl1, _notes1 = demo_block("32_training_techniques_1")
a1 = a2 = a3 = _ctl1
act_a = a1.selectbox("activation", ["relu", "tanh"], index=0,
                     help="ReLU needs He init; tanh (near 0 it is the identity) needs Xavier.")
init_a = a1.selectbox("weight init", ["he", "xavier", "small", "large"], index=0,
                      help="he: sd = sqrt(2/n_in). xavier: sd = sqrt(2/(n_in+n_out)). small: sd = 0.01. large: sd = 1. "
                           "Recommended: he for ReLU, xavier (Keras default glorot_uniform) for tanh/sigmoid.")
depth_a = a2.slider("depth (layers)", 2, 30, 20, help="Number of stacked layers of the same width.")
width_a = a2.slider("width (units per layer)", 16, 256, 128, step=16, help="n_in = n_out = width here.")
probe_l = a3.slider("probe layer", 1, 30, 10, help="Layer whose signal and gradient size are shown live.")
probe_l = min(probe_l, depth_a)
ACT = {"tanh": (np.tanh, lambda z, a: 1 - a ** 2), "relu": (lambda z: np.maximum(0, z), lambda z, a: (z > 0) * 1.0)}
def init_sd(kind, n_in, n_out):
    return {"small": 0.01, "xavier": np.sqrt(2 / (n_in + n_out)), "he": np.sqrt(2 / n_in), "large": 1.0}[kind]
@st.cache_data(show_spinner=False)
def depth_stats(depth, width, act, init, seed=0, n=256):
    rng = np.random.default_rng(seed)
    phi, dphi = ACT[act]
    As, Zs, Ws = [rng.normal(size=(n, width))], [], []
    for _ in range(depth):
        W = rng.normal(0, init_sd(init, width, width), (width, width))
        z = As[-1] @ W
        Ws.append(W)
        Zs.append(z)
        As.append(phi(z))
    g = rng.normal(size=(n, width)) / n
    gn = np.empty(depth)
    for l in reversed(range(depth)):
        dz = g * dphi(Zs[l], As[l + 1])
        gn[l] = np.linalg.norm(As[l].T @ dz)
        g = dz @ Ws[l].T
    rms = np.array([np.sqrt(np.mean(a ** 2)) for a in As[1:]])
    sat = np.array([np.mean(np.abs(a) > 0.99) if act == "tanh" else np.mean(a == 0) for a in As[1:]])
    return rms, gn, sat
rms, gn, sat = depth_stats(depth_a, width_a, act_a, init_a)
sd_w = init_sd(init_a, width_a, width_a)
half = 0.5 if act_a == "relu" else 1.0
gain = width_a * sd_w ** 2 * half
live_equation(
    symbolic=(rf"\operatorname{{Var}}(z) = {sym('n', 'n_{in}', 0)}\,{sym('s', r'\sigma_w^2', 1)}\,E[a^2],\qquad "
              rf"E[a^2] \approx {sym('h', 'c', 2)}\operatorname{{Var}}(z_{{prev}})\ \Rightarrow\ \text{{gain per layer}} = "
              rf"n_{{in}}\sigma_w^2 c"),
    substituted=(rf"\text{{gain}} = {val(width_a, '.0f', 0)}\cdot{val(sd_w ** 2, '.3g', 1)}\cdot{val(half, '.1f', 2)}"
                 rf" = {val(gain, '.3g')}\quad\Rightarrow\quad \text{{gain}}^{{{probe_l}}} = {val(gain ** probe_l, '.3g')}"),
    result=(rf"\text{{layer {probe_l}: RMS activation}} = {rms[probe_l - 1]:.3g},\quad \|\partial J/\partial W\| = "
            rf"{gn[probe_l - 1]:.3g},\quad \text{{{'saturated' if act_a == 'tanh' else 'zero'} units}} = {sat[probe_l - 1]:.0%}")
    .replace("%", r"\%"),
    title="c = 1/2 for ReLU (half the inputs are zeroed), about 1 for tanh near 0 (it saturates for large z)",
)
param_legend([("n_{in}", "inputs per unit (layer width)", f"{width_a}", 0),
              (r"\sigma_w^2", f"weight variance from the '{init_a}' rule", f"{sd_w ** 2:.4g}", 1),
              ("c", "fraction of the second moment kept by the activation", f"{half}", 2)])
ratio = rms[-1] / rms[0]
if ratio < 1e-3 or not np.isfinite(ratio):
    st.error(f"The signal shrinks by {ratio:.1e} from layer 1 to {depth_a}: vanishing. Early layers will not learn.")
elif ratio > 1e3:
    st.error(f"The signal grows by {ratio:.1e}: exploding activations and gradients.")
elif act_a == "tanh" and sat[-1] > 0.3:
    st.warning(f"{sat[-1]:.0%} of the last layer's units are saturated: gradients through them are near 0.")
else:
    st.success(f"Healthy: RMS changes by a factor {ratio:.2f} over {depth_a} layers.")
fig, axs = plt.subplots(1, 2, figsize=(14, 3.8))
L_ = np.arange(1, depth_a + 1)
axs[0].semilogy(L_, rms + 1e-300, "o-", color=PARAM_COLORS[0], ms=3)
axs[0].axvline(probe_l, color=PARAM_COLORS[3], lw=1)
axs[0].set(xlabel="layer", ylabel="RMS of activations", title="Forward signal")
axs[1].semilogy(L_, gn + 1e-300, "o-", color=PARAM_COLORS[1], ms=3)
axs[1].axvline(probe_l, color=PARAM_COLORS[3], lw=1)
axs[1].set(xlabel="layer", ylabel="||dJ/dW||", title="Gradient reaching each layer")
plt.tight_layout()
_chart1.pyplot(fig)
plt.close(fig)
_notes1.caption("How to read these charts: a flat line means each layer passes the signal (left) or the gradient "
           "(right) on at the same size, which is the goal of Xavier/He. A line falling steadily on this log scale "
           "is vanishing, a rising one is exploding. The purple line marks the probe layer.")
# ---------------------------------------------------------------- part B
st.header("B. Optimiser race on a narrow valley")
_chart2, _ctl2, _notes2 = demo_block("32_training_techniques_2")
b1c = b2c = b3c = _ctl2
opt = b1c.selectbox("optimiser (live equation)", ["adam", "rmsprop", "momentum", "sgd"], index=0,
                    help="Adam: default for most problems (lr 1e-3 on networks). SGD + momentum: strong with a tuned "
                         "schedule. RMSProp: adaptive without momentum.")
kappa = b1c.slider("condition number (valley narrowness)", 1.0, 100.0, 25.0, step=1.0,
                   help="Ratio of the steepest to the flattest curvature. Networks often have very large values.")
lr_b = b2c.select_slider("learning rate", options=[0.001, 0.003, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.2, 0.3],
                         value=0.03, help="SGD diverges above 2 / largest curvature (here 2 / kappa); Adam's lr is "
                                          "roughly the step size per coordinate.")
beta1 = b2c.slider("beta1 / momentum", 0.0, 0.99, 0.9, step=0.01,
                   help="Averaging of past gradients. 0.9 = about the last 10 steps (recommended).")
beta2 = b3c.slider("beta2 / rho", 0.5, 0.999, 0.999, step=0.001, format="%.3f",
                   help="Averaging of squared gradients. Adam 0.999, RMSProp 0.9 (Keras defaults).")
noise = b3c.slider("gradient noise sd", 0.0, 2.0, 0.0, step=0.1,
                   help="Simulates minibatch noise added to the exact gradient.")
steps_b = 150
probe_t = b1c.slider("probe step t", 1, steps_b, 1, help="Step whose update is shown live.")
@st.cache_data(show_spinner=False)
def race(kind, kappa_, lr_, b1_, b2_, noise_, steps=150, seed=0):
    rot = np.array([[np.cos(0.5), -np.sin(0.5)], [np.sin(0.5), np.cos(0.5)]])
    A = rot @ np.diag([kappa_, 1.0]) @ rot.T
    rng = np.random.default_rng(seed)
    w, v, m, s = np.array([1.0, 1.0]), np.zeros(2), np.zeros(2), np.zeros(2)
    rec = []
    for t in range(1, steps + 1):
        g = A @ w + noise_ * rng.normal(size=2)
        w_old = w.copy()
        if kind == "sgd":
            w = w - lr_ * g
        elif kind == "momentum":
            v = b1_ * v - lr_ * g
            w = w + v
        elif kind == "rmsprop":
            s = b2_ * s + (1 - b2_) * g * g
            w = w - lr_ * g / (np.sqrt(s) + 1e-7)
        else:
            m = b1_ * m + (1 - b1_) * g
            s = b2_ * s + (1 - b2_) * g * g
            w = w - lr_ * (m / (1 - b1_ ** t)) / (np.sqrt(s / (1 - b2_ ** t)) + 1e-7)
        if not np.all(np.isfinite(w)) or np.abs(w).max() > 1e6:
            w = np.clip(np.nan_to_num(w, nan=1e6), -1e6, 1e6)
        rec.append(np.r_[w_old, g, m, s, v, w])
    rec = np.array(rec)
    loss = 0.5 * np.einsum("ti,ij,tj->t", rec[:, -2:], A, rec[:, -2:])
    return A, rec, loss
A_b, rec, loss_b = race(opt, kappa, lr_b, beta1, beta2, noise)
_, rec_sgd, loss_sgd = race("sgd", kappa, lr_b, beta1, beta2, noise)
r = rec[probe_t - 1]
w_old, g, m_, s_, v_, w_new = r[0:2], r[2:4], r[4:6], r[6:8], r[8:10], r[10:12]
st.markdown(f"**Live equation: the {opt} update at step t = {probe_t} (coordinate 1 shown)**")
if opt == "adam":
    c1_, c2_ = 1 - beta1 ** probe_t, 1 - beta2 ** probe_t
    live_equation(
        symbolic=(rf"m_t = {sym('b1', r'\beta_1', 0)}m_{{t-1}} + (1-\beta_1){sym('g', 'g_t', 1)},\ "
                  rf"s_t = {sym('b2', r'\beta_2', 2)}s_{{t-1}} + (1-\beta_2)g_t^2,\ "
                  rf"\theta_{{t+1}} = \theta_t - {sym('lr', r'\eta', 3)}\frac{{m_t/(1-\beta_1^t)}}{{\sqrt{{s_t/(1-\beta_2^t)}} + \epsilon}}"),
        substituted=(rf"g = {val(g[0], '.4g', 1)},\ m = {val(m_[0], '.4g')},\ s = {val(s_[0], '.4g')},\ "
                     rf"1-\beta_1^t = {val(c1_, '.4g', 0)},\ 1-\beta_2^t = {val(c2_, '.4g', 2)},\ \eta = {val(lr_b, '.3g', 3)}"),
        result=(rf"\hat m = {m_[0] / c1_:.4g},\ \hat s = {s_[0] / c2_:.4g},\ \text{{step}} = {w_new[0] - w_old[0]:.4g},"
                rf"\ \theta_1: {w_old[0]:.4f} \to {w_new[0]:.4f}"),
        title="Blue = beta1, vermillion = gradient, green = beta2, purple = learning rate",
    )
elif opt == "rmsprop":
    live_equation(
        symbolic=(rf"s_t = {sym('b2', r'\rho', 2)}s_{{t-1}} + (1-\rho){sym('g', 'g_t', 1)}^2,\qquad "
                  rf"\theta_{{t+1}} = \theta_t - \frac{{{sym('lr', r'\eta', 3)}}}{{\sqrt{{s_t}} + \epsilon}}g_t"),
        substituted=rf"g = {val(g[0], '.4g', 1)},\ s = {val(s_[0], '.4g')},\ \rho = {val(beta2, '.3f', 2)},\ \eta = {val(lr_b, '.3g', 3)}",
        result=rf"\text{{step}} = {w_new[0] - w_old[0]:.4g},\ \theta_1: {w_old[0]:.4f} \to {w_new[0]:.4f}",
        title="Each coordinate is divided by its own running RMS gradient",
    )
elif opt == "momentum":
    live_equation(
        symbolic=(rf"v_{{t+1}} = {sym('b1', r'\beta', 0)}v_t - {sym('lr', r'\eta', 3)}{sym('g', 'g_t', 1)},\qquad "
                  rf"\theta_{{t+1}} = \theta_t + v_{{t+1}}"),
        substituted=rf"g = {val(g[0], '.4g', 1)},\ \beta = {val(beta1, '.2f', 0)},\ \eta = {val(lr_b, '.3g', 3)}",
        result=(rf"v = {v_[0]:.4g}\ (\text{{steady-state step }}\eta g/(1-\beta) = {lr_b * g[0] / max(1e-9, 1 - beta1):.4g}),"
                rf"\ \theta_1: {w_old[0]:.4f} \to {w_new[0]:.4f}"),
        title="Keras SGD(momentum=beta) convention",
    )
else:
    live_equation(
        symbolic=rf"\theta_{{t+1}} = \theta_t - {sym('lr', r'\eta', 3)}{sym('g', 'g_t', 1)}",
        substituted=rf"= {val(w_old[0], '.4f')} - {val(lr_b, '.3g', 3)}\cdot{val(g[0], '.4g', 1)}",
        result=rf"\theta_1 = {w_new[0]:.4f};\ \text{{stable only if }} \eta < 2/\kappa = {2 / kappa:.4g}",
        title="Plain gradient descent",
    )
param_legend([(r"\beta_1", "momentum / first-moment averaging", f"{beta1:.2f}", 0),
              ("g_t", "gradient at the probe step (coordinate 1)", f"{g[0]:.4g}", 1),
              (r"\beta_2", "second-moment averaging (Adam beta2, RMSProp rho)", f"{beta2:.3f}", 2),
              (r"\eta", "learning rate", f"{lr_b:g}", 3)])
fin, fin_sgd = float(loss_b[-1]), float(loss_sgd[-1])
if not np.isfinite(fin) or fin > 1e3:
    st.error(f"{opt} diverged: the step is too large for this valley. Lower the learning rate.")
else:
    st.info(f"Loss after {steps_b} steps: {opt} {fin:.2e}, plain SGD at the same rate {fin_sgd:.2e}.")
g1, g2 = np.meshgrid(np.linspace(-1.6, 1.6, 160), np.linspace(-1.6, 1.6, 160))
LL = 0.5 * (A_b[0, 0] * g1 ** 2 + 2 * A_b[0, 1] * g1 * g2 + A_b[1, 1] * g2 ** 2)
fig, axs = plt.subplots(1, 2, figsize=(14, 4.4))
axs[0].contour(g1, g2, LL, levels=np.logspace(-3, 2, 15), colors="#CBD5E1")
axs[0].plot(rec_sgd[:, -2], rec_sgd[:, -1], "o-", ms=2, lw=1, color=PARAM_COLORS[7], label="sgd (same lr)")
axs[0].plot(rec[:, -2], rec[:, -1], "o-", ms=2, lw=1.5, color=PARAM_COLORS[0], label=opt)
axs[0].scatter([w_old[0]], [w_old[1]], s=90, color=PARAM_COLORS[3], edgecolors="k", zorder=5, label="probe step")
axs[0].set(xlim=(-1.6, 1.6), ylim=(-1.6, 1.6), xlabel="theta 1", ylabel="theta 2", title="Paths")
axs[0].legend(fontsize=8)
axs[1].semilogy(np.clip(loss_sgd, 1e-16, 1e8), color=PARAM_COLORS[7], label="sgd")
axs[1].semilogy(np.clip(loss_b, 1e-16, 1e8), color=PARAM_COLORS[0], label=opt)
axs[1].axvline(probe_t, color=PARAM_COLORS[3], lw=1)
axs[1].set(xlabel="step", ylabel="loss", title="Loss vs step")
axs[1].legend(fontsize=8)
plt.tight_layout()
_chart2.pyplot(fig)
plt.close(fig)
_notes2.caption("How to read these charts: left, contour lines of the loss (an elongated, rotated bowl) and the path of "
           "each optimiser from (1, 1) to the minimum at (0, 0); zig-zags across the valley are wasted steps. Right, "
           "the loss per step on a log scale; with gradient noise the curves flatten at a noise floor.")
# ---------------------------------------------------------------- part C
st.header("C. Learning-rate schedules")
_chart3, _ctl3, _notes3 = demo_block("32_training_techniques_3")
c1c = c2c = c3c = _ctl3
sched = c1c.selectbox("schedule", ["cosine + warm-up", "cosine", "exponential", "step", "constant"], index=0,
                      help="cosine + warm-up: the common default for Adam on networks. step: classic for SGD.")
eta0 = c1c.select_slider("base rate eta0", options=[1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1], value=1e-3,
                         help="Peak learning rate.")
T_total = c2c.slider("total steps T", 100, 5000, 1000, step=100, help="epochs x batches per epoch.")
warm = c2c.slider("warm-up steps", 0, 500, 100, step=10, help="Linear ramp from 0 (cosine + warm-up only). "
                  "Recommended: 1-10 % of T.")
gamma = c3c.slider("decay factor gamma", 0.1, 0.95, 0.5, step=0.05, help="Multiplier per decay period (step / exponential).")
every = c3c.slider("decay period (steps)", 10, 1000, 200, step=10, help="Steps per factor gamma.")
t_probe = c1c.slider("probe step", 0, 5000, 300, step=10, help="Step at which the rate is evaluated live.")
t_probe = min(t_probe, T_total)
warm_eff = min(warm, T_total - 1)
def lr_at(t):
    t = np.asarray(t, dtype=float)
    if sched == "constant":
        return np.full_like(t, eta0)
    if sched == "step":
        return eta0 * gamma ** np.floor(t / every)
    if sched == "exponential":
        return eta0 * gamma ** (t / every)
    if sched == "cosine":
        return 0.5 * eta0 * (1 + np.cos(np.pi * np.minimum(t, T_total) / T_total))
    u = np.clip((t - warm_eff) / max(1, T_total - warm_eff), 0, 1)
    return np.where(t < warm_eff, eta0 * t / max(1, warm_eff), 0.5 * eta0 * (1 + np.cos(np.pi * u)))
FORM = {"constant": (r"\eta_t = \eta_0", rf"\eta_t = {val(eta0, '.0e', 0)}"),
        "step": (rf"\eta_t = {sym('e', r'\eta_0', 0)}\,{sym('g', r'\gamma', 1)}^{{\lfloor t/{sym('s', 's', 2)}\rfloor}}",
                 rf"= {val(eta0, '.0e', 0)}\cdot{val(gamma, '.2f', 1)}^{{\lfloor {t_probe}/{val(every, '.0f', 2)}\rfloor}}"),
        "exponential": (rf"\eta_t = {sym('e', r'\eta_0', 0)}\,{sym('g', r'\gamma', 1)}^{{t/{sym('s', 's', 2)}}}",
                        rf"= {val(eta0, '.0e', 0)}\cdot{val(gamma, '.2f', 1)}^{{{t_probe}/{val(every, '.0f', 2)}}}"),
        "cosine": (rf"\eta_t = \tfrac12{sym('e', r'\eta_0', 0)}\big(1 + \cos\frac{{\pi t}}{{{sym('T', 'T', 3)}}}\big)",
                   rf"= \tfrac12\cdot{val(eta0, '.0e', 0)}\big(1 + \cos\frac{{\pi\cdot{t_probe}}}{{{val(T_total, '.0f', 3)}}}\big)"),
        "cosine + warm-up": (rf"\eta_t = \begin{{cases}}\eta_0 t/{sym('w', 't_w', 4)} & t < t_w\\ \tfrac12{sym('e', r'\eta_0', 0)}"
                             rf"\big(1+\cos\frac{{\pi(t - t_w)}}{{{sym('T', 'T', 3)} - t_w}}\big) & t \ge t_w\end{{cases}}",
                             rf"t = {t_probe},\ t_w = {val(warm_eff, '.0f', 4)},\ T = {val(T_total, '.0f', 3)},\ \eta_0 = {val(eta0, '.0e', 0)}")}
live_equation(symbolic=FORM[sched][0], substituted=FORM[sched][1],
              result=rf"\eta_{{{t_probe}}} = {float(lr_at(t_probe)):.3e}", title=f"{sched} schedule")
param_legend([(r"\eta_0", "base (peak) learning rate", f"{eta0:g}", 0), (r"\gamma", "decay factor", f"{gamma:.2f}", 1),
              ("s", "decay period", f"{every}", 2), ("T", "total steps", f"{T_total}", 3), ("t_w", "warm-up steps", f"{warm_eff}", 4)])
st.info(f"At step {t_probe} the rate is {float(lr_at(t_probe)) / eta0:.1%} of its peak.")
ts = np.arange(0, T_total + 1)
fig, ax = new_figure("", "optimiser step t", "learning rate")
ax.plot(ts, lr_at(ts), color=PARAM_COLORS[0], lw=2.5)
ax.scatter([t_probe], [float(lr_at(t_probe))], color=PARAM_COLORS[3], s=80, zorder=5, edgecolors="k")
_chart3.pyplot(fig)
plt.close(fig)
_notes3.caption("How to read this chart: the learning rate the optimiser uses at every step; the purple dot is the "
           "probe step. Large early steps make fast progress, small late steps let the weights settle instead of "
           "rattling at the noise floor of Part B.")
# ---------------------------------------------------------------- part D
st.header("D. Regularisation and early stopping on WS -> FT data")
_chart4, _ctl4, _notes4 = demo_block("32_training_techniques_4")
d1c = d2c = d3c = _ctl4
width_d = d1c.slider("hidden units (2 layers)", 4, 128, 64, step=4, help="Capacity. 4 under-fits; 128 can memorise "
                     "300 dies.")
drop = d1c.slider("dropout rate p", 0.0, 0.7, 0.0, step=0.05, help="Fraction of hidden units zeroed per step in "
                  "training (inverted dropout). Recommended 0.1-0.5.")
l2 = d2c.select_slider("L2 strength lambda", options=[0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2], value=0.0,
                       help="Adds (lambda/2) * sum of squared weights to the loss (mean cross-entropy).")
epochs_d = d2c.slider("epochs", 10, 150, 80, step=10, help="Adam, lr 3e-3, batch 32, 300 training dies.")
patience = d3c.slider("early-stopping patience", 1, 50, 15, help="Epochs without a new best validation loss "
                      "before stopping. Recommended 10-30.")
@st.cache_data(show_spinner=False)
def train_reg(width, p, lam, epochs, seed=0):
    d = ws_die_bins(800, seed=2, n_noise=20)
    cols = WS_FEATURES + [f"noise_{j}" for j in range(1, 21)]
    X = d[cols].to_numpy(dtype=float, copy=True)
    X[:, 2:4] = np.log(X[:, 2:4])
    y = d["bin"].to_numpy()
    Xtr, Xva, _, _ = standardise(X[:300], X[300:])
    Ytr = np.eye(3)[y[:300]]
    rng = np.random.default_rng(seed)
    sizes = [X.shape[1], width, width, 3]
    W = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
    b = [np.zeros(n) for n in sizes[1:]]
    params = W + b
    M = [np.zeros_like(q) for q in params]
    S = [np.zeros_like(q) for q in params]
    def fwd(X_, train):
        a, cache = X_, []
        for l in range(2):
            z = a @ W[l] + b[l]
            a = np.maximum(0, z)
            mask = (rng.random(a.shape) >= p) / (1 - p) if (train and p > 0) else np.ones_like(a)
            a = a * mask
            cache.append((z, mask, a))
        z = a @ W[2] + b[2]
        z = z - z.max(1, keepdims=True)
        P = np.exp(z) / np.exp(z).sum(1, keepdims=True)
        return P, cache
    def ce(X_, y_):
        P, _ = fwd(X_, False)
        return float(-np.mean(np.log(np.clip(P[np.arange(len(y_)), y_], 1e-300, None))))
    hist, t = {"train": [], "val": [], "val_acc": []}, 0
    for _ in range(epochs):
        idx = rng.permutation(300)
        for s0 in range(0, 300, 32):
            j = idx[s0:s0 + 32]
            P, cache = fwd(Xtr[j], True)
            D = (P - Ytr[j]) / len(j)
            acts = [Xtr[j], cache[0][2], cache[1][2]]
            gW, gb = [None] * 3, [None] * 3
            for l in (2, 1, 0):
                gW[l] = acts[l].T @ D + lam * W[l]
                gb[l] = D.sum(0)
                if l > 0:
                    z, mask, _ = cache[l - 1]
                    D = (D @ W[l].T) * mask * (z > 0)
            t += 1
            for i, (q, gq) in enumerate(zip(params, gW + gb)):
                M[i] = 0.9 * M[i] + 0.1 * gq
                S[i] = 0.999 * S[i] + 0.001 * gq * gq
                q -= 3e-3 * (M[i] / (1 - 0.9 ** t)) / (np.sqrt(S[i] / (1 - 0.999 ** t)) + 1e-7)
        hist["train"].append(ce(Xtr, y[:300]))
        hist["val"].append(ce(Xva, y[300:]))
        hist["val_acc"].append(float((fwd(Xva, False)[0].argmax(1) == y[300:]).mean()))
    n_par = sum(q.size for q in params)
    return {k: np.array(v) for k, v in hist.items()}, n_par
hist_d, n_par = train_reg(width_d, drop, l2, epochs_d)
best, wait, stop = np.inf, 0, len(hist_d["val"]) - 1
best_i = 0
for i, v in enumerate(hist_d["val"]):
    if v < best:
        best, best_i, wait = v, i, 0
    else:
        wait += 1
        if wait >= patience:
            stop = i
            break
live_equation(
    symbolic=(rf"J = \text{{CE}} + \frac{{{sym('l', r'\lambda', 1)}}}{{2}}\sum w^2,\qquad \tilde a = a\odot\frac{{d}}{{1-{sym('p', 'p', 0)}}},"
              rf"\ d\sim\text{{Bernoulli}}(1-p),\qquad \text{{stop when }}{sym('P', r'\text{patience}', 2)}\text{{ epochs without a new best}}"),
    substituted=(rf"\lambda = {val(l2, '.0e' if l2 else '.0f', 1)},\quad \text{{survivor scale }} 1/(1-{val(drop, '.2f', 0)}) = "
                 rf"{val(1 / (1 - drop), '.3f', 0)},\quad \text{{patience}} = {val(patience, '.0f', 2)}"),
    result=(rf"\text{{best epoch }} {best_i + 1},\ \text{{stop at }} {stop + 1},\ \text{{val loss: best }} {hist_d['val'][best_i]:.3f},"
            rf"\ \text{{last }} {hist_d['val'][-1]:.3f},\ \text{{val acc at best }} {hist_d['val_acc'][best_i]:.3f}"),
    title=f"{n_par} parameters on 300 training dies (24 inputs, 20 of them pure noise)",
)
param_legend([("p", "dropout rate", f"{drop:.2f}", 0), (r"\lambda", "L2 strength", f"{l2:g}", 1),
              (r"\text{patience}", "early-stopping patience (epochs)", f"{patience}", 2)])
gap = hist_d["val"][-1] - hist_d["train"][-1]
if hist_d["train"][-1] > 0.4:
    st.warning(f"Under-fitting: the training loss is still {hist_d['train'][-1]:.2f}. More units or epochs, less "
               "regularisation.")
elif hist_d["val"][-1] > 1.3 * hist_d["val"].min():
    st.warning(f"Over-fitting: validation loss rose from {hist_d['val'].min():.3f} to {hist_d['val'][-1]:.3f} while "
               f"the training loss fell to {hist_d['train'][-1]:.3f}. Early stopping at epoch {best_i + 1} keeps the best "
               "weights; dropout or L2 reduce the gap.")
else:
    st.success(f"Good fit: validation loss {hist_d['val'][-1]:.3f}, gap to training {gap:.3f}.")
ep = np.arange(1, len(hist_d["train"]) + 1)
fig, ax = new_figure("", "epoch", "cross-entropy")
ax.plot(ep, hist_d["train"], color=PARAM_COLORS[0], label="train")
ax.plot(ep, hist_d["val"], color=PARAM_COLORS[1], label="validation")
ax.axvline(best_i + 1, color=PARAM_COLORS[2], ls="--", label="best epoch (weights restored)")
ax.axvspan(stop + 1, ep[-1] + 0.5, color=PARAM_COLORS[7], alpha=0.12, label="not run (early stopping)")
ax.set_ylim(0, max(1.6, float(np.nanmin([hist_d["val"].max(), 3.0]))))
ax.legend(fontsize=8)
_chart4.pyplot(fig)
plt.close(fig)
_notes4.caption("How to read this chart: blue is the loss on the 300 training dies (measured without dropout), "
           "vermillion on 500 held-out dies. A widening gap with a rising vermillion curve is over-fitting; both "
           "curves high is under-fitting. Early stopping keeps the weights at the green line and would not run the "
           "grey zone.")
# ---------------------------------------------------------------- part E
st.header("E. Batch normalisation of one batch")
_chart5, _ctl5, _notes5 = demo_block("32_training_techniques_5")
e1c = e2c = e3c = _ctl5
B = e1c.slider("batch size", 2, 256, 32, help="Rows per batch. Batch norm statistics are noisy below about 16.")
mu_in = e1c.slider("input mean", -10.0, 10.0, 4.0, step=0.5, help="Location of the raw feature (e.g. an unscaled "
                   "pre-activation).")
sd_in = e2c.slider("input sd", 0.1, 10.0, 3.0, step=0.1, help="Spread of the raw feature.")
gam = e2c.slider("gamma (learned scale)", 0.1, 3.0, 1.0, step=0.1, help="Learned output sd after normalisation.")
bet = e3c.slider("beta (learned shift)", -3.0, 3.0, 0.0, step=0.1, help="Learned output mean.")
row = e3c.slider("probe row", 1, 256, 1, help="Row of the batch normalised live.")
row = min(row, B)
xb = np.random.default_rng(7).normal(mu_in, sd_in, 256)[:B]
mb, vb = xb.mean(), xb.var()
eps = 1e-3
xh = (xb - mb) / np.sqrt(vb + eps)
yb = gam * xh + bet
xi = xb[row - 1]
live_equation(
    symbolic=(rf"\hat x_i = \frac{{{sym('x', 'x_i', 0)} - {sym('mu', r'\mu_B', 1)}}}{{\sqrt{{{sym('v', r'\sigma_B^2', 2)} + \epsilon}}}},\qquad "
              rf"y_i = {sym('g', r'\gamma', 3)}\hat x_i + {sym('b', r'\beta', 4)}"),
    substituted=(rf"\hat x = \frac{{{val(xi, '.3f', 0)} - {val(mb, '.3f', 1)}}}{{\sqrt{{{val(vb, '.3f', 2)} + 0.001}}}} = "
                 rf"{val(xh[row - 1], '.3f')},\qquad y = {val(gam, '.1f', 3)}\cdot{val(xh[row - 1], '.3f')} + {val(bet, '.1f', 4)}"),
    result=rf"y_{{{row}}} = {yb[row - 1]:.3f};\quad \text{{batch output mean }} {yb.mean():.3f},\ \text{{sd }} {yb.std():.3f}",
    title="Training mode: the batch's own mean and variance (inference uses running averages)",
)
param_legend([("x_i", "raw value of the probe row", f"{xi:.3f}", 0), (r"\mu_B", "batch mean", f"{mb:.3f}", 1),
              (r"\sigma_B^2", "batch variance (biased, divide by B)", f"{vb:.3f}", 2), (r"\gamma", "learned scale", f"{gam:.1f}", 3),
              (r"\beta", "learned shift", f"{bet:.1f}", 4)])
err_mu = abs(mb - mu_in) / sd_in
if B < 8:
    st.warning(f"With {B} rows the batch mean is off by {err_mu:.2f} population sd: the normalisation of each die "
               "depends strongly on which other dies share its batch.")
else:
    st.info(f"Batch mean {mb:.2f} vs population {mu_in:.2f} (error {err_mu:.2f} sd, typical 1/sqrt(B) = {1 / np.sqrt(B):.2f}).")
fig, axs = plt.subplots(1, 2, figsize=(14, 3.6))
axs[0].hist(xb, bins=min(30, max(5, B // 4)), color=PARAM_COLORS[0], alpha=0.7)
axs[0].axvline(mb, color=PARAM_COLORS[1], lw=2, label="batch mean")
axs[0].set(title="Raw feature in the batch", xlabel="x")
axs[0].legend(fontsize=8)
axs[1].hist(yb, bins=min(30, max(5, B // 4)), color=PARAM_COLORS[2], alpha=0.7)
axs[1].axvline(yb[row - 1], color=PARAM_COLORS[3], lw=2, label="probe row")
axs[1].set(title="After batch norm: mean beta, sd gamma", xlabel="y")
axs[1].legend(fontsize=8)
plt.tight_layout()
_chart5.pyplot(fig)
plt.close(fig)
_notes5.caption("How to read these charts: left, the raw values of one feature across the batch; right, the same values "
           "after batch norm. Whatever the raw location and scale, the output has mean beta and sd gamma, so the "
           "next layer always sees inputs of a controlled size.")
# ---------------------------------------------------------------- trace
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m32 Training techniques", [
        {"concept": "Xavier / He initialisation",
         "formula": r"\sigma_w^2 = 2/n_{in}\ \text{(ReLU)}",
         "ds_role": "Trainable deep models",
         "ds_detail": "Keeps signals and gradients the same size through depth; without it deep nets do not train.",
         "elec": "Deep models of WS parametric arrays",
         "elec_detail": "Data: hundreds of WS tests per die. Decision: whether a deeper net is trainable at all. "
                        "Pitfall: unscaled inputs undo the init assumptions."},
        {"concept": "Adam / momentum / schedules",
         "formula": r"\theta \leftarrow \theta - \eta\,\hat m/(\sqrt{\hat s}+\epsilon)",
         "ds_role": "Optimisation (model fitting)",
         "ds_detail": "Fast, robust minimisation of noisy minibatch losses; the default in every DL framework.",
         "elec": "Training any NN on test data",
         "elec_detail": "Data: minibatches of dies. Decision: lr and schedule. Pitfall: a too-large rate shows as a "
                        "jagged or NaN loss curve."},
        {"concept": "L2, dropout, early stopping",
         "formula": r"J + \tfrac\lambda2\|\theta\|^2",
         "ds_role": "Regularisation / generalisation control",
         "ds_detail": "Trades a little bias for much less variance; chosen on a validation split.",
         "elec": "Screen rules from few labelled fails",
         "elec_detail": "Data: few hundred FT fails with many WS parameters. Decision: a model that holds on new "
                        "lots. Pitfall: early stopping on the test lots inflates the reported accuracy."},
        {"concept": "Batch normalisation",
         "formula": r"y = \gamma\frac{x-\mu_B}{\sqrt{\sigma_B^2+\epsilon}} + \beta",
         "ds_role": "Optimisation (model fitting)",
         "ds_detail": "Stabilises layer inputs so higher learning rates work.",
         "elec": "Training any NN on test data",
         "elec_detail": "Data: batches of 32+ dies. Pitfall: batches from one lot only shift the statistics; "
                        "shuffle across lots."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        "1. Split by lot: training lots, validation lots (early stopping, tuning), test lots (report once).\n"
        "2. Start with Adam 1e-3, He init, ReLU, batch 64, EarlyStopping(patience 20, restore_best_weights=True).\n"
        "3. Plot train and validation loss; if they diverge add dropout 0.2-0.4 or AdamW weight decay; if both are "
        "high, add capacity.\n"
        "4. Repeat the final choice over 3-5 seeds before trusting a difference between configurations.")
    st.markdown("#### When NOT to use it")
    st.markdown(
        "- Batch norm with batches below ~16 rows or highly correlated batches (one wafer per batch): use layer "
        "normalisation or none.\n"
        "- Dropout on a tiny under-fitting net: it only adds noise.\n"
        "- Early stopping when there is no independent validation split: you will select on noise.")
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(
        "- **Large language and vision models**: AdamW + warm-up + cosine is the standard recipe.\n"
        "- **Signal processing**: momentum and RMS normalisation mirror adaptive filters (LMS / NLMS).\n"
        "- **Control**: early stopping is like stopping an iterative calibration when the check measurement stalls.")
st.subheader("Key takeaways")
st.markdown(
    "- Xavier for tanh, He for ReLU: each layer then multiplies the signal and gradient size by about 1.\n"
    "- Momentum averages steps, RMSProp scales each weight by its RMS gradient, Adam does both with bias correction.\n"
    "- Schedules reduce the noise floor at the end of training; warm-up protects the first Adam steps.\n"
    "- L2 equals weight decay for SGD but not for Adam (use AdamW); dropout approximates a geometric ensemble.\n"
    "- Batch norm standardises each layer per batch; early stopping picks the epoch on validation data.")
key_formula(r"\hat m_t = \frac{m_t}{1-\beta_1^t},\quad \hat s_t = \frac{s_t}{1-\beta_2^t},\quad "
            r"\theta_{t+1} = \theta_t - \eta\,\frac{\hat m_t}{\sqrt{\hat s_t}+\epsilon}",
            "Adam: a bias-corrected running mean of the gradient divided by a bias-corrected running RMS; the step is "
            "about eta in every coordinate.")
st.markdown("**Go deeper:** `modules/b5_deep_learning/m32_training_techniques/lesson.ipynb`")
module_nav("m32_training_techniques")
