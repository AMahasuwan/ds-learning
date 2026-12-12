"""m34 RNN / LSTM / GRU: thermal lag as a one-unit RNN, vanishing gradients through time, a single LSTM / GRU cell
stepper with live gates, and the trained sequence models (temperature ramp; tester drift vs the m28 ARIMA baseline)."""
import json
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dslearn.data_m33_m34 import temp_ramp_response  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import new_figure, use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import callout, key_formula, module_nav, page_header, step_card  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402
ASSETS = ROOT / "modules" / "b5_deep_learning" / "m34_rnn_lstm_gru" / "assets" / "m34_results.json"
page_header("m34_rnn_lstm_gru", "m34 Recurrent networks (RNN, LSTM, GRU) explorer")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "A **recurrent network** reads a sequence one step at a time and keeps a **hidden state** $h_t$, a running "
        r"summary of the past: $h_t = \tanh(x_tW + h_{t-1}U + b)$, with the same weights at every step. Training "
        "unrolls the loop and backpropagates through time (**BPTT**); the gradient is multiplied by the same "
        "Jacobian at every step, so in a plain RNN it **vanishes** after a few tens of steps. The **LSTM** adds a "
        r"memory cell $c_t = f_t c_{t-1} + i_t g_t$ whose self-loop is controlled by a **forget gate** $f_t$; the "
        r"**GRU** blends old and new state with one **update gate**: $h_t = z_t h_{t-1} + (1 - z_t)\tilde h_t$.\n\n"
        "**Analogy:** the die temperature during a chuck ramp. It moves a fixed fraction toward the chuck each "
        "sample, so it 'remembers' the past; the forget gate is that fraction, but learned and allowed to change "
        "with the input.\n\n"
        "**The data here.** A: `temp_ramp_response`: chuck ramps -40 to 125 C, die lags with time constant tau, "
        "sensor mV = quadratic of die T. D: an LSTM / GRU / SimpleRNN trained on 300 ramp sequences, and a GRU vs "
        "ARIMA forecast of an m28 tester drift series (trained once on the GPU by `scripts/make_m34.py`).")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        r"1. Part A, raise $\tau$ to 20 -> the die (RNN state) lags far behind the chuck, and the static model "
        "(current chuck T only) shows a large hysteresis error -> memory matters.\n"
        r"2. Part B, set the spectral radius $\rho$ to 0.5 -> the gradient from 30 steps back is about $10^{-9}$: "
        r"the RNN cannot learn that dependency. Set $\rho$ = 1.5 -> the norm first grows (explodes), then tanh "
        "saturation caps it.\n"
        "3. Part C, LSTM, forget bias 4 -> the cell keeps the pulse for the whole record; forget bias -2 -> it is "
        "gone in a few steps. Switch to GRU and move the update bias for the same effect.\n"
        "4. Move the **probe step** -> the live equation shows each gate value at that step.\n"
        "5. Part D, pick **tester drift** -> ARIMA (m28) is the model to beat; the GRU only ties it on this "
        "linear series. Pick **temperature ramp** -> all recurrent models beat the static fit by about 10x.")
use_style()
def sig(z):
    return 1.0 / (1.0 + np.exp(-z))
@st.cache_data(show_spinner=False)
def ramp(seed):
    T, _, _ = temp_ramp_response(1, length=150, seed=seed)
    return T[0].astype(float)
# ---------------------------------------------------------------- part A
st.header("A. Thermal lag is a one-unit linear RNN")
_chart1, _ctl1, _notes1 = demo_block("34_rnn_lstm_gru_1")
with step_card("Set the die time constant and pick a ramp", 1):
    a1, a2 = st.columns(2)
    tau = a1.slider("die time constant tau (samples)", 1.0, 30.0, 6.0, step=0.5,
                    help="How many samples the die needs to cover 63 % of a chuck step. Larger = more memory needed.")
    rseed = a2.slider("ramp profile seed", 0, 9, 0, help="Draws another chuck ramp / soak profile.")
    probe_t = a2.slider("probe sample t", 1, 149, 40, help="Sample shown in the live equation.")
T = ramp(rseed)
a = float(np.exp(-1.0 / tau))
h = np.zeros_like(T)
h[0] = T[0]
for t in range(1, len(T)):
    h[t] = a * h[t - 1] + (1 - a) * T[t]
v_true = 600 - 1.8 * h + 0.002 * h ** 2
v_static = 600 - 1.8 * T + 0.002 * T ** 2
live_equation(
    symbolic=rf"h_t = {sym('a', 'a', 1)}\,h_{{t-1}} + (1-{sym('a', 'a', 1)})\,{sym('x', 'x_t', 0)},\qquad "
             rf"{sym('a', 'a', 1)} = e^{{-1/{sym('tau', r'\tau', 2)}}}",
    substituted=rf"h_{{{probe_t}}} = {val(a, '.4f', 1)}\cdot{val(h[probe_t - 1], '.2f')} + {val(1 - a, '.4f', 1)}\cdot"
                rf"{val(T[probe_t], '.2f', 0)} = {val(h[probe_t], '.2f')}\ ^\circ\mathrm{{C}},\qquad "
                rf"{val(a, '.4f', 1)} = e^{{-1/{val(tau, '.1f', 2)}}}",
    result=rf"\text{{max error of the static model}} = {np.abs(v_static - v_true).max():.1f}\ \text{{mV}},\quad "
           rf"\text{{1 \% memory}} = \ln 0.01/\ln a = {np.log(0.01) / np.log(a):.0f}\ \text{{steps}}",
    title="Leaky integrator = linear RNN with recurrent weight a and input weight 1 - a")
param_legend([("x_t", "chuck temperature (input)", f"{T[probe_t]:.1f} C", 0),
              ("a", "recurrent weight (fraction of memory kept per step)", f"{a:.4f}", 1),
              (r"\tau", "die thermal time constant", f"{tau:.1f}", 2)])
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].plot(T, color=PARAM_COLORS[0], label="chuck x_t"); ax[0].plot(h, color=PARAM_COLORS[1], label="die h_t (RNN state)")
ax[0].axvline(probe_t, color=PARAM_COLORS[7], ls=":", lw=1)
ax[0].set_xlabel("sample"); ax[0].set_ylabel("deg C"); ax[0].legend(fontsize=8); ax[0].set_title("state follows input with lag")
ax[1].plot(T, v_true, color=PARAM_COLORS[2], lw=1, label="sensor (true, lagged)")
ax[1].plot(T, v_static, color=PARAM_COLORS[4], ls="--", label="static model v(x_t)")
ax[1].set_xlabel("chuck temperature (C)"); ax[1].set_ylabel("mV"); ax[1].legend(fontsize=8)
ax[1].set_title("hysteresis loop = what memory explains")
plt.tight_layout(); _chart1.pyplot(fig); plt.close(fig)
# ---------------------------------------------------------------- part B
st.header("B. Backprop through time: vanishing and exploding gradients")
_chart2, _ctl2, _notes2 = demo_block("34_rnn_lstm_gru_2")
with step_card("Choose the recurrent matrix scale and see how far back the gradient reaches", 2):
    b1, b2, b3 = st.columns(3)
    rho = b1.slider("spectral radius rho of U", 0.1, 2.5, 0.9, step=0.05,
                    help="Largest |eigenvalue| of the recurrent matrix. Below 1: memory fades geometrically; above "
                         "1: gradients can explode (use clipnorm).")
    units = b2.slider("hidden units u", 2, 64, 16, help="Size of the hidden state.")
    lag = b3.slider("lag k (steps back)", 1, 80, 30, help="How far back in time the gradient is measured.")
@st.cache_data(show_spinner=False)
def jac_norms(rho, units, T=80, seed=0):
    r = np.random.default_rng(seed)
    U0 = r.normal(size=(units, units))
    U0 *= rho / np.max(np.abs(np.linalg.eigvals(U0)))
    W0 = r.normal(0, 0.5, units)
    x = r.normal(size=T)
    hs = [np.zeros(units)]
    for t in range(T):
        hs.append(np.tanh(x[t] * W0 + hs[-1] @ U0))
    J, out = np.eye(units), []
    for t in range(T, 0, -1):
        J = (np.diag(1 - hs[t] ** 2) @ U0.T) @ J
        out.append(np.linalg.norm(J, 2))
    return np.array(out), float(np.linalg.norm(U0, 2))
norms, s_max = jac_norms(rho, units)
live_equation(
    symbolic=rf"\Big\|\frac{{\partial h_T}}{{\partial h_{{T-{sym('k', 'k', 2)}}}}}\Big\| = \Big\|\prod_{{t}}"
             rf"\operatorname{{diag}}(1-h_t^2)\,U^\top\Big\| \le \|U\|^{{{sym('k', 'k', 2)}}},\quad "
             rf"\rho(U) = {sym('rho', r'\rho', 0)}",
    substituted=rf"\Big\|\frac{{\partial h_T}}{{\partial h_{{T-{val(lag, '.0f', 2)}}}}}\Big\| = {val(norms[lag - 1], '.3g')}"
                rf"\ \le\ {val(s_max, '.3g')}^{{{val(lag, '.0f', 2)}}} = {val(s_max ** lag, '.3g')},\quad "
                rf"\rho = {val(rho, '.2f', 0)}",
    result=rf"{sym('rho', r'\rho', 0)}^{{k}} = {val(rho ** lag, '.3g', 0)}\ \text{{(the scalar linear RNN factor)}}",
    title="Product of Jacobians through time (tanh RNN, random U scaled to spectral radius rho)")
fig, ax = new_figure("Gradient memory", "lag k", "||dh_T / dh_(T-k)||", figsize=(9, 3.4))
ax.semilogy(np.arange(1, len(norms) + 1), norms, color=PARAM_COLORS[0], label=f"tanh RNN, rho = {rho:.2f}")
ax.semilogy(np.arange(1, len(norms) + 1), rho ** np.arange(1, len(norms) + 1), color=PARAM_COLORS[0], ls=":",
            label="rho^k")
ax.axvline(lag, color=PARAM_COLORS[2], ls="--", lw=1)
ax.legend(fontsize=8); _chart2.pyplot(fig); plt.close(fig)
if norms[lag - 1] < 1e-3:
    callout("warning", f"At lag {lag} the gradient is {norms[lag - 1]:.1e}: a plain RNN cannot learn a dependency "
                       "this far back. Use an LSTM / GRU.")
elif norms[:lag].max() > 1e3:
    callout("warning", "Gradient norms above 1000: exploding gradients. Train with clipnorm=1.0.")
else:
    callout("info", "The gradient still reaches this far back with a usable size.")
# ---------------------------------------------------------------- part C
st.header("C. One gated cell, step by step")
_chart3, _ctl3, _notes3 = demo_block("34_rnn_lstm_gru_3")
with step_card("A pulse enters at step 5; watch how long the cell keeps it", 3):
    cell = _ctl3.radio("cell", ["LSTM", "GRU"], horizontal=True,
                    help="LSTM: separate cell state and three gates. GRU: one state and two gates (about 3/4 of "
                         "the LSTM's parameters).")
    c1, c2, c3 = st.columns(3)
    keep_bias = c1.slider("forget bias (LSTM) / update bias (GRU)", -4.0, 6.0, 1.0, step=0.25,
                          help="Bias of the gate that keeps the old state. Keras starts the LSTM forget bias at 1 "
                               "(unit_forget_bias); large = long memory.")
    gate_w = c2.slider("gate sensitivity to the input", -4.0, 4.0, 0.0, step=0.25,
                       help="Weight of x_t into the keep gate. Non-zero makes the memory length depend on the input "
                            "(e.g. forget when a new pulse arrives).")
    amp = c3.slider("pulse amplitude", 0.1, 3.0, 1.0, step=0.1, help="Size of the input pulse at step 5.")
    probe = c3.slider("probe step", 0, 39, 10, help="Step shown in the live equation.")
x_seq = np.zeros(40)
x_seq[5] = amp
x_seq[25] = -amp
hs, cs, keep = [], [], []
hprev, cprev = 0.0, 0.0
for t in range(40):
    xt = x_seq[t]
    if cell == "LSTM":
        i_g = sig(4.0 * abs(xt) - 2.0)
        f_g = sig(keep_bias + gate_w * xt)
        g_g = np.tanh(2.0 * xt)
        o_g = sig(1.0)
        cprev = f_g * cprev + i_g * g_g
        hprev = o_g * np.tanh(cprev)
        keep.append(f_g); cs.append(cprev)
        if t == probe:
            parts = (i_g, f_g, g_g, o_g, cs[-2] if t > 0 else 0.0)
    else:
        z_g = sig(keep_bias + gate_w * xt - 4.0 * abs(xt))
        r_g = sig(1.0)
        h_til = np.tanh(2.0 * xt + r_g * 0.5 * hprev)
        hold = hprev
        hprev = z_g * hprev + (1 - z_g) * h_til
        keep.append(z_g); cs.append(hprev)
        if t == probe:
            parts = (z_g, r_g, h_til, hold)
    hs.append(hprev)
if cell == "LSTM":
    i_g, f_g, g_g, o_g, c_old = parts
    live_equation(
        symbolic=rf"c_t = {sym('f', 'f_t', 1)}\,c_{{t-1}} + {sym('i', 'i_t', 0)}\,{sym('g', 'g_t', 2)},\quad "
                 rf"h_t = {sym('o', 'o_t', 3)}\tanh(c_t),\quad {sym('f', 'f_t', 1)} = \sigma(b_f + w_f x_t)",
        substituted=rf"c_{{{probe}}} = {val(f_g, '.3f', 1)}\cdot{val(c_old, '.3f')} + {val(i_g, '.3f', 0)}\cdot"
                    rf"{val(g_g, '.3f', 2)} = {val(cs[probe], '.3f')},\quad h_{{{probe}}} = {val(o_g, '.3f', 3)}"
                    rf"\tanh({val(cs[probe], '.3f')}) = {val(hs[probe], '.3f')}",
        result=rf"\partial c_{{39}}/\partial c_{{6}}\ (\text{{cell path}}) = \prod f_t = {np.prod(keep[6:40]):.3g}",
        title="LSTM cell (one unit): the memory path is multiplied only by the forget gate")
else:
    z_g, r_g, h_til, hold = parts
    live_equation(
        symbolic=rf"h_t = {sym('z', 'z_t', 1)}\,h_{{t-1}} + (1-{sym('z', 'z_t', 1)})\,{sym('h', r'\tilde h_t', 2)},"
                 rf"\quad {sym('h', r'\tilde h_t', 2)} = \tanh(w x_t + {sym('r', 'r_t', 0)}\,u\,h_{{t-1}})",
        substituted=rf"h_{{{probe}}} = {val(z_g, '.3f', 1)}\cdot{val(hold, '.3f')} + {val(1 - z_g, '.3f', 1)}\cdot"
                    rf"{val(h_til, '.3f', 2)} = {val(hs[probe], '.3f')},\quad r = {val(r_g, '.3f', 0)}",
        result=rf"\text{{memory factor over steps 6..39}} = \prod z_t = {np.prod(keep[6:40]):.3g}",
        title="GRU cell (one unit): the update gate z blends old state and candidate")
fig, ax = plt.subplots(2, 1, figsize=(9, 4.4), sharex=True)
ax[0].stem(x_seq, linefmt="#555555", markerfmt=" ", basefmt=" ")
ax[0].plot(cs, color=PARAM_COLORS[2], label="cell c_t" if cell == "LSTM" else "state h_t")
ax[0].plot(hs, color=PARAM_COLORS[3], ls="--", label="output h_t")
ax[0].axvline(probe, color=PARAM_COLORS[7], ls=":", lw=1); ax[0].legend(fontsize=8); ax[0].set_ylabel("value")
ax[1].plot(keep, color=PARAM_COLORS[1], label="keep gate (f or z)"); ax[1].set_ylim(-0.05, 1.05)
ax[1].set_xlabel("step"); ax[1].set_ylabel("gate"); ax[1].legend(fontsize=8)
plt.tight_layout(); _chart3.pyplot(fig); plt.close(fig)
st.caption("Fixed, hand-set weights for one unit so each gate can be read directly. Pulses at steps 5 (+) and 25 (-).")
# ---------------------------------------------------------------- part D
st.header("D. Trained sequence models (GPU, precomputed by scripts/make_m34.py)")
if not ASSETS.exists():
    callout("warning", "Results not found. Run `python scripts/make_m34.py` in the ds_learning env to train the models "
                       "once and save modules/b5_deep_learning/m34_rnn_lstm_gru/assets/m34_results.json.")
else:
    res = json.loads(ASSETS.read_text(encoding="utf-8"))
    _chart4, _ctl4, _notes4 = demo_block("34_rnn_lstm_gru_4")
    task = _ctl4.selectbox("task", ["temperature ramp (sequence to sequence)", "tester drift (one-step forecast vs ARIMA)"],
                        help="Ramp: 100-sample chuck profile in, sensor mV out, 50 test sequences. Drift: 800 "
                             "touchdowns of an m28 vref series, last 200 are the test period.")
    if task.startswith("temperature"):
        rr = res["ramp"]
        k = _ctl4.slider("test sequence", 0, len(rr["T"]) - 1, 0, help="One of the first test sequences.")
        cols = st.columns(len(rr["rmse"]))
        for col, (name, v) in zip(cols, sorted(rr["rmse"].items(), key=lambda kv: kv[1])):
            col.metric(f"{name} RMSE", f"{v:.2f} mV")
        fig, ax = new_figure("Sensor reading on a test sequence", "sample", "mV", figsize=(10, 3.6))
        ax.plot(rr["V"][k], color="#555555", lw=1, label="measured")
        for i, (name, p) in enumerate(rr["pred"].items()):
            ax.plot(p[k], color=PARAM_COLORS[(i + 1) % 8], ls="--" if name.startswith("static") else "-", lw=1.2,
                    label=name)
        ax.legend(fontsize=8); st.pyplot(fig); plt.close(fig)
    else:
        dd = res["drift"]
        s = np.array(dd["series"])
        n_tr = dd["n_train"]
        cols = st.columns(len(dd["rmse"]))
        for col, (name, v) in zip(cols, dd["rmse"].items()):
            col.metric(f"{name}", f"{v:.3f} mV")
        zoom = _ctl4.slider("touchdowns shown after the split", 20, len(s) - n_tr, 100,
                         help="Zoom into the start of the test period.")
        fig, ax = new_figure("One-step forecasts in the test period", "touchdown", "vref (mV)", figsize=(10, 3.6))
        tt = np.arange(n_tr, n_tr + zoom)
        ax.plot(tt, s[n_tr:n_tr + zoom], color="#555555", lw=1, label="measured")
        for i, (name, p) in enumerate(dd["pred"].items()):
            ax.plot(tt, np.array(p)[:zoom], color=PARAM_COLORS[i % 8], lw=1.1, label=name)
        ax.legend(fontsize=8); _chart4.pyplot(fig); plt.close(fig)
        callout("info", "On a linear AR + trend + cycle series ARIMA is close to optimal (noise floor 0.5 mV); the "
                        "GRU at best ties it. Use ARIMA first and keep it as the baseline.")
    st.caption(f"Trained on {res['device']}.")
# ---------------------------------------------------------------- trace + applications
st.header("Applications")
with st.expander("Trace back: module -> data science -> electronics", expanded=True):
    render_trace("m34 RNN / LSTM / GRU", [
        {"concept": "Hidden state with a gated time constant",
         "formula": r"c_t = f_t c_{t-1} + i_t g_t",
         "ds_role": "Sequence modelling of dynamic systems",
         "ds_detail": "Learns how the past influences the present, with a memory length that can depend on the input.",
         "elec": "Temperature-ramp sensor characterisation",
         "elec_detail": "Data: chuck T and sensor readings per sample during ramps. Decision: correct or flag a "
                        "sensor whose response deviates from the learned dynamics. Pitfall: unscaled inputs saturate "
                        "the gates."},
        {"concept": "Recurrent one-step forecasting",
         "formula": r"\hat y_{t+1} = y_t + f_\theta(y_{t-w+1..t} - y_t)",
         "ds_role": "Time-series forecasting (vs ARIMA baseline)",
         "ds_detail": "Non-linear autoregression; worth it only when it beats the classical baseline.",
         "elec": "Tester / handler drift monitoring",
         "elec_detail": "Data: reference readings per touchdown. Decision: alarm or recalibrate when the reading "
                        "leaves the forecast band. Pitfall: shuffled time splits and level extrapolation."},
        {"concept": "BPTT and the Jacobian product",
         "formula": r"\|\partial h_T/\partial h_k\| \le \|U\|^{T-k}",
         "ds_role": "Choosing model memory and training stability",
         "ds_detail": "Explains why plain RNNs forget and when to clip gradients.",
         "elec": "History length for drift or burn-in sequences",
         "elec_detail": "Data: long logs. Decision: window length and LSTM vs plain RNN. Pitfall: expecting a "
                        "plain RNN to use events 100 steps back."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        "1. Export the time-ordered log (touchdown index, tester, site, reading; or sample, chuck T, sensor code).\n"
        "2. Fit the m28 ARIMA baseline first; record its one-step RMSE on a later time block.\n"
        "3. Build windows (or full sequences), scale with training statistics, predict changes if there is a trend.\n"
        "4. Train a GRU(16-32) with clipnorm, chronological split; keep it only if it beats ARIMA on the later block.")
    st.markdown("#### When NOT to use it")
    st.markdown(
        "- Short, linear series: ARIMA / Kalman (m28, m29) are as good, simpler and give intervals.\n"
        "- Very long contexts (thousands of steps): attention / Transformers (m35) or 1-D CNNs (m33) train faster.\n"
        "- Rows that are not time ordered: there is no sequence for the recurrence to use.")
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(
        "- **Speech and handwriting recognition**: the classic LSTM successes (Goodfellow p.426).\n"
        "- **Energy**: load forecasting from weather and calendar sequences.\n"
        "- **Predictive maintenance**: remaining useful life from machine sensor histories.\n"
        "- **Finance**: volatility and order-flow sequence models.")
st.subheader("Key takeaways")
st.markdown(
    r"- An RNN shares $W, U, b$ across time; BPTT sums the weight gradients over steps." "\n"
    r"- The Jacobian product $\prod \operatorname{diag}(1-h^2)U^\top$ shrinks or grows geometrically: vanishing / "
    "exploding gradients.\n"
    r"- LSTM: the cell path is multiplied only by the forget gate $f_t$; GRU: by the update gate $z_t$." "\n"
    "- Scale inputs, predict changes under a trend, split chronologically, clip gradients.\n"
    "- Always compare with naive and ARIMA forecasts; a GRU does not beat ARIMA on linear data.")
key_formula(r"i,f,o = \sigma(\cdot),\ g = \tanh(x_tW + h_{t-1}U + b),\quad c_t = f\odot c_{t-1} + i\odot g,\quad "
            r"h_t = o\odot\tanh(c_t)",
            caption="LSTM in Keras gate order (i, f, g, o); W: input kernel (d x 4u); U: recurrent kernel (u x 4u).")
st.markdown("**Go deeper:** `modules/b5_deep_learning/m34_rnn_lstm_gru/lesson.ipynb`")
module_nav("m34_rnn_lstm_gru")
