"""m35 Attention & Transformers: live scaled dot-product attention (sqrt(d), masks), positional encoding, multi-head parameter count, and attention maps of a transformer trained on test-step sequences (precomputed)."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.data_m35_m36 import STEP_NAMES  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import new_figure, use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import module_nav, page_header  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402
ASSETS = Path(__file__).resolve().parents[2] / "modules" / "b5_deep_learning" / "m35_attention_transformers" / "assets"
page_header("m35_attention_transformers", "m35 Attention & Transformers explorer")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "**Attention** lets every element of a sequence look at every other element and take a weighted average of "
        "what it finds. Each step offers a **key** (what I contain) and a **value** (what I hand over), and asks with "
        r"a **query** (what I am looking for). The weights are $\operatorname{softmax}(q_i^\top k_j/\sqrt{d_k})$: a "
        "soft dictionary lookup learned from data. A **transformer** stacks attention with a small per-step MLP, "
        "residual connections and layer normalisation.\n\n"
        r"**Why $\sqrt{d_k}$:** a dot product of $d_k$ unit-variance numbers has variance $d_k$; dividing by "
        r"$\sqrt{d_k}$ brings it back to 1, so the softmax does not become one-hot and its gradient does not vanish.\n\n"
        "**Analogy:** a technician reviewing a unit's datalog does not read the 16 steps in order with equal care; "
        "they jump to the trim step and the step right after it. Attention learns where to jump.\n\n"
        "**The data here.** Part A: random queries and keys you control. Part C: `test_step_sequences`, 16 final-test "
        "steps per unit with a flag on the trim step (its position varies); label = the post-trim re-measure is higher "
        "than the trim reading (overshoot). The transformer was trained once on the GPU by `scripts/make_m35.py`.")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        r"1. Part A: raise $d_k$ from 4 to 256 with **scale by sqrt(d)** unticked -> the attention rows become "
        "one-hot and the entropy drops toward 0 -> because the raw scores have an sd of $\\sqrt{d_k}$.\n"
        r"2. Tick **scale by sqrt(d)** -> the rows soften again at every $d_k$ -> the score variance is back to 1.\n"
        "3. Choose **causal** in the mask selector -> the upper triangle turns to zero -> each step only sees itself "
        "and the past (needed for on-line decisions while the test is still running).\n"
        "4. Move the **query step** slider -> the live equation shows that query's scores and weights; the bar chart "
        "is the same row of the heatmap.\n"
        "5. Part B: move the **offset k** -> the dot product of two encodings depends only on the offset, not on the "
        "position: that is how attention can learn 'look one step back'.\n"
        "6. Part C: pick a unit and a head -> the bright column is the trim step; switch the model to **without "
        "positional encoding** -> accuracy falls to about 0.75 because the model cannot tell which step comes next.")
use_style()
def softmax(S):
    E = np.exp(S - S.max(-1, keepdims=True))
    return E / E.sum(-1, keepdims=True)
# ---------------------------------------------------------------- part A
st.header("A. Scaled dot-product attention, live")
_chart1, _ctl1, _notes1 = demo_block("35_attention_transformers_1")
c1 = c2 = c3 = _ctl1
T = c1.slider("sequence length T", 3, 16, 8, help="Number of steps (tokens). Cost grows as T squared.")
log_d = c1.select_slider(r"head width $d_k$", options=[2, 4, 8, 16, 32, 64, 128, 256], value=16,
                         help="Width of each query/key vector. Typical heads use 16-64. The raw score sd grows "
                              "as sqrt(d_k).")
scaled = c2.checkbox("scale by sqrt(d)", value=True,
                     help="Divide the scores by sqrt(d_k) (the transformer default). Untick to see saturation.")
mask_kind = c2.selectbox("mask", ["none", "causal", "padding (last 2 steps are padding)"],
                         help="Causal: a step may only look at itself and earlier steps. Padding: padded steps "
                              "(added to make all sequences the same length) must never be attended.")
q_i = c3.slider("query step i", 0, T - 1, min(3, T - 1), help="The step whose weights are shown in the live equation.")
seed = c3.number_input("Seed", value=0, step=1, help="Seed of the random queries and keys.")
@st.cache_data(show_spinner=False)
def qkv(T_, d_, seed_):
    r = np.random.default_rng(int(seed_))
    return r.normal(size=(T_, d_)), r.normal(size=(T_, d_)), r.normal(size=(T_, 2))
Q, K, V = qkv(T, log_d, seed)
tau = np.sqrt(log_d) if scaled else 1.0
S = Q @ K.T / tau
M = np.ones((T, T), bool)
if mask_kind == "causal":
    M = np.tril(M)
elif mask_kind.startswith("padding"):
    M[:, max(1, T - 2):] = False
S_m = np.where(M, S, -1e9)
A = softmax(S_m)
row = A[q_i]
H = -(row[row > 0] * np.log(row[row > 0])).sum()
H_all = np.array([-(a[a > 0] * np.log(a[a > 0])).sum() for a in A])
show = [j for j in range(T) if M[q_i, j]][:3]
terms = r",\ ".join(rf"{val(S[q_i, j], '.2f', 0)}" for j in show)
live_equation(
    symbolic=(rf"{sym('a', r'\alpha_{ij}', 2)} = \frac{{\exp({sym('s', 's_{ij}', 0)})}}{{\sum_l \exp(s_{{il}})}},\qquad "
              rf"{sym('s', 's_{ij}', 0)} = \frac{{q_i^\top k_j}}{{{sym('tau', r'\tau', 1)}}},\qquad "
              rf"{sym('tau', r'\tau', 1)} = " + (r"\sqrt{d_k}" if scaled else "1")),
    substituted=(rf"\tau = {val(tau, '.2f', 1)},\qquad s_{{{q_i}j}} = ({terms}" + (r",\dots" if M[q_i].sum() > 3 else "")
                 + r")"),
    result=(rf"\max_j \alpha_{{{q_i}j}} = {row.max():.3f}\ \text{{(key {int(row.argmax())})}},\qquad "
            rf"H_{{{q_i}}} = {H:.3f}\ \text{{nats}}\ (\log T_{{\text{{allowed}}}} = {np.log(M[q_i].sum()):.3f})"),
    title=f"Weights of query step {q_i}: scores (blue), temperature (vermillion), weights (green bars)",
)
param_legend([
    (r"s_{ij}", "score of query i against key j (heatmap left)", f"sd = {S[M].std():.2f}", 0),
    (r"\tau", "temperature: sqrt(d_k) when scaled, 1 when not", f"{tau:.2f}", 1),
    (r"\alpha_{ij}", "attention weight (heatmap right, green bars)", f"max {row.max():.3f}", 2),
    ("H", "entropy of the row: 0 = all weight on one key, log T = uniform", f"{H:.3f}", 3),
])
if not scaled and log_d >= 64:
    st.warning(f"Unscaled scores with d_k = {log_d} have sd about {np.sqrt(log_d):.0f}: the softmax is almost one-hot "
               f"(mean max weight {A.max(1).mean():.2f}) and its gradient vanishes. Tick 'scale by sqrt(d)'.")
elif scaled:
    st.success(f"Scaled scores have sd {S[M].std():.2f} (about 1): the weights stay soft (mean entropy "
               f"{H_all.mean():.2f} nats), so the gradient can flow to the query and key weights.")
else:
    st.info("Unscaled, but d_k is still small: saturation becomes severe from about d_k = 64.")
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
im = axes[0].imshow(np.where(M, S, np.nan), cmap="RdBu_r", vmin=-3 * max(1, S[M].std()), vmax=3 * max(1, S[M].std()))
axes[0].set(title="scores s_ij (masked = blank)", xlabel="key j", ylabel="query i")
plt.colorbar(im, ax=axes[0])
im = axes[1].imshow(A, cmap="viridis", vmin=0, vmax=1)
axes[1].axhline(q_i, color=PARAM_COLORS[3], lw=2)
axes[1].set(title="attention weights (rows sum to 1)", xlabel="key j", ylabel="query i")
plt.colorbar(im, ax=axes[1])
axes[2].bar(range(T), row, color=PARAM_COLORS[2])
axes[2].axhline(1 / M[q_i].sum(), color="grey", ls=":", label="uniform")
axes[2].set(title=f"row of query {q_i}", xlabel="key j", ylabel="weight", ylim=(0, 1.05))
axes[2].legend(fontsize=8)
plt.tight_layout()
_chart1.pyplot(fig)
plt.close(fig)
_notes1.caption("How to read these charts: left, the score of every (query, key) pair, blank where the mask forbids it; "
           "middle, the softmax of each row (purple line = the chosen query); right, that row as bars against the "
           "uniform weight 1/T. Healthy: soft rows with a few bright keys. Saturated: one bright cell per row.")
@st.cache_data(show_spinner=False)
def sat_curve():
    r = np.random.default_rng(0)
    out = []
    for d in [2, 4, 8, 16, 32, 64, 128, 256]:
        s = (r.normal(size=(2000, 16, d)) * r.normal(size=(2000, 16, d))).sum(-1)
        out.append((d, s.std(), softmax(s).max(1).mean(), softmax(s / np.sqrt(d)).max(1).mean()))
    return np.array(out)
sc = sat_curve()
fig, ax = new_figure("Score sd and largest weight vs head width (16 keys)", "d_k", "", figsize=(8, 3.3))
ax.plot(sc[:, 0], sc[:, 2], "o-", color=PARAM_COLORS[1], label="mean max weight, unscaled")
ax.plot(sc[:, 0], sc[:, 3], "o-", color=PARAM_COLORS[0], label="mean max weight, scaled by sqrt(d)")
ax.axvline(log_d, color=PARAM_COLORS[6], ls="--", label=f"your d_k = {log_d}")
ax.set_xscale("log", base=2)
ax.legend(fontsize=8)
st.pyplot(fig)
plt.close(fig)
st.caption("How to read this chart: for random unit-variance queries and keys, the unscaled softmax gets more "
           "one-hot as the head widens (vermillion), the scaled one stays the same (blue). Raw score sd at your d_k: "
           f"{sc[sc[:, 0] == log_d, 1][0]:.1f} (theory sqrt(d_k) = {np.sqrt(log_d):.1f}).")
st.markdown("*In test terms: each row is one test step deciding which other steps' readings to pull in; the "
            "temperature decides whether it blends several steps or picks one.*")
# ---------------------------------------------------------------- part B
st.header("B. Positional encoding and multi-head size")
_chart2, _ctl2, _notes2 = demo_block("35_attention_transformers_2")
b1 = b2 = b3 = _ctl2
d_model = b1.select_slider(r"$d_{\text{model}}$", options=[8, 16, 32, 64, 128], value=32,
                           help="Width of every step's feature vector inside the transformer.")
heads = b1.select_slider("number of heads h", options=[1, 2, 4, 8], value=2,
                         help="Parallel lookups. Each head has width d_model / h.")
p0 = b2.slider("position p", 0, 60, 20, help="Reference position for the dot product.")
koff = b2.slider("offset k", 0, 30, 1, help="Distance to the second position p + k.")
Tpe = b3.slider("positions shown", 16, 96, 64, help="Length of the encoding heatmap.")
def pos_enc(T_, d_):
    p = np.arange(T_)[:, None]
    w = 10000.0 ** (-2 * np.arange(d_ // 2) / d_)
    PE = np.zeros((T_, d_))
    PE[:, 0::2], PE[:, 1::2] = np.sin(p * w), np.cos(p * w)
    return PE, w
PE, wfreq = pos_enc(max(Tpe, p0 + koff + 31), d_model)
dot_pk = float(PE[p0] @ PE[p0 + koff])
dot_0k = float(np.cos(koff * wfreq).sum())
kd = d_model // heads
n_par = 3 * (d_model * heads * kd + heads * kd) + heads * kd * d_model + d_model
live_equation(
    symbolic=(rf"PE_{{{sym('p', 'p', 0)}}}^\top PE_{{{sym('p', 'p', 0)}+{sym('k', 'k', 1)}}} = \sum_{{m}} \cos({sym('k', 'k', 1)}\,\omega_m),"
              rf"\qquad P_{{\text{{MHA}}}} = 4{sym('d', r'd_{\text{model}}', 2)}^2 + 4{sym('d', r'd_{\text{model}}', 2)}"),
    substituted=(rf"PE_{{{val(p0, '.0f', 0)}}}^\top PE_{{{val(p0 + koff, '.0f', 1)}}} = {dot_pk:.4f},\qquad "
                 rf"\sum_m \cos({val(koff, '.0f', 1)}\,\omega_m) = {dot_0k:.4f},\qquad 4({val(d_model, '.0f', 2)})^2 + 4({val(d_model, '.0f', 2)})"),
    result=rf"\text{{same value at every }} p;\qquad P_{{\text{{MHA}}}} = {n_par:,}\ \text{{parameters}}\ (h = {heads},\ d_k = {kd})".replace(",", r"{,}"),
    title="The encoding similarity depends only on the offset; the multi-head layer size does not depend on h",
)
param_legend([
    ("p", "position of the first step (dashed line, right chart)", f"{p0}", 0),
    ("k", "offset to the second step", f"{koff}", 1),
    (r"d_{\text{model}}", "feature width (channels in the heatmap)", f"{d_model}", 2),
])
fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
im = axes[0].imshow(PE[:Tpe].T, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
axes[0].set(title="sinusoidal positional encoding", xlabel="position", ylabel="channel")
plt.colorbar(im, ax=axes[0])
axes[1].plot(PE[:Tpe] @ PE[p0], color=PARAM_COLORS[0], label=f"PE_{p0} . PE_q")
axes[1].axvline(p0, color=PARAM_COLORS[0], ls="--")
if p0 + koff < Tpe:
    axes[1].scatter([p0 + koff], [dot_pk], s=80, color=PARAM_COLORS[1], zorder=5, label=f"q = p + k = {p0 + koff}")
axes[1].set(title="similarity of position p with every position q", xlabel="position q")
axes[1].legend(fontsize=8)
plt.tight_layout()
_chart2.pyplot(fig)
plt.close(fig)
_notes2.caption("How to read these charts: left, each column is the encoding added to one step (low channels turn "
           "fast, high channels slowly, like the hands of a clock); right, the dot product of position p with every "
           "position: a peak at p that falls off with distance, with the same shape wherever p is.")
# ---------------------------------------------------------------- part C
st.header("C. A transformer trained on test-step sequences: where does it look?")
@st.cache_resource(show_spinner=False)
def load_assets():
    f = ASSETS / "m35_attention.npz"
    if not f.exists():
        return None
    return dict(np.load(f))
data = load_assets()
if data is None:
    st.error("Assets missing: run `python scripts/make_m35.py` to train the model and save the attention maps.")
else:
    _chart3, _ctl3, _notes3 = demo_block("35_attention_transformers_3")
    d1 = d2 = d3 = _ctl3
    which = d1.radio("model", ["with positional encoding", "without positional encoding"],
                     help="Same architecture and data; the second one has no position signal.")
    tag = "pe" if which.startswith("with ") else "nope"
    unit = d2.slider("validation unit", 0, len(data["y"]) - 1, 0, help="One of 300 held-out units.")
    head = d3.radio("head", ["head 1", "head 2", "mean of heads"], help="Each head learns its own lookup.")
    att = data[f"att_{tag}"]
    Au = att[unit].mean(0) if head == "mean of heads" else att[unit, int(head[-1]) - 1]
    pos, yv, xv = int(data["pos"][unit]), int(data["y"][unit]), data["X"][unit]
    prob = float(data[f"prob_{tag}"][unit])
    rows_ = np.arange(len(data["y"]))
    w_trim = att[rows_, :, :, data["pos"]].mean(-1).mean(0)
    w_next = att[rows_, :, :, data["pos"] + 1].mean(-1).mean(0)
    acc = float(data[f"val_acc_{tag}"][-1])
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("validation accuracy", f"{acc:.3f}")
    m2.metric("P(overshoot) for this unit", f"{prob:.2f}", help=f"true label y = {yv}")
    m3.metric("mean weight on trim step (h1 / h2)", f"{w_trim[0]:.2f} / {w_trim[1]:.2f}", help="uniform = 1/16 = 0.06")
    m4.metric("mean weight on post-trim step", f"{w_next[0]:.2f} / {w_next[1]:.2f}")
    if (prob > 0.5) == bool(yv):
        st.success(f"Unit {unit}: predicted {'overshoot' if prob > 0.5 else 'no overshoot'} (P = {prob:.2f}), "
                   f"true label {yv}: correct.")
    else:
        st.warning(f"Unit {unit}: prediction P = {prob:.2f} disagrees with the true label {yv}. Units whose trim "
                   "and post-trim readings are nearly equal are the hard ones.")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    im = axes[0].imshow(Au, cmap="viridis", vmin=0, vmax=max(0.3, float(Au.max())))
    axes[0].axvline(pos, color="w", ls="--", lw=1.2, label="trim step")
    axes[0].axvline(pos + 1, color=PARAM_COLORS[4], ls=":", lw=1.5, label="post-trim step")
    axes[0].set(title=f"attention map, unit {unit}, {head}", xlabel="key step", ylabel="query step")
    axes[0].legend(fontsize=8, loc="lower left")
    plt.colorbar(im, ax=axes[0])
    axes[1].plot(xv[:, 0], "o-", color=PARAM_COLORS[0], label="reading")
    axes[1].scatter([pos], [xv[pos, 0]], s=160, facecolors="none", edgecolors=PARAM_COLORS[1], lw=2, label="trim step")
    axes[1].scatter([pos + 1], [xv[pos + 1, 0]], s=160, facecolors="none", edgecolors=PARAM_COLORS[4], lw=2,
                    label="post-trim re-measure")
    axes[1].set_xticks(range(16), STEP_NAMES, rotation=45)
    axes[1].set(title=f"unit {unit}: y = {yv} (post-trim {'>' if yv else '<='} trim)", ylabel="standardised reading")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    _chart3.pyplot(fig)
    plt.close(fig)
    _notes3.caption("How to read these charts: left, row = the step asking (query), column = the step looked at (key), "
               "colour = weight. A bright vertical stripe at the dashed line means every step pulls in the trim "
               "reading. Right, the unit's 16 readings; the two circled steps decide the label.")
    fig, ax = new_figure("Validation accuracy per epoch", "epoch", "accuracy", figsize=(8, 3.2))
    ax.plot(data["val_acc_pe"], color=PARAM_COLORS[0], label="with positional encoding")
    ax.plot(data["val_acc_nope"], color=PARAM_COLORS[1], label="without positional encoding")
    ax.axhline(0.5, color="grey", ls=":", label="chance")
    ax.legend(fontsize=8)
    st.pyplot(fig)
    plt.close(fig)
    st.caption("How to read this chart: both models find the flagged trim step by its content, but only the one "
               "with positional encoding can tell which step comes next, so only it learns the overshoot rule.")
    st.info("Attention maps suggest where the model looks; they do not prove why it decides. The lesson (Part 8.2) "
            "confirms it by intervention: shifting the trim reading moves the prediction far more than shifting "
            "an unrelated step.")
# ---------------------------------------------------------------- trace
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m35 Attention & Transformers", [
        {"concept": r"Scaled dot-product attention $\operatorname{softmax}(QK^\top/\sqrt{d_k})V$",
         "formula": r"O = \operatorname{softmax}(QK^\top/\sqrt{d_k})\,V",
         "ds_role": "Sequence modelling with long-range dependencies",
         "ds_detail": "Every element reads every other element directly, so the distance between related steps "
                      "does not matter (unlike RNNs, m34). The backbone of modern language, time-series and "
                      "tabular-sequence models.",
         "elec": "Classify units from their test-step sequence",
         "elec_detail": "Data: one row per unit, one token per test step (reading, step id, limits, flags), "
                        "standardised on training lots. Decision: predict a later bin or drift fail from the FT "
                        "flow. Pitfall: split by lot and unit, never by step."},
        {"concept": "Masking (padding, causal)",
         "formula": r"\tilde s_{ij} = -\infty \text{ where } M_{ij} = 0",
         "ds_role": "Variable-length data and on-line prediction",
         "ds_detail": "Padding masks let batches of different lengths share one tensor; causal masks guarantee a "
                      "prediction only uses the past, which prevents look-ahead leakage.",
         "elec": "Early-stop / on-line test decisions",
         "elec_detail": "Data: flows of different length (branching, retests). Decision: flag a unit while it is "
                        "still being tested, using only completed steps. Pitfall: without a causal mask offline "
                        "accuracy is fake."},
        {"concept": "Positional encoding",
         "formula": r"PE_{p,2m} = \sin(p\,\omega_m),\ PE_{p,2m+1} = \cos(p\,\omega_m)",
         "ds_role": "Injecting order into permutation-equivariant models",
         "ds_detail": "Attention alone treats the input as a set; positions (or time stamps) make order "
                      "available, so the model can learn relative rules like 'the step after'.",
         "elec": "Relative step and time effects",
         "elec_detail": "Data: step order, or tester time stamps for wafers in a lot. Decision: rules such as "
                        "'re-measure after trim', 'first wafers after a PM'. Pitfall: lengths beyond those seen in "
                        "training extrapolate badly."},
        {"concept": "Attention over waveform patches",
         "formula": r"\text{cost } O(T^2 d)",
         "ds_role": "Signal / time-series representation learning",
         "ds_detail": "Long signals are cut into patches that become tokens; attention then relates distant "
                      "parts of the waveform (settling vs ringing vs final value).",
         "elec": "Waveform segments from bench or ATE digitisers",
         "elec_detail": "Data: captured step responses or ADC records, cut into 16-64 patches. Decision: classify "
                        "settling or spur signatures. Pitfall: quadratic cost; a CNN (m33) is often enough for "
                        "local shapes."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        "1. From the STDF parquet, build one row per unit and one token per test step in execution order: the "
        "standardised result, the step's test number (as an embedding id) and pass/fail flags.\n"
        "2. Pad to the longest flow and build a padding mask; split train / validation by lot.\n"
        "3. Start with one block (d_model 32, 2 heads, FFN 64), sinusoidal or learned positions, global average "
        "pooling, and compare with gradient boosting on summary features (m17).\n"
        "4. Read the attention maps for hypotheses, then confirm by intervention (shift one step's reading).")
    st.markdown("#### When NOT to use it")
    st.markdown(
        "- Short flows with a few hundred units: gradient boosting on hand-picked features is simpler and usually "
        "better.\n"
        "- Purely local patterns in long waveforms: a CNN (m33) is cheaper than O(T^2) attention.\n"
        "- When you need a causal explanation: attention weights are not one (use interventions, SHAP m43).")
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(
        "- **Language models**: every modern LLM is a stack of causal transformer blocks.\n"
        "- **Time-series forecasting**: patch-based transformers for sensor and load forecasting.\n"
        "- **Vision**: vision transformers treat image patches as tokens (wafer-map images too).\n"
        "- **Biology**: protein-structure models attend between amino acids far apart in the chain.")
st.subheader("Key takeaways")
st.markdown(
    r"- Attention = soft lookup: $\operatorname{softmax}(QK^\top/\sqrt{d_k})V$; each row of weights sums to 1." "\n"
    r"- $\sqrt{d_k}$ keeps the score variance at 1, so the softmax does not saturate and gradients flow." "\n"
    "- Masks set forbidden scores to minus infinity (padding, causal / on-line).\n"
    "- Attention is order-blind; positional encoding adds order (offsets become rotations).\n"
    "- Our NumPy multi-head attention and transformer block match Keras on identical weights; attention maps "
    "are hypotheses, not explanations.")
st.markdown("**Key formula**")
st.latex(r"\operatorname{Attn}(Q,K,V) = \operatorname{softmax}\!\Big(\frac{QK^\top}{\sqrt{d_k}}\Big)V,\qquad "
         r"Y = \operatorname{LN}\big(H + \operatorname{FFN}(H)\big),\ H = \operatorname{LN}\big(X + \operatorname{MHA}(X)\big)")
st.markdown(
    r"- $Q, K, V$: queries, keys, values (learned linear maps of the step features); $d_k$: head width." "\n"
    r"- MHA: several attention heads concatenated and mixed by $W_O$; LN: layer normalisation; FFN: per-step MLP.")
st.markdown("**Go deeper:** `modules/b5_deep_learning/m35_attention_transformers/lesson.ipynb`")
module_nav("m35_attention_transformers")
