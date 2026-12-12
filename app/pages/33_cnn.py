"""m33 Convolutional networks: 1-D sliding dot product on a settling waveform, 2-D conv -> ReLU -> pool on a wafer
fail map, receptive field and parameter budget, and the trained wafer / waveform CNN results (precomputed assets)."""
import json
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from numpy.lib.stride_tricks import sliding_window_view
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dslearn.data_m33_m34 import WAFER_CLASSES, WAVE_CLASSES, wafer_pattern_maps, waveform_classes  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import new_figure, use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import callout, key_formula, module_nav, page_header, step_card  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402
ASSETS = ROOT / "modules" / "b5_deep_learning" / "m33_cnn" / "assets" / "m33_results.json"
page_header("m33_cnn", "m33 Convolutional networks (CNN) explorer")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "A **convolutional layer** slides one small set of weights, the **kernel**, along a waveform or over a wafer "
        r"map and takes a dot product at every position: $y_i = b + \sum_m w_m\,x_{is+m-p}$. The same few weights "
        "are reused everywhere (**parameter sharing**), each output looks only at a small window (**sparse "
        "connectivity**), and a shifted pattern gives a shifted response (**equivariance**). **Pooling** then keeps "
        "'is the feature present nearby', and stacking layers grows the **receptive field** until one unit sees the "
        "whole wafer. A CNN learns its kernels from labelled examples.\n\n"
        "**Analogy:** a probe card with one small stencil that you step across the wafer, writing down how well the "
        "stencil matches at each touchdown. Many stencils = many feature maps.\n\n"
        "**The data here.** A: `waveform_classes`: digitised DUT step responses (clean, glitch, ringing, slow), "
        "128 samples. B: `wafer_pattern_maps`: 26 x 26 fail maps with one signature (none, centre, edge, scratch, "
        "ring, random). D: CNNs trained once on the GPU by `scripts/make_m33.py` (results stored, not retrained).")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        "1. Part A, waveform **glitch**, kernel **second difference [-1, 2, -1]** -> the feature map is flat except "
        "a big spike at the glitch -> a 3-weight kernel is a glitch detector wherever the glitch is.\n"
        "2. Move the **probe output index** -> the shaded window and the live equation show the exact dot product "
        "for that output.\n"
        "3. Raise the **stride** to 3 -> the output length in the live formula drops to about a third; add "
        "**padding** -> the output grows by 2p/s.\n"
        "4. Part B, class **scratch**, kernel **line detector at 45 deg** and **horizontal** -> the response is "
        "strongest when the kernel orientation matches the scratch; pooling keeps the peak but shrinks the map.\n"
        "5. Part C, add layers and pooling -> the receptive field grows quickly; compare it with the 26-die map.\n"
        "6. Part D, pick the **shallow** model -> it confuses centre / edge / ring (receptive field 3); the **deep** "
        "model separates them with about 3 700 weights, while the MLP needs about 44 000.")
use_style()
@st.cache_data(show_spinner=False)
def waves():
    return waveform_classes(30, seed=0)
@st.cache_data(show_spinner=False)
def maps(seed):
    return wafer_pattern_maps(4, seed=seed)
def conv1d_np(x, w, s, p):
    xp = np.pad(x, p)
    win = sliding_window_view(xp, len(w))[::s]
    return win @ w, xp
def conv2d_np(img, k, s=1):
    kh, kw = k.shape
    win = sliding_window_view(img, (kh, kw))[::s, ::s]
    return np.einsum("ijuv,uv->ij", win, k)
def pool2d(a, q, mode):
    H, W = a.shape[0] // q * q, a.shape[1] // q * q
    b = a[:H, :W].reshape(H // q, q, W // q, q)
    return b.max(axis=(1, 3)) if mode == "max" else b.mean(axis=(1, 3))
# ---------------------------------------------------------------- part A
st.header("A. 1-D convolution: a sliding dot product on a waveform")
_chart1, _ctl1, _notes1 = demo_block("33_cnn_1")
with step_card("Pick a waveform and a kernel, then move stride, padding and the probe position", 1):
    c1, c2, c3 = st.columns(3)
    wclass = c1.selectbox("waveform class", WAVE_CLASSES, index=1,
                          help="Shape of the DUT step response. A CNN must recognise each shape wherever the step "
                               "or glitch occurs in the 128-sample record.")
    kname = c1.selectbox("kernel", ["second difference [-1, 2, -1]", "first difference [-1, 1]",
                                    "moving average (box)", "step detector [-1 ... -1, 1 ... 1]"],
                         help="Fixed hand-made kernels so you can see what a learned kernel can do. A CNN learns "
                              "kernels like these from data.")
    kw = c2.slider("box / step kernel width k", 2, 15, 5,
                   help="Only for the box and step kernels: number of taps. Wider = smoother but less local. "
                        "Learned 1-D kernels are typically 3-7 taps.")
    stride = c2.slider("stride s", 1, 4, 1, help="How far the kernel jumps between outputs. 1 keeps every "
                                                 "position; 2 halves the output length (cheap down-sampling).")
    pad = c3.slider("zero padding p (each end)", 0, 7, 0,
                    help="Zeros added at both ends so the kernel can sit over the first and last samples. "
                         "'same' padding for stride 1 is p = (k-1)/2.")
X1, y1 = waves()
x = X1[np.where(y1 == WAVE_CLASSES.index(wclass))[0][0]].astype(float)
if kname.startswith("second"):
    w = np.array([-1.0, 2.0, -1.0])
elif kname.startswith("first"):
    w = np.array([-1.0, 1.0])
elif kname.startswith("moving"):
    w = np.full(kw, 1.0 / kw)
else:
    h = max(kw // 2, 1)
    w = np.r_[-np.ones(h), np.ones(h)] / h
k = len(w)
fmap, xp = conv1d_np(x, w, stride, pad)
n_out = (len(x) + 2 * pad - k) // stride + 1
probe = c3.slider("probe output index i", 0, 200, 40,
                  help="Which output to explain in the live equation (clipped to the output length).")
i = min(probe, n_out - 1)
start = i * stride
terms = xp[start:start + k]
show = min(k, 3)
sub_terms = " + ".join(rf"{val(w[m], '.2f', 1)}\cdot{val(terms[m], '.3f', 0)}" for m in range(show))
if k > show:
    sub_terms += r" + \dots"
live_equation(
    symbolic=rf"y_{{{sym('i', 'i', 3)}}} = \sum_{{m=0}}^{{{sym('k', 'k', 2)}-1}} {sym('w', 'w_m', 1)}\,"
             rf"{sym('x', 'x', 0)}_{{{sym('i', 'i', 3)}{sym('s', 's', 4)} + m - {sym('p', 'p', 5)}}},\qquad "
             rf"n_{{out}} = \Big\lfloor\frac{{n + 2{sym('p', 'p', 5)} - {sym('k', 'k', 2)}}}{{{sym('s', 's', 4)}}}"
             rf"\Big\rfloor + 1",
    substituted=rf"y_{{{val(i, '.0f', 3)}}} = {sub_terms} = {val(fmap[i], '.3f')},\qquad "
                rf"n_{{out}} = \Big\lfloor\frac{{128 + 2\cdot{val(pad, '.0f', 5)} - {val(k, '.0f', 2)}}}"
                rf"{{{val(stride, '.0f', 4)}}}\Big\rfloor + 1 = {n_out}",
    result=rf"\text{{largest }}|y| = {np.abs(fmap).max():.3f}\ \text{{at output }} {int(np.argmax(np.abs(fmap)))}",
    title="Sliding dot product (cross-correlation) and the output-size formula")
param_legend([("w_m", f"kernel weights ({k} taps)", np.array2string(w, precision=2, max_line_width=60), 1),
              ("k", "kernel width", str(k), 2), ("s", "stride", str(stride), 4),
              ("p", "zero padding per end", str(pad), 5), ("i", "probe output index", str(i), 3)])
fig, ax = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True)
pos = np.arange(len(xp)) - pad
ax[0].plot(pos, xp, color=PARAM_COLORS[0], lw=1.3, label="input x (padded)")
ax[0].axvspan(start - pad - 0.5, start - pad + k - 0.5, color=PARAM_COLORS[1], alpha=0.25, label="window of y_i")
ax[0].set_ylabel("V"); ax[0].legend(loc="lower right", fontsize=8)
ax[0].set_title(f"{wclass} waveform and the kernel window for output {i}")
centres = np.arange(n_out) * stride - pad + (k - 1) / 2
ax[1].plot(centres, fmap, color=PARAM_COLORS[2], marker="." if stride > 1 else None, lw=1.2)
ax[1].scatter([centres[i]], [fmap[i]], color=PARAM_COLORS[3], zorder=3, s=40)
ax[1].set_ylabel("feature map y"); ax[1].set_xlabel("sample (window centre)")
plt.tight_layout(); _chart1.pyplot(fig); plt.close(fig)
st.caption("The probe point (purple) is the dot product of the shaded window with the kernel. Move the probe "
           "and watch the live equation change.")
# ---------------------------------------------------------------- part B
st.header("B. 2-D convolution, ReLU and pooling on a wafer fail map")
KERNELS = {
    "blob detector (3x3 average)": np.full((3, 3), 1 / 9),
    "horizontal line": np.array([[-1, -1, -1], [2, 2, 2], [-1, -1, -1]], float) / 3,
    "vertical line": np.array([[-1, 2, -1], [-1, 2, -1], [-1, 2, -1]], float) / 3,
    "line detector at 45 deg": np.array([[2, -1, -1], [-1, 2, -1], [-1, -1, 2]], float) / 3,
    "isolated-fail detector (Laplacian)": np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], float) / 8,
}
_chart2, _ctl2, _notes2 = demo_block("33_cnn_2")
with step_card("Pick a defect class and a kernel; set the bias (ReLU threshold) and the pooling", 2):
    b1, b2, b3 = st.columns(3)
    mclass = b1.selectbox("wafer signature", WAFER_CLASSES, index=3,
                          help="Defect pattern of the map: centre blob, edge annulus, scratch line, mid-radius "
                               "ring, high random fail rate, or background only.")
    kname2 = b1.selectbox("3x3 kernel", list(KERNELS), index=3,
                          help="Hand-made 3x3 kernels. A trained first layer learns similar blob / line detectors.")
    wseed = b2.slider("wafer seed", 0, 9, 0, help="Draws another wafer of the same class.")
    bias = b2.slider("bias b (negative = ReLU threshold)", -1.0, 0.5, -0.3, step=0.05,
                     help="Added to every conv output before ReLU. Negative bias suppresses weak matches, so only "
                          "strong pattern evidence survives.")
    q = b3.slider("pool size q", 1, 4, 2, help="q x q pooling with stride q. 1 = no pooling. 2 is the usual "
                                               "choice: halves the map and keeps the strongest response.")
    pmode = b3.radio("pooling", ["max", "average"], horizontal=True,
                     help="Max keeps 'did the feature fire anywhere in the block'; average keeps 'how much'.")
Xm, ym, mask = maps(wseed)
img = Xm[np.where(ym == WAFER_CLASSES.index(mclass))[0][0]].astype(float)
K = KERNELS[kname2]
Z = conv2d_np(img, K) + bias
A = np.maximum(Z, 0)
P = pool2d(A, q, "max" if pmode == "max" else "avg") if q > 1 else A
ci, cj = np.unravel_index(int(np.argmax(A)), A.shape)
patch = img[ci:ci + 3, cj:cj + 3]
live_equation(
    symbolic=rf"A_{{ij}} = \max\Big(0,\ {sym('b', 'b', 1)} + \sum_{{u,v}} {sym('K', 'K_{uv}', 0)}\,X_{{i+u,\,j+v}}\Big),"
             rf"\qquad P = \operatorname{{{pmode}}}_{{{sym('q', 'q', 2)}\times{sym('q', 'q', 2)}}}(A)",
    substituted=rf"A_{{{ci},{cj}}} = \max\big(0,\ {val(bias, '.2f', 1)} + {val(float((K * patch).sum()), '.3f', 0)}\big)"
                rf" = {A[ci, cj]:.3f},\qquad 26 \xrightarrow{{\text{{valid }}3\times3}} 24 "
                rf"\xrightarrow{{{val(q, '.0f', 2)}\times{val(q, '.0f', 2)}}} {P.shape[0]}",
    result=rf"\text{{global max of the pooled map}} = {P.max():.3f},\quad \text{{active units}} = "
           rf"{int((A > 0).sum())}/{A.size}",
    title="Conv -> ReLU -> pool at the strongest-responding position")
fig, axs = plt.subplots(1, 3, figsize=(11, 3.7))
axs[0].imshow(np.where(mask, img, np.nan), cmap="Reds", vmin=0, vmax=1)
axs[0].add_patch(plt.Rectangle((cj - 0.5, ci - 0.5), 3, 3, fill=False, ec=PARAM_COLORS[0], lw=2))
axs[0].set_title(f"fail map: {mclass}")
axs[1].imshow(A, cmap="viridis"); axs[1].set_title("feature map after ReLU (24 x 24)")
axs[2].imshow(P, cmap="viridis"); axs[2].set_title(f"after {pmode} pool {q}x{q} ({P.shape[0]} x {P.shape[1]})")
for a_ in axs:
    a_.set_xticks([]); a_.set_yticks([])
plt.tight_layout(); _chart2.pyplot(fig); plt.close(fig)
st.caption("Blue box: the 3x3 window with the strongest response. The same 9 weights produced every pixel of the "
           "feature map (parameter sharing).")
# ---------------------------------------------------------------- part C
st.header("C. Receptive field and parameter budget")
_chart3, _ctl3, _notes3 = demo_block("33_cnn_3")
with step_card("Stack layers and compare a conv layer with a dense layer", 3):
    d1, d2, d3 = st.columns(3)
    n_layers = d1.slider("conv layers L", 1, 6, 3, help="Number of conv layers, each followed by the pooling below.")
    kc = d1.slider("kernel size k", 1, 7, 3, help="Same kernel for every layer. 3 is the common choice.")
    qc = d2.slider("pool after each layer (1 = none)", 1, 3, 2, help="Pool size = stride of the pooling step.")
    cin = d2.slider("input channels C_in", 1, 64, 8, help="Feature maps coming in (1 for a raw fail map).")
    fout = d3.slider("filters F", 1, 64, 16, help="Feature maps going out = number of kernels.")
    hw = d3.slider("map size H = W", 8, 64, 26, help="Map size in dies. Only the dense layer depends on it.")
r, j, rs = 1, 1, [1]
for layer in range(n_layers):
    r, j = r + (kc - 1) * j, j
    rs.append(r)
    if qc > 1 and layer < n_layers - 1:
        r, j = r + (qc - 1) * j, j * qc
        rs.append(r)
p_conv = kc * kc * cin * fout + fout
p_dense = (hw * hw * cin) * (hw * hw * fout) + hw * hw * fout
live_equation(
    symbolic=rf"r_\ell = r_{{\ell-1}} + ({sym('k', 'k', 0)}-1)\,j_{{\ell-1}},\quad j_\ell = j_{{\ell-1}}s_\ell;\qquad "
             rf"\#W_{{conv}} = {sym('k', 'k', 0)}^2 {sym('C', 'C_{in}', 1)} {sym('F', 'F', 2)} + {sym('F', 'F', 2)}",
    substituted=rf"r_{{{n_layers}}} = {r},\qquad \#W_{{conv}} = {val(kc, '.0f', 0)}^2\cdot{val(cin, '.0f', 1)}\cdot"
                rf"{val(fout, '.0f', 2)} + {val(fout, '.0f', 2)} = {p_conv}",
    result=rf"\#W_{{dense}}\ (H = W = {hw}) = {val(p_dense, '.3g')}\ \Rightarrow\ \text{{dense / conv}} = "
           rf"{val(p_dense / p_conv, '.3g')}",
    title="Receptive field of the last layer and the parameter count")
fig, ax = new_figure("Receptive field growth (per axis)", "layer step (conv and pool)", "receptive field (dies)",
                     figsize=(8, 3.2))
ax.plot(rs, marker="o", color=PARAM_COLORS[0])
ax.axhline(26, color=PARAM_COLORS[7], ls="--", lw=1, label="26-die wafer diameter")
ax.legend(); _chart3.pyplot(fig); plt.close(fig)
if r < 10:
    callout("warning", f"Receptive field {r} dies: each unit sees only a small patch. Global pooling then just "
                       "counts local textures, which is why the shallow model confuses centre, edge and ring.")
else:
    callout("info", f"Receptive field {r} dies: units see a large part of the 26-die wafer.")
# ---------------------------------------------------------------- part D
st.header("D. Trained CNNs (GPU, precomputed by scripts/make_m33.py)")
if not ASSETS.exists():
    callout("warning", "Results not found. Run `python scripts/make_m33.py` in the ds_learning env to train the "
                       "models once and save modules/b5_deep_learning/m33_cnn/assets/m33_results.json.")
else:
    res = json.loads(ASSETS.read_text(encoding="utf-8"))
    names = list(res["models"])
    _chart4, _ctl4, _notes4 = demo_block("33_cnn_4")
    mname = _ctl4.selectbox("model", names, help="Deep / shallow 2-D CNN and an MLP on the wafer maps (150 test "
                                              "wafers), and a 1-D CNN on the settling waveforms (150 test records).")
    rec = res["models"][mname]
    labels = res["wafer_classes"] if rec["kind"] == "wafer" else res["wave_classes"]
    cm = np.array(rec["confusion"])
    recall = cm.diagonal() / np.maximum(cm.sum(1), 1)
    m1, m2, m3 = st.columns(3)
    m1.metric("test accuracy", f"{rec['accuracy']:.3f}")
    m2.metric("trainable weights", f"{rec['params']:,}")
    m3.metric("worst class recall", f"{recall.min():.2f} ({labels[int(recall.argmin())]})")
    e1, e2 = st.columns(2)
    fig, ax = plt.subplots(figsize=(5, 4.3))
    ax.imshow(cm, cmap="Blues")
    for (a_, b_), v in np.ndenumerate(cm):
        ax.text(b_, a_, v, ha="center", va="center", color="white" if v > cm.max() / 2 else "#1E293B", fontsize=9)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title("confusion matrix (test set)")
    plt.tight_layout(); e1.pyplot(fig); plt.close(fig)
    fig, ax = new_figure("learning curve", "epoch", "accuracy", figsize=(5, 4.3))
    ax.plot(rec["train_acc"], label="train", color=PARAM_COLORS[0])
    ax.plot(rec["val_acc"], label="validation", color=PARAM_COLORS[1])
    ax.legend(); e2.pyplot(fig); plt.close(fig)
    if "kernels" in rec:
        kern = np.array(rec["kernels"])
        if kern.ndim == 3:
            fig, axs = plt.subplots(1, len(kern), figsize=(11, 1.8))
            for a_, kk in zip(axs, kern):
                a_.imshow(kk, cmap="RdBu_r", vmin=-np.abs(kern).max(), vmax=np.abs(kern).max())
                a_.set_xticks([]); a_.set_yticks([])
            fig.suptitle("learned first-layer 3x3 kernels (red +, blue -)")
        else:
            fig, ax = new_figure("learned first-layer 1-D kernels (5 taps)", "tap", "weight", figsize=(8, 2.6))
            for kk in kern:
                ax.plot(kk, marker="o", lw=1)
        _chart4.pyplot(fig); plt.close(fig)
    st.caption(f"Trained on {res['device']}. Test sets are wafers / records never used for training or early stopping.")
# ---------------------------------------------------------------- trace + applications
st.header("Applications")
with st.expander("Trace back: module -> data science -> electronics", expanded=True):
    render_trace("m33 CNN", [
        {"concept": "Sliding dot product with shared weights",
         "formula": r"y_{ij} = b + \sum_{u,v,c} W_{uvc}\,X_{i+u,j+v,c}",
         "ds_role": "Pattern detection in grids (computer vision)",
         "ds_detail": "Learns local detectors once and applies them everywhere; few weights, translation equivariant.",
         "elec": "Wafer-map defect-pattern classification",
         "elec_detail": "Data: one 0/1 fail map per wafer and bin group. Decision: route the wafer to the right "
                        "fab investigation (centre = deposition/CMP, edge = bead/clamp, scratch = handling, ring = "
                        "thermal/etch radial, random = particles). Pitfall: random split across wafers of one lot."},
        {"concept": "1-D convolution and global max pooling",
         "formula": r"g_f = \max_i\, y_{i,f}",
         "ds_role": "Time-series shape classification",
         "ds_detail": "Asks 'did this shape occur anywhere in the record', independent of when.",
         "elec": "Digitised waveform screening",
         "elec_detail": "Data: captured step responses, power-up or ADC code records. Decision: flag glitch, "
                        "ringing or slow settling without one hand-tuned threshold per feature. Pitfall: records "
                        "with different sample rates; resample first."},
        {"concept": "Receptive field and pooling",
         "formula": r"r_\ell = r_{\ell-1} + (k_\ell - 1)j_{\ell-1}",
         "ds_role": "Multi-scale feature extraction",
         "ds_detail": "Depth and pooling let the network combine local evidence into global patterns.",
         "elec": "Distinguishing edge ring from centre blob or donut",
         "elec_detail": "Data: wafer maps. Decision: architecture depth vs pattern size. Pitfall: a too-shallow "
                        "model sees only local fail density and confuses radial classes."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        "1. From STDF (PRR x, y, soft bin) build one 0/1 fail map per wafer for the bin group of interest.\n"
        "2. Resample every product to one grid (nearest neighbour) and keep the wafer mask as a second channel.\n"
        "3. Label a few hundred wafers; train the 3-conv CNN with rotation / flip augmentation and a lot-wise split.\n"
        "4. Report per-class recall; review low-confidence wafers by hand and add them to the training set.")
    st.markdown("#### When NOT to use it")
    st.markdown(
        "- Very few labelled maps (tens): use hand-made features (radial fail profile, cluster size) with m15-m17.\n"
        "- The pattern is defined by absolute position (notch side): add coordinate channels or use a flatten head.\n"
        "- Tabular parametric data with no spatial / time order: convolution's prior is wrong; use m17 or m40.")
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(
        "- **Medical imaging**: tumour detection in CT / X-ray.\n"
        "- **Manufacturing vision**: PCB solder-joint and surface-scratch inspection.\n"
        "- **Audio / vibration**: 1-D CNNs on bearing vibration for predictive maintenance.\n"
        "- **ECG**: arrhythmia detection from 1-D heart signals.")
st.subheader("Key takeaways")
st.markdown(
    r"- A conv layer is a sliding dot product; output size $\lfloor (n + 2p - k)/s \rfloor + 1$." "\n"
    "- Parameter sharing: the weight count does not depend on the image size; that is the 'infinitely strong prior'.\n"
    "- Backprop: the kernel gradient sums input windows weighted by the output gradient over all positions.\n"
    "- Pooling and global pooling turn equivariance into invariance; depth grows the receptive field.\n"
    "- Judge a defect classifier by per-class recall, not by accuracy alone.")
key_formula(r"y_{n,i,j,f} = b_f + \sum_{u,v,c} W_{u,v,c,f}\,X_{n,is+u,js+v,c},\qquad "
            r"\frac{\partial L}{\partial W_{u,v,c,f}} = \sum_{n,i,j}\delta_{n,i,j,f}\,X_{n,is+u,js+v,c}",
            caption="W: kernel (kh x kw x C_in x F); b: bias; s: stride; delta: gradient of the loss with respect "
                    "to the conv output.")
st.markdown("**Go deeper:** `modules/b5_deep_learning/m33_cnn/lesson.ipynb`")
module_nav("m33_cnn")
