"""m06 page: Bernoulli entropy, cross-entropy and KL between two distributions you adjust."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.live_eq import PARAM_COLORS, color, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import new_figure, use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import module_nav, page_header  # noqa: E402
from dslearn.ui import demo_block, step_card  # noqa: E402

# Cheat-sheet diagrams for "The big picture", rendered by scripts/make_m06_bigpicture.py.
BP_ASSETS = Path(__file__).resolve().parents[2] / "modules" / "b0_foundations" / "m06_information_theory" / "assets"


def _bp_figure(key: str, name: str, width: int, caption: str) -> None:
    """One cheat-sheet diagram directly under the text it explains (left edge aligned with it), caption below.
    ``width`` is the PNG width / 1.5 so every diagram shows its text at the same size; it shrinks to fit narrow screens."""
    with st.container(key=f"dsl_chart_{key}"):
        st.image(str(BP_ASSETS / name), width=width)
    st.caption(caption)
page_header("m06_information_theory", "m06 information theory: how surprised is your model?")
st.markdown("Information theory sounds like something for telecom folks, but in ML it boils down to one thing: "
            "the **loss every classifier is trained on**. This page builds it up from a single idea, surprise, "
            "then lets you poke at it.")

with st.expander("The big picture", expanded=True):
    st.markdown(
        r"""
**At a glance**, the whole story in four steps:
1. **Surprise** = how unexpected an outcome is. Rare things (a fail on a good line) are big news.
2. **Entropy** = the average surprise, i.e. how mixed a bin is. Decision trees split to make bins less mixed.
3. **Log loss (cross-entropy)** = how surprised your *model* is by the truth. That's the classifier training loss.
4. **KL divergence** = the extra surprise you get from using the wrong model. Training shrinks it.
"""
    )
    with step_card("Surprise = how unexpected an outcome is.", 1):
        st.markdown(
            r"""
Your line runs at a 5 % fail rate. A die passes? Meh, you saw that coming. A die fails? Now you're paying attention.
Information theory puts a number on that feeling: surprise $= -\log_2(\text{probability})$, measured in **bits**.
A pass (95 %) is worth 0.07 bit. A fail (5 %) is worth 4.32 bits. Rare = surprising = informative.
"""
        )
        _bp_figure("bp1", "m06_bp1_surprise.png", 720,
                   "The less likely an outcome was, the more surprising it is when it happens. 5 % fail line: pass 0.07 bit, fail 4.32 bits.")
    with step_card("Entropy = average surprise = how mixed a bin is.", 2):
        st.markdown(
            r"""
Average the surprise over all the dies in a bin and you get the **entropy** $H$. A bin where every die passes?
No surprises ever: 0 bit. Half pass, half fail? A coin flip every time: 1 bit, the max for pass/fail.
In ML, entropy is how **decision trees** pick their splits (page 15): split the data so the bins get *less*
mixed. It's also the floor: no model can be less surprised than the data really is random.
"""
        )
        _bp_figure("bp2", "m06_bp2_entropy.png", 840,
                   "Entropy of a pass/fail bin against its fail rate. Pure bin 0 bit, 5 % fail 0.29 bit, 50/50 mix 1 bit.")
    with step_card("Log loss = how surprised your model is by the truth.", 3):
        st.markdown(
            r"""
This is the big one. A classifier looks at a die's features and says "pass 0.97, fail 0.03". Then you test it
and see what really happened. The loss for that die is $-\ln(\text{probability the model gave to the truth})$.
Average that over all the dies and you've got **log loss**, also called **cross-entropy**. It's what
logistic regression and neural-net classifiers are trained to make small.

The magic: right and sure costs almost nothing (0.97 gives 0.03), but **confidently wrong costs a fortune**
(0.02 gives 3.91). One die like that dominates the whole average, so the model really learns to avoid it.
(Small unit note: this uses the natural log, so it's in **nats** instead of bits. Same idea, different
unit, like mV vs V: 1 nat = 1.44 bits.)
"""
        )
        _bp_figure("bp3", "m06_bp3_logloss.png", 960,
                   "Four dies. Each loss is -ln(probability the model gave to what really happened). Average 1.17 nats, mostly die D.")
    with step_card("KL divergence = the extra surprise from using the wrong model.", 4):
        st.markdown(
            r"""
Even a perfect model still feels the entropy: some randomness just can't be predicted. Anything on top of that
is the model's fault. That extra is the **KL divergence**: cross-entropy = entropy + KL.
Since the entropy is fixed by the data, **training = making KL small** = making the model's probabilities
match reality. With the bin mix from part 2: 0.62 bit is unavoidable, the model pays 0.80, so 0.18 bit is its fault.
"""
        )
        _bp_figure("bp4", "m06_bp4_kl.png", 840,
                   "Truth vs model for four soft bins (part 2 defaults). KL = 0.80 - 0.62 = 0.18 bit of extra surprise.")
    st.markdown(
        r"""
A few names you'll see on the page, no stress:
- **Bits vs nats**: $\log_2$ gives bits, natural log $\ln$ gives nats. Parts 1 and 2 use bits, part 3 uses nats.
- **$p$ and $q$**: $p$ = what really happens (the truth), $q$ = what the model predicts.
- **Logit** $z$: the raw score a classifier computes before it becomes a probability (part 3).
- **Sigmoid** $\sigma(z)$: the S-curve that squashes that score into a probability between 0 and 1.
- **Perplexity**: $2^{\text{cross-entropy}}$, "how many equally likely options the model is torn between". Used to score language models.
"""
    )
with st.expander("What is this?", expanded=False):
    st.markdown(
        r"""
Short version: part 1 lets you set a fail rate and see the entropy and surprise of pass/fail. Part 2 lets you
build a true bin mix $p$ and a model's guess $q$, and watch cross-entropy and KL respond. Part 3 zooms in on one
die and shows why log loss trains a classifier better than squared error.

**From ML to the bench (same words).** Your bin-sort report is a probability distribution over bins. A forecast
of the bin mix from reference lots is a *model* $q$. A new lot's actual mix is $p$. KL measures how much extra
surprise the forecast suffers, which is the same quantity a classifier shrinks in training. That's why it works
as an excursion alarm: if every die is bin 1 the report carries no news (entropy 0), and when a lot drifts away
from the forecast, KL jumps.
"""
    )
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m06 Information theory", [
        {
            "concept": "KL divergence $\\mathrm{KL}(p\\,\\|\\,q)$ (Section 2)",
            "formula": r"\mathrm{KL}(p\,\|\,q) = \sum_i p_i \log_2 \frac{p_i}{q_i}",
            "ds_role": "Distribution drift / anomaly detection",
            "ds_detail": "One number for how far a new distribution is from a baseline; reused for drift monitoring and for "
                         "the KL term in variational models (VAEs, Bayesian methods in later blocks).",
            "elec": "Bin-mix excursion alarm",
            "elec_detail": "Data: one row per lot/wafer, counts per soft bin -> $p$; baseline $q$ from reference lots. Decision: "
                           "alarm when KL exceeds a limit set on historical lots; per-bin terms $p_i\\log_2(p_i/q_i)$ show "
                           "which bin drove it. Pitfall: $q_i = 0$ makes KL infinite; add a pseudo-count.",
        },
        {
            "concept": "Asymmetry of KL: $\\mathrm{KL}(p_A\\,\\|\\,p_B) \\neq \\mathrm{KL}(p_B\\,\\|\\,p_A)$ (Section 2)",
            "formula": r"\mathrm{KL}(p_A\,\|\,p_B)",
            "ds_role": "Distribution drift / anomaly detection",
            "ds_detail": "Same role between two groups: compare the shape of two histograms, not just their means; "
                         "the reference distribution must go second.",
            "elec": "Tester / site / handler correlation",
            "elec_detail": "Data: histogram of one parametric (e.g. vref) per tester or site, same bin edges. Decision: flag a "
                           "site whose distribution shape is off. Pitfall: KL is not symmetric; fix the direction "
                           "(reference first). Also usable as a one-number ADC code-density screen (ideal $q$ must match "
                           "the stimulus: bathtub for a sine).",
        },
        {
            "concept": "Cross-entropy $H(p,q)$ and BCE (Section 3)",
            "formula": r"H(p,q) = -\sum_i p_i \log_2 q_i = H(p) + \mathrm{KL}(p\,\|\,q)",
            "ds_role": "Classification loss and probability scoring",
            "ds_detail": "Log loss is the training loss of logistic regression (m09), neural-network classifiers (Block 5) "
                           "and the honest score of any probability model.",
            "elec": "Score a WS → FT fail predictor",
            "elec_detail": "Data: one row per die, model $\\hat p$ vs real FT outcome. Decision: keep the model only if its "
                           "cross-entropy is clearly below $H(p)$ of the raw fail rate. Pitfall: at a 1 % fail rate $H(p)$ "
                           "is only about 0.08 bit; report the ratio, not the raw number.",
        },
        {
            "concept": "Entropy $H$ and mutual information",
            "formula": r"I(X;Y) = H(Y) - H(Y\mid X)",
            "ds_role": "Feature screening (information gain)",
            "ds_detail": "Bits a feature removes about the target; the same entropy drop is the split criterion of decision "
                           "trees (m15) and random forests (m16).",
            "elec": "Rank WS tests by information about FT",
            "elec_detail": "Data: binned WS parameter $X$ vs FT pass/fail $Y$, one row per die. Decision: shortlist tests to "
                           "model; catches U-shaped relations correlation misses. Pitfall: biased upwards with few fails; "
                           "use quantile bins, training lots only, and a shuffled-label baseline.",
        },
        {
            "concept": "Binary entropy $H(p)$ (Section 1)",
            "formula": r"H(p) = -p\log_2 p - (1-p)\log_2(1-p)",
            "ds_role": "Uncertainty of the target (entropy baseline)",
            "ds_detail": "Entropy of the label sets the baseline any model must beat (m09 log loss, m15 tree splits); a "
                         "near-constant outcome carries near-zero information per sample.",
            "elec": "Test-time reduction / adaptive test",
            "elec_detail": "Data: fail rate per test step. Decision: a test with $H(p) \\approx 0$ is a candidate for sample "
                           "testing. Pitfall: low information is not low importance; safety-critical or ADI0941-required "
                           "tests must stay.",
        },
    ])
    st.markdown(r"""
#### Try it on your own data
1. From your STDF → parquet table (one row per die), take the lot ID and the soft-bin (SBIN) column; count dies per bin per lot.
2. Build the baseline $q$ from a set of known-good reference lots; add a pseudo-count (e.g. 0.5) to every bin of every lot before normalising.
3. Compute $H(p)$ and $\mathrm{KL}(p\,\|\,q)$ for every other lot; plot KL per lot in time order, like a control chart.
4. For the lots with the largest KL, look at the per-bin terms $p_i\log_2\tfrac{p_i}{q_i}$ to see which failure mode moved.
#### When NOT to use it
- To detect a shift in the mean or spread of one continuous parametric: an SPC chart, Cpk or a t-test / KS test is more direct and easier to explain (m04 Statistics: likelihood & estimation).
- To rank many tests that act together (interactions): use model-based importance (m16 Random forest, m43 Explainability (SHAP)).
- With very small counts (a few fails per lot): use an exact test (Fisher / chi-square) rather than KL on noisy histograms.
""")
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(r"""
- Classification loss: cross-entropy is the training loss of almost every classifier and language model.
- Information / coding: channel capacity and source coding (compression) are entropy limits; the same maths sets the bits needed to store your datalogs.
- Drift detection: KL or Jensen-Shannon divergence detects drift between this week's and last month's web or sensor data.
""")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        r"""
1. **Part 1: set $P(\text{fail}) = 0.5$.** The black dot sits at the top of the curve, $H = 1$ bit: a coin flip, the most
   uncertain pass/fail there is. Now slide it to $0.01$: $H$ drops to about $0.08$ bit, because you can nearly always
   guess "pass". **→ in ML this means** on a 1 % fail line, a dumb model that always says "pass" is 99 % accurate.
   So don't judge a model by accuracy; judge its log loss against this entropy baseline.
2. **Part 1: keep $p = 0.01$ and read "Surprise of a fail".** About 6.6 bits, against 0.014 bit for a pass.
   **→ in ML this means** the rare fails carry nearly all the information, and they dominate the loss when the
   model misses them.
3. **Part 2: set the q sliders equal to the p sliders** (9, 0.5, 0.3, 0.2). Both KLs drop to 0 and $H(p,q) = H(p)$.
   **→ in ML this means** a perfect model hits the entropy floor. Its loss can't go any lower.
4. **Part 2: set "q: short" to 0** while "p: short" is above 0. $\mathrm{KL}(p\,\|\,q)$ goes to $\infty$: the model swears shorts
   can't happen, and then one does. ($\mathrm{KL}(q\,\|\,p)$ stays finite, by the way: KL isn't symmetric.)
   **→ in ML this means** predicting exactly 0 for something that happens gives infinite log loss. That's why
   software clips predictions away from 0 and 1.
5. **Part 3: $y = 1$, slide $\hat p$ from 0.5 down to 0.001.** The cross-entropy push heads to $-1$, the squared-error
   push fades to 0. **→ in ML this means** with log loss, a confidently wrong classifier still gets a strong
   correction during training. With squared error it barely learns.
""")


def entropy(p):
    p = np.asarray(p, float); p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def cross_entropy(p, q):
    p = np.asarray(p, float); q = np.asarray(q, float); m = p > 0
    return float(-(p[m] * np.log2(np.maximum(q[m], 1e-300))).sum())


def plogp(a):
    """-a log2 a with the convention 0 log 0 = 0."""
    return float(-a * np.log2(a)) if a > 0 else 0.0


def surprise(a):
    return float(-np.log2(a)) if a > 0 else float("inf")


st.header("1 Entropy of a pass/fail outcome")
_chart1, _ctl1, _notes1 = demo_block("06_information_theory_1")
p_fail = _ctl1.slider(r"$p = P(\text{fail})$", 0.0, 1.0, 0.05, step=0.005,
                   help=r"Probability $p$ that one die fails. Entropy is highest at $p = 0.5$ (most uncertain) and falls to 0 "
                        r"at $p = 0$ or $p = 1$ (outcome known in advance). Lower $p$ = each fail is more surprising.")
t_fail, t_pass = plogp(p_fail), plogp(1 - p_fail)
h = entropy([p_fail, 1 - p_fail])
s_fail, s_pass = surprise(p_fail), surprise(1 - p_fail)
P1 = sym("p", "p", 0)
Q1 = sym("1mp", "(1-p)", 1)
live_equation(
    symbolic=rf"H(p) = -{P1}\log_2 {P1} - {Q1}\log_2 {Q1}",
    substituted=rf"H({val(p_fail, '.3f', 0)}) = -{val(p_fail, '.3f', 0)}\log_2 {val(p_fail, '.3f', 0)}"
                rf" - {val(1 - p_fail, '.3f', 1)}\log_2 {val(1 - p_fail, '.3f', 1)}",
    result=rf"H = {val(t_fail, '.4f', 0)} + {val(t_pass, '.4f', 1)} = {h:.4f}\ \text{{bit}}"
           + (r"\quad (0\log_2 0 := 0)" if p_fail in (0.0, 1.0) else ""),
    title="Live equation: entropy of pass/fail (the black curve and dots below)",
)
live_equation(
    symbolic=rf"I(\text{{fail}}) = -\log_2 {P1}, \qquad I(\text{{pass}}) = -\log_2 {Q1}",
    substituted=rf"I(\text{{fail}}) = -\log_2 {val(p_fail, '.3f', 0)}, \qquad I(\text{{pass}}) = -\log_2 {val(1 - p_fail, '.3f', 1)}",
    result=rf"I(\text{{fail}}) = {val(s_fail, '.3f', 0)}\ \text{{bit}}, \qquad I(\text{{pass}}) = {val(s_pass, '.4f', 1)}\ \text{{bit}}",
    title="Live equation: surprise of each outcome",
)
param_legend([
    ("p", "probability of a fail (the slider)", f"{p_fail:.3f}", 0),
    ("1-p", "probability of a pass", f"{1 - p_fail:.3f}", 1),
])
st.caption(r"Move the $p$ slider and watch the blue $p$ terms change in the equation and the blue dot and line move along the curve; "
           r"the orange $(1-p)$ term follows the orange dashed curve.")
st.markdown(r"*In test terms:* the x-axis is the fail rate $p$ of one test step (e.g. a lot's FT fail rate) and the curve "
            r"is how many bits one die's pass/fail result tells you on average; a line running at 99 % yield sits far left, where "
            r"each result carries almost no news.")
pp = np.linspace(1e-6, 1 - 1e-6, 400)
fig, ax = new_figure(r"Bernoulli entropy $H(p) = -p\log_2 p - (1-p)\log_2(1-p)$", r"$p = P(\mathrm{fail})$", r"$H$ (bits)")
ax.plot(pp, -pp * np.log2(pp) - (1 - pp) * np.log2(1 - pp), color="k", label=r"$H(p)$")
ax.plot(pp, -pp * np.log2(pp), "--", color=color(0), lw=1.2, label=r"$-p\log_2 p$")
ax.plot(pp, -(1 - pp) * np.log2(1 - pp), "--", color=color(1), lw=1.2, label=r"$-(1-p)\log_2(1-p)$")
ax.axvline(p_fail, color=color(0), lw=1, alpha=0.6)
ax.plot(p_fail, t_fail, "o", color=color(0), ms=6)
ax.plot(p_fail, t_pass, "o", color=color(1), ms=6)
ax.plot(p_fail, h, "o", color="k", ms=9)
ax.annotate(rf"$H = {h:.3f}$", (p_fail, h), xytext=(8, 8), textcoords="offset points")
s_txt = r"\infty" if not np.isfinite(s_fail) else f"{s_fail:.2f}"
ax.text(0.98, 0.04, rf"$p = {p_fail:.3f}$,  $-\log_2 p = {s_txt}$ bit", transform=ax.transAxes, ha="right",
        color=color(0))
ax.set_ylim(0, 1.12)
ax.legend(fontsize=8, loc="upper right")
_chart1.pyplot(fig)
plt.close(fig)
_notes1.caption(r"How to read this chart: x = probability of a fail $p$, y = entropy in bits (average surprise per die). The "
           r"black curve is $H(p)$ for every possible $p$; the dashed curves are its two terms; the dots are your setting. "
           r"The peak (1 bit at $p = 0.5$) is maximum uncertainty; the ends (0 bit) mean the result is known before testing.")
c1, c2, c3 = st.columns(3)
c1.metric(r"Entropy $H$", f"{h:.4f} bit", help="Average surprise per die, between 0 and 1 bit for pass/fail.")
c2.metric(r"Surprise of a fail $-\log_2 p$", f"{s_fail:.2f} bit" if p_fail > 0 else "inf",
          help=r"$-\log_2 P(\text{fail})$: how much you learn when a fail occurs. Big when fails are rare.")
c3.metric(r"Surprise of a pass $-\log_2(1-p)$", f"{s_pass:.4f} bit" if p_fail < 1 else "inf",
          help=r"$-\log_2 P(\text{pass})$: small when passes are common.")
if h < 0.2:
    st.info(f"$H = {h:.3f}$ bit: the outcome is very predictable. A model that always says 'pass' would be right "
            f"{100 * max(p_fail, 1 - p_fail):.1f} % of the time, so accuracy alone is a poor score here.")
elif h > 0.9:
    st.info(f"$H = {h:.3f}$ bit: close to a coin flip, the most uncertain case. Each test result carries almost one full bit.")
else:
    st.info(f"$H = {h:.3f}$ bit: moderately uncertain. A fail is {(-np.log2(p_fail)) / max(-np.log2(1 - p_fail), 1e-12):.1f}x "
            "as surprising as a pass.")

st.header("2 Cross-entropy and KL between a truth p and a model q")
st.write(r"Here $p$ is what really happens across four soft bins (good, open, short, leakage) and $q$ is what your "
         r"model predicts. Think of $q$ as the model's predicted class probabilities. The sliders are rough weights $w_i$; "
         r"the page divides each set by its total so it sums to 1: $p_i = w_i / \sum_j w_j$. Only the ratios matter.")
labels = ["good", "open", "short", "leakage"]
_chart2, _ctl2, _notes2 = demo_block("06_information_theory_2")
cp = cq = _ctl2
wp = [cp.slider(f"p: {lab}", 0.0, 10.0, v, step=0.1, key=f"p{lab}",
                help=f"Relative weight of '{lab}' in the TRUE distribution $p$ (what really happens). Weights are "
                     "divided by their sum, so only ratios matter. Raising it makes this bin more common in reality.")
      for lab, v in zip(labels, [9.0, 0.5, 0.3, 0.2])]
wq = [cq.slider(f"q: {lab}", 0.0, 10.0, v, step=0.1, key=f"q{lab}",
                help=f"Relative weight of '{lab}' in the MODEL distribution $q$ (what the model predicts). Making it "
                     r"differ from $p$ raises KL. Setting it to 0 while $p$ is above 0 makes $\mathrm{KL}(p\,\|\,q)$ infinite.")
      for lab, v in zip(labels, [7.0, 1.0, 1.0, 1.0])]
if sum(wp) == 0 or sum(wq) == 0:
    st.error("At least one weight in each distribution must be above 0.")
    st.stop()
p = np.array(wp) / sum(wp)
q = np.array(wq) / sum(wq)
H_p, H_pq, H_qp = entropy(p), cross_entropy(p, q), cross_entropy(q, p)
kl_pq, kl_qp = H_pq - H_p, H_qp - entropy(q)
with np.errstate(divide="ignore", invalid="ignore"):
    kl_terms = np.where(p > 0, p * np.log2(p / q), 0.0)  # inf where q_i = 0 < p_i
kl_sum = float(np.sum(kl_terms))

Pi, Qi = sym("p", "p_i", 0), sym("q", "q_i", 1)
live_equation(
    symbolic=rf"\mathrm{{KL}}(p\,\|\,q) = \sum_i {Pi}\log_2\frac{{{Pi}}}{{{Qi}}}",
    substituted=r"\mathrm{KL}(p\,\|\,q) = " + " + ".join(
        rf"{val(a, '.3f', 0)}\log_2\frac{{{val(a, '.3f', 0)}}}{{{val(b, '.3f', 1)}}}" for a, b in zip(p, q)),
    result="= " + " + ".join(val(t, ".4f", 2) for t in kl_terms) + rf" = {val(kl_sum, '.4f')}\ \text{{bit}}",
    title="Live equation: KL divergence, one term per bin (green numbers above the bars)",
)
live_equation(
    symbolic=r"H(p,q) = -\sum_i p_i\log_2 q_i = H(p) + \mathrm{KL}(p\,\|\,q), \qquad H(p) = -\sum_i p_i \log_2 p_i",
    substituted=rf"H(p,q) = {val(H_p, '.4f')} + {val(kl_sum, '.4f', 2)}",
    result=rf"H(p,q) = {val(H_p + kl_sum, '.4f')}\ \text{{bit}}, \qquad 2^{{H(p,q)}} = {val(float(np.exp2(H_p + kl_sum)), '.4g')}",
    title="Live equation: cross-entropy = entropy + KL",
)
param_legend([
    ("p_i", "true probability of bin $i$ (blue bars)", ", ".join(f"{a:.3f}" for a in p), 0),
    ("q_i", "model probability of bin $i$ (orange bars)", ", ".join(f"{b:.3f}" for b in q), 1),
    (r"p_i\log_2\tfrac{p_i}{q_i}", "KL contribution of bin $i$ (green labels)",
     ", ".join(r"\infty" if not np.isfinite(t) else f"{t:.3f}" for t in kl_terms), 2),
])
st.caption(r"Move a $q$ slider and watch the orange $q_i$ change in the equation and its orange bar change height, "
           r"and the green per-bin KL term above that bar grow or shrink.")
use_style()
fig2, ax2 = plt.subplots(figsize=(7, 3.8))
xb = np.arange(4)
ax2.bar(xb - 0.2, p, 0.4, color=color(0), label=r"$p_i$ (truth)")
ax2.bar(xb + 0.2, q, 0.4, color=color(1), label=r"$q_i$ (model)")
for i in range(4):
    txt = r"$\infty$" if not np.isfinite(kl_terms[i]) else f"${kl_terms[i]:+.3f}$"
    ax2.annotate(txt, (xb[i], max(p[i], q[i]) + 0.02), ha="center", color=color(2), fontsize=9)
ax2.set_ylim(0, min(1.0, max(p.max(), q.max())) + 0.15)
ax2.set_xticks(xb, labels); ax2.set_ylabel(r"probability $p_i,\ q_i$")
ax2.set_title(r"green: per-bin term $p_i\log_2(p_i/q_i)$ of $\mathrm{KL}(p\Vert q)$", fontsize=10)
ax2.legend(loc="upper right")
_chart2.pyplot(fig2)
plt.close(fig2)
_notes2.caption(r"How to read this chart: one pair of bars per bin. Blue = true probability $p_i$, orange = model probability $q_i$. "
           r"The green number is that bin's share of $\mathrm{KL}(p\,\|\,q)$; they add up to the total. "
           "Good model: each orange bar is the same height as its blue bar. Worst case: an orange bar at 0 where the blue bar is not.")
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric(r"$H(p)$", f"{H_p:.4f}", help="Entropy of the truth: the unavoidable surprise. No model can beat it.")
m2.metric(r"$H(p,q)$", f"{H_pq:.4f}", help=r"Cross-entropy: average surprise when reality is $p$ but you predict $q$. "
                                           r"This is the classification loss. Never below $H(p)$.")
m3.metric(r"$\mathrm{KL}(p\,\|\,q)$", f"{kl_pq:.4f}" if np.isfinite(kl_pq) and kl_pq < 1e3 else "inf",
          help=r"Extra bits caused by the model being wrong $= H(p,q) - H(p)$. 0 = perfect model; below about 0.05 is a close match.")
m4.metric(r"$\mathrm{KL}(q\,\|\,p)$", f"{kl_qp:.4f}" if np.isfinite(kl_qp) and kl_qp < 1e3 else "inf",
          help=r"KL the other way round. Usually different from $\mathrm{KL}(p\,\|\,q)$: KL is not a symmetric distance.")
m5.metric(r"Perplexity $2^{H(p,q)}$", f"{2 ** H_pq:.3f}" if H_pq < 1e3 else "inf",
          help="'Effective number of equally likely bins' the model is choosing between. 1 = certain; 4 = as confused as a uniform guess over 4 bins. Used to score language models.")
st.caption(r"All values in bits. $H(p,q) = H(p) + \mathrm{KL}(p\,\|\,q)$. Set a $q$ bin to 0 while $p$ is above 0 there: "
           r"$\mathrm{KL}(p\,\|\,q)$ becomes infinite (the model calls something impossible that does happen).")
if not (np.isfinite(kl_pq) and kl_pq < 1e3):
    st.error(r"$\mathrm{KL}(p\,\|\,q)$ is infinite: the model gives probability 0 to a bin that really happens. In practice, never let a model predict exactly 0.")
elif kl_pq < 0.01:
    st.success(rf"$\mathrm{{KL}}(p\,\|\,q) = {kl_pq:.4f}$ bit: the model $q$ matches the truth almost perfectly.")
elif kl_pq < 0.1:
    st.info(rf"$\mathrm{{KL}}(p\,\|\,q) = {kl_pq:.4f}$ bit: a small mismatch. The model wastes {100 * kl_pq / max(H_pq, 1e-12):.0f} % of its cross-entropy on being wrong.")
else:
    worst = labels[int(np.argmax(np.abs(p - q)))]
    st.warning(rf"$\mathrm{{KL}}(p\,\|\,q) = {kl_pq:.4f}$ bit: a large mismatch. The biggest gap is in the '{worst}' bin "
               rf"($p = {p[labels.index(worst)]:.3f}$, $q = {q[labels.index(worst)]:.3f}$).")
if np.isfinite(kl_pq) and np.isfinite(kl_qp) and kl_pq < 1e3 and kl_qp < 1e3 and abs(kl_pq - kl_qp) > 0.05:
    st.info(rf"$\mathrm{{KL}}(p\,\|\,q) = {kl_pq:.3f}$ but $\mathrm{{KL}}(q\,\|\,p) = {kl_qp:.3f}$: the order matters, so KL is not a true distance.")

st.header("3 Binary cross-entropy vs squared error")
st.markdown(r"""
**Quick setup: logit and sigmoid.** A classifier first works out a raw **score** $z$ for the die, e.g. a weighted
sum of its test values like in page 01. That score is called the **logit**. It can be any number, so the
**sigmoid** $\sigma(z) = 1/(1+e^{-z})$ squashes it into a probability $\hat p$ between 0 and 1 (big positive $z$ gives
close to 1, big negative gives close to 0). Training adjusts the weights *through* $z$, so the right chart, "the push
on the logit", is how hard training corrects this one die.

**Heads-up on units:** parts 1 and 2 used $\log_2$ (bits). This part uses the natural log $\ln$, like every ML
library does, so the losses are in **nats**. Same idea, different unit: 1 nat = 1.44 bits.
""")
_chart3, _ctl3, _notes3 = demo_block("06_information_theory_3")
y_true = _ctl3.radio(r"True label $y$", [0, 1], index=1, horizontal=True,
                  help=r"What really happened for this one die: $y = 1$ fail, $y = 0$ pass.")
p_hat = _ctl3.slider(r"Predicted probability $\hat p = P(y = 1)$", 0.001, 0.999, 0.2, step=0.001,
                  help=r"The model's predicted probability of a fail. $\hat p$ close to $y$ = good prediction, low loss. "
                       "Far from $y$ = wrong; cross-entropy grows without limit as it approaches the wrong extreme.")
bce = -(y_true * np.log(p_hat) + (1 - y_true) * np.log(1 - p_hat))
se = (p_hat - y_true) ** 2
g_ce = p_hat - y_true
g_se = (p_hat - y_true) * p_hat * (1 - p_hat)
Y3, P3 = sym("y", "y", 2), sym("ph", r"\hat p", 3)
yv, pv = val(y_true, ".0f", 2), val(p_hat, ".3f", 3)
live_equation(
    symbolic=rf"L_{{CE}} = -\big[{Y3}\ln {P3} + (1-{Y3})\ln(1-{P3})\big], \qquad L_{{SE}} = ({P3} - {Y3})^2",
    substituted=rf"L_{{CE}} = -\big[{yv}\ln {pv} + (1-{yv})\ln(1-{pv})\big], \qquad L_{{SE}} = ({pv} - {yv})^2",
    result=rf"L_{{CE}} = {bce:.4f}\ \text{{nats}}, \qquad L_{{SE}} = {se:.4f}",
    title="Live equation: the two losses (left chart)",
)
live_equation(
    symbolic=rf"\frac{{\partial L_{{CE}}}}{{\partial z}} = {P3} - {Y3}, \qquad "
             rf"\frac{{\partial \left(\tfrac12 L_{{SE}}\right)}}{{\partial z}} = ({P3} - {Y3})\,{P3}\,(1-{P3})",
    substituted=rf"\frac{{\partial L_{{CE}}}}{{\partial z}} = {pv} - {yv}, \qquad "
                rf"\frac{{\partial \left(\tfrac12 L_{{SE}}\right)}}{{\partial z}} = ({pv} - {yv})\,{pv}\,(1-{pv})",
    result=rf"\frac{{\partial L_{{CE}}}}{{\partial z}} = {val(g_ce, '+.4f')}, \qquad "
           rf"\frac{{\partial \left(\tfrac12 L_{{SE}}\right)}}{{\partial z}} = {val(g_se, '+.4f')}",
    title=r"Live equation: gradient with respect to the logit $z$, where $\hat p = \sigma(z)$ (right chart)",
)
param_legend([
    ("y", "true label (the radio button)", f"{y_true}", 2),
    (r"\hat p", "predicted probability of a fail (the slider)", f"{p_hat:.3f}", 3),
])
st.caption(r"Move the $\hat p$ slider and watch the purple $\hat p$ change in the equations and the purple markers slide along "
           r"both curves; switch $y$ and watch the green $y$ flip and the curves mirror.")
pg = np.linspace(0.001, 0.999, 400)
ce_curve = -(y_true * np.log(pg) + (1 - y_true) * np.log(1 - pg))
se_curve = (pg - y_true) ** 2
use_style()
fig3, axs3 = plt.subplots(1, 2, figsize=(11, 3.6))
axs3[0].plot(pg, ce_curve, color="k", label=r"$L_{CE}$")
axs3[0].plot(pg, se_curve, "--", color=color(7), label=r"$L_{SE} = (\hat p - y)^2$")
axs3[0].axvline(p_hat, color=color(3), lw=1, alpha=0.6)
axs3[0].plot([p_hat, p_hat], [bce, se], "o", color=color(3))
axs3[0].annotate(rf"$L_{{CE}} = {bce:.2f}$", (p_hat, bce), xytext=(6, 6), textcoords="offset points", color=color(3))
axs3[0].set(xlabel=r"$\hat p$", ylabel="loss", title=rf"losses for $y = {y_true}$", ylim=(0, min(7.0, ce_curve.max()) + 0.2))
axs3[0].legend(fontsize=8)
axs3[1].plot(pg, pg - y_true, color="k", label=r"$\partial L_{CE}/\partial z = \hat p - y$")
axs3[1].plot(pg, (pg - y_true) * pg * (1 - pg), "--", color=color(7), label=r"$(\hat p - y)\,\hat p\,(1-\hat p)$")
axs3[1].axvline(p_hat, color=color(3), lw=1, alpha=0.6)
axs3[1].plot([p_hat, p_hat], [g_ce, g_se], "o", color=color(3))
axs3[1].axhline(0, color="k", lw=0.5)
axs3[1].set(xlabel=r"$\hat p$", ylabel=r"gradient $\partial L/\partial z$", title=rf"push on the logit for $y = {y_true}$")
axs3[1].legend(fontsize=8)
plt.tight_layout()
_chart3.pyplot(fig3)
plt.close(fig3)
_notes3.caption(r"How to read these charts: x = predicted probability $\hat p$. Left: the two losses for your $y$; "
           r"cross-entropy shoots up as $\hat p$ moves to the wrong end, squared error never exceeds 1. Right: how hard "
           r"training pushes the logit. Purple dots = your $\hat p$.")
d1, d2, d3, d4 = st.columns(4)
d1.metric(r"Cross-entropy $L_{CE}$ (nats)", f"{bce:.4f}",
          help=r"$-[y \ln \hat p + (1-y)\ln(1-\hat p)]$, natural log. 0 = perfect; 0.69 = a 50/50 guess; above 2 = confidently wrong.")
d2.metric(r"Squared error $L_{SE}$", f"{se:.4f}", help=r"$(\hat p - y)^2$. Never above 1, even for a terrible prediction.")
d3.metric(r"CE gradient $\partial L_{CE}/\partial z$", f"{g_ce:+.4f}",
          help=r"How hard training pushes the model's score (logit $z$) for cross-entropy: $\hat p - y$. Large when wrong.")
d4.metric(r"SE gradient $\partial(\frac{1}{2}L_{SE})/\partial z$", f"{g_se:+.4f}",
          help=r"The same push for squared error: $(\hat p - y)\,\hat p\,(1 - \hat p)$. The $\hat p(1 - \hat p)$ factor kills it near 0 or 1.")
st.write(r"Make the model confidently wrong ($y = 1$, $\hat p$ near 0): the cross-entropy gradient stays large, the "
         "squared-error gradient vanishes. That is why classifiers are trained with cross-entropy.")
wrong = abs(p_hat - y_true) > 0.5
if wrong and abs(g_ce) > 5 * abs(g_se):
    st.warning(rf"The model is wrong ($|\hat p - y| = {abs(p_hat - y_true):.3f}$). Cross-entropy pushes "
               f"{abs(g_ce) / max(abs(g_se), 1e-12):.0f}x harder than squared error, so it corrects the mistake much faster.")
elif wrong:
    st.info("The model is wrong, but not yet confident, so both losses still push in a similar way.")
else:
    st.success(rf"The prediction is on the right side ($|\hat p - y| = {abs(p_hat - y_true):.3f}$): both losses are small and the push is gentle.")
with st.expander("Key takeaways", expanded=False):
    st.markdown(
        r"- Surprise of an outcome is $-\log_2 p$: rare events (fails on a high-yield line) carry the most information." "\n"
        "- Entropy is the average surprise; it is the floor that no model can beat.\n"
        r"- Cross-entropy = entropy + KL, $H(p,q) = H(p) + \mathrm{KL}(p\,\|\,q)$: minimising cross-entropy on data is the same as making the model's KL to the truth small." "\n"
        "- KL is not symmetric, and it is infinite if the model assigns 0 to something that happens.\n"
        "- Cross-entropy, not squared error, is the right loss for probabilities: it keeps a strong gradient when the model is confidently wrong.")
    st.markdown("**Key formula:**")
    st.latex(r"H(p) = -\sum_i p_i \log_2 p_i \qquad H(p,q) = -\sum_i p_i \log_2 q_i \qquad "
             r"\mathrm{KL}(p\,\|\,q) = H(p,q) - H(p) = \sum_i p_i \log_2 \frac{p_i}{q_i}")
    st.latex(r"L_{CE}(y,\hat p) = -\big[y\ln\hat p + (1-y)\ln(1-\hat p)\big], \qquad \hat p = \sigma(z) = \frac{1}{1+e^{-z}}")
    st.markdown(
        "- $i$: one bin or outcome (good, open, short, leakage; or pass, fail).\n"
        "- $p_i$: true probability of bin $i$; $q_i$: the model's predicted probability of bin $i$.\n"
        "- $\\log_2$: logarithm base 2, so results are in bits (section 3 uses natural log $\\ln$, giving nats; 1 nat = 1.44 bits).\n"
        "- $H(p)$: entropy; $H(p,q)$: cross-entropy; $\\mathrm{KL}$: the extra bits lost by using $q$ instead of $p$.\n"
        "- $y$: true label (1 = fail); $\\hat p$: predicted fail probability; $z$: the logit (model score), $\\sigma$: the sigmoid.")
    st.markdown("**Go deeper:** `modules/b0_foundations/m06_information_theory/lesson.ipynb`")
module_nav("m06_information_theory")
