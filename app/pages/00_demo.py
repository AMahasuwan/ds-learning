"""Demo page (m00): resistor tolerance explorer, proves the app + dslearn plumbing."""
import sys
from pathlib import Path

import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.data import resistor_values  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import new_figure  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import module_nav, page_header  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402

page_header("m00_demo", "m00 demo: resistor tolerance")
st.markdown(r"Move the sliders. The band $R_{nom}\,(1 \pm tol)$ is treated as $R_{nom} \pm 3\sigma$.")

with st.expander("What is this?", expanded=True):
    st.markdown(
        r"""
This page simulates a reel of resistors and "measures" each one. A real reel is never
exactly the nominal value: every part is a little off, and the offsets follow a bell-shaped
**normal distribution**. The datasheet tolerance (for example $1\,\mathrm{k\Omega} \pm 1\,\%$) is treated here as
$\pm 3\sigma$, where $\sigma$ (the standard deviation) is the typical size of the spread.
So $\sigma = R_{nom}\cdot tol/3$. The page then counts how many parts land inside the band.

*Analogy:* think of throwing darts at a target. Most darts land near the centre, fewer far
away. The tolerance band is a ring three "typical misses" wide: almost every dart is inside it.

This module is also a plumbing check: if this page works, the course tools work.
"""
    )
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m00 Demo: resistor tolerance", [
        {
            "concept": r"Normal spread $R \sim \mathcal{N}(R_{nom}, \sigma^2)$ with $\sigma = R_{nom}\cdot tol/3$",
            "formula": r"\Pr(\mu - 3\sigma \le X \le \mu + 3\sigma) \approx 99.73\,\%",
            "ds_role": "Describe a population (distribution + spread)",
            "ds_detail": (
                "First step of any analysis (EDA): summarise one column by a centre and a spread and check the "
                "shape against a model distribution. The same $\\mu$, $\\sigma$ and normal model come back in "
                "m03 (probability), m04 (estimation) and as the noise model of linear regression (m07)."
            ),
            "elec": "Cpk of a parametric test",
            "elec_detail": (
                "Data: one row per die, a column such as `VREF_FT` plus the lot ID. Estimate $\\mu$ and $\\sigma$ per "
                "lot and compare $\\mu \\pm 3\\sigma$ with the limits: $C_{pk} = \\min(USL-\\mu,\\ \\mu-LSL)/(3\\sigma)$. "
                "Decision: Cpk per lot and expected fallout in ppm. *Pitfall:* 99.73 % only holds for a normal "
                "distribution; skewed tests (leakage, $I_{DDQ}$) have heavier tails."
            ),
        },
        {
            "concept": r"Band $\mu \pm k\sigma$ (here $k = 3$)",
            "formula": r"x \notin [\mu - k\sigma,\ \mu + k\sigma] \Rightarrow \text{flag}",
            "ds_role": "Outlier / anomaly rule",
            "ds_detail": (
                "The simplest anomaly detector: a point far from the centre in units of $\\sigma$ is suspect. "
                "Robust versions (median, IQR) and multivariate versions (isolation forest, LOF) follow in m25."
            ),
            "elec": "Part average testing (PAT)",
            "elec_detail": (
                "Data: WS parametric columns per wafer. Set dynamic limits at the population centre $\\pm k\\sigma$ "
                "(AEC-Q001 uses robust estimates, typically $\\pm 6\\sigma$) to remove outlier dies that still pass the "
                "datasheet limits. Decision: per-wafer dynamic limits and a reject list. *Pitfall:* a plain std is "
                "inflated by the outliers you want to catch; use a robust $\\sigma$ (median and IQR)."
            ),
        },
        {
            "concept": r"Sample size $n$: a small reel gives a noisy mean and fraction inside",
            "formula": r"\mathrm{SE}(\bar x) = \sigma/\sqrt{n}",
            "ds_role": "Sampling uncertainty (estimation)",
            "ds_detail": (
                "Every statistic computed on a sample has its own spread. This is the base of confidence "
                "intervals and the bootstrap (m04), and of the CLT behind control charts (m03)."
            ),
            "elec": "SPC charts and sample plans",
            "elec_detail": (
                "Data: lot or wafer means of $n$ dies. Control limits for a mean use $\\sigma/\\sqrt{n}$, not the die-level "
                "$\\sigma$; about 0.27 % of points fall outside by chance. For sample monitors or test-time reduction, "
                "pick the smallest $n$ that gives a stable estimate. *Pitfall:* about 10 parts is far too few to judge "
                "tails or ppm levels."
            ),
        },
        {
            "concept": "Monte Carlo: draw many parts from the distribution and count",
            "formula": r"\hat p_{in} = \frac{1}{n}\sum_{i=1}^{n} \mathbf{1}\left[\,|R_i - R_{nom}| \le tol\cdot R_{nom}\right]",
            "ds_role": "Simulation (Monte Carlo)",
            "ds_detail": (
                "When an answer is hard to derive, simulate it: draw inputs from their distributions, push them "
                "through the model and summarise the outputs. Reused for the bootstrap (m04) and MCMC (m26)."
            ),
            "elec": "Tolerance stack-up of a circuit",
            "elec_detail": (
                "Data: the nominal values and tolerances of the parts. Draw each resistor from "
                "$\\mathcal{N}(R_{nom}, \\sigma^2)$, compute the gain or divider ratio, and read its spread and yield "
                "against spec. *Pitfall:* the datasheet tolerance is not always $3\\sigma$, and some parts are pre-sorted "
                "(a truncated distribution or one with a hole in the middle)."
            ),
        },
    ])
    st.markdown(
        r"""
#### Try it on your own data
1. Load the parquet (one row per die). Keep the final result for each die (drop retest duplicates) and
   drop the NaN values of one parametric column, e.g. a reference voltage (chain 1).
2. Group by lot. For each lot, compute the mean, the std $\sigma$ and the fraction of dies inside $\mu \pm 3\sigma$.
3. Compare that fraction with 99.73 %. A much lower value means heavy tails or a mix of populations (chain 2).
4. Plot a histogram for each lot with the test limits drawn on it, then compute $C_{pk}$; note the $n$ per lot (chain 3).

#### When NOT to use it
- The data are clearly skewed or have heavy tails (leakage, currents): use quantiles or the bootstrap (m04) instead of $\pm 3\sigma$.
- You want to find outliers across many tests at once: use multivariate anomaly detection (m25).
- You want to predict pass/fail from other tests: use logistic regression (m09) or trees (m15-m17).
"""
    )
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(
        r"""
- Describe a population / tolerance: shaft diameters and bore sizes in mechanical manufacturing (Six Sigma programmes).
- Outlier rule: laboratory "normal ranges" in medicine, set as the mean $\pm 2\sigma$ of healthy people.
- Simulation: simple value-at-risk in finance, which assumes normal returns (and fails badly in fat-tailed crashes).
"""
    )
with st.expander("How to use this page"):
    st.markdown(
        r"""
1. Set **n** to 10 -> look at the histogram -> it is ragged and the mean moves when you change
   the seed -> because 10 parts is a tiny sample.
2. Set **n** to 5000 -> the histogram becomes a smooth bell and *Inside tolerance band* settles
   near 99.7 % -> because a big sample shows the true shape.
3. Change **Tolerance** from 1 % to 5 % -> the bars spread out, but the dashed lines move with
   them, so the inside fraction stays ~99.7 % -> because the band is always $\pm 3\sigma$.
4. Change **Nominal** from 1000 to 10000 -> the sample std grows 10x -> because $\sigma$ is a
   percentage of the nominal value.
5. At the bottom, enter your answer for the $\pm 3\sigma$ fraction and press **Check** -> this is
   exactly how the grader in the assignment notebooks gives PASS / FAIL.
"""
    )

_chart1, _ctl1, _notes1 = demo_block("00_demo_1")
col1 = col2 = _ctl1
n = col1.slider("Number of resistors n", 10, 5000, 1000, step=10,
                help="How many parts are measured. More parts: smoother histogram and more stable numbers. "
                     "Fewer parts: noisier, more random-looking results.")
nominal = col1.select_slider("Nominal (ohm)", options=[100.0, 1000.0, 10000.0], value=1000.0,
                             help="The value printed on the reel. The whole distribution is centred here; "
                                  "a bigger nominal also scales the spread up.")
tol_pct = col2.slider("Tolerance (%)", 0.1, 10.0, 1.0, step=0.1,
                      help=r"Datasheet tolerance $tol$. Here it equals $3\sigma$, so $\sigma = R_{nom}\cdot tol/3$. "
                           "Higher: wider spread and wider band. Lower: tighter parts.")
seed = col2.number_input("Seed", value=0, step=1,
                         help="Starting number of the random generator. Same seed = same 'reel'. "
                              "Change it to see a different random sample of the same process.")

r = resistor_values(int(n), nominal, tol_pct, int(seed))
lo, hi = nominal * (1 - tol_pct / 100), nominal * (1 + tol_pct / 100)
inside = float(np.mean((r >= lo) & (r <= hi)))
c1, c2, c3 = st.columns(3)
c1.metric("Sample mean (ohm)", f"{r.mean():.3f}", help="Average of the measured values. Should be close to nominal.")
c2.metric("Sample std (ohm)", f"{r.std(ddof=1):.3f}",
          help=r"Typical distance of a part from the mean. Theory: $\sigma = R_{nom}\cdot tol/3$.")
c3.metric("Inside tolerance band", f"{inside:.1%}", help="Fraction of parts between the dashed lines. Theory: 99.73 %.")
st.caption(f"What the numbers mean: mean should be near {nominal:g} ohm; std should be near the theory value "
           f"{nominal * tol_pct / 300:.3f} ohm; the inside fraction should be near 99.7 %. "
           "Small differences are normal random sampling noise.")

sigma_theory = nominal * tol_pct / 300
mean_err_sigmas = abs(r.mean() - nominal) / (sigma_theory / np.sqrt(n))
if n < 100:
    st.warning(f"n = {n} is small: the numbers jump around when you change the seed. Try n >= 1000.")
if mean_err_sigmas < 3:
    st.success(f"The sample mean is within {mean_err_sigmas:.1f} standard errors of nominal: consistent with a centred reel.")
else:
    st.warning(f"The sample mean is {mean_err_sigmas:.1f} standard errors from nominal: unusual for random noise.")
if inside >= 0.99:
    st.info(f"{inside:.1%} of parts are inside the band, close to the 99.73 % that $\\pm 3\\sigma$ predicts.")
else:
    st.info(f"Only {inside:.1%} are inside the band. With n = {n}, a few outliers move this a lot.")

C_NOM, C_TOL, C_SIG = 0, 1, 2
S_NOM, S_TOL, S_SIG = sym("Rnom", r"R_{nom}", C_NOM), sym("tol", r"tol", C_TOL), sym("sigma", r"\sigma", C_SIG)
tol_frac = tol_pct / 100
st.subheader("Live equation")
live_equation(
    rf"{S_SIG} = \frac{{{S_NOM}\cdot {S_TOL}}}{{3}},\qquad "
    rf"\text{{band}} = \left[{S_NOM}(1-{S_TOL}),\ {S_NOM}(1+{S_TOL})\right] = {S_NOM} \pm 3{S_SIG}",
    rf"{S_SIG} = \frac{{{val(nominal, '.6g', C_NOM)}\cdot {val(tol_frac, '.4g', C_TOL)}}}{{3}} = "
    rf"{val(sigma_theory, '.4g', C_SIG)}\ \Omega,\qquad \text{{band}} = "
    rf"\left[{val(lo, '.6g', C_NOM)},\ {val(hi, '.6g', C_NOM)}\right]\ \Omega",
    result=rf"\text{{inside band}} = {inside:.4f}\quad(\text{{theory }} P(|R-{S_NOM}| \le 3{S_SIG}) \approx 0.9973)",
    title="Tolerance band used by the chart below",
)
param_legend([
    (r"R_{nom}", "nominal value printed on the reel (solid line)", f"{nominal:g}\\ \\Omega", C_NOM),
    (r"tol", "tolerance as a fraction (dashed band lines)", f"{tol_frac:.4g}", C_TOL),
    (r"\sigma", "standard deviation of the parts (arrow)", f"{sigma_theory:.4g}\\ \\Omega", C_SIG),
])
st.caption(r"Move **Tolerance** and watch the orange $tol$ and green $\sigma$ change in the equation and the "
           r"dashed band lines and $\sigma$ arrow move in the chart; move **Nominal** and the blue $R_{nom}$ line shifts.")
st.markdown(r"**In test terms:** the x-axis is the measured value of one parametric test (here a resistance), each bar "
            r"counts the parts or dies that fall in that range, and the dashed lines act like the test limits $LSL$ / $USL$.")
fig, ax = new_figure(r"Measured resistance $R$", r"$R\ (\Omega)$", "count")
ax.hist(r, bins=40, color="0.75")
ax.axvline(nominal, color=PARAM_COLORS[C_NOM], lw=2, label=r"$R_{nom}$")
ax.axvline(lo, color=PARAM_COLORS[C_TOL], ls="--", lw=2, label=r"$R_{nom}(1 \pm tol)$")
ax.axvline(hi, color=PARAM_COLORS[C_TOL], ls="--", lw=2)
y_arrow = ax.get_ylim()[1] * 0.92
ax.annotate("", xy=(nominal + sigma_theory, y_arrow), xytext=(nominal, y_arrow),
            arrowprops=dict(arrowstyle="<->", color=PARAM_COLORS[C_SIG], lw=2))
ax.text(nominal + sigma_theory / 2, y_arrow * 1.02, r"$\sigma$", color=PARAM_COLORS[C_SIG], ha="center", fontsize=13)
ax.legend(loc="upper left")
_chart1.pyplot(fig)
_notes1.caption(r"How to read this chart: x = measured resistance $R$, y = how many parts fall in each bar. "
           r"The blue line is $R_{nom}$; the dashed orange lines are the tolerance band $R_{nom}(1 \pm tol)$; the green "
           r"arrow is one $\sigma$. A good picture: a symmetric bell centred between the lines, with almost nothing outside them.")

st.subheader("Try the grader")
guess = st.number_input("What fraction of parts should fall inside $\\pm 3\\sigma$? (0-1)", value=0.5, format="%.4f",
                        help="Type a number between 0 and 1, e.g. 0.5 means 50 %. Within $\\pm 0.001$ of the answer is a PASS.")
if st.button("Check"):
    if abs(guess - 0.9973) <= 0.001:
        st.success("PASS: about 99.73 % of a normal distribution is within $\\pm 3\\sigma$.")
    else:
        st.error("FAIL: think about the 68-95-99.7 rule for $\\pm 1\\sigma$, $\\pm 2\\sigma$, $\\pm 3\\sigma$.")

with st.expander("Key takeaways"):
    st.markdown(
        r"""
- Real parts scatter around nominal; a normal distribution describes that scatter well.
- $\sigma$ (standard deviation) measures the spread. $tol = 3\sigma$ here.
- 68 % of parts lie within $\pm 1\sigma$, 95 % within $\pm 2\sigma$, 99.7 % within $\pm 3\sigma$.
- Small samples are noisy: do not trust a mean or a fraction from 10 parts.
"""
    )
    st.markdown("**Key formula**")
    st.latex(r"\sigma = \frac{R_{nom}\cdot tol}{3},\qquad P(|R - R_{nom}| \le 3\sigma) \approx 0.9973")
    st.markdown("Where $R$ is a measured resistance, $R_{nom}$ the nominal value, $tol$ the tolerance as a "
                "fraction (1 % = 0.01), $\\sigma$ the standard deviation and $P$ the probability.")
module_nav("m00_demo")
