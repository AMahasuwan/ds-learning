"""m03 Probability: CLT simulator, Bayes rule for a screen (overkill / escapes), binomial and Poisson yield."""
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import module_nav, page_header  # noqa: E402
from dslearn.plotting import new_figure  # noqa: E402
from dslearn.ui import demo_block, step_card  # noqa: E402

# Cheat-sheet diagrams for "The big picture", rendered by scripts/make_m03_bigpicture.py.
BP_ASSETS = Path(__file__).resolve().parents[2] / "modules" / "b0_foundations" / "m03_probability" / "assets"


def _bp_figure(key: str, name: str, width: int, caption: str) -> None:
    """One cheat-sheet diagram directly under the text it explains (left edge aligned with it), caption below.
    ``width`` is the PNG width / 1.5 so every diagram shows its text at the same size; it shrinks to fit narrow screens."""
    with st.container(key=f"dsl_chart_{key}"):
        st.image(str(BP_ASSETS / name), width=width)
    st.caption(caption)
page_header("m03_probability", "m03 probability: how often, and how much to trust a 'fail' flag")
st.markdown("Probability is just a fancy word for \"how often?\". You already think this way every time you look at "
            "a yield number. This page shows the three places it pops up in ML, then lets you play with each one.")

with st.expander("The big picture", expanded=True):
    st.markdown(
        r"""
**At a glance**, the whole story in four steps:
1. **Probability = how often**, out of many dies.
2. **A model's prediction is a probability**: "this die has a 90 % chance of failing".
3. **Bayes = how to read the model's 'fail' flag** when real fails are rare (the base rate).
4. **Averages of many noisy things become bell curves**, so your test-set score wobbles.
"""
    )
    with step_card("Probability is just 'how often', out of many dies.", 1):
        st.markdown(
            r"""
Take 100 dies from a lot. 5 fail. So the chance a die fails is 5 out of 100, or 0.05. That's it,
that's a probability: a number between 0 (never) and 1 (always). In ML the pass/fail result of each die
is the **label** you want to predict, and "5 % of labels are fail" is the **base rate**. Keep that number
in your back pocket. It's the hero of step 3.
"""
        )
        _bp_figure("bp1", "m03_bp1_how_often.png", 720,
                   "100 dies, 5 fail (vermillion): P(fail) = 5 / 100 = 0.05. Count more dies and the number settles down.")
    with step_card("A model's answer is a probability, not a verdict.", 2):
        st.markdown(
            r"""
A pass/fail model (a **classifier**) doesn't really say "fail". It looks at a die's **features** (its WS
tests) and says "I think there's a 90 % chance this one fails". You then pick a **threshold**, say 0.5:
above it, flag FAIL; below it, call PASS. Move the threshold and you change which dies get flagged.
Logistic regression (page 09) is exactly this kind of model.
"""
        )
        _bp_figure("bp2", "m03_bp2_prediction.png", 760,
                   "Three dies, three predicted fail chances. Only die C (0.90) is over the 0.5 threshold, so only C gets flagged.")
    with step_card("Bayes = how much to trust the 'fail' flag when real fails are rare.", 3):
        st.markdown(
            r"""
This is the big one. Say 1 % of dies are really bad. Your model catches 98 % of them (that's its
**recall**, or **sensitivity**) and wrongly flags only 1 % of the good ones. Sounds great, right?
Count it out on 10,000 dies: 98 real catches, but also 99 good dies flagged by mistake, because there
are *so many* good dies. So only 98 out of 197 flags are really bad. That share is called **precision**,
and here it's about a coin flip (49.7 %), even though the model is 99 % "accurate".
That table is called a **confusion matrix**, and Bayes rule is just the formula for it. The Bayes tab
below is exactly this: a test screen *is* a classifier.
"""
        )
        _bp_figure("bp3", "m03_bp3_bayes.png", 900,
                   "10,000 dies, 1 % bad. 98 caught + 99 false flags = 197 FAILs. Accuracy 99.0 %, precision only 49.7 %.")
    with step_card("Averages of noisy things become bell curves, so your score wobbles.", 4):
        st.markdown(
            r"""
Your model's accuracy on a test set is just an average: "right" (1) or "wrong" (0), averaged over the test
dies. Averages of many random things always end up bell-shaped (that's the **central limit theorem**,
CLT), and their spread shrinks like $1/\sqrt{n}$. So a model that's truly 90 % accurate scores somewhere
around 90 $\pm$ 4.2 points on 50 dies, but 90 $\pm$ 2.1 on 200. Small test set, noisy score.
Don't celebrate a 2-point gain measured on 50 dies.
"""
        )
        _bp_figure("bp4", "m03_bp4_wobble.png", 960,
                   "Same model scored on many random test sets. 50 dies: wobble about 4.2 points. 200 dies (4x): half that, 2.1.")
    st.markdown(
        r"""
A few names you'll see on the page, no stress:
- **Sensitivity** (ML: **recall**): of the really bad dies, the share the test or model catches. Low = escapes.
- **Specificity**: of the really good dies, the share it passes. Low = overkill.
- **Overkill** $= 1 -$ precision: the share of the FAIL bin that's actually good dies (false positives).
- **Binomial / Poisson**: the two standard "count" models: good dies per wafer, and defects per die.
"""
    )
with st.expander("What is this?", expanded=False):
    st.markdown(
        r"""
Short version: three tabs, three tools.

- **Central limit theorem (CLT):** average $n$ random values and the averages form a bell curve (a normal
  distribution), whatever shape you started with, with spread $\sigma/\sqrt{n}$. In ML that's why any score
  you compute on $n$ test dies has an error bar, and why lot means and control charts behave so nicely.
- **Bayes rule:** turns "how good is my test?" (sensitivity, specificity) into "if a die FAILs, how likely
  is it really bad?" (precision). When defects are rare, most FAILs can be good dies (**overkill**).
- **Binomial and Poisson:** count models. Binomial = number of good dies out of $n$, each good with
  probability $p$ (it's also the distribution of a pass/fail **label**). Poisson = number of random defects
  landing on one die.

**From ML to the bench (same words).** A WS screen limit is a classifier with a threshold, and FT (or FA)
gives you the true label. "Escapes" are its **false negatives**; "overkill" is the share of **false
positives** in the FAIL bin. The same Bayes sums decide whether an ML fail-predictor is worth deploying.
And the CLT? Think of your bench DMM's averaging setting. Each single reading jitters. Average 16 of them
and the jitter drops 4x ($\sqrt{16} = 4$), and the average looks Gaussian even if the raw noise doesn't.
That's exactly why a test-set score on more dies is steadier. (It only works on random noise: drift and
$1/f$ noise don't average away.)
"""
    )
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m03 Probability", [
        {
            "concept": "Central limit theorem: the mean of $n$ draws has spread $\\sigma/\\sqrt{n}$",
            "formula": r"\bar X \approx \mathcal{N}\!\left(\mu,\ \sigma^2/n\right)",
            "ds_role": "Sampling distributions & uncertainty",
            "ds_detail": "Basis of standard errors, confidence intervals and tests (m04), bootstrap (m04) and the Gaussian noise assumption of linear regression (m07).",
            "elec": "SPC X-bar charts and averaging vs test time",
            "elec_detail": "Data: one row per die with a parametric column, wafer ID, lot ID. Wafer means get limits $\\mu \\pm 3\\sigma/\\sqrt{n}$; averaging $n$ ADC samples cuts noise by $\\sqrt{n}$ (2x repeatability = 4x samples). Decision: out-of-control flag, smallest averaging count meeting the gauge spec. *Pitfall:* dies on a wafer are not independent, and $1/f$ noise/drift do not average down.",
        },
        {
            "concept": "Bayes' rule with a base rate $P(D)$",
            "formula": r"P(D\mid F) = \frac{P(F\mid D)\,P(D)}{P(F\mid D)\,P(D) + P(F\mid D^c)\,P(D^c)}",
            "ds_role": "Classification & posterior probability",
            "ds_detail": "Turns likelihoods and priors into class posteriors: Naive Bayes (m11), LDA/QDA (m12), the calibrated output of logistic regression (m09), Bayesian estimation (m26).",
            "elec": "Overkill and escapes of a WS screen / PAT limit",
            "elec_detail": "Data: screen flag per die plus downstream truth (FT, retest, FA). $P(D^c\\mid F)$ = overkill, $P(D\\mid F^c)\\times$ volume = escapes in ppm. Decision: keep or relax the screen. *Pitfall:* with a small $P(D)$ even a 99 % specific test fails mostly good dies - always state the base rate.",
        },
        {
            "concept": "Binomial: $k$ successes out of $n$ trials",
            "formula": r"P(K=k) = \binom{n}{k} p^k (1-p)^{n-k}",
            "ds_role": "Likelihood for pass/fail (Bernoulli) data",
            "ds_detail": "The Bernoulli/binomial likelihood is the log-loss of logistic regression (m09) and the binomial GLM (m10); also gives intervals for proportions (m04).",
            "elec": "Wafer yield flags and reliability qualification",
            "elec_detail": "Good dies per wafer ~ Binomial$(n,p)$; flag wafers below $np - 3\\sqrt{np(1-p)}$. HTOL/burn-in: 0 fails in $n$ parts gives a 95 % upper bound of about $3/n$ (rule of three). *Pitfall:* edge dies and clusters cause overdispersion; the qual bound holds only for the stress actually tested.",
        },
        {
            "concept": "Poisson counts; $P(k=0) = e^{-\\lambda}$",
            "formula": r"P(K=k) = \frac{\lambda^k e^{-\lambda}}{k!},\qquad Y = e^{-AD}",
            "ds_role": "Count models",
            "ds_detail": "Likelihood of Poisson / negative binomial GLMs (m10) for counts that depend on covariates.",
            "elec": "Die-yield modelling from defect density",
            "elec_detail": "Data: yield per product with die area $A$. Estimate $D$ from a known product, predict the yield of a new die size (e.g. 2x area). *Pitfall:* real defects cluster, so for large dies negative-binomial (Murphy/Seeds-type) models predict higher yield than Poisson.",
        },
    ])
    st.markdown(
        r"""
#### Try it on your own data
1. From the parquet (one row per die), keep the final bin for each die and group by wafer: yield = pass count / die count.
2. Compare the wafer-to-wafer spread of the yield with the binomial $\sqrt{p(1-p)/n}$. A ratio well above 1 means clustering.
3. For a screen, cross-tabulate the WS screen flag against the FT pass/fail label, then compute $P(D)$, sensitivity,
   specificity and the overkill rate $P(D^c \mid F)$.
4. For SPC, plot the wafer means of one parametric test in time order with $\pm 3\sigma/\sqrt{n}$ limits.
#### When NOT to use it
- You need to predict which individual die will fail from its parametrics: use logistic regression (m09) or trees (m15-m17).
- Defect counts are overdispersed or depend on covariates such as die area or radius: use a Poisson or negative binomial GLM (m10).
- You need a confidence interval for an estimated mean or yield: see estimation and intervals (m04).
"""
    )
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(
        r"""
- Sampling distributions: opinion-poll margins of error come from the binomial and the CLT.
- Posterior probability: a positive test for a rare disease is often a false positive (same base-rate effect).
- Count models: call-centre arrivals or server requests per minute modelled as Poisson.
"""
    )
with st.expander("How to use this page"):
    st.markdown(
        r"""
1. **CLT tab:** pick exponential(1) and $n = 1$. The histogram is a steep ramp, not a bell, because one
   value keeps the source's lopsided shape. Raise $n$ to 30 and it hugs the black normal curve, skewness
   near 0. Averaging cancels the skew. **→ in ML this means** a score averaged over enough test dies
   behaves like a bell curve, so you can put honest error bars on it.
2. Same tab, compare *sd of the means* with *theory* $\sigma/\sqrt{n}$ at $n = 4$ (0.5) and $n = 100$ (0.1).
   25x the values, 5x less spread: it falls like $1/\sqrt{n}$. **→ in ML this means** to halve the
   wobble of a validation score you need 4x more test dies, not 2x.
3. **Bayes tab:** set the defect rate to 0.1 % with specificity 99 % (sensitivity 98 %). Overkill jumps to
   about 91 %. The 1 % false-FAIL rate on 99.9 % good dies swamps the few real bad ones.
   **→ in ML this means** with rare fails, a classifier with a 1 % false-positive rate has a **precision
   under 10 %**: most dies it flags are good.
4. Same tab, raise specificity to 99.99 %. Overkill drops to about 9 %. Now lower sensitivity to 80 %:
   escapes go from about 20 ppm to about 200 ppm. **→ in ML this means** moving the model's **decision
   threshold** trades precision against recall. You don't get both for free.
5. **Yield tab:** raise defect density $D$ or die area $A$ and Poisson yield $Y = e^{-AD}$ drops fast, because
   a bigger die catches more random defects. Set $p = 1.0$ and the binomial bar collapses to one value (no
   spread). **→ in ML this means** the base fail rate of your labels changes with die size and process, so
   a model trained on one product's fail rate needs re-checking on another.
"""
    )

tab_clt, tab_bayes, tab_yield = st.tabs(["Central limit theorem", "Bayes rule for a test screen", "Yield: binomial & Poisson"])

with tab_clt:
    st.write("Draw many samples of size n from a source distribution, average each one, and look at the shape of the averages. "
             "Skewed sources need a larger n before the histogram matches the normal curve.")
    st.markdown(r"**Why ML cares:** your model's accuracy on $n$ test dies is itself an average (1 = right, 0 = wrong). "
                r"Pick Bernoulli(0.1) as the source and you're simulating a model that's wrong 10 % of the time: the "
                r"histogram is the spread of scores you'd see from different test sets. Small $n$, wide spread, noisy score.")
    _chart1, _ctl1, _notes1 = demo_block("03_probability_1")
    c1 = c2 = _ctl1
    source = c1.selectbox("Source distribution", ["uniform(0,1)", "exponential(1)", "Bernoulli(0.1)", "Poisson(2)", "log-normal(0,1)"],
                          help="Shape of the raw data. uniform = flat; exponential and log-normal = long right tail "
                               "(like leakage); Bernoulli(0.1) = pass/fail with 10 % fails; Poisson(2) = defect counts.")
    n = c1.slider(r"Sample size $n$", 1, 200, 5,
                  help="How many raw values go into each average. Bigger n: averages are narrower and more bell-shaped.")
    reps = c2.slider("Number of samples", 500, 20000, 5000, step=500,
                     help="How many averages we compute to draw the histogram. More: smoother histogram (does not change the theory).")
    seed = c2.number_input("Seed", value=0, step=1, key="clt_seed",
                           help="Random-generator start. Change it to get a different random run of the same experiment.")
    rng = np.random.default_rng(int(seed))
    draw = {
        "uniform(0,1)": (lambda size: rng.uniform(0, 1, size), 0.5, np.sqrt(1 / 12)),
        "exponential(1)": (lambda size: rng.exponential(1.0, size), 1.0, 1.0),
        "Bernoulli(0.1)": (lambda size: (rng.random(size) < 0.1).astype(float), 0.1, np.sqrt(0.09)),
        "Poisson(2)": (lambda size: rng.poisson(2.0, size).astype(float), 2.0, np.sqrt(2.0)),
        "log-normal(0,1)": (lambda size: rng.lognormal(0, 1, size), np.exp(0.5), np.sqrt((np.e - 1) * np.e)),
    }
    fn, mu, sigma = draw[source]
    means = fn((reps, n)).mean(axis=1)
    m1, m2, m3 = st.columns(3)
    m1.metric("sd of the means", f"{means.std():.4f}", help="Measured spread of the averages in this simulation.")
    m2.metric(r"theory $\sigma/\sqrt{n}$", f"{sigma / np.sqrt(n):.4f}", help=r"What the CLT predicts: source sd $\sigma$ divided by $\sqrt{n}$.")
    m3.metric("skewness of the means", f"{stats.skew(means):.3f}",
              help="Lopsidedness of the histogram. 0 = symmetric like a bell; above ~0.5 = clearly right-skewed.")
    st.caption(r"What the numbers mean: the two sd values should agree within a few %. Skewness near 0 "
               r"(say $|\text{skew}| < 0.2$) means the normal approximation is good enough.")
    sk = float(stats.skew(means))
    rel = abs(means.std() / (sigma / np.sqrt(n)) - 1)
    if abs(sk) < 0.2:
        st.success(f"Skewness {sk:.2f}: with n = {n} the averages are close to normal, so normal-based limits and CIs work.")
    elif abs(sk) < 0.5:
        st.info(f"Skewness {sk:.2f}: nearly normal, but tails are still lopsided. Raise n a bit more.")
    else:
        st.warning(f"Skewness {sk:.2f}: the averages are still clearly skewed at n = {n}. "
                   "Normal-based limits would be wrong in the tail; increase n.")
    st.info(rf"The measured sd of the means differs from $\sigma/\sqrt{{n}}$ by {rel:.1%}"
            + (r" - the $1/\sqrt{n}$ law holds." if rel < 0.05 else " - more samples would tighten this."))
    C_MU, C_SG, C_N = 0, 1, 2
    se_clt = sigma / np.sqrt(n)
    S_MU, S_SG, S_N = sym("mu", r"\mu", C_MU), sym("sigma", r"\sigma", C_SG), sym("n", "n", C_N)
    live_equation(
        rf"\bar X \approx \mathcal{{N}}\!\left({S_MU},\ \frac{{{S_SG}^2}}{{{S_N}}}\right),\qquad "
        rf"\mathrm{{sd}}(\bar X) = \frac{{{S_SG}}}{{\sqrt{{{S_N}}}}}",
        rf"\bar X \approx \mathcal{{N}}\!\left({val(mu, '.4g', C_MU)},\ \frac{{{val(sigma, '.4g', C_SG)}^2}}{{{val(n, '.0f', C_N)}}}\right),"
        rf"\qquad \mathrm{{sd}}(\bar X) = \frac{{{val(sigma, '.4g', C_SG)}}}{{\sqrt{{{val(n, '.0f', C_N)}}}}} = {se_clt:.4f}",
        result=rf"\text{{simulated: mean}} = {means.mean():.4f},\ \ \mathrm{{sd}} = {means.std():.4f}",
        title="CLT prediction drawn as the black curve below",
    )
    param_legend([
        (r"\mu", "mean of the source (solid vertical line)", f"{mu:.4g}", C_MU),
        (r"\sigma", "sd of the source", f"{sigma:.4g}", C_SG),
        (r"n", r"values per average; arrows show $\mu \pm \sigma/\sqrt{n}$", f"{n}", C_N),
    ])
    st.caption(r"Move **Sample size** $n$ and watch the green $n$ change in the equation and the green "
               r"$\pm\sigma/\sqrt{n}$ arrows shrink in the chart; change the source to move the blue $\mu$ line.")
    st.markdown(r"**In test terms:** each draw is one die's reading and each histogram entry is the mean of $n$ dies "
                r"(e.g. one wafer's average): this is exactly what an X-bar control chart plots.")
    fig, ax = new_figure(rf"Means of $n = {n}$ draws from {source}", r"sample mean $\bar X$", "density")
    ax.hist(means, bins=60, density=True, alpha=0.5, color="0.6")
    grid = np.linspace(means.min(), means.max(), 300)
    ax.plot(grid, stats.norm.pdf(grid, mu, se_clt), "k", label=r"CLT $\mathcal{N}(\mu, \sigma^2/n)$")
    ax.axvline(mu, color=PARAM_COLORS[C_MU], lw=2, label=r"$\mu$")
    y_ar = stats.norm.pdf(mu + se_clt, mu, se_clt)
    ax.annotate("", xy=(mu - se_clt, y_ar), xytext=(mu + se_clt, y_ar),
                arrowprops=dict(arrowstyle="<->", color=PARAM_COLORS[C_N], lw=2))
    ax.text(mu + se_clt, y_ar, r"  $\pm\sigma/\sqrt{n}$", color=PARAM_COLORS[C_N], va="center")
    ax.legend()
    _chart1.pyplot(fig)
    _notes1.caption(r"How to read this chart: grey bars = histogram of the simulated averages (scaled so the area is 1). "
               r"Black curve = the normal curve the CLT predicts (mean $\mu$, sd $\sigma/\sqrt{n}$). Good: the bars follow "
               "the curve on both sides. Bad: bars pile up on the left with a long right tail, or form separate spikes "
               "(small n with discrete sources).")

with tab_bayes:
    st.write("A tester screens dies. How much of the FAIL bin is really good (overkill), and how many bad dies hide in the PASS bin (escapes)?")
    st.markdown(r"**This is classifier scoring in disguise.** Swap 'screen' for 'pass/fail model' and every number below is "
                r"an ML metric: the defect rate $P(D)$ is the **base rate** (class imbalance), sensitivity is **recall**, "
                r"$P(D mid F)$ is **precision**, overkill is $1 -$ precision (false positives in the FAIL bin) and escapes "
                r"are **false negatives**. Same sums whether the flag comes from a test limit or a trained model.")
    _chart2, _ctl2, _notes2 = demo_block("03_probability_2")
    c1 = c2 = c3 = _ctl2
    prior = c1.slider(r"True defect rate $P(D)$ (%)", 0.01, 20.0, 2.0, step=0.01,
                      help="Fraction of dies that are really bad before testing (the base rate). Lower: rarer defects, more overkill.") / 100
    sens = c2.slider(r"Sensitivity $P(F \mid D)$ (%)", 50.0, 100.0, 98.0, step=0.1,
                     help="Of the truly bad dies, the % the test catches. Higher: fewer escapes.") / 100
    spec = c3.slider(r"Specificity $P(\bar F \mid D^c)$ (%)", 90.0, 100.0, 99.0, step=0.01,
                     help="Of the truly good dies, the % the test passes. Higher: fewer good dies thrown away (less overkill).") / 100
    p_fail = sens * prior + (1 - spec) * (1 - prior)
    ppv = sens * prior / p_fail if p_fail > 0 else 0.0
    escape = (1 - sens) * prior / (1 - p_fail) if p_fail < 1 else 0.0
    m1, m2, m3 = st.columns(3)
    m1.metric(r"$P(D \mid F)$ (bad given FAIL)", f"{ppv:.1%}", help="If a die lands in the FAIL bin, the chance it is really bad. Higher is better.")
    m2.metric(r"Overkill $P(D^c \mid F)$", f"{1 - ppv:.1%}", help="Share of the FAIL bin that is actually good: yield you throw away. Lower is better.")
    m3.metric("Escapes in PASS bin", f"{escape * 1e6:.0f} ppm",
              help="Bad dies per million in the PASS bin (shipped to customers). Lower is better; automotive targets are often < 1-10 ppm.")
    st.caption(r"What the numbers mean: $P(D \mid F) + P(D^c \mid F) = 100\,\%$. A good screen has low overkill and low escape ppm. "
               "The two trade off: tightening a limit raises sensitivity (fewer escapes) but lowers specificity (more overkill).")
    if 1 - ppv > 0.5:
        st.warning(f"Overkill is {1 - ppv:.0%}: most of the FAIL bin is good dies. The false-FAIL rate ({1 - spec:.2%}) "
                   f"is large compared with the defect rate ({prior:.2%}). Raise specificity or retest the FAIL bin.")
    else:
        st.success(f"Overkill is {1 - ppv:.0%}: most FAILs are truly bad, so the FAIL bin is trustworthy.")
    if escape * 1e6 > 100:
        st.warning(f"{escape * 1e6:.0f} ppm escapes: too many bad dies ship. Raise sensitivity (e.g. tighter limits).")
    else:
        st.info(f"Escapes are {escape * 1e6:.1f} ppm.")
    N = 100_000
    st.markdown(
        f"**Natural frequencies for {N:,} dies (this is the confusion matrix, in words):** {prior * N:,.0f} bad, of which {sens * prior * N:,.0f} fail; "
        f"{(1 - prior) * N:,.0f} good, of which {(1 - spec) * (1 - prior) * N:,.0f} fail. "
        f"The FAIL bin holds {p_fail * N:,.0f} dies."
    )
    st.latex(r"P(D\mid F)=\frac{P(F\mid D)P(D)}{P(F\mid D)P(D)+P(F\mid D^c)P(D^c)}")
    st.markdown(r"Where $D$ = die is bad, $D^c$ = die is good, $F$ = the test says FAIL, $P(F\mid D^c) = 1 - $ specificity.")
    C_PR, C_SE, C_SP = 0, 1, 2
    S_PR, S_SE = sym("prior", r"P(D)", C_PR), sym("sens", r"P(F\mid D)", C_SE)
    S_FP = sym("fp", r"P(F\mid D^c)", C_SP)
    live_equation(
        rf"P(D\mid F)=\frac{{{S_SE}\,{S_PR}}}{{{S_SE}\,{S_PR}+{S_FP}\,(1-{S_PR})}}",
        rf"P(D\mid F)=\frac{{{val(sens, '.4f', C_SE)}\cdot{val(prior, '.4f', C_PR)}}}"
        rf"{{{val(sens, '.4f', C_SE)}\cdot{val(prior, '.4f', C_PR)}+{val(1 - spec, '.4f', C_SP)}\cdot(1-{val(prior, '.4f', C_PR)})}}"
        rf" = \frac{{{sens * prior:.6f}}}{{{p_fail:.6f}}}",
        result=rf"P(D\mid F) = {ppv:.4f},\qquad \text{{overkill}}\ P(D^c\mid F) = 1 - {ppv:.4f} = {1 - ppv:.4f}",
        title="Bayes rule with your numbers (the dot on the chart below)",
    )
    param_legend([
        (r"P(D)", "true defect rate (vertical line, x of the dot)", f"{prior:.4f}", C_PR),
        (r"P(F\mid D)", "sensitivity: share of bad dies caught", f"{sens:.4f}", C_SE),
        (r"P(F\mid D^c)", "false-FAIL rate = 1 - specificity", f"{1 - spec:.4f}", C_SP),
    ])
    st.caption(r"Move **True defect rate** and watch the blue $P(D)$ change in the equation and the blue line and dot "
               r"move along the curve; move **Specificity** and the green $P(F\mid D^c)$ changes and the whole curve shifts.")
    priors = np.logspace(-4, np.log10(0.5), 200)
    ppvs = sens * priors / (sens * priors + (1 - spec) * (1 - priors))
    st.markdown(r"**In test terms:** x is the true fraction of bad dies $P(D)$ in the population, y is the share of the "
                r"FAIL bin that are actually good dies (overkill); the dot is your current screen.")
    fig, ax = new_figure("Base-rate effect: overkill vs defect rate", r"true defect rate $P(D)$", r"overkill $P(D^c \mid F)$")
    ax.semilogx(priors, 1 - ppvs, color="k",
                label=rf"$P(F\mid D)={sens:.3f}$, $P(F\mid D^c)={1 - spec:.4f}$")
    ax.axvline(prior, color=PARAM_COLORS[C_PR], ls="--")
    ax.plot([prior], [1 - ppv], "o", color=PARAM_COLORS[C_PR], ms=9)
    ax.annotate(rf"$P(D)={prior:.4f}$" + "\n" + rf"overkill $={1 - ppv:.3f}$", xy=(prior, 1 - ppv), xytext=(8, 8),
                textcoords="offset points", color=PARAM_COLORS[C_PR])
    ax.legend(loc="lower left", fontsize=8)
    _chart2.pyplot(fig)
    _notes2.caption(r"How to read this chart: x = true defect rate $P(D)$ on a log scale ($10^{-4}$ = 100 ppm, $10^{-2}$ = 1 %). "
               "y = overkill, the share of the FAIL bin that is good, for your current sensitivity and specificity. "
               "The blue dashed line and dot mark your chosen defect rate. The curve always rises to the left: the rarer the "
               "defect, the more of the FAIL bin is false alarms.")

with tab_yield:
    st.markdown(r"**Binomial:** each of $n$ dies is good with probability $p$, independently. The number of good dies "
                r"per wafer then varies from wafer to wafer. **Poisson:** random point defects land on the wafer at "
                r"density $D$ per $\mathrm{cm}^2$; a die of area $A$ gets on average $\lambda = A D$ defects, and is good "
                "only with zero defects.")
    _chart3, _ctl3, _notes3 = demo_block("03_probability_3")
    c1 = c2 = _ctl3
    n_die = c1.slider(r"Dies per wafer $n$", 10, 1000, 200, step=10, help="Gross dies on one wafer. More dies: a wider absolute spread but a tighter yield %.")
    p_good = c1.slider(r"Die yield $p$", 0.50, 1.00, 0.95, step=0.005, help=r"Probability that one die is good. The spread is largest at $p = 0.5$, zero at $p = 1$.")
    area = c2.slider(r"Die area $A$ ($\mathrm{cm}^2$)", 0.05, 3.0, 0.5, step=0.05, help="Size of one die. Bigger die: catches more defects, lower yield.")
    dens = c2.slider(r"Defect density $D$ ($/\mathrm{cm}^2$)", 0.0, 2.0, 0.4, step=0.05, help=r"Average random killer defects per $\mathrm{cm}^2$ of the process. Higher: lower yield.")
    k = np.arange(0, n_die + 1)
    pmf = stats.binom.pmf(k, n_die, p_good)
    sd = np.sqrt(n_die * p_good * (1 - p_good))
    st.metric(r"Good dies per wafer: mean $\pm$ sd", f"{n_die * p_good:.1f} ± {sd:.2f}",
              help=r"Expected good dies $np$, and the typical wafer-to-wafer variation $\sqrt{np(1-p)}$.")
    if n_die * p_good > 0:
        st.info(f"A normal wafer gives {n_die * p_good:.0f} ± {sd:.1f} good dies. A wafer below "
                f"{n_die * p_good - 3 * sd:.0f} ($\\mu - 3\\sigma$) is unlikely to be pure chance: look for a real excursion.")
    C_ND, C_PG, C_AR, C_DN, C_LM = 0, 1, 2, 3, 4
    S_ND, S_PG = sym("n", "n", C_ND), sym("p", "p", C_PG)
    live_equation(
        rf"P(K=k)=\binom{{{S_ND}}}{{k}}{S_PG}^k(1-{S_PG})^{{{S_ND}-k}},\qquad \mu = {S_ND}{S_PG},\quad "
        rf"\sigma = \sqrt{{{S_ND}{S_PG}(1-{S_PG})}}",
        rf"\mu = {val(n_die, '.0f', C_ND)}\cdot{val(p_good, '.3f', C_PG)} = {n_die * p_good:.1f},\qquad "
        rf"\sigma = \sqrt{{{val(n_die, '.0f', C_ND)}\cdot{val(p_good, '.3f', C_PG)}\cdot{1 - p_good:.3f}}} = {sd:.2f}",
        result=rf"\mu - 3\sigma = {n_die * p_good - 3 * sd:.1f}\ \text{{good dies (alarm level)}}",
        title="Binomial good-die count, drawn in the chart below",
    )
    param_legend([
        (r"n", "gross dies per wafer", f"{n_die}", C_ND),
        (r"p", r"die yield; the peak sits at $\mu = np$ (solid line)", f"{p_good:.3f}", C_PG),
    ])
    st.caption(r"Move **Die yield** $p$ and watch the vermillion $p$ change in the equation and the vermillion $\mu = np$ "
               r"line and $\pm 3\sigma$ band move in the chart.")
    st.markdown(r"**In test terms:** each bar is how often a wafer with $n$ candidate dies ends up with exactly $k$ good dies, "
                r"if every die is good independently with probability $p$.")
    fig, ax = new_figure(rf"Binomial$(n={n_die},\ p={p_good:.3f})$", r"good dies $k$", r"$P(K = k)$")
    lo, hi = max(0, int(n_die * p_good - 5 * sd - 1)), min(n_die, int(n_die * p_good + 5 * sd + 1))
    ax.bar(k[lo:hi + 1], pmf[lo:hi + 1], color="0.6")
    ax.axvline(n_die * p_good, color=PARAM_COLORS[C_PG], lw=2, label=r"$\mu = np$")
    if sd > 0:
        ax.axvspan(n_die * p_good - 3 * sd, n_die * p_good + 3 * sd, color=PARAM_COLORS[C_PG], alpha=0.12,
                   label=r"$\mu \pm 3\sigma$")
    ax.legend(loc="upper left", fontsize=8)
    _chart3.pyplot(fig)
    _notes3.caption(r"How to read this chart: x = number of good dies on a wafer, y = probability of exactly that count. "
               r"The peak sits at $np$ (vermillion line); the shaded band $\mu \pm 3\sigma$ is the wafer-to-wafer spread "
               "you should expect from chance alone.")
    lam = area * dens
    st.metric(r"Poisson yield $e^{-AD}$", f"{np.exp(-lam):.2%}",
              help="Probability that a die has zero defects. Above 90 % is good for a mature process.")
    if np.exp(-lam) < 0.7:
        st.warning(f"Yield {np.exp(-lam):.0%}: $\\lambda = AD = {lam:.2f}$ defects per die on average. Shrink the die or lower $D$.")
    else:
        st.success(f"Yield {np.exp(-lam):.0%}: on average only $\\lambda = {lam:.2f}$ defects per die.")
    S_AR, S_DN, S_LM = sym("A", "A", C_AR), sym("D", "D", C_DN), sym("lam", r"\lambda", C_LM)
    live_equation(
        rf"{S_LM} = {S_AR}\,{S_DN},\qquad P(k) = \frac{{{S_LM}^k e^{{-{S_LM}}}}}{{k!}},\qquad Y = P(0) = e^{{-{S_AR}{S_DN}}}",
        rf"{S_LM} = {val(area, '.2f', C_AR)}\cdot{val(dens, '.2f', C_DN)} = {val(lam, '.3f', C_LM)},\qquad "
        rf"Y = e^{{-{val(lam, '.3f', C_LM)}}}",
        result=rf"Y = {np.exp(-lam):.4f}\ \ ({np.exp(-lam):.2%})".replace("%", r"\%"),
        title="Poisson defects per die, drawn in the chart below",
    )
    param_legend([
        (r"A", r"die area ($\mathrm{cm}^2$)", f"{area:.2f}", C_AR),
        (r"D", r"defect density ($/\mathrm{cm}^2$)", f"{dens:.2f}", C_DN),
        (r"\lambda", "mean defects per die (dotted line); yield is the bar at 0", f"{lam:.3f}", C_LM),
    ])
    st.caption(r"Move **Die area** $A$ or **Defect density** $D$ and watch the orange $\lambda$ change in the equation "
               r"and the orange $\lambda$ line and the yield bar $Y = P(0)$ move in the chart.")
    kk = np.arange(0, 8)
    pk = stats.poisson.pmf(kk, lam)
    st.markdown(r"**In test terms:** each bar is the chance that one die collects $k$ killer defects; the bar at $k = 0$ "
                r"is the die yield $Y = e^{-AD}$.")
    fig2, ax2 = new_figure(rf"Defects per die, Poisson$(\lambda = {lam:.2f})$", r"defects on one die $k$", r"$P(k)$")
    ax2.bar(kk, pk, color=[PARAM_COLORS[6]] + ["0.6"] * (len(kk) - 1))
    ax2.axvline(lam, color=PARAM_COLORS[C_LM], ls=":", lw=2, label=r"$\lambda = AD$")
    ax2.annotate(rf"$Y = e^{{-AD}} = {pk[0]:.3f}$", xy=(0, pk[0]), xytext=(10, -4), textcoords="offset points",
                 color=PARAM_COLORS[6])
    ax2.legend(loc="upper right")
    st.pyplot(fig2)
    st.caption(r"How to read this chart: x = number of defects $k$ on one die, y = probability. The dark-gold bar at 0 is the "
               r"yield $Y$ (dies with no defect); the dotted orange line is the mean $\lambda$. Good: a tall bar at 0 and "
               "tiny bars elsewhere.")

with st.expander("Key takeaways"):
    st.markdown(
        r"""
- Averages of $n$ values become normal with spread $\sigma/\sqrt{n}$ (CLT); skewed data needs bigger $n$.
- Probability = how often. A classifier's output is a probability; a threshold turns it into PASS/FAIL.
- A test's (or model's) FAIL bin can be mostly good dies when fails are rare: always check precision (1 - overkill) with Bayes rule, not just accuracy.
- Sensitivity (recall) controls escapes; specificity controls overkill.
- A test-set score is an average, so it wobbles by about $\sigma/\sqrt{n}$: 4x the test dies halves the wobble.
- Binomial gives wafer-to-wafer spread of good-die counts; Poisson gives yield $Y = e^{-AD}$.
"""
    )
    st.markdown("**Key formula**")
    st.latex(r"\bar X \approx \mathcal{N}\!\left(\mu,\frac{\sigma^2}{n}\right),\qquad Y = e^{-AD}")
    st.markdown("Where $\\bar X$ is the average of $n$ values, $\\mu$ and $\\sigma$ the mean and sd of the source, "
                "$\\mathcal{N}$ a normal distribution (mean, variance); $Y$ the yield, $A$ the die area and $D$ the defect "
                "density. In Bayes rule above, $D$ = die is bad, $D^c$ = die is good, $F$ = the test says FAIL.")
    st.markdown("**Go deeper:** `modules/b0_foundations/m03_probability/lesson.ipynb` (sections 2, 4 and 7).")
module_nav("m03_probability")
