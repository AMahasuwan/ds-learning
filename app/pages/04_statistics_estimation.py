"""m04 Statistics: likelihood surface with the MLE, CI coverage, bootstrap, multiple testing."""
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

# Cheat-sheet diagrams for "The big picture", rendered by scripts/make_m04_bigpicture.py.
BP_ASSETS = Path(__file__).resolve().parents[2] / "modules" / "b0_foundations" / "m04_statistics_estimation" / "assets"


def _bp_figure(key: str, name: str, width: int, caption: str) -> None:
    """One cheat-sheet diagram directly under the text it explains (left edge aligned with it), caption below.
    ``width`` is the PNG width / 1.5 so every diagram shows its text at the same size; it shrinks to fit narrow screens."""
    with st.container(key=f"dsl_chart_{key}"):
        st.image(str(BP_ASSETS / name), width=width)
    st.caption(caption)
page_header("m04_statistics_estimation", "m04 statistics: how good is my guess?")
st.markdown("You never get to measure every die in the lot. You measure some, then guess the rest. "
            "This page is about making that guess well, and knowing how much to trust it. "
            "Turns out that's exactly what training a model is.")

with st.expander("The big picture", expanded=True):
    st.markdown(
        r"""
**At a glance**, the whole story in four steps:
1. **Your sample is a small peek at the whole lot**: the truth is hidden, you only see some dies.
2. **Estimating = picking the number that best explains your data** (that's likelihood, and it's what training does).
3. **Error bars = how much that guess would wobble** if you'd picked a different handful of dies.
4. **Check lots of things at once and some look "real" by pure luck**: like screening 300 tests.
"""
    )
    with step_card("Your sample is a small peek at the whole lot.", 1):
        st.markdown(
            r"""
The lot has a true mean offset and a true spread. You'll never see them: you'd have to test every die.
So you test 40 and work from those. Your 40 dies say the mean is 0.28 mV. The (secret) truth is 0.35 mV.
Not wrong, not perfect. Everything on this page is about living with that gap.
"""
        )
        _bp_figure("bp1", "m04_bp1_sample.png", 740,
                   "Grey bell = the whole lot (hidden, true mean 0.35 mV). Blue ticks = the 40 dies you measured, mean 0.28 mV.")
    with step_card("Estimating = picking the number that best explains your data.", 2):
        st.markdown(
            r"""
Try a guess for the mean, say 1.0 mV. Ask: "if the lot really sat at 1.0, how likely would my 40 readings be?"
That score is the **likelihood**. Try every guess, keep the one that scores best. That's the
**maximum likelihood estimate (MLE)**, and for a bell curve it's just your plain average: 0.28 mV.

Now the ML bit. This is a model with **no features at all**: no inputs, it just fits one number (the mean)
to the data. A real model does the same thing with weights instead of one number. Its prediction for each
die plays the role of the mean (for linear regression, the weighted sum from page 01). And flip the hill upside
down: minus the log-likelihood is the **loss**. So "climb the likelihood hill" = "go down the loss valley" (page 02).
**Training a model = maximising likelihood = minimising loss.** Same thing, three names.
"""
        )
        _bp_figure("bp2", "m04_bp2_likelihood.png", 960,
                   "Same 40 dies, spread held at s = 0.96 mV. Left: the best guess tops the hill at 0.28 mV. Right: flipped, it's the bottom of the loss.")
    with step_card("Error bars = how much your guess would wobble with a different sample.", 3):
        st.markdown(
            r"""
Grab a different 40 dies and you'd get a slightly different average. Do it 20 times and the averages
scatter around the truth. The typical size of that scatter is the **standard error (SE)**, and you can work it
out from one sample: spread divided by $\sqrt{n}$. Here 0.96 / 6.32 = 0.15 mV. Your guess $\pm$ about 2 SE is
the **confidence interval**: a range that catches the truth about 95 % of the time.
In ML this is the error bar on a validation score: "accuracy 92 %, give or take how much?"
"""
        )
        _bp_figure("bp3", "m04_bp3_wobble.png", 780,
                   "Grey = averages of 20 other 40-die samples (0.15 to 0.73 mV). Blue = yours, 0.28 \u00b1 2 SE, which covers the true 0.35.")
    with step_card("Check lots of things at once and some look real by pure luck.", 4):
        st.markdown(
            r"""
Compare lot A with lot B on one test. The **p-value** is "how often would I see a difference this big if
nothing really changed?". Small p (below a cut-off called **alpha**, usually 0.05) and you shout "it shifted!".
But alpha 0.05 means 1 in 20 unchanged tests trips by luck. Run 300 tests and you expect 15 false alarms.
In this run, 20. **FDR** (false discovery rate) corrections like Benjamini-Hochberg (BH) fix that.
ML has the same trap: screen hundreds of candidate features, or try loads of models and keep the best-looking one,
and something always looks great by chance.
"""
        )
        _bp_figure("bp4", "m04_bp4_many_tests.png", 960,
                   "300 tests where nothing changed. 20 flagged at p < 0.05 (15 expected by luck). After BH: 0.")
    st.markdown(
        r"""
A few names you'll see on the page, no stress:
- **$\hat\mu$, $\hat\sigma$** ("mu-hat", "sigma-hat"): the hat just means "our estimate of".
- **$s$ vs $\hat\sigma$**: two ways to compute spread. Divide by $n-1$ ($s$) or by $n$ (the MLE). Only matters for tiny samples.
- **t-interval**: a confidence interval with a wider multiplier than 1.96, for when you have only a few dies.
- **Bootstrap**: no formula for the error bar? Re-pick your own dies at random, recompute, see how it wobbles.
- **Bonferroni**: the strict fix for many tests. Divide alpha by the number of tests.
"""
    )
with st.expander("What is this?", expanded=False):
    st.markdown(
        r"""
Short version: four tabs, one per question you should ask about any estimate.
- **Likelihood:** for every candidate $(\mu, \sigma)$, how probable would your dies be? The top of the hill is the MLE.
- **Confidence-interval coverage:** does a "95 %" interval really catch the truth 95 % of the time? (Spoiler: not with
  $\pm 1.96$ SE and tiny $n$. Use the t-interval.)
- **Bootstrap:** resample your own data with replacement, recompute the statistic, read its spread. Works for medians,
  percentiles, anything.
- **Multiple testing:** test hundreds of parameters at $\alpha = 5\,\%$ and about 5 % of the pure-noise ones "fail" by
  chance. Bonferroni and BH correct for it.

**From ML to the bench (same words).** Fitting a lot's offset mean and sigma, extracting a Weibull lifetime, or trimming
a reference: all *parameter estimation*, the same likelihood and error-bar ideas a model uses for its weights. Tuning a
trim pot until the output fits the measurements best is the MLE. The guard-band you put around the trimmed value is its
confidence interval.
"""
    )
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m04 Statistics: likelihood & estimation", [
        {
            "concept": "Maximum likelihood: maximise the log-likelihood $\\ell(\\theta)$",
            "formula": r"\hat\theta_{\text{MLE}} = \arg\max_\theta \sum_i \log p(x_i \mid \theta)",
            "ds_role": "Model fitting (loss = negative log-likelihood)",
            "ds_detail": "Squared error (m07), log-loss of logistic regression (m09), GLMs (m10) and neural-net cross-entropy (m06, Block 5) are all negative log-likelihoods minimised in m05.",
            "elec": "WS → FT fail model and reliability lifetime fits",
            "elec_detail": "Logistic regression on WS parametrics for FT pass/fail; Weibull/lognormal fits to HTOL, burn-in or EM failure times, then lifetime at use via an acceleration model. *Pitfall:* survivors are censored and must enter the likelihood; a training likelihood that keeps rising can mean overfitting - judge on held-out lots.",
        },
        {
            "concept": "t confidence interval for a mean",
            "formula": r"\bar x \pm t_{0.975,\,n-1}\,\frac{s}{\sqrt{n}}",
            "ds_role": "Uncertainty quantification",
            "ds_detail": "Error bars on estimates and coefficients (m07, m10), on model metrics across folds/lots, and the frequentist contrast to Bayesian intervals (m26).",
            "elec": "Characterisation summaries and guard-banding",
            "elec_detail": "Data: one row per part per parameter, plus lot and temperature. Report datasheet typicals with t-intervals when $n$ is small; repeats on a golden unit give $s$ for a guard-band (e.g. a few $\\sigma_{meas}$). *Pitfall:* 3 lots are not $n$ independent draws, and 5 repeats give a very uncertain $\\sigma$.",
        },
        {
            "concept": "Bootstrap: resample with replacement, recompute $\\hat\\theta^*$",
            "formula": r"\text{CI} = \left[\hat\theta^*_{(2.5\%)},\ \hat\theta^*_{(97.5\%)}\right]",
            "ds_role": "Uncertainty quantification",
            "ds_detail": "Intervals for any statistic without a formula; the same resampling idea powers bagging and random forests (m16).",
            "elec": "Cpk and tail-percentile lower bounds",
            "elec_detail": "Resample dies, recompute Cpk or the 99th percentile of leakage, report the lower bound (e.g. Cpk 1.4, lower bound 1.2) against the customer requirement. *Pitfall:* if lots differ, resample whole lots (block bootstrap).",
        },
        {
            "concept": "p-values and Benjamini-Hochberg FDR control",
            "formula": r"p_{(k)} \le \frac{k}{m}\,\alpha",
            "ds_role": "Hypothesis testing & feature screening",
            "ds_detail": "Used to screen many candidate features before modelling and to compare models/groups without false discoveries (feature selection before m08, m15-m17).",
            "elec": "Lot-to-lot / before-after change across hundreds of tests",
            "elec_detail": "Run a t-test on each of $m$ parametric tests after a process, probe-card or program change; with $m=300$, $\\alpha=0.05$ about 15 shift by chance. BH gives a short trustworthy list. *Pitfall:* with large $n$ tiny harmless shifts are significant - check shift size vs test limits.",
        },
    ])
    st.markdown(
        r"""
#### Try it on your own data
1. From the parquet (one row per die), choose a parametric column and drop its NaN values. Keep the final retest result for each die.
2. Compute a t-interval for the mean of each lot, and a bootstrap interval for the 99th percentile or for Cpk
   (resample by lot if the lots differ).
3. For two lots (or before/after a change), run `scipy.stats.ttest_ind` on every test column, then apply
   `scipy.stats.false_discovery_control` and list the tests with an adjusted $p \le \alpha$.
4. Read the flagged tests next to their shift in units of $\sigma$ and their distance to the test limits.
#### When NOT to use it
- You have strong prior knowledge (e.g. previous lots) and few new parts: use Bayesian estimation (m26).
- The data are a time series, e.g. tester drift over a shift: use time-series models (m28 ARIMA, m29 Kalman filter).
- The goal is predicting pass/fail for each die, not estimating a parameter: use classification models (m09, m15-m17).
"""
    )
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(
        r"""
- Uncertainty quantification: clinical trials report confidence intervals for a treatment effect.
- Hypothesis testing: web A/B tests with many metrics need false-discovery control.
- Feature screening: Benjamini-Hochberg was developed for large-scale testing such as thousands of genes.
"""
    )
with st.expander("How to use this page"):
    st.markdown(
        r"""
1. **Likelihood tab:** set $n = 3$. The bright hill is wide and the star (MLE) can land far from the white dot
   (the truth), because 3 dies say very little. Now set $n = 500$: the hill shrinks to a small spot sitting on the
   dot. **→ in ML this means** with only a few training rows the fitted weights are shaky. More data pins them down.
2. **CI coverage tab:** set $n = 2$. The t-interval still covers about 95 %, the z-interval far less. With 2 dies
   the spread $s$ is a wild guess, so t uses a much bigger multiplier ($t_{0.975,1} = 12.7$ instead of 1.96).
   Raise $n$ to 100 and both land near 95 %. **→ in ML this means** an error bar on a score from just a few lots
   has to be a lot wider than the textbook $\pm 1.96$ SE.
3. Same tab, pick *exponential (skewed)* with $n = 5$. Even the t-interval drops below 95 %, because it assumes
   bell-shaped data. **→ in ML this means** formula error bars quietly assume nice bell-shaped errors. For skewed
   metrics, bootstrap instead.
4. **Bootstrap tab:** switch the statistic from median to std, then 90th percentile. The interval gets wider
   relative to the value: tails are harder to pin down. Raise $n$ and every interval tightens. **→ in ML this means**
   tail metrics (worst-case error, escape rate) need far more data than averages.
5. **Multiple testing tab:** set real shifts to 0. The *none* row still flags about $\alpha m$ tests, while
   Bonferroni and BH flag about 0. **→ in ML this means** screening hundreds of candidate features by p-value always
   turns up a few "important" ones by luck. Correct for it (BH), or check them on held-out lots.
"""
    )

tab_ll, tab_ci, tab_boot, tab_mt = st.tabs(["Likelihood surface", "Confidence-interval coverage", "Bootstrap", "Multiple testing"])

with tab_ll:
    st.markdown(r"Offset voltages of $n$ dies, drawn from a bell curve $\mathcal{N}(\mu, \sigma^2)$. Heads-up: this model has "
                r"**no features**. No inputs, it just fits two numbers (mean $\mu$ and spread $\sigma$) to the data. The colour "
                r"shows the log-likelihood $\ell(\mu, \sigma)$ of every $(\mu, \sigma)$ pair: how well that guess explains your dies. "
                r"The star is the MLE ($\hat\mu = \bar x$, $\hat\sigma$ dividing by $n$). A real model climbs the same kind of hill "
                r"over its weights, and minus this hill is its loss. More data makes the hill narrower.")
    _chart1, _ctl1, _notes1 = demo_block("04_statistics_estimation_1")
    c1 = c2 = _ctl1
    n = c1.slider(r"Sample size $n$", 3, 500, 40,
                  help="Number of parts measured. More parts: narrower likelihood hill, MLE closer to the truth.")
    mu_t = c1.slider(r"True $\mu$ (mV)", -2.0, 2.0, 0.35, step=0.05,
                     help="The real (normally hidden) mean offset of the lot. Moves the white dot left/right.")
    sd_t = c2.slider(r"True $\sigma$ (mV)", 0.2, 3.0, 1.2, step=0.1,
                     help=r"The real spread of the lot. Larger $\sigma$: noisier data, wider hill.")
    seed = c2.number_input("Seed", value=0, step=1, key="ll_seed",
                           help="Random-generator start: a different seed = a different sample of n parts from the same lot.")
    x = np.random.default_rng(int(seed)).normal(mu_t, sd_t, n)
    mu_hat, sd_hat = x.mean(), x.std(ddof=0)
    mus = np.linspace(mu_hat - 4 * sd_hat / np.sqrt(n) - 0.2, mu_hat + 4 * sd_hat / np.sqrt(n) + 0.2, 120)
    sds = np.linspace(max(0.05, sd_hat * 0.5), sd_hat * 1.8, 120)
    M, S = np.meshgrid(mus, sds)
    ss = np.sum(x**2) - 2 * M * np.sum(x) + n * M**2
    LL = -0.5 * n * np.log(2 * np.pi * S**2) - ss / (2 * S**2)
    m1, m2, m3 = st.columns(3)
    m1.metric(r"MLE $\hat\mu$", f"{mu_hat:.4f}", help=r"Best-fit mean = the sample average $\bar x$.")
    m2.metric(r"MLE $\hat\sigma$ ($1/n$)", f"{sd_hat:.4f}",
              help=r"Best-fit sd, dividing by $n$. Slightly too small on average (biased low), noticeably for small $n$.")
    m3.metric(r"unbiased $s$ ($1/(n-1)$)", f"{x.std(ddof=1):.4f}",
              help=r"The usual sample sd, dividing by $n-1$. Its square is correct on average (unbiased).")
    st.caption(r"What the numbers mean: compare $\hat\mu$ with the true $\mu$ and the two sigmas with the true $\sigma$. "
               r"The gap between the $1/n$ and $1/(n-1)$ versions is a factor $\sqrt{n/(n-1)}$: large at $n = 3$, negligible at $n = 500$.")
    se_mu = x.std(ddof=1) / np.sqrt(n)
    z_mu = abs(mu_hat - mu_t) / se_mu
    if z_mu < 2:
        st.success(rf"MLE $\hat\mu$ is {z_mu:.1f} standard errors from the truth: a normal, honest estimate.")
    else:
        st.warning(rf"MLE $\hat\mu$ is {z_mu:.1f} standard errors from the truth: an unlucky sample (happens ~5 % of the time).")
    st.info(rf"With $n = {n}$, the standard error of $\hat\mu$ is $s/\sqrt{{n}} = {se_mu:.3f}$ mV: quadruple $n$ to halve it.")
    if n < 10:
        st.warning(rf"$n = {n}$: the $1/n$ $\hat\sigma$ is {1 - np.sqrt((n - 1) / n):.0%} smaller than $s$. "
                   r"Use the $1/(n-1)$ version for small samples.")
    C_MH, C_SH, C_N = 0, 1, 2
    ss_hat = float(np.sum((x - mu_hat) ** 2))
    ll_hat = -0.5 * n * np.log(2 * np.pi * sd_hat ** 2) - ss_hat / (2 * sd_hat ** 2)
    ss_true = float(np.sum((x - mu_t) ** 2))
    ll_true = -0.5 * n * np.log(2 * np.pi * sd_t ** 2) - ss_true / (2 * sd_t ** 2)
    S_MH, S_SH, S_NN = sym("muhat", r"\hat\mu", C_MH), sym("sighat", r"\hat\sigma", C_SH), sym("n", "n", C_N)
    live_equation(
        rf"\ell({S_MH},{S_SH}) = -\frac{{{S_NN}}}{{2}}\log(2\pi{S_SH}^2) - \frac{{\sum_i (x_i-{S_MH})^2}}{{2{S_SH}^2}},"
        rf"\qquad {S_MH} = \bar x,\quad {S_SH} = \sqrt{{\tfrac{{1}}{{{S_NN}}}\textstyle\sum_i (x_i-\bar x)^2}}",
        rf"\ell = -\frac{{{val(n, '.0f', C_N)}}}{{2}}\log(2\pi\cdot{val(sd_hat, '.4f', C_SH)}^2) - "
        rf"\frac{{{ss_hat:.3f}}}{{2\cdot{val(sd_hat, '.4f', C_SH)}^2}},\qquad {S_MH} = {val(mu_hat, '.4f', C_MH)}",
        result=rf"\ell(\hat\mu,\hat\sigma) = {ll_hat:.2f}\ \ \ge\ \ \ell(\mu_{{true}},\sigma_{{true}}) = "
               rf"\ell({mu_t:.2f},{sd_t:.2f}) = {ll_true:.2f}",
        title="Log-likelihood at the top of the hill (star) and at the truth (white dot)",
    )
    param_legend([
        (r"\hat\mu", "MLE mean (vertical line through the star)", f"{mu_hat:.4f}", C_MH),
        (r"\hat\sigma", "MLE sd, divide by n (horizontal line through the star)", f"{sd_hat:.4f}", C_SH),
        (r"n", "number of parts in the sum", f"{n}", C_N),
    ])
    st.caption(r"Move **True** $\mu$ and watch the blue $\hat\mu$ change in the equation and the blue line and star move "
               r"in the chart; move **Sample size** $n$ and the green $n$ grows while the hill shrinks.")
    st.markdown(r"**In test terms:** each candidate point $(\mu, \sigma)$ is a guess of a lot's true offset mean and spread; "
                r"the brightness is how well that guess explains the $n$ measured dies, and the star is the best guess.")
    fig, ax = new_figure(r"Normal log-likelihood $\ell(\mu, \sigma)$", r"$\mu$ (mV)", r"$\sigma$ (mV)")
    cs = ax.contourf(M, S, np.maximum(LL, LL.max() - 30), levels=30, cmap="viridis")
    fig.colorbar(cs, ax=ax, label=r"log-likelihood $\ell$")
    ax.axvline(mu_hat, color=PARAM_COLORS[C_MH], lw=1.5)
    ax.axhline(sd_hat, color=PARAM_COLORS[C_SH], lw=1.5)
    ax.plot(mu_hat, sd_hat, "*", color="r", mec="k", ms=16, label=r"MLE $(\hat\mu, \hat\sigma)$")
    ax.plot(mu_t, sd_t, "wo", ms=8, label="true")
    ax.annotate(r"$\hat\mu$", xy=(mu_hat, sds[-1]), xytext=(4, -14), textcoords="offset points",
                color=PARAM_COLORS[C_MH], fontsize=12, bbox=dict(fc="w", ec="none", alpha=0.7))
    ax.annotate(r"$\hat\sigma$", xy=(mus[0], sd_hat), xytext=(4, 4), textcoords="offset points",
                color=PARAM_COLORS[C_SH], fontsize=12, bbox=dict(fc="w", ec="none", alpha=0.7))
    ax.legend()
    _chart1.pyplot(fig)
    _notes1.caption(r"How to read this chart: each point is a candidate $(\mu, \sigma)$. Colour = log-likelihood, how well that "
               "candidate explains the data (yellow = best, dark = poor; values more than 30 below the top are clipped). "
               r"The red star is the top of the hill (MLE), on the blue $\hat\mu$ and vermillion $\hat\sigma$ lines; the white "
               "dot is the truth. Note the axis range follows the data, "
               "so watch the tick values: a small bright spot means a precise estimate.")

with tab_ci:
    st.markdown(r"Quick refresher: the **standard error** (SE) $= s/\sqrt{n}$ is how much your average would wobble from one "
                r"sample to the next, and a 95 % interval is roughly the average $\pm$ 2 SE. Here we repeat the experiment "
                r"5000 times and count how often the interval really catches the true mean. With small $n$ the z-interval "
                r"($\pm 1.96$ SE) is too narrow; the t-interval keeps 95 %. In ML, this is the error bar you put on a "
                r"validation score across a few lots.")
    _chart2, _ctl2, _notes2 = demo_block("04_statistics_estimation_2")
    c1 = c2 = _ctl2
    n_ci = c1.slider(r"Sample size $n$", 2, 100, 5, key="ci_n",
                     help=r"Parts per experiment. Small $n$: $s$ is noisy, so the z-interval under-covers. Large $n$: t and z agree.")
    i_probe = c2.slider(r"Experiment $i$ to write out", 0, 49, 0, key="ci_probe",
                        help="Which of the 50 drawn intervals is computed in full in the live equation and drawn thick on the chart.")
    source = c2.selectbox("Population", ["normal", "exponential (skewed)"],
                          help="Where the parts come from. Both have true mean 1.0. The skewed one breaks the normal assumption.")
    reps = 5000
    g = np.random.default_rng(1)
    data = g.normal(1.0, 1.0, (reps, n_ci)) if source == "normal" else g.exponential(1.0, (reps, n_ci))
    m, s = data.mean(axis=1), data.std(axis=1, ddof=1)
    se = s / np.sqrt(n_ci)
    tcrit = stats.t.ppf(0.975, n_ci - 1)
    cov_t = np.mean(np.abs(m - 1.0) <= tcrit * se)
    cov_z = np.mean(np.abs(m - 1.0) <= 1.96 * se)
    a, b = st.columns(2)
    a.metric("t-interval coverage", f"{cov_t:.1%}",
             help=rf"Share of {reps} experiments whose $\bar x \pm t\cdot SE$ contains 1.0. Target: 95 %. $t = {tcrit:.2f}$ here.")
    b.metric("z-interval coverage", f"{cov_z:.1%}", help=r"Same with $\bar x \pm 1.96\cdot SE$. Target: 95 %.")
    st.caption("What the numbers mean: a correct 95 % interval covers 95 % of the time (94-96 % here is just simulation noise). "
               "Below ~93 % means the interval is too narrow and over-confident.")
    if cov_z < 0.93:
        st.warning(f"The z-interval covers only {cov_z:.1%}: with $n = {n_ci}$ it is over-confident. "
                   f"Use $t = {tcrit:.2f}$ instead of $1.96$.")
    else:
        st.success(f"With $n = {n_ci}$, z ({cov_z:.1%}) and t ({cov_t:.1%}) both cover about 95 %: "
                   f"$t = {tcrit:.2f}$, close to $1.96$.")
    if cov_t < 0.93:
        st.warning(f"Even the t-interval covers only {cov_t:.1%}: the population is skewed, so the normal assumption fails. "
                   "Use more data or the bootstrap.")
    C_XB, C_T, C_S, C_PR = 0, 4, 2, 3
    xb_i, s_i, se_i = float(m[i_probe]), float(s[i_probe]), float(se[i_probe])
    lo_i, hi_i = xb_i - tcrit * se_i, xb_i + tcrit * se_i
    hit_i = lo_i <= 1.0 <= hi_i
    S_XB, S_T, S_S = sym("xbar", r"\bar x", C_XB), sym("t", r"t_{0.975,\,n-1}", C_T), sym("s", "s", C_S)
    live_equation(
        rf"\text{{CI}} = {S_XB} \pm {S_T}\,\frac{{{S_S}}}{{\sqrt{{n}}}}",
        rf"\text{{CI}}_{{{i_probe}}} = {val(xb_i, '.3f', C_XB)} \pm {val(tcrit, '.3f', C_T)}\cdot"
        rf"\frac{{{val(s_i, '.3f', C_S)}}}{{\sqrt{{{n_ci}}}}} = {val(xb_i, '.3f', C_XB)} \pm {tcrit * se_i:.3f}",
        result=rf"[{lo_i:.3f},\ {hi_i:.3f}]\ " + (r"\ni 1.0\ \text{(hit)}" if hit_i else r"\not\ni 1.0\ \text{(miss)}"),
        title="One experiment's 95 % t-interval (thick purple bar on the chart)",
    )
    param_legend([
        (r"\bar x", "sample mean of experiment i (dot)", f"{xb_i:.3f}", C_XB),
        (r"t_{0.975,\,n-1}", "t multiplier; sets the bar half-length with s", f"{tcrit:.3f}", C_T),
        (r"s", "sample sd of experiment i", f"{s_i:.3f}", C_S),
    ])
    st.caption(r"Move **Sample size** $n$ and watch the orange $t$ shrink towards 1.96 in the equation and every bar shorten "
               r"in the chart; move experiment $i$ to move the purple bar and its blue $\bar x$ dot.")
    st.markdown(r"**In test terms:** each bar is one characterisation run of $n$ parts and its 95 % interval for the mean; "
                r"red bars are runs whose reported interval would have missed the true value.")
    fig, ax = new_figure("First 50 intervals (red = missed the true mean)", r"experiment $i$", r"$\bar x \pm t\,s/\sqrt{n}$")
    for i in range(50):
        hit = abs(m[i] - 1.0) <= tcrit * se[i]
        ax.plot([i, i], [m[i] - tcrit * se[i], m[i] + tcrit * se[i]], color="0.55" if hit else "red")
    ax.plot([i_probe, i_probe], [lo_i, hi_i], color=PARAM_COLORS[C_PR], lw=4)
    ax.plot([i_probe], [xb_i], "o", color=PARAM_COLORS[C_XB], ms=8)
    ax.annotate(rf"$\bar x \pm {tcrit:.2f}\,s/\sqrt{{n}}$", xy=(i_probe, hi_i), xytext=(6, 4),
                textcoords="offset points", color=PARAM_COLORS[C_PR])
    ax.axhline(1.0, color="k", ls="--")
    _chart2.pyplot(fig)
    _notes2.caption(r"How to read this chart: each vertical bar is one experiment's 95 % t-interval $\bar x \pm t\,s/\sqrt{n}$. "
               "The dashed line is the true mean 1.0. Grey bars cross it (a hit), red bars miss it; the thick purple bar is "
               r"experiment $i$ from the live equation. Expect about 2-3 red bars out of 50. "
               r"Bar lengths vary because each experiment has its own $s$.")

with tab_boot:
    st.markdown(r"Leakage currents (log-normal, so skewed). No neat SE formula for a median or a percentile? No problem: "
                r"re-pick $n$ dies from your own sample at random (the same die can come up twice), recompute the statistic, "
                r"do it $B$ times, and read the middle 95 % of the results. In ML, random forests (m16) use exactly this "
                r"resampling trick to grow each tree on a different set of rows.")
    _chart3, _ctl3, _notes3 = demo_block("04_statistics_estimation_3")
    c1 = c2 = _ctl3
    n_b = c1.slider(r"Sample size $n$", 10, 500, 60, key="b_n",
                    help="Number of leakage measurements. More data: narrower bootstrap distribution and CI.")
    stat_name = c1.selectbox("Statistic", ["median", "mean", "90th percentile", "std"],
                             help="The number we want a confidence interval for. Tail statistics (90th percentile, std) are noisier.")
    B = c2.slider(r"Bootstrap resamples $B$", 200, 10000, 2000, step=200,
                  help="How many resampled data sets. More: smoother histogram and stabler CI ends. It does not add information.")
    seed_b = c2.number_input("Seed", value=0, step=1, key="b_seed",
                             help="Random-generator start for both the data and the resampling.")
    g = np.random.default_rng(int(seed_b))
    leak = g.lognormal(np.log(5.0), 0.6, n_b)
    fns = {"median": lambda a: np.median(a, axis=-1), "mean": lambda a: np.mean(a, axis=-1),
           "90th percentile": lambda a: np.percentile(a, 90, axis=-1), "std": lambda a: np.std(a, axis=-1, ddof=1)}
    f = fns[stat_name]
    boot = f(leak[g.integers(0, n_b, size=(B, n_b))])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    m1, m2, m3 = st.columns(3)
    m1.metric(f"sample {stat_name} (nA)", f"{float(f(leak)):.3f}", help="The statistic computed once on the real sample.")
    m2.metric("bootstrap SE", f"{boot.std(ddof=1):.3f}", help="Standard error: the sd of the statistic across resamples (its uncertainty).")
    m3.metric("95 % CI", f"{lo:.3f} .. {hi:.3f}", help="2.5th to 97.5th percentile of the bootstrap values.")
    st.caption("What the numbers mean: a small SE relative to the statistic means a precise estimate. "
               "The CI is the range of plausible true values.")
    stat_val = float(f(leak))
    rel_w = (hi - lo) / stat_val if stat_val > 0 else np.nan
    if rel_w > 0.5:
        st.warning(f"The 95 % CI is {rel_w:.0%} of the estimate wide: too uncertain for a spec decision. Collect more parts.")
    else:
        st.success(f"The 95 % CI is {rel_w:.0%} of the estimate wide.")
    if B < 1000:
        st.info(f"$B = {B}$ resamples: CI ends can wobble between seeds. $B \\ge 2000$ is a safe default.")
    C_TH, C_LO, C_HI, C_SE = 0, 1, 2, 4
    se_b = float(boot.std(ddof=1))
    S_TH = sym("theta", r"\hat\theta", C_TH)
    S_LO, S_HI = sym("lo", r"\hat\theta^*_{(2.5\%)}", C_LO), sym("hi", r"\hat\theta^*_{(97.5\%)}", C_HI)
    S_SEB = sym("se", r"\mathrm{SE}^*", C_SE)
    live_equation(
        rf"\hat\theta^*_b = \text{{{stat_name}}}(x^*_b),\ b = 1..B,\qquad \text{{CI}}_{{95}} = \left[{S_LO},\ {S_HI}\right],"
        rf"\qquad {S_SEB} = \mathrm{{sd}}(\hat\theta^*_1, \dots, \hat\theta^*_B)",
        rf"{S_TH} = {val(stat_val, '.3f', C_TH)},\qquad \text{{CI}}_{{95}} = \left[{val(lo, '.3f', C_LO)},\ "
        rf"{val(hi, '.3f', C_HI)}\right],\qquad {S_SEB} = {val(se_b, '.3f', C_SE)}\quad (B = {B},\ n = {n_b})",
        result=rf"\text{{relative width}} = \frac{{{hi:.3f} - {lo:.3f}}}{{{stat_val:.3f}}} = {rel_w:.3f}",
        title="Percentile bootstrap CI, drawn in the chart below",
    )
    param_legend([
        (r"\hat\theta", "statistic on the real sample (solid line)", f"{stat_val:.3f}", C_TH),
        (r"\hat\theta^*_{(2.5\%)}", "lower CI end (dashed)", f"{lo:.3f}", C_LO),
        (r"\hat\theta^*_{(97.5\%)}", "upper CI end (dashed)", f"{hi:.3f}", C_HI),
        (r"\mathrm{SE}^*", r"bootstrap standard error (arrow $\pm$ SE)", f"{se_b:.3f}", C_SE),
    ])
    st.caption(r"Move **Sample size** $n$ and watch the vermillion and green CI ends close in the equation and the "
               r"dashed lines move together in the chart; the orange $\mathrm{SE}^*$ arrow shrinks with them.")
    st.markdown(r"**In test terms:** the sample is $n$ dies' leakage readings (nA); each count in the histogram is the statistic "
                r"recomputed on one resampled set of dies, so the dashed lines are its confidence interval.")
    fig, ax = new_figure(f"Bootstrap distribution of the {stat_name}", r"$\hat\theta^*$ (nA)", "count")
    ax.hist(boot, bins=50, color="0.65")
    ax.axvline(stat_val, color=PARAM_COLORS[C_TH], lw=2, label=r"$\hat\theta$")
    ax.axvline(lo, color=PARAM_COLORS[C_LO], ls="--", lw=2, label=r"$\hat\theta^*_{(2.5\%)}$")
    ax.axvline(hi, color=PARAM_COLORS[C_HI], ls="--", lw=2, label=r"$\hat\theta^*_{(97.5\%)}$")
    y_se = ax.get_ylim()[1] * 0.9
    ax.annotate("", xy=(stat_val - se_b, y_se), xytext=(stat_val + se_b, y_se),
                arrowprops=dict(arrowstyle="<->", color=PARAM_COLORS[C_SE], lw=2))
    ax.text(stat_val + se_b, y_se, r"  $\pm\mathrm{SE}^*$", color=PARAM_COLORS[C_SE], va="center")
    ax.legend(loc="upper left", fontsize=8)
    _chart3.pyplot(fig)
    _notes3.caption(r"How to read this chart: each bar counts how many of the $B$ resamples gave that value of the statistic. "
               "The dashed lines are the 95 % CI ends. A narrow histogram = a precise estimate. A lumpy or skewed shape "
               "is normal for medians and percentiles of small samples.")

with tab_mt:
    st.markdown(r"Compare two lots (30 parts each) on $m$ parametric tests. Some tests really shifted, the rest are pure noise. "
                r"Each test gets a **p-value**: how often you'd see a gap this big if nothing had changed. Flag it when "
                r"$p < \alpha$ (your accepted false-alarm rate per test). Then compare three rules: no correction, Bonferroni "
                r"(divide $\alpha$ by $m$) and Benjamini-Hochberg, which controls the **FDR** (false discovery rate: the share of "
                r"flags that are false alarms). In ML, the same trap is screening hundreds of candidate features, or trying "
                r"many models and keeping the best-looking one: something always wins by luck.")
    _chart4, _ctl4, _notes4 = demo_block("04_statistics_estimation_4")
    c1 = c2 = _ctl4
    m_tests = c1.slider(r"Number of parameters tested $m$", 10, 1000, 200, step=10,
                        help="How many test parameters are compared between two lots (30 parts each). More tests: more chance false alarms.")
    n_real = c1.slider("Parameters with a real shift", 0, 100, 20,
                       help=r"How many of them truly shifted. The rest are pure noise. (Capped at $m$.)")
    effect = c2.slider(r"Real shift (in $\sigma$)", 0.0, 2.0, 0.8, step=0.1,
                       help="Size of the real shift. Bigger: easier to detect. At 0 the 'real' ones are noise too.")
    alpha = c2.select_slider(r"$\alpha$", options=[0.01, 0.05, 0.10], value=0.05,
                             help="Significance level: the false-alarm rate you accept per test (no correction) "
                                  "or for the whole family (Bonferroni) or among flags (BH). Smaller: fewer false alarms, fewer detections.")
    n_real = min(n_real, m_tests)
    g = np.random.default_rng(3)
    a_ = g.normal(size=(m_tests, 30))
    b_ = g.normal(size=(m_tests, 30)) + np.where(np.arange(m_tests) < n_real, effect, 0.0)[:, None]
    pv = stats.ttest_ind(a_, b_, axis=1, equal_var=False).pvalue
    real = np.arange(m_tests) < n_real
    rules = {"none": pv < alpha, "Bonferroni": pv < alpha / m_tests, "BH (FDR)": stats.false_discovery_control(pv) <= alpha}
    rows = [{"rule": k, "flagged": int(v.sum()), "true positives": int(v[real].sum()), "false alarms": int(v[~real].sum())}
            for k, v in rules.items()]
    st.table(rows)
    fwer = 1 - (1 - alpha) ** (m_tests - n_real)
    st.caption(rf"Chance of at least one false alarm without correction: $1 - (1 - \alpha)^{{m - m_{{real}}}} = "
               rf"1 - (1 - {alpha:g})^{{{m_tests - n_real}}} = {100 * fwer:.1f}\,\%$")
    st.caption(r"How to read this table: one row per rule. 'flagged' = parameters called significant; 'true positives' = "
               "flagged ones that really shifted (max = the real-shift count); 'false alarms' = flagged noise parameters. "
               r"none: flag if $p < \alpha$. Bonferroni: $p < \alpha / m$ (very strict). BH: controls the share of false alarms "
               "among the flags. Good: many true positives and few false alarms.")
    C_AL, C_BO, C_BH, C_M = 0, 1, 2, 4
    p_sorted = np.sort(pv)
    ranks = np.arange(1, m_tests + 1)
    below = np.nonzero(p_sorted <= ranks * alpha / m_tests)[0]
    k_bh = int(below[-1] + 1) if below.size else 0
    S_AL, S_M = sym("alpha", r"\alpha", C_AL), sym("m", "m", C_M)
    live_equation(
        rf"\text{{none: }} p_j < {S_AL},\qquad \text{{Bonferroni: }} p_j < \frac{{{S_AL}}}{{{S_M}}},\qquad "
        rf"\text{{BH: flag the }} k \text{{ smallest, }} k = \max\{{k : p_{{(k)}} \le \tfrac{{k}}{{{S_M}}}{S_AL}\}}",
        rf"p_j < {val(alpha, 'g', C_AL)},\qquad p_j < \frac{{{val(alpha, 'g', C_AL)}}}{{{val(m_tests, '.0f', C_M)}}} = "
        rf"{val(alpha / m_tests, '.2e', C_BO)},\qquad k = {k_bh}\ \Rightarrow\ p_{{(k)}} \le "
        + (rf"\tfrac{{{k_bh}}}{{{m_tests}}}\cdot{alpha:g} = {val(k_bh * alpha / m_tests, '.2e', C_BH)}" if k_bh else r"\text{(none)}"),
        result=rf"\text{{flagged: none}} = {int(rules['none'].sum())},\ \ \text{{Bonferroni}} = {int(rules['Bonferroni'].sum())},"
               rf"\ \ \text{{BH}} = {int(rules['BH (FDR)'].sum())}",
        title="Decision rules: the three threshold lines in the chart below",
    )
    param_legend([
        (r"\alpha", "per-test level (no correction): flat line", f"{alpha:g}", C_AL),
        (r"\alpha/m", "Bonferroni threshold: lower flat line", f"{alpha / m_tests:.2e}", C_BO),
        (r"k\alpha/m", "BH line, rising with rank k", rf"k = {k_bh}", C_BH),
        (r"m", "number of parameters tested", f"{m_tests}", C_M),
    ])
    st.caption(r"Move $\alpha$ and watch the blue $\alpha$ change in the equation and all three threshold lines shift in "
               r"the chart; raise $m$ and the vermillion Bonferroni line $\alpha/m$ drops.")
    st.markdown(r"**In test terms:** each dot is one parametric test compared between two lots, sorted by its p-value; "
                r"dots below a threshold line are the tests that rule would report as shifted.")
    fig, ax = new_figure(r"Sorted p-values $p_{(k)}$ against the three thresholds", r"rank $k$", r"$p_{(k)}$")
    sorted_real = real[np.argsort(pv)]
    ax.semilogy(ranks[~sorted_real], p_sorted[~sorted_real], ".", color="0.6", label="noise parameter")
    ax.semilogy(ranks[sorted_real], p_sorted[sorted_real], ".", color="k", label="real shift")
    ax.axhline(alpha, color=PARAM_COLORS[C_AL], lw=2, label=r"$\alpha$")
    ax.axhline(alpha / m_tests, color=PARAM_COLORS[C_BO], lw=2, label=r"$\alpha/m$")
    ax.semilogy(ranks, ranks * alpha / m_tests, "--", color=PARAM_COLORS[C_BH], lw=2, label=r"BH: $k\alpha/m$")
    if k_bh:
        ax.axvline(k_bh, color=PARAM_COLORS[C_BH], lw=0.8, ls=":")
    ax.set_xlim(0, min(m_tests, max(3 * max(k_bh, n_real), 30)))
    ax.legend(loc="lower right", fontsize=8)
    _chart4.pyplot(fig)
    _notes4.caption(r"How to read this chart: x = rank $k$ of each p-value after sorting (smallest first, zoomed to the first ranks), "
               r"y = p-value on a log scale. A point is flagged by a rule when it lies below that rule's line: blue $\alpha$ "
               r"(no correction), vermillion $\alpha/m$ (Bonferroni), green dashed $k\alpha/m$ (BH, up to the dotted rank $k$).")
    fa = {r["rule"]: r["false alarms"] for r in rows}
    tp = {r["rule"]: r["true positives"] for r in rows}
    st.warning(f"Without correction, {fa['none']} of {m_tests - n_real} noise parameters were flagged "
               f"(expected about $\\alpha \\times {m_tests - n_real} = {alpha * (m_tests - n_real):.0f}$). Each would send you chasing a non-existent shift.")
    if n_real > 0:
        st.info(f"Of {n_real} real shifts: Bonferroni found {tp['Bonferroni']}, BH found {tp['BH (FDR)']}. "
                "BH usually finds more real shifts for a small cost in false alarms.")
        if tp["BH (FDR)"] < 0.5 * n_real:
            st.info("Less than half the real shifts were found: the shift is small for 30 parts per lot. Larger shifts or more parts help.")

with st.expander("Key takeaways"):
    st.markdown(
        r"""
- The MLE picks the parameter values that make the observed data most probable; more data = narrower likelihood hill.
- Divide by $n-1$ for an unbiased variance; the MLE ($1/n$) is slightly low for small samples.
- A 95 % CI should cover the truth 95 % of the time: use $t$, not $z$, for small $n$, and beware skewed data.
- The bootstrap gives a CI for any statistic by resampling your own data.
- Testing many parameters guarantees chance "hits": correct with Bonferroni or BH.
"""
    )
    st.markdown("**Key formula**")
    st.latex(r"\ell(\mu,\sigma)=-\frac{n}{2}\log(2\pi\sigma^2)-\frac{\sum_i (x_i-\mu)^2}{2\sigma^2},\qquad \bar x \pm t_{0.975,\,n-1}\frac{s}{\sqrt n}")
    st.markdown("Where $\\ell$ is the log-likelihood, $x_i$ the $n$ measured offsets, $\\mu$ and $\\sigma$ the candidate mean and sd; "
                "$\\bar x$ the sample mean, $s$ the sample sd (divide by $n-1$), $t_{0.975,n-1}$ the t-distribution multiplier for 95 % "
                "with $n-1$ degrees of freedom, and $s/\\sqrt n$ the standard error.")
    st.markdown("**Go deeper:** `modules/b0_foundations/m04_statistics_estimation/lesson.ipynb` (sections 2, 3, 6, 7 and 8).")
module_nav("m04_statistics_estimation")
