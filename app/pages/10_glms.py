"""m10 GLM explorer: pick a family and link, see the fit, residuals, deviance and the effect of overdispersion."""
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import streamlit as st
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import module_nav, page_header  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import new_figure, use_style  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402

page_header("m10_glms", "m10 Generalised linear model explorer")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "Ordinary linear regression assumes the answer is a number that can be anything, with the same bell-shaped "
        "noise everywhere. Many test-floor numbers are not like that. A **defect count** per wafer is a whole number "
        "that cannot go below zero, and its spread grows with its size. A **burn-in life** in hours is always "
        "positive and has a long right tail. A **generalised linear model (GLM)** keeps the simple straight-line "
        "idea, but changes two things. The **family** says what kind of noise the data has (Poisson for counts, "
        "Gamma for positive skewed values, Gaussian for the usual bell curve). The **link** says how the straight "
        r"line $\eta$ is turned into the mean $\mu$: with the log link, $\mu = e^{\eta}$, so the mean is always "
        "positive and each step in $x$ *multiplies* the mean by a fixed factor.\n\n"
        "**Analogy:** the straight line is like a control voltage, and the link is the transfer curve of the "
        "amplifier it drives. A log link is an exponential stage: the input can swing anywhere, but the output "
        "stays positive.\n\n"
        r"**The data here.** Counts: defects per wafer, true model $\log\mu = \log A + \log 0.02 + \beta_1 x$ with "
        r"$x = (T - 1000)/10$ ($T$ = anneal temperature in C, $A$ = wafer area). The $\log A$ term is an "
        "**offset**: a bigger wafer simply has more room for defects. Optionally each wafer gets its own random "
        r"defect rate, which makes the counts noisier than Poisson (**overdispersion**, "
        r"$\operatorname{Var}(y) = \mu + \alpha\mu^2$). Positive: burn-in life in hours, Gamma distributed, with "
        r"mean $\mu = 2000\,e^{\beta_1 x}$ and $x = (V - 1.2)\times 10$.")
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m10 Generalised linear models (GLMs)", [
        {"concept": "Log link with offset $\\log\\mu = \\log A + \\beta_0 + \\beta_1 x$",
         "formula": r"\log \mu_i = \log A_i + \beta_0 + \beta_1 x_i",
         "ds_role": "Rate modelling with exposure (Poisson / NB regression)",
         "ds_detail": "Models counts per unit of exposure; $e^{\\hat\\beta_1}$ is a rate ratio. Reused by Poisson objectives in gradient boosting (m17) and count models in Bayesian inference (m26).",
         "elec": "Defect density vs process (WS yield)",
         "elec_detail": "Data: one row per wafer: fail or defect count $y$, process settings $x$, dies tested or area $A$. Decision: pick the process window; e.g. $e^{\\hat\\beta_1} = 1.28$ means +28 % per 10 C. Pitfall: forgetting the offset makes different die counts look like a process effect."},
        {"concept": "Pearson residual and dispersion $\\hat\\phi = X^2/\\mathrm{df}$",
         "formula": r"r_P = \frac{y - \hat\mu}{\sqrt{V(\hat\mu)}}, \qquad \hat\phi = \frac{\sum r_P^2}{n - p}",
         "ds_role": "Model checking and count-based anomaly flags",
         "ds_detail": "Detects overdispersion and outlying observations; continued in anomaly detection (m25), validation (m41) and uncertainty (m44).",
         "elec": "Fail-bin count SPC (c / u charts)",
         "elec_detail": "Data: one row per lot: count of bin $k$, tested quantity (offset), tester, probe card, week. Decision: flag lots with $|r_P| > 3$ and find which tester/card has a real rate shift. Pitfall: if $\\hat\\phi \\gg 1$, Poisson limits are too tight and flag every lot; use the negative binomial."},
        {"concept": "Variance function $\\operatorname{Var}(y) = \\phi V(\\mu)$, NB $V = \\mu + \\alpha\\mu^2$",
         "formula": r"\operatorname{Var}(y_i) = \phi\,V(\mu_i), \qquad V_{NB}(\mu) = \mu + \alpha\mu^2",
         "ds_role": "Choosing the noise family (Poisson, NB, Gamma)",
         "ds_detail": "Matching the likelihood to the data type; the same choice appears as loss/objective in boosting (m17), MLP outputs (m31) and probabilistic models (m26, m44).",
         "elec": "ADC/DAC missing-code and glitch counts",
         "elec_detail": "Data: one row per device and condition: count of DNL violations or sparkle codes, offset $\\log(\\text{codes tested})$, reference / clock / temperature. Decision: which condition raises the rate and by what factor. Pitfall: many structural zeros may need a zero-inflated model."},
        {"concept": "Gamma GLM with log link: multiplicative effect $e^{\\hat\\beta_1}$",
         "formula": r"y_i \sim \text{Gamma}, \qquad \log \mu_i = \beta_0 + \beta_1 x_i",
         "ds_role": "Positive skewed response regression",
         "ds_detail": "Regression for strictly positive data whose spread grows with level; alternatives are log-target linear regression (m07) and Gaussian processes (m27).",
         "elec": "Burn-in / HTOL life and leakage vs stress",
         "elec_detail": "Data: one row per device (per condition): life or $I_{DDQ}$ vs stress voltage / temperature. Decision: acceleration factor or 'doubles every 10 C' coefficient for guardbands and extrapolation. Pitfall: censored parts need a survival / Weibull model; an identity link predicts negative current."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        r"1. From the STDF parquet (one row per die), aggregate to **one row per wafer**: $y$ = number of dies in "
        "a fail bin (or soft bin of interest), $A$ = number of dies tested, plus wafer-level process columns from "
        "the fab (e.g. anneal temperature, tool, chamber) or WS lot / wafer x-y zone.\n"
        r"2. Centre and scale the continuous $x$ columns (e.g. $(T - 1000)/10$) so $\hat\beta_0$ and "
        r"$e^{\hat\beta_1}$ are readable; drop or impute wafers with missing process data and note how many.\n"
        r"3. Fit `sm.GLM(y, X, family=sm.families.Poisson(), offset=np.log(A))`; check Pearson $X^2/\mathrm{df}$. "
        "If it is well above 1, switch to the negative binomial.\n"
        r"4. Read $e^{\hat\beta_1}$ with its 95 % interval, and validate on wafers from **other lots** (split by lot, "
        "never randomly by wafer, so lot-level effects do not leak).")
    st.markdown("#### When NOT to use it")
    st.markdown(
        "- Die-level pass/fail prediction: that is a Bernoulli GLM, i.e. logistic regression (m09 Logistic regression).\n"
        "- Strongly non-linear or interacting effects over many WS parameters: use trees or boosting "
        "(m15 Decision trees, m17 Gradient boosting).\n"
        "- Life data with censoring or wear-out shape: use a survival / Weibull analysis; the count over time of "
        "one lot is better watched with SPC charts or a time-series model (m28 ARIMA).")
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(
        "- **Insurance**: claim counts per policy (Poisson with exposure offset) and claim size (Gamma).\n"
        "- **Medicine / epidemiology**: disease counts per region with population as offset; length of stay (Gamma).\n"
        "- **Web / operations**: calls, clicks or failures per hour against load or time of day.")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        r"1. Keep **counts**, **Poisson**, **log**, $\alpha = 0$ -> look at the **Pearson $X^2/\mathrm{df}$** metric -> it should be "
        "close to 1 -> because pure Poisson data has variance equal to its mean, exactly what the model assumes.\n"
        r"2. Now set $\alpha = 1$ -> the dispersion metric jumps well above 1 and a warning appears -> because each wafer "
        "now has its own random rate, so the counts vary more than Poisson allows. Switch the family to "
        "**Negative binomial** -> dispersion falls back near 1 -> because NB has an extra term for that variance.\n"
        r"3. Back to Poisson, $\alpha = 0$, and **untick the offset** -> dispersion and deviance rise -> because "
        "the model can no longer explain that big wafers have more defects, so the size effect looks like noise.\n"
        r"4. Set the slope $\beta_1$ to 0.6 and the link to **identity** -> look at the middle residual chart -> the orange "
        "binned curve bends away from 0 -> because a straight line cannot follow an exponential trend.\n"
        r"5. Choose **positive**, $\alpha = 1$, and compare **Gamma** with **Gaussian** -> in the left residual chart the "
        "Gaussian residuals fan out to the right -> because life data spreads more when the mean is larger, which "
        "Gamma allows and Gaussian does not.")

_chart1, _ctl1, _notes1 = demo_block("10_glms_1")
c1 = c2 = c3 = _ctl1
data_kind = c1.radio("True data", ["counts (defects per wafer)", "positive (burn-in life)"],
                     help="Picks the kind of data the page generates. Counts = defects per wafer (0, 1, 2, ...). "
                          "Positive = burn-in life in hours (always above 0, skewed). The families you can fit change "
                          "with this choice.")
is_count = data_kind.startswith("counts")
fams = ["Poisson", "Negative binomial", "Gaussian"] if is_count else ["Gamma", "Gaussian"]
family_name = c1.selectbox("Family you fit", fams,
                           help=r"The noise model the GLM assumes. Poisson: counts with $\operatorname{Var} = \mu$. Negative "
                                r"binomial: counts with extra variance, $\operatorname{Var} = \mu + \alpha\mu^2$. Gamma: positive values "
                                "whose spread grows with the mean. Gaussian: the usual bell curve, constant spread. "
                                "Pick the wrong one and the dispersion and residual checks will tell you.")
links_for = {"Poisson": ["log", "identity", "sqrt"], "Negative binomial": ["log"], "Gaussian": ["identity", "log"],
             "Gamma": ["log", "inverse", "identity"]}
link_name = c2.selectbox("Link", links_for[family_name],
                         help=r"How the straight line $\eta = \beta_0 + \beta_1 x$ becomes the mean $\mu$. log: $\mu = e^{\eta}$, always "
                              r"positive, effects multiply (the true model here). identity: $\mu = \eta$, effects add, "
                              r"can go negative. sqrt: $\mu = \eta^2$; inverse: $\mu = 1/\eta$. A wrong link shows as a curve in the middle "
                              "residual chart.")
alpha = c2.slider(r"Overdispersion $\alpha$ (counts) / $1/\text{Gamma shape}$ (positive)", 0.0, 2.0, 0.0, step=0.05,
                  help=r"Counts: extra wafer-to-wafer variation, $\operatorname{Var} = \mu + \alpha\mu^2$. $\alpha = 0$ is pure "
                       "Poisson; higher = noisier counts than Poisson and a higher dispersion metric. Positive data: "
                       r"$\alpha = 1/\text{shape}$ (floored at 0.05), so higher $\alpha$ = wider, more skewed life "
                       r"spread (coefficient of variation $= \sqrt{\alpha}$).")
n = c3.slider("Number of wafers / parts $n$", 30, 600, 200, step=10,
              help="How many wafers (counts) or parts (life) are simulated. More data = smaller standard errors, "
                   "narrower confidence intervals and an estimated slope closer to the true one.")
slope = c3.slider(r"True slope $\beta_1$ (per 10 C, or per 0.1 V)", -0.6, 0.6, 0.25, step=0.05,
                  help=r"The true effect on the log scale. Counts: change of $\log(\text{defect rate})$ per 10 C of anneal. "
                       r"Life: change of $\log(\text{life})$ per 0.1 V. $e^{\beta_1}$ is the factor the mean is "
                       r"multiplied by per step ($e^{0.25} = 1.28$). Bigger $|\beta_1|$ = steeper curve, so a wrong link shows up more clearly.")
use_offset = c3.checkbox(r"Use $\log A$ (wafer area) offset (counts only)", value=True,
                         help=r"If ticked, $\log A$ ($A$ = wafer area) is added to the line with a fixed coefficient of 1, so "
                              r"the model predicts defects per $\text{cm}^2$ and lets big wafers have proportionally more defects. "
                              "Untick to see what forgetting the exposure does. Only used with the log link.")
seed = c1.number_input("Seed", value=0, step=1,
                       help="Random-number seed. Change it to draw a new random data set with the same settings; "
                            "use it to see how much the results move just by chance.")

rng = np.random.default_rng(int(seed))
if is_count:
    x_raw = rng.uniform(960, 1040, int(n))
    x = (x_raw - 1000) / 10
    area = np.pi * (rng.choice([150, 200, 300], size=int(n)) / 20 - 0.3) ** 2
    mu_true = area * 0.02 * np.exp(slope * x)
    if alpha > 0:
        mu_true = mu_true * rng.gamma(1 / alpha, alpha, int(n))
    y = rng.poisson(mu_true).astype(float)
    xlabel = "anneal temperature (C)"
    offset = np.log(area) if use_offset else None
else:
    x_raw = rng.uniform(1.1, 1.5, int(n))
    x = (x_raw - 1.2) * 10
    shape = 1.0 / max(alpha, 0.05)
    mu_true = 2000 * np.exp(slope * x)
    y = rng.gamma(shape, mu_true / shape)
    xlabel = "stress voltage (V)"
    area = np.ones(int(n))
    offset = None

link_obj = {"log": sm.families.links.Log(), "identity": sm.families.links.Identity(), "sqrt": sm.families.links.Sqrt(),
            "inverse": sm.families.links.InversePower()}[link_name]
X = sm.add_constant(x)
if is_count and family_name == "Negative binomial":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            nb_d = sm.NegativeBinomial(y, X, offset=offset, loglike_method="nb2").fit(disp=0, maxiter=300)
            a_hat = float(np.clip(nb_d.params[-1], 1e-4, 50))
        except Exception:
            a_hat = 0.5
    fam = sm.families.NegativeBinomial(alpha=a_hat, link=link_obj)
    st.caption(rf"NB $\hat\alpha$ estimated by maximum likelihood: $\hat\alpha = {a_hat:.3f}$ (true $\alpha = {alpha:.2f}$)")
else:
    fam = {"Poisson": sm.families.Poisson, "Gaussian": sm.families.Gaussian, "Gamma": sm.families.Gamma}[family_name](link=link_obj)

model_offset = offset if link_name == "log" else None
if offset is not None and link_name != "log":
    st.warning(r"An offset $\log A$ only makes sense with the log link: fitted without it.")
res = None
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    try:
        start = None
        if link_name != "log":
            start = np.linalg.lstsq(X, link_obj(np.clip(y, 0.5, None)), rcond=None)[0]
        res = sm.GLM(y, X, family=fam, offset=model_offset).fit(start_params=start, maxiter=200)
        if not np.all(np.isfinite(res.params)) or not np.all(np.isfinite(res.mu)):
            res = None
    except Exception as exc:
        st.error(f"The fit failed ({type(exc).__name__}): this link cannot keep the mean in range for these data.")
        res = None

if res is not None:
    disp = res.pearson_chi2 / res.df_resid
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(r"Deviance $D/\mathrm{df}$", f"{res.deviance / res.df_resid:.3f}")
    m2.metric(r"Pearson $X^2/\mathrm{df}$ (dispersion $\hat\phi$)", f"{disp:.3f}")
    m3.metric("AIC", f"{res.aic:.1f}")
    m4.metric("Null deviance -> deviance", f"{res.null_deviance:.0f} -> {res.deviance:.0f}")
    with st.expander("What do these numbers mean?", expanded=False):
        st.markdown(
            r"- **Deviance / df**, $D/\mathrm{df}$: the GLM version of 'how far the data are from the fitted mean', "
            r"divided by the degrees of freedom $\mathrm{df} = n - 2$ (2 coefficients). For Poisson and NB, about 1 is good; well above 1 means "
            "more scatter than the family allows. For Gaussian and Gamma it is in the data's own units, so judge it "
            "only by comparing fits.\n"
            r"- **Pearson $X^2/\mathrm{df}$ (dispersion)**: $\hat\phi = \frac{1}{\mathrm{df}}\sum_i r_{P,i}^2$, the sum of "
            r"squared Pearson residuals divided by df. This estimates the scale factor $\phi$. For Poisson and NB it should be **close to 1**; above about 1.5 = overdispersion, so the "
            "standard errors are too small. For Gaussian it is the noise variance, and for Gamma it is about "
            r"$1/\text{shape}$.\n"
            r"- **AIC**: $\mathrm{AIC} = -2\log L + 2p$ ($L$ = likelihood, $p$ = number of parameters). **Lower is better**, but only when you "
            "compare models fitted to the same data. The absolute value means nothing.\n"
            "- **Null deviance -> deviance**: the deviance of a flat model (intercept only) and of your model. A big "
            "drop means x explains a lot of the variation.")
    if family_name in ("Poisson", "Negative binomial") and disp > 1.5:
        st.warning(rf"Dispersion $\hat\phi = {disp:.2f} > 1.5$: the standard errors below are about "
                   rf"$\sqrt{{{disp:.2f}}} = {np.sqrt(disp):.2f}$ times too small. Try the negative binomial.")
    elif family_name in ("Poisson", "Negative binomial") and disp < 0.7:
        st.info(rf"Dispersion $\hat\phi = {disp:.2f} < 0.7$: the counts are less noisy than the model assumes "
                "(underdispersion). The standard errors are slightly too large (conservative).")
    elif family_name in ("Poisson", "Negative binomial"):
        st.success(rf"Dispersion $\hat\phi = {disp:.2f}$ is close to 1: the {family_name} variance assumption matches the "
                   "scatter in the data, so its standard errors can be trusted.")
    if is_count and family_name == "Gaussian":
        st.warning("You are fitting a Gaussian family to counts. It assumes the same spread at every mean and allows "
                   "negative predictions. Compare its AIC with Poisson or NB on the same data.")
    if is_count and not use_offset:
        st.info("The area offset is off: wafer-size differences are now treated as noise. Tick it and watch the "
                "dispersion and deviance fall.")

    use_style()
    order = np.argsort(x_raw)
    b0_hat, b1_hat = float(res.params[0]), float(res.params[1])
    link_tex = {"log": r"\log\mu", "identity": r"\mu", "sqrt": r"\sqrt{\mu}", "inverse": r"1/\mu"}[link_name]
    inv_tex = {"log": r"e^{\eta}", "identity": r"\eta", "sqrt": r"\eta^{2}", "inverse": r"1/\eta"}[link_name]

    def g_inv(eta_v):
        eta_v = np.asarray(eta_v, dtype=float)
        if link_name == "log":
            return np.exp(eta_v)
        if link_name == "sqrt":
            return eta_v ** 2
        if link_name == "inverse":
            return 1.0 / eta_v
        return eta_v

    if is_count:
        xp_raw = _ctl1.slider("Probe: anneal temperature $T_p$ (C)", 960.0, 1040.0, 1020.0, step=1.0,
                           help=r"Pick one temperature. The page evaluates the fitted GLM there, $x_p = (T_p - 1000)/10$, "
                                "and shows every step of the sum in the live equation and as a green marker on the chart.")
        xp = (xp_raw - 1000) / 10
        x_def = rf"x_p = \frac{{T_p - 1000}}{{10}} = \frac{{{val(xp_raw, '.0f', 2)} - 1000}}{{10}} = {val(xp, '.2f', 2)}"
    else:
        xp_raw = _ctl1.slider("Probe: stress voltage $V_p$ (V)", 1.10, 1.50, 1.40, step=0.01,
                           help=r"Pick one voltage. The page evaluates the fitted GLM there, $x_p = (V_p - 1.2)\times 10$, "
                                "and shows every step of the sum in the live equation and as a green marker on the chart.")
        xp = (xp_raw - 1.2) * 10
        x_def = rf"x_p = (V_p - 1.2)\times 10 = ({val(xp_raw, '.2f', 2)} - 1.2)\times 10 = {val(xp, '.2f', 2)}"
    off_used = is_count and model_offset is not None
    eta_p = b0_hat + b1_hat * xp
    mu_line_p = float(g_inv(eta_p))
    y_unit = r"defects/cm$^2$" if (is_count and use_offset) else ("defects/wafer" if is_count else "h")
    y_unit_tex = r"\ \text{defects/cm}^2" if (is_count and use_offset) else (r"\ \text{defects/wafer}" if is_count else r"\ \text{h}")
    off_sym = r"\log A + " if off_used else ""
    lhs_sym = rf"{link_tex}" if not off_used else r"\log\mu"
    st.markdown("**Live equation: the fitted GLM mean at your probe point**")
    live_equation(
        symbolic=rf"{lhs_sym} = \eta = {off_sym}{sym('b0', r'\hat\beta_0', 0)} + {sym('b1', r'\hat\beta_1', 1)}\,"
                 rf"{sym('x', 'x_p', 2)}, \qquad \mu = g^{{-1}}(\eta) = {inv_tex}",
        substituted=(rf"{x_def}, \qquad " + (r"\mu/A" if off_used else r"\mu") + rf" = {inv_tex.replace(r'\eta', r'(' + val(b0_hat, '.3f', 0) + '+' + val(b1_hat, '.3f', 1) + r'\cdot' + val(xp, '.2f', 2) + ')')}"),
        result=(r"\hat\mu_p" + (r"/A" if off_used else "") + rf" = {mu_line_p:.4g}{y_unit_tex}"
                + (rf", \qquad e^{{\hat\beta_1}} = {np.exp(b1_hat):.3f}\ \text{{per step of }} x" if link_name == "log" else "")),
        title=f"{family_name} family, {link_name} link: the orange fitted curve is this formula evaluated at every x",
    )
    param_legend([
        (r"\hat\beta_0", r"fitted intercept: the link-scale value at $x = 0$ (1000 C or 1.2 V)", f"{b0_hat:.4f}", 0),
        (r"\hat\beta_1", r"fitted slope: change of the link-scale line per step of $x$ (10 C or 0.1 V)", f"{b1_hat:.4f}", 1),
        ("x_p", "your probe point on the scaled x axis", f"{xp:.2f}", 2),
    ] + ([(r"\log A", "offset: log of the wafer area, coefficient fixed at 1 (the chart shows per cm^2)", r"\text{per wafer}", 7)] if off_used else []))
    st.caption(r"Move the probe slider and watch the green $x_p$ change in the equation and the green marker slide "
               r"along the curve; move the true slope $\beta_1$ and watch the vermillion $\hat\beta_1$ and its step "
               r"triangle change.")
    st.markdown("*In test terms: each dot is one wafer (counts: its defect count per cm$^2$ against the anneal "
                "temperature it saw) or one burn-in part (its life in hours against its stress voltage); the "
                "orange curve is the process or reliability model the engineer would use to choose a setting.*")
    fig, ax = new_figure(rf"{family_name} GLM: ${link_tex} = \hat\beta_0 + \hat\beta_1 x$" + (r" $+ \log A$" if off_used else ""),
                         xlabel, y_unit if is_count else "life (h)")
    yy = y / area if (is_count and use_offset) else y
    fitted = res.mu / area if (is_count and use_offset and model_offset is not None) else res.mu
    ax.scatter(x_raw, yy, s=12, alpha=0.6, label="data")
    ax.plot(x_raw[order], fitted[order], color="C1", lw=2, label=r"fitted mean $\hat\mu$")
    truth = (0.02 * np.exp(slope * x) if (is_count and use_offset) else
             (area * 0.02 * np.exp(slope * x) if is_count else 2000 * np.exp(slope * x)))
    ax.plot(x_raw[order], truth[order], "k--", lw=1, label="true mean")
    if off_used or not is_count:
        x0_raw = 1000.0 if is_count else 1.2
        step_raw = 10.0 if is_count else 0.1
        mu0 = float(g_inv(b0_hat))
        mu1s = float(g_inv(b0_hat + b1_hat))
        if np.isfinite(mu0) and np.isfinite(mu1s):
            ax.plot([x0_raw], [mu0], "o", color=PARAM_COLORS[0], ms=9, zorder=5,
                    label=rf"$g^{{-1}}(\hat\beta_0) = {mu0:.3g}$")
            ax.annotate(r"$\hat\beta_0$", (x0_raw, mu0), xytext=(-30, 12), textcoords="offset points",
                        color=PARAM_COLORS[0], fontsize=12)
            ax.plot([x0_raw, x0_raw + step_raw, x0_raw + step_raw], [mu0, mu0, mu1s], color=PARAM_COLORS[1], lw=2.5,
                    zorder=5)
            lab_b1 = (rf"$\times e^{{\hat\beta_1}} = \times{np.exp(b1_hat):.2f}$" if link_name == "log"
                      else rf"$\hat\beta_1 = {b1_hat:.3g}$ (link scale)")
            ax.annotate(lab_b1, (x0_raw + step_raw, 0.5 * (mu0 + mu1s)), xytext=(6, 0), textcoords="offset points",
                        color=PARAM_COLORS[1], fontsize=11, va="center")
            ax.annotate(r"$\Delta x = 1$", (x0_raw + 0.5 * step_raw, mu0), xytext=(0, -14), textcoords="offset points",
                        color=PARAM_COLORS[1], fontsize=10, ha="center")
    if np.isfinite(mu_line_p):
        ax.axvline(xp_raw, color=PARAM_COLORS[2], ls=":", lw=1.5)
        ax.plot([xp_raw], [mu_line_p], "D", color=PARAM_COLORS[2], ms=9, zorder=6,
                label=rf"probe: $\hat\mu(x_p = {xp:.2f}) = {mu_line_p:.3g}$")
    ax.legend(fontsize=8)
    st.pyplot(fig)
    plt.close(fig)
    if is_count and not off_used:
        st.caption(r"(Without the offset the fitted curve depends on each wafer's own area only through the data, so "
                   r"the coloured intercept and step markers are hidden; the probe marker still shows "
                   r"$\hat\mu = g^{-1}(\hat\beta_0 + \hat\beta_1 x_p)$.)")
    st.caption(r"How to read this chart: x = anneal temperature (counts) or stress voltage (life). y = defects per "
               r"$\text{cm}^2$ (counts with the offset on), defects per wafer (offset off) or life in hours. Blue dots "
               r"= data, orange line = the mean $\hat\mu$ the GLM fitted, black dashed line = the true mean used to make "
               r"the data. Blue circle = the intercept $g^{-1}(\hat\beta_0)$ at $x = 0$; vermillion step = what one step "
               r"$\Delta x = 1$ does (with the log link it multiplies the mean by $e^{\hat\beta_1}$); green diamond = "
               r"your probe point. Good: the orange line lies on the dashed line. Bad: the orange line is straight "
               "while the dashed line curves (wrong link), or the two clearly separate.")

    fig2, axes = plt.subplots(1, 3, figsize=(15, 4))
    eta = res.predict(which="linear") if hasattr(res, "predict") else np.log(res.mu)
    axes[0].scatter(eta, res.resid_pearson, s=10)
    axes[0].axhline(0, color="k")
    for v in (-2, 2):
        axes[0].axhline(v * np.sqrt(res.scale), color="C3", ls="--")
    axes[0].set(title=r"Pearson residuals $r_P$ vs linear predictor $\eta$", xlabel=r"$\eta$", ylabel=r"$r_P$")
    axes[1].scatter(x_raw, res.resid_deviance, s=10)
    binned = pd.Series(res.resid_deviance).groupby(pd.cut(x_raw, 8), observed=True).mean()
    axes[1].plot([iv.mid for iv in binned.index], binned.to_numpy(), "C1o-")
    axes[1].axhline(0, color="k")
    axes[1].set(title=r"Deviance residuals $r_D$ vs $x$ (curve = wrong link)", xlabel=xlabel, ylabel=r"$r_D$")
    stats.probplot(res.resid_deviance, plot=axes[2])
    axes[2].set_title(r"Deviance residual $r_D$ Q-Q")
    plt.tight_layout()
    _chart1.pyplot(fig2)
    plt.close(fig2)
    _notes1.caption(r"How to read these charts. **Left**: Pearson residual $r_P = (y - \hat\mu)/\sqrt{V(\hat\mu)}$ (data "
               r"minus fit, divided by the expected spread) against the linear predictor $\eta$ (the straight-line value "
               r"before the link). Red dashed lines $= \pm 2\sqrt{\hat\phi}$. Good: an even band of constant width around 0. Bad: a fan that widens to the "
               "right (wrong family), or many points outside the red lines (overdispersion). **Middle**: deviance "
               "residuals against x; the orange line is the mean residual in 8 bins of x. Good: orange line flat at "
               "0. Bad: a smile or a frown (wrong link or a missing curve). **Right**: Q-Q plot of the deviance "
               "residuals. Good: points on the straight line. Bad: tails bending away. Counts with small means "
               "always look a bit stepped, which is normal.")
    if binned.size > 0:
        bend = float(np.max(np.abs(binned.to_numpy())))
        if bend > 0.5:
            st.warning(f"The binned deviance residuals reach {bend:.2f} away from 0, so the fitted curve misses "
                       f"the trend in some x ranges. Try the log link (the true one) instead of {link_name}.")
        else:
            st.success(f"The binned deviance residuals stay within {bend:.2f} of 0: the {link_name} link follows "
                       "the trend well.")

    st.subheader("Coefficients")
    ci = np.asarray(res.conf_int())
    tab = pd.DataFrame({"coef": res.params, "std err": res.bse, "z": res.tvalues, "p": res.pvalues,
                        "CI low": ci[:, 0], "CI high": ci[:, 1]}, index=["intercept", "slope"])
    if link_name == "log":
        tab["exp(coef)"] = np.exp(res.params)
    st.dataframe(tab.style.format("{:.4g}"))
    st.caption(r"How to read this table: coef = the fitted intercept $\hat\beta_0$ and slope $\hat\beta_1$ on the "
               r"link scale. std err = their uncertainty. $z = \hat\beta/\mathrm{SE}$; p = the chance of a $|z|$ this "
               r"big if the true value were 0 (small p, e.g. $p < 0.05$, = a real effect). CI low/high = the 95 % "
               r"confidence interval. With the log link, $e^{\hat\beta_1}$ (column exp(coef)) is the factor the mean is multiplied by per step of x (per 10 C or per 0.1 V).")
    if link_name == "log":
        b_hat, lo_ci, hi_ci = float(res.params[1]), float(ci[1, 0]), float(ci[1, 1])
        if lo_ci <= slope <= hi_ci:
            st.success(rf"The true slope $\beta_1 = {slope:.2f}$ lies inside the 95 % CI $[{lo_ci:.3f}, {hi_ci:.3f}]$ "
                       rf"(estimate $\hat\beta_1 = {b_hat:.3f}$). Each step in $x$ multiplies the mean by about "
                       rf"$e^{{\hat\beta_1}} = {np.exp(b_hat):.3f}$.")
        else:
            st.warning(rf"The true slope $\beta_1 = {slope:.2f}$ is outside the 95 % CI $[{lo_ci:.3f}, {hi_ci:.3f}]$. The interval "
                       "is too narrow or biased: check the dispersion, the offset and the family.")
    else:
        st.info(f"With the {link_name} link the slope is not on the log scale, so it cannot be compared directly "
                rf"with the true $\beta_1 = {slope:.2f}$.")
    if is_count and family_name == "Poisson":
        q = sm.GLM(y, X, family=fam, offset=model_offset).fit(scale="X2")
        st.write(rf"Quasi-Poisson slope SE (scale $\hat\phi = X^2/\mathrm{{df}}$): ${q.bse[1]:.4g}$ vs Poisson ${res.bse[1]:.4g}$.")
        st.caption("Quasi-Poisson keeps the Poisson coefficients but multiplies the standard errors by "
                   r"$\sqrt{\hat\phi}$. If the two numbers differ a lot, the plain Poisson SE is too optimistic.")
else:
    st.info("No usable fit for this family/link combination. Pick the log link.")

st.info(r"Things to try: counts with $\alpha = 0$ (dispersion near 1) then $\alpha = 1$ (Poisson dispersion jumps, NB "
        "absorbs it); untick the offset (dispersion rises: area differences look like noise); identity link on "
        "counts with a steep slope (residual curve); Gamma vs Gaussian on positive data (fan-shaped residuals).")

st.subheader("Key takeaways")
st.markdown(
    "- A GLM = a straight line + a **link** (how the line becomes the mean) + a **family** (what the noise looks "
    "like). Linear and logistic regression are both special cases.\n"
    r"- Counts: use Poisson with a log link, and add $\log(\text{exposure})$, such as $\log A$ for wafer area, as an "
    "**offset**.\n"
    r"- Always check **Pearson $X^2/\mathrm{df}$**. Well above 1 means overdispersion, so the Poisson standard errors are too "
    "small. Use the negative binomial (or quasi-Poisson).\n"
    "- A curve in the binned residuals means the link is wrong; a fan means the family is wrong.\n"
    r"- On the log link, $e^{\beta}$ is a multiplicative effect: $e^{0.25} = 1.28$, i.e. '$\times 1.28$ defects per 10 C'.")
st.markdown("**Key formula**")
st.latex(r"g(\mu_i) = \log \mu_i = \log A_i + \beta_0 + \beta_1 x_i, \qquad \operatorname{Var}(y_i) = \phi\,V(\mu_i)")
st.markdown(
    "- $\\mu_i$: the expected (mean) value for wafer or part $i$.\n"
    "- $g$: the link function (here log), which turns the mean into the straight-line scale.\n"
    "- $A_i$: the exposure (wafer area); $\\log A_i$ is the offset, with its coefficient fixed at 1.\n"
    "- $\\beta_0, \\beta_1$: intercept and slope, estimated from the data ($\\hat\\beta_0, \\hat\\beta_1$); $x_i$: the "
    "scaled anneal temperature $x = (T-1000)/10$ or voltage $x = (V-1.2)\\times 10$.\n"
    "- $y_i$: the observed count or life; $\\eta_i$: the linear predictor (the straight-line value).\n"
    "- $V(\\mu)$: the family's variance function ($\\mu$ for Poisson, $\\mu + \\alpha\\mu^2$ for NB, $\\mu^2$ for "
    "Gamma, 1 for Gaussian); $\\phi$: the dispersion, which is 1 for Poisson.")
st.markdown("**Go deeper:** `modules/b1_linear/m10_glms/lesson.ipynb`")
module_nav("m10_glms")
