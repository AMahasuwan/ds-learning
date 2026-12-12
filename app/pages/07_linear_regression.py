"""m07 Linear regression: polynomial OLS explorer (noise, n, degree, outliers, CI/PI, train vs test)."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.live_eq import color, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import new_figure, use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import module_nav, page_header  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402

COEF_IDX = [0, 1, 2, 3, 6, 7]   # palette index for coefficient beta_k (wraps after 6 terms)
PROBE_IDX = 5                   # palette index for the probe temperature T_p and its prediction


def cidx(k):
    return COEF_IDX[k % len(COEF_IDX)]


page_header("m07_linear_regression", "m07 Linear regression explorer")
st.markdown(r"Truth: a resistor drifting with temperature, measured with Gaussian noise of standard deviation $\sigma$:")
st.latex(r"R(T) = 1000 + 0.10\,(T-25) + 0.0004\,(T-25)^2 \;\Omega \qquad R_i = R(T_i) + \varepsilon_i,\;\; \varepsilon_i \sim \mathcal{N}(0, \sigma^2)")
st.markdown("70 % of the points train the model, 30 % test it. Move the sliders and watch the fit, "
            "the residuals, the coefficient intervals and the train vs test error.")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "**Linear regression** fits a curve through measured points by choosing the coefficients that make the sum of "
        "squared vertical misses (the **residuals**) as small as possible. This is called **ordinary least squares (OLS)**. "
        "'Linear' means linear in the coefficients: a polynomial $a + bT + cT^2 + \\dots$ is still linear regression. "
        "The **degree** $d$ sets how bendy the curve may be. Too low and the model misses real curvature (**bias**, underfitting); "
        "too high and it chases the noise of this sample (**variance**, overfitting). The only honest judge is data the model "
        "never saw: the **test** points.\n\n"
        "*Analogy:* characterising a resistor's temperature coefficient on the bench. A straight-line TC fit misses the "
        "second-order term; a 10th-order fit through 20 noisy readings wiggles between them and predicts nonsense between "
        "your temperature points.")
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m07 Linear regression", [
        {
            "concept": "Polynomial OLS fit $\\hat\\beta = (X^\\top X)^{-1}X^\\top y$",
            "formula": r"\hat R(T) = \hat\beta_0 + \hat\beta_1 z + \hat\beta_2 z^2",
            "ds_role": "Regression / curve fitting",
            "ds_detail": "Predict a continuous target from inputs; the base that ridge/lasso (m08), GLMs (m10) and Gaussian "
                         "processes (m27) extend.",
            "elec": "Temperature characterisation (TC)",
            "elec_detail": "Data: one row per unit per temperature (unit ID, $T$, value). Decision: TC per unit from "
                           "$\\hat\\beta_1$ (ppm/°C after dividing by the 25 °C value) and its spread across units. "
                           "Pitfall: degree $d$ cannot exceed (number of temperatures − 1).",
        },
        {
            "concept": "Straight-line fit and residuals $e_i = y_i - \\hat y_i$",
            "formula": r"\text{out} = \hat\beta_0 + \hat\beta_1\,\text{code},\quad \mathrm{INL}_k = e_k / \mathrm{LSB}",
            "ds_role": "Regression / curve fitting",
            "ds_detail": "Coefficients give offset/gain; residuals give what the line cannot explain.",
            "elec": "ADC/DAC gain, offset, best-fit INL",
            "elec_detail": "Data: one row per code per part. Decision: offset, gain error, max |INL| vs spec. Pitfall: the "
                           "spec may define endpoint INL, not best-fit INL; they differ.",
        },
        {
            "concept": "Prediction interval vs confidence band",
            "formula": r"\hat y_0 \pm t_{n-p}\,\hat\sigma\sqrt{1 + x_0^\top (X^\top X)^{-1} x_0}",
            "ds_role": "Uncertainty-aware prediction",
            "ds_detail": "Bounds for a NEW observation (not just the mean line); reused for probabilistic forecasts in "
                         "Bayesian and time-series modules (Block 4).",
            "elec": "WS → FT correlation and guardbanding",
            "elec_detail": "Data: WS and FT joined die by die (lot/wafer/X/Y or ECID). Decision: set the WS limit where the "
                           "prediction interval stays inside the FT limit; same logic lets a slow test move to sample "
                           "testing if the interval is narrow vs the spec window. Pitfall: a wrong die join gives a weak, "
                           "misleading fit.",
        },
        {
            "concept": "Train vs test RMSE over degree",
            "formula": r"\mathrm{RMSE} = \sqrt{\tfrac{1}{n}\textstyle\sum_i (y_i - \hat y_i)^2}",
            "ds_role": "Model validation (over/underfitting)",
            "ds_detail": "Held-out error picks model complexity; the same idea drives CV in m08 and every later model.",
            "elec": "Hold-out-lot check of a test-time-reduction model",
            "elec_detail": "Data: split by lot, fit on training lots. Decision: trust the predictor only if test-lot RMSE is "
                           "small vs the spec window. Pitfall: a process shift in a new lot breaks the relation; keep "
                           "monitoring.",
        },
        {
            "concept": "Residual diagnostics and leverage (Cook's distance)",
            "formula": r"D_i = \frac{e_i^2}{p\,\hat\sigma^2}\,\frac{h_{ii}}{(1-h_{ii})^2}",
            "ds_role": "Model diagnostics",
            "ds_detail": "Finds patterns the model missed and points that dominate the fit.",
            "elec": "Tester correlation and reliability drift",
            "elec_detail": "Data: golden units on tester A vs B, or parameter shift vs $\\log(\\text{time})$ in HTOL. "
                           "Decision: slope ≈ 1 / offset ≈ 0, or end-of-life extrapolation. Pitfall: noise on both "
                           "testers biases the slope below 1 (use Deming regression); the longest read-out has high "
                           "leverage and extrapolation is unsupported.",
        },
    ])
    st.markdown(r"""
#### Try it on your own data
1. From your STDF → parquet table (one row per die), choose a continuous FT target (e.g. FT vref at $25\,^\circ$C) and one or a few WS parametric columns from the same die.
2. Drop dies that failed early (no FT value) or have missing WS values, and remove obvious tester glitches (e.g. values at a clamp limit), noting how many you removed.
3. Split by **lot**: fit on training lots with statsmodels `OLS`, test on lots it never saw.
4. Look at the residual-vs-fitted plot (no pattern wanted), test RMSE vs the spec window, and the width of the prediction interval.
#### When NOT to use it
- The target is pass/fail, not a value: use logistic regression (m09 Logistic regression).
- Many correlated WS inputs (tens or hundreds of tests): coefficients become unstable; use ridge / lasso (m08 Ridge / lasso / elastic net).
- Strongly nonlinear or interacting effects, or counts as the target: use trees / boosting (m15-m17), Gaussian processes (m27) or GLMs (m10).
""")
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(r"""
- Regression: economics (demand vs price, a stock's beta vs the market), medicine (dose vs response).
- Curve fitting / calibration: calibration curves of any sensor or instrument.
""")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        "1. **Degree $d = 1$, noise $\\sigma = 2$, $n = 60$.** Look at 'Residuals vs fitted': the points form a U shape, not a flat band, "
        "because the true curve is quadratic and a straight line cannot follow it. Set **$d = 2$**: the U disappears and "
        "test RMSE drops close to the noise sd ($\\sigma = 2\\,\\Omega$).\n"
        "2. **$d = 10$, $n = 20$.** Train RMSE falls below $\\sigma$ but test RMSE is much higher, and the fit line "
        "wiggles away from the dashed truth near the ends. That gap is overfitting.\n"
        "3. **$d = 2$, Injected outliers = 1, Outlier size = 60, tick 'high leverage'.** In the Cook's distance chart one "
        "bar jumps far above the red $4/n$ line, and the fit bends at the hot end: one point at the edge of the range can pull the whole curve.\n"
        "4. **$\\sigma = 8$, then raise $n$ from 60 to 500.** The darker confidence band (where the true curve is) shrinks with $n$, "
        "but the lighter prediction band (where a new single reading will fall) stays about $\\pm 2\\sigma$ wide.\n"
        "5. **Live equation panel: move the probe temperature $T_p$.** The coloured numbers in the substituted equation change, "
        "and the sky-blue probe line, its marker and the slope triangle move along the fitted curve.\n"
        "6. **Look at the bottom chart** at any setting: train RMSE always falls with degree; test RMSE is lowest near degree 2 and rises after.")

_chart1, _ctl1, _notes1 = demo_block("07_linear_regression_1")
c1 = c2 = c3 = _ctl1
noise = c1.slider(r"Noise sd $\sigma$ ($\Omega$)", 0.1, 10.0, 2.0, step=0.1,
                  help="Standard deviation of the random measurement noise added to each reading. Higher = more "
                       "scatter, wider bands, and the best possible RMSE rises to about this value.")
n = c1.slider("Number of measurements $n$", 10, 500, 60, step=5,
              help="How many (temperature, resistance) readings are taken; 70 % train, 30 % test. More data = "
                   "tighter coefficient estimates and less overfitting at high degree.")
degree = c2.slider("Polynomial degree $d$", 1, 10, 1,
                   help="Highest power of temperature in the model. 1 = straight line, 2 = parabola (matches the truth). "
                        "Higher = more flexible: lower train error, but risk of overfitting.")
n_out = c2.slider("Injected outliers", 0, 10, 0,
                  help="How many readings get a fixed error added (like a bad contact or a mis-logged value). 0 = clean data.")
out_size = c3.slider(r"Outlier size ($\Omega$)", -60.0, 60.0, 30.0, step=5.0,
                     help="How far each outlier is shifted, in ohm. Bigger magnitude = stronger pull on the fit. Sign sets up or down.")
out_high_lev = c3.checkbox("Put outliers at the hottest temperatures (high leverage)", value=False,
                           help="Off: outliers are at random temperatures. On: they are the hottest readings, at the edge "
                                "of the range, where they have the most leverage (power to tilt the curve).")
seed = c3.number_input("Seed", value=0, step=1,
                       help="Random-number seed. Change it to draw a new random data set with the same settings.")


def truth(t):
    return 1000 + 0.10 * (t - 25) + 0.0004 * (t - 25) ** 2


def design(t, d):
    z = (t - 42.5) / 82.5                      # scale -40..125 C to -1..1 so high powers stay well conditioned
    return np.column_stack([z ** k for k in range(d + 1)])


rng = np.random.default_rng(int(seed))
t = rng.uniform(-40, 125, int(n))
y = truth(t) + rng.normal(0, noise, t.size)
is_out = np.zeros(t.size, dtype=bool)
if n_out:
    idx = np.argsort(t)[-n_out:] if out_high_lev else rng.choice(t.size, n_out, replace=False)
    y[idx] += out_size
    is_out[idx] = True
perm = rng.permutation(t.size)
n_tr = max(int(0.7 * t.size), degree + 2)
tr, te = perm[:n_tr], perm[n_tr:]

X_tr = design(t[tr], degree)
res = sm.OLS(y[tr], X_tr).fit()
grid = np.linspace(-40, 125, 300)
pred = res.get_prediction(design(grid, degree)).summary_frame(alpha=0.05)
rmse_tr = float(np.sqrt(np.mean(res.resid ** 2)))
rmse_te = float(np.sqrt(np.mean((y[te] - res.predict(design(t[te], degree))) ** 2))) if te.size else float("nan")

m1, m2, m3, m4 = st.columns(4)
m1.metric(r"Train RMSE ($\Omega$)", f"{rmse_tr:.3f}",
          help="Root-mean-square residual on the points used for fitting. Always looks optimistic.")
m2.metric(r"Test RMSE ($\Omega$)", f"{rmse_te:.3f}",
          help="Root-mean-square error on the 30 % held-out points. The honest score. Good = close to the noise sd.")
m3.metric(r"$R^2$ / adjusted $R^2$", f"{res.rsquared:.4f} / {res.rsquared_adj:.4f}",
          help="$R^2$: share of the variation in $R$ explained by the fit (1 = all). Adjusted $R^2$ penalises extra terms; "
               "if it stops rising when you add degree, the new terms are not helping.")
m4.metric(r"Noise floor $\sigma$ ($\Omega$)", f"{noise:.2f}",
          help="The noise you injected. No model can get test RMSE much below this.")
st.caption("Metrics: a good model has test RMSE close to the noise floor, and train RMSE not much smaller than test RMSE.")
n_te = int(te.size)
sse_te = float(np.sum((y[te] - res.predict(design(t[te], degree))) ** 2)) if n_te else float("nan")
live_equation(
    r"\mathrm{RMSE}_{\text{test}} = \sqrt{\frac{1}{n_{\text{test}}}\sum_{i\in\text{test}}\left(R_i - \hat R_i\right)^2}"
    r"\qquad \text{compare with } \sigma",
    rf"\mathrm{{RMSE}}_{{\text{{test}}}} = \sqrt{{\frac{{{val(sse_te, '.4g', 1)}}}{{{val(n_te, '.0f', 0)}}}}}"
    rf"\qquad \sigma = {val(noise, '.2f', 2)}",
    result=rf"\mathrm{{RMSE}}_{{\text{{test}}}} = {val(rmse_te, '.3f')}\;\Omega"
           rf"\;\; = {val(rmse_te / noise if np.isfinite(rmse_te) else float('nan'), '.2f')}\,\sigma",
    title="Live equation: test error (the honest score)",
)
st.caption(r"Move **$\sigma$** or **$n$** and watch the sum of squared misses (vermillion), "
           r"the number of test points (blue) and the result change.")
if np.isfinite(rmse_te) and rmse_tr > 0:
    gap = rmse_te / rmse_tr
    if gap > 1.5:
        st.warning(f"Test RMSE is {gap:.1f}x train RMSE: the model is overfitting (memorising noise). Lower the degree or add data.")
    elif rmse_te > 1.5 * noise and n_out == 0:
        st.warning(f"Test RMSE ({rmse_te:.2f}) is {rmse_te / noise:.1f}x the noise floor ({noise:.2f}): the model is "
                   "missing real structure (underfitting). Check the residual plot for a curve and try a higher degree.")
    else:
        st.success(f"Test RMSE ${rmse_te:.2f}\\,\\Omega$ vs noise $\\sigma = {noise:.2f}\\,\\Omega$, and train/test ratio {gap:.2f}: a sensible fit.")
if n_out:
    st.info(f"{n_out} outlier(s) of ${out_size:+.0f}\\,\\Omega$ are injected "
            f"{'at the hottest temperatures (high leverage)' if out_high_lev else 'at random temperatures'}. "
            "Check the Cook's distance chart below for points with large influence.")

st.subheader("Live equation: the fitted curve, term by term")
t_probe = _ctl1.slider(r"Probe temperature $T_p$ (°C)", -40.0, 125.0, 85.0, step=0.5,
                    help="Pick one temperature. The page plugs it into the fitted equation below and marks it on the "
                         "chart (sky-blue line), so you can see one worked prediction.")
beta = np.asarray(res.params, dtype=float)
z_p = (t_probe - 42.5) / 82.5
terms = beta * z_p ** np.arange(degree + 1)
r_p = float(terms.sum())
slope_p = float(sum(k * beta[k] * z_p ** (k - 1) for k in range(1, degree + 1)) / 82.5)
truth_p = float(truth(t_probe))
truth_slope = 0.10 + 0.0008 * (t_probe - 25)


def zpow(k, zl):
    if k == 0:
        return ""
    if k == 1:
        return rf"\,{zl}"
    return rf"\,{zl}^{{{k}}}"


sym_terms = " + ".join(sym(f"b{k}", rf"\hat\beta_{{{k}}}", cidx(k)) + zpow(k, "z") for k in range(degree + 1))
zp_s = val(z_p, ".3f", PROBE_IDX)
sub_terms = " + ".join(val(beta[k], ".5g", cidx(k)) + zpow(k, zp_s) for k in range(degree + 1))
e1, e2 = st.columns(2)
with e1:
    live_equation(
        rf"z = \frac{{{sym('T', 'T', PROBE_IDX)} - 42.5}}{{82.5}}",
        rf"z_p = \frac{{{val(t_probe, '.1f', PROBE_IDX)} - 42.5}}{{82.5}}",
        result=rf"z_p = {zp_s}",
        title="Step 1: scale the probe temperature to z (between -1 and 1)",
    )
with e2:
    slope_terms = " + ".join(rf"{k}\cdot{val(beta[k], '.4g', cidx(k))}" + zpow(k - 1, zp_s) for k in range(1, degree + 1))
    live_equation(
        r"\frac{d\hat R}{dT} = \frac{1}{82.5}\sum_{k=1}^{d} k\,\hat\beta_k\, z^{k-1}",
        rf"\frac{{d\hat R}}{{dT}}\Big|_{{T_p}} = \frac{{1}}{{82.5}}\left({slope_terms}\right)",
        result=rf"\frac{{d\hat R}}{{dT}} = {val(slope_p, '.4f', 1)}\;\Omega/^\circ\mathrm{{C}}"
               rf"\quad(\text{{truth}}: {val(truth_slope, '.4f')})",
        title="Step 3: local slope at the probe (the triangle on the chart)",
    )
live_equation(
    rf"\hat R(T) = \sum_{{k=0}}^{{{degree}}} \hat\beta_k z^k = {sym_terms}",
    rf"\hat R({val(t_probe, '.1f', PROBE_IDX)}) = {sub_terms}",
    result=rf"\hat R(T_p) = {val(r_p, '.3f', PROBE_IDX)}\;\Omega \qquad R_{{\text{{true}}}}(T_p) = {val(truth_p, '.3f')}\;\Omega"
           rf"\qquad \hat R - R_{{\text{{true}}}} = {val(r_p - truth_p, '+.3f')}\;\Omega",
    title=f"Step 2: the fitted model (degree d = {degree}) with the fitted coefficients plugged in",
)
param_legend(
    [(rf"\hat\beta_{{{k}}}", "fitted intercept: the curve's value at z = 0 (T = 42.5 °C)" if k == 0
      else f"fitted coefficient of z to the power {k}", val(beta[k], ".5g"), cidx(k)) for k in range(degree + 1)]
    + [(r"T_p", "probe temperature (slider)", rf"{t_probe:.1f}^\circ\mathrm{{C}}", PROBE_IDX),
       (r"\hat R(T_p)", "model prediction at the probe", rf"{r_p:.3f}\;\Omega", PROBE_IDX),
       (r"d\hat R/dT", "local slope at the probe (the triangle)", rf"{slope_p:.4f}", 1)])
st.caption(r"Move **$T_p$** and watch $z_p$ and $\hat R(T_p)$ (sky blue) change in the equation and the sky-blue probe "
           r"line and the slope triangle move on the chart; move **$d$**, **$\sigma$** or **$n$** and watch the coloured "
           r"$\hat\beta_k$ values change (the blue diamond is $\hat\beta_0$).")

st.markdown(r"*In test terms:* the x-axis is the test temperature $T$ (as in a $-40$ / $25$ / $125\,^\circ$C "
            r"characterisation), each dot is one resistance reading, the line is the fitted TC curve $\hat R(T)$, and the bands are "
            r"the uncertainty you would quote: where the true curve is, and where the next unit's reading will fall.")
use_style()
fig, ax = new_figure(rf"Degree $d={degree}$ fit with 95 % bands", r"temperature $T$ (°C)", r"$R$ ($\Omega$)")
ax.fill_between(grid, pred["obs_ci_lower"], pred["obs_ci_upper"], alpha=0.2, color="grey", label="prediction interval")
ax.fill_between(grid, pred["mean_ci_lower"], pred["mean_ci_upper"], alpha=0.45, color="grey", label="confidence interval")
ax.plot(grid, pred["mean"], color="C1", lw=2, label=r"fit $\hat R(T)$")
ax.plot(grid, truth(grid), "k--", lw=1, label=r"truth $R(T)$")
ax.scatter(t[tr], y[tr], s=14, color="0.45", label="train")
ax.scatter(t[te], y[te], s=16, marker="s", facecolors="none", edgecolors="k", label="test")
if n_out:
    ax.scatter(t[is_out], y[is_out], s=60, facecolors="none", edgecolors="C3", label="outliers")
ax.plot(42.5, beta[0], "D", color=color(cidx(0)), ms=9, zorder=5, label=r"$\hat\beta_0$ (at $z=0$)")
ax.annotate(rf"$\hat\beta_0 = {beta[0]:.2f}$", (42.5, beta[0]), xytext=(-60, 25), textcoords="offset points",
            color=color(cidx(0)), fontsize=10, arrowprops=dict(arrowstyle="->", color=color(cidx(0))))
ax.axvline(t_probe, color=color(PROBE_IDX), ls=":", lw=1.5)
ax.plot(t_probe, r_p, "o", color=color(PROBE_IDX), ms=9, zorder=6, label=r"probe $\hat R(T_p)$")
ax.annotate(rf"$\hat R({t_probe:.1f}) = {r_p:.2f}$", (t_probe, r_p), xytext=(10, -30), textcoords="offset points",
            color=color(PROBE_IDX), fontsize=10)
run_dt = 15.0 if t_probe + 15.0 <= 125 else -15.0
rise = slope_p * run_dt
ax.plot([t_probe, t_probe + run_dt], [r_p, r_p], color=color(1), lw=1.5)
ax.plot([t_probe + run_dt, t_probe + run_dt], [r_p, r_p + rise], color=color(1), lw=1.5)
ax.plot([t_probe, t_probe + run_dt], [r_p, r_p + rise], color=color(1), lw=1, ls="--")
ax.annotate(rf"$\Delta T = {abs(run_dt):.0f}$", (t_probe + run_dt / 2, r_p), xytext=(0, -14), textcoords="offset points",
            ha="center", color=color(1), fontsize=9)
ax.annotate(rf"$\Delta\hat R = {rise:.2f}$" + "\n" + rf"$d\hat R/dT = {slope_p:.3f}$", (t_probe + run_dt, r_p + rise / 2),
            xytext=(6 if run_dt > 0 else -6, 0), textcoords="offset points", ha="left" if run_dt > 0 else "right",
            va="center", color=color(1), fontsize=9)
ax.legend(fontsize=8)
_chart1.pyplot(fig)
plt.close(fig)
_notes1.caption("How to read this chart: x = temperature, y = resistance. Grey dots = training readings, hollow squares = test "
           "readings, red rings = injected outliers. Blue diamond = the intercept $\\hat\\beta_0$ (the curve at $T = 42.5$, "
           "where $z = 0$). Sky-blue dotted line and dot = your probe $T_p$ and its prediction $\\hat R(T_p)$; the vermillion "
           "triangle is the local slope $d\\hat R/dT$ (rise $\\Delta\\hat R$ over run $\\Delta T$). "
           "Orange line = fitted curve; black dashed = the true curve. Dark band "
           "= 95 % confidence interval (where the true average curve probably lies). Light band = 95 % prediction "
           "interval (where one new reading will probably fall). Good: orange follows the dashed line and about 95 % of "
           "points sit inside the light band. Bad: the orange line wiggles away from the truth, especially at the ends.")

infl = res.get_influence()
cooks = infl.cooks_distance[0]
fig2, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].scatter(res.fittedvalues, res.resid, s=14)
axes[0].axhline(0, color="k")
axes[0].set(title="Residuals vs fitted (want: a structureless band)", xlabel=r"fitted $\hat R_i$ ($\Omega$)",
            ylabel=r"residual $e_i = R_i - \hat R_i$ ($\Omega$)")
axes[1].stem(np.arange(cooks.size), cooks)
axes[1].axhline(4 / cooks.size, color="C3", ls="--", label=rf"$4/n = 4/{cooks.size} = {4 / cooks.size:.3f}$")
axes[1].set(title=r"Cook's distance $D_i$ per training point", xlabel=r"training point $i$", ylabel=r"$D_i$")
axes[1].legend()
plt.tight_layout()
st.pyplot(fig2)
plt.close(fig2)
st.caption("How to read these charts. Left: each dot is one training reading; x = fitted value, y = residual (measured "
           "minus fitted). Good: a flat, even band around 0. Bad: a curve (the model misses a shape) or a funnel (noise "
           "changes with level). Right: Cook's distance, how much the fit would change if that one point were removed. "
           "Bars above the red dashed $4/n$ line are influential points worth checking.")
n_infl = int(np.sum(cooks > 4 / cooks.size))
if np.nanmax(cooks) > 1:
    st.warning(f"Max Cook's distance is $D_{{\\max}} = {np.nanmax(cooks):.2f}$ (above 1): a single point is steering the fit. Inspect it before trusting the coefficients.")
else:
    st.info(f"{n_infl} of {cooks.size} training points are above the $4/n = {4 / cooks.size:.3f}$ guide line; "
            f"max Cook's $D = {np.nanmax(cooks):.3f}$. A few above the line is normal with random noise.")

st.subheader(r"Coefficients (on scaled temperature $z = (T - 42.5)/82.5$)")
ci = np.asarray(res.conf_int(alpha=0.05))
_sup = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
coef = pd.DataFrame({"coef": res.params, "std err": res.bse, "t": res.tvalues, "p": res.pvalues,
                     "CI low": ci[:, 0], "CI high": ci[:, 1]},
                    index=[f"β{str(k).translate(str.maketrans('0123456789', '₀₁₂₃₄₅₆₇₈₉'))} · z{str(k).translate(_sup)}"
                           for k in range(degree + 1)])
st.dataframe(coef.style.format("{:.4g}"))
st.caption(r"How to read this table: one row per term $\hat\beta_k z^k$ ($k = 0$ intercept, $k = 1$ linear, $k = 2$ "
           r"quadratic, ...), with temperature rescaled to $z \in [-1, 1]$. coef $= \hat\beta_k$, the estimated value "
           r"(the same coloured numbers as in the live equation); std err $= \mathrm{SE}(\hat\beta_k)$, its uncertainty; "
           r"$t = \hat\beta_k / \mathrm{SE}(\hat\beta_k)$; $p$ = chance of a $|t|$ this large if the true coefficient were 0 "
           r"(small $p$, below 0.05, means the term is clearly real); CI low / high = 95 % confidence interval "
           r"$\hat\beta_k \pm t_{0.975}\,\mathrm{SE}(\hat\beta_k)$. An interval that contains 0 means the data cannot "
           "tell whether that term matters.")

st.subheader("Train vs test error for every degree (same data)")
rows = []
for d in range(1, 11):
    if n_tr <= d + 1:
        break
    r = sm.OLS(y[tr], design(t[tr], d)).fit()
    te_err = float(np.sqrt(np.mean((y[te] - r.predict(design(t[te], d))) ** 2))) if te.size else np.nan
    rows.append({"degree": d, "train RMSE": float(np.sqrt(np.mean(r.resid ** 2))), "test RMSE": te_err})
curve = pd.DataFrame(rows)
fig3, ax3 = new_figure("Bias-variance: train falls, test is U-shaped", r"polynomial degree $d$", r"RMSE ($\Omega$)")
ax3.plot(curve["degree"], curve["train RMSE"], "o-", label="train")
ax3.plot(curve["degree"], curve["test RMSE"], "o-", label="test")
ax3.axhline(noise, color="k", ls=":", label=rf"noise $\sigma = {noise:.2f}$")
ax3.axvline(degree, color="C3", alpha=0.4)
ax3.legend()
st.pyplot(fig3)
plt.close(fig3)
st.caption("How to read this chart: x = polynomial degree, y = RMSE. Blue = training error, orange = test error, "
           "dotted black = the noise sd, the red vertical line = your degree. Training error only goes down as the model "
           "gets more flexible. Test error falls, bottoms out, then rises: the bottom of the orange curve is the best degree.")
if len(curve) and curve["test RMSE"].notna().any():
    best_d = int(curve.loc[curve["test RMSE"].idxmin(), "degree"])
    if best_d == degree:
        st.success(f"Your degree ({degree}) gives the lowest test RMSE on this data set.")
    else:
        st.info(f"The lowest test RMSE on this data set is at degree {best_d}; you are at degree {degree}.")

st.info("Things to try: degree 1 vs 2 (the truth is quadratic: look at the residual curve); degree 10 with n = 20 "
        "(variance); one big outlier at high leverage (Cook's D jumps and the slope rotates); large noise (wider PI, "
        "CI shrinks as n grows but the PI does not).")
with st.expander("Key takeaways", expanded=False):
    st.markdown(
        "- OLS picks the coefficients that minimise the sum of squared residuals; polynomials are still 'linear' regression.\n"
        "- Judge a model on test data: train error always improves with flexibility, test error does not.\n"
        "- Read the residual plot: any visible shape means the model is missing something.\n"
        "- One high-leverage outlier can tilt the whole fit; Cook's distance finds it.\n"
        "- The confidence interval (the mean curve) shrinks with more data; the prediction interval (a new reading) never gets narrower than the noise.")
    st.markdown("**Key formula** (least-squares solution):")
    st.latex(r"\hat\beta = \arg\min_\beta \sum_{i=1}^{n} \left(y_i - x_i^\top \beta\right)^2 = (X^\top X)^{-1} X^\top y")
    st.markdown(
        "- $y_i$: the measured resistance of reading $i$; $n$: number of training readings.\n"
        "- $x_i$: the row of inputs for reading $i$: $(1, z, z^2, \\dots, z^d)$ with $z = (T - 42.5)/82.5$ and $d$ the degree.\n"
        "- $X$: all the $x_i$ rows stacked into a matrix; $\\beta$: the coefficients; $\\hat\\beta$: the fitted values of them.\n"
        "- $y_i - x_i^\\top\\beta$: the residual, the vertical miss for reading $i$.")
    st.markdown("**Go deeper:** `modules/b1_linear/m07_linear_regression/lesson.ipynb`")
module_nav("m07_linear_regression")
