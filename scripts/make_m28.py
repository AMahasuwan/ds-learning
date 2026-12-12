"""Generate the m28 ARIMA notebooks (lesson, assignment, solution) with nbformat.
Run: conda run -n ds_learning python scripts/make_m28.py
Idempotent: overwrites the three notebooks in modules/b4_bayesian_timeseries/m28_arima/.
Follows the full 8-part model template (course/module_template.md), same structure as make_m22.py.
"""
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
OUT = Path(__file__).resolve().parent.parent / "modules" / "b4_bayesian_timeseries" / "m28_arima"
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}
def md(text: str):
    return new_markdown_cell(text.strip("\n"))
def code(text: str):
    return new_code_cell(text.strip("\n"))
SETUP_LESSON = r"""
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats, signal
from statsmodels.tsa.stattools import acf, pacf, adfuller
from statsmodels.regression.linear_model import yule_walker
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from dslearn.data import arima_series, tester_drift_spc, kalman_drift_track
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m28_arima")
use_style()
warnings.filterwarnings("ignore")          # statsmodels start-value / convergence chatter
np.set_printoptions(precision=4, suppress=True)
pd.set_option("display.precision", 4)
"""
LESSON = []
# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m28 ARIMA (autoregressive integrated moving-average models): lesson
**Question the model answers:** *"My tester logs a reference voltage (or a contact resistance, or a lot yield) in time order. Is today's value related to yesterday's? Is the series wandering (drifting) or just noisy around a fixed level? What value should I expect for the next 20 touchdowns, with what uncertainty, and is a point really a special cause or just the memory of the process?"*
Most of the course so far assumed **independent** rows. Time-ordered test data is often not independent: a hot handler stays hot, a worn contactor stays worn, a calibration drifts slowly. ARIMA models describe that memory with three ingredients: **AR** (today depends on the last $p$ values), **I** (difference the series $d$ times to remove a wandering level) and **MA** (today depends on the last $q$ random shocks).
| Part | Content |
|---|---|
| 1 | How it thinks: white noise, AR(1) memory, random walk; what the memory looks like |
| 2 | The math: stationarity, autocovariance and ACF, AR(p) and the Yule-Walker equations, PACF and Durbin-Levinson, MA(q), ARMA, causality / invertibility, differencing (the $d$), unit roots and the ADF test, seasonal ARIMA, likelihood and AIC, Ljung-Box, forecasting with $\psi$-weights |
| 3 | Build it from scratch (NumPy): ACF, PACF, Yule-Walker, ADF regression, Ljung-Box, forecast and interval; matched to statsmodels |
| 4 | Statistics: ACF/PACF signatures for model identification, the $\pm 1.96/\sqrt n$ band, Yule-Walker vs maximum likelihood, AIC grid, the effective sample size of autocorrelated data |
| 5 | Data: equal spacing, order, gaps, outliers, transforms, how many points |
| 6 | Library: `ARIMA` / `SARIMAX` (every parameter), seasonal model, ARIMA(0,1,1) = EWMA |
| 7 | Failure modes, each with a check: over-differencing, under-differencing, missed seasonality, low power of ADF, a structural break |
| 8 | Apply to test data: Shewhart individuals limits on autocorrelated tester data (false alarms), the residual chart fix, drift forecast, graded assignment |
**Prerequisites:** m03 (normal distribution, variance of sums), m04 (likelihood, estimation, tests), m07 (least squares: the ADF test is a regression), m01 (solving linear systems: Yule-Walker).
**References used in this module**
- NIST/SEMATECH e-Handbook of Statistical Methods › 6.4.4.2. Stationarity › p.1843 (constant mean, variance and autocorrelation; differencing, trend removal and log transforms to reach stationarity).
- NIST/SEMATECH e-Handbook › 6.4.4.6. Box-Jenkins Model Identification › p.1856 (slow ACF decay = non-stationary; AR order from the PACF cut-off, MA order from the ACF cut-off; band $\pm 2/\sqrt N$; seasonal differencing).
- NIST/SEMATECH e-Handbook › 6.6.2.2. Model Identification › p.1972-1973 (run-sequence plot, difference, ACF / PACF of the differenced data, AIC to automate the choice).
- NIST/SEMATECH e-Handbook › 6.6.2.4. Model Validation › p.1979 (4-plot of the residuals, ACF of the residuals, Ljung-Box test of randomness).
"""),
code(SETUP_LESSON)]
# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks
Look at three series of 300 touchdowns, all built from the same random shocks $e_t$:
- **White noise** $y_t = e_t$: every reading is a fresh draw; no memory.
- **AR(1)** $y_t = 0.8\,y_{t-1} + e_t$: each reading keeps 80 % of the previous deviation. The series makes slow excursions but is always pulled back to its mean (it is **mean-reverting**, stationary).
- **Random walk** $y_t = y_{t-1} + e_t$: keeps 100 %. No pull back: the level wanders away and never returns (non-stationary, a **unit root**). Differencing it once, $y_t - y_{t-1} = e_t$, gives back white noise: that is the "I" in ARIMA.
The **autocorrelation function** (ACF) measures the memory: the correlation between the series and itself shifted by $k$ steps. White noise: zero after lag 0. AR(1): $0.8^k$, a geometric decay. Random walk: a very slow, almost linear decay (the NIST sign of non-stationarity).
**Analogy:** a thermostat-controlled oven. White noise = a perfect controller with sensor noise; AR(1) = a sluggish controller, a hot reading is followed by warm readings, then it settles; random walk = no controller at all, the temperature goes wherever the disturbances push it.
"""),
code(r"""
rng = np.random.default_rng(0)
e = rng.normal(size=300)
wn = e.copy()
ar1 = signal.lfilter([1.0], [1.0, -0.8], e)          # y_t = 0.8 y_{t-1} + e_t
rw = np.cumsum(e)                                     # y_t = y_{t-1} + e_t
fig, axes = plt.subplots(2, 3, figsize=(14, 6))
for j, (nm, s) in enumerate([("white noise", wn), (r"AR(1), $\phi=0.8$", ar1), ("random walk", rw)]):
    axes[0, j].plot(s, lw=0.9)
    axes[0, j].set(title=nm, xlabel="touchdown t")
    r = acf(s, nlags=30, fft=False)
    axes[1, j].bar(range(31), r, width=0.4)
    axes[1, j].axhspan(-1.96 / np.sqrt(len(s)), 1.96 / np.sqrt(len(s)), color="grey", alpha=0.2)
    axes[1, j].set(title="sample ACF", xlabel="lag k", ylim=(-0.3, 1.05))
axes[1, 1].plot(range(31), 0.8 ** np.arange(31), "r--", label=r"theory $0.8^k$")
axes[1, 1].legend()
plt.tight_layout()
plt.show()
""")]
# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math, step by step
### 2.1 Stationarity and the autocovariance
A series $\{y_t\}$ is (weakly) **stationary** when its mean, variance and autocovariances do not depend on $t$ (NIST 6.4.4.2):
$$E[y_t] = \mu,\qquad \gamma(k) = \operatorname{Cov}(y_t, y_{t+k})\ \text{for every } t,\qquad \rho(k) = \frac{\gamma(k)}{\gamma(0)}.$$
$\rho(k)$ is the **autocorrelation function**. From one observed series $y_1..y_n$ we estimate (the "biased" estimator, divisor $n$, which keeps the estimated autocovariance matrix positive definite):
$$\hat\gamma(k) = \frac1n\sum_{t=1}^{n-k}(y_t-\bar y)(y_{t+k}-\bar y),\qquad \hat\rho(k) = \hat\gamma(k)/\hat\gamma(0).$$
For white noise, $\hat\rho(k)\approx N(0, 1/n)$ for $k\ge1$, hence the $\pm1.96/\sqrt n$ band on ACF plots.
### 2.2 AR(1): mean, variance, ACF
$y_t - \mu = \phi(y_{t-1}-\mu) + e_t$, with $e_t$ white noise of variance $\sigma^2$ independent of the past. Take the variance of both sides under stationarity ($\operatorname{Var}(y_t) = \operatorname{Var}(y_{t-1}) = \gamma(0)$):
$$\gamma(0) = \phi^2\gamma(0) + \sigma^2 \quad\Longrightarrow\quad \gamma(0) = \frac{\sigma^2}{1-\phi^2},$$
which is finite and positive only if $|\phi| < 1$: **the stationarity condition**. Multiply by $(y_{t-k}-\mu)$ and take expectations ($e_t$ is uncorrelated with the past):
$$\gamma(k) = \phi\,\gamma(k-1) \quad\Longrightarrow\quad \rho(k) = \phi^k.$$
Substituting repeatedly, $y_t - \mu = \sum_{j\ge0}\phi^j e_{t-j}$: an AR(1) is an infinite moving average of past shocks with weights $\psi_j = \phi^j$.
### 2.3 AR(p) and the Yule-Walker equations
$y_t - \mu = \sum_{i=1}^p \phi_i (y_{t-i}-\mu) + e_t$, or with the backshift operator $B y_t = y_{t-1}$: $\phi(B)(y_t-\mu) = e_t$ with $\phi(B) = 1 - \phi_1 B - \dots - \phi_p B^p$. It is stationary (and causal) when all roots of $\phi(z) = 0$ lie **outside** the unit circle. For AR(2) this is the triangle $\phi_2 + \phi_1 < 1,\ \phi_2 - \phi_1 < 1,\ |\phi_2| < 1$.
Multiply by $(y_{t-k}-\mu)$, $k = 1..p$, and take expectations:
$$\gamma(k) = \sum_{i=1}^p \phi_i\,\gamma(k-i),\qquad k=1,\dots,p.$$
Divided by $\gamma(0)$, in matrix form (a symmetric Toeplitz system):
$$\underbrace{\begin{pmatrix}1 & \rho_1 & \cdots & \rho_{p-1}\\ \rho_1 & 1 & \cdots & \rho_{p-2}\\ \vdots & & \ddots & \vdots\\ \rho_{p-1} & \cdots & \rho_1 & 1\end{pmatrix}}_{R_p}\begin{pmatrix}\phi_1\\ \vdots\\ \phi_p\end{pmatrix} = \begin{pmatrix}\rho_1\\ \vdots\\ \rho_p\end{pmatrix},\qquad \sigma^2 = \gamma(0)\Big(1 - \sum_i \phi_i\rho_i\Big).$$
The **Yule-Walker estimator** plugs in $\hat\rho_k$ and solves. (The $\sigma^2$ formula is the $k=0$ equation: $\gamma(0) = \sum\phi_i\gamma(i) + \sigma^2$.)
### 2.4 Partial autocorrelation (PACF) and Durbin-Levinson
The PACF at lag $k$, $\alpha(k)$, is the correlation between $y_t$ and $y_{t-k}$ **after removing the linear effect of the lags in between**. It equals the last coefficient $\phi_{kk}$ of the best AR($k$) fit. For an AR($p$), $\alpha(k) = 0$ for $k>p$: the PACF **cuts off** at the AR order (NIST 6.4.4.6).
Solving the Yule-Walker system for every $k$ is done recursively (**Durbin-Levinson**):
$$\phi_{11} = \rho_1,\qquad \phi_{kk} = \frac{\rho_k - \sum_{j=1}^{k-1}\phi_{k-1,j}\,\rho_{k-j}}{1 - \sum_{j=1}^{k-1}\phi_{k-1,j}\,\rho_j},\qquad \phi_{k,j} = \phi_{k-1,j} - \phi_{kk}\,\phi_{k-1,k-j}.$$
### 2.5 MA(q)
$y_t - \mu = e_t + \theta_1 e_{t-1} + \dots + \theta_q e_{t-q} = \theta(B)e_t$. It is a finite weighted sum of shocks, so it is always stationary, and
$$\gamma(0) = \sigma^2\sum_{j=0}^q\theta_j^2,\qquad \gamma(k) = \sigma^2\sum_{j=0}^{q-k}\theta_j\theta_{j+k}\ (k\le q),\qquad \gamma(k) = 0\ (k>q),\quad \theta_0 = 1.$$
The ACF **cuts off** after lag $q$. MA(1): $\rho_1 = \theta/(1+\theta^2)$, which is at most 0.5 in absolute value. $\theta$ and $1/\theta$ give the same ACF; we pick the **invertible** one ($|\theta|<1$, roots of $\theta(z)$ outside the unit circle) so that the shocks can be recovered from the data: $e_t = y_t - \theta e_{t-1} = \sum_j (-\theta)^j y_{t-j}$.
### 2.6 ARMA(p, q) and the $\psi$-weights
$\phi(B)(y_t-\mu) = \theta(B)e_t$. Written as an infinite MA, $y_t - \mu = \psi(B)e_t = \sum_{j\ge0}\psi_j e_{t-j}$ with $\psi(B) = \theta(B)/\phi(B)$. Matching powers of $B$ in $\phi(B)\psi(B) = \theta(B)$:
$$\psi_0 = 1,\qquad \psi_j = \theta_j + \sum_{i=1}^{\min(j,p)}\phi_i\,\psi_{j-i}\quad(\theta_j = 0 \text{ for } j>q).$$
Both ACF and PACF of an ARMA **tail off** (no clean cut-off): that is why AIC is used to choose $p$ and $q$.
### 2.7 Differencing: the $d$ in ARIMA($p,d,q$)
If $y_t$ has a unit root (random-walk-like level) or a linear trend, its first difference $\nabla y_t = (1-B)y_t = y_t - y_{t-1}$ often is stationary. ARIMA($p,d,q$) means: **difference $d$ times, then fit ARMA($p,q$)**:
$$\phi(B)(1-B)^d y_t = c + \theta(B)e_t.$$
A linear trend $y_t = a + bt + u_t$ becomes $\nabla y_t = b + \nabla u_t$ (a constant). Rarely is $d>1$ needed; over-differencing creates an MA unit root (Part 7).
### 2.8 The unit-root test: augmented Dickey-Fuller (ADF)
Is $\phi = 1$? Write the AR(1) as $\nabla y_t = (\phi - 1)y_{t-1} + e_t = \beta y_{t-1} + e_t$. Unit root $\Leftrightarrow \beta = 0$. **ADF** adds $p$ lagged differences to soak up short-term autocorrelation, plus a constant (and optionally a trend):
$$\nabla y_t = \alpha + \beta\,y_{t-1} + \sum_{i=1}^{p}\delta_i\,\nabla y_{t-i} + \varepsilon_t,\qquad H_0: \beta = 0\ (\text{unit root}),\quad H_1: \beta<0\ (\text{stationary}).$$
The statistic is the ordinary least-squares $t$-ratio $\hat\beta/\operatorname{se}(\hat\beta)$, but under $H_0$ it does **not** follow a $t$ distribution: it follows the Dickey-Fuller distribution (critical value about $-2.87$ at 5 % with a constant instead of $-1.65$). statsmodels uses MacKinnon's tables for the p-value. Note the direction: a **small** p-value rejects the unit root (stationary).
### 2.9 Seasonal ARIMA
With a period $s$ (e.g. a handler temperature cycle of 24 touchdowns, a 3-shift day), SARIMA($p,d,q$)($P,D,Q$)$_s$ multiplies seasonal polynomials in $B^s$:
$$\phi(B)\,\Phi(B^s)\,(1-B)^d(1-B^s)^D y_t = \theta(B)\,\Theta(B^s)\,e_t.$$
$(1-B^s)$ is the seasonal difference $y_t - y_{t-s}$. Seasonal signatures: ACF spikes at lags $s, 2s, \dots$
### 2.10 Likelihood, AIC and Ljung-Box
For Gaussian shocks the exact likelihood is computed by the Kalman filter (m29) on the state-space form; with the one-step prediction errors (innovations) $v_t$ and their variances $F_t$:
$$\log L = -\frac12\sum_t\Big(\log 2\pi F_t + \frac{v_t^2}{F_t}\Big),\qquad \text{AIC} = -2\log L + 2k,$$
$k$ = number of estimated parameters (including $\sigma^2$). Lower AIC = better balance of fit and complexity (NIST 6.6.2.2). After fitting, the residuals must look like white noise. The **Ljung-Box** statistic pools the first $h$ residual autocorrelations (NIST 6.6.2.4):
$$Q_{LB} = n(n+2)\sum_{k=1}^{h}\frac{\hat\rho_k^2}{n-k}\ \sim\ \chi^2_{h-p-q}\ \text{under "residuals are white"}.$$
### 2.11 Forecasting with intervals
The best (minimum mean-squared-error) $h$-step forecast is the conditional expectation: run the model equation forward, replacing future shocks by 0 and future values by their forecasts. For AR(1): $\hat y_{n+h} = \mu + \phi^h(y_n - \mu)$, which decays to the mean. The forecast error is $y_{n+h} - \hat y_{n+h} = \sum_{j=0}^{h-1}\psi_j e_{n+h-j}$, so
$$\operatorname{Var}(\text{error}_h) = \sigma^2\sum_{j=0}^{h-1}\psi_j^2,\qquad \text{95 \% interval: } \hat y_{n+h} \pm 1.96\,\sigma\sqrt{\textstyle\sum_{j<h}\psi_j^2}.$$
For a stationary model the width converges to $\pm1.96\sqrt{\gamma(0)}$; for an integrated model ($d\ge1$) the $\psi_j$ do not decay and the fan keeps widening: the further out, the less you know.
""")]
# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy only)
Data: a simulated AR(2) with $\phi = (0.6, 0.25)$, 400 points. Six pieces, each matched to statsmodels:
1. `sample_acf` vs `acf(fft=False)`; 2. `pacf_dl` (Durbin-Levinson) vs `pacf(method="ldb")`; 3. `yw` vs `yule_walker(method="mle")`;
4. `adf_t` (OLS $t$-ratio) vs `adfuller(maxlag=p, autolag=None)`; 5. `ljung_box` vs `acorr_ljungbox`; 6. `psi_weights` + forecast vs `ARIMA(...).get_forecast`.
"""),
code(r"""
y = arima_series(400, phi=(0.6, 0.25), seed=0)
def sample_acf(x, nlags):
    x = np.asarray(x, float)
    n, xc = len(x), x - x.mean()
    g = np.array([xc[: n - k] @ xc[k:] / n for k in range(nlags + 1)])
    return g / g[0]
def pacf_dl(r, nlags):
    out, phi = [1.0], np.zeros(0)
    for k in range(1, nlags + 1):
        a = r[1] if k == 1 else (r[k] - phi @ r[k - 1:0:-1]) / (1 - phi @ r[1:k])
        phi = np.r_[phi - a * phi[::-1], a]
        out.append(a)
    return np.array(out)
def yw(x, p):
    x = np.asarray(x, float)
    n, xc = len(x), x - x.mean()
    g = np.array([xc[: n - k] @ xc[k:] / n for k in range(p + 1)])
    R = np.array([[g[abs(i - j)] for j in range(p)] for i in range(p)])
    phi = np.linalg.solve(R, g[1:])
    return phi, np.sqrt(g[0] - phi @ g[1:])
r = sample_acf(y, 20)
check_array("ACF from scratch = statsmodels acf", r, acf(y, nlags=20, fft=False), tol=1e-12)
check_array("PACF by Durbin-Levinson = statsmodels pacf(method='ldb')", pacf_dl(r, 10), pacf(y, nlags=10, method="ldb"), tol=1e-12)
phi_yw, sig_yw = yw(y, 2)
rho_sm, sig_sm = yule_walker(y, order=2, method="mle")
check_array("Yule-Walker phi = statsmodels yule_walker", phi_yw, rho_sm, tol=1e-12)
check("Yule-Walker sigma = statsmodels yule_walker", sig_yw, sig_sm, tol=1e-12)
check("PACF at lag p = last Yule-Walker coefficient", pacf_dl(r, 2)[2], phi_yw[-1], tol=1e-12)
print("Yule-Walker phi:", phi_yw.round(4), " true (0.6, 0.25);  sigma:", round(sig_yw, 4), " true 1")
"""),
md(r"""
Now the ADF regression (Part 2.8) with a fixed number of lagged differences, and the Ljung-Box statistic (2.10).
"""),
code(r"""
def adf_t(x, p):
    x = np.asarray(x, float)
    dx = np.diff(x)
    Y = dx[p:]
    X = np.column_stack([x[p:-1]] + [dx[p - i:-i] for i in range(1, p + 1)] + [np.ones(len(Y))])
    b, *_ = np.linalg.lstsq(X, Y, rcond=None)
    res = Y - X @ b
    s2 = res @ res / (len(Y) - X.shape[1])
    return b[0] / np.sqrt(s2 * np.linalg.inv(X.T @ X)[0, 0])
def ljung_box(x, h, df_model=0):
    n = len(x)
    rr = sample_acf(x, h)
    Q = n * (n + 2) * np.sum(rr[1:] ** 2 / (n - np.arange(1, h + 1)))
    return Q, stats.chi2.sf(Q, h - df_model)
rw400 = np.cumsum(np.random.default_rng(1).normal(size=400))
for nm, s in [("AR(2) series", y), ("random walk", rw400)]:
    ours = adf_t(s, 2)
    lib = adfuller(s, maxlag=2, autolag=None, regression="c")
    check(f"ADF t-statistic ({nm}) = adfuller", ours, lib[0], tol=1e-9)
    print(f"{nm:13s}: ADF stat {ours:7.3f}, p-value {lib[1]:.4f}, 5 % critical value {lib[4]['5%']:.3f}")
Q, pv = ljung_box(y, 10)
lb = acorr_ljungbox(y, lags=[10])
check("Ljung-Box Q = acorr_ljungbox", Q, lb["lb_stat"].iloc[0], tol=1e-9)
check("Ljung-Box p-value = acorr_ljungbox", pv, lb["lb_pvalue"].iloc[0], tol=1e-12)
print(f"Ljung-Box on the raw AR(2) series: Q = {Q:.1f}, p = {pv:.2g} -> strongly autocorrelated, as expected")
"""),
md(r"""
Finally the forecast. Fit AR(2) by maximum likelihood with statsmodels, take its parameters, and forecast 15 steps by hand with the recursion of 2.11 and the $\psi$-weights.
"""),
code(r"""
def psi_weights(phi, theta, h):
    phi, theta = np.atleast_1d(phi), np.atleast_1d(theta)
    psi = np.zeros(h)
    psi[0] = 1.0
    for j in range(1, h):
        psi[j] = (theta[j - 1] if j - 1 < len(theta) else 0.0) + sum(phi[i] * psi[j - 1 - i] for i in range(min(j, len(phi))))
    return psi
fit = ARIMA(y, order=(2, 0, 0)).fit()
mu, a1, a2, s2 = fit.params                    # 'const' is the MEAN for d = 0, then ar.L1, ar.L2, sigma2
H = 15
hist = [y[-2] - mu, y[-1] - mu]
for _ in range(H):
    hist.append(a1 * hist[-1] + a2 * hist[-2])
fc_ours = mu + np.array(hist[2:])
se_ours = np.sqrt(s2 * np.cumsum(psi_weights([a1, a2], [], H) ** 2))
fc = fit.get_forecast(H)
check_array("forecast mean by recursion = get_forecast", fc_ours, fc.predicted_mean, tol=1e-9)
check_array("forecast sd from psi-weights = get_forecast se_mean", se_ours, fc.se_mean, tol=1e-9)
ci = fc.conf_int(alpha=0.05)
check_array("95 % interval = mean +- 1.96 sd", np.c_[fc_ours - stats.norm.ppf(0.975) * se_ours, fc_ours + stats.norm.ppf(0.975) * se_ours], ci, tol=1e-9)
check("long-horizon sd -> sqrt(gamma(0))", se_ours[-1], np.sqrt(s2 * np.sum(psi_weights([a1, a2], [], 400) ** 2)), tol=0.05)
fig, ax = new_figure("AR(2): last 80 points and a 15-step forecast with 95 % interval", "t", "y")
ax.plot(np.arange(320, 400), y[320:], color="C0")
tt = np.arange(400, 400 + H)
ax.plot(tt, fc_ours, color="C1", label="forecast")
ax.fill_between(tt, ci[:, 0], ci[:, 1], color="C1", alpha=0.25, label="95 % interval")
ax.axhline(mu, color="grey", ls=":", label=r"mean $\mu$")
ax.legend()
plt.show()
""")]
# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. The statistics behind it
### 4.1 Model identification from ACF and PACF (Box-Jenkins, NIST 6.4.4.6)
| Model | ACF | PACF |
|---|---|---|
| white noise | all inside the band | all inside the band |
| AR($p$) | tails off (geometric / damped sine) | **cuts off after lag $p$** |
| MA($q$) | **cuts off after lag $q$** | tails off |
| ARMA($p,q$) | tails off | tails off |
| non-stationary (unit root, trend) | very slow, almost linear decay | huge spike at lag 1 near 1 |
| seasonal, period $s$ | spikes at $s, 2s, \dots$ | spike at $s$ |
The band $\pm1.96/\sqrt n$ assumes white noise; with 20 lags you expect about one bar outside by chance.
"""),
code(r"""
sims = {"AR(2) (0.6, 0.25)": arima_series(500, phi=(0.6, 0.25), seed=2),
        "MA(1) theta=0.8": arima_series(500, phi=(), theta=(0.8,), seed=2),
        "ARMA(1,1) (0.7, 0.4)": arima_series(500, phi=(0.7,), theta=(0.4,), seed=2)}
fig, axes = plt.subplots(2, 3, figsize=(14, 6))
band = 1.96 / np.sqrt(500)
for j, (nm, s) in enumerate(sims.items()):
    for i, (f, lab) in enumerate([(acf(s, nlags=15, fft=False), "ACF"), (pacf(s, nlags=15, method="ldb"), "PACF")]):
        axes[i, j].bar(range(16), f, width=0.4)
        axes[i, j].axhspan(-band, band, color="grey", alpha=0.2)
        axes[i, j].set(title=f"{nm}: {lab}", xlabel="lag", ylim=(-0.6, 1.05))
plt.tight_layout()
plt.show()
th = 0.8
check("MA(1) sample ACF at lag 1 close to theta/(1+theta^2)", acf(sims["MA(1) theta=0.8"], nlags=1, fft=False)[1], th / (1 + th ** 2), tol=0.06)
"""),
md(r"""
### 4.2 Yule-Walker vs maximum likelihood
Yule-Walker is a method-of-moments estimator: fast, always stationary, but inefficient for MA terms (it cannot estimate them at all) and biased in short series with $\phi$ near 1. statsmodels `ARIMA` uses exact Gaussian maximum likelihood through the Kalman filter. For a pure AR with a few hundred points they agree closely:
"""),
code(r"""
print("Yule-Walker:", phi_yw.round(4), "  MLE (ARIMA):", np.array([a1, a2]).round(4))
check("YW and MLE agree for a long pure-AR series", float(np.abs(phi_yw - np.array([a1, a2])).max()), 0.0, tol=0.02)
"""),
md(r"""
### 4.3 Choosing $p$ and $q$ with AIC
Fit a small grid and keep the lowest AIC (NIST 6.6.2.2). Always confirm the winner with the residual Ljung-Box test: AIC picks the best of the candidates, not necessarily a good model.
"""),
code(r"""
yarma = sims["ARMA(1,1) (0.7, 0.4)"]
rows = []
for p in range(3):
    for q in range(3):
        f_ = ARIMA(yarma, order=(p, 0, q)).fit()
        rows.append({"p": p, "q": q, "AIC": f_.aic, "BIC": f_.bic, "LB p-value (h=10)": acorr_ljungbox(f_.resid, lags=[10], model_df=p + q)["lb_pvalue"].iloc[0]})
grid = pd.DataFrame(rows).sort_values("AIC")
display(grid.round(3))
best = grid.iloc[0]
print(f"AIC choice: ARMA({int(best.p)},{int(best.q)}); the data were generated as ARMA(1,1)")
"""),
md(r"""
### 4.4 Autocorrelation shrinks your effective sample size
For AR(1) data the variance of the sample mean is not $\gamma(0)/n$ but approximately
$$\operatorname{Var}(\bar y) \approx \frac{\gamma(0)}{n}\cdot\frac{1+\phi}{1-\phi}\quad\Longrightarrow\quad n_{\text{eff}} = n\,\frac{1-\phi}{1+\phi}.$$
With $\phi = 0.8$, 200 touchdowns carry the information of about 22 independent ones. Confidence intervals and t-tests that assume independence are far too narrow. Monte-Carlo check:
"""),
code(r"""
rng = np.random.default_rng(5)
phi_ = 0.8
E_ = rng.normal(size=(4000, 400))
sims_ar = signal.lfilter([1.0], [1.0, -phi_], E_, axis=1)[:, 200:]      # 200 burn-in, keep 200
var_mean_mc = sims_ar.mean(1).var()
gamma0 = 1 / (1 - phi_ ** 2)
print(f"Var(mean): Monte Carlo {var_mean_mc:.4f}, naive gamma0/n {gamma0 / 200:.4f}, AR(1) formula {gamma0 / 200 * (1 + phi_) / (1 - phi_):.4f}")
check("Var(mean) of AR(1) ~ gamma0/n (1+phi)/(1-phi)", var_mean_mc / (gamma0 / 200 * (1 + phi_) / (1 - phi_)), 1.0, tol=0.12)
""")]
# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data: what ARIMA needs
| Topic | What to do | Why |
|---|---|---|
| Order | sort by the real time stamp (touchdown index, test end time), per tester / per site | ARIMA is about the order; a shuffled series has no autocorrelation |
| Spacing | equally spaced steps (every touchdown, every lot, every day); aggregate irregular data to a regular grid | $\phi$ means "per step"; irregular gaps break that meaning |
| One series per source | model each tester / handler / site separately (or add the source as a regressor) | interleaving two testers creates fake lag-1 structure |
| Missing values | short gaps: statsmodels state-space models handle NaN natively (Kalman filter, m29); long gaps: split the series | interpolation invents smooth memory |
| Outliers | flag tester glitches first (a single huge value distorts the ACF and the AR fit); use an intervention dummy in `exog` for known events | ACF and least squares are not robust |
| Transform | log for positive, multiplicative data (leakage, yield odds); logit for yields near 0 or 1 | stabilises the variance (NIST 6.4.4.2) |
| Stationarity | run-sequence plot + ACF + ADF; difference or detrend when needed | ARMA assumes stationarity |
| Length | at least ~50 points for identification, ~100+ for seasonal models (several full periods) | ACF estimates have sd $\approx 1/\sqrt n$ |
| Known events | probe-card change, recalibration: model them as steps (`exog`) or split the series | otherwise they look like a unit root (Part 7) |
""")]
# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library versions: statsmodels
### 6.1 `statsmodels.tsa.arima.model.ARIMA(endog, exog=None, order=(p, d, q), seasonal_order=(P, D, Q, s), trend=None, ...)`
| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `endog` | the series, in time order | 1-D array / pandas Series with a regular index | the model only knows the order |
| `exog` | extra regressors (temperature, a recalibration step dummy) | `None` unless you have a known cause | turns ARIMA into regression with ARMA errors |
| `order=(p, d, q)` | AR lags, number of differences, MA lags | from ACF/PACF + AIC grid, usually $p, q \le 2$, $d \in \{0, 1\}$ | small models forecast better and are interpretable |
| `seasonal_order=(P, D, Q, s)` | the same for the seasonal part with period $s$ | `(0, 0, 0, 0)` unless the ACF shows spikes at $s$ | each seasonal term costs data (several periods) |
| `trend` | deterministic part: `"n"` none, `"c"` constant, `"t"` linear, `"ct"` both | default: `"c"` when $d=0$, `"n"` when $d\ge1$ (for $d=1$ use `"t"` to allow a drift) | with $d=1$ a constant in the differences is a linear trend in the level |
| `enforce_stationarity`, `enforce_invertibility` | keep the estimates inside the stationary / invertible region | `True` | avoids explosive forecasts |
| `concentrate_scale` | profile $\sigma^2$ out of the likelihood | `False` | default output reports `sigma2` as a parameter |
| `missing` | how NaN in `endog` is handled | `"none"` (the Kalman filter skips them) | no imputation needed |
`fit(method=...)`: default `"statespace"` (exact MLE by the Kalman filter, m29); `"yule_walker"`, `"burg"`, `"innovations_mle"`, `"hannan_rissanen"` are faster approximations. Important outputs: `params` (note: for $d=0$ `const` is the **mean** $\mu$, not the intercept $c = \mu(1-\sum\phi_i)$), `aic`, `bic`, `resid`, `get_forecast(h)` (`.predicted_mean`, `.se_mean`, `.conf_int(alpha)`), `plot_diagnostics()` (the NIST 4-plot idea), `test_serial_correlation("ljungbox")`.
Related functions used here: `acf(x, nlags, fft)`, `pacf(x, nlags, method)` (`"ldb"` / `"ywm"` = Durbin-Levinson on the biased ACF; the default `"ywadjusted"` uses divisor $n-k$), `adfuller(x, maxlag, regression, autolag)` (`autolag="AIC"` picks the lag count; `regression="c"` constant, `"ct"` constant + trend), `acorr_ljungbox(resid, lags, model_df)` (set `model_df = p + q` for residuals).
### 6.2 Seasonal example: a handler temperature cycle of 24 touchdowns
"""),
code(r"""
sea = tester_drift_spc(400, phi=0.6, shift_period=24, shift_amp=1.0, seed=1)["vref_mv"].to_numpy()
f_ns = ARIMA(sea, order=(1, 0, 0)).fit()
f_s = SARIMAX(sea, order=(1, 0, 0), seasonal_order=(0, 1, 1, 24)).fit(disp=False)
lb_ns = acorr_ljungbox(f_ns.resid, lags=[48], model_df=1)["lb_pvalue"].iloc[0]
lb_s = acorr_ljungbox(f_s.resid[25:], lags=[48], model_df=2)["lb_pvalue"].iloc[0]
print(f"AR(1) only:                 AIC {f_ns.aic:7.1f}, Ljung-Box p (h=48) {lb_ns:.3g}")
print(f"SARIMA(1,0,0)(0,1,1)_24:    AIC {f_s.aic:7.1f}, Ljung-Box p (h=48) {lb_s:.3g}")
fig, axes = plt.subplots(1, 2, figsize=(13, 3.5))
axes[0].bar(range(61), acf(f_ns.resid, nlags=60, fft=False), width=0.4)
axes[0].set(title="ACF of AR(1) residuals: spikes at 24, 48 = missed season", xlabel="lag")
axes[1].bar(range(61), acf(f_s.resid[25:], nlags=60, fft=False), width=0.4)
axes[1].set(title="ACF of seasonal model residuals", xlabel="lag")
for a_ in axes:
    a_.axhspan(-1.96 / 20, 1.96 / 20, color="grey", alpha=0.2)
plt.tight_layout()
plt.show()
check("seasonal model has lower AIC", bool(f_s.aic < f_ns.aic), True)
"""),
md(r"""
### 6.3 ARIMA(0,1,1) is the EWMA
For $\nabla y_t = e_t + \theta e_{t-1}$, the one-step forecast obeys $\hat y_{t+1} = y_t + \theta e_t = y_t + \theta(y_t - \hat y_t)$, i.e.
$$\hat y_{t+1} = \lambda\,y_t + (1-\lambda)\,\hat y_t,\qquad \lambda = 1 + \theta.$$
That is exactly the exponentially weighted moving average of SPC (the EWMA chart): an EWMA is the optimal forecaster when the process mean is a random walk observed with noise (the local-level model of m29).
"""),
code(r"""
ll = kalman_drift_track(400, q=0.05, r=1.0, seed=0)["z"].to_numpy()
f011 = ARIMA(ll, order=(0, 1, 1)).fit()
lam = 1 + f011.params[0]
s_ = ll[0]
for t in range(1, len(ll)):
    s_ = lam * ll[t] + (1 - lam) * s_
check("EWMA with lambda = 1 + theta = ARIMA(0,1,1) one-step forecast", s_, f011.forecast(1)[0], tol=1e-6)
print(f"theta = {f011.params[0]:.3f}  ->  EWMA lambda = {lam:.3f}")
""")]
# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes, each with a check you can run
| Failure | Symptom | Check |
|---|---|---|
| Under-differencing | ACF decays very slowly; AR coefficient near 1; forecasts revert to a mean that does not exist | ADF test; ACF of the level vs of the difference |
| Over-differencing | lag-1 ACF of the differenced series near $-0.5$; fitted MA coefficient near $-1$ (MA unit root) | difference of a stationary series: $\hat\theta \approx -1$ (7.1) |
| Missed seasonality | residual ACF spikes at $s, 2s$; Ljung-Box with $h \ge 2s$ fails | 6.2 |
| Low power of ADF | $\phi = 0.97$ looks like a unit root in 100 points | rejection rate by simulation (7.2) |
| Structural break | a single step (probe-card change, recalibration) makes ADF accept a unit root and the ACF decay slowly | plot the run sequence; model the step in `exog` (7.3) |
| Over-fitted orders | many parameters, tiny AIC gain, unstable coefficients | compare AIC / BIC; coefficients with large standard errors; holdout forecast error |
| Residuals not white | Ljung-Box p < 0.05 | add a lag, a seasonal term, or a regressor |
### 7.1 Over-differencing a stationary AR(1)
"""),
code(r"""
x7 = arima_series(500, phi=(0.5,), seed=7)
f_over = ARIMA(np.diff(x7), order=(1, 0, 1), trend="n").fit()
print("lag-1 ACF of the differenced series:", round(acf(np.diff(x7), nlags=1, fft=False)[1], 3), " (theory for an over-differenced white noise: -0.5)")
print("MA coefficient after over-differencing:", round(f_over.params[1], 3), " -> close to -1: the difference must be undone")
check("over-differencing gives an MA coefficient near -1", bool(f_over.params[1] < -0.85), True)
"""),
md(r"""
### 7.2 How often does ADF detect a stationary but slow process? (power)
"""),
code(r"""
rng = np.random.default_rng(11)
rows = []
for phi_t in [0.5, 0.9, 0.97]:
    for n_ in [100, 400]:
        E_ = rng.normal(size=(150, n_ + 100))
        S_ = signal.lfilter([1.0], [1.0, -phi_t], E_, axis=1)[:, 100:]
        rej = np.mean([adfuller(s, maxlag=1, autolag=None)[1] < 0.05 for s in S_])
        rows.append({"phi": phi_t, "n": n_, "share rejecting the unit root": rej})
display(pd.DataFrame(rows).pivot(index="phi", columns="n", values="share rejecting the unit root").round(2))
"""),
md(r"""
With $\phi = 0.97$ and 100 points the ADF test usually **fails** to reject the unit root although the process is stationary. "Not rejected" is not "proven unit root": combine the test with the plot and with physics (can a reference voltage really wander without bound?).
### 7.3 A single step looks like a unit root
"""),
code(r"""
step = arima_series(400, phi=(0.3,), seed=8) + np.where(np.arange(400) >= 200, 4.0, 0.0)
p_plain = adfuller(step, maxlag=2, autolag=None)[1]
fit_step = ARIMA(step, exog=(np.arange(400) >= 200).astype(float), order=(1, 0, 0)).fit()
print(f"ADF p-value ignoring the step: {p_plain:.3f};  AR coefficient without exog: {ARIMA(step, order=(1, 0, 0)).fit().params[1]:.3f};  with the step as exog: {fit_step.params[2]:.3f} (true 0.3)")
check("modelling the step recovers phi close to 0.3", fit_step.params[2], 0.3, tol=0.12)
""")]
# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to test data: autocorrelated SPC on a tester reference voltage
**Set-up.** A tester measures its 2.5 V reference at every touchdown (`tester_drift_spc`). Thermal and contact memory make the readings AR(1) with $\phi = 0.8$ around 2500 mV. Phase I = the first 200 touchdowns (in control); Phase II = the next 200, where we add a calibration drift.
**Why Shewhart limits fail.** The individuals (I-MR) chart estimates $\sigma$ from the average moving range $\overline{MR}/d_2$ with $d_2 = 1.128$. For AR(1) data, $\operatorname{Var}(y_t - y_{t-1}) = 2\gamma(0)(1-\phi)$, so
$$\hat\sigma_{MR} \approx \sqrt{\gamma(0)}\sqrt{1-\phi} \quad(\phi = 0.8:\ 0.45\,\sqrt{\gamma(0)}),$$
the $\pm3\hat\sigma$ limits sit at about $\pm1.34$ true sd, and roughly 18 % of in-control points alarm. Positive autocorrelation makes the chart **cry wolf**; negative autocorrelation does the opposite.
**The fix (special-cause chart).** Fit the AR model on Phase I and chart the **one-step residuals** $\hat e_t = y_t - \hat\mu - \hat\phi(y_{t-1}-\hat\mu)$, which are close to white noise, with ordinary individuals limits. A real shift shows up in the residuals at the moment it happens. Alternative: an EWMA chart (6.3) or a Kalman filter (m29) to track a slowly moving mean.
"""),
code(r"""
ph1 = tester_drift_spc(200, phi=0.8, sigma=0.5, seed=4)["vref_mv"].to_numpy()
ph2 = tester_drift_spc(200, phi=0.8, sigma=0.5, drift_per_100=1.5, seed=40)["vref_mv"].to_numpy()
mr_bar = np.mean(np.abs(np.diff(ph1)))
sig_mr = mr_bar / 1.128
cl = ph1.mean()
ucl, lcl = cl + 3 * sig_mr, cl - 3 * sig_mr
fa_ind = np.mean((ph1 > ucl) | (ph1 < lcl))
(phi_hat,), sig_e = yw(ph1, 1)
res1 = ph1[1:] - cl - phi_hat * (ph1[:-1] - cl)
sig_res = np.mean(np.abs(np.diff(res1))) / 1.128
fa_res = np.mean(np.abs(res1) > 3 * sig_res)
both = np.r_[ph1, ph2]
res_all = both[1:] - cl - phi_hat * (both[:-1] - cl)
print(f"Phase I: sd {ph1.std(ddof=1):.3f} mV, MR-based sigma {sig_mr:.3f} mV (ratio {sig_mr / ph1.std(ddof=1):.2f}, theory sqrt(1-phi) = {np.sqrt(0.2):.2f})")
print(f"individuals chart false-alarm rate on in-control data: {fa_ind:.1%}  (nominal 0.27 %)")
print(f"AR(1) fit: phi = {phi_hat:.3f}; residual chart false-alarm rate: {fa_res:.1%}")
check("Shewhart on AR(1) data: far more than 0.27 % false alarms", bool(fa_ind > 0.05), True)
check("residual chart false-alarm rate is small", bool(fa_res < 0.03), True)
fig, axes = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True)
tt = np.arange(400)
axes[0].plot(tt, both, lw=0.9)
for v_, ls in [(ucl, "--"), (lcl, "--"), (cl, ":")]:
    axes[0].axhline(v_, color="r" if ls == "--" else "grey", ls=ls)
axes[0].axvline(199.5, color="k", lw=1)
axes[0].set(ylabel="vref (mV)", title="Individuals chart on the raw readings (limits from MR): alarms everywhere")
axes[1].plot(tt[1:], res_all, lw=0.9, color="C2")
for v_ in (3 * sig_res, -3 * sig_res):
    axes[1].axhline(v_, color="r", ls="--")
axes[1].axvline(199.5, color="k", lw=1)
axes[1].set(xlabel="touchdown (Phase I | Phase II with drift)", ylabel="AR(1) residual (mV)", title="Special-cause chart: one-step AR(1) residuals")
plt.tight_layout()
plt.show()
"""),
md(r"""
A slow drift is **hard** to see in the residual chart: the AR model treats a slow drift as "memory" and the residuals only shift by $(1-\hat\phi)\times$ the drift step. For a drift, look at the level instead: fit an ARIMA with $d = 1$ (or a Kalman local-level model, m29) and forecast when the reference will cross a spec limit.
"""),
code(r"""
f_drift = ARIMA(both, order=(1, 1, 0), trend="t").fit()
H = 100
fcd = f_drift.get_forecast(H)
mean_d, ci_d = fcd.predicted_mean, fcd.conf_int(alpha=0.05)
spec = 2504.0
cross = np.where(ci_d[:, 1] > spec)[0]
print("ARIMA(1,1,0) with drift: params", dict(zip(f_drift.param_names, np.round(f_drift.params, 4))))
print(f"first touchdown at which the 95 % upper band exceeds {spec} mV:", (400 + cross[0]) if cross.size else "none in 100 steps")
fig, ax = new_figure("Calibration drift: ARIMA(1,1,0) + drift forecast fan", "touchdown", "vref (mV)", figsize=(12, 4))
ax.plot(tt, both, lw=0.8)
th_ = np.arange(400, 400 + H)
ax.plot(th_, mean_d, color="C1")
ax.fill_between(th_, ci_d[:, 0], ci_d[:, 1], color="C1", alpha=0.25)
ax.axhline(spec, color="r", ls="--", label="spec limit")
ax.legend()
plt.show()
"""),
md(r"""
**Reading the result.**
- With $\phi = 0.8$ the raw individuals chart alarms on a large share of in-control touchdowns because $\overline{MR}$ sees only the small step-to-step changes, not the slow excursions. Do not "fix" it by widening limits by eye.
- The AR(1) residual chart is close to its nominal false-alarm rate and catches **sudden** changes; slow drifts need a level model (ARIMA with $d=1$ + drift, EWMA, Kalman) and a forecast against the spec limit.
- The ARIMA fan widens with the horizon: a recalibration decision should use the upper band, not the mean forecast.
**What this result does and does not support.** It supports "on this tester, consecutive reference readings are strongly autocorrelated, the textbook I-MR limits are invalid, and residual-based limits restore a sensible false-alarm rate". It does **not** support: one $\phi$ for all testers (fit each one), a forecast far beyond the data (a 100-step fan rests on the drift being constant), or treating ADF non-rejection as proof of a unit root (7.2).
### Summary
- Stationary = constant mean, variance and autocorrelation; check with the run plot, the ACF and the ADF test; difference ($d$) or detrend otherwise.
- AR($p$): PACF cuts off at $p$; Yule-Walker $R_p\phi = \rho$. MA($q$): ACF cuts off at $q$. ARMA: both tail off, choose by AIC and confirm with Ljung-Box.
- Forecast = run the model forward with future shocks set to 0; the variance is $\sigma^2\sum_{j<h}\psi_j^2$.
- Autocorrelated SPC data breaks Shewhart limits ($\hat\sigma_{MR} \approx \sigma\sqrt{1-\phi}$); chart the model residuals or use EWMA (= ARIMA(0,1,1)).
Now open `assignment.ipynb`.
""")]
# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = r"""
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import acf, pacf, adfuller
from statsmodels.regression.linear_model import yule_walker
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.arima.model import ARIMA
from dslearn.data import tester_drift_spc
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m28_arima")
warnings.filterwarnings("ignore")
x = tester_drift_spc(300, phi=0.75, sigma=0.4, seed=7)["vref_mv"].to_numpy()       # in-control, autocorrelated
rw = np.cumsum(np.random.default_rng(6).normal(size=300))                          # a random walk for the ADF task
print(len(x), x[:3].round(3))
"""
TASKS = [
    (r"""**Task 1 (sample ACF).** Write `sample_acf(s, nlags)`: centre `s`, compute $\hat\gamma(k) = \frac1n\sum_{t}(s_t-\bar s)(s_{t+k}-\bar s)$ for $k=0..$`nlags` and return $\hat\rho(k) = \hat\gamma(k)/\hat\gamma(0)$. Store `r = sample_acf(x, 20)`.""",
     "def sample_acf(s, nlags):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nr = None",
     "def sample_acf(s, nlags):\n    s = np.asarray(s, float)\n    n, c = len(s), s - s.mean()\n    g = np.array([c[: n - k] @ c[k:] / n for k in range(nlags + 1)])\n    return g / g[0]\n\n\nr = sample_acf(x, 20)",
     r"""check_array("T1 r = statsmodels acf", r, acf(x, nlags=20, fft=False), tol=1e-10)
check("T1 r[0] = 1", r[0], 1.0)"""),
    (r"""**Task 2 (PACF by Durbin-Levinson).** Write `pacf_dl(r, nlags)` returning the PACF values for lags $0..$`nlags` (lag 0 = 1) with the recursion of Part 2.4. Store `pa = pacf_dl(r, 10)`.""",
     "def pacf_dl(r, nlags):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\npa = None",
     "def pacf_dl(r, nlags):\n    out, phi = [1.0], np.zeros(0)\n    for k in range(1, nlags + 1):\n        a = r[1] if k == 1 else (r[k] - phi @ r[k - 1:0:-1]) / (1 - phi @ r[1:k])\n        phi = np.r_[phi - a * phi[::-1], a]\n        out.append(a)\n    return np.array(out)\n\n\npa = pacf_dl(r, 10)",
     r"""check_array("T2 pa = statsmodels pacf(method='ldb')", pa, pacf(x, nlags=10, method="ldb"), tol=1e-10)
check("T2 PACF beyond lag 1 is small (AR(1) data)", bool(np.all(np.abs(pa[2:]) < 3 / np.sqrt(len(x)))), True)"""),
    (r"""**Task 3 (Yule-Walker).** Write `yw(s, p)` returning `(phi, sigma)`: the AR($p$) coefficients from $R_p\phi = \gamma_{1..p}$ (biased autocovariances) and $\sigma = \sqrt{\gamma(0) - \phi^\top\gamma_{1..p}}$. Store `phi1, sig1 = yw(x, 1)`.""",
     "def yw(s, p):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nphi1, sig1 = None, None",
     "def yw(s, p):\n    s = np.asarray(s, float)\n    n, c = len(s), s - s.mean()\n    g = np.array([c[: n - k] @ c[k:] / n for k in range(p + 1)])\n    R = np.array([[g[abs(i - j)] for j in range(p)] for i in range(p)])\n    phi = np.linalg.solve(R, g[1:])\n    return phi, float(np.sqrt(g[0] - phi @ g[1:]))\n\n\nphi1, sig1 = yw(x, 1)",
     r"""_r3, _s3 = yule_walker(x, order=1, method="mle")
check_array("T3 phi1 = yule_walker", phi1, _r3, tol=1e-10)
check("T3 sig1 = yule_walker sigma", sig1, _s3, tol=1e-10)
_r2, _s2 = yule_walker(x, order=2, method="mle")
check_array("T3 yw(x, 2) = yule_walker order 2", yw(x, 2)[0], _r2, tol=1e-10)"""),
    (r"""**Task 4 (Shewhart individuals limits fail).** Store `sig_mr` = average moving range / 1.128, `ucl`, `lcl` = mean of `x` $\pm 3$`sig_mr`, and `fa_rate` = share of points of `x` outside the limits. Also store `ratio` = `sig_mr` / the sample sd of `x` (ddof=1).""",
     "sig_mr = None  # YOUR CODE HERE\nucl, lcl = None, None\nfa_rate = None\nratio = None",
     "sig_mr = np.mean(np.abs(np.diff(x))) / 1.128\nucl, lcl = x.mean() + 3 * sig_mr, x.mean() - 3 * sig_mr\nfa_rate = float(np.mean((x > ucl) | (x < lcl)))\nratio = sig_mr / x.std(ddof=1)",
     r"""_sm = np.mean(np.abs(np.diff(x))) / 1.128
check("T4 sig_mr", sig_mr, _sm, tol=1e-10)
check("T4 fa_rate", fa_rate, float(np.mean(np.abs(x - x.mean()) > 3 * _sm)), tol=1e-12)
check("T4 ratio", ratio, _sm / x.std(ddof=1), tol=1e-10)
check("T4 false alarms far above 0.27 %", bool(fa_rate > 0.02), True)"""),
    (r"""**Task 5 (residual chart).** With `phi1` and the mean of `x`, store `res` = the one-step AR(1) residuals $y_t - \bar y - \hat\phi(y_{t-1} - \bar y)$ for $t = 2..n$ (length $n-1$), and `fa_res` = share of `res` outside $\pm 3\,\overline{MR}_{res}/1.128$.""",
     "res = None  # YOUR CODE HERE\nfa_res = None",
     "res = x[1:] - x.mean() - phi1[0] * (x[:-1] - x.mean())\nfa_res = float(np.mean(np.abs(res) > 3 * np.mean(np.abs(np.diff(res))) / 1.128))",
     r"""_ph = yule_walker(x, order=1, method="mle")[0][0]
_res = x[1:] - x.mean() - _ph * (x[:-1] - x.mean())
check_array("T5 res", res, _res, tol=1e-9)
check("T5 fa_res", fa_res, float(np.mean(np.abs(_res) > 3 * np.mean(np.abs(np.diff(_res))) / 1.128)), tol=1e-12)
check("T5 residual chart false alarms below the raw chart", bool(fa_res < fa_rate), True)"""),
    (r"""**Task 6 (Ljung-Box).** Write `ljung_box(s, h, df_model=0)` returning `(Q, pvalue)` with $Q = n(n+2)\sum_{k=1}^h\hat\rho_k^2/(n-k)$ and the $\chi^2_{h-\text{df\_model}}$ upper tail. Store `Q_raw, p_raw = ljung_box(x, 10)` and `Q_res, p_res = ljung_box(res, 10, 1)`.""",
     "def ljung_box(s, h, df_model=0):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nQ_raw, p_raw = None, None\nQ_res, p_res = None, None",
     "def ljung_box(s, h, df_model=0):\n    n = len(s)\n    rr = sample_acf(s, h)\n    Q = n * (n + 2) * np.sum(rr[1:] ** 2 / (n - np.arange(1, h + 1)))\n    return float(Q), float(stats.chi2.sf(Q, h - df_model))\n\n\nQ_raw, p_raw = ljung_box(x, 10)\nQ_res, p_res = ljung_box(res, 10, 1)",
     r"""_lb = acorr_ljungbox(x, lags=[10])
check("T6 Q_raw", Q_raw, _lb["lb_stat"].iloc[0], tol=1e-8)
check("T6 p_raw", p_raw, _lb["lb_pvalue"].iloc[0], tol=1e-12)
_lb2 = acorr_ljungbox(_res, lags=[10], model_df=1)
check("T6 Q_res", Q_res, _lb2["lb_stat"].iloc[0], tol=1e-8)
check("T6 p_res", p_res, _lb2["lb_pvalue"].iloc[0], tol=1e-10)
check("T6 raw series is autocorrelated, residuals are not (p > 0.05)", bool(p_raw < 0.001 and p_res > 0.05), True)"""),
    (r"""**Task 7 (ADF by hand).** Write `adf_t(s, p)`: OLS of $\nabla y_t$ on $[y_{t-1}, \nabla y_{t-1}, \dots, \nabla y_{t-p}, 1]$ and return the $t$-ratio of the $y_{t-1}$ coefficient. Store `adf_x = adf_t(x, 1)` and `adf_rw = adf_t(rw, 1)`, and `unit_root_rw` = `True` if the statsmodels p-value of `rw` (same lag, `autolag=None`) is above 0.05.""",
     "def adf_t(s, p):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nadf_x = None\nadf_rw = None\nunit_root_rw = None",
     "def adf_t(s, p):\n    s = np.asarray(s, float)\n    ds = np.diff(s)\n    Y = ds[p:]\n    X = np.column_stack([s[p:-1]] + [ds[p - i:-i] for i in range(1, p + 1)] + [np.ones(len(Y))])\n    b = np.linalg.lstsq(X, Y, rcond=None)[0]\n    e = Y - X @ b\n    s2 = e @ e / (len(Y) - X.shape[1])\n    return float(b[0] / np.sqrt(s2 * np.linalg.inv(X.T @ X)[0, 0]))\n\n\nadf_x = adf_t(x, 1)\nadf_rw = adf_t(rw, 1)\nunit_root_rw = bool(adfuller(rw, maxlag=1, autolag=None)[1] > 0.05)",
     r"""check("T7 adf_x = adfuller", adf_x, adfuller(x, maxlag=1, autolag=None)[0], tol=1e-8)
check("T7 adf_rw = adfuller", adf_rw, adfuller(rw, maxlag=1, autolag=None)[0], tol=1e-8)
check("T7 unit_root_rw", unit_root_rw, bool(adfuller(rw, maxlag=1, autolag=None)[1] > 0.05))
check("T7 x rejects the unit root (stationary)", bool(adfuller(x, maxlag=1, autolag=None)[1] < 0.05), True)"""),
    (r"""**Task 8 (AIC grid).** Fit `ARIMA(x, order=(p, 0, q))` for $p, q \in \{0, 1, 2\}$ and store `best_order` = the `(p, q)` tuple with the lowest AIC, and `aic_table` = a dict `{(p, q): aic}`.""",
     "aic_table = None  # YOUR CODE HERE\nbest_order = None",
     "aic_table = {(p, q): ARIMA(x, order=(p, 0, q)).fit().aic for p in range(3) for q in range(3)}\nbest_order = min(aic_table, key=aic_table.get)",
     r"""_tab = {(p, q): ARIMA(x, order=(p, 0, q)).fit().aic for p in range(3) for q in range(3)}
check("T8 aic of AR(1)", aic_table[(1, 0)], _tab[(1, 0)], tol=1e-6)
check("T8 best_order", str(best_order), str(min(_tab, key=_tab.get)))
check("T8 AR(1) beats white noise by AIC", bool(aic_table[(1, 0)] < aic_table[(0, 0)]), True)"""),
    (r"""**Task 9 (forecast with an interval by hand).** Fit `fit1 = ARIMA(x, order=(1, 0, 0)).fit()`; with its `const` ($\mu$), `ar.L1` ($\phi$) and `sigma2`, store `fc_mean` = the 20-step forecast $\mu + \phi^h(y_n - \mu)$, $h = 1..20$, and `fc_se` = $\sqrt{\sigma^2\sum_{j<h}\phi^{2j}}$.""",
     "fit1 = None  # YOUR CODE HERE\nfc_mean = None\nfc_se = None",
     "fit1 = ARIMA(x, order=(1, 0, 0)).fit()\n_mu, _phi, _s2 = fit1.params\n_h = np.arange(1, 21)\nfc_mean = _mu + _phi ** _h * (x[-1] - _mu)\nfc_se = np.sqrt(_s2 * np.cumsum(_phi ** (2 * np.arange(20))))",
     r"""_fc = ARIMA(x, order=(1, 0, 0)).fit().get_forecast(20)
check_array("T9 fc_mean = get_forecast", fc_mean, _fc.predicted_mean, tol=1e-8)
check_array("T9 fc_se = get_forecast se_mean", fc_se, _fc.se_mean, tol=1e-8)
check("T9 the interval widens with the horizon", bool(np.all(np.diff(fc_se) > 0)), True)"""),
    (r"""**Task 10 (effective sample size).** With `phi1`, store `n_eff` = $n(1-\hat\phi)/(1+\hat\phi)$ for $n = $ `len(x)`, and `se_mean_naive` = sd(x)/$\sqrt n$, `se_mean_ar` = sd(x)/$\sqrt{n_{\text{eff}}}$ (ddof=1).""",
     "n_eff = None  # YOUR CODE HERE\nse_mean_naive = None\nse_mean_ar = None",
     "_p = phi1[0]\nn_eff = len(x) * (1 - _p) / (1 + _p)\nse_mean_naive = x.std(ddof=1) / np.sqrt(len(x))\nse_mean_ar = x.std(ddof=1) / np.sqrt(n_eff)",
     r"""_p = yule_walker(x, order=1, method="mle")[0][0]
_ne = len(x) * (1 - _p) / (1 + _p)
check("T10 n_eff", n_eff, _ne, tol=1e-8)
check("T10 se_mean_ar", se_mean_ar, x.std(ddof=1) / np.sqrt(_ne), tol=1e-10)
check("T10 autocorrelation inflates the standard error", bool(se_mean_ar > 2 * se_mean_naive), True)"""),
    (r"""**Task 11 (interpretation).** Answer with `True` / `False`:
- `pacf_cuts_at_p`: does the PACF of an AR($p$) process cut off after lag $p$?
- `adf_small_p_means_unit_root`: does a small ADF p-value mean the series has a unit root?
- `shewhart_ok_with_autocorr`: are I-MR Shewhart limits valid for strongly positively autocorrelated data?
- `ewma_is_arima011`: is the EWMA the optimal forecast of an ARIMA(0,1,1) process?""",
     "pacf_cuts_at_p = None  # YOUR CODE HERE\nadf_small_p_means_unit_root = None\nshewhart_ok_with_autocorr = None\newma_is_arima011 = None",
     "pacf_cuts_at_p = True\nadf_small_p_means_unit_root = False\nshewhart_ok_with_autocorr = False\newma_is_arima011 = True",
     r"""check("T11 pacf_cuts_at_p", pacf_cuts_at_p, True)
check("T11 adf_small_p_means_unit_root", adf_small_p_means_unit_root, False)
check("T11 shewhart_ok_with_autocorr", shewhart_ok_with_autocorr, False)
check("T11 ewma_is_arima011", ewma_is_arima011, True)"""),
]
def build(kind: str):
    head = (f"# m28 ARIMA: {kind}\n\n"
            "Data: `tester_drift_spc(300, phi=0.75, sigma=0.4, seed=7)`: 300 in-control reference-voltage readings (mV) "
            "of one tester in touchdown order, AR(1) memory around 2500 mV; and `rw`, a random walk for the unit-root task. "
            "Write your code in the cells marked `# YOUR CODE HERE`, then run the check cell below it. "
            "Tasks build on each other: run them in order.")
    cells = [md(head), code(SETUP_ASSIGN)]
    for text, blank, answer, chk in TASKS:
        cells += [md(text), code(answer if kind == "solution" else blank), code(chk)]
    cells.append(code("summary()"))
    return new_notebook(cells=cells, metadata=KERNEL)
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    nbformat.write(new_notebook(cells=LESSON, metadata=KERNEL), OUT / "lesson.ipynb")
    nbformat.write(build("assignment"), OUT / "assignment.ipynb")
    nbformat.write(build("solution"), OUT / "solution.ipynb")
    print("wrote", sorted(p.name for p in OUT.glob("*.ipynb")))
if __name__ == "__main__":
    main()
