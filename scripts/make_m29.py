"""Generate the m29 Kalman filter notebooks (lesson, assignment, solution) with nbformat.
Run: conda run -n ds_learning python scripts/make_m29.py
Idempotent: overwrites the three notebooks in modules/b4_bayesian_timeseries/m29_kalman_filter/.
Follows the full 8-part model template (course/module_template.md), same structure as make_m22.py.
"""
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
OUT = Path(__file__).resolve().parent.parent / "modules" / "b4_bayesian_timeseries" / "m29_kalman_filter"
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
import statsmodels.api as sm
from scipy import stats
from scipy.optimize import minimize
from statsmodels.tsa.statespace.mlemodel import MLEModel
from statsmodels.stats.diagnostic import acorr_ljungbox
from dslearn.data import kalman_drift_track, kalman_pos_vel
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
warnings.filterwarnings("ignore")
set_module("m29_kalman_filter")
use_style()
np.set_printoptions(precision=4, suppress=True)
pd.set_option("display.precision", 4)
"""
LESSON = []
# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m29 The Kalman filter: lesson
**Question the model answers:** *"My tester's reference voltage (or a contact resistance) drifts slowly, but every single reading is noisy. What is my best estimate of the true value right now, how sure am I, and is the drift real or just noise?"*
The Kalman filter keeps a running **belief** about a hidden quantity (the *state*: the true vref, or the contact resistance and its drift rate) as a Gaussian: a mean and a variance. At every new touchdown it does two things: **predict** (the state may have moved, so the belief widens by the process noise $Q$) and **update** (blend the prediction with the new noisy reading, weighted by how much each can be trusted). The weight is the **Kalman gain** $K$.
| Part | Content |
|---|---|
| 1 | How it thinks: a belief that widens (predict) and sharpens (update) |
| 2 | The math: state-space model; predict/update derived as Bayesian updating of Gaussians (1-D, then matrices); the gain; innovations likelihood; steady state (Riccati) and EWMA; RTS smoother; link to Gaussian processes (m27) |
| 3 | Build it from scratch (NumPy): 1-D local level, 2-D position/velocity, RTS smoother; matched to statsmodels; Kalman smoother = GP posterior mean |
| 4 | Statistics: the $Q/R$ trade-off, steady-state gain vs signal-to-noise, MLE of $q$ and $r$, band coverage, innovation properties |
| 5 | Data: sampling order, gaps, units, outliers, steps |
| 6 | Library: `UnobservedComponents` and `MLEModel` (every parameter) |
| 7 | Failure modes, each with a check: wrong $Q$, wrong $R$, outliers, wrong model, numerical loss of symmetry |
| 8 | Apply to test data: vref drift with a probe-card step, contact-resistance drift rate, limit alarm vs raw readings; graded assignment |
**Prerequisites:** m03 (Gaussian, conditional of a joint Gaussian), m04 (likelihood, MLE), m27 (Gaussian processes), m28 (autocorrelation, Ljung-Box).
**References used in this module**
- NIST/SEMATECH e-Handbook of Statistical Methods › 6.4.4.2. Stationarity › p.1843 (a drifting level is non-stationary: differencing or a model of the level is needed).
- NIST/SEMATECH e-Handbook › 6.4.4.6. Box-Jenkins Model Identification › p.1856 (the local-level model is the ARIMA(0,1,1) model of differenced data).
- NIST/SEMATECH e-Handbook › 6.6.2.2. Model Identification › p.1972-1973 (information criteria for choosing a model).
- NIST/SEMATECH e-Handbook › 6.6.2.4. Model Validation › p.1979 (residuals must look random; Ljung-Box test, applied here to the innovations).
"""),
code(SETUP_LESSON)]
# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks
Imagine you read the vref of a tester once per touchdown. The true value wanders slowly (temperature, ageing), and every reading adds about 1 mV of noise. Two naive estimates:
- **Trust the last reading**: no lag, but full noise.
- **Average everything so far**: very smooth, but it never follows the drift.
The Kalman filter sits between them and chooses the blend **automatically** from two numbers: how much the truth can move per step ($Q$, process noise variance) and how noisy a reading is ($R$, measurement noise variance). After each reading the belief is a Gaussian $\mathcal N(\hat x_t, P_t)$: $\hat x_t$ is the estimate, $\sqrt{P_t}$ its standard error.
**Analogy:** navigating a ship in fog. You know your speed and heading (prediction, which gets less certain the longer you sail), and from time to time you see a lighthouse (a noisy measurement). You do not jump to the lighthouse bearing nor ignore it: you shift your position estimate toward it in proportion to how much more you trust it than your dead reckoning.
"""),
code(r"""
df1 = kalman_drift_track(300, q=0.01, r=1.0, seed=0)
z1, x1 = df1["z"].to_numpy(), df1["x_true"].to_numpy()
def kf_level(z, q, r, x0=0.0, P0=10.0):
    # 1-D local-level Kalman filter: returns filtered mean, filtered variance, predicted mean, predicted variance, gain
    n = len(z)
    xf, Pf, xp, Pp, K = (np.zeros(n) for _ in range(5))
    x, P = x0, P0
    for t in range(n):
        if t > 0:
            P = P + q                       # predict: the level may have moved
        xp[t], Pp[t] = x, P
        K[t] = P / (P + r)                  # gain = prior variance / (prior + measurement variance)
        x = x + K[t] * (z[t] - x)           # update: move toward the reading by K x innovation
        P = (1 - K[t]) * P
        xf[t], Pf[t] = x, P
    return xf, Pf, xp, Pp, K
xf1, Pf1, xp1, Pp1, K1 = kf_level(z1, 0.01, 1.0)
fig, ax = new_figure("Noisy vref readings and the Kalman estimate", "touchdown t", "vref deviation (mV)", figsize=(11, 4))
ax.plot(z1, ".", ms=3, color="grey", alpha=0.6, label="reading $z_t$")
ax.plot(x1, color="k", lw=1.2, label="true level $x_t$")
ax.plot(xf1, color="C0", lw=2, label=r"Kalman $\hat x_t$")
ax.fill_between(np.arange(300), xf1 - 2 * np.sqrt(Pf1), xf1 + 2 * np.sqrt(Pf1), color="C0", alpha=0.2, label=r"$\pm 2\sqrt{P_t}$")
ax.legend(ncol=4, fontsize=8)
plt.show()
print(f"RMSE of raw readings: {np.sqrt(np.mean((z1 - x1) ** 2)):.3f} mV   RMSE of Kalman estimate: {np.sqrt(np.mean((xf1 - x1) ** 2)):.3f} mV")
print("gain K_t at t = 0, 1, 2, 5, 50, 299:", K1[[0, 1, 2, 5, 50, 299]].round(4))
""")]
# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math, step by step
### 2.1 The state-space model
A **state-space model** has a hidden state $x_t$ that evolves, and a measurement $z_t$ that sees it through noise:
$$x_t = F x_{t-1} + w_t,\quad w_t \sim \mathcal N(0, Q)\qquad\text{(state / transition equation)}$$
$$z_t = H x_t + v_t,\quad v_t \sim \mathcal N(0, R)\qquad\text{(measurement equation)}$$
with $w_t$, $v_t$ independent of each other and over time. Two models used here:
- **Local level** (1-D): $F = H = 1$, $Q = q$, $R = r$. The true vref is a random walk; each reading adds noise.
- **Constant velocity** (2-D): state $x_t = (\text{position}, \text{velocity})^\top$, $F = \begin{pmatrix}1 & \Delta t\\ 0 & 1\end{pmatrix}$, $H = (1\ \ 0)$, white-acceleration noise $Q = q\begin{pmatrix}\Delta t^3/3 & \Delta t^2/2\\ \Delta t^2/2 & \Delta t\end{pmatrix}$. Position = contact resistance, velocity = its drift rate per touchdown.
### 2.2 Predict and update in 1-D: Bayes with two Gaussians
Suppose after $t-1$ readings the belief is $x_{t-1}\mid z_{1:t-1} \sim \mathcal N(\hat x_{t-1}, P_{t-1})$.
**Predict.** $x_t = x_{t-1} + w_t$ is a sum of independent Gaussians, so means and variances add:
$$x_t \mid z_{1:t-1} \sim \mathcal N(\hat x_t^-, P_t^-),\qquad \hat x_t^- = \hat x_{t-1},\qquad P_t^- = P_{t-1} + q.$$
**Update.** Bayes: posterior $\propto$ prior $\times$ likelihood, and the likelihood of the reading is $p(z_t\mid x_t) = \mathcal N(z_t; x_t, r)$:
$$p(x_t\mid z_{1:t}) \propto \exp\!\Big(-\frac{(x_t - \hat x_t^-)^2}{2P_t^-}\Big)\exp\!\Big(-\frac{(z_t - x_t)^2}{2r}\Big).$$
The exponent is quadratic in $x_t$, so the posterior is Gaussian. Collect the $x_t^2$ and $x_t$ terms (complete the square):
$$-\frac12\Big[x_t^2\Big(\frac{1}{P_t^-} + \frac1r\Big) - 2x_t\Big(\frac{\hat x_t^-}{P_t^-} + \frac{z_t}{r}\Big)\Big] + \text{const}.$$
A Gaussian $\mathcal N(m, P)$ has exponent $-\frac12[x^2/P - 2xm/P]$, so **precisions add** and the mean is the precision-weighted average:
$$\frac{1}{P_t} = \frac{1}{P_t^-} + \frac1r,\qquad \hat x_t = P_t\Big(\frac{\hat x_t^-}{P_t^-} + \frac{z_t}{r}\Big).$$
Rewrite with $K_t = \dfrac{P_t^-}{P_t^- + r}$ (algebra: $P_t = \frac{P_t^- r}{P_t^- + r} = (1-K_t)P_t^-$, and $P_t/r = K_t$, $P_t/P_t^- = 1 - K_t$):
$$\boxed{\hat x_t = \hat x_t^- + K_t\,(z_t - \hat x_t^-),\qquad P_t = (1 - K_t)\,P_t^-}$$
$\nu_t = z_t - \hat x_t^-$ is the **innovation** (the surprise of the new reading), with variance $S_t = P_t^- + r$.
### 2.3 What the gain means
$K_t = P_t^-/(P_t^- + r) \in [0, 1]$ is "the share of the surprise I believe":
- $r \to 0$ (perfect gauge): $K \to 1$, the estimate jumps to the reading.
- $P_t^- \to 0$ (I already know the value, and it cannot move: $q = 0$): $K \to 0$, readings are ignored.
- The posterior variance is always **smaller** than both the prior variance and $r$: combining two independent pieces of information always helps.
### 2.4 Matrix form (any dimension)
The same derivation with vectors (the conditional of a joint Gaussian, m03). Prior $x_t \sim \mathcal N(\hat x_t^-, P_t^-)$ and $z_t = Hx_t + v_t$ give the joint Gaussian
$$\begin{pmatrix}x_t\\ z_t\end{pmatrix} \sim \mathcal N\!\left(\begin{pmatrix}\hat x_t^-\\ H\hat x_t^-\end{pmatrix}, \begin{pmatrix}P_t^- & P_t^- H^\top\\ HP_t^- & HP_t^-H^\top + R\end{pmatrix}\right).$$
The conditional $x_t \mid z_t$ of a joint Gaussian is $\mathcal N(\mu_x + \Sigma_{xz}\Sigma_{zz}^{-1}(z - \mu_z),\ \Sigma_{xx} - \Sigma_{xz}\Sigma_{zz}^{-1}\Sigma_{zx})$. Reading off the blocks:
$$\textbf{Predict: }\ \hat x_t^- = F\hat x_{t-1},\qquad P_t^- = FP_{t-1}F^\top + Q$$
$$\textbf{Update: }\ S_t = HP_t^-H^\top + R,\quad K_t = P_t^-H^\top S_t^{-1},\quad \hat x_t = \hat x_t^- + K_t(z_t - H\hat x_t^-),\quad P_t = (I - K_tH)P_t^-.$$
The numerically safer **Joseph form** $P_t = (I-K_tH)P_t^-(I-K_tH)^\top + K_tRK_t^\top$ gives the same value but stays symmetric and positive definite under rounding.
### 2.5 The likelihood comes for free (innovations)
By the chain rule $p(z_{1:n}) = \prod_t p(z_t\mid z_{1:t-1})$ and each factor is the Gaussian predictive density of the innovation, $\nu_t \sim \mathcal N(0, S_t)$:
$$\log L(q, r) = -\frac12\sum_{t=1}^{n}\Big[\log(2\pi |S_t|) + \nu_t^\top S_t^{-1}\nu_t\Big].$$
Maximising it over $q$ and $r$ is how $Q$ and $R$ are **estimated** from data (MLE, m04). In a correct model the standardised innovations $\nu_t/\sqrt{S_t}$ are i.i.d. $\mathcal N(0,1)$: white noise. That is the model check (Part 7).
### 2.6 Steady state: the Riccati equation and the EWMA
For the local level the variance recursion $P_t^- = P_{t-1}^- - \frac{(P_{t-1}^-)^2}{P_{t-1}^- + r} + q$ does not depend on the data, and it converges. At the fixed point $P^- = P^- - \frac{(P^-)^2}{P^- + r} + q$, i.e. $(P^-)^2 = q(P^- + r)$, the (discrete algebraic) **Riccati equation**:
$$P^-_\infty = \frac{q + \sqrt{q^2 + 4qr}}{2},\qquad K_\infty = \frac{P^-_\infty}{P^-_\infty + r}.$$
It depends only on the **signal-to-noise ratio** $q/r$. Once converged, the update is
$$\hat x_t = \hat x_{t-1} + K_\infty(z_t - \hat x_{t-1}) = K_\infty z_t + (1 - K_\infty)\hat x_{t-1},$$
which is exactly the **EWMA** (exponentially weighted moving average) of SPC with smoothing constant $\lambda = K_\infty$. So the EWMA chart is the steady-state Kalman filter of a random-walk level, and the Kalman view tells you **which** $\lambda$ is optimal for a given $q/r$. (Equivalently, the local-level model is ARIMA(0,1,1), m28, with MA coefficient $\theta = -(1-K_\infty)$.)
### 2.7 The RTS smoother: using the future too
The filter uses $z_{1:t}$: right for real-time alarms. For a post-mortem of a lot you have all readings, and the best estimate uses $z_{1:n}$. The Rauch-Tung-Striebel smoother runs backwards from $t = n$:
$$C_t = P_tF^\top (P_{t+1}^-)^{-1},\qquad \hat x_{t\mid n} = \hat x_t + C_t(\hat x_{t+1\mid n} - \hat x_{t+1}^-),\qquad P_{t\mid n} = P_t + C_t(P_{t+1\mid n} - P_{t+1}^-)C_t^\top.$$
It comes from the joint Gaussian of $(x_t, x_{t+1})$ given $z_{1:t}$, conditioned on the smoothed $x_{t+1}$. $P_{t\mid n} \le P_t$: hindsight is always at least as good.
### 2.8 Link to Gaussian processes (m27)
The random walk $x_t = x_0 + \sum_{s\le t} w_s$ with $x_0 \sim \mathcal N(0, q)$ is a Gaussian process with the **Brownian-motion kernel** $k(s, t) = q\min(s, t)$. GP regression with noise $r$ gives the posterior mean $k_*^\top (K + rI)^{-1}z$ at cost $O(n^3)$. The Kalman filter + RTS smoother computes **the same posterior** in $O(n)$, because the Markov property makes the inverse covariance tridiagonal. Many GP kernels (Matern-1/2, -3/2, -5/2) have exact state-space forms; that is how GPs scale to long tester logs.
""")]
# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy only)
A general matrix filter `kf` and RTS smoother `rts`, then three checks: the 1-D local level against `statsmodels` `UnobservedComponents`, the 2-D constant-velocity model against a hand-built `MLEModel`, and the GP equivalence. To match statsmodels exactly we give both the same **known** initial state $\hat x_0$, $P_0$ (Part 6 explains the alternatives).
"""),
code(r"""
def kf(z, F, H, Q, R, x0, P0):
    # general Kalman filter. z: (n, m) readings. Returns filtered/predicted means and covariances, innovations, S, loglik.
    n, k = len(z), len(x0)
    xf, xp = np.zeros((n, k)), np.zeros((n, k))
    Pf, Pp = np.zeros((n, k, k)), np.zeros((n, k, k))
    nu, S_all = np.zeros((n, z.shape[1])), np.zeros((n, z.shape[1], z.shape[1]))
    ll = 0.0
    x, P = np.array(x0, float), np.array(P0, float)
    for t in range(n):
        if t > 0:
            x, P = F @ x, F @ P @ F.T + Q               # predict
        xp[t], Pp[t] = x, P
        S = H @ P @ H.T + R                             # innovation covariance
        K = P @ H.T @ np.linalg.inv(S)                  # Kalman gain
        v = z[t] - H @ x                                # innovation
        ll += -0.5 * (np.log(np.linalg.det(2 * np.pi * S)) + v @ np.linalg.solve(S, v))
        x = x + K @ v                                   # update
        P = (np.eye(k) - K @ H) @ P
        P = 0.5 * (P + P.T)                             # keep it symmetric
        xf[t], Pf[t], nu[t], S_all[t] = x, P, v, S
    return dict(xf=xf, Pf=Pf, xp=xp, Pp=Pp, nu=nu, S=S_all, ll=ll)
def rts(res, F):
    xf, Pf, xp, Pp = res["xf"], res["Pf"], res["xp"], res["Pp"]
    xs, Ps = xf.copy(), Pf.copy()
    for t in range(len(xf) - 2, -1, -1):
        C = Pf[t] @ F.T @ np.linalg.inv(Pp[t + 1])
        xs[t] = xf[t] + C @ (xs[t + 1] - xp[t + 1])
        Ps[t] = Pf[t] + C @ (Ps[t + 1] - Pp[t + 1]) @ C.T
    return xs, Ps
I1 = np.eye(1)
q, r, x0, P0 = 0.01, 1.0, 0.0, 10.0
res1 = kf(z1[:, None], I1, I1, q * I1, r * I1, np.array([x0]), P0 * I1)
xs1, Ps1 = rts(res1, I1)
uc = sm.tsa.UnobservedComponents(z1, level="local level")
uc.ssm.initialize_known(np.array([x0]), np.array([[P0]]))
uc_res = uc.smooth([r, q])          # params order: sigma2.irregular (= r), sigma2.level (= q)
check_array("1-D filtered state = statsmodels filtered_state", res1["xf"][:, 0], uc_res.filtered_state[0], tol=1e-7)
check_array("1-D filtered variance = statsmodels filtered_state_cov", res1["Pf"][:, 0, 0], uc_res.filtered_state_cov[0, 0], tol=1e-7)
check_array("1-D RTS smoothed state = statsmodels smoothed_state", xs1[:, 0], uc_res.smoothed_state[0], tol=1e-7)
check_array("1-D RTS smoothed variance = statsmodels smoothed_state_cov", Ps1[:, 0, 0], uc_res.smoothed_state_cov[0, 0], tol=1e-7)
check("1-D log-likelihood = sum of statsmodels llf_obs", res1["ll"], uc_res.llf_obs.sum(), tol=1e-6)
check_array("scalar kf_level of Part 1 = matrix kf", xf1, res1["xf"][:, 0], tol=1e-10)
print("statsmodels drops the first observation from llf (loglikelihood_burn = 1): llf =", round(uc_res.llf, 3),
      " sum(llf_obs) =", round(uc_res.llf_obs.sum(), 3))
"""),
md(r"""
Now the 2-D constant-velocity model (contact resistance and its drift rate), matched to a generic `MLEModel` where we set the system matrices by hand:
"""),
code(r"""
df2 = kalman_pos_vel(200, q=0.001, r=4.0, v0=0.05, seed=0)
z2 = df2["z"].to_numpy()[:, None]
dt, q2, r2 = 1.0, 0.001, 4.0
F2 = np.array([[1.0, dt], [0.0, 1.0]])
H2 = np.array([[1.0, 0.0]])
Q2 = q2 * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
R2 = np.array([[r2]])
x02, P02 = np.array([0.0, 0.0]), np.diag([10.0, 1.0])
res2 = kf(z2, F2, H2, Q2, R2, x02, P02)
xs2, Ps2 = rts(res2, F2)
m2 = MLEModel(z2, k_states=2, initialization="known", initial_state=x02, initial_state_cov=P02)
m2["design"], m2["transition"], m2["selection"] = H2, F2, np.eye(2)
m2["state_cov"], m2["obs_cov"] = Q2, R2
sr2 = m2.ssm.smooth()
check_array("2-D filtered state = statsmodels", res2["xf"], sr2.filtered_state.T, tol=1e-7)
check_array("2-D smoothed state = statsmodels", xs2, sr2.smoothed_state.T, tol=1e-7)
check_array("2-D smoothed covariance = statsmodels", Ps2, sr2.smoothed_state_cov.transpose(2, 0, 1), tol=1e-7)
check("2-D log-likelihood = statsmodels", res2["ll"], sr2.llf_obs.sum(), tol=1e-6)
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].plot(df2["z"], ".", ms=3, color="grey", alpha=0.6, label="reading")
axes[0].plot(df2["pos"], "k", lw=1, label="true position")
axes[0].plot(res2["xf"][:, 0], "C0", lw=2, label="filtered")
axes[0].plot(xs2[:, 0], "C1", lw=2, label="RTS smoothed")
axes[0].set(title="position (contact-resistance deviation from nominal, mOhm)", xlabel="touchdown")
axes[0].legend(fontsize=8)
axes[1].plot(df2["vel"], "k", lw=1, label="true velocity (drift rate)")
axes[1].plot(res2["xf"][:, 1], "C0", lw=2, label="filtered")
axes[1].fill_between(np.arange(200), res2["xf"][:, 1] - 2 * np.sqrt(res2["Pf"][:, 1, 1]), res2["xf"][:, 1] + 2 * np.sqrt(res2["Pf"][:, 1, 1]), color="C0", alpha=0.2)
axes[1].plot(xs2[:, 1], "C1", lw=2, label="RTS smoothed")
axes[1].set(title="velocity: never measured, inferred from the position trend", xlabel="touchdown")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()
"""),
md(r"""
The velocity is **never measured**, yet the filter estimates it, with an uncertainty band: the coupling through $F$ (position changes by velocity $\times\,\Delta t$) carries information from the readings to the hidden rate. Finally the GP equivalence of 2.8 on a small case ($n = 30$):
"""),
code(r"""
d3 = kalman_drift_track(30, q=0.05, r=0.5, seed=3)
z3 = d3["z"].to_numpy()
q3, r3 = 0.05, 0.5
res3 = kf(z3[:, None], I1, I1, q3 * I1, r3 * I1, np.zeros(1), q3 * I1)   # x_1 ~ N(0, q): Var(x_t) = q t
xs3, Ps3 = rts(res3, I1)
tt = np.arange(1, 31)
Kgp = q3 * np.minimum.outer(tt, tt)                                       # Brownian-motion kernel
A = np.linalg.solve(Kgp + r3 * np.eye(30), np.eye(30))
mu_gp = Kgp @ A @ z3
var_gp = np.diag(Kgp - Kgp @ A @ Kgp)
check_array("RTS smoother mean = GP posterior mean (Brownian kernel)", xs3[:, 0], mu_gp, tol=1e-9)
check_array("RTS smoother variance = GP posterior variance", Ps3[:, 0, 0], var_gp, tol=1e-9)
print("Kalman + RTS: O(n) work; GP: O(n^3). Same answer.")
""")]
# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. The statistics behind it
### 4.1 The $Q/R$ trade-off: lag vs noise
Only the **ratio** $q/r$ changes the estimate's shape (scaling both scales $P$ but leaves $K$ unchanged). Small $q/r$: heavy smoothing, low noise, but the estimate **lags** behind real changes. Large $q/r$: follows every change, but passes through more noise. The right ratio is the true one; the cell below shows the RMSE against the truth for a range of assumed $q$ with $r$ fixed.
"""),
code(r"""
qs = np.logspace(-5, 0, 26)
rmse = [np.sqrt(np.mean((kf_level(z1, qq, 1.0)[0] - x1) ** 2)) for qq in qs]
best_q = qs[int(np.argmin(rmse))]
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].semilogx(qs, rmse, "o-")
axes[0].axvline(0.01, color="k", ls=":", label="true q = 0.01")
axes[0].set(xlabel="assumed q (r = 1)", ylabel="RMSE vs truth (mV)", title="Too small q: lag. Too large q: noise.")
axes[0].legend()
for qq, cc in [(1e-4, "C3"), (0.01, "C0"), (0.5, "C2")]:
    axes[1].plot(kf_level(z1, qq, 1.0)[0], color=cc, lw=1.5, label=f"q = {qq:g}")
axes[1].plot(x1, "k", lw=1, label="truth")
axes[1].set(xlabel="touchdown", title="Three assumed q values")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()
print(f"best assumed q on this series: {best_q:.4f} (true 0.01)")
"""),
md(r"""
### 4.2 Steady-state gain and the EWMA
Check the Riccati formula of 2.6 against the gain the filter converges to, and that an EWMA with $\lambda = K_\infty$ gives the same estimate as the filter once it has converged:
"""),
code(r"""
def k_inf(q, r):
    Pm = (q + np.sqrt(q * q + 4 * q * r)) / 2
    return Pm / (Pm + r)
Kss = k_inf(0.01, 1.0)
check("Riccati K_inf = gain the filter converges to", Kss, K1[-1], tol=1e-8)
t0 = 100                                    # start the EWMA from the filter value at t0
ew = np.zeros(300)
ew[t0] = xf1[t0]
for t in range(t0 + 1, 300):
    ew[t] = Kss * z1[t] + (1 - Kss) * ew[t - 1]
check_array("EWMA(lambda = K_inf) = steady-state Kalman filter", ew[t0:], xf1[t0:], tol=1e-8)
ratios = np.logspace(-4, 1, 6)
display(pd.DataFrame({"q/r": ratios, "K_inf = optimal EWMA lambda": [k_inf(x, 1.0) for x in ratios]}).round(4))
print(f"For q/r = 0.01 the optimal EWMA lambda is {Kss:.4f}; the common SPC choice lambda = 0.2 matches q/r = {0.2 ** 2 / 0.8:.3f}")
"""),
md(r"""
The last line uses the inverse relation $q/r = \lambda^2/(1-\lambda)$ (from $(P^-)^2 = q(P^-+r)$ with $K = P^-/(P^-+r)$). An EWMA chart with $\lambda = 0.2$ is therefore optimal for a process whose level random-walk variance is about 5 % of the measurement variance.
### 4.3 Estimating $q$ and $r$ by maximum likelihood
We do not know $q$ and $r$. Maximise the innovations log-likelihood (2.5) numerically over $\log q$, $\log r$ (the log keeps them positive), and compare with `statsmodels` `fit()` under the same known initial state:
"""),
code(r"""
def nll(logp, z):
    rr, qq = np.exp(logp)
    return -kf(z[:, None], I1, I1, qq * I1, rr * I1, np.array([z[0]]), I1)["ll"]
opt = minimize(nll, np.log([0.5, 0.05]), args=(z1,), method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-10, maxiter=4000))
r_hat, q_hat = np.exp(opt.x)
uc2 = sm.tsa.UnobservedComponents(z1, level="local level")
uc2.ssm.initialize_known(np.array([z1[0]]), np.array([[1.0]]))
uc2.loglikelihood_burn = 0
fit2 = uc2.fit(disp=0)
check_array("MLE (r, q) from scratch = statsmodels fit", np.array([r_hat, q_hat]), fit2.params, tol=2e-4)
check("max log-likelihood = statsmodels llf", -opt.fun, fit2.llf, tol=1e-5)
print(f"r_hat = {r_hat:.4f} (true 1.0), q_hat = {q_hat:.5f} (true 0.01)")
print(fit2.summary().tables[1])
"""),
md(r"""
$\hat q$ is much less precise than $\hat r$: there are 300 readings to learn the noise, but the drift is only seen through its slow accumulated effect. Look at the standard errors in the table; with short series $\hat q$ can even collapse to 0 (a flat level).
### 4.4 Is the uncertainty band honest?
With the true $q$, $r$ the truth should be inside $\hat x_t \pm 2\sqrt{P_t}$ about 95 % of the time, and the normalised innovation squared $\text{NIS}_t = \nu_t^2/S_t$ should average 1 (it is $\chi^2_1$).
"""),
code(r"""
inside = np.abs(x1 - xf1) <= 2 * np.sqrt(Pf1)
nis = res1["nu"][:, 0] ** 2 / res1["S"][:, 0, 0]
lb = acorr_ljungbox(res1["nu"][:, 0] / np.sqrt(res1["S"][:, 0, 0]), lags=[10])
print(f"coverage of the +-2 sd band: {inside.mean():.3f} (expected about 0.954)")
print(f"mean NIS: {nis.mean():.3f} (expected 1; a 95 % range for 300 points is about {stats.chi2.ppf([0.025, 0.975], 300) / 300})")
print(f"Ljung-Box on standardised innovations, lag 10: p = {lb['lb_pvalue'].iloc[0]:.3f} (white noise if p > 0.05)")
""")]
# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data: what the Kalman filter needs
| Topic | What to do | Why |
|---|---|---|
| Order | sort by time (touchdown index or timestamp) per tester / site / channel; one filter per physical source | the filter is a recursion in time; mixing two testers mixes two states |
| Spacing | equal steps, or use the real $\Delta t$ in $F$ and $Q$ ($Q$ grows with $\Delta t$) | after a long idle period the drift may be larger: the filter should widen more |
| Gaps (missing readings) | skip the update, do the predict only ($P$ grows) | the filter handles gaps natively; never fill them with zeros |
| Units | keep one unit per state; $Q$ and $R$ are in unit$^2$ | $q/r$ is unit-free, but each one is not |
| $R$ | estimate from a gauge study (repeatability sd$^2$) or by MLE | $R$ is usually the best-known number; fix it and estimate only $q$ when data is short |
| Outliers | gate: skip the update when $|\nu_t|/\sqrt{S_t} > 4$ (log the event) | one glitch otherwise pulls the estimate for many steps (7.3) |
| Steps (probe card change, recalibration) | reset $P$ (large $P_0$) at known events | a random walk with small $q$ takes a long time to follow a step |
| Initial state | $\hat x_0$ = first reading or the nominal, $P_0$ large (a few $r$) | a small $P_0$ with a wrong $\hat x_0$ biases the first steps |
| Non-Gaussian noise | heavy tails: gating or a robust filter; bounded data (yields): transform (logit) first | the optimality is for Gaussian noise; the filter is still the best **linear** estimator |
""")]
# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library versions: statsmodels
### 6.1 `sm.tsa.UnobservedComponents` (structural time-series models)
| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `endog` | the readings, one per time step (NaN = missing, handled as a gap) | a 1-D array in time order | |
| `level` | the trend model: `"local level"` (random walk, our 1-D case), `"local linear trend"` (level + random-walk slope), `"smooth trend"`, `"random walk with drift"`, ... | `"local level"` for slow drift; `"local linear trend"` when the drift rate itself matters | richer trends need more data to estimate their variances |
| `seasonal`, `freq_seasonal` | periodic components (e.g. a shift pattern of 8 h) | only if a period is physically known | otherwise they absorb noise |
| `cycle`, `autoregressive` | stochastic cycle / AR(p) noise component | off | add only if the innovations are autocorrelated (7.4) |
| `exog` | regressors (e.g. the handler temperature) | the known drivers of the measurement | removes explainable variation before filtering |
| `stochastic_level` etc. | whether each component's variance is estimated (True) or fixed to 0 | True | |
Methods: `fit()` = MLE of the variances (`params` order: `sigma2.irregular` = $r$, `sigma2.level` = $q$); `filter(params)` / `smooth(params)` = run with **fixed** parameters. Result attributes: `filtered_state`, `filtered_state_cov`, `smoothed_state`, `smoothed_state_cov`, `forecasts_error` (innovations), `forecasts_error_cov` ($S_t$), `llf`, `llf_obs`, `get_forecast(h)`.
**Initialisation.** The default is **approximate diffuse** (an unknown first level, $P_0$ huge), and `loglikelihood_burn = 1` excludes the first observation from `llf` because it carries no information about the variances. `mod.ssm.initialize_known(x0, P0)` sets a known start (used here to match the from-scratch code exactly). Recommended in practice: the default diffuse initialisation.
### 6.2 `MLEModel` (any linear Gaussian state-space model)
Set `k_states`, then the matrices: `design` ($H$), `transition` ($F$), `selection` (maps the noise into the state; identity here), `state_cov` ($Q$), `obs_cov` ($R$), plus `initialization`. Subclass it and implement `update(params)` to estimate unknown entries by `fit()`. This is how custom models (constant velocity, several sensors on one state) are built.
### 6.3 Diffuse initialisation vs known start
"""),
code(r"""
ucd = sm.tsa.UnobservedComponents(z1, level="local level")
rd = ucd.smooth([r, q])                 # default: approximate diffuse start
res_big = kf(z1[:, None], I1, I1, q * I1, r * I1, np.array([0.0]), 1e6 * I1)
check_array("diffuse start ~ our filter with P0 = 1e6", res_big["xf"][:, 0], rd.filtered_state[0], tol=1e-4)
print("after a diffuse start the first filtered value equals the first reading:", round(rd.filtered_state[0, 0], 4), round(z1[0], 4))
""")]
# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes, each with a check you can run
| Failure | Symptom | Check |
|---|---|---|
| $Q$ too small | the estimate lags after a real change, innovations stay one-sided | NIS mean > 1 and Ljung-Box $p < 0.05$ on the innovations |
| $Q$ too large / $R$ too small | estimate as noisy as the raw data | innovations negatively autocorrelated at lag 1; NIS mean < 1 |
| Outliers | one glitch pulls the estimate for many steps | $|\nu_t|/\sqrt{S_t} > 4$: gate the update |
| Wrong model (drift with a rate tracked by a local level) | systematic lag, bias in the direction of the trend | mean innovation $\ne 0$; compare log-likelihood / AIC with the constant-velocity model |
| Numerical loss of symmetry / positive definiteness | negative variances, explosion after many steps | symmetrise $P$, use the Joseph form or a square-root filter |
| Unknown step changes | long recovery after a probe-card swap | reset $P$ at logged events; or a CUSUM on the innovations |
### 7.1 Wrong $q$: the innovations tell you
"""),
code(r"""
d7 = kalman_drift_track(300, q=0.01, r=1.0, step_at=150, step_size=3.0, seed=1)
z7, x7 = d7["z"].to_numpy(), d7["x_true"].to_numpy()
rows = []
for qq in [1e-5, 0.01, 1.0]:
    rr_ = kf(z7[:, None], I1, I1, qq * I1, I1, np.array([z7[0]]), I1)
    u = rr_["nu"][:, 0] / np.sqrt(rr_["S"][:, 0, 0])
    rows.append({"assumed q": qq, "mean NIS": np.mean(u ** 2), "lag-1 autocorr of innovations": np.corrcoef(u[:-1], u[1:])[0, 1],
                 "Ljung-Box p (lag 10)": acorr_ljungbox(u, lags=[10])["lb_pvalue"].iloc[0],
                 "RMSE vs truth": np.sqrt(np.mean((rr_["xf"][:, 0] - x7) ** 2))})
display(pd.DataFrame(rows).round(4))
"""),
md(r"""
With $q$ 1000 x too small the innovations after the step are one-sided (large NIS, strong positive autocorrelation, Ljung-Box rejects whiteness). With $q$ 100 x too large the estimate copies the noise (negative lag-1 autocorrelation). The true $q$ gives the whitest innovations (NIS close to 1, small lag-1 autocorrelation); its Ljung-Box $p$ is still borderline because the +3 mV step at $t = 150$ is not part of the random-walk model, which is exactly what a step detector on the innovations would pick up.
### 7.2 An outlier and the innovation gate
"""),
code(r"""
zg = z1.copy()
zg[120] += 15.0                                  # one tester glitch of 15 mV
def kf_level_gated(z, q, r, gate=4.0, x0=0.0, P0=10.0):
    x, P, out, skipped = x0, P0, np.zeros(len(z)), []
    for t in range(len(z)):
        if t > 0:
            P = P + q
        S = P + r
        if abs(z[t] - x) / np.sqrt(S) > gate:  # innovation gate: do the predict only
            skipped.append(t)
        else:
            K = P / S
            x, P = x + K * (z[t] - x), (1 - K) * P
        out[t] = x
    return out, skipped
plain = kf_level(zg, 0.01, 1.0)[0]
gated, skipped = kf_level_gated(zg, 0.01, 1.0)
print("skipped by the gate:", skipped)
print(f"max error over t = 120..140: plain {np.abs(plain - x1)[120:141].max():.2f} mV, gated {np.abs(gated - x1)[120:141].max():.2f} mV")
"""),
md(r"""
### 7.3 Wrong model: a drifting rate tracked with a local level
"""),
code(r"""
zz = z2[:, 0]
ll_lvl = kf(z2, I1, I1, 0.01 * I1, R2, np.array([zz[0]]), 10 * I1)
ll_cv = kf(z2, F2, H2, Q2, R2, np.array([zz[0], 0.0]), P02)
for nm, rr_, k_par in [("local level (q = 0.01)", ll_lvl, 1), ("constant velocity", ll_cv, 1)]:
    u = rr_["nu"][:, 0] / np.sqrt(rr_["S"][:, 0, 0])
    print(f"{nm:24s} mean innovation {u.mean():+.3f}  loglik {rr_['ll']:.1f}  Ljung-Box p {acorr_ljungbox(u, lags=[10])['lb_pvalue'].iloc[0]:.3f}")
""")]
# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to test data: tracking tester drift and alarming on the estimate
**Set-up.** A tester's vref deviation (mV) is read at every touchdown with repeatability noise $r = 1$ (gauge study). The true level random-walks with $q = 0.01$, and at touchdown 150 a probe-card change adds a +3 mV step. The spec says: **recalibrate when the true deviation exceeds +2 mV**. Compare three alarm rules: (a) a raw reading above 2 mV, (b) the Kalman estimate above 2 mV, (c) the Kalman estimate's lower 95 % bound above 2 mV (confident alarm). Report for each the false alarms before the step (where the true deviation is below 2) and the delay after the true level first crosses 2.
"""),
code(r"""
LIMIT = 2.0
d8 = kalman_drift_track(300, q=0.01, r=1.0, step_at=150, step_size=3.0, seed=4)
z8, x8 = d8["z"].to_numpy(), d8["x_true"].to_numpy()
xf8, Pf8, *_ = kf_level(z8, 0.01, 1.0, x0=z8[0], P0=1.0)
true_cross = int(np.argmax(x8 > LIMIT))
rules = {"raw reading > 2": z8 > LIMIT, "Kalman estimate > 2": xf8 > LIMIT,
         "Kalman lower 95% bound > 2": xf8 - 1.645 * np.sqrt(Pf8) > LIMIT}
rows = []
for nm, a in rules.items():
    pre = (a & (x8 <= LIMIT))[:true_cross]
    first_after = np.flatnonzero(a[true_cross:])
    rows.append({"rule": nm, "false alarms before crossing": int(pre.sum()),
                 "delay after true crossing (touchdowns)": int(first_after[0]) if first_after.size else None})
print("true level first exceeds 2 mV at touchdown", true_cross)
display(pd.DataFrame(rows))
fig, ax = new_figure("vref drift with a probe-card step at t = 150", "touchdown", "vref deviation (mV)", figsize=(12, 4))
ax.plot(z8, ".", ms=3, color="grey", alpha=0.6, label="reading")
ax.plot(x8, "k", lw=1, label="truth")
ax.plot(xf8, "C0", lw=2, label="Kalman estimate")
ax.fill_between(np.arange(300), xf8 - 2 * np.sqrt(Pf8), xf8 + 2 * np.sqrt(Pf8), color="C0", alpha=0.2)
ax.axhline(LIMIT, color="r", ls="--", label="recalibration limit")
ax.legend(ncol=5, fontsize=8)
plt.show()
"""),
md(r"""
The raw-reading rule fires many false alarms because single readings have a 1 mV sd. The estimate rule is quiet before the step but reacts with some delay; the confident rule is quieter still and slower. That is the escape/overkill trade-off of every gate, now in time: **false alarms vs detection delay**. After a logged probe-card change, resetting $P$ (e.g. $P = 10r$) removes most of the delay:
"""),
code(r"""
def kf_level_reset(z, q, r, reset_at, P_reset, x0, P0):
    x, P, out = x0, P0, np.zeros(len(z))
    for t in range(len(z)):
        if t > 0:
            P = P + q
        if t == reset_at:
            P = P_reset                          # known event: forget the old certainty
        K = P / (P + r)
        x, P = x + K * (z[t] - x), (1 - K) * P
        out[t] = x
    return out
xr8 = kf_level_reset(z8, 0.01, 1.0, 150, 10.0, z8[0], 1.0)
a = xr8 > LIMIT
print("with P reset at the logged event: false alarms before crossing", int((a & (x8 <= LIMIT))[:true_cross].sum()),
      " delay", int(np.flatnonzero(a[true_cross:])[0]))
"""),
md(r"""
**Contact resistance drift rate.** With the constant-velocity model the filter also returns the drift **rate** with an uncertainty, so you can forecast when the resistance will hit its limit (time to maintenance = (limit - position) / velocity).
"""),
code(r"""
pos_hat, vel_hat = res2["xf"][-1]
vel_sd = np.sqrt(res2["Pf"][-1, 1, 1])
print(f"last touchdown: position {pos_hat:.2f} mOhm, drift rate {vel_hat:.4f} +- {2 * vel_sd:.4f} mOhm/touchdown (true {df2['vel'].iloc[-1]:.4f})")
"""),
md(r"""
**What this result does and does not support.** It supports: "for a random-walk level with known $r$ and a well-estimated $q$, alarming on the Kalman estimate gives far fewer false alarms than alarming on single readings, at the cost of a delay of a few touchdowns that a $P$ reset at logged events reduces". It does **not** support: these numbers for a real tester without estimating $q$ and $r$ on its own data; the band coverage if the noise is heavy-tailed or the model is wrong (check the innovations, Part 7); or using the filter on readings from several testers or sites mixed together.
### Summary
- State-space model: $x_t = Fx_{t-1} + w_t$, $z_t = Hx_t + v_t$; the filter keeps the Gaussian belief $\mathcal N(\hat x_t, P_t)$.
- Predict: $P^- = FPF^\top + Q$. Update: $K = P^-H^\top(HP^-H^\top + R)^{-1}$, $\hat x = \hat x^- + K\nu$, $P = (I - KH)P^-$: Bayes for Gaussians (precisions add).
- Only $q/r$ shapes the estimate: lag vs noise. Steady state = EWMA with $\lambda = K_\infty$.
- The innovations give the likelihood (MLE of $q$, $r$) and the model check (white, NIS about 1).
- RTS smoother = hindsight estimate = GP posterior mean with a Brownian kernel, in $O(n)$.
Now open `assignment.ipynb`.
""")]
# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = r"""
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize
from statsmodels.tsa.statespace.mlemodel import MLEModel
from statsmodels.stats.diagnostic import acorr_ljungbox
from dslearn.data import kalman_drift_track, kalman_pos_vel
from dslearn.grader import check, check_array, check_function, set_module, summary
warnings.filterwarnings("ignore")
set_module("m29_kalman_filter")
df = kalman_drift_track(250, q=0.02, r=0.8, step_at=170, step_size=2.5, seed=6)
z, x_true = df["z"].to_numpy(), df["x_true"].to_numpy()
print(len(z), "touchdowns; readings z (mV) of a drifting tester reference, true level x_true")
def _ref_uc(zz, r, q, x0, P0):
    m = sm.tsa.UnobservedComponents(zz, level="local level")
    m.ssm.initialize_known(np.array([x0]), np.array([[P0]]))
    return m.smooth([r, q])
"""
TASKS = [
    (r"""**Task 1 (1-D Kalman filter).** Write `kalman_1d(z, q, r, x0, P0)` for the local-level model (Part 2.2) returning the arrays `xf` (filtered means) and `Pf` (filtered variances). The first step has **no** predict (the prior at $t = 0$ is $\mathcal N(x_0, P_0)$). Store `xf, Pf = kalman_1d(z, 0.02, 0.8, z[0], 1.0)`.""",
     "def kalman_1d(z, q, r, x0, P0):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nxf, Pf = None, None",
     "def kalman_1d(z, q, r, x0, P0):\n    x, P = x0, P0\n    xf, Pf = np.zeros(len(z)), np.zeros(len(z))\n    for t in range(len(z)):\n        if t > 0:\n            P = P + q\n        K = P / (P + r)\n        x = x + K * (z[t] - x)\n        P = (1 - K) * P\n        xf[t], Pf[t] = x, P\n    return xf, Pf\n\n\nxf, Pf = kalman_1d(z, 0.02, 0.8, z[0], 1.0)",
     r"""_u = _ref_uc(z, 0.8, 0.02, z[0], 1.0)
check_array("T1 xf = statsmodels filtered_state", xf, _u.filtered_state[0], tol=1e-7)
check_array("T1 Pf = statsmodels filtered_state_cov", Pf, _u.filtered_state_cov[0, 0], tol=1e-7)"""),
    (r"""**Task 2 (steady-state gain).** Write `k_inf(q, r)` from the Riccati solution $P^-_\infty = (q + \sqrt{q^2 + 4qr})/2$, $K_\infty = P^-_\infty/(P^-_\infty + r)$.""",
     "def k_inf(q, r):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def k_inf(q, r):\n    Pm = (q + np.sqrt(q * q + 4 * q * r)) / 2\n    return Pm / (Pm + r)",
     r"""def _kss(q, r):
    P = 10.0
    for _ in range(20000):
        P = P - P * P / (P + r) + q
    return P / (P + r)
check_function("T2 k_inf", k_inf, [((0.02, 0.8), _kss(0.02, 0.8)), ((1.0, 1.0), _kss(1.0, 1.0)), ((1e-3, 4.0), _kss(1e-3, 4.0))], tol=1e-8)"""),
    (r"""**Task 3 (EWMA = steady-state filter).** Store `lam = k_inf(0.02, 0.8)` and `ewma` = the EWMA $e_t = \lambda z_t + (1-\lambda)e_{t-1}$ for $t = 100..249$ started at $e_{100} = $ `xf[100]` (array of length 150).""",
     "lam = None  # YOUR CODE HERE\newma = None",
     "lam = k_inf(0.02, 0.8)\newma = np.zeros(150)\newma[0] = xf[100]\nfor i in range(1, 150):\n    ewma[i] = lam * z[100 + i] + (1 - lam) * ewma[i - 1]",
     r"""check_array("T3 EWMA equals the converged filter", ewma, _u.filtered_state[0, 100:], tol=1e-6)"""),
    (r"""**Task 4 (log-likelihood from the innovations).** Write `loglik_1d(z, q, r, x0, P0)` = $-\frac12\sum_t[\log(2\pi S_t) + \nu_t^2/S_t]$ with $\nu_t = z_t - \hat x_t^-$, $S_t = P_t^- + r$.""",
     "def loglik_1d(z, q, r, x0, P0):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def loglik_1d(z, q, r, x0, P0):\n    x, P, ll = x0, P0, 0.0\n    for t in range(len(z)):\n        if t > 0:\n            P = P + q\n        S = P + r\n        v = z[t] - x\n        ll += -0.5 * (np.log(2 * np.pi * S) + v * v / S)\n        K = P / S\n        x, P = x + K * v, (1 - K) * P\n    return ll",
     r"""check("T4 loglik = statsmodels sum(llf_obs)", loglik_1d(z, 0.02, 0.8, z[0], 1.0), _u.llf_obs.sum(), tol=1e-6)
check("T4 loglik at other params", loglik_1d(z, 0.1, 0.5, 0.0, 5.0), _ref_uc(z, 0.5, 0.1, 0.0, 5.0).llf_obs.sum(), tol=1e-6)"""),
    (r"""**Task 5 (MLE of q and r).** Maximise `loglik_1d(z, q, r, z[0], 1.0)` over $(r, q)$: minimise the negative over $(\log r, \log q)$ with `scipy.optimize.minimize(..., method="Nelder-Mead")` from $\log(0.5), \log(0.05)$ and tight tolerances (`xatol=1e-8, fatol=1e-10, maxiter=4000`). Store `r_hat`, `q_hat`.""",
     "r_hat, q_hat = None, None  # YOUR CODE HERE",
     "_o = minimize(lambda lp: -loglik_1d(z, np.exp(lp[1]), np.exp(lp[0]), z[0], 1.0), np.log([0.5, 0.05]), method=\"Nelder-Mead\", options=dict(xatol=1e-8, fatol=1e-10, maxiter=4000))\nr_hat, q_hat = np.exp(_o.x)",
     r"""_m = sm.tsa.UnobservedComponents(z, level="local level")
_m.ssm.initialize_known(np.array([z[0]]), np.array([[1.0]]))
_m.loglikelihood_burn = 0
_f = _m.fit(disp=0)
check_array("T5 (r_hat, q_hat) = statsmodels fit", np.array([r_hat, q_hat]), _f.params, tol=1e-3)"""),
    (r"""**Task 6 (RTS smoother).** Write `rts_1d(z, q, r, x0, P0)` returning the smoothed means `xs` and variances `Ps` (filter forward, then $C_t = P_t/P^-_{t+1}$, $\hat x_{t|n} = \hat x_t + C_t(\hat x_{t+1|n} - \hat x_t)$, $P_{t|n} = P_t + C_t^2(P_{t+1|n} - P^-_{t+1})$, with $P^-_{t+1} = P_t + q$ for the local level). Store `xs, Ps = rts_1d(z, 0.02, 0.8, z[0], 1.0)`.""",
     "def rts_1d(z, q, r, x0, P0):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nxs, Ps = None, None",
     "def rts_1d(z, q, r, x0, P0):\n    xf_, Pf_ = kalman_1d(z, q, r, x0, P0)\n    xs_, Ps_ = xf_.copy(), Pf_.copy()\n    for t in range(len(z) - 2, -1, -1):\n        Pm = Pf_[t] + q\n        C = Pf_[t] / Pm\n        xs_[t] = xf_[t] + C * (xs_[t + 1] - xf_[t])\n        Ps_[t] = Pf_[t] + C * C * (Ps_[t + 1] - Pm)\n    return xs_, Ps_\n\n\nxs, Ps = rts_1d(z, 0.02, 0.8, z[0], 1.0)",
     r"""check_array("T6 xs = statsmodels smoothed_state", xs, _u.smoothed_state[0], tol=1e-7)
check_array("T6 Ps = statsmodels smoothed_state_cov", Ps, _u.smoothed_state_cov[0, 0], tol=1e-7)
check("T6 smoothing never increases the variance", bool(np.all(Ps <= Pf + 1e-12)), True)"""),
    (r"""**Task 7 (2-D constant velocity).** For `d2 = kalman_pos_vel(150, q=0.002, r=2.0, v0=0.08, seed=6)` build $F$, $H$, $Q = q\begin{pmatrix}1/3 & 1/2\\ 1/2 & 1\end{pmatrix}$ ($\Delta t = 1$), $R = 2$, and run a matrix Kalman filter from $x_0 = (0, 0)$, $P_0 = \mathrm{diag}(10, 1)$. Store `xf2` (shape 150 x 2, filtered position and velocity).""",
     "d2 = kalman_pos_vel(150, q=0.002, r=2.0, v0=0.08, seed=6)\nz2 = d2[\"z\"].to_numpy()\nxf2 = None  # YOUR CODE HERE",
     "d2 = kalman_pos_vel(150, q=0.002, r=2.0, v0=0.08, seed=6)\nz2 = d2[\"z\"].to_numpy()\nF = np.array([[1.0, 1.0], [0.0, 1.0]])\nH = np.array([[1.0, 0.0]])\nQ = 0.002 * np.array([[1 / 3, 1 / 2], [1 / 2, 1.0]])\nx, P = np.zeros(2), np.diag([10.0, 1.0])\nxf2 = np.zeros((150, 2))\nfor t in range(150):\n    if t > 0:\n        x, P = F @ x, F @ P @ F.T + Q\n    S = H @ P @ H.T + 2.0\n    K = P @ H.T / S\n    x = x + (K * (z2[t] - H @ x)).ravel()\n    P = (np.eye(2) - K @ H) @ P\n    xf2[t] = x",
     r"""_mm = MLEModel(z2, k_states=2, initialization="known", initial_state=np.zeros(2), initial_state_cov=np.diag([10.0, 1.0]))
_mm["design"], _mm["transition"], _mm["selection"] = np.array([[1.0, 0.0]]), np.array([[1.0, 1.0], [0.0, 1.0]]), np.eye(2)
_mm["state_cov"], _mm["obs_cov"] = 0.002 * np.array([[1 / 3, 1 / 2], [1 / 2, 1.0]]), np.array([[2.0]])
check_array("T7 xf2 = statsmodels MLEModel filtered_state", xf2, _mm.ssm.filter().filtered_state.T, tol=1e-7)"""),
    (r"""**Task 8 (innovation check).** For the filter of Task 1 compute the standardised innovations $u_t = \nu_t/\sqrt{S_t}$ and store `nis_mean` = mean of $u_t^2$ and `lb_p` = the Ljung-Box p-value at lag 10 (`acorr_ljungbox(u, lags=[10])["lb_pvalue"].iloc[0]`). Then repeat with an assumed $q = 10^{-5}$ (too small) and store `lb_p_small`.""",
     "nis_mean, lb_p, lb_p_small = None, None, None  # YOUR CODE HERE",
     "def _innov(q):\n    x, P, u = z[0], 1.0, np.zeros(len(z))\n    for t in range(len(z)):\n        if t > 0:\n            P = P + q\n        S = P + 0.8\n        u[t] = (z[t] - x) / np.sqrt(S)\n        K = P / S\n        x, P = x + K * (z[t] - x), (1 - K) * P\n    return u\n\n\n_uu = _innov(0.02)\nnis_mean = float(np.mean(_uu ** 2))\nlb_p = float(acorr_ljungbox(_uu, lags=[10])[\"lb_pvalue\"].iloc[0])\nlb_p_small = float(acorr_ljungbox(_innov(1e-5), lags=[10])[\"lb_pvalue\"].iloc[0])",
     r"""_e = _u.forecasts_error[0] / np.sqrt(_u.forecasts_error_cov[0, 0])
check("T8 nis_mean", nis_mean, float(np.mean(_e ** 2)), tol=1e-6)
check("T8 lb_p", lb_p, float(acorr_ljungbox(_e, lags=[10])["lb_pvalue"].iloc[0]), tol=1e-6)
_us = _ref_uc(z, 0.8, 1e-5, z[0], 1.0)
check("T8 lb_p_small", lb_p_small, float(acorr_ljungbox(_us.forecasts_error[0] / np.sqrt(_us.forecasts_error_cov[0, 0]), lags=[10])["lb_pvalue"].iloc[0]), tol=1e-6)
check("T8 a too-small q gives non-white innovations (p < 0.05)", bool(lb_p_small < 0.05), True)"""),
    (r"""**Task 9 (limit alarm).** The recalibration limit is 2.0 mV. Store `t_cross` = first index where `x_true > 2`, `fa_raw` = number of indices before `t_cross` with `z > 2`, `fa_kf` = number before `t_cross` with `xf > 2`, and `delay_kf` = (first index $\ge$ `t_cross` with `xf > 2`) minus `t_cross`.""",
     "t_cross, fa_raw, fa_kf, delay_kf = None, None, None, None  # YOUR CODE HERE",
     "t_cross = int(np.argmax(x_true > 2.0))\nfa_raw = int((z[:t_cross] > 2.0).sum())\nfa_kf = int((xf[:t_cross] > 2.0).sum())\ndelay_kf = int(np.flatnonzero(xf[t_cross:] > 2.0)[0])",
     r"""_f0 = _u.filtered_state[0]
_tc = int(np.argmax(x_true > 2.0))
check("T9 t_cross", t_cross, _tc)
check("T9 fa_raw", fa_raw, int((z[:_tc] > 2.0).sum()))
check("T9 fa_kf", fa_kf, int((_f0[:_tc] > 2.0).sum()))
check("T9 delay_kf", delay_kf, int(np.flatnonzero(_f0[_tc:] > 2.0)[0]))
check("T9 the Kalman estimate gives fewer false alarms than raw readings", bool(fa_kf < fa_raw), True)"""),
    (r"""**Task 10 (interpretation).** Answer with `True` / `False`:
- `only_ratio_matters`: does multiplying both $q$ and $r$ by 10 leave the filtered **mean** unchanged (with $P_0$ also multiplied by 10)?
- `gain_near_one_when_r_small`: is the Kalman gain close to 1 when the measurement noise $r$ is tiny?
- `ewma_is_kalman`: is an EWMA chart the steady-state Kalman filter of a random-walk level?
- `smoother_for_realtime`: can the RTS smoother be used for a real-time alarm at the current touchdown?""",
     "only_ratio_matters = None  # YOUR CODE HERE\ngain_near_one_when_r_small = None\newma_is_kalman = None\nsmoother_for_realtime = None",
     "only_ratio_matters = True\ngain_near_one_when_r_small = True\newma_is_kalman = True\nsmoother_for_realtime = False",
     r"""check("T10 only_ratio_matters", only_ratio_matters, bool(np.allclose(_ref_uc(z, 8.0, 0.2, z[0], 10.0).filtered_state[0], _u.filtered_state[0])))
check("T10 gain_near_one_when_r_small", gain_near_one_when_r_small, True)
check("T10 ewma_is_kalman", ewma_is_kalman, True)
check("T10 smoother_for_realtime", smoother_for_realtime, False)"""),
]
def build(kind: str):
    head = (f"# m29 Kalman filter: {kind}\n\n"
            "Data: `kalman_drift_track(250, q=0.02, r=0.8, step_at=170, step_size=2.5, seed=6)`: the vref deviation (mV) of "
            "one tester read at every touchdown: a random-walk level (process noise q) plus reading noise (variance r), with a "
            "+2.5 mV probe-card step at touchdown 170. Task 7 uses `kalman_pos_vel` (contact resistance and its drift rate). "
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
