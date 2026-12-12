"""m26 Bayesian inference & MCMC: Beta-Binomial fail-rate updater, a Metropolis-Hastings chain stepper with the live acceptance ratio, and partial pooling of per-lot fail rates."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import optimize, special, stats
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.data import lot_fail_counts  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import new_figure, use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import assignment_panel, demo_block, module_nav  # noqa: E402
st.title("m26 Bayesian inference & MCMC explorer")
assignment_panel("m26_bayesian_mcmc")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "**Bayesian inference** treats an unknown quantity, here the **fail rate** $p$ of a lot, as uncertain and "
        "describes it with a probability distribution. You start with a **prior** (what similar lots usually do), "
        "multiply by the **likelihood** of the fails you actually saw, and get the **posterior**: "
        r"$p(\theta\mid D) \propto p(D\mid\theta)\,p(\theta)$. For fails out of units tested, a Beta prior gives a "
        r"Beta posterior: $\text{Beta}(a, b) \to \text{Beta}(a + k,\ b + n - k)$, i.e. *add the fails to $a$ and the "
        "passes to $b$*.\n\n"
        "When no formula exists, **MCMC** (Markov chain Monte Carlo) draws samples from the posterior using only "
        "its unnormalised density. Metropolis-Hastings proposes a random step and accepts it with probability "
        r"$\min(1, f(\theta')/f(\theta))$; the visited values form the sample.\n\n"
        "**Analogy:** a weather forecast mixes climate history (prior) with today's radar (data). A new radar image "
        "updates the forecast without throwing the climate away; with a storm on the radar the climate hardly "
        "matters any more (lots of data swamp the prior).\n\n"
        "**The data here.** A: one lot with $k$ fails in $n$ units (you set them). B: an MH chain sampling that "
        "lot's posterior. C: `lot_fail_counts`: 15 lots of one product, 40 to 4000 units each, true rates drawn "
        "from a common population.")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        "1. Part A, set $k = 0$ fails and $n = 60$ units, prior strength 2 -> the posterior hugs 0 and the 95 % "
        "upper limit is about 5 % -> the Bayesian 'rule of three': zero fails still give a finite, honest limit.\n"
        "2. Raise the prior strength to 1000 -> the posterior barely moves from the prior mean -> a strong prior "
        "needs strong evidence; check it with real history.\n"
        "3. Move the **probe fail rate** -> the live panel shows prior x likelihood at that $p$ and the "
        r"posterior probability $P(p > p_{\text{probe}})$ -> this is the number to quote for 'is the rate above "
        "spec?'.\n"
        "4. Part B, set the proposal scale to 0.05 x sd -> almost every step is accepted but the trace crawls (low "
        "ESS); set it to 20 -> the trace shows long flat steps (rejections) -> both waste effort; about 2.4 is best.\n"
        "5. Press **+1 step** a few times -> the live panel computes the acceptance ratio for that exact step, the "
        "uniform draw $u$, and whether it moved.\n"
        "6. Part C, lower the population concentration $\\kappa$ -> lots really differ, pooling shrinks less; raise "
        "it -> small lots are pulled hard toward the population mean.")
use_style()
# ---------------------------------------------------------------- part A
st.header("A. Beta-Binomial: a lot's fail rate from few fails")
_chart1, _ctl1, _notes1 = demo_block("26_bayesian_mcmc_1")
a1c = a2c = a3c = _ctl1
prior_mean = a1c.slider("prior mean fail rate", 0.001, 0.2, 0.02, step=0.001, format="%.3f",
                        help="What similar lots usually fail at (history of the same product and program). "
                             "Recommended: the pooled rate of the last comparable lots.")
strength = a1c.slider("prior strength a + b (units of evidence)", 1.0, 2000.0, 100.0, step=1.0,
                      help="How many units of evidence the prior is worth. 1-2 = weak (data decide); 100-300 = "
                           "a typical lot-to-lot spread; 1000+ = you are nearly sure already.")
n_units = a2c.slider("units tested n", 10, 5000, 200, step=10,
                     help="Units tested in this lot (first-pass results only).")
k_fail = a2c.slider("fails k", 0, int(n_units), min(7, int(n_units)),
                    help="Fails of the bin of interest in this lot.")
conf = a3c.slider("credible level", 0.80, 0.99, 0.95, step=0.01,
                  help="Probability content of the credible interval and of the one-sided upper limit.")
a_pr, b_pr = prior_mean * strength, (1 - prior_mean) * strength
a_po, b_po = a_pr + k_fail, b_pr + n_units - k_fail
post = stats.beta(a_po, b_po)
x_hi = float(min(1.0, 1.25 * max(post.ppf(0.9995), stats.beta.ppf(0.99, a_pr, b_pr), k_fail / n_units + 1e-3)))
x_lo = float(max(0.0, 0.8 * min(post.ppf(0.0005), stats.beta.ppf(0.01, a_pr, b_pr))))
probe_p = a3c.slider("probe fail rate p", 0.0005, 0.5, 0.03, step=0.0005, format="%.4f",
                     help="A fail rate at which the prior, likelihood and posterior are evaluated live, and for "
                          "which P(p > probe | data) is computed (e.g. your spec limit).")
pm_ = a_po / (a_po + b_po)
w_data = n_units / (strength + n_units)
lo_ci, hi_ci = post.ppf([(1 - conf) / 2, (1 + conf) / 2])
up1 = post.ppf(conf)
cp_up = stats.beta.ppf(conf, k_fail + 1, n_units - k_fail) if k_fail < n_units else 1.0
p_exceed = float(post.sf(probe_p))
st.markdown("**Live equation: the conjugate update and the posterior mean as a weighted average**")
live_equation(
    symbolic=(rf"\text{{Beta}}({sym('a', 'a', 0)}, {sym('b', 'b', 0)}) \xrightarrow{{{sym('k', 'k', 1)}\text{{ fails in }}"
              rf"{sym('n', 'n', 1)}}} \text{{Beta}}({sym('a', 'a', 0)} + {sym('k', 'k', 1)},\ {sym('b', 'b', 0)} + "
              rf"{sym('n', 'n', 1)} - {sym('k', 'k', 1)}),\quad E[p\mid k] = \frac{{a+b}}{{a+b+n}}\cdot\frac{{a}}{{a+b}}"
              rf" + \frac{{n}}{{a+b+n}}\cdot\frac{{k}}{{n}}"),
    substituted=(rf"\text{{Beta}}({val(a_pr, '.3g', 0)} + {val(k_fail, '.0f', 1)},\ {val(b_pr, '.4g', 0)} + "
                 rf"{val(n_units, '.0f', 1)} - {val(k_fail, '.0f', 1)}) = \text{{Beta}}({val(a_po, '.4g', 2)},\ "
                 rf"{val(b_po, '.5g', 2)}),\quad E = {val(1 - w_data, '.3f', 0)}\cdot{val(prior_mean, '.4f', 0)} + "
                 rf"{val(w_data, '.3f', 1)}\cdot{val(k_fail / n_units, '.4f', 1)}"),
    result=(rf"E[p\mid k] = {pm_:.4f},\quad {conf:.0%}\ \text{{credible}} = [{lo_ci:.4f},\ {hi_ci:.4f}],\quad "
            rf"\text{{one-sided upper}} = {up1:.4f},\quad P(p > {probe_p:.4f}\mid k) = {p_exceed:.3f}").replace("%", r"\%"),
    title="Prior (blue) + data (vermillion) = posterior (green)",
)
lp_prior = stats.beta.pdf(probe_p, a_pr, b_pr)
lik_probe = stats.binom.pmf(k_fail, n_units, probe_p)
param_legend([
    ("a,\\ b", "prior 'fails' and 'passes' (blue curve)", f"{a_pr:.3g},\\ {b_pr:.4g}", 0),
    ("k,\\ n", "fails and units of this lot (vermillion likelihood)", f"{k_fail},\\ {n_units}", 1),
    ("a',\\ b'", "posterior parameters (green curve)", f"{a_po:.4g},\\ {b_po:.5g}", 2),
    ("p_{probe}", "probe rate (purple line): prior density, likelihood there",
     f"{probe_p:.4f}:\\ {lp_prior:.3g},\\ {lik_probe:.3g}", 3),
    ("w", "data weight n/(a+b+n)", f"{w_data:.3f}", 1),
])
if strength > 5 * n_units:
    st.warning(f"The prior is worth {strength:.0f} units, more than 5 x this lot ({n_units}): the posterior mostly "
               "repeats the prior. Use such a prior only if history really justifies it.")
elif k_fail == 0:
    st.info(f"Zero fails: the raw rate 0 is not a usable estimate, but the posterior gives a mean of {pm_:.4f} and a "
            f"{conf:.0%} upper limit of {up1:.4f} (Clopper-Pearson: {cp_up:.4f}; rule of three 3/n = {3 / n_units:.4f}).")
else:
    st.info(f"The data carry {w_data:.0%} of the weight. Posterior mean {pm_:.4f} vs raw k/n = {k_fail / n_units:.4f}; "
            f"P(p > {probe_p:.4f}) = {p_exceed:.1%}.")
st.markdown("*In test terms: the horizontal axis is the lot's true fail rate for one bin; the green curve says which "
            "rates are plausible after testing, the shaded band is where the true rate lies with the chosen "
            "probability, and the purple line is your spec or alarm level.*")
xg = np.linspace(max(x_lo, 1e-6), x_hi, 1200)
fig, ax = new_figure("", "fail rate p", "density")
ax.plot(xg, stats.beta.pdf(xg, a_pr, b_pr), color=PARAM_COLORS[0], lw=2, label=f"prior Beta({a_pr:.3g}, {b_pr:.4g})")
ax.plot(xg, stats.beta.pdf(xg, k_fail + 1, n_units - k_fail + 1), color=PARAM_COLORS[1], lw=2, ls="--",
        label="likelihood (scaled to area 1)")
ypost = post.pdf(xg)
ax.plot(xg, ypost, color=PARAM_COLORS[2], lw=3, label=f"posterior Beta({a_po:.4g}, {b_po:.5g})")
band = (xg >= lo_ci) & (xg <= hi_ci)
ax.fill_between(xg[band], 0, ypost[band], color=PARAM_COLORS[2], alpha=0.25, label=f"{conf:.0%} credible interval")
ax.axvline(cp_up, color=PARAM_COLORS[7], ls=":", label=f"Clopper-Pearson {conf:.0%} upper")
ax.axvline(probe_p, color=PARAM_COLORS[3], lw=2, label="probe p")
ymax = float(np.nanmax(np.r_[ypost, stats.beta.pdf(xg, k_fail + 1, n_units - k_fail + 1)]))
ax.set_ylim(0, 1.15 * ymax if np.isfinite(ymax) and ymax > 0 else 1)
ax.set_xlim(xg[0], xg[-1])
ax.legend(fontsize=8)
_chart1.pyplot(fig)
plt.close(fig)
_notes1.caption("How to read this chart: the blue curve is your belief before the lot, the dashed vermillion curve is "
           "what the lot's fails alone say (the likelihood, rescaled), and the green curve is the combination. "
           "The green curve always lies between the other two, closer to whichever is sharper. The shaded band "
           "is the credible interval; the grey dotted line is the classical exact upper limit for comparison.")
# ---------------------------------------------------------------- part B
st.header("B. Metropolis-Hastings: sampling the same posterior step by step")
post_sd = float(post.std())
_chart2, _ctl2, _notes2 = demo_block("26_bayesian_mcmc_2")
b1c = b2c = b3c = _ctl2
mult = b1c.slider("proposal scale s (x posterior sd)", 0.05, 20.0, 2.4, step=0.05,
                  help="Size of the random-walk step. Too small: everything accepted, tiny moves. Too large: most "
                       "proposals rejected, the chain sticks. Recommended about 2.4 x sd (acceptance about 0.44).")
n_steps = b1c.slider("chain length", 200, 5000, 2000, step=100,
                     help="Number of MH iterations per chain (4 chains are run for R-hat).")
start = b2c.slider("start value p0", 0.001, 0.5, 0.15, step=0.001, format="%.3f",
                   help="Where the chain starts. A start far in the tail shows why burn-in is needed.")
burn = b2c.slider("burn-in (dropped draws)", 0, 1000, 200, step=50,
                  help="First draws discarded while the chain travels to the high-density region.")
seed = b3c.number_input("Seed", value=0, step=1, help="Seed of the proposals and uniform draws.")
if "mh_probe" not in st.session_state:
    st.session_state["mh_probe"] = 1
st.session_state["mh_probe"] = int(min(max(st.session_state["mh_probe"], 1), n_steps))
def _bump(d):
    st.session_state["mh_probe"] = int(min(max(st.session_state["mh_probe"] + d, 1), n_steps))
bb1, bb2, bb3, bb4 = b3c.columns(4)
bb1.button("-1", on_click=_bump, args=(-1,), help="Go back one MH step.")
bb2.button("+1 step", on_click=_bump, args=(1,), help="Advance the probe to the next MH step.")
bb3.button("+10", on_click=_bump, args=(10,), help="Advance 10 steps.")
bb4.button("+100", on_click=_bump, args=(100,), help="Advance 100 steps.")
probe_t = b3c.slider("probe step t", 1, int(n_steps), key="mh_probe",
                     help="The MH iteration whose proposal, acceptance ratio and decision are shown live.")
def _logf(x, a, b):
    if x <= 0 or x >= 1:
        return -np.inf
    return (a - 1) * np.log(x) + (b - 1) * np.log1p(-x)
@st.cache_data(show_spinner=False)
def run_chains(a, b, scale, n, x0, seed_):
    out = []
    for c in range(4):
        rng = np.random.default_rng(int(seed_) * 10 + c)
        x = float(x0) if c == 0 else float(np.clip(x0 * (0.3 + 0.6 * c), 1e-4, 0.999))
        lx = _logf(x, a, b)
        rec = np.empty((n, 6))
        for t in range(n):
            prop = x + scale * rng.normal()
            lp = _logf(prop, a, b)
            u = rng.random()
            acc = bool(np.log(u) < lp - lx)
            rec[t] = x, prop, lx, lp, u, acc
            if acc:
                x, lx = prop, lp
        out.append(rec)
    return np.array(out)
def rhat(ch):
    M, N = ch.shape
    W = ch.var(axis=1, ddof=1).mean()
    if W <= 0:
        return float("inf")
    B = N * ch.mean(axis=1).var(ddof=1)
    return float(np.sqrt(((N - 1) / N * W + B / N) / W))
def ess(x):
    x = np.asarray(x, float) - np.mean(x)
    if np.allclose(x, 0):
        return 1.0
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac = ac / ac[0]
    s, t = 0.0, 1
    while t + 1 < n:
        pr = ac[t] + ac[t + 1]
        if pr < 0:
            break
        s += pr
        t += 2
    return float(n / (1 + 2 * s))
rec = run_chains(float(a_po), float(b_po), float(mult * post_sd), int(n_steps), float(start), int(seed))
after = np.where(rec[:, :, 5].astype(bool), rec[:, :, 1], rec[:, :, 0])   # state after each step
burn_eff = min(int(burn), int(n_steps) - 20)
kept = after[:, burn_eff:]
acc_rate = float(rec[0, :, 5].mean())
half = kept.shape[1] // 2
rh = rhat(np.vstack([kept[:, :half], kept[:, half:2 * half]]))
ess0 = ess(kept[0])
r = rec[0, probe_t - 1]
cur, prop, lcur, lprop, u, accd = r
ratio_log = lprop - lcur
alpha_acc = float(np.exp(min(0.0, ratio_log))) if np.isfinite(ratio_log) else 0.0
m1, m2, m3, m4 = st.columns(4)
m1.metric("acceptance rate (chain 1)", f"{acc_rate:.2f}")
m2.metric("ESS of chain 1 (after burn-in)", f"{ess0:.0f} of {kept.shape[1]}")
m3.metric("split R-hat (4 chains)", f"{rh:.3f}")
m4.metric("MH mean vs exact", f"{kept.mean():.4f} / {pm_:.4f}")
st.markdown(f"**Live equation: the Metropolis acceptance ratio at step t = {probe_t}**")
prop_txt = val(prop, ".5f", 1)
live_equation(
    symbolic=(rf"{sym('a', r'\alpha', 3)} = \min\Big(1,\ \frac{{f({sym('pp', "p'", 1)})}}{{f({sym('p', 'p_t', 0)})}}\Big)"
              rf" = \min\big(1,\ e^{{\log f(p') - \log f(p_t)}}\big),\quad \log f(p) = (a'-1)\log p + (b'-1)\log(1-p),"
              rf"\quad \text{{accept if }} {sym('u', 'u', 6)} < \alpha"),
    substituted=(rf"p_t = {val(cur, '.5f', 0)},\ p' = p_t + s\varepsilon = {prop_txt},\quad "
                 rf"\log f(p') - \log f(p_t) = {val(lprop, '.3f', 1)} - {val(lcur, '.3f', 0)} = {val(ratio_log, '.3f')}"),
    result=(rf"\alpha = {alpha_acc:.4f},\quad u = {u:.4f}\ \Rightarrow\ "
            + (r"\text{accepted: } p_{t+1} = p'" if accd else r"\text{rejected: } p_{t+1} = p_t\ \text{(repeat)}")),
    title="Blue = current state, vermillion = proposal, purple = acceptance probability, gold = uniform draw",
)
param_legend([
    ("p_t", "current state of chain 1 at the probe step (blue marker)", f"{cur:.5f}", 0),
    ("p'", "proposed value (vermillion marker; outside (0, 1) means f = 0)", f"{prop:.5f}", 1),
    (r"\alpha", "acceptance probability", f"{alpha_acc:.4f}", 3),
    ("u", "uniform random draw compared with alpha", f"{u:.4f}", 6),
    ("s", "proposal sd", f"{mult * post_sd:.5f}", 7),
])
if acc_rate > 0.85:
    st.warning(f"Acceptance {acc_rate:.2f} is very high: the steps are too small, the chain crawls (ESS {ess0:.0f}). "
               "Increase the proposal scale.")
elif acc_rate < 0.15:
    st.warning(f"Acceptance {acc_rate:.2f} is very low: most proposals land in the tails and the chain sticks "
               f"(ESS {ess0:.0f}). Decrease the proposal scale.")
else:
    st.success(f"Acceptance {acc_rate:.2f} is in the efficient range (about 0.2-0.5).")
if rh > 1.01:
    st.warning(f"Split R-hat {rh:.3f} > 1.01: the 4 chains disagree (not converged, or burn-in too short). Run longer "
               "or raise the burn-in.")
st.markdown("*In test terms: each point of the trace is one plausible value of the lot's fail rate; the "
            "histogram of the kept values should reproduce the green posterior of part A, which here we know "
            "exactly, so you can see the sampler is right before trusting it on models without a formula.*")
fig2, axs = plt.subplots(1, 2, figsize=(14, 4))
it = np.arange(1, n_steps + 1)
for c in range(4):
    axs[0].plot(it, after[c], lw=0.7 if c == 0 else 0.4, alpha=1 if c == 0 else 0.5,
                color=PARAM_COLORS[0] if c == 0 else PARAM_COLORS[7], label="chain 1" if c == 0 else None)
axs[0].axvspan(0, burn_eff, color="grey", alpha=0.15, label="burn-in")
axs[0].scatter([probe_t], [cur], color=PARAM_COLORS[0], s=80, edgecolors="k", zorder=5)
axs[0].scatter([probe_t], [prop], color=PARAM_COLORS[1], s=80, marker="X", edgecolors="k", zorder=5, label="proposal at t")
axs[0].set(xlabel="iteration", ylabel="p", title="Trace plot (chain 1 coloured, chains 2-4 grey)")
axs[0].legend(fontsize=8, loc="upper right")
xs = np.linspace(max(1e-6, post.ppf(0.0005)), post.ppf(0.9995), 400)
axs[1].hist(kept.ravel(), bins=60, density=True, color=PARAM_COLORS[5], alpha=0.6, label="MH draws (4 chains, kept)")
axs[1].plot(xs, post.pdf(xs), color=PARAM_COLORS[2], lw=2.5, label="exact posterior")
axs[1].axvline(cur, color=PARAM_COLORS[0], lw=1.5)
axs[1].axvline(prop, color=PARAM_COLORS[1], lw=1.5, ls="--")
axs[1].set(xlabel="p", ylabel="density", title="Histogram of draws vs closed form")
axs[1].legend(fontsize=8)
plt.tight_layout()
_chart2.pyplot(fig2)
plt.close(fig2)
_notes2.caption("How to read these charts. **Left**: the chain's value at every iteration. A good chain looks like a "
           "fuzzy horizontal band ('hairy caterpillar'); a slow drift means steps too small, flat stretches mean "
           "many rejections, and the grey zone is the burn-in that is dropped. The markers show the current state "
           "and the proposal at the probe step. **Right**: the kept draws should follow the green exact posterior; "
           "with a low ESS the histogram is ragged.")
# ---------------------------------------------------------------- part C
st.header("C. Partial pooling: per-lot fail rates that borrow strength")
_chart3, _ctl3, _notes3 = demo_block("26_bayesian_mcmc_3")
c1c = c2c = c3c = _ctl3
kap_true = c1c.slider(r"true population concentration $\kappa$", 10.0, 3000.0, 300.0, step=10.0,
                      help="How alike the lots really are (prior strength in units). Small = lots differ a lot; "
                           "large = all lots have almost the same rate.")
mu_true = c1c.slider(r"true population mean rate $\mu$", 0.005, 0.1, 0.02, step=0.005, format="%.3f",
                     help="Average fail rate of the product's lots.")
n_lots = c2c.slider("number of lots", 5, 30, 15, help="More lots = better estimates of mu and kappa.")
seed_c = c2c.number_input("Seed (lots)", value=0, step=1, help="Seed of the simulated lots.")
@st.cache_data(show_spinner=False)
def pool(nl, m, kp, s):
    d = lot_fail_counts(n_lots=int(nl), mean_rate=float(m), kappa=float(kp), seed=int(s))
    k, n = d["fails"].to_numpy(), d["n"].to_numpy()
    def neg(th):
        mm, kk = special.expit(th[0]), np.exp(th[1])
        return -stats.betabinom.logpmf(k, n, mm * kk, (1 - mm) * kk).sum()
    x0 = [special.logit(np.clip(k.sum() / n.sum(), 1e-4, 0.5)), np.log(100)]
    rs = optimize.minimize(neg, x0, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 2000})
    th1 = float(np.clip(rs.x[1], np.log(1.0), np.log(1e6)))
    return d, float(special.expit(rs.x[0])), float(np.exp(th1))
dlot, mu_hat, kap_hat = pool(n_lots, mu_true, kap_true, seed_c)
probe_lot = c3c.slider("probe lot", 1, int(n_lots), 1, help="Lot whose shrinkage is computed live.")
n_i, k_i = dlot["n"].to_numpy(), dlot["fails"].to_numpy()
w_i = n_i / (n_i + kap_hat)
pooled = w_i * k_i / n_i + (1 - w_i) * mu_hat
dlot["pooled"] = pooled
j = probe_lot - 1
st.markdown(f"**Live equation: shrinkage of lot {dlot['lot'][j]} toward the population mean**")
live_equation(
    symbolic=(rf"E[p_i\mid\cdot] = {sym('w', 'w_i', 1)}\,\frac{{{sym('k', 'k_i', 0)}}}{{{sym('n', 'n_i', 0)}}} + "
              rf"(1 - {sym('w', 'w_i', 1)})\,{sym('mu', r'\hat\mu', 2)},\qquad {sym('w', 'w_i', 1)} = "
              rf"\frac{{{sym('n', 'n_i', 0)}}}{{{sym('n', 'n_i', 0)} + {sym('kap', r'\hat\kappa', 4)}}}"),
    substituted=(rf"E = {val(w_i[j], '.3f', 1)}\cdot\frac{{{val(k_i[j], '.0f', 0)}}}{{{val(n_i[j], '.0f', 0)}}} + "
                 rf"{val(1 - w_i[j], '.3f', 1)}\cdot{val(mu_hat, '.4f', 2)},\qquad w = \frac{{{val(n_i[j], '.0f', 0)}}}"
                 rf"{{{val(n_i[j], '.0f', 0)} + {val(kap_hat, '.0f', 4)}}}"),
    result=rf"E[p_i] = {pooled[j]:.4f}\quad(\text{{raw }} {k_i[j] / n_i[j]:.4f},\ \text{{true }} {dlot['true_rate'][j]:.4f})",
    title="Empirical Bayes: mu and kappa maximise the Beta-Binomial marginal likelihood of all lots",
)
param_legend([
    ("k_i/n_i", "raw rate of the probe lot (vermillion dot)", f"{k_i[j]}/{n_i[j]}", 0),
    ("w_i", "weight of the lot's own data", f"{w_i[j]:.3f}", 1),
    (r"\hat\mu", "estimated population mean (green dashed line)", f"{mu_hat:.4f}", 2),
    (r"\hat\kappa", "estimated concentration (prior strength in units)", f"{kap_hat:.0f}", 4),
])
rm_raw = float(np.sqrt(((k_i / n_i - dlot["true_rate"]) ** 2).mean()))
rm_pool = float(np.sqrt(((pooled - dlot["true_rate"]) ** 2).mean()))
if rm_pool < rm_raw:
    st.info(f"Pooling cut the RMSE vs the true lot rates from {rm_raw:.4f} to {rm_pool:.4f} (known here because the "
            "data are simulated).")
else:
    st.warning(f"Here pooling did not help (RMSE {rm_pool:.4f} vs raw {rm_raw:.4f}): with very different lots "
               r"(small $\kappa$) or a poor $\hat\kappa$, shrinkage can hurt single lots.")
st.markdown("*In test terms: each vertical line is one lot; the dot moves from its raw fail rate (vermillion) to the "
            "pooled estimate (blue). Small engineering lots move a lot, big production lots hardly at all.*")
fig3, ax3 = new_figure("", "lot size n (log scale)", "fail rate")
ax3.scatter(n_i, k_i / n_i, color=PARAM_COLORS[1], label="raw k/n", zorder=3)
ax3.scatter(n_i, pooled, color=PARAM_COLORS[0], label="pooled (EB)", zorder=3)
ax3.scatter(n_i, dlot["true_rate"], marker="x", color="k", label="true rate", zorder=4)
for a_, b_, c_ in zip(n_i, k_i / n_i, pooled):
    ax3.plot([a_, a_], [b_, c_], color="grey", lw=0.8)
ax3.scatter([n_i[j]], [pooled[j]], s=180, facecolors="none", edgecolors=PARAM_COLORS[3], lw=2, label="probe lot")
ax3.axhline(mu_hat, color=PARAM_COLORS[2], ls="--", label=r"$\hat\mu$")
ax3.set_xscale("log")
ax3.legend(fontsize=8)
_chart3.pyplot(fig3)
plt.close(fig3)
_notes3.caption("How to read this chart: x = lot size, y = fail rate. Grey segments show how far each lot's estimate "
           "was shrunk toward the green population mean; the black crosses are the true rates. Good pooling: blue "
           "dots closer to the crosses than the vermillion dots, especially on the left (small lots).")
st.dataframe(dlot.round(4), hide_index=True, width="stretch", height=220)
# ---------------------------------------------------------------- trace
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m26 Bayesian & MCMC", [
        {"concept": r"Conjugate update Beta$(a+k, b+n-k)$",
         "formula": r"p(\theta\mid D) \propto p(D\mid\theta)\,p(\theta)",
         "ds_role": "Uncertainty quantification with small samples",
         "ds_detail": "Turns counts into a full distribution: estimates, credible limits and exceedance "
                      "probabilities even with zero events.",
         "elec": "Fail rate and upper limit of a low-volume lot",
         "elec_detail": "Data: units and fails of one bin per lot. Decision: is the rate above spec with 95 % "
                        "probability? Pitfall: a strong prior from a different product hides a real excursion."},
        {"concept": "Metropolis-Hastings acceptance ratio",
         "formula": r"\alpha = \min(1, f(\theta')/f(\theta))",
         "ds_role": "Approximate inference (sampling)",
         "ds_detail": "Samples any posterior known up to a constant; the engine behind PyMC / Stan style models.",
         "elec": "Models with no closed form (e.g. drift + lot effects)",
         "elec_detail": "Data: any likelihood you can write down. Decision: report posterior quantiles. Pitfall: "
                        "an unconverged chain; always check R-hat and ESS."},
        {"concept": "Hierarchical Beta prior and shrinkage",
         "formula": r"E[p_i] = w_i\,k_i/n_i + (1-w_i)\mu",
         "ds_role": "Partial pooling / multilevel models",
         "ds_detail": "Borrows strength across groups; the principled middle between one model per group and "
                      "one model for all.",
         "elec": "Per-lot, per-tester, per-site fail rates",
         "elec_detail": "Data: counts per lot (or tester, site, probe card). Decision: which groups are really "
                        "different. Pitfall: pooling dissimilar products."},
        {"concept": r"Gaussian prior on weights = ridge",
         "formula": r"\mu_m = (X^\top X + \tfrac{\sigma^2}{\tau^2} I)^{-1}X^\top y",
         "ds_role": "Regularised regression with error bars",
         "ds_detail": "Explains ridge (m08) as a prior and adds a predictive variance per prediction.",
         "elec": "WS-to-FT parameter prediction with uncertainty",
         "elec_detail": "Data: WS parametrics vs an FT reading. Decision: guard-band where the predictive sd is "
                        "large. Pitfall: unscaled inputs make the prior unequal across features."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        "1. From the STDF summary build one row per lot: units tested (first pass) and fails of the bin of "
        "interest.\n"
        r"2. Fit $\mu, \kappa$ by maximising the Beta-Binomial marginal (`scipy.stats.betabinom`) on comparable "
        "past lots of the same product and program.\n"
        r"3. Each new lot: posterior Beta$(\mu\kappa + k, (1-\mu)\kappa + n - k)$; report the mean, the 95 % upper "
        "limit and P(rate > spec).\n"
        "4. Flag lots whose fails are outside the 99 % posterior predictive interval: pooling must not hide them.")
    st.markdown("#### When NOT to use it")
    st.markdown(
        "- You cannot justify any prior and need a purely frequentist release decision: use Clopper-Pearson.\n"
        "- Fails cluster on one wafer or one tester: the Binomial assumption breaks; model that level.\n"
        "- Groups are not exchangeable (different products, program revisions): do not pool them.\n"
        "- Thousands of parameters with a closed form available: use it; MCMC is slower and needs diagnostics.")
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(
        "- **Reliability**: gamma-exponential priors for MTBF (NIST e-Handbook 8.1.10, 8.4.6).\n"
        "- **Clinical trials**: Bayesian adaptive designs and borrowing from historical controls.\n"
        "- **Sports analytics**: shrinking batting averages of players with few at-bats.\n"
        "- **A/B testing**: Beta-Binomial posteriors for conversion rates.")
st.subheader("Key takeaways")
st.markdown(
    "- Posterior is proportional to likelihood x prior; Beta-Binomial adds fails to a and passes to b.\n"
    "- A credible interval is a probability statement about the parameter; zero fails still give a finite upper limit.\n"
    r"- Metropolis-Hastings accepts with $\min(1, f(\theta')/f(\theta))$; tune the scale, drop burn-in, check R-hat and ESS."
    "\n"
    "- Bayesian linear regression with a Gaussian prior = ridge, plus error bars.\n"
    "- Partial pooling shrinks small lots toward the population mean and lowers the average error.")
st.markdown("**Key formula**")
st.latex(r"p \mid k \sim \text{Beta}(a+k,\ b+n-k),\qquad \alpha(\theta\to\theta') = \min\Big(1,\ "
         r"\frac{f(\theta')\,q(\theta\mid\theta')}{f(\theta)\,q(\theta'\mid\theta)}\Big),\qquad "
         r"E[p_i] = \frac{n_i}{n_i+\kappa}\frac{k_i}{n_i} + \frac{\kappa}{n_i+\kappa}\mu")
st.markdown(
    r"- $a, b$: prior 'fails' and 'passes'; $k, n$: observed fails and units; $f$: unnormalised posterior density; "
    r"$q$: proposal density; $\mu, \kappa$: population mean rate and concentration.")
module_nav("m26_bayesian_mcmc")
