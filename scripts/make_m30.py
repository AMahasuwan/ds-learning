"""Generate the m30 hidden Markov model notebooks (lesson, assignment, solution) with nbformat.
Run: conda run -n ds_learning python scripts/make_m30.py
Idempotent: overwrites the three notebooks in modules/b4_bayesian_timeseries/m30_hmm/.
Follows the full 8-part model template (course/module_template.md), same structure as make_m22.py.
"""
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
OUT = Path(__file__).resolve().parent.parent / "modules" / "b4_bayesian_timeseries" / "m30_hmm"
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}
def md(text: str):
    return new_markdown_cell(text.strip("\n"))
def code(text: str):
    return new_code_cell(text.strip("\n"))
SETUP_LESSON = r"""
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from hmmlearn.hmm import CategoricalHMM, GaussianHMM
from dslearn.data import hmm_sample, handler_bin_sequence, yield_regime_series, HANDLER_STATES, HANDLER_BINS
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m30_hmm")
use_style()
np.set_printoptions(precision=4, suppress=True)
pd.set_option("display.precision", 4)
"""
LESSON = []
# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m30 Hidden Markov models (HMM): lesson
**Question the model answers:** *"I only see the bin of every touchdown on one test site (pass, contact fail, parametric fail). Behind it the handler / contactor is in a state I cannot see: good, intermittent contact, or failing. Which state is it in right now, when did it change, and how likely is this bin sequence under my model?"*
An HMM has a **hidden state** $s_t$ that jumps between $K$ values like a Markov chain (transition matrix $A$), and at every step emits an **observation** $o_t$ whose distribution depends only on the current state (emission matrix $B$, or a Gaussian per state). Three classic problems, each with its own algorithm:
1. **Likelihood** $P(o_{1:T})$: the **forward algorithm** (sum over all $K^T$ state paths in $O(TK^2)$).
2. **Decoding**, the single most likely state path: the **Viterbi algorithm** (max instead of sum).
3. **Learning** $A$, $B$, $\pi$ from observations alone: **Baum-Welch**, the EM algorithm of m19 applied to a chain.
| Part | Content |
|---|---|
| 1 | How it thinks: a hidden handler state that emits bins |
| 2 | The math: joint probability, forward / backward recursions, scaling, posteriors $\gamma$ and $\xi$, Viterbi, Baum-Welch derived as EM |
| 3 | Build it from scratch (NumPy): forward, backward, Viterbi, Baum-Welch; checked by brute-force enumeration and matched to hmmlearn |
| 4 | Statistics: dwell times, stationary distribution, label switching, local optima, choosing $K$ with BIC |
| 5 | Data: order, one sequence per site, encoding, length, missing touchdowns |
| 6 | Library: `CategoricalHMM` and `GaussianHMM` (every parameter); a Gaussian forward pass matched by hand |
| 7 | Failure modes, each with a check |
| 8 | Apply to test data: handler-state alarm vs a run rule (delay, false alarms) on a held-out sequence; yield regime changes; graded assignment |
**Prerequisites:** m03 (conditional probability, Bayes' rule, Markov property), m04 (maximum likelihood), m19 (EM for Gaussian mixtures: an HMM is a mixture whose component labels form a Markov chain).
**References used in this module**
- NIST/SEMATECH e-Handbook of Statistical Methods › 6.4.4.2. Stationarity › p.1843 (a stationary series has constant mean, variance and autocorrelation; a regime change breaks this, which is what the Gaussian HMM of Part 8.2 models explicitly).
- NIST/SEMATECH e-Handbook of Statistical Methods › 6.6.2.2. Model Identification › p.1972-1973 (information criteria such as AIC to automate the choice of model order; we use the same idea, BIC, to choose the number of hidden states).
- The textbook library has no dedicated HMM chapter; the algorithms below are derived in full in Part 2 and checked numerically against brute force and hmmlearn.
"""),
code(SETUP_LESSON)]
# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks
Picture one test site on a handler. Most of the time the contactor is **good**: almost every touchdown passes. Sometimes a pogo pin starts to stick: the site goes **intermittent**, and contact (open/short) fails appear in bursts. Occasionally it is **failing**: many fails of all kinds. You never see the state, only the bins.
Two assumptions make this tractable:
- **Markov state**: tomorrow's state depends only on today's: $P(s_t \mid s_{1:t-1}) = A_{s_{t-1} s_t}$. A state tends to persist (large diagonal of $A$), so fails cluster in time.
- **Conditionally independent emissions**: given the state, the bin of each touchdown is an independent draw from that state's bin distribution $B_{s_t,\cdot}$.
**Analogy:** a weather station you cannot read, only a friend's daily report "I carried an umbrella / sunglasses / nothing". Umbrella days come in runs because rainy weather persists. From the runs you infer the hidden weather.
"""),
code(r"""
df1 = handler_bin_sequence(600, seed=0)
A_true, B_true, pi_true = df1.attrs["A"], df1.attrs["B"], df1.attrs["pi"]
print("transition matrix A (rows = from, cols = to):\n", pd.DataFrame(A_true, index=HANDLER_STATES, columns=HANDLER_STATES))
print("emission matrix B (rows = state, cols = bin):\n", pd.DataFrame(B_true, index=HANDLER_STATES, columns=HANDLER_BINS))
fig, axes = plt.subplots(2, 1, figsize=(13, 4), sharex=True)
axes[0].step(df1.touchdown, df1.state, where="mid", color="C0")
axes[0].set(yticks=[0, 1, 2], yticklabels=HANDLER_STATES, title="hidden handler state (never observed)")
for b, col in zip(range(3), ["C2", "C1", "C3"]):
    m = df1.bin == b
    axes[1].scatter(df1.touchdown[m], df1.bin[m], s=6, color=col)
axes[1].set(yticks=[0, 1, 2], yticklabels=HANDLER_BINS, xlabel="touchdown", title="observed bin")
plt.tight_layout()
plt.show()
print(df1.groupby("state_name")["bin_name"].value_counts(normalize=True).unstack().round(2))
""")]
# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math, step by step
**Notation.** States $s_t \in \{1..K\}$, observations $o_t \in \{1..M\}$, $t = 1..T$. Parameters $\lambda = (\pi, A, B)$: $\pi_i = P(s_1 = i)$, $A_{ij} = P(s_{t+1} = j \mid s_t = i)$ (rows sum to 1), $B_{j}(o) = P(o_t = o \mid s_t = j)$.
### 2.1 Joint probability of one path
By the chain rule plus the two assumptions of Part 1:
$$P(o_{1:T}, s_{1:T}) = \pi_{s_1} B_{s_1}(o_1)\prod_{t=2}^{T} A_{s_{t-1}s_t}\,B_{s_t}(o_t).$$
The likelihood of the observations alone sums this over all $K^T$ paths: $P(o_{1:T}) = \sum_{s_{1:T}} P(o_{1:T}, s_{1:T})$. For $K = 3$, $T = 600$ that is $3^{600}$ terms: impossible directly.
### 2.2 The forward algorithm
Define $\alpha_t(j) = P(o_{1:t}, s_t = j)$. Split the sum over paths by the state at $t-1$:
$$\alpha_t(j) = \sum_{i} P(o_{1:t-1}, s_{t-1} = i)\,P(s_t = j \mid s_{t-1} = i)\,P(o_t \mid s_t = j) = \Big[\sum_i \alpha_{t-1}(i)\,A_{ij}\Big]\,B_j(o_t),$$
with $\alpha_1(j) = \pi_j B_j(o_1)$ and $P(o_{1:T}) = \sum_j \alpha_T(j)$. Cost $O(TK^2)$. The bracket is a **predict** step (push yesterday's belief through the chain), the multiplication by $B_j(o_t)$ an **update** step (Bayes' rule with today's evidence): the discrete cousin of the Kalman filter (m29).
### 2.3 Scaling (why and how)
$\alpha_t$ is a product of $t$ probabilities, so it underflows to 0 after a few hundred steps. Normalise at every step: $c_t = \sum_j \tilde\alpha_t(j)$, $\hat\alpha_t = \tilde\alpha_t / c_t$, where $\tilde\alpha_t(j) = [\sum_i\hat\alpha_{t-1}(i)A_{ij}]B_j(o_t)$. Then $\hat\alpha_t(j) = P(s_t = j \mid o_{1:t})$ (the **filtered** state probability) and $c_t = P(o_t \mid o_{1:t-1})$, so
$$\log P(o_{1:T}) = \sum_{t=1}^{T}\log c_t.$$
### 2.4 The backward algorithm and the posteriors
$\beta_t(i) = P(o_{t+1:T} \mid s_t = i)$, $\beta_T(i) = 1$, and splitting by the next state
$$\beta_t(i) = \sum_j A_{ij}\,B_j(o_{t+1})\,\beta_{t+1}(j).$$
Scaled with the same $c_t$: $\hat\beta_t = \tilde\beta_t / c_{t+1}$. Because $P(o_{1:T}, s_t = i) = \alpha_t(i)\beta_t(i)$,
$$\gamma_t(i) = P(s_t = i \mid o_{1:T}) = \hat\alpha_t(i)\,\hat\beta_t(i),$$
$$\xi_t(i,j) = P(s_t = i, s_{t+1} = j \mid o_{1:T}) = \frac{\hat\alpha_t(i)\,A_{ij}\,B_j(o_{t+1})\,\hat\beta_{t+1}(j)}{c_{t+1}}.$$
$\gamma$ is the **smoothed** probability (uses the whole sequence, past and future); $\hat\alpha$ is the **filtered** one (past only). For a real-time alarm only $\hat\alpha$ is available.
### 2.5 Viterbi: the most likely path
Replace the sum by a max. $\delta_t(j) = \max_{s_{1:t-1}} \log P(o_{1:t}, s_{1:t-1}, s_t = j)$:
$$\delta_1(j) = \log\pi_j + \log B_j(o_1),\qquad \delta_t(j) = \max_i\big[\delta_{t-1}(i) + \log A_{ij}\big] + \log B_j(o_t),\qquad \psi_t(j) = \arg\max_i[\cdot].$$
Then $\hat s_T = \arg\max_j \delta_T(j)$ and backtrack $\hat s_{t} = \psi_{t+1}(\hat s_{t+1})$. Logs avoid underflow (no scaling needed). The Viterbi path maximises the **joint** probability of the whole path; the sequence of $\arg\max_i \gamma_t(i)$ maximises each step **separately** and can even contain a transition with $A_{ij} = 0$.
### 2.6 Baum-Welch = EM for an HMM
The hidden states are the missing data (exactly as the component labels in a GMM, m19). The complete-data log-likelihood is
$$\log P(o, s) = \sum_i \mathbb 1[s_1 = i]\log\pi_i + \sum_{t=1}^{T-1}\sum_{i,j}\mathbb 1[s_t = i, s_{t+1} = j]\log A_{ij} + \sum_{t=1}^{T}\sum_j \mathbb 1[s_t = j]\log B_j(o_t).$$
**E-step:** take its expectation under $P(s \mid o, \lambda^{\text{old}})$: each indicator becomes its posterior probability, $\gamma_1(i)$, $\xi_t(i,j)$, $\gamma_t(j)$:
$$Q(\lambda) = \sum_i\gamma_1(i)\log\pi_i + \sum_{t,i,j}\xi_t(i,j)\log A_{ij} + \sum_{t,j}\gamma_t(j)\log B_j(o_t).$$
**M-step:** maximise each block separately with a Lagrange multiplier for its "sums to 1" constraint (m05). For row $i$ of $A$: $\partial/\partial A_{ij}\,[\sum_t\xi_t(i,j)\log A_{ij} - \mu(\sum_j A_{ij} - 1)] = 0 \Rightarrow A_{ij} = \sum_t\xi_t(i,j)/\mu$, and the constraint gives $\mu = \sum_{t,j}\xi_t(i,j) = \sum_{t<T}\gamma_t(i)$. Same for the others:
$$\pi_i^{\text{new}} = \gamma_1(i),\qquad A_{ij}^{\text{new}} = \frac{\sum_{t=1}^{T-1}\xi_t(i,j)}{\sum_{t=1}^{T-1}\gamma_t(i)},\qquad B_j^{\text{new}}(m) = \frac{\sum_{t:\,o_t = m}\gamma_t(j)}{\sum_{t}\gamma_t(j)}.$$
They are **expected counts**: "how often did we go from $i$ to $j$" and "how often did state $j$ emit bin $m$", with soft (probabilistic) state labels. If the states were known (supervised), the same formulas with hard 0/1 counts are the plain MLE. EM never decreases the likelihood (m19's argument: $\log P(o) \ge Q + H$ with equality at the old parameters), and it converges to a **local** maximum.
For **Gaussian emissions** (Part 8.2) the $B$ update becomes a $\gamma$-weighted mean and variance per state, exactly the GMM M-step.
"""),
md(r"""
### 2.7 Tiny worked case by brute force
$K = 2$, $M = 2$, $T = 6$: only $2^6 = 64$ paths, so we can list them all and check the forward sum and the Viterbi max exactly.
"""),
code(r"""
A2 = np.array([[0.9, 0.1], [0.3, 0.7]])
B2 = np.array([[0.8, 0.2], [0.25, 0.75]])
pi2 = np.array([0.6, 0.4])
o2 = np.array([0, 0, 1, 1, 1, 0])
def joint(path, o, A, B, pi):
    p = pi[path[0]] * B[path[0], o[0]]
    for t in range(1, len(o)):
        p *= A[path[t - 1], path[t]] * B[path[t], o[t]]
    return p
paths = list(itertools.product(range(2), repeat=len(o2)))
jp = np.array([joint(p, o2, A2, B2, pi2) for p in paths])
L_brute = jp.sum()
best_brute = np.array(paths[int(np.argmax(jp))])
print(f"{len(paths)} paths, P(o) = {L_brute:.6e}, best path {best_brute}, its probability {jp.max():.6e}")
""")]
# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy only)
Four functions, each checked against brute force on the tiny case and then matched to hmmlearn on the 600-touchdown handler sequence.
"""),
code(r"""
def forward(o, A, B, pi):
    # scaled forward pass: returns filtered probabilities alpha_hat (T x K) and scale factors c (T,)
    T, K = len(o), len(pi)
    alpha, c = np.zeros((T, K)), np.zeros(T)
    a = pi * B[:, o[0]]
    c[0] = a.sum()
    alpha[0] = a / c[0]
    for t in range(1, T):
        a = (alpha[t - 1] @ A) * B[:, o[t]]      # predict, then update
        c[t] = a.sum()
        alpha[t] = a / c[t]
    return alpha, c
def backward(o, A, B, c):
    T, K = len(o), A.shape[0]
    beta = np.ones((T, K))
    for t in range(T - 2, -1, -1):
        beta[t] = A @ (B[:, o[t + 1]] * beta[t + 1]) / c[t + 1]
    return beta
def posteriors(o, A, B, pi):
    alpha, c = forward(o, A, B, pi)
    beta = backward(o, A, B, c)
    gamma = alpha * beta
    xi = alpha[:-1, :, None] * A[None] * (B[:, o[1:]].T * beta[1:])[:, None, :] / c[1:, None, None]
    return gamma, xi, np.log(c).sum()
def viterbi(o, A, B, pi):
    T, K = len(o), len(pi)
    with np.errstate(divide="ignore"):
        lA, lB, lpi = np.log(A), np.log(B), np.log(pi)
    delta, psi = np.zeros((T, K)), np.zeros((T, K), dtype=int)
    delta[0] = lpi + lB[:, o[0]]
    for t in range(1, T):
        cand = delta[t - 1][:, None] + lA        # cand[i, j] = delta_{t-1}(i) + log A_ij
        psi[t] = cand.argmax(0)
        delta[t] = cand.max(0) + lB[:, o[t]]
    path = np.zeros(T, dtype=int)
    path[-1] = delta[-1].argmax()
    for t in range(T - 1, 0, -1):
        path[t - 1] = psi[t, path[t]]
    return path, delta[-1].max()
al2, c2 = forward(o2, A2, B2, pi2)
check("forward: sum of log scale factors = log of the brute-force sum over 64 paths", np.log(c2).sum(), np.log(L_brute), tol=1e-12)
g2, x2, _ = posteriors(o2, A2, B2, pi2)
g_brute = np.array([[jp[[p[t] == i for p in paths]].sum() / L_brute for i in range(2)] for t in range(len(o2))])
check_array("gamma = brute-force P(s_t = i | o)", g2, g_brute, tol=1e-12)
x_brute = np.array([[[jp[[p[t] == i and p[t + 1] == j for p in paths]].sum() / L_brute for j in range(2)] for i in range(2)] for t in range(len(o2) - 1)])
check_array("xi = brute-force P(s_t = i, s_t+1 = j | o)", x2, x_brute, tol=1e-12)
vp2, vl2 = viterbi(o2, A2, B2, pi2)
check_array("Viterbi path = brute-force argmax path", vp2, best_brute)
check("Viterbi log-probability = log of the best path's probability", vl2, np.log(jp.max()), tol=1e-12)
"""),
md(r"""
Now the 600-touchdown handler sequence against hmmlearn's `CategoricalHMM` with the true parameters plugged in (`init_params=""` so hmmlearn does not overwrite them):
"""),
code(r"""
o = df1["bin"].to_numpy()
X = o[:, None]                                  # hmmlearn wants a column of integer symbols
def make_hmm(A, B, pi, **kw):
    m = CategoricalHMM(n_components=A.shape[0], init_params="", **kw)
    m.startprob_, m.transmat_, m.emissionprob_ = pi.copy(), A.copy(), B.copy()
    m.n_features = B.shape[1]
    return m
hm = make_hmm(A_true, B_true, pi_true)
gamma, xi, ll = posteriors(o, A_true, B_true, pi_true)
vpath, vlog = viterbi(o, A_true, B_true, pi_true)
check("forward log-likelihood = hmmlearn score()", ll, hm.score(X), tol=1e-8)
check_array("gamma = hmmlearn predict_proba()", gamma, hm.predict_proba(X), tol=1e-8)
h_lp, h_path = hm.decode(X, algorithm="viterbi")
check_array("Viterbi path = hmmlearn decode()", vpath, h_path)
check("Viterbi log-probability = hmmlearn decode() logprob", vlog, h_lp, tol=1e-8)
check_array("every gamma row sums to 1", gamma.sum(1), np.ones(len(o)), tol=1e-10)
check_array("xi summed over j = gamma (t < T)", xi.sum(2), gamma[:-1], tol=1e-10)
print(f"log-likelihood {ll:.3f}; Viterbi accuracy vs true states {np.mean(vpath == df1.state):.3f}; "
      f"argmax-gamma accuracy {np.mean(gamma.argmax(1) == df1.state):.3f}")
"""),
md(r"""
**Baum-Welch from scratch** (formulas of 2.6), started from a deliberately wrong guess, and matched step by step to hmmlearn run with the same start values and the same number of iterations (`n_iter`, `tol=-inf` so it never stops early):
"""),
code(r"""
def baum_welch_step(o, A, B, pi):
    gamma, xi, ll = posteriors(o, A, B, pi)
    pi_n = gamma[0]
    A_n = xi.sum(0) / gamma[:-1].sum(0)[:, None]
    B_n = np.stack([gamma[o == m].sum(0) for m in range(B.shape[1])], axis=1) / gamma.sum(0)[:, None]
    return A_n, B_n, pi_n, ll
def baum_welch(o, A, B, pi, n_iter=50):
    hist = []
    for _ in range(n_iter):
        A, B, pi, ll = baum_welch_step(o, A, B, pi)
        hist.append(ll)                         # log-likelihood of the parameters BEFORE this update
    return A, B, pi, np.array(hist)
A0 = np.array([[0.8, 0.1, 0.1], [0.2, 0.6, 0.2], [0.1, 0.2, 0.7]])
B0 = np.array([[0.7, 0.15, 0.15], [0.4, 0.4, 0.2], [0.3, 0.3, 0.4]])
pi0 = np.array([0.5, 0.3, 0.2])
A_bw, B_bw, pi_bw, hist = baum_welch(o, A0, B0, pi0, n_iter=30)
hb = make_hmm(A0, B0, pi0, n_iter=30, tol=-np.inf, params="ste", implementation="scaling").fit(X)
check_array("Baum-Welch A = hmmlearn transmat_ (30 iterations)", A_bw, hb.transmat_, tol=1e-8)
check_array("Baum-Welch B = hmmlearn emissionprob_", B_bw, hb.emissionprob_, tol=1e-8)
check_array("Baum-Welch pi = hmmlearn startprob_", pi_bw, hb.startprob_, tol=1e-8)
check_array("log-likelihood history = hmmlearn monitor_.history", hist[-5:], np.array(hb.monitor_.history)[-5:], tol=1e-8)
check("EM never decreases the log-likelihood", bool(np.all(np.diff(hist) > -1e-9)), True)
fig, ax = new_figure("Baum-Welch: log-likelihood per EM iteration", "iteration", r"$\log P(o_{1:T})$")
ax.plot(hist, "o-")
plt.show()
print("estimated A:\n", A_bw.round(3), "\nestimated B:\n", B_bw.round(3))
"""),
md(r"""
The match with hmmlearn is exact, but look at the estimate: from this one start EM has pushed the good state's emissions to (1, 0, 0), a **local** optimum that is not the true $B$. EM is guaranteed to climb, not to reach the top: Part 4.3 fixes it with random restarts.
""")]
# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. The statistics behind it
### 4.1 Dwell time and the stationary distribution
The number of consecutive touchdowns spent in state $i$ is **geometric**: $P(d) = A_{ii}^{d-1}(1 - A_{ii})$, mean $1/(1 - A_{ii})$. So $A_{ii} = 0.97$ means a typical good stretch of about 33 touchdowns. The long-run share of time in each state is the **stationary distribution** $\bar\pi$ with $\bar\pi^\top A = \bar\pi^\top$: the left eigenvector of $A$ for eigenvalue 1, normalised to sum 1.
"""),
code(r"""
dwell = 1 / (1 - np.diag(A_true))
w, vl = np.linalg.eig(A_true.T)
pibar = np.real(vl[:, np.argmin(np.abs(w - 1))])
pibar /= pibar.sum()
check_array("stationary distribution satisfies pibar A = pibar", pibar @ A_true, pibar, tol=1e-12)
long = handler_bin_sequence(20000, seed=11)
print("mean dwell (touchdowns):", dict(zip(HANDLER_STATES, dwell.round(1))))
print("stationary share:", dict(zip(HANDLER_STATES, pibar.round(3))), " simulated share:", long.state.value_counts(normalize=True).sort_index().round(3).to_list())
runs = np.diff(np.flatnonzero(np.diff(np.r_[-1, long.state.to_numpy(), -1]) != 0))
first = long.state.to_numpy()[np.r_[0, np.cumsum(runs)[:-1]]]
print("simulated mean dwell:", [round(runs[first == k].mean(), 1) for k in range(3)])
"""),
md(r"""
### 4.2 Label switching
The likelihood does not change if you renumber the states: permuting the rows/columns of $A$, the rows of $B$ and $\pi$ together gives the same model. So "state 0" of a fitted HMM is not necessarily "good". Name the states **after** fitting, by a physical rule (here: the state with the highest P(pass) is good, the lowest is failing).
### 4.3 Local optima
EM climbs to the nearest hill. Run it from several random starts (random rows from a Dirichlet distribution) and keep the fit with the highest log-likelihood.
"""),
code(r"""
rng = np.random.default_rng(0)
o_long = handler_bin_sequence(3000, seed=1)["bin"].to_numpy()
fits = []
for r in range(8):
    Ar, Br, pr = rng.dirichlet(np.ones(3), 3), rng.dirichlet(np.ones(3), 3), rng.dirichlet(np.ones(3))
    Af, Bf, pf, h = baum_welch(o_long, Ar, Br, pr, n_iter=150)
    fits.append((h[-1], Af, Bf, pf))
lls = np.array([f[0] for f in fits])
print("final log-likelihood of 8 random starts:", lls.round(2))
best = fits[int(np.argmax(lls))]
order = np.argsort(-best[2][:, 0])                # relabel: highest P(pass) first = good
A_fit, B_fit, pi_fit = best[1][order][:, order], best[2][order], best[3][order]
print("best fit, relabelled. A:\n", A_fit.round(3), "\nB:\n", B_fit.round(3))
print("true A:\n", A_true.round(3), "\ntrue B:\n", B_true.round(3))
"""),
md(r"""
### 4.4 How many hidden states? BIC
A categorical HMM with $K$ states and $M$ symbols has $k = (K-1) + K(K-1) + K(M-1)$ free parameters. $\text{BIC} = -2\log L + k\log T$; pick the $K$ with the lowest BIC (NIST 6.6.2.2 uses AIC the same way for ARIMA orders). BIC penalises more than AIC and suits "how many real states" questions.
"""),
code(r"""
def n_params(K, M):
    return (K - 1) + K * (K - 1) + K * (M - 1)
Xl = o_long[:, None]
rows = []
for K in [1, 2, 3, 4]:
    best_ll = max(CategoricalHMM(n_components=K, n_iter=300, tol=1e-6, random_state=s).fit(Xl).score(Xl) for s in range(4))
    rows.append({"K": K, "logL": best_ll, "n_params": n_params(K, 3), "BIC": -2 * best_ll + n_params(K, 3) * np.log(len(Xl))})
bic = pd.DataFrame(rows)
display(bic.round(2))
print("BIC chooses K =", int(bic.loc[bic.BIC.idxmin(), "K"]))
"""),
md(r"""
With 3000 touchdowns BIC picks 3 states here, but the margin over 2 is small: the intermittent and failing states both emit contact fails, so they are only partly distinguishable from bins alone (with fewer touchdowns BIC often picks 2). That is a real limit of the data, not of the algorithm: if two states emit nearly the same bins, no amount of EM separates them. Add an emission that differs between them (e.g. a contact-resistance reading) or keep $K$ small.
""")]
# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data: what an HMM needs
| Topic | What to do | Why |
|---|---|---|
| Order | sort by touchdown time (or wafer / lot sequence) per site; never shuffle | the whole model is about who follows whom |
| One sequence per site | fit one model on several sequences with hmmlearn's `lengths` argument (concatenate, give the length of each) | the chain must not jump from the end of site 1 to the start of site 2 |
| Encoding | map bins to integers $0..M-1$; merge rare soft bins into a few physically meaningful groups (pass / contact / parametric) | each symbol costs $K$ parameters; rare symbols are estimated badly |
| Continuous signals | use `GaussianHMM` (or `GMMHMM`) on standardised values; log-transform skewed ones | emission densities must fit the data in each state |
| Length | at least tens of visits to every state; rare states need long sequences | $A$ and $B$ are estimated from expected counts |
| Gaps | a missing touchdown (retest, handler jam) breaks the chain: split the sequence, or treat it as a symbol "no data" | otherwise the time step is no longer constant |
| Retests | decide whether a retest of the same unit is a new touchdown (handler view) or overwrites (unit view) | the hidden state is a property of the hardware, so the handler view is usually right |
| Train / monitor | fit $A$, $B$ on historical sequences, then run the **filter** (forward pass) on new touchdowns | a real-time alarm cannot use the future (no $\gamma$, no Viterbi) |
""")]
# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library versions: hmmlearn
### 6.1 `hmmlearn.hmm.CategoricalHMM` (hmmlearn 0.3)
| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `n_components` | number of hidden states $K$ | from physics (good / intermittent / failing = 3), confirmed by BIC (4.4) | too many states split one physical state into look-alikes |
| `n_features` | number of distinct symbols $M$ | set it explicitly (here 3) | otherwise it is inferred from the data and a symbol absent in training breaks prediction |
| `startprob_prior`, `transmat_prior`, `emissionprob_prior` | Dirichlet pseudo-counts added in the M-step (1 = none) | `transmat_prior` slightly above 1 (e.g. 1.5) with short sequences | keeps rare transitions from being estimated as exactly 0 |
| `algorithm` | decoder used by `predict` / `decode`: `"viterbi"` or `"map"` (argmax of $\gamma$) | `"viterbi"` for a consistent path | MAP can produce impossible transitions (2.5) |
| `random_state` | seed for the random initialisation | an int; repeat over several seeds | EM is local (4.3) |
| `n_iter` | maximum EM iterations | 100-500 | small models converge fast; check `monitor_.converged` |
| `tol` | stop when the log-likelihood gain is below this | `1e-4` to `1e-6` | smaller = closer to the optimum, slower |
| `verbose` | print the log-likelihood per iteration | `False` (inspect `monitor_.history` instead) | |
| `params` | which parameters EM updates: letters `s` (start), `t` (transitions), `e` (emissions) | `"ste"`; drop a letter to freeze a known parameter | e.g. fix the emissions measured on a known-good handler |
| `init_params` | which parameters are initialised randomly before fitting | `"ste"` normally; `""` when you set them yourself (Part 3) | otherwise your starting values are overwritten |
| `implementation` | `"log"` or `"scaling"` forward-backward | default `"log"`; both give the same numbers | scaling is what we coded; log is more robust with zero probabilities |
Methods: `fit(X, lengths)`, `score(X)` (forward log-likelihood), `predict_proba(X)` ($\gamma$), `decode(X)` (Viterbi path and log-probability), `sample(n)`, and attributes `monitor_` (history, converged).
### 6.2 `GaussianHMM`
Same parameters plus `covariance_type` (`"diag"` recommended: one variance per feature and state; `"full"` needs much more data), `min_covar` (floor on variances, default 1e-3, keeps a state from collapsing onto one point), `means_prior`, `covars_prior`. Our from-scratch forward pass works for Gaussians by replacing $B_j(o_t)$ with the normal density $\mathcal N(o_t; \mu_j, \sigma_j^2)$:
"""),
code(r"""
def forward_dens(dens, A, pi):
    # same scaled forward pass with a T x K matrix of emission densities instead of B[:, o_t]
    T, K = dens.shape
    alpha, c = np.zeros((T, K)), np.zeros(T)
    a = pi * dens[0]
    c[0] = a.sum()
    alpha[0] = a / c[0]
    for t in range(1, T):
        a = (alpha[t - 1] @ A) * dens[t]
        c[t] = a.sum()
        alpha[t] = a / c[t]
    return alpha, c
ydf = yield_regime_series(300, seed=0)
y = ydf["yield_pct"].to_numpy()
Ay, muy, sdy = ydf.attrs["A"], ydf.attrs["means"], ydf.attrs["sds"]
gh = GaussianHMM(n_components=2, covariance_type="diag", init_params="")
gh.startprob_, gh.transmat_ = np.array([0.5, 0.5]), Ay
gh.means_, gh.covars_ = muy[:, None], (sdy ** 2)[:, None]
dens = stats.norm.pdf(y[:, None], muy[None, :], sdy[None, :])
al_y, c_y = forward_dens(dens, Ay, np.array([0.5, 0.5]))
check("Gaussian forward log-likelihood = hmmlearn GaussianHMM score()", np.log(c_y).sum(), gh.score(y[:, None]), tol=1e-8)
""")]
# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes, each with a check you can run
| Failure | Symptom | Check |
|---|---|---|
| Label switching | "state 0" means good in one fit and failing in the next | relabel by a physical rule after every fit (4.2) |
| Local optimum | different seeds give different $A$, $B$ and log-likelihoods | several random starts; keep the best (4.3) |
| Wrong $K$ | states that emit nearly the same symbols, or one state that mixes two behaviours | BIC (4.4); compare the rows of $B$ |
| Indistinguishable states | posteriors hover around 0.5 between two states | look at the rows of $B$: if they are close, the data cannot tell them apart (7.1) |
| Non-geometric dwell | real stretches much more regular (e.g. a maintenance every 500 touchdowns) than geometric | histogram of decoded run lengths vs $A_{ii}^{d-1}(1-A_{ii})$; use a semi-Markov model or add time features |
| Sequences glued together | spurious transitions at the boundaries | pass `lengths` (Part 5) |
| Using smoothed probabilities online | the alarm looks early on historical data but is late live | alarm on the filtered $\hat\alpha_t$ only (Part 8) |
### 7.1 When the states look alike, decoding fails
"""),
code(r"""
for cf in [0.40, 0.15, 0.05]:
    d_ = handler_bin_sequence(1500, contact_fail_intermittent=cf, seed=5)
    p_, _ = viterbi(d_["bin"].to_numpy(), d_.attrs["A"], d_.attrs["B"], d_.attrs["pi"])
    inter = d_.state.to_numpy() == 1
    print(f"P(contact fail | intermittent) = {cf:.2f}: Viterbi finds {np.mean(p_[inter] == 1):.0%} of intermittent touchdowns, overall accuracy {np.mean(p_ == d_.state):.3f}")
"""),
md(r"""
Already at a contact-fail rate of 0.15 (vs 0.02 when good) the decoder finds only about one intermittent touchdown in ten; it labels the rest "good": the model is right that the bins carry no evidence. The fix is better observations, not a better algorithm.
### 7.2 Smoothed vs filtered: the future leaks into $\gamma$
"""),
code(r"""
alpha_f, _ = forward(o, A_true, B_true, pi_true)
t_change = int(np.flatnonzero(np.diff(df1.state.to_numpy()) != 0)[0] + 1)
print(f"first state change at touchdown {t_change} ({HANDLER_STATES[df1.state[t_change - 1]]} -> {HANDLER_STATES[df1.state[t_change]]})")
print("touchdown, P(state at change) smoothed gamma, filtered alpha_hat:")
for t in range(t_change - 2, t_change + 4):
    k = df1.state[t_change]
    print(t, round(gamma[t, k], 3), round(alpha_f[t, k], 3))
""")]
# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to test data
### 8.1 Handler-state alarm vs a run rule, judged on a sequence the model never saw
**Set-up.** Fit the HMM by Baum-Welch on a 3000-touchdown training sequence (`seed=1`, Part 4.3, relabelled). Monitor a **new** 3000-touchdown sequence (`seed=2`) in real time with the **filtered** probability $P(\text{not good} \mid o_{1:t}) = \hat\alpha_t(1) + \hat\alpha_t(2)$; alarm when it exceeds 0.5. Compare with a classic run rule: alarm when at least 3 of the last 10 touchdowns are fails.
**Scores.** Per touchdown: false-alarm rate (alarm while truly good) and sensitivity (alarm while truly not good). Per episode (a stretch of not-good touchdowns entered from good): detected or missed, and the delay in touchdowns until the first alarm.
"""),
code(r"""
test = handler_bin_sequence(3000, seed=2)
o_t, s_t = test["bin"].to_numpy(), test["state"].to_numpy()
alpha_t, _ = forward(o_t, A_fit, B_fit, pi_fit)
p_bad = alpha_t[:, 1] + alpha_t[:, 2]
alarm_hmm = p_bad > 0.5
fails = (o_t > 0).astype(int)
cs = np.cumsum(np.r_[0, fails])
win = cs[1:] - cs[np.maximum(np.arange(1, len(o_t) + 1) - 10, 0)]
alarm_run = win >= 3
def score_alarm(alarm, s):
    bad = s > 0
    starts = np.flatnonzero(bad & ~np.r_[False, bad[:-1]])
    delays, missed = [], 0
    for st0 in starts:
        end = st0
        while end < len(s) and bad[end]:
            end += 1
        hit = np.flatnonzero(alarm[st0:end])
        if hit.size:
            delays.append(hit[0])
        else:
            missed += 1
    return {"false-alarm rate (good touchdowns)": alarm[~bad].mean(), "sensitivity (bad touchdowns)": alarm[bad].mean(),
            "episodes": len(starts), "missed episodes": missed, "median delay (touchdowns)": float(np.median(delays)) if delays else np.nan}
res = pd.DataFrame({"HMM filter P(not good) > 0.5": score_alarm(alarm_hmm, s_t), "run rule >= 3 fails in 10": score_alarm(alarm_run, s_t)})
display(res.round(3))
fig, axes = plt.subplots(3, 1, figsize=(13, 6), sharex=True)
sl = slice(0, 600)
axes[0].step(test.touchdown[sl], s_t[sl], where="mid")
axes[0].set(yticks=[0, 1, 2], yticklabels=HANDLER_STATES, title="true hidden state (held-out sequence)")
axes[1].plot(test.touchdown[sl], p_bad[sl], color="C3")
axes[1].axhline(0.5, ls="--", color="k")
axes[1].set(ylabel="P(not good | past)", title="HMM filtered probability")
axes[2].plot(test.touchdown[sl], win[sl], color="C1")
axes[2].axhline(3, ls="--", color="k")
axes[2].set(ylabel="fails in last 10", xlabel="touchdown", title="run rule")
plt.tight_layout()
plt.show()
"""),
md(r"""
**Reading the result.** Both alarms see the same bins; the HMM weighs each bin by how likely it is in each state and remembers how persistent the states are, so on this held-out sequence it reaches about the same sensitivity and the same number of detected episodes as the fixed count window, at roughly a third of the false-alarm rate and a shorter median delay. Moving the 0.5 threshold trades delay against false alarms, exactly like a control-chart limit; tune it on historical sequences, never on the one you report.
### 8.2 Regime changes in a daily yield series (Gaussian HMM)
300 days of FT yield; a hidden 2-state regime (normal about 92 %, degraded about 85 %). Fit `GaussianHMM` from several seeds, keep the best, relabel by the mean (higher mean = normal), and compare the decoded regimes with the truth.
"""),
code(r"""
Y = y[:, None]
cands = [GaussianHMM(n_components=2, covariance_type="diag", n_iter=200, tol=1e-6, random_state=s).fit(Y) for s in range(5)]
gbest = max(cands, key=lambda m: m.score(Y))
lab = np.argsort(-gbest.means_[:, 0])
reg_hat = np.argsort(lab)[gbest.predict(Y)]
print("fitted means:", gbest.means_[lab, 0].round(2), " sds:", np.sqrt(gbest.covars_[lab, 0, 0]).round(2), " true:", muy, sdy)
print("fitted transition matrix:\n", gbest.transmat_[lab][:, lab].round(3))
acc_y = np.mean(reg_hat == ydf.regime)
print(f"decoded regime accuracy: {acc_y:.3f}")
fig, ax = new_figure("Daily FT yield with the decoded regime", "day", "yield (%)", figsize=(13, 4))
ax.plot(ydf.day, y, color="grey", lw=0.8)
ax.scatter(ydf.day, y, c=np.where(reg_hat == 1, "C3", "C0"), s=10)
ax.plot(ydf.day, gbest.means_[lab, 0][reg_hat], color="k", lw=1.5, label="mean of decoded regime")
ax.legend()
plt.show()
check("Gaussian HMM recovers most regime days", bool(acc_y > 0.85), True)
"""),
md(r"""
**What this result does and does not support.** It supports: "on synthetic sequences generated by a 3-state handler HMM, a model fitted on one sequence and run as a real-time filter on another flags bad stretches with the false-alarm rate and delay in the table". It does **not** support: these numbers for a real handler (real dwell times are not geometric and states are not crisp); the state names (they come from our relabelling rule); using $\gamma$ or Viterbi for live alarms (they use the future); or a $K$ chosen without checking BIC and the physics.
### Summary
- HMM = Markov chain of hidden states ($A$, $\pi$) + an emission distribution per state ($B$ or Gaussians).
- Forward: $\alpha_t(j) = [\sum_i\alpha_{t-1}(i)A_{ij}]B_j(o_t)$, scaled; $\log P(o) = \sum_t\log c_t$; $\hat\alpha_t$ is the filtered state probability.
- Backward gives $\gamma$ (smoothed) and $\xi$; Viterbi replaces sum by max (in logs) for the best path.
- Baum-Welch = EM: expected transition and emission counts, normalised; monotone, local, label-switching.
- Choose $K$ with BIC and physics; alarm online with the filter, not with smoothed probabilities.
Now open `assignment.ipynb`.
""")]
# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = r"""
import numpy as np
import pandas as pd
from hmmlearn.hmm import CategoricalHMM
from dslearn.data import handler_bin_sequence
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m30_hmm")
df = handler_bin_sequence(800, seed=3)
o = df["bin"].to_numpy()                 # observed bins: 0 pass, 1 contact fail, 2 parametric fail
s_true = df["state"].to_numpy()          # hidden state (known here only because the data is synthetic)
A, B, pi = df.attrs["A"], df.attrs["B"], df.attrs["pi"]
def _ref(A_, B_, pi_):
    m = CategoricalHMM(n_components=3, init_params="")
    m.startprob_, m.transmat_, m.emissionprob_ = pi_.copy(), A_.copy(), B_.copy()
    m.n_features = 3
    return m
print(len(o), "touchdowns; bin counts", np.bincount(o))
"""
TASKS = [
    (r"""**Task 1 (supervised MLE of A).** Pretend the states are known. Store `A_count` = the 3 x 3 matrix of transition counts from `s_true` (`A_count[i, j]` = number of $t$ with $s_t = i$, $s_{t+1} = j$) and `A_mle` = its rows normalised to sum 1.""",
     "A_count = None  # YOUR CODE HERE\nA_mle = None",
     "A_count = np.zeros((3, 3))\nnp.add.at(A_count, (s_true[:-1], s_true[1:]), 1)\nA_mle = A_count / A_count.sum(1, keepdims=True)",
     r"""_C = np.zeros((3, 3))
for _a, _b in zip(s_true[:-1], s_true[1:]):
    _C[_a, _b] += 1
check_array("T1 A_count", A_count, _C)
check_array("T1 A_mle", A_mle, _C / _C.sum(1, keepdims=True), tol=1e-12)"""),
    (r"""**Task 2 (scaled forward pass).** Write `forward(o, A, B, pi)` returning `(alpha_hat, c)`: the $T\times K$ filtered probabilities and the $T$ scale factors (Part 2.3). Store `loglik` = $\sum_t \log c_t$ with the true parameters.""",
     "def forward(o, A, B, pi):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nloglik = None",
     "def forward(o, A, B, pi):\n    T, K = len(o), len(pi)\n    al, c = np.zeros((T, K)), np.zeros(T)\n    a = pi * B[:, o[0]]\n    c[0] = a.sum()\n    al[0] = a / c[0]\n    for t in range(1, T):\n        a = (al[t - 1] @ A) * B[:, o[t]]\n        c[t] = a.sum()\n        al[t] = a / c[t]\n    return al, c\n\n\nloglik = float(np.log(forward(o, A, B, pi)[1]).sum())",
     r"""check("T2 loglik = hmmlearn score", loglik, _ref(A, B, pi).score(o[:, None]), tol=1e-8)
check_array("T2 alpha_hat rows sum to 1", forward(o, A, B, pi)[0].sum(1), np.ones(len(o)), tol=1e-10)"""),
    (r"""**Task 3 (backward pass and gamma).** Write `backward(o, A, B, c)` returning the scaled $\hat\beta$ (Part 2.4) and store `gamma = alpha_hat * beta_hat` (shape $T\times 3$).""",
     "def backward(o, A, B, c):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\ngamma = None",
     "def backward(o, A, B, c):\n    T = len(o)\n    be = np.ones((T, A.shape[0]))\n    for t in range(T - 2, -1, -1):\n        be[t] = A @ (B[:, o[t + 1]] * be[t + 1]) / c[t + 1]\n    return be\n\n\n_al, _c = forward(o, A, B, pi)\ngamma = _al * backward(o, A, B, _c)",
     r"""check_array("T3 gamma = hmmlearn predict_proba", gamma, _ref(A, B, pi).predict_proba(o[:, None]), tol=1e-8)"""),
    (r"""**Task 4 (Viterbi).** Write `viterbi(o, A, B, pi)` returning `(path, logprob)` in log space (Part 2.5). Store `vpath, vlogp = viterbi(o, A, B, pi)`.""",
     "def viterbi(o, A, B, pi):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nvpath, vlogp = None, None",
     "def viterbi(o, A, B, pi):\n    T, K = len(o), len(pi)\n    lA, lB = np.log(A), np.log(B)\n    d = np.log(pi) + lB[:, o[0]]\n    psi = np.zeros((T, K), dtype=int)\n    for t in range(1, T):\n        cand = d[:, None] + lA\n        psi[t] = cand.argmax(0)\n        d = cand.max(0) + lB[:, o[t]]\n    path = np.zeros(T, dtype=int)\n    path[-1] = d.argmax()\n    for t in range(T - 1, 0, -1):\n        path[t - 1] = psi[t, path[t]]\n    return path, float(d.max())\n\n\nvpath, vlogp = viterbi(o, A, B, pi)",
     r"""_lp, _p = _ref(A, B, pi).decode(o[:, None], algorithm="viterbi")
check_array("T4 Viterbi path = hmmlearn decode", vpath, _p)
check("T4 Viterbi logprob = hmmlearn decode", vlogp, _lp, tol=1e-8)"""),
    (r"""**Task 5 (decoding accuracy).** Store `acc_viterbi` = share of touchdowns where `vpath == s_true`, and `acc_map` = the same for `gamma.argmax(1)`.""",
     "acc_viterbi = None  # YOUR CODE HERE\nacc_map = None",
     "acc_viterbi = float(np.mean(vpath == s_true))\nacc_map = float(np.mean(gamma.argmax(1) == s_true))",
     r"""_m = _ref(A, B, pi)
check("T5 acc_viterbi", acc_viterbi, float(np.mean(_m.decode(o[:, None])[1] == s_true)), tol=1e-12)
check("T5 acc_map", acc_map, float(np.mean(_m.predict_proba(o[:, None]).argmax(1) == s_true)), tol=1e-12)"""),
    (r"""**Task 6 (dwell times and stationary distribution).** Store `dwell` = the mean dwell time $1/(1 - A_{ii})$ of each state, and `pibar` = the stationary distribution of `A` (left eigenvector for eigenvalue 1, summing to 1).""",
     "dwell = None  # YOUR CODE HERE\npibar = None",
     "dwell = 1 / (1 - np.diag(A))\n_w, _v = np.linalg.eig(A.T)\npibar = np.real(_v[:, np.argmin(np.abs(_w - 1))])\npibar = pibar / pibar.sum()",
     r"""check_array("T6 dwell", dwell, 1 / (1 - np.diag(A)), tol=1e-12)
check_array("T6 pibar = pibar A", pibar @ A, pibar, tol=1e-10)
check("T6 pibar sums to 1", float(pibar.sum()), 1.0, tol=1e-12)
check_array("T6 pibar = limit of A^n", pibar, np.linalg.matrix_power(A, 2000)[0], tol=1e-8)"""),
    (r"""**Task 7 (one Baum-Welch step).** Starting from `A0`, `B0`, `pi0` given below, compute ONE EM update (Part 2.6) and store `A1`, `B1`, `pi1`. You need $\xi_t(i,j) = \hat\alpha_t(i)A_{ij}B_j(o_{t+1})\hat\beta_{t+1}(j)/c_{t+1}$.""",
     "A0 = np.full((3, 3), 0.1) + np.eye(3) * 0.7\nB0 = np.array([[0.8, 0.1, 0.1], [0.5, 0.3, 0.2], [0.3, 0.3, 0.4]])\npi0 = np.array([0.6, 0.3, 0.1])\nA1 = None  # YOUR CODE HERE\nB1 = None\npi1 = None",
     "A0 = np.full((3, 3), 0.1) + np.eye(3) * 0.7\nB0 = np.array([[0.8, 0.1, 0.1], [0.5, 0.3, 0.2], [0.3, 0.3, 0.4]])\npi0 = np.array([0.6, 0.3, 0.1])\n_al, _c = forward(o, A0, B0, pi0)\n_be = backward(o, A0, B0, _c)\n_g = _al * _be\n_xi = _al[:-1, :, None] * A0[None] * (B0[:, o[1:]].T * _be[1:])[:, None, :] / _c[1:, None, None]\npi1 = _g[0]\nA1 = _xi.sum(0) / _g[:-1].sum(0)[:, None]\nB1 = np.stack([_g[o == m].sum(0) for m in range(3)], axis=1) / _g.sum(0)[:, None]",
     r"""_h = _ref(A0, B0, pi0)
_h.n_iter, _h.tol, _h.params = 1, -np.inf, "ste"
_h.fit(o[:, None])
check_array("T7 A1 = hmmlearn 1 EM iteration", A1, _h.transmat_, tol=1e-8)
check_array("T7 B1", B1, _h.emissionprob_, tol=1e-8)
check_array("T7 pi1", pi1, _h.startprob_, tol=1e-8)
check("T7 the EM step increased the likelihood", bool(np.log(forward(o, A1, B1, pi1)[1]).sum() > np.log(forward(o, A0, B0, pi0)[1]).sum()), True)"""),
    (r"""**Task 8 (real-time alarm).** With the true parameters, store `p_bad` = the **filtered** probability $\hat\alpha_t(1) + \hat\alpha_t(2)$ of not being good, `alarm = p_bad > 0.5`, `false_alarm_rate` = share of truly good touchdowns (`s_true == 0`) with an alarm, and `sensitivity` = share of truly not-good touchdowns with an alarm.""",
     "p_bad = None  # YOUR CODE HERE\nalarm = None\nfalse_alarm_rate = None\nsensitivity = None",
     "_al, _ = forward(o, A, B, pi)\np_bad = _al[:, 1] + _al[:, 2]\nalarm = p_bad > 0.5\nfalse_alarm_rate = float(alarm[s_true == 0].mean())\nsensitivity = float(alarm[s_true > 0].mean())",
     r"""_pp = np.zeros((len(o), 3))
for _t in range(len(o)):
    _pp[_t] = _ref(A, B, pi).predict_proba(o[: _t + 1, None])[-1]
check_array("T8 p_bad = last-step posterior of the prefix (filtered)", p_bad[:200], (_pp[:, 1] + _pp[:, 2])[:200], tol=1e-8)
_a = (_pp[:, 1] + _pp[:, 2]) > 0.5
check("T8 false_alarm_rate", false_alarm_rate, float(_a[s_true == 0].mean()), tol=1e-9)
check("T8 sensitivity", sensitivity, float(_a[s_true > 0].mean()), tol=1e-9)"""),
    (r"""**Task 9 (BIC parameter count).** Write `n_params(K, M)` = number of free parameters of a categorical HMM with $K$ states and $M$ symbols (Part 4.4) and `bic(loglik, K, M, T)` = $-2\log L + k\log T$.""",
     "def n_params(K, M):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\ndef bic(loglik, K, M, T):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def n_params(K, M):\n    return (K - 1) + K * (K - 1) + K * (M - 1)\n\n\ndef bic(loglik, K, M, T):\n    return -2 * loglik + n_params(K, M) * np.log(T)",
     r"""check_function("T9 n_params", n_params, [((1, 3), 2), ((2, 3), 7), ((3, 3), 14), ((3, 5), 20)])
check_function("T9 bic", bic, [((-100.0, 2, 3, 100), 200 + 7 * np.log(100)), ((-387.0, 3, 3, 600), 774 + 14 * np.log(600))], tol=1e-9)"""),
    (r"""**Task 10 (interpretation).** Answer with `True` / `False`:
- `viterbi_is_argmax_gamma`: is the Viterbi path always equal to the per-step argmax of $\gamma$?
- `em_global`: does Baum-Welch always find the global maximum of the likelihood?
- `state0_is_good`: after an unsupervised fit, is state 0 guaranteed to be the "good" state?
- `filter_for_online`: should a real-time handler alarm use the filtered $\hat\alpha_t$ rather than $\gamma_t$?""",
     "viterbi_is_argmax_gamma = None  # YOUR CODE HERE\nem_global = None\nstate0_is_good = None\nfilter_for_online = None",
     "viterbi_is_argmax_gamma = False\nem_global = False\nstate0_is_good = False\nfilter_for_online = True",
     r"""check("T10 viterbi_is_argmax_gamma", viterbi_is_argmax_gamma, False)
check("T10 em_global", em_global, False)
check("T10 state0_is_good", state0_is_good, False)
check("T10 filter_for_online", filter_for_online, True)"""),
]
def build(kind: str):
    head = (f"# m30 Hidden Markov models: {kind}\n\n"
            "Data: `handler_bin_sequence(800, seed=3)`: the bin of 800 consecutive touchdowns on one test site "
            "(0 pass, 1 contact fail, 2 parametric fail) with the hidden handler state (0 good, 1 intermittent, "
            "2 failing) and the true $A$, $B$, $\\pi$. "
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
