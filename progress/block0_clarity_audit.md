# Block 0 clarity audit: "concept → ML → electronics" bridge

Reviewer: teaching-content reviewer (read-only on app code). Scope: `app/pages/01_linear_algebra.py` … `06_information_theory.py`.
Learner persona: test/product engineer, not a math/ML expert. Trigger: learner feedback on m01 ("I don't clearly understand what a matrix is in general and in ML terms; the simulation description doesn't tell me what I am doing or how it links to ML").

Reference used (library search, one call):
- NIST/SEMATECH e-Handbook of Statistical Methods › 6.5.4. Elements of Multivariate Analysis › p.1903: "the number of rows (n) is the number of observations, and the number of columns (p) is the number of variables… an n by p matrix… X". This backs the "rows = dies, columns = tests" definition below.
- NIST/SEMATECH e-Handbook › 6.5.3. Elements of Matrix Algebra › p.1895: "A matrix is a rectangular table of numbers… the product a'b is a scalar formed by Σ aᵢbᵢ" (the weighted sum).
- NIST/SEMATECH e-Handbook › 6.5.4.1. Mean Vector and Covariance Matrix › p.1905: covariance matrix built from the data matrix (variances on the diagonal). This backs "a square matrix built from the data".

Severity key: **High** = blocks understanding or is factually/visibly wrong; **Medium** = makes the ML link weak or confusing; **Low** = polish.

Common pattern on all 6 pages (applies everywhere):
- The page structure is: title → "What is this?" (concept + *Analogy* in electronics) → Trace table → "How to use this page" → demos with "In test terms" lines. **There is no section that names the ML roles** (data / features / model / parameters / prediction / loss / training). The Trace table has a `ds_role` column, but it is a dense table, it is mostly forward references (m07, m09, …), and it comes *before* the learner has touched the demo.
- "How to use this page" steps follow the pattern *set X → Y moves → because <math reason>*. None of them ends with *what this means in ML*. That is exactly the learner's complaint.
- The electronics *Analogy* paragraph sits inside "What is this?", **before** any ML picture. The "In test terms" lines use electronics vocabulary (channels, trims, readings) rather than reusing the ML vocabulary (feature, weight, prediction), so the learner gets two separate pictures and no bridge between them.

---

## Page 01: `app/pages/01_linear_algebra.py`

### Findings

| # | Sev | Where | Finding |
|---|-----|-------|---------|
| 1.1 | **High** | L15-17, L19-37 | Your diagnosis holds. The title "a matrix is a transformation" and the first sentence ("Set the four entries of A… the unit circle becomes an ellipse") give only the geometric view. Nowhere on the page is a matrix defined as a **data table** (rows = dies, columns = tests). That is the first meaning an engineer needs, and the one the second half (least squares) actually uses. |
| 1.2 | **High** | whole page | The page never says that **matrix × vector = for each row, a weighted sum of its columns = the prediction of a linear model**. The live equation (L133-135) already shows the "column picture" $A\mathbf{x} = x_1(\text{col}_1) + x_2(\text{col}_2)$, which is the perfect hook, but no text explains it in ML terms. |
| 1.3 | **High** | L19-37, L155-156, L189-193 | Nothing says what the learner is *doing* in the 2×2 demo in ML terms: $\mathbf{x}$ = one die's two (standardised) feature values; $A$ = a layer of weights / a coupling / a covariance; $A\mathbf{x}$ = the transformed features; ellipse = what happens to *every* possible input of size 1; eigen/SVD axes = main directions (PCA, m-later); det/condition = collinearity. These links appear only as fragments: the det=0 warning at L111 mentions "collinear features", takeaways L292 says "collinear features in ML", and the PCA link exists only in the truncated trace cell. |
| 1.4 | **High** | L66 vs L159 | **Text/code mismatch:** step 1 says "the **blue ellipse** sits on the grey circle", but the ellipse is drawn **black** (`color="k"`, L159). Blue is the $A\mathbf{e}_1$ arrow. A beginner hunting for a blue ellipse will be confused. |
| 1.5 | Medium | L32-33 | The electronics analogy ("gain stage with two inputs and two outputs") comes before any ML picture, and its vocabulary (cross-talk, amplified) is not mapped to ML terms (feature mixing, weights). |
| 1.6 | Medium | L199-205, L219, L299-300 | Least-squares half: the design matrix $X$ is built in code (L219: columns $[v, 1]$) but **never shown to the learner**. "Normal equations" and $X^\top$ are used at L201 before being defined (transpose is explained only in the takeaways footnote, L300). The learner cannot see that this $X$ is the same "table with one row per sample" idea, or that $\hat y = X\theta$ is the prediction. |
| 1.7 | Medium | L120-126 | The probe vector is restricted to the unit circle and nothing says why. In ML terms: after standardisation, "size 1" means a typical die about 1σ from the mean, and the circle stands for "all such dies". Without this, the probe feels arbitrary. |
| 1.8 | Medium | L30, L182 | "SVD: the long and short axes of the ellipse" is fine as intuition, but the page never says *why an ML person cares*: the directions where the data or the model stretch most are the PCA components and the directions that drive collinearity. |
| 1.9 | Low | L104 vs L112 | Inconsistent thresholds: the condition-number help text says "above ~1000 = small noise gives big errors", but the warning fires at >100. Pick one (suggest: "above ~100 be careful, above ~1000 bad"). |
| 1.10 | Low | L155 | "In test terms" reuses the crosstalk picture but not the ML words. Add "(these would be two feature columns for one die)". |
| 1.11 | Low | notebook | `lesson.ipynb` puts "## 10. Where this is used in ML" **last**, the same ordering problem. Consider moving a short version to section 0. |

### Draft text: page 01

**(A) New section right after `page_header` (replace L16-17 or insert before them):**

```markdown
### The big picture: what a matrix means in machine learning

A **matrix** is just a **table of numbers** with rows and columns. In machine learning you meet it in two roles.

**Role 1: the data table $X$.** One **row per sample** (one die) and one **column per feature** (one test).
A wafer-sort export with 5,000 dies and 300 parametric tests is a $5000 \times 300$ matrix.
One row on its own is a **vector**: the list of test values of one die.

**Role 2: a matrix (or vector) of weights that the model *learns*.**
A linear model gives each feature a **weight** $\theta_j$. Its prediction for one die is a
**weighted sum** of that die's features. "Matrix × vector" does that weighted sum for **every row at once**:

$$\hat{\mathbf{y}} = X\,\theta \quad\Longleftrightarrow\quad \hat y_i = \theta_1 x_{i1} + \theta_2 x_{i2} + \dots \ \text{ for every die } i$$

**A tiny worked example (do it by hand).** Three dies, two tests (already standardised):

| die | test 1 ($x_1$) | test 2 ($x_2$) |
|-----|----------------|----------------|
| A   | 1.0            | 2.0            |
| B   | 0.5            | −1.0           |
| C   | −1.0           | 0.0            |

$$X = \begin{pmatrix} 1.0 & 2.0 \\ 0.5 & -1.0 \\ -1.0 & 0.0 \end{pmatrix}, \qquad
\theta = \begin{pmatrix} 3 \\ 0.5 \end{pmatrix}\ \text{(the model's weights)}$$

$$X\theta = \begin{pmatrix} 3\cdot 1.0 + 0.5\cdot 2.0 \\ 3\cdot 0.5 + 0.5\cdot(-1.0) \\ 3\cdot(-1.0) + 0.5\cdot 0.0 \end{pmatrix}
= \begin{pmatrix} 4.0 \\ 1.0 \\ -3.0 \end{pmatrix}$$

Each answer is one **prediction**, one number per die (for example a predicted FT current).
Test 1 has weight 3 and test 2 has weight 0.5, so this model "listens" mostly to test 1.
**Training** a model means choosing $\theta$ so that these predictions match the measured answers $y$.
The second half of this page does exactly that (least squares).

**Role 3: a square matrix $A$ that transforms feature vectors.**
Sometimes the matrix maps a feature vector to a *new* feature vector of the same size:
a layer of a neural network, a coupling or crosstalk matrix, or a covariance matrix.
That is what the **2×2 demo** below shows:

- $\mathbf{x}$ (green dashed arrow) = **one die's two feature values**.
- $A$ (the four sliders) = **the model, layer or coupling**: its weights.
- $A\mathbf{x}$ (green solid arrow) = **the transformed output** for that die. Each output is again a
  weighted sum: output 1 $= a\,x_1 + b\,x_2$, output 2 $= c\,x_1 + d\,x_2$.
- The **black ellipse** = what $A$ does to **every possible die of size 1** at once (the grey circle).
- **Eigen/SVD axes** = the directions $A$ stretches most and least. Later this is **PCA** (the main directions of your data).
- **$\det A = 0$ / large condition number** = two columns point the same way. In regression that is
  **collinear features** (e.g. two tests that measure the same thing): the fit becomes unstable.
```

**(B) Replacement "How to use this page" (L63-78):**

```markdown
1. Set $a = 1,\ b = 0,\ c = 0,\ d = 1$ (the identity) → the **black** ellipse sits on the grey circle, $\det A = 1$ →
   because $A$ changes nothing. **→ in ML this means** a layer that passes each feature through unchanged (weight 1 on itself, 0 on the other).
2. Set $a = 2,\ d = 0.5,\ b = c = 0$ → a wide, flat ellipse; the orange eigenvectors lie on the axes with $\lambda = 2$ and $0.5$ →
   because $A$ only stretches $x_1$ and squashes $x_2$. **→ in ML this means** feature 1 gets weight 2 and feature 2 weight 0.5:
   the output listens 4× more to feature 1. This is also what un-scaled features look like (one test in V, one in mV).
3. Set $a = 1,\ b = 2,\ c = 0.5,\ d = 1$ → $\det A = 0$, rank 1, condition number $\infty$, the ellipse collapses to a line →
   because both columns point the same way. **→ in ML this means** two **collinear features**: the model cannot tell their
   effects apart, so a regression would have no unique answer (fixed by dropping one, or by ridge, m08).
4. Set $a = 0,\ b = -1,\ c = 1,\ d = 0$ → a blue info box says there is no real eigenvector → because $A$ is a $90^\circ$ rotation.
   **→ in ML this means** a transformation that mixes features without stretching any of them (no "main direction").
5. Tick **Show SVD axes** → purple arrows mark the ellipse's longest and shortest radius.
   **→ in ML this means** the directions in feature space that the transformation amplifies most and least. On a covariance matrix these are the **PCA** directions.
6. Move the **probe angle** $\theta$ → the green arrow $\mathbf{x}$ (one die) and its output $A\mathbf{x}$ move; the live equation shows
   $A\mathbf{x} = x_1(\text{column 1}) + x_2(\text{column 2})$. **→ in ML this means** you are feeding one die through the layer
   and watching its weighted-sum output.
7. In the calibration part, raise **Noise** $\sigma$ to 20 mV and drop the points to 3 → the fitted gain/offset errors grow.
   **→ in ML this means** a model trained on few, noisy rows learns its weights $\theta$ badly. More training data averages the noise out.
```

**(C) Bridge paragraph to place before the electronics analogy (L32) and again before the "In test terms" line (L155):**

```markdown
**From ML to the bench.** Keep the same words: a *feature vector* $\mathbf{x}$, a *weight matrix* $A$ and an *output* $A\mathbf{x}$.
In a two-channel measurement, $\mathbf{x}$ is the pair of true input voltages, $A$ is the coupling matrix
(diagonal = each channel's gain, off-diagonal = crosstalk), and $A\mathbf{x}$ is what the tester reads.
"Undoing crosstalk" means applying $A^{-1}$. That only works well if $A$ is well conditioned: a fat ellipse, not a needle.
That is the same failure as collinear features in a regression.
```

**(D) Bridge before the least-squares demo (insert after L199 subheader, before L200):**

```markdown
This is **Role 1 + Role 2** from the top of the page. Each calibration point is **one row** of a data table $X$:
the applied voltage $v_i$ and a constant 1 (the 1 lets the model have an offset).

$$X = \begin{pmatrix} v_1 & 1 \\ v_2 & 1 \\ \vdots & \vdots \\ v_n & 1 \end{pmatrix},\qquad
\theta = \begin{pmatrix} \hat g \\ \hat o \end{pmatrix},\qquad \hat y = X\theta \ \ (\text{row } i:\ \hat g\,v_i + \hat o)$$

The **features** are $v$ and 1, the **weights** are gain and offset, the **prediction** is the expected reading, and the
**loss** is the sum of squared errors. **Training** = solving the normal equations $X^\top X\,\theta = X^\top y$
($X^\top$ = $X$ with rows and columns swapped). Linear regression in m07 is the same thing with more columns.
```

---

## Page 02: `app/pages/02_calculus_gradients.py`

### Findings

| # | Sev | Where | Finding |
|---|-----|-------|---------|
| 2.1 | **High** | L20-23, L78-167 vs L169+ | Part 1 differentiates $f(x)$ with respect to an **input** $x$ ("trim code or temperature", L142). Part 2 differentiates the loss with respect to **weights** $w$. The page never says that **in ML training we differentiate the loss with respect to the weights, not the data**. A beginner carries "x = input" into part 2 and gets lost. |
| 2.2 | **High** | L170-175, L195-200 | The part-2 loss $a w_1^2 + b w_1 w_2 + c w_2^2$ is an abstract bowl with no data behind it. The link "each point of this map = run the model with these two weights on all training dies and score the error" is only in the "In test terms" line (L268-269), which comes *after* the Hessian jargon. |
| 2.3 | Medium | L172-175 | **Hessian**, eigenvalues and $\eta < 2/\lambda_{max}$ are introduced in one sentence before the learner has seen the path. The ML meaning (curvature ≈ how differently scaled the features are, so it is why we standardise) is in an info box only (L237-238). |
| 2.4 | Medium | L59-75 | "How to use" steps have no ML consequence. E.g. step 3 (round-off) → in ML this is why gradient checking uses $h\approx10^{-5}$ with central differences; step 4 (narrow valley) → unscaled features. |
| 2.5 | Medium | L30-32 | The analogy (circuit sensitivity, trimming two pots) comes before the learner has seen the ML version, and it is not mapped back ("pot position = weight, error = loss"). |
| 2.6 | Low | L64 vs L152 | Step 2 says "the chord disappears into the tangent" at $k=-4$. In fact the chord is **not drawn** for $h \le 10^{-3}$ (L152), so it disappears because it is hidden. Reword: "the chord is now too close to draw (it is hidden below $h = 10^{-3}$)". |
| 2.7 | Low | L97, L113-115, L163 | Three slightly different "round-off starts" thresholds ($k\approx-8$, $<-9$, "below about $10^{-9}$"). Harmonise. |
| 2.8 | Low | L162-167 | Two "how to read" captions for chart 1 (`_notes1` and `st.caption`). Merge them. |

### Draft text: page 02

**(A) Big picture (insert after `page_header`):**

```markdown
### The big picture: what derivatives mean in machine learning

A model has **weights** (knobs), for example the two coefficients $w_1, w_2$ on two WS tests.
For any choice of weights we can run the model on all training dies and get one **loss** number (how wrong it is overall).
**Training** = turning the knobs until the loss is as small as possible.

The **derivative** answers: *if I nudge one weight a little, how much does the loss change?*
The **gradient** $\nabla L$ is the list of those answers, one per weight. It points uphill.
**Gradient descent** takes a small step the other way, $\mathbf{w} \leftarrow \mathbf{w} - \eta\,\nabla L$, and repeats.

- Part 1 of this page: what a derivative *is* (a slope), and how a computer estimates it.
  Here $x$ is any knob. In ML the knob is a **weight**, and $f$ is the **loss**.
- Part 2: two weights, a loss "landscape", and the descent path that training software follows.
```

**(B) Rewritten "How to use this page":**

```markdown
1. Pick $f(x) = x^2$, $x_0 = 1$, $k = 0$ ($h = 1$) → the chord is much steeper than the tangent → a big step averages the slope over a wide range.
   **→ in ML this means** a crude slope estimate gives the optimiser a wrong direction or size.
2. Lower $k$ to $-4$ → the chord is now too close to the tangent to draw; the forward error falls to $\sim10^{-4}$, the central error to almost 0.
   **→ in ML this means** this is how a **gradient check** verifies a model's gradient code: compare it with a central difference.
3. Lower $k$ to $-12$ → both errors get *worse* (computer round-off).
   **→ in ML this means** gradient checks use a moderate $h$ (about $10^{-5}$), never the smallest possible.
4. In part 2, set $a = 1$, $c = 5$ → narrow valley, the path zig-zags.
   **→ in ML this means** one weight's feature is on a much bigger scale than the other (V next to nA). **Standardise features** to make the bowl round.
5. Raise **Learning rate** $\eta$ just above the *Stable if* value → the path flies off.
   **→ in ML this means** the training loss explodes (NaN): the learning rate is too high.
6. Set $b = 3$ with $a = c = 1$ → saddle warning.
   **→ in ML this means** the loss has no bottom in some direction. Real models avoid this with a well-posed loss or regularisation (m08).
```

**(C) Bridge before the electronics analogy:**

```markdown
**From ML to the bench.** Same words, different hardware: the *weights* are two trim pots, the *loss* is the measured
output error, and the *gradient* is "how much the error moves per click of each pot". An engineer who turns both pots a
little in the direction that lowers the error most is doing gradient descent by hand. Too big a turn (learning rate) and the
output overshoots and rings.
```

---

## Page 03: `app/pages/03_probability.py`

### Findings

| # | Sev | Where | Finding |
|---|-----|-------|---------|
| 3.1 | **High** | L18-34 | "What is this?" does not mention ML at all. The three tools map directly to ML ideas that are never named: CLT → uncertainty of a validation metric / averaging; Bayes → **classification metrics** (sensitivity = **recall**, $P(D\mid F)$ = **precision**, overkill = $1-$precision = false-discovery share, specificity), **class imbalance**; Bernoulli/binomial → the **label** distribution of a pass/fail target. |
| 3.2 | **High** | L191-262 | The Bayes tab is a classifier-evaluation demo (a screen = a classifier; FAIL = predicted positive). That is the most important ML lesson of the page (imbalanced data: accuracy and even specificity mislead), but the words "classifier", "precision", "recall", "false positive", "confusion matrix" never appear. The natural-frequency sentence (L221-225) is a confusion matrix in prose; label it as one. |
| 3.3 | Medium | L113-189 | CLT tab: no ML purpose given. Add: "your model's accuracy measured on $n$ dies is itself an average, so it has spread $\sigma/\sqrt{n}$. A small test set gives a noisy score." |
| 3.4 | Medium | L93-108 | "How to use" steps have no ML consequence. |
| 3.5 | Low | L32-33 | Analogy: "averaging is like an RC low-pass… and the noise ends up Gaussian". The Gaussian part is a CLT claim, not an RC property; it reads as if the filter makes noise Gaussian. Reword to "…and, by the CLT, the average of many samples is close to Gaussian". |
| 3.6 | Low | L199 vs L203, L227 | Notation: the specificity slider label uses $P(\bar F\mid D^c)$, while the text uses $F^c$ / "PASS". Use one symbol. |

### Draft text: page 03

**(A) Big picture:**

```markdown
### The big picture: what probability means in machine learning

In ML the **target** you predict for a die is often pass/fail: a random **label** $y \in \{0, 1\}$.
A classifier does not output "pass" or "fail" directly. It outputs a **probability** $\hat p$ that the die fails.
Probability is the language for all of this:

- **Bernoulli / binomial**: the distribution of the label itself (each die fails with probability $p$). Logistic regression (m09) is "a Bernoulli model whose $p$ depends on the features".
- **Bayes rule**: how to judge a **classifier** honestly. A test screen *is* a classifier: FAIL = "predicted bad".
  Sensitivity = **recall** (share of bad dies caught), $P(D\mid F)$ = **precision** (share of FAILs that are really bad),
  overkill = $1 -$ precision. When bad dies are rare (**class imbalance**), a classifier can look great on accuracy and still throw away mostly good dies.
- **CLT**: any score you compute on $n$ dies (accuracy, mean error) is an average, so it wobbles by about $\sigma/\sqrt{n}$. A score on a small test set is noisy.
```

**(B) Rewritten "How to use this page":**

```markdown
1. **CLT tab:** exponential(1), $n = 1$ → a skewed ramp; raise $n$ to 30 → it matches the normal curve.
   **→ in ML this means** a model score averaged over enough dies behaves like a bell curve, so you can put error bars on it.
2. Compare *sd of the means* with $\sigma/\sqrt{n}$ at $n = 4$ and $n = 100$ → both shrink 5×.
   **→ in ML this means** to halve the uncertainty of a validation score you need 4× more test dies.
3. **Bayes tab:** defect rate 0.1 %, specificity 99 % → overkill above 90 %.
   **→ in ML this means** with rare fails, a classifier with a 1 % false-positive rate has **precision below 10 %**: most dies it flags are good.
4. Raise specificity to 99.99 % → overkill collapses; lower sensitivity to 80 % → escape ppm rises.
   **→ in ML this means** moving the classifier's **decision threshold** trades precision against recall. You cannot get both for free.
5. **Yield tab:** raise $D$ or $A$ → Poisson yield falls; set $p = 1.0$ → no spread.
   **→ in ML this means** the base fail rate of your labels changes with die size and process, so a model trained on one product's fail rate must be re-checked on another.
```

**(C) Bridge before the electronics analogy:**

```markdown
**From ML to the bench.** A WS screen limit is a classifier with a threshold; FT (or FA) is the ground-truth label.
"Escapes" are its **false negatives**, "overkill" is the share of **false positives** inside the FAIL bin.
The same Bayes arithmetic decides whether an ML fail-predictor is worth deploying.
```

---

## Page 04: `app/pages/04_statistics_estimation.py`

### Findings

| # | Sev | Where | Finding |
|---|-----|-------|---------|
| 4.1 | **High** | L24-33 | Jargon before definition: "standard errors" (L28), $\alpha$ (L31), "p-value" (**never defined anywhere on the page**, yet the whole multiple-testing tab sorts p-values), "FDR" (L360 label, trace). A beginner cannot follow tab 4. |
| 4.2 | **High** | L117-197 | Good: L26 states "training most ML models is exactly this: their loss is a negative log-likelihood". But the demo fits a model with **no features** ($\mu,\sigma$ of one test), and the page never says so. Add: "here the model is just a bell curve. In regression the same hill-climb is done over the weights $\theta$, and $\mu$ becomes $X\theta$ (m01)". Also say that "climbing the hill" = "minimising the loss" (sign flip). |
| 4.3 | Medium | L199-267, L269-338 | CI and bootstrap tabs: the ML use (error bars on validation scores across lots; bootstrap = the resampling inside bagging/random forests) is in the trace only. |
| 4.4 | Medium | L340-420 | Multiple testing: the ML meaning (screening hundreds of candidate features, or trying many models/thresholds and keeping the best = **data snooping / overfitting the validation set**) is missing from the main text. |
| 4.5 | Medium | L96-112 | "How to use" steps have no ML consequence. |
| 4.6 | Low | L34-35 | The analogy (trim pot / guard-band) is fine but comes before the ML framing. |

### Draft text: page 04

**(A) Big picture:**

```markdown
### The big picture: what estimation means in machine learning

A model has unknown **parameters** (weights). **Training = estimating them from data.**
This page shows the four questions you always ask about an estimate:

1. **How do we pick the parameters?** By **maximum likelihood**: choose the values that make the observed data most probable.
   The ML **loss** is the *negative* log-likelihood, so "climb the likelihood hill" = "go down the loss valley" (m05).
   In tab 1 the model is the simplest one: a bell curve with two parameters $(\mu, \sigma)$ and no input features.
   Linear regression is the same idea with $\mu$ replaced by the prediction $X\theta$ (m01).
2. **How sure are we?** A **standard error** (SE) is the typical size of the estimate's error from sample to sample.
   A **confidence interval** is the estimate $\pm$ about 2 SE.
3. **What if there is no formula?** **Bootstrap**: resample your dies and refit. Random forests (m16) use this same trick.
4. **What if we check many things?** A **p-value** is the chance of seeing a difference at least this big if nothing really changed.
   Test 300 features at the level $\alpha = 0.05$ and about 15 look "significant" by luck. That is the same trap as trying many features or models and keeping the best-looking one.
```

**(B) Rewritten "How to use this page":**

```markdown
1. **Likelihood tab:** $n = 3$ → wide hill, star far from the white dot; $n = 500$ → small spot on the dot.
   **→ in ML this means** with few training rows the fitted parameters are unreliable. More data pins them down.
2. **CI tab:** $n = 2$ → t-interval ~95 %, z-interval far less; $n = 100$ → both ~95 %.
   **→ in ML this means** an error bar on a score from very few lots must be wider than the textbook $\pm 1.96$ SE.
3. Choose *exponential (skewed)* with $n = 5$ → even the t-interval undercovers.
   **→ in ML this means** formula-based error bars assume bell-shaped errors. For skewed metrics, bootstrap instead.
4. **Bootstrap tab:** switch to std / 90th percentile → relatively wider CI.
   **→ in ML this means** tail metrics (e.g. worst-case error, escape rate) need much more data to estimate than averages.
5. **Multiple testing tab:** real shifts = 0 → the *none* row still flags about $\alpha m$ tests.
   **→ in ML this means** screening hundreds of candidate features with p-values will always find some "important" ones by chance. Correct for it (BH) or validate on held-out lots.
```

**(C) Bridge before the electronics analogy:**

```markdown
**From ML to the bench.** Fitting a lot's offset mean and sigma, extracting a Weibull lifetime, or trimming a reference
are all *parameter estimation*: the same likelihood, standard-error and interval ideas. The guard-band you put around a
trimmed value is the confidence interval of that estimate.
```

---

## Page 05: `app/pages/05_optimisation.py`

### Findings

| # | Sev | Where | Finding |
|---|-----|-------|---------|
| 5.1 | **High** | L84-87 vs L144, L327-331 | **Text/code mismatch:** step 1 says set $\log_{10}\eta \approx -1.0$ ("$\eta = 0.1$, just below $2/\kappa = 0.1$"). But $\eta = 0.1$ is *exactly* the limit, not below it, and the page's own info box (L329: `ratio_lr >= 1`) then says "Plain GD cannot be stable here". The learner sees a contradiction. Use $-1.05$ ($\eta \approx 0.089$). |
| 5.2 | Medium | L21-29, L101-115 | Training, loss and weights are defined plainly (good). Missing: **where the loss surface comes from**. The surfaces are synthetic formulas, and the page should say "in real ML, each point on this map is computed by running the model with those weights over all training dies". The "In test terms" line (L264-266) helps, but it comes after the live equation. |
| 5.3 | Medium | L84-98 | Step 1 uses $\kappa$ ("condition number") before defining it on the page (only in slider help, L126). Link it to "features on very different scales". |
| 5.4 | Medium | L82-98 | Steps have ML consequences only in step 2 ("why we standardise"). The others need one too (momentum/Adam = default deep-learning optimisers; double well = random restarts / initialisation). |
| 5.5 | Low | L50 vs L168-169, L362 | The momentum formula in the trace ($v \leftarrow \beta v + \nabla L$; $w \leftarrow w - \eta v$) differs in convention from the code and key formula ($v \leftarrow \beta v - \eta\nabla L$; $w \leftarrow w + v$). They are equivalent for constant $\eta$, but say so or unify. |
| 5.6 | Low | L347-353 | "What to try" duplicates "How to use". Merge them, or make one the short version. |

### Draft text: page 05

**(A) Big picture:**

```markdown
### The big picture: what optimisation means in machine learning

**Training a model = optimisation.** The model has **weights** $w$. For each choice of $w$, run the model on all
training dies, compare its predictions with the true labels, and average the errors: that number is the **loss** $L(w)$.
The **optimiser** is the algorithm that changes $w$ step by step to make $L$ small.

On this page the model has only two weights, so the loss can be drawn as a map (left chart). Each dot on the
orange path is **one training step**, and the right chart is the **training curve** (loss vs step) you see in any ML log.
The three surfaces stand for three typical situations:
- **Bowl**: a simple model (e.g. linear or logistic regression) with features on different scales.
- **Rosenbrock valley**: weights that depend strongly on each other (a curved, narrow valley).
- **Double well**: a model with several possible answers (e.g. neural nets). Where you start decides where you end.
```

**(B) Rewritten "How to use this page":**

```markdown
1. **Bowl, Gradient descent, $\kappa = 20$, $\log_{10}\eta \approx -1.05$** ($\eta \approx 0.09$, just below $2/\kappa = 0.1$) → zig-zag across the narrow direction.
   Raise to $-0.9$ → red "Diverged". **→ in ML this means** the learning rate has a hard ceiling set by the steepest direction. Above it the training loss blows up (NaN).
2. **Same bowl, $\kappa = 1$** → circular contours, straight path. **→ in ML this means** $\kappa$ (the condition number) is large when features have very
   different scales. **Standardising features** makes $\kappa \approx 1$ and training fast.
3. **$\kappa = 20$, Momentum, $\beta = 0.9$, $\log_{10}\eta = -1.5$** → loss falls much faster. **→ in ML this means** momentum is why practical
   optimisers (SGD with momentum, Adam) train much faster than plain gradient descent.
4. **Rosenbrock, GD, $\log_{10}\eta = -2$** → crawls along the valley; **Adam, $\log_{10}\eta \approx -1.3$** → much faster.
   **→ in ML this means** Adam is the default for neural nets because it adapts the step size for each weight.
5. **Double well, start $w_1 = -1.5$, then $+0.5$** → different wells. **→ in ML this means** the result depends on the
   starting weights (initialisation). Try several starts and compare losses on held-out lots.
6. **Inspect step $k$** → one update written out. **→ in ML this means** this is exactly one iteration of a training loop: compute the gradient, then update the weights.
```

**(C) Bridge before the electronics analogy:**

```markdown
**From ML to the bench.** An ATE trim loop is an optimiser: the *weight* is the trim code, the *loss* is the measured
error, and the *learning rate* is the loop gain (how far you move the code per measured error). Too low gain = slow
convergence (many test-time steps); too high = the code oscillates or runs away. That is the same picture as the left chart.
```

---

## Page 06: `app/pages/06_information_theory.py`

### Findings

| # | Sev | Where | Finding |
|---|-----|-------|---------|
| 6.1 | **High** | L205-207, L230-292 | Section 2 compares a "true" bin mix $p$ with a "model" mix $q$, but never says how this becomes a **training loss on data**. The key bridge is missing: *for a dataset, cross-entropy = the average over dies of $-\log(\text{probability the model gave to what really happened})$*. Without it, learners cannot connect the bar chart to "log loss" in sklearn. |
| 6.2 | **High** | L294-362 | Section 3 uses **logit $z$** and **sigmoid** $\sigma(z)$ (L320 chart title, L314-319) before defining them. They are defined only in the key-takeaways footnote (L381, L387). The "push on the logit" chart is therefore opaque. |
| 6.3 | Medium | L19-27 | The plain definitions (surprise, entropy) are good, and "classifiers are trained by minimising cross-entropy" is stated (L24). Missing: what plays **data / model / prediction / loss** in each section (section 1: the label's base rate = the baseline a model must beat; section 2: $q$ = the model's predicted class probabilities; section 3: one die's prediction and its loss). |
| 6.4 | Medium | L104-115 | "How to use" steps have no ML consequences except step 5. |
| 6.5 | Low | L301, L310 vs L21-23 | Units switch from bits (sections 1-2) to **nats** (section 3) without notice in the main text; only the footnote (L385) explains. Add one sentence at the top of section 3. |
| 6.6 | Low | L277-278 | "Perplexity" is introduced as a metric with no ML context. Add: "used to score language models". |

### Draft text: page 06

**(A) Big picture:**

```markdown
### The big picture: what information theory means in machine learning

A classifier looks at one die's features and outputs **probabilities** for each class (e.g. pass 0.97, fail 0.03).
We need a **loss** that says how good those probabilities were once we see what really happened.
The standard choice is **cross-entropy** (also called **log loss**):

$$\text{loss} = \frac{1}{N}\sum_{\text{dies}} -\log\big(\text{probability the model gave to the true outcome}\big)$$

- Gave the true outcome 0.97 → loss 0.04 (small). Gave it 0.01 → loss 6.6 bits (huge).
- **Section 1 (entropy)**: the loss you cannot avoid because the outcome is genuinely random. It is the **baseline** any model must beat.
- **Section 2 (cross-entropy and KL)**: $p$ = what really happens, $q$ = what the model predicts. Cross-entropy = entropy + KL, so **training = making KL small** = making the model's probabilities match reality.
- **Section 3**: one die at a time. Why cross-entropy trains a classifier better than squared error.
```

**(B) Rewritten "How to use this page":**

```markdown
1. **Section 1: $P(\text{fail}) = 0.5$** → $H = 1$ bit. Move to $0.01$ → $H \approx 0.08$ bit.
   **→ in ML this means** at a 1 % fail rate the labels carry very little information. A model that always says "pass" is 99 % accurate, so judge models by log loss against this baseline, not by accuracy.
2. **Section 1: $p = 0.01$, read 'Surprise of a fail'** → 6.6 bits vs 0.014 bit for a pass.
   **→ in ML this means** the rare fails dominate what the model can learn (and its loss when it misses them).
3. **Section 2: set q = p** (9, 0.5, 0.3, 0.2) → both KLs 0, $H(p,q) = H(p)$.
   **→ in ML this means** a perfect model reaches the entropy floor. Its loss cannot go lower.
4. **Section 2: 'q: short' = 0 while 'p: short' > 0** → $\mathrm{KL}(p\,\|\,q) = \infty$.
   **→ in ML this means** a model that predicts probability exactly 0 for something that happens gets infinite log loss. That is why predictions are clipped away from 0 and 1.
5. **Section 3: $y = 1$, slide $\hat p$ from 0.5 to 0.001** → the CE gradient heads to $-1$, the SE gradient to 0.
   **→ in ML this means** with cross-entropy, a confidently wrong classifier still gets a strong correction during training. With squared error it barely learns.
```

**(C) Add at the top of section 3 (before L295):**

```markdown
A classifier first computes a **score** $z$ (the **logit**), e.g. a weighted sum of features as in m01.
The **sigmoid** $\sigma(z) = 1/(1+e^{-z})$ squashes it into a probability $\hat p$ between 0 and 1.
Training adjusts the weights through $z$, so "the push on the logit" (right chart) is how strongly training corrects this die.
This section uses the natural log, so losses are in **nats** (1 nat = 1.44 bits).
```

**(D) Bridge before the electronics analogy:**

```markdown
**From ML to the bench.** Your bin-sort report is a probability distribution over bins. A forecast of the bin mix (from
reference lots) is a *model* $q$. A new lot's actual mix is $p$. KL measures how much extra "surprise" the forecast suffers,
which is the same quantity a classifier minimises in training. That is why it works as an excursion alarm.
```

---

## Prioritised change list (all pages)

| Pri | Page | Change | Effort |
|-----|------|--------|--------|
| P1 | 01 | Insert "Big picture" section with the 3-die × 2-test worked example and the demo mapping (draft A) | 1 h (text + check LaTeX render) |
| P1 | 01 | Fix "blue ellipse" → "black ellipse" (L66) | 2 min |
| P1 | 01 | Replace "How to use" with the ML-ending steps (draft B), and show the design matrix $X$ in the least-squares intro (draft D) | 45 min |
| P1 | 05 | Fix step 1 $\eta$ value ($-1.0$ → $-1.05$) so the text doesn't contradict the info box | 5 min |
| P1 | 04 | Define standard error, p-value, $\alpha$, FDR before use (draft A) | 30 min |
| P1 | 06 | Define logit/sigmoid/nats before section 3; add the dataset log-loss formula (drafts A, C) | 40 min |
| P2 | 02 | Big picture: "derivative w.r.t. weights, not data"; link part 2 loss to data (draft A) | 30 min |
| P2 | 03 | Big picture: screen = classifier; precision/recall/imbalance vocabulary; label the natural-frequency line as a confusion matrix | 40 min |
| P2 | all | Add "→ in ML this means …" to every "How to use" step (drafts B) | 2 h total |
| P2 | all | Move the electronics *Analogy* after the Big-picture section and prefix it with the bridge paragraph (drafts C/D); reword "In test terms" lines to reuse feature / weight / prediction / loss | 1.5 h total |
| P3 | 01 | Harmonise condition-number thresholds (L104 vs L112) | 5 min |
| P3 | 02 | Chord-hidden wording; harmonise round-off thresholds; merge duplicate captions | 15 min |
| P3 | 03 | RC-analogy wording; $\bar F$ vs $F^c$ notation | 10 min |
| P3 | 05 | Unify momentum convention; merge "What to try" with "How to use" | 15 min |
| P3 | 06 | Units note; perplexity context | 10 min |
| P3 | notebooks | Move a short "Where this is used in ML" section to the start of each `lesson.ipynb` (m01 has it as §10) | 1-2 h |

**Total estimate:** about 8-10 hours of content editing plus a render check of every page (LaTeX tables in `st.markdown`; Streamlit renders Markdown tables and `$$…$$` blocks, but check the 3×2 matrix example on a narrow layout).
A reusable pattern would save time: add a helper `big_picture(roles: dict)` to `dslearn/ui.py` that renders a consistent "data / features / model / prediction / loss / training" box on every page. This is optional and would need an owner, because this audit is read-only.

**Overall verdict:** the maths and the simulations are correct and well instrumented (live equations, colour-linked legends). Apart from two visible text/code mismatches (01 L66, 05 L84-87), the problem is **framing, not correctness**. Every page explains *what moves* and *why mathematically*, but not *what the learner is doing in ML terms*. A short "Big picture" box plus one "→ in ML" clause per step would largely resolve the learner's complaint.
