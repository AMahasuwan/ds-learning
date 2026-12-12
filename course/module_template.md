# Module template (every module must follow this)

## Files in each module folder

| File | Purpose | Run by `pytest`? |
|---|---|---|
| `lesson.ipynb` | Teaching text + worked examples | yes |
| `assignment.ipynb` | Exercises; learner writes code in cells marked `# YOUR CODE HERE`; each followed by a check cell | no (blanks would fail) |
| `solution.ipynb` | Same cells as the assignment, fully solved; must pass every check | yes (strict: any FAIL fails the test) |
| `app/pages/<NN>_<name>.py` | Streamlit page with interactive sliders | started manually |

Folder: `modules/<block folder>/<module id>/` (see `course/syllabus.md`). Example: `modules/b1_linear/m07_linear_regression/`, page `app/pages/07_linear_regression.py`.

## Rules for content agents

- Kernel: `Python (ds_learning)` (kernelspec name `ds_learning`). Set it in the notebook metadata.
- Math in LaTeX markdown (`$...$`, `$$...$$`), derived step by step; no images of equations.
- Fixed seeds everywhere: use `dslearn.data` generators or `np.random.default_rng(seed)`. Put reusable generators in `dslearn/data.py`.
- No files outside the repo. No downloads at run time; data is synthetic or stored in the module folder.
- First code cell: imports plus `set_module("<module id>")` so progress is recorded under the right module.
- Checks: `from dslearn.grader import check, check_array, check_function`.
  - `check(name, value, expected, tol=1e-6)`: scalar, string or bool.
  - `check_array(name, value, expected, tol=1e-6)`: shape + element-wise closeness.
  - `check_function(name, fn, cases, tol=1e-6)`: `cases = [(args, expected), ...]`, args = tuple, dict or single value.
  - Expected values are computed in the check cell from the data (or hard-coded), never from the learner's variable.
- Plots: `from dslearn.plotting import new_figure` for one consistent style.
- Notebooks must run top to bottom in under ~15 min each (`pytest` timeout 900 s per notebook). Deep learning modules keep epochs small.
- Every library parameter explained in plain words with a recommended value and the reason (the learner is a test engineer, not an ML specialist).

## The 8 parts of every model module (Blocks 1-7)

1. **How it thinks (intuition):** the idea in plain words and one picture; what question the model answers.
2. **The math (derived step by step):** notation, objective / likelihood, derivation of the fit, in LaTeX. No skipped steps.
3. **Build it from scratch (NumPy only):** a small implementation that reproduces the library result.
4. **Statistics behind it:** assumptions, what explains the output (coefficients, splits, components), where it breaks.
5. **Data:** what the model needs (types, scale, size, missing values) and how to prepare it.
6. **Library version (sklearn / statsmodels / Keras):** every parameter explained in plain words, recommended value, and why. Compare with part 3.
7. **Failure modes:** each with a check the learner can run themselves (e.g. residual plot, learning curve, leakage test).
8. **Apply to electronics / test data + graded assignment:** a seeded test-engineering dataset (resistors, leakage, ADC/DAC, wafer bins, ...) and the assignment checks.

## Foundation variant (Block 0, m01-m06)

1. Intuition  2. Math  3. Code it (NumPy)  4. Worked example  5. Where it is used in ML  6. Assignment.
