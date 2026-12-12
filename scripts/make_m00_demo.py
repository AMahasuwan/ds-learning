"""Generate the m00 demo notebooks (lesson, assignment, solution) with nbformat.

Run: conda run -n ds_learning python scripts/make_m00_demo.py
Idempotent: overwrites the three notebooks in modules/m00_demo/.
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

OUT = Path(__file__).resolve().parent.parent / "modules" / "m00_demo"
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}

SETUP = """import numpy as np
from dslearn.data import resistor_values
from dslearn.grader import check, check_array, check_function, set_module, summary
from dslearn.plotting import new_figure
set_module("m00_demo")
r = resistor_values(n=1000, nominal=1000.0, tol_pct=1.0, seed=0)"""

LESSON = [
    new_markdown_cell("# m00 demo: lesson\n\nThis notebook only proves the plumbing: data generator, plot style and grader."),
    new_code_cell(SETUP),
    new_markdown_cell("The sample mean is $\\bar{x} = \\frac{1}{n}\\sum_{i=1}^{n} x_i$ and the sample standard deviation is\n"
                      "$s = \\sqrt{\\frac{1}{n-1}\\sum_{i=1}^{n}(x_i-\\bar{x})^2}$."),
    new_code_cell("mean = r.mean()\nstd = r.std(ddof=1)\nprint(f\"mean = {mean:.3f} ohm, std = {std:.3f} ohm\")"),
    new_code_cell("fig, ax = new_figure(\"1 kohm, 1 % reel\", \"ohm\", \"count\")\nax.hist(r, bins=40)\nax.axvline(990, color=\"k\", ls=\"--\")\nax.axvline(1010, color=\"k\", ls=\"--\");"),
]

TASKS = [
    ("**Task 1.** Compute the sample mean of `r` and store it in `my_mean`.",
     "my_mean = None  # YOUR CODE HERE",
     "my_mean = r.mean()",
     "check(\"mean\", my_mean, r.mean())"),
    ("**Task 2.** Write `zscore(x)` that returns $(x-\\bar{x})/s$ with $s$ using $n-1$.",
     "def zscore(x):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def zscore(x):\n    x = np.asarray(x, dtype=float)\n    return (x - x.mean()) / x.std(ddof=1)",
     "check_function(\"zscore\", zscore, [(([1.0, 2.0, 3.0],), [-1.0, 0.0, 1.0])])"),
    ("**Task 3.** Make a boolean array `inside` that is True where 990 <= r <= 1010.",
     "inside = None  # YOUR CODE HERE",
     "inside = (r >= 990) & (r <= 1010)",
     "check_array(\"inside\", inside, (r >= 990) & (r <= 1010))"),
]


def build(kind: str):
    cells = [new_markdown_cell(f"# m00 demo: {kind}\n\nWrite your code in the cells marked `# YOUR CODE HERE`, then run the check cell below it."),
             new_code_cell(SETUP)]
    for text, blank, answer, chk in TASKS:
        cells += [new_markdown_cell(text), new_code_cell(answer if kind == "solution" else blank), new_code_cell(chk)]
    cells.append(new_code_cell("summary()"))
    return new_notebook(cells=cells, metadata=KERNEL)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    nbformat.write(new_notebook(cells=LESSON, metadata=KERNEL), OUT / "lesson.ipynb")
    nbformat.write(build("assignment"), OUT / "assignment.ipynb")
    nbformat.write(build("solution"), OUT / "solution.ipynb")
    print("wrote", sorted(p.name for p in OUT.glob("*.ipynb")))


if __name__ == "__main__":
    main()
