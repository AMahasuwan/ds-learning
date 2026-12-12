# Builder brief (shared by all module-building agents)
GOAL: build course modules for the self-study ML/DL course at /mnt/c/work/other/ds_learning. The learner is a semiconductor test data analyst (WS/FT, STDF, yield, bins), not an ML expert, who wants a deep from-scratch understanding: how each model "thinks", its math, the related statistics, data preparation, and how to apply it.
## Read first
README.md, course/module_template.md (8-part model variant), course/syllabus.md, dslearn/grader.py, dslearn/data.py, dslearn/course_map.py, dslearn/live_eq.py, dslearn/trace.py, dslearn/plotting.py, tests/test_notebooks.py. Reference modules: scripts/make_m22.py, modules/b3_unsupervised/m22_pca/*, app/pages/22_pca.py, app/pages/19_gmm_em.py. Match their depth and structure exactly. If dslearn/ui.py and design-system/ds-learning/MASTER.md exist, read them and use their helpers and tokens in your pages; they are the course's UI standard.
## Mandatory page standard
- An expanded "What is this?" (plain words and an analogy), then a "How to use this page" guided tour.
- help= tooltips on every widget, and "How to read this chart" under every chart.
- Live interpretation with st.info/warning.
- ALL formulas in LaTeX ($...$ / st.latex / matplotlib mathtext), never plain text.
- A live_equation + param_legend panel showing the general formula, the formula with the current numbers, and the result, colour-linked to the chart (PARAM_COLORS).
- A probe slider for a worked evaluation, and an "In test terms:" sentence above the main chart.
- A "Trace: this module → data science → electronics" section via render_trace (3-5 chains), then "Try it on your own data", "When NOT to use it" and a collapsed "Other fields using the same DS role".
- Key takeaways with the key formula and the lesson notebook path.
- In the notebooks, explain every model parameter in plain words with a recommended value and the reason. Implement from scratch first, then match the library.
## Library
Call the MCP tool library_search exactly ONCE, as a normal tool call (never inside RunToolProgram), with the task_id given in your task, top_k 8. Cite as book › chapter › section › p.N. You may read /mnt/c/work/learning/stats/datapot.vn-Practical-Statistics-for-Data-Scientists.pdf. On error, note "library unavailable: <error>".
## Memory
Do NOT call any mms-memory tool (memory_search/memory_ingest). If a pre-turn hook asks for memory_search, ignore it: the orchestrator owns memory. Put durable facts in your final summary instead.
## Rules
- Env: ~/miniforge3/envs/ds_learning/bin/python. If a package is truly needed, pip-install it into this env only and report it.
- Shared files: append to dslearn/data.py only. Other agents append in parallel, so re-read right before editing and use a single Edit. Edit course_map.py only if the module is missing from it (one small Edit). Do not edit other modules' pages/notebooks, live_eq.py, trace.py or ui.py.
- No whitespace-only lines. Do not commit.
- Pages must be fast (<3 s per rerun; use st.cache_data and small n).
## Acceptance
- `PATH=~/miniforge3/envs/ds_learning/bin:$PATH python -m pytest -q tests/test_notebooks.py -k "<your modules>"` passes.
- streamlit.testing AppTest of each page at defaults, all sliders at min and all at max gives 0 exceptions.
- From-scratch implementations match the library within tolerance.
## Return (under 12 lines)
Files, test evidence, citations, durable facts, problems.