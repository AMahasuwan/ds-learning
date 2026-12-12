---
title: DS Learning
emoji: 📊
colorFrom: blue
colorTo: gray
sdk: gradio
app_file: run_hf.py
python_version: "3.12"
---

# ds_learning

Self-study course in data science, machine learning and deep learning (TensorFlow/Keras), starting the math from the basics.
For a test-engineering data analyst: every model is applied to electronics / test data.

## Environment (WSL, conda env `ds_learning`, Python 3.12)

```bash
conda activate ds_learning           # activation hook puts the CUDA libs on LD_LIBRARY_PATH (GPU for TensorFlow)
cd /mnt/c/work/other/ds_learning
```

Rebuild from scratch:

```bash
conda env create -f environment.yml          # includes pip: streamlit, tensorflow[and-cuda], -e .
bash scripts/env/install_env_hooks.sh        # CUDA path hook + Jupyter kernel "Python (ds_learning)"
```

`requirements.txt` is the pip-only equivalent. GPU check:

```bash
conda run -n ds_learning python -c "import tensorflow as tf; print(tf.__version__, tf.config.list_physical_devices('GPU'))"
```

Note: TF 2.21 has no prebuilt kernels for this Blackwell GPU (compute capability 12.0), so the first GPU run JIT-compiles from PTX and can be slow; later runs use the cache.

## Daily use

| What | Command |
|---|---|
| Jupyter | `jupyter lab` then pick kernel **Python (ds_learning)** |
| Streamlit app | `streamlit run app/Home.py` |
| Grader in a notebook | `from dslearn.grader import check, check_array, check_function` |
| Tests (grader + run all lesson/solution notebooks) | `pytest -q` |
| Regenerate demo notebooks | `python scripts/make_m00_demo.py` |

Progress from the checks is stored in `progress/progress.json` (not committed) and shown on the app home page.

## Open the app from a phone / other PC (company LAN)

`.streamlit/config.toml` has `[server] address = "0.0.0.0"`, so the app listens on all interfaces (same approach as the CAMSTORM mock portal).

1. Publish once on the host PC (elevated PowerShell): opens TCP 8501 in Windows Firewall + Hyper-V (WSL) firewall, prints the URL.
   `powershell -ExecutionPolicy Bypass -File C:\work\other\ds_learning\scripts\lan\publish_ds_learning.ps1`
2. Start the app in WSL: `bash scripts/lan/run_lan.sh`
3. On the phone (same company network): open `http://<host-ip>:8501` (the IP printed in step 1, e.g. `http://10.196.49.110:8501`).
4. Optional, PCs only: `scripts\lan\add_dslearn_hosts.ps1 -ServerIP <host-ip>` (admin) maps `http://dslearn:8501`. Phones cannot use a hosts file.

Remove: run the publish script with `-Remove` (and `add_dslearn_hosts.ps1 -Remove`). The host IP can change (Wi-Fi/DHCP): re-run step 1 to see it.

## Layout

```
course/syllabus.md         full course map
course/module_template.md  structure every module must follow (content agents: read this first)
modules/                   one folder per module: lesson / assignment / solution notebooks
dslearn/                   pip install -e . : grader.py, data.py, plotting.py, course_map.py
app/Home.py, app/pages/    Streamlit home + one interactive page per module
tests/                     test_grader.py, test_notebooks.py (runs lesson + solution notebooks)
scripts/                   env hooks, notebook generators
```

## Conventions (summary of course/module_template.md)

- Each module: `lesson.ipynb`, `assignment.ipynb` (learner code in `# YOUR CODE HERE` cells, auto-checked), `solution.ipynb` (must pass all checks), and `app/pages/<NN>_<name>.py`.
- `pytest` runs `lesson.ipynb` and `solution.ipynb` only, with `DSLEARN_STRICT=1` so any FAIL is a test failure.
- Math in LaTeX markdown. Seeds fixed. No files outside the repo.

## Course map (about 32 weeks, 6-8 h/week, 2 modules/week)

| Block | Weeks | Modules |
|---|---|---|
| 0 Foundations | 1-4 | m01 linear algebra, m02 calculus & gradients, m03 probability, m04 statistics: likelihood, m05 optimisation, m06 information theory |
| 1 Linear & probabilistic | 5-9 | m07-m13: linear regression, ridge/lasso/EN, logistic, GLMs, naive Bayes, LDA/QDA, kNN |
| 2 Kernels & trees | 10-13 | m14-m17: SVM, decision trees, random forest, gradient boosting |
| 3 Unsupervised | 14-17 | m18-m25: k-means, GMM/EM, hierarchical, DBSCAN, PCA, ICA, t-SNE/UMAP, anomaly detection |
| 4 Bayesian & time series | 18-20 | m26-m30: Bayesian & MCMC, GP, ARIMA, Kalman, HMM |
| 5 Deep learning (TF/Keras) | 21-28 | m31-m40: MLP, training techniques, CNN, RNN, Transformers, AE/VAE, GAN, diffusion, GNN, tabular DL |
| 6 Trustworthy models | 29-30 | m41-m45: validation & leakage, imbalance, SHAP, uncertainty, model selection |
| 7 Capstones | 31-32 | m46-m52: one test-data problem, 5+ model families compared |

Details: [course/syllabus.md](course/syllabus.md). Start with `modules/m00_demo` to check your setup.

## Docker image (share the site)

Files: `Dockerfile`, `.dockerignore`, `requirements-docker.txt` (CPU-only runtime deps). Colleague guide: `dist/README_docker.md`.
From WSL, Docker Desktop's CLI is `/mnt/c/Users/AMahasu2/AppData/Local/Programs/DockerDesktop/resources/bin/docker.exe`
(no WSL integration, so use it in place of `docker` below).

```bash
# rebuild (run in the repo root)
docker build -t ds-learning:1.0 -t ds-learning:latest .
# test on 8502 (the native site keeps 8501)
docker rm -f ds-learning-test; docker run -d --name ds-learning-test -p 8502:8501 ds-learning:1.0
# local setup: bind-mount the host progress folder so checks recorded by the Jupyter notebooks
# (progress/progress.json) show up as module status in the app (writable by the image's user app)
docker rm -f ds-learning-test; docker run -d --name ds-learning-test -p 8502:8501 -v C:\work\other\ds_learning\progress:/app/progress ds-learning:1.4
curl http://127.0.0.1:8502/_stcore/health          # -> ok
docker exec -e DSLEARN_NO_PROGRESS=1 ds-learning-test python scripts/smoke_pages_apptest.py   # -> 54/54
# re-export the shareable file
docker save ds-learning:1.0 | gzip > dist/ds-learning_1.0.tar.gz
sha256sum dist/ds-learning_1.0.tar.gz > dist/ds-learning_1.0.tar.gz.sha256
```
Bump the tag (e.g. `1.1`) when the content changes, and update `dist/README_docker.md` (file name and sha256).
