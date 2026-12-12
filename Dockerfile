# ds_learning Streamlit learning site, CPU-only image.
# Build:  docker build -t ds-learning:1.0 -t ds-learning:latest .
# Run:    docker run -d --name ds-learning -p 8501:8501 ds-learning:1.0
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    CUDA_VISIBLE_DEVICES="" \
    MPLCONFIGDIR=/tmp/matplotlib \
    NUMBA_CACHE_DIR=/tmp/numba \
    PYTHONPATH=/app \
    DSLEARN_PROGRESS=/app/progress/progress.json

# libgomp1: OpenMP runtime needed by lightgbm / xgboost wheels
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-docker.txt ./
RUN pip install -r requirements-docker.txt

# pip numpy and scipy each bundle their own OpenBLAS; with all host cores per library they
# oversubscribe the CPU (page 46 took 288 s instead of 7 s). One BLAS thread fixes it;
# OpenMP (lightgbm/xgboost) keeps a few threads.
ENV OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=4

RUN useradd --create-home --uid 1000 app
COPY --chown=app:app . .
# dslearn is used in place (pages put the repo root on sys.path; REPO_ROOT is derived from
# dslearn/__file__, so it must NOT be pip-installed into site-packages).
RUN mkdir -p /app/progress /app/modules/b7_capstones/results \
 && chown -R app:app /app/progress /app/modules/b7_capstones/results

USER app
EXPOSE 8501
VOLUME ["/app/progress"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4).read().strip()==b'ok' else 1)"

CMD ["streamlit", "run", "app/Home.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false"]
