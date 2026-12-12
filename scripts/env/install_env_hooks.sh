#!/bin/sh
# Install the CUDA LD_LIBRARY_PATH hook into the ds_learning env and register the Jupyter kernel.
# Idempotent: re-running overwrites the same files.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
PREFIX="$(conda run -n ds_learning python -c 'import sys; print(sys.prefix)')"
mkdir -p "$PREFIX/etc/conda/activate.d" "$PREFIX/etc/conda/deactivate.d"
cp "$HERE/activate_cuda.sh" "$PREFIX/etc/conda/activate.d/ds_learning_cuda.sh"
cp "$HERE/deactivate_cuda.sh" "$PREFIX/etc/conda/deactivate.d/ds_learning_cuda.sh"
LP="$(ls -d "$PREFIX"/lib/python3.12/site-packages/nvidia/*/lib | tr '\n' ':' | sed 's/:$//')"
"$PREFIX/bin/python" -m ipykernel install --user --name ds_learning --display-name "Python (ds_learning)" --env LD_LIBRARY_PATH "$LP"
echo "hooks installed in $PREFIX; kernel 'Python (ds_learning)' registered"
