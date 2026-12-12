#!/bin/sh
# ds_learning: put the pip-installed NVIDIA CUDA libraries on the loader path so TensorFlow sees the GPU.
_ds_nv="$CONDA_PREFIX/lib/python3.12/site-packages/nvidia"
if [ -d "$_ds_nv" ]; then
    export DS_LEARNING_OLD_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
    _ds_lp=""
    for _d in "$_ds_nv"/*/lib; do
        _ds_lp="$_ds_lp:$_d"
    done
    export LD_LIBRARY_PATH="${_ds_lp#:}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    unset _d _ds_lp
fi
unset _ds_nv
