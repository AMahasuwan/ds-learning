#!/bin/sh
# ds_learning: restore LD_LIBRARY_PATH saved by the activate hook.
if [ -n "${DS_LEARNING_OLD_LD_LIBRARY_PATH+x}" ]; then
    export LD_LIBRARY_PATH="$DS_LEARNING_OLD_LD_LIBRARY_PATH"
    unset DS_LEARNING_OLD_LD_LIBRARY_PATH
fi
