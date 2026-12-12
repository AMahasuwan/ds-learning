#!/bin/sh
# ds_learning: start the Streamlit app reachable from the LAN (0.0.0.0:8501). Run in WSL.
# Firewall must be opened once on Windows: scripts/lan/publish_ds_learning.ps1 (admin).
set -e
cd "$(dirname "$0")/../.."
PORT="${PORT:-8501}"
ENV_ST="$HOME/miniforge3/envs/ds_learning/bin/streamlit"
if [ -x "$ENV_ST" ]; then RUN="$ENV_ST"; elif command -v streamlit >/dev/null 2>&1; then RUN="streamlit"; else RUN="conda run --no-capture-output -n ds_learning streamlit"; fi
echo "ds_learning on LAN: http://$(hostname -I | awk '{print $1}'):$PORT"
exec $RUN run app/Home.py --server.address 0.0.0.0 --server.port "$PORT" --server.headless true
