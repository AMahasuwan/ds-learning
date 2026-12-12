"""Launcher for Hugging Face Spaces (runs the Streamlit app on port 7860)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Register a no-op @spaces.GPU function when running on Hugging Face ZeroGPU
# so the Space passes ZeroGPU's startup check while Streamlit serves on 7860.
try:
    import spaces  # type: ignore

    @spaces.GPU
    def _hf_zero_gpu_keepalive() -> None:
        return None
except ImportError:
    pass


def main() -> int:
    env = os.environ.copy()
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    env.setdefault("CUDA_VISIBLE_DEVICES", "")
    env.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    env.setdefault("NUMBA_CACHE_DIR", "/tmp/numba")
    env.setdefault("PYTHONPATH", str(ROOT))
    env.setdefault("DSLEARN_PROGRESS", str(ROOT / "progress" / "progress.json"))

    os.makedirs(ROOT / "progress", exist_ok=True)
    os.makedirs(ROOT / "modules" / "b7_capstones" / "results", exist_ok=True)

    port = env.get("PORT", "7860")
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(ROOT / "app" / "Home.py"),
        "--server.address=0.0.0.0",
        f"--server.port={port}",
        "--server.headless=true",
        "--browser.gatherUsageStats=false",
        "--server.enableCORS=false",
        "--server.enableXsrfProtection=false",
    ]
    return subprocess.call(cmd, cwd=str(ROOT), env=env)


if __name__ == "__main__":
    raise SystemExit(main())
