"""Time a cold and a warm script run of Home.py and every page with Streamlit AppTest.

Usage (WSL, env ds_learning):  python scripts/lan/perf_pages.py [page_glob] > out.tsv
Cold = first run in this process (imports + data build); warm = second run (reruns cost,
i.e. what every widget interaction costs a LAN user). Prints TSV: page, cold_s, warm_s, error.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]
pattern = sys.argv[1] if len(sys.argv) > 1 else "*.py"
targets = [ROOT / "app" / "Home.py"] + sorted((ROOT / "app" / "pages").glob(pattern))
print("page\tcold_s\twarm_s\terror")
for path in targets:
    times, err = [], ""
    for _ in range(2):
        at = AppTest.from_file(str(path), default_timeout=300)
        t0 = time.perf_counter()
        at.run()
        times.append(time.perf_counter() - t0)
        if at.exception:
            err = str(at.exception[0].message)[:80]
    print(f"{path.name}\t{times[0]:.2f}\t{times[1]:.2f}\t{err}", flush=True)
