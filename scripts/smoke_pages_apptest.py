"""AppTest smoke check: run Home and every app/pages page at defaults, report exceptions per page.
Usage: python scripts/smoke_pages_apptest.py [page_glob]   (exit 1 if any page raises)
"""
from __future__ import annotations
import sys
import time
from pathlib import Path
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
pat = sys.argv[1] if len(sys.argv) > 1 else "[0-9][0-9]_*.py"
files = [ROOT / "app" / "Home.py"] + sorted((ROOT / "app" / "pages").glob(pat))
bad = 0
for f in files:
    t0 = time.time()
    at = AppTest.from_file(str(f), default_timeout=300).run()
    exc = [e.value for e in at.exception]
    bad += bool(exc)
    print(f"{'FAIL' if exc else 'ok  '} {f.name:45s} {time.time() - t0:5.1f}s {exc[0][:300] if exc else ''}", flush=True)
print(f"{len(files) - bad}/{len(files)} pages ran without exceptions")
sys.exit(1 if bad else 0)
