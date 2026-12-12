"""AppTest check: every app/pages page renders exactly one "Assignment & status" card, before the first
expander / chart / demo content. Usage: python scripts/check_panel_apptest.py [page_glob]  (exit 1 on any failure)
"""
from __future__ import annotations
import sys
from pathlib import Path
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
pat = sys.argv[1] if len(sys.argv) > 1 else "[0-9][0-9]_*.py"
CONTENT = {"expander", "imgs", "pyplot", "plotly_chart", "vega_lite_chart", "arrow_data_frame", "dataframe", "slider"}


def walk(node, out):
    """Depth-first (render order) list of (element type, text) pairs."""
    kids = getattr(node, "children", None)
    if isinstance(kids, dict) and kids:
        t = getattr(node, "type", "")
        if t in CONTENT:
            out.append((t, ""))
        for k in sorted(kids):
            walk(kids[k], out)
    else:
        t = getattr(node, "type", "")
        out.append((t, str(getattr(node, "value", "")) if t == "markdown" else ""))
    return out


files = sorted((ROOT / "app" / "pages").glob(pat))
bad = 0
for f in files:
    at = AppTest.from_file(str(f), default_timeout=300).run()
    seq = walk(at._tree.main, [])
    panels = [i for i, (t, v) in enumerate(seq) if t == "markdown" and "Assignment &amp; status" in v]
    content = [i for i, (t, _) in enumerate(seq) if t in CONTENT]
    ok = len(panels) == 1 and (not content or panels[0] < content[0]) and not at.exception
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {f.name:45s} panels={len(panels)} panel_at={panels[:1]} "
          f"first_content={content[:1]} exc={len(at.exception)}", flush=True)
print(f"{len(files) - bad}/{len(files)} pages render exactly one panel before the first content")
sys.exit(1 if bad else 0)
