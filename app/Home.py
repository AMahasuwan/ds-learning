"""Streamlit entry point: groups the sidebar navigation by course block, then runs the chosen page.
Run with ``streamlit run app/Home.py``. Every file in app/pages/NN_*.py is picked up automatically and
filed under its block from dslearn/course_map.py (by its two-digit number), so new pages need no edit here.
Each page file still runs on its own (AppTest.from_file, streamlit run app/pages/NN_x.py).
The home content itself lives in app/home_view.py.
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dslearn.course_map import BLOCKS, MODULES  # noqa: E402

APP_DIR = Path(__file__).resolve().parent
st.set_page_config(page_title="ds_learning", layout="wide")

by_num = {mid[1:3]: (mid, block, title) for mid, block, title, _week in MODULES}
sections: dict[str, list] = {"Course": [st.Page("home_view.py", title="Home", default=True)]}
for path in sorted((APP_DIR / "pages").glob("[0-9][0-9]_*.py")):
    slug = path.stem.split("_", 1)[1]
    hit = by_num.get(path.name[:2])
    if hit is None:
        section, title = "Other", path.stem.replace("_", " ")
    else:
        mid, block, mtitle = hit
        section, title = f"Block {block}: {BLOCKS[block]['title']}", f"{mid.split('_')[0]} {mtitle}"
    sections.setdefault(section, []).append(st.Page(f"pages/{path.name}", title=title, url_path=slug))
st.navigation(sections, position="sidebar", expanded=False).run()
