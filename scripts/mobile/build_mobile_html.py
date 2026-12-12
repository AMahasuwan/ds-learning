"""Build ONE self-contained offline mobile HTML of the ds_learning course.

Run (WSL):  ~/miniforge3/envs/ds_learning/bin/python scripts/mobile/build_mobile_html.py [--only m00,m01]
Output:     dist/mobile/ds_learning_mobile.html
Reads only course/, modules/, app/pages/ (never modifies them). Notebooks are NOT executed.
KaTeX is vendored in scripts/mobile/vendor/package (npm tarball, downloaded once if missing).
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import json
import re
import sys
import tarfile
import urllib.request
from pathlib import Path

import bleach
import nbformat
from markdown_it import MarkdownIt
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
VENDOR = Path(__file__).resolve().parent / "vendor"
KATEX_DIR = VENDOR / "package" / "dist"
KATEX_URL = "https://registry.npmjs.org/katex/-/katex-0.16.11.tgz"
OUT = ROOT / "dist" / "mobile" / "ds_learning_mobile.html"
SIZE_LIMIT = 60 * 1024 * 1024

BLOCK_TITLES = {
    "m00_demo": "Start: demo",
    "b0_foundations": "Block 0: Foundations",
    "b1_linear": "Block 1: Linear & probabilistic",
    "b2_kernels_trees": "Block 2: Kernels & trees",
    "b3_unsupervised": "Block 3: Unsupervised",
    "b4_bayesian_timeseries": "Block 4: Bayesian & time series",
    "b5_deep_learning": "Block 5: Deep learning",
    "b6_trustworthy": "Block 6: Trustworthy ML",
    "b7_capstones": "Block 7: Capstones",
}

md = MarkdownIt("commonmark", {"html": True}).enable("table").enable("strikethrough")
STATS = {"images": 0, "nb_with_outputs": 0, "notebooks": 0, "recompress": False}


# ---------------------------------------------------------------- KaTeX
def ensure_katex() -> None:
    if (KATEX_DIR / "katex.min.js").exists():
        return
    VENDOR.mkdir(parents=True, exist_ok=True)
    print("downloading", KATEX_URL)
    data = urllib.request.urlopen(KATEX_URL, timeout=60).read()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        tf.extractall(VENDOR, filter="data")


def katex_assets() -> tuple[str, str]:
    ensure_katex()
    css = (KATEX_DIR / "katex.min.css").read_text(encoding="utf-8")

    def font(m: re.Match) -> str:
        rel = m.group(1)
        if not rel.endswith(".woff2"):
            return ""  # keep woff2 only (all modern mobile browsers)
        b64 = base64.b64encode((KATEX_DIR / rel).read_bytes()).decode()
        return f"url(data:font/woff2;base64,{b64}) format(\"woff2\")"

    # each @font-face src lists woff2, woff, ttf: keep woff2 only
    css = re.sub(r"url\((fonts/[^)]+)\)\s*format\(\"[a-z0-9]+\"\)", font, css)
    css = re.sub(r",\s*(?=[,;}])", "", css)
    css = re.sub(r"src:\s*,", "src:", css)
    assert "fonts/" not in css, "unresolved KaTeX font url"
    js = (KATEX_DIR / "katex.min.js").read_text(encoding="utf-8")
    js += "\n" + (KATEX_DIR / "contrib" / "auto-render.min.js").read_text(encoding="utf-8")
    return css, js.replace("</script", "<\\/script")


# ---------------------------------------------------------------- markdown with math protection
CODE_RE = re.compile(r"(```.*?```|~~~.*?~~~|`[^`\n]+`)", re.S)
MATH_RE = re.compile(r"(\$\$.+?\$\$|\\\[.+?\\\]|\\\(.+?\\\)|(?<![\\$])\$(?!\s)[^$\n]+?(?<!\s)\$(?!\d))", re.S)


def render_md(text: str, attachments: dict | None = None) -> str:
    codes: list[str] = []
    maths: list[str] = []

    def keep_code(m):
        codes.append(m.group(0))
        return f"\x00C{len(codes)-1}\x00"

    def keep_math(m):
        maths.append(m.group(0))
        return f"MATHPH{len(maths)-1}X"

    t = CODE_RE.sub(keep_code, text)
    t = MATH_RE.sub(keep_math, t)
    t = re.sub(r"\x00C(\d+)\x00", lambda m: codes[int(m.group(1))], t)
    out = md.render(t)
    out = re.sub(r"MATHPH(\d+)X", lambda m: html.escape(maths[int(m.group(1))], quote=False), out)
    if attachments:
        for name, data in attachments.items():
            for mime, b64 in data.items():
                if mime.startswith("image/"):
                    uri = img_uri(mime, b64)
                    out = out.replace(f"attachment:{name}", uri)
    out = re.sub(r"<script.*?</script>", "", out, flags=re.S | re.I)
    return out


# ---------------------------------------------------------------- outputs
def img_uri(mime: str, b64) -> str:
    if isinstance(b64, list):
        b64 = "".join(b64)
    b64 = b64.replace("\n", "")
    STATS["images"] += 1
    if STATS["recompress"] and mime in ("image/png", "image/jpeg"):
        im = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
        if im.width > 1000:
            im = im.resize((1000, round(im.height * 1000 / im.width)))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=80)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    return f"data:{mime};base64,{b64}"


SAFE_TAGS = ["table", "thead", "tbody", "tfoot", "tr", "th", "td", "caption", "div", "span", "p", "b", "i",
             "strong", "em", "br", "code", "pre", "ul", "ol", "li", "small", "sub", "sup", "hr"]


def render_output(o) -> str:
    t = o.output_type
    if t == "stream":
        return f'<pre class="out">{html.escape("".join(o.text) if isinstance(o.text, list) else o.text)}</pre>'
    if t == "error":
        tb = re.sub(r"\x1b\[[0-9;]*m", "", "\n".join(o.get("traceback", [])))
        return f'<pre class="out err">{html.escape(tb)}</pre>'
    data = o.get("data", {})
    for mime in ("image/png", "image/jpeg", "image/gif"):
        if mime in data:
            return f'<img class="out" loading="lazy" alt="output" src="{img_uri(mime, data[mime])}">'
    if "image/svg+xml" in data:
        svg = data["image/svg+xml"]
        svg = "".join(svg) if isinstance(svg, list) else svg
        STATS["images"] += 1
        return f'<img class="out" alt="output" src="data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()}">'
    if "text/html" in data:
        h = data["text/html"]
        h = "".join(h) if isinstance(h, list) else h
        h = bleach.clean(h, tags=SAFE_TAGS, attributes={"*": ["class", "colspan", "rowspan"]}, strip=True)
        return f'<div class="out html">{h}</div>'
    if "text/markdown" in data:
        return render_md("".join(data["text/markdown"]))
    if "text/latex" in data:
        return f'<div class="out">{html.escape("".join(data["text/latex"]))}</div>'
    if "text/plain" in data:
        return f'<pre class="out">{html.escape("".join(data["text/plain"]))}</pre>'
    return ""


def render_nb(path: Path) -> str:
    nb = nbformat.read(path, as_version=4)
    STATS["notebooks"] += 1
    parts, has_out = [], False
    for c in nb.cells:
        if c.cell_type == "markdown":
            parts.append(f'<div class="md">{render_md(c.source, c.get("attachments"))}</div>')
        elif c.cell_type == "code":
            if c.source.strip():
                parts.append(f'<pre class="code"><code>{html.escape(c.source)}</code></pre>')
            for o in c.get("outputs", []):
                has_out = True
                parts.append(render_output(o))
        else:
            parts.append(f'<pre class="raw">{html.escape(c.source)}</pre>')
    STATS["nb_with_outputs"] += has_out
    return "\n".join(parts)


# ---------------------------------------------------------------- course discovery
def discover() -> list[tuple[str, str, Path]]:
    mods = []
    demo = ROOT / "modules" / "m00_demo"
    if demo.is_dir():
        mods.append(("m00_demo", "m00_demo", demo))
    for block in sorted(p for p in (ROOT / "modules").glob("b*_*") if p.is_dir()):
        for m in sorted(p for p in block.glob("m[0-9][0-9]_*") if p.is_dir()):
            mods.append((block.name, m.name, m))
    return mods


def page_for(mid: str) -> str | None:
    hits = sorted((ROOT / "app" / "pages").glob(f"{mid[1:3]}_*.py"))
    return hits[0].name if hits else None


def title_of(mdir: Path) -> str:
    nb = mdir / "lesson.ipynb"
    if nb.exists():
        for c in nbformat.read(nb, as_version=4).cells:
            if c.cell_type == "markdown":
                m = re.search(r"^#\s+(.+)$", c.source, re.M)
                if m:
                    return m.group(1).strip()
    return mdir.name


CSS = r"""
:root{--bg:#fff;--fg:#1b1f24;--mut:#5b6470;--card:#f5f7fa;--bd:#d8dee6;--acc:#0067b9;--code:#f0f2f5}
@media (prefers-color-scheme:dark){:root{--bg:#121417;--fg:#e6e9ee;--mut:#9aa4b0;--card:#1b1f24;--bd:#2c323a;--acc:#5fb0ff;--code:#1e2329}}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:56px}
body{margin:0;background:var(--bg);color:var(--fg);font:17px/1.6 -apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;-webkit-text-size-adjust:100%}
main{max-width:860px;margin:0 auto;padding:12px 14px 80px}
a{color:var(--acc)}h1{font-size:1.5em}h2{font-size:1.3em}h3{font-size:1.12em}h1,h2,h3{line-height:1.25}
#bar{position:sticky;top:0;z-index:10;display:flex;align-items:center;gap:10px;padding:8px 12px;background:var(--card);border-bottom:1px solid var(--bd)}
#bar b{flex:1;font-size:15px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
button{font:inherit;font-size:15px;padding:6px 12px;border-radius:8px;border:1px solid var(--bd);background:var(--bg);color:var(--fg)}
#toc{display:none;position:fixed;top:48px;left:0;right:0;bottom:0;overflow-y:auto;background:var(--bg);z-index:9;padding:10px 16px 60px}
#toc.open{display:block}#toc h4{margin:16px 0 4px;color:var(--mut)}#toc a{display:block;padding:6px 0;text-decoration:none;border-bottom:1px solid var(--bd)}
#toc a.done::after{content:"  \2713";color:#2e9d4f}
pre{overflow-x:auto;background:var(--code);padding:10px;border-radius:8px;font-size:13.5px;line-height:1.45;-webkit-overflow-scrolling:touch}
code{font-family:ui-monospace,Menlo,Consolas,monospace}:not(pre)>code{background:var(--code);padding:1px 4px;border-radius:4px;font-size:.9em}
pre.code{border-left:3px solid var(--acc)}pre.out{background:transparent;border:1px dashed var(--bd)}pre.err{color:#c0392b}
table{border-collapse:collapse;display:block;overflow-x:auto;max-width:100%;font-size:14px}th,td{border:1px solid var(--bd);padding:4px 8px}
img{max-width:100%;height:auto;background:#fff}.katex-display{overflow-x:auto;overflow-y:hidden;padding:4px 0}
section.mod{border-top:3px solid var(--acc);margin-top:36px}.note{color:var(--mut);font-size:14px;background:var(--card);padding:8px 10px;border-radius:8px}
.nbh{margin-top:28px;padding:6px 10px;background:var(--card);border-radius:8px}
details{margin-top:24px;border:1px solid var(--bd);border-radius:8px;padding:6px 10px}summary{font-weight:600;cursor:pointer;padding:6px 0}
label.done{display:block;margin:12px 0;font-weight:600}label.done input{transform:scale(1.4);margin-right:10px}
#top{position:fixed;right:14px;bottom:16px;z-index:8;border-radius:50%;width:46px;height:46px;padding:0;font-size:20px}
"""

JS = r"""
const K='dslearn_done_';
function syncToc(){document.querySelectorAll('#toc a[data-m]').forEach(a=>a.classList.toggle('done',localStorage.getItem(K+a.dataset.m)==='1'))}
document.querySelectorAll('input.donebox').forEach(cb=>{cb.checked=localStorage.getItem(K+cb.dataset.m)==='1';
 cb.addEventListener('change',()=>{localStorage.setItem(K+cb.dataset.m,cb.checked?'1':'0');syncToc()})});
syncToc();
const toc=document.getElementById('toc');
document.getElementById('menu').onclick=()=>toc.classList.toggle('open');
toc.addEventListener('click',e=>{if(e.target.tagName==='A')toc.classList.remove('open')});
document.getElementById('top').onclick=()=>window.scrollTo(0,0);
renderMathInElement(document.body,{delimiters:[{left:'$$',right:'$$',display:true},{left:'\\[',right:'\\]',display:true},
 {left:'\\(',right:'\\)',display:false},{left:'$',right:'$',display:false}],throwOnError:false,ignoredTags:['script','noscript','style','textarea','pre','code']});
"""


def build(only: set[str] | None) -> dict:
    mods = discover()
    if only:
        mods = [m for m in mods if m[1].split("_")[0] in only]
    found = len(mods)
    css_k, js_k = katex_assets()
    toc, body, cur_block = [], [], None
    syl = ROOT / "course" / "syllabus.md"
    body.append(f'<section id="home"><div class="md">{render_md(syl.read_text(encoding="utf-8"))}</div></section>')
    for block, mid, mdir in mods:
        if block != cur_block:
            cur_block = block
            toc.append(f"<h4>{html.escape(BLOCK_TITLES.get(block, block))}</h4>")
        key = mid.split("_")[0]
        title = title_of(mdir)
        toc.append(f'<a href="#{mid}" data-m="{key}">{html.escape(title)}</a>')
        page = page_for(key)
        note = (f"Interactive part: Streamlit page <code>app/pages/{page}</code> (not included offline)."
                if page else "No matching Streamlit page.")
        s = [f'<section class="mod" id="{mid}"><p class="note">{html.escape(mid)} - {note}</p>']
        for nbname, lab in (("lesson.ipynb", "Lesson"), ("assignment.ipynb", "Assignment")):
            p = mdir / nbname
            if p.exists():
                s.append(f'<h2 class="nbh">{lab}</h2>{render_nb(p)}')
        p = mdir / "solution.ipynb"
        if p.exists():
            s.append(f"<details><summary>Solution (tap to open)</summary>{render_nb(p)}</details>")
        s.append(f'<label class="done"><input type="checkbox" class="donebox" data-m="{key}">Module done</label></section>')
        body.append("\n".join(s))
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ds_learning (offline)</title><style>{css_k}</style><style>{CSS}</style></head><body>
<div id="bar"><button id="menu" aria-label="Contents">&#9776; Menu</button><b>ds_learning offline</b><a href="#home">Home</a></div>
<nav id="toc"><a href="#home">Syllabus (home)</a>{''.join(toc)}</nav>
<main>{''.join(body)}</main><button id="top" aria-label="Back to top">&#8593;</button>
<script>{js_k}</script><script>{JS}</script></body></html>"""
    return {"html": page, "found": found, "rendered": len(mods)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="comma list of module ids, e.g. m00,m01")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    only = set(a.only.split(",")) if a.only else None
    res = build(only)
    if len(res["html"].encode()) > SIZE_LIMIT:
        print("over size limit -> recompressing images")
        STATS.update(images=0, notebooks=0, nb_with_outputs=0, recompress=True)
        res = build(only)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(res["html"], encoding="utf-8")
    size = out.stat().st_size
    summary = {"out": str(out), "bytes": size, "MB": round(size / 1e6, 2), "modules_found": res["found"],
               "modules_rendered": res["rendered"], **{k: v for k, v in STATS.items()}}
    print(json.dumps(summary, indent=1))
    if size > SIZE_LIMIT:
        print("WARNING: still > 60 MB; split per block needed", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
