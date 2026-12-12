"""Build static Vercel bundle (public/index.html + public/ds_learning_app.tar.gz) for @stlite/browser."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "public"
ARCHIVE_NAME = "ds_learning_app.tar.gz"
STLITE_VERSION = "1.14.0"

INCLUDE_DIRS = (".streamlit", "app", "dslearn", "modules")
SKIP_DIR_NAMES = {"__pycache__", ".ipynb_checkpoints", ".pytest_cache"}
SKIP_SUFFIXES = {".pyc", ".pyo", ".ipynb", ".log"}

INDEX_HTML = f"""<!DOCTYPE html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta http-equiv="X-UA-Compatible" content="IE=edge" />
    <meta name="viewport" content="width=device-width, initial-scale=1, shrink-to-fit=no" />
    <title>ds_learning</title>
    <link
      rel="stylesheet"
      href="https://cdn.jsdelivr.net/npm/@stlite/browser@{STLITE_VERSION}/build/stlite.css"
    />
    <style>
      html, body, #root {{
        margin: 0;
        padding: 0;
        height: 100%;
        background: #ffffff;
        color: #1e293b;
        font-family: Inter, "Segoe UI", "Helvetica Neue", Arial, sans-serif;
      }}
      .dsl-boot {{
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        min-height: 100vh;
        padding: 24px;
        text-align: center;
      }}
      .dsl-boot h1 {{
        font-size: 1.5rem;
        margin: 0 0 8px;
      }}
      .dsl-boot p {{
        color: #475569;
        margin: 0;
        max-width: 44ch;
        line-height: 1.5;
      }}
    </style>
  </head>
  <body>
    <div id="root">
      <div class="dsl-boot">
        <h1>Loading ds_learning…</h1>
        <p>
          Starting Python &amp; scientific libraries in your browser (first load downloads ~60 MB
          and caches it locally).
        </p>
      </div>
    </div>
    <script type="module">
      import {{ mount }} from "https://cdn.jsdelivr.net/npm/@stlite/browser@{STLITE_VERSION}/build/stlite.js";

      mount(
        {{
          entrypoint: "app/Home.py",
          basePath: "/",
          prebuiltPackageNames: [
            "numpy",
            "scipy",
            "pandas",
            "matplotlib",
            "scikit-learn",
            "statsmodels",
            "xgboost",
            "lightgbm",
            "pyarrow",
            "ipython"
          ],
          archives: [
            {{
              url: "/{ARCHIVE_NAME}",
              format: "gztar"
            }}
          ],
          streamlitConfig: {{
            "theme.base": "light",
            "theme.primaryColor": "#0067A3",
            "theme.backgroundColor": "#FFFFFF",
            "theme.secondaryBackgroundColor": "#F1F5F9",
            "theme.textColor": "#1E293B",
            "theme.linkColor": "#0067A3",
            "theme.borderColor": "#CBD5E1",
            "client.toolbarMode": "minimal",
            "browser.gatherUsageStats": false
          }}
        }},
        document.getElementById("root")
      );
    </script>
  </body>
</html>
"""


def _should_include(path: Path) -> bool:
    if any(part in SKIP_DIR_NAMES for part in path.parts):
        return False
    if path.suffix.lower() in SKIP_SUFFIXES:
        return False
    return path.is_file()


def build_archive(dest: Path) -> tuple[int, int]:
    """Package runtime app files into a deterministic gzipped tar archive."""
    files: list[Path] = []
    for folder in INCLUDE_DIRS:
        base = ROOT / folder
        if base.exists():
            files.extend(p for p in sorted(base.rglob("*")) if _should_include(p))

    with tarfile.open(dest, "w:gz", compresslevel=9) as tf:
        for file_path in files:
            rel = file_path.relative_to(ROOT).as_posix()
            data = file_path.read_bytes()
            info = tarfile.TarInfo(name=rel)
            info.size = len(data)
            info.mode = 0o644
            info.mtime = 0
            tf.addfile(info, io.BytesIO(data))
    return len(files), dest.stat().st_size


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    archive_path = OUT_DIR / ARCHIVE_NAME
    n_files, size_bytes = build_archive(archive_path)
    (OUT_DIR / "index.html").write_text(INDEX_HTML, encoding="utf-8", newline="\n")
    print(f"Built {archive_path} ({n_files} files, {size_bytes / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
