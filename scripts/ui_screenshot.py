"""Full-page screenshots of the running app through Chrome DevTools (no Playwright Python needed).
Run: python scripts/ui_screenshot.py http://localhost:8502 out_dir name=path [name=path ...]
Needs a chrome-headless-shell binary (CHROME env var, or the Playwright cache under ~/.cache/ms-playwright).
"""
import base64
import glob
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from tornado.ioloop import IOLoop
from tornado.websocket import websocket_connect

PORT = 9333


def chrome() -> str:
    found = os.environ.get("CHROME") or next(iter(sorted(glob.glob(os.path.expanduser(
        "~/.cache/ms-playwright/chromium_headless_shell-*/*/chrome-headless-shell")))), None)
    assert found and Path(found).exists(), "no chrome-headless-shell found; set CHROME"
    return found


async def shoot(url: str, out: Path, width: int = 1440, wait_s: float = 60.0) -> None:
    tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json"))
    ws = await websocket_connect(next(t for t in tabs if t["type"] == "page")["webSocketDebuggerUrl"],
                                 max_message_size=200 * 1024 * 1024)
    seq = 0

    async def call(method, **params):
        nonlocal seq
        seq += 1
        ws.write_message(json.dumps({"id": seq, "method": method, "params": params}))
        while True:
            msg = json.loads(await ws.read_message())
            if msg.get("id") == seq:
                return msg.get("result", {})

    await call("Emulation.setDeviceMetricsOverride", width=width, height=1000, deviceScaleFactor=1, mobile=False)
    # Reduced motion: the theme CSS then cuts transitions, so the sidebar slide-in cannot be caught mid-way.
    await call("Emulation.setEmulatedMedia", features=[{"name": "prefers-reduced-motion", "value": "reduce"}])
    await call("Page.enable")
    await call("Page.navigate", url=url)
    probe = ("(() => { const nav = document.querySelector('[data-testid=stSidebarNav] a');"
             " const blk = document.querySelector('[data-testid=stMainBlockContainer]');"
             " const h = Math.max(...[...document.querySelectorAll('[data-testid=stMain], section.main, body')]"
             ".map(e => e.scrollHeight));"
             " return JSON.stringify({h, nav: nav ? nav.getBoundingClientRect().left : null,"
             " sb: (document.querySelector('[data-testid=stSidebar]') || {}).ariaExpanded, w: innerWidth,"
             " blocks: blk ? blk.querySelectorAll('[data-testid=stElementContainer]').length : 0}); })()")
    deadline, last, stable, h = time.time() + wait_s, None, 0, 0
    while time.time() < deadline:
        state = json.loads((await call("Runtime.evaluate", expression=probe, returnByValue=True))["result"]["value"])
        h = state["h"] or 0  # -Infinity (JSON null) before the body exists
        ready = h > 500 and state["blocks"] > 0 and (state["nav"] is None or state["nav"] >= 0)
        stable = stable + 1 if ready and state == last else 0
        last = state
        if stable >= 3:  # same height, element count and nav position for 3 polls: render has settled
            break
        time.sleep(0.5)
    else:
        raise SystemExit(f"{url}: app did not finish rendering within {wait_s}s (last state {last})")
    await call("Emulation.setDeviceMetricsOverride", width=width, height=int(min(h, 9000)),
               deviceScaleFactor=1, mobile=False)
    time.sleep(2)
    # captureBeyondViewport=True mis-places the fixed sidebar (labels clipped or blank); the viewport is
    # already the full page height, so a plain viewport capture is complete.
    data = (await call("Page.captureScreenshot", format="png", captureBeyondViewport=False))["data"]
    out.write_bytes(base64.b64decode(data))
    ws.close()
    print(f"{out} height={h} state={last}")


def main() -> None:
    base, out_dir, *pairs = sys.argv[1:]
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen([chrome(), "--no-sandbox", "--disable-gpu", "--hide-scrollbars",
                             f"--remote-debugging-port={PORT}", "about:blank"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(2)
        for pair in pairs:
            name, path = pair.split("=", 1)
            IOLoop.current().run_sync(lambda: shoot(f"{base}/{path}", Path(out_dir) / f"{name}.png"))
    finally:
        proc.terminate()


if __name__ == "__main__":
    main()
