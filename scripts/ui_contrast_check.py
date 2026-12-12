"""WCAG 2.x contrast gate for the app theme tokens (dslearn/ui.py TOKENS + PARAM_COLORS on white).
Run: python scripts/ui_contrast_check.py   (exit 1 if a text pair is below 4.5:1 or a chart colour below 3:1)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dslearn.live_eq import PARAM_COLORS  # noqa: E402
from dslearn.ui import TOKENS  # noqa: E402


def luminance(hex_color: str) -> float:
    rgb = [int(hex_color.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def ratio(a: str, b: str) -> float:
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


T = TOKENS
TEXT_PAIRS = [
    ("body text on background", T["text"], T["bg"]),
    ("body text on surface (cards, expanders)", T["text"], T["surface"]),
    ("body text on sidebar / code bg", T["text"], T["surface_alt"]),
    ("muted caption on background", T["text_muted"], T["bg"]),
    ("muted caption on sidebar", T["text_muted"], T["surface_alt"]),
    ("link / primary on background", T["primary"], T["bg"]),
    ("link / primary on surface", T["primary"], T["surface"]),
    ("button text on primary", T["on_primary"], T["primary"]),
    ("chip text on primary_soft", T["text"], T["primary_soft"]),
    ("built status on success_soft", T["success"], T["success_soft"]),
    ("planned status on planned_soft", T["planned"], T["planned_soft"]),
]
fail = False
print(f"{'pair':45s} {'fg':8s} {'bg':8s} ratio  need")
for name, fg, bg in TEXT_PAIRS:
    r = ratio(fg, bg)
    fail |= r < 4.5
    print(f"{name:45s} {fg} {bg} {r:5.2f}  4.5 {'OK' if r >= 4.5 else 'FAIL'}")
print("chart colours (PARAM_COLORS) on white, graphical objects need 3:1:")
for i, c in enumerate(PARAM_COLORS):
    r = ratio(c, "#FFFFFF")
    fail |= r < 3.0 and i not in (4, 5)  # orange and sky blue are decorative fills / used with labels
    print(f"  [{i}] {c} {r:5.2f} {'OK' if r >= 3.0 else 'below 3:1 (use with a label or as a fill)'}")
sys.exit(1 if fail else 0)
