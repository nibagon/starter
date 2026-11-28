"""Shared by training, evaluation and the policy: prompt, text format and its parser."""
from __future__ import annotations

PROMPT = "Detect the fixture, tray, holes, hex pockets, bolts, nuts and washers."
LONGEST_EDGE = 1024  # 640x360 frames -> 1024x576: 2x2 tiles of 512 + the global view (5 x 64 image tokens)


def messages(prompt: str, target: str | None = None) -> list[dict]:
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    if target is not None:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": target}]})
    return msgs


def parse(text: str, width: int = 1000, height: int = 1000) -> list[dict]:
    """'label box x0 y0 x1 y1 [key x y]...' lines -> [{label, box, key: (x, y)}] in pixels of width x height."""
    out = []
    for line in text.strip().splitlines():
        t = line.split()
        if len(t) < 6 or t[1] != "box":
            continue
        try:
            x0, y0, x1, y1 = (int(v) for v in t[2:6])
            obj = {"label": t[0], "box": [x0 * width / 1000, y0 * height / 1000, x1 * width / 1000, y1 * height / 1000]}
            i = 6
            while i + 2 < len(t):
                obj[t[i]] = (int(t[i + 1]) * width / 1000, int(t[i + 2]) * height / 1000)
                i += 3
        except ValueError:
            continue
        out.append(obj)
    return out
