"""Draw evaluate() samples: ground truth in red, predictions in green, into one contact sheet.

    modal volume get rc-vlm-runs /ft2/eval.json eval.json
    python training/vlm/draw_eval.py eval.json --data ./v1_local_copy --out sheet.jpg
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from vlm_common import parse


def draw(img: Image.Image, objs: list[dict], color: str) -> None:
    d = ImageDraw.Draw(img)
    for o in objs:
        d.rectangle(o["box"], outline=color, width=2)
        d.text((o["box"][0] + 2, o["box"][1] + 1), o["label"], fill=color)
        for k in ("point", "head", "tip"):
            if k in o:
                x, y = o[k]
                d.ellipse([x - 3, y - 3, x + 3, y + 3], outline=color, width=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("eval_json")
    ap.add_argument("--data", required=True, help="local copy of the dataset run folder (contains shard_*/)")
    ap.add_argument("--out", default="sheet.jpg")
    ap.add_argument("--n", type=int, default=8)
    a = ap.parse_args()
    samples = json.loads(Path(a.eval_json).read_text())["samples"][: a.n]
    tiles = []
    for s in samples:
        rel = Path(s["image"]).parts[-3:]  # shard_xxx/images/name.jpg
        img = Image.open(Path(a.data, *rel)).convert("RGB")
        draw(img, parse(s["gt"], *img.size), "red")
        draw(img, parse(s["pred"], *img.size), "lime")
        tiles.append(img)
    w, h = tiles[0].size
    cols = 2
    sheet = Image.new("RGB", (w * cols, h * ((len(tiles) + cols - 1) // cols)))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * w, (i // cols) * h))
    sheet.save(a.out, quality=90)
    print(a.out)


if __name__ == "__main__":
    main()
