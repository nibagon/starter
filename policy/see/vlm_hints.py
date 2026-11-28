"""Fastener hints from the fine-tuned SmolVLM2 object finder (weights folder `vlm_finder/`), same shape as YOLO's.

The model writes one line per visible object: `label box x0 y0 x1 y1 [point|head|tip x y]` in 0..999 image units.
Only fastener lines are used; the fixture, tray and seat lines are ignored here.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

PROMPT = "Detect the fixture, tray, holes, hex pockets, bolts, nuts and washers."
CONF = 0.9          # the finder gives no score; treat a named part as a confident detection


def parse(text: str, width: int, height: int) -> list[dict]:
    out = []
    for line in text.strip().splitlines():
        t = line.split()
        if len(t) < 6 or t[1] != "box":
            continue
        try:
            x0, y0, x1, y1 = (int(v) for v in t[2:6])
        except ValueError:
            continue
        box = np.array([x0 * width / 1000, y0 * height / 1000, x1 * width / 1000, y1 * height / 1000], float)
        if box[2] - box[0] >= 2 and box[3] - box[1] >= 2:
            out.append(dict(name=t[0], box=box))
    return out


class VlmHints:
    def __init__(self, path: Path, mode: str, classes: list[str]):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch, self.mode, self.classes = torch, mode, set(classes)
        cuda = torch.cuda.is_available()
        self.device = "cuda" if cuda else "cpu"
        self.dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if cuda else torch.float32
        self.proc = AutoProcessor.from_pretrained(str(path))
        self.proc.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(str(path), dtype=self.dtype).to(self.device).eval()
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
        self.prompt = self.proc.apply_chat_template(msgs, add_generation_prompt=True)

    def detect(self, images):
        """images: BGR uint8 arrays (as decoded by the perception) -> per view [dict(name, kind, conf, box)]."""
        from PIL import Image
        pil = [Image.fromarray(np.ascontiguousarray(im[:, :, ::-1])) for im in images]
        enc = self.proc(text=[self.prompt] * len(pil), images=[[p] for p in pil], return_tensors="pt", padding=True)
        enc = enc.to(self.device)
        enc["pixel_values"] = enc["pixel_values"].to(self.dtype)
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=400, do_sample=False)
        texts = self.proc.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        res = []
        for text, p in zip(texts, pil):
            res.append([dict(name=d["name"], kind=d["name"].split("_")[0], conf=CONF, box=d["box"])
                        for d in parse(text, p.width, p.height) if d["name"] in self.classes and d["name"] != "fixture"])
        return res
