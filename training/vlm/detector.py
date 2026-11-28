"""Run the fine-tuned SmolVLM2 object finder on observation JPEGs (offline, loads from a local folder).

    det = VLMDetector("/weights/vlm_finder")
    objs = det.detect([obs_jpeg_wrist, obs_jpeg_left, obs_jpeg_right])
    # -> per image: [{"label": "bolt_m30x100", "box": [x0, y0, x1, y1], "head": (x, y), "tip": (x, y)}, ...] in pixels
"""
from __future__ import annotations

import io

from vlm_common import LONGEST_EDGE, PROMPT, messages, parse


class VLMDetector:
    def __init__(self, path: str, device: str | None = None, max_new_tokens: int = 400):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.proc = AutoProcessor.from_pretrained(path)
        self.proc.image_processor.size = {"longest_edge": LONGEST_EDGE}
        self.proc.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(path, dtype=self.dtype).to(self.device).eval()
        self.max_new_tokens = max_new_tokens

    def detect(self, jpegs: list[bytes], prompt: str = PROMPT) -> list[list[dict]]:
        from PIL import Image
        imgs = [Image.open(io.BytesIO(j)).convert("RGB") for j in jpegs]
        text = [self.proc.apply_chat_template(messages(prompt), add_generation_prompt=True)] * len(imgs)
        enc = self.proc(text=text, images=[[im] for im in imgs], return_tensors="pt", padding=True).to(self.device)
        enc["pixel_values"] = enc["pixel_values"].to(self.dtype)
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False)
        texts = self.proc.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return [parse(t, im.width, im.height) for t, im in zip(texts, imgs)]
