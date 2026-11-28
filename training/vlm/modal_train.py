"""Fine-tune SmolVLM2-500M (the VLM inside nibagon/rc-smolvla-base) as an object finder, on Modal.

Uses the judged image's torch/transformers versions so the saved model loads at judging time.

    modal run training/vlm/modal_train.py::train --run v1 --name ft1 --epochs 2
    modal run training/vlm/modal_train.py::train --run v1 --name ft2 --init ft1 --edge 1536 --vision-lr-scale 1 --epochs 3 --accum 2
    modal run training/vlm/modal_train.py::evaluate --run v1 --name ft1 --limit 300
"""
from __future__ import annotations

from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("torch==2.14.1", "torchvision==0.29.1", "transformers==5.22.2", "accelerate==1.16.0",
                 "safetensors==0.8.0", "tokenizers==0.23.3", "num2words==0.5.14", "huggingface_hub==1.33.0",
                 "pillow", "numpy")
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_file(HERE / "vlm_common.py", "/root/vlm_common.py")
)
app = modal.App("rc-vlm-train", image=image)
data = modal.Volume.from_name("rc-vlm-data", create_if_missing=True)
runs = modal.Volume.from_name("rc-vlm-runs", create_if_missing=True)
BASE_REPO, BASE_SUB = "nibagon/rc-smolvla-base", "smolvlm2"


def rows_for(run: str, split: str) -> list[dict]:
    import glob, json, os
    rows, seen = [], set()
    for f in sorted(glob.glob(f"/data/{run}/shard_*/labels_*.jsonl")):
        base = os.path.dirname(f)
        for line in open(f):
            r = json.loads(line)
            if r["split"] == split and r["image"] not in seen:
                seen.add(r["image"])
                r["path"] = os.path.join(base, r["image"])
                rows.append(r)
    return rows


def base_dir() -> str:
    from huggingface_hub import snapshot_download
    return str(Path(snapshot_download(BASE_REPO, allow_patterns=[f"{BASE_SUB}/*"])) / BASE_SUB)


def load(path: str, edge: int = 0):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from vlm_common import LONGEST_EDGE
    proc = AutoProcessor.from_pretrained(path)
    if edge or path.rstrip("/").endswith(BASE_SUB):
        proc.image_processor.size = {"longest_edge": edge or LONGEST_EDGE}
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.float32)
    return proc, model


@app.function(gpu="H100", cpu=16, memory=65536, timeout=8 * 3600, volumes={"/data": data, "/runs": runs})
def train(run: str = "v1", name: str = "ft1", epochs: float = 2.0, lr: float = 2e-5, batch: int = 16,
          max_steps: int = 0, init: str = "", edge: int = 0, vision_lr_scale: float = 0.25,
          accum: int = 1) -> dict:
    import math, time
    import torch
    from PIL import Image
    from vlm_common import messages

    data.reload()
    rows = rows_for(run, "train")
    print(f"{len(rows)} training images", flush=True)
    proc, model = load(f"/runs/{init}" if init else base_dir(), edge)
    print("image size", proc.image_processor.size, flush=True)
    model.cuda().train()
    model.config.use_cache = False
    tok = proc.tokenizer
    tok.padding_side = "right"

    def collate(batch_rows):
        imgs = [[Image.open(r["path"]).convert("RGB")] for r in batch_rows]
        full = [proc.apply_chat_template(messages(r["prompt"], r["target"])) for r in batch_rows]
        prompt = [proc.apply_chat_template(messages(r["prompt"]), add_generation_prompt=True) for r in batch_rows]
        enc = proc(text=full, images=imgs, return_tensors="pt", padding=True)
        penc = proc(text=prompt, images=imgs, return_tensors="pt", padding=True)
        labels = enc["input_ids"].clone()
        for i in range(len(batch_rows)):
            labels[i, : int(penc["attention_mask"][i].sum())] = -100
        labels[enc["attention_mask"] == 0] = -100
        enc["labels"] = labels
        return enc

    steps_per_epoch = len(rows) // batch
    total = max_steps or int(steps_per_epoch * epochs)
    vision = [p for n, p in model.named_parameters() if "vision" in n]
    rest = [p for n, p in model.named_parameters() if "vision" not in n]
    opt = torch.optim.AdamW([{"params": vision, "lr": lr * vision_lr_scale}, {"params": rest, "lr": lr}], weight_decay=0.01)
    warm = min(200, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, warm)) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total)))))
    loader = torch.utils.data.DataLoader(rows, batch_size=batch // accum, shuffle=True, drop_last=True, num_workers=14,
                                         collate_fn=collate, persistent_workers=True, prefetch_factor=4)
    t0, step = time.time(), 0

    def batches():
        while True:
            yield from loader

    it = batches()
    while step < total:
        for _ in range(accum):
            enc = {k: v.cuda() for k, v in next(it).items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**enc).loss
            (loss / accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        step += 1
        if step % 25 == 0 or step == 1:
            print(f"step {step}/{total} loss {loss.item():.4f} lr {sched.get_last_lr()[1]:.2e} "
                  f"{(time.time() - t0) / step:.2f}s/step", flush=True)
        if step % 1000 == 0 or step == total:
            out = f"/runs/{name}"
            model.save_pretrained(out, safe_serialization=True); proc.save_pretrained(out)
            runs.commit()
    return {"steps": step, "loss": float(loss.item()), "minutes": round((time.time() - t0) / 60, 1)}


HIT_PX = 10


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


@app.function(gpu="H100", cpu=8, memory=32768, timeout=3 * 3600, volumes={"/data": data, "/runs": runs})
def evaluate(run: str = "v1", name: str = "ft1", limit: int = 300, batch: int = 12) -> dict:
    import collections, json, time
    import numpy as np
    import torch
    from PIL import Image
    from vlm_common import messages, parse

    data.reload(); runs.reload()
    rows = rows_for(run, "val")[:limit]
    proc, model = load(f"/runs/{name}")
    model.to(torch.bfloat16).cuda().eval()
    proc.tokenizer.padding_side = "left"
    stats = collections.defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "pt_err": [], "hit": 0, "kind_hit": 0})

    def anchor(o):
        return o.get("point") or o.get("head") or ((o["box"][0] + o["box"][2]) / 2, (o["box"][1] + o["box"][3]) / 2)

    def near(g, cands):
        ga = anchor(g)
        return min((float(np.hypot(ga[0] - anchor(p)[0], ga[1] - anchor(p)[1])) for p in cands), default=1e9)
    t_gen, samples = 0.0, []
    for s in range(0, len(rows), batch):
        b = rows[s:s + batch]
        imgs = [[Image.open(r["path"]).convert("RGB")] for r in b]
        text = [proc.apply_chat_template(messages(r["prompt"]), add_generation_prompt=True) for r in b]
        enc = proc(text=text, images=imgs, return_tensors="pt", padding=True).to("cuda")
        enc["pixel_values"] = enc["pixel_values"].to(torch.bfloat16)
        t = time.time()
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=512, do_sample=False)
        t_gen += time.time() - t
        texts = proc.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for r, txt in zip(b, texts):
            W, H = r["width"], r["height"]
            pred, gt = parse(txt, W, H), parse(r["target"], W, H)
            if len(samples) < 24:
                samples.append({"image": r["path"], "pred": txt, "gt": r["target"]})
            used = set()
            for g in gt:
                kind = g["label"].split("_")[0]
                stats[g["label"]]["hit"] += near(g, [p for p in pred if p["label"] == g["label"]]) <= HIT_PX
                stats[g["label"]]["kind_hit"] += near(g, [p for p in pred if p["label"].split("_")[0] == kind]) <= HIT_PX
                best, bj = 0.0, -1
                for j, p in enumerate(pred):
                    if j not in used and p["label"] == g["label"]:
                        v = iou(p["box"], g["box"])
                        if v > best:
                            best, bj = v, j
                st = stats[g["label"]]
                if best >= 0.5:
                    used.add(bj); st["tp"] += 1
                    for k in ("point", "head", "tip"):
                        if k in g and k in pred[bj]:
                            st["pt_err"].append(float(np.hypot(g[k][0] - pred[bj][k][0], g[k][1] - pred[bj][k][1])))
                else:
                    st["fn"] += 1
            for j, p in enumerate(pred):
                if j not in used:
                    stats[p["label"]]["fp"] += 1
    table = {}
    for lab, st in sorted(stats.items()):
        tp, fp, fn = st["tp"], st["fp"], st["fn"]
        table[lab] = {"precision": round(tp / max(1, tp + fp), 3), "recall": round(tp / max(1, tp + fn), 3),
                      "n": tp + fn, f"point_hit@{HIT_PX}px": round(st["hit"] / max(1, tp + fn), 3),
                      f"kind_hit@{HIT_PX}px": round(st["kind_hit"] / max(1, tp + fn), 3), "median_point_err_px": round(float(np.median(st["pt_err"])), 1) if st["pt_err"] else None}
    tp = sum(s["tp"] for s in stats.values()); fp = sum(s["fp"] for s in stats.values()); fn = sum(s["fn"] for s in stats.values())
    res = {"images": len(rows), "precision": round(tp / max(1, tp + fp), 3), "recall": round(tp / max(1, tp + fn), 3),
           "gen_s_per_image": round(t_gen / max(1, len(rows)), 3), "per_label": table, "samples": samples}
    Path(f"/runs/{name}/eval.json").write_text(json.dumps(res, indent=1)); runs.commit()
    return res
