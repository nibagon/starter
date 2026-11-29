"""Fine-tune the 14-class YOLO11s-pose detector (rc-modular-perception@806fd58) on the SimReady-hardware
renders already in rc-vlm-data/v1, keeping only public + random kit tasks (no guessed-hidden packs).

    modal run --detach modal_ft.py --epochs 15 --name ft1
"""
import modal

app = modal.App("rc-yolo-ft")
image = (modal.Image.debian_slim(python_version="3.12").apt_install("libgl1", "libglib2.0-0")
         .pip_install("torch==2.14.1", "torchvision==0.29.1", "ultralytics==8.4.216",
                      "opencv-contrib-python-headless==4.13.0.92"))
vlm = modal.Volume.from_name("rc-vlm-data")
data = modal.Volume.from_name("rc-yolo-data")
runs = modal.Volume.from_name("rc-yolo-runs", create_if_missing=True)
CLASSES = ["fixture", "bolt_m16x50", "bolt_m24x70", "bolt_m30x100", "nut_m12", "nut_m16", "nut_m20", "nut_m24",
           "nut_m30", "nut_m36", "washer_m12", "washer_m16", "washer_m20", "washer_m33"]


def convert(root, out):
    import json, os, collections
    from pathlib import Path
    stats = collections.Counter()
    for s in ("train", "val"):
        (out / "images" / s).mkdir(parents=True, exist_ok=True); (out / "labels" / s).mkdir(parents=True, exist_ok=True)
    for lf in sorted(Path(root).glob("shard_*/labels_*.jsonl")):
        for line in open(lf):
            r = json.loads(line)
            if "__" in r["task"]:          # guessed-hidden pack layouts: excluded
                stats["skip_pack"] += 1; continue
            W, H = r["width"], r["height"]
            rows = []
            for o in r["objects"]:
                if o["label"] not in CLASSES:
                    continue
                x0, y0, x1, y1 = o["box_px"]
                x0, x1 = max(0, x0), min(W, x1); y0, y1 = max(0, y0), min(H, y1)
                if x1 - x0 < 2 or y1 - y0 < 2:
                    continue
                kp = []
                for k in ("head", "tip"):
                    p = o.get(f"{k}_px")
                    kp += [p[0] / W, p[1] / H, 2] if p and 0 <= p[0] < W and 0 <= p[1] < H else [0, 0, 0]
                kp += [0, 0, 0] * 6
                rows.append(" ".join(str(v) if isinstance(v, int) else f"{v:.6f}" for v in
                                     [CLASSES.index(o["label"]), (x0 + x1) / 2 / W, (y0 + y1) / 2 / H,
                                      (x1 - x0) / W, (y1 - y0) / H] + kp))
                stats[o["label"]] += 1
            split = r["split"]; stem = f"{lf.parent.name}_{Path(r['image']).stem}"
            os.symlink(str(lf.parent / r["image"]), out / "images" / split / f"{stem}.jpg")
            (out / "labels" / split / f"{stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
            stats[f"img_{split}_{r['profile']}"] += 1
    (out / "data.yaml").write_text(json.dumps({"path": str(out), "train": "images/train", "val": "images/val",
        "kpt_shape": [8, 3], "flip_idx": list(range(8)), "names": dict(enumerate(CLASSES))}))
    return dict(stats)


@app.function(image=image, gpu="H100", cpu=16, memory=65536, timeout=4 * 3600,
              volumes={"/vlm": vlm, "/data": data, "/runs": runs})
def train(epochs: int = 15, name: str = "ft1", lr0: float = 0.002, batch: int = 32) -> dict:
    from pathlib import Path
    from ultralytics import YOLO
    stats = convert("/vlm/v1", Path("/tmp/ds")); print(stats, flush=True)
    base = YOLO("/data/base/best.pt")
    before = base.val(data="/tmp/ds/data.yaml", imgsz=640, batch=32, verbose=False, project="/tmp/v", name="base")
    print("base val", before.results_dict, flush=True)
    res = YOLO("/data/base/best.pt").train(
        data="/tmp/ds/data.yaml", epochs=epochs, imgsz=640, batch=batch, workers=12, project="/runs", name=name,
        exist_ok=True, optimizer="AdamW", lr0=lr0, warmup_epochs=1, fliplr=0.0, mosaic=1.0, degrees=0.0,
        hsv_h=0.02, hsv_s=0.5, hsv_v=0.4, close_mosaic=3, plots=False, patience=50)
    runs.commit()
    return {"stats": stats, "base": {k: float(v) for k, v in before.results_dict.items()},
            "ft": {k: float(v) for k, v in (res.results_dict or {}).items()}}


@app.local_entrypoint()
def main(epochs: int = 15, name: str = "ft1", lr0: float = 0.002):
    print(train.remote(epochs=epochs, name=name, lr0=lr0))
