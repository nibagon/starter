"""Train the YOLO-pose perception model on Modal.

    tar -C /path/to/yolo_full -cf /tmp/yolo_full.tar .
    modal volume put rc-yolo-data /tmp/yolo_full.tar /yolo_full.tar
    modal run --detach training/modal_yolo.py --model yolo11s-pose.pt --epochs 80
    modal volume get rc-yolo-runs /<run>/weights/best.pt .
"""
from __future__ import annotations

import modal

app = modal.App("rc-yolo-pose")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("torch==2.14.1", "torchvision==0.29.1", "ultralytics==8.4.216",
                 "opencv-contrib-python-headless==4.13.0.92")
)
data = modal.Volume.from_name("rc-yolo-data", create_if_missing=True)
runs = modal.Volume.from_name("rc-yolo-runs", create_if_missing=True)


@app.function(image=image, gpu="A100-40GB", cpu=16, memory=65536, timeout=6 * 3600,
              volumes={"/data": data, "/runs": runs})
def train(model: str = "yolo11s-pose.pt", epochs: int = 80, imgsz: int = 640, batch: int = 32,
          name: str = "run1", archive: str = "yolo_full.tar") -> dict:
    import json, subprocess
    from pathlib import Path
    from ultralytics import YOLO

    root = Path("/tmp/ds"); root.mkdir()
    subprocess.run(["tar", "-xf", f"/data/{archive}", "-C", str(root)], check=True)
    cfg = json.loads((root / "data.yaml").read_text()); cfg["path"] = str(root)
    (root / "data.yaml").write_text(json.dumps(cfg))
    result = YOLO(model).train(
        data=str(root / "data.yaml"), epochs=epochs, imgsz=imgsz, batch=batch, workers=12,
        project="/runs", name=name, exist_ok=True, fliplr=0.0, mosaic=1.0, degrees=0.0,
        hsv_h=0.02, hsv_s=0.5, hsv_v=0.4, patience=30, plots=True, close_mosaic=10)
    runs.commit()
    return {k: float(v) for k, v in (result.results_dict or {}).items()}


@app.local_entrypoint()
def main(model: str = "yolo11s-pose.pt", epochs: int = 80, imgsz: int = 640, batch: int = 32, name: str = "run1",
         archive: str = "yolo_full.tar"):
    print(train.remote(model=model, epochs=epochs, imgsz=imgsz, batch=batch, name=name, archive=archive))
