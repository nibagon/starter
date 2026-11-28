"""YOLO hints for the pixel-mask perception.

The learned detector says which fastener a blob is (kind and catalogue size); the pixel classifier still gives the
blob's outline, and the CAD fit in official_parts still decides pose and position. Per view:
  - a mask component under a confident detection gets the detector's kind as its class vote and, in mode "size",
    is fitted with that catalogue size only;
  - a detection with no mask component adds one: the classifier's foreground pixels inside its box, or the box.
Modes (RC_YOLO_HINTS): "size" (default), "vote" (kind only), "off".
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

from .official_parts import DIRS, KINDS

CLASSES = ["fixture",
           "bolt_m16x50", "bolt_m24x70", "bolt_m30x100",
           "nut_m12", "nut_m16", "nut_m20", "nut_m24", "nut_m30", "nut_m36",
           "washer_m12", "washer_m16", "washer_m20", "washer_m33"]
CONF = 0.40
COVER = 0.50        # share of a component's box that must lie inside the detection box
WEIGHT = 0.65       # detector share of the blended class vote


class YoloHints:
    def __init__(self, weights: Path, mode: str):
        os.environ.setdefault("YOLO_CONFIG_DIR", "/scratch/ultralytics")
        os.environ.setdefault("YOLO_OFFLINE", "1")
        from ultralytics import YOLO
        from .official_threads import bound_loaded_pools
        self._cpu_limits=bound_loaded_pools(cv2)
        self.mode = mode
        self.model = YOLO(str(Path(weights) / "best.pt"), task="pose")
        self.model.predict(np.zeros((360, 640, 3), np.uint8), verbose=False)

    def detect(self, images):
        out = []
        for r in self.model.predict(list(images), conf=CONF, verbose=False, imgsz=640):
            dets = []
            if r.boxes is not None:
                for box, c, p in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int),
                                     r.boxes.conf.cpu().numpy()):
                    if CLASSES[c] != "fixture":
                        dets.append(dict(name=CLASSES[c], kind=CLASSES[c].split("_")[0], conf=float(p), box=box))
            out.append(dets)
        return out


class BothHints:
    def __init__(self, a, b):
        self.a, self.b, self.mode = a, b, a.mode

    def detect(self, images):
        return [x + y for x, y in zip(self.a.detect(images), self.b.detect(images))]


def load(weights_root: Path):
    """RC_DETECTOR: "yolo" (default), "vlm" (SmolVLM2 finder in vlm_finder/) or "both"."""
    mode = os.environ.get("RC_YOLO_HINTS", "size")
    detector = os.environ.get("RC_DETECTOR", "yolo")
    path = Path(weights_root) / "yolo_pose"
    vlm_path = Path(weights_root) / "vlm_finder"
    if mode == "off":
        return None
    yolo = vlm = None
    try:
        if detector in ("yolo", "both") and (path / "best.pt").is_file():
            yolo = YoloHints(path, mode)
        if detector in ("vlm", "both") and (vlm_path / "config.json").is_file():
            from .vlm_hints import VlmHints
            vlm = VlmHints(vlm_path, mode, CLASSES)
    except ImportError as exc:
        print(f"[rc] detector unavailable ({type(exc).__name__})", flush=True)
    hints = BothHints(yolo, vlm) if yolo and vlm else (yolo or vlm)
    if hints is not None:
        print(f"[rc] loaded: {detector} hints (mode {mode})", flush=True)
    return hints


def _cover(item_box, det_box):
    x0, y0 = np.maximum(item_box[:2], det_box[:2])
    x1, y1 = np.minimum(item_box[2:], det_box[2:])
    inter = max(0., x1 - x0) * max(0., y1 - y0)
    area = max(1., float((item_box[2] - item_box[0]) * (item_box[3] - item_box[1])))
    return inter / area


def _component(mask, box):
    x0, y0 = np.floor(box[:2]).astype(int).clip(0, [639, 359])
    x1, y1 = np.ceil(box[2:]).astype(int).clip(1, [640, 360])
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    local = np.uint8(mask[y0:y1, x0:x1] > 0)
    contour = None
    if np.count_nonzero(local) >= 12:
        found = cv2.findContours(local, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        best = max(found, key=cv2.contourArea)
        if cv2.contourArea(best) >= 12:
            contour = best[:, 0] + [x0, y0]
    if contour is None:
        contour = np.array([[x0, y0], [x1 - 1, y0], [x1 - 1, y1 - 1], [x0, y1 - 1]])
    lo, hi = contour.min(0), contour.max(0) + 1
    area = int(max(cv2.contourArea(contour.astype(np.float32)), 1))
    return dict(uv=contour.mean(0), box=np.r_[lo, hi], area=area, contour=contour,
                support=(contour @ DIRS.T).max(0), span=float(np.linalg.norm(hi - lo)))


def apply(lists, masks, detections, mode):
    """Edit the per-view component lists in place."""
    for items, mask, dets in zip(lists, masks, detections):
        claimed = set()
        for item in items:
            best, score = None, 0.
            for k, d in enumerate(dets):
                coverage = _cover(item["box"], d["box"])
                s = coverage * d["conf"]
                if coverage >= COVER and s > score:
                    best, score = k, s
            if best is None:
                continue
            claimed.add(best)
            d = dets[best]
            item["vote"] = (1 - WEIGHT) * np.asarray(item["vote"]) + WEIGHT * np.eye(len(KINDS))[KINDS.index(d["kind"])]
            if mode == "size":
                item["only"] = (d["kind"], d["name"])
        for k, d in enumerate(dets):
            if k in claimed or d["conf"] < 0.5:
                continue
            item = _component(mask, d["box"])
            if item is None:
                continue
            item["vote"] = np.eye(len(KINDS))[KINDS.index(d["kind"])]
            item["yolo_added"] = True
            if mode == "size":
                item["only"] = (d["kind"], d["name"])
            items.append(item)
    return lists
