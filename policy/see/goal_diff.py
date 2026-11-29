"""Live-vs-goal change masks (RC_GOALDIFF, default 1): the side cameras see the goal scene from the same pose and light, so
pixels that differ mark parts that move. Inside each YOLO box, changed pixels the classifier left empty (mode 1), or
all changed pixels (mode 2), take YOLO's kind. Shadows (a uniform darkening of the goal pixel) are not changes."""
import cv2
import numpy as np
from .official_parts import KINDS

DIFF = 30
KERNEL = np.ones((3, 3), np.uint8)


def changed(live, goal):
    a, b = live.astype(np.float32), goal.astype(np.float32)
    big = np.abs(a - b).max(2) > DIFF
    r = (a + 1) / (b + 1)
    shadow = (r.max(2) < .9) & (r.max(2) - r.min(2) < .08)
    return cv2.morphologyEx(np.uint8(big & ~shadow), cv2.MORPH_OPEN, KERNEL)


def paint(live, goal, masks, detections, mode, views=(1, 2)):
    out = list(masks)
    for i in views:
        mask, dets = masks[i].copy(), detections[i]
        if not dets:
            continue
        ch = changed(live[i], goal[i]) > 0
        h, w = mask.shape
        for d in sorted(dets, key=lambda d: d["conf"]):
            x0, y0 = np.floor(d["box"][:2]).astype(int).clip(0, [w - 1, h - 1])
            x1, y1 = np.ceil(d["box"][2:]).astype(int).clip(1, [w, h])
            sub, c = mask[y0:y1, x0:x1], ch[y0:y1, x0:x1]
            take = c if mode == 2 else c & (sub == 0)
            sub[take] = KINDS.index(d["kind"]) + 1
        out[i] = mask
    return out
