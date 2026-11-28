"""Step-zero perception with a learned detector.

Cameras: the wrist camera from the palm pose, the fixture from a CAD fit in the wrist views, then each tripod
camera registered against that fixture. Parts: a YOLO-pose model finds and classifies every fastener in all six
views (two keypoints each: bolt head and tip, or the top and bottom face centres of a nut or washer); detections
of one class are matched across views and triangulated. The plan comes from planner.py. The packet has the same
layout as official_perception's, so ControllerWorld and the controller read it unchanged.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .official_fixture import Camera, Fixture, fit_pose, register_side, rigid, wrist
from .official_grounding import seat_packets
from .official_parts import Catalogue, yaw_rot
from .official_perception import decode
from .planner import plan_jobs

CAMERAS = ("wrist", "left", "right")
CLASSES = ["fixture",
           "bolt_m16x50", "bolt_m24x70", "bolt_m30x100",
           "nut_m12", "nut_m16", "nut_m20", "nut_m24", "nut_m30", "nut_m36",
           "washer_m12", "washer_m16", "washer_m20", "washer_m33"]
RAY_GAP = 0.015            # two rays closer than this may be the same part
MERGE = 0.03               # single-view hypotheses within this of a triangulated part are the same part


def rays(camera: Camera, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t = camera.base_from_optical
    d = np.c_[(uv - camera.K[:2, 2]) / camera.K[[0, 1], [0, 1]], np.ones(len(uv))] @ t[:3, :3].T
    return np.repeat(t[None, :3, 3], len(uv), 0), d / np.linalg.norm(d, axis=1, keepdims=True)


def closest(o1, d1, o2, d2):
    """Midpoint and gap of the closest approach of two rays."""
    w, b = o1 - o2, d1 @ d2
    den = max(1 - b * b, 1e-9)
    s, t = (b * (d2 @ w) - (d1 @ w)) / den, ((d2 @ w) - b * (d1 @ w)) / den
    p, q = o1 + s * d1, o2 + t * d2
    return (p + q) / 2, float(np.linalg.norm(p - q)), min(s, t)


def triangulate(obs: list[tuple[Camera, np.ndarray]]) -> np.ndarray:
    """Least-squares point nearest to all rays."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for cam, uv in obs:
        o, d = rays(cam, uv[None])
        P = np.eye(3) - np.outer(d[0], d[0])
        A += P; b += P @ o[0]
    return np.linalg.solve(A, b)


def on_plane(camera: Camera, uv: np.ndarray, z: float) -> np.ndarray:
    o, d = rays(camera, uv[None])
    return o[0] + d[0] * (z - o[0, 2]) / d[0, 2]


class Detection:
    def __init__(self, view, cls, conf, box, kps, kconf):
        self.view, self.cls, self.conf, self.box = view, cls, conf, box
        self.kps, self.kconf = kps, kconf
        good = kconf > 0.5
        self.centre = kps[good].mean(0) if good.any() else np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])


class YoloPerception:
    def __init__(self, assets, weights):
        os.environ.setdefault("YOLO_CONFIG_DIR", "/scratch/ultralytics")
        os.environ.setdefault("YOLO_OFFLINE", "1")
        from ultralytics import YOLO
        assets, weights = Path(assets), Path(weights)
        self.fixture = Fixture(assets)
        self.catalogue = Catalogue(assets)
        self.model = YOLO(str(weights / "best.pt"), task="pose")
        setup = json.loads((weights / "goal_camera.json").read_text())
        self.goal_camera = Camera.with_fovy(np.array(setup["T_base_optical"]), setup["fovy_deg"])
        self.conf = float(os.environ.get("RC_YOLO_CONF", "0.35"))
        self.model.predict(np.zeros((360, 640, 3), np.uint8), verbose=False)  # warm up

    def observe(self, obs, *, budget_seconds=8.0):
        start = perf_counter()
        try:
            packet = self._observe(obs, start)
            json.dumps(packet, allow_nan=False)
            return packet
        except (ValueError, TypeError, KeyError, IndexError, ArithmeticError, np.linalg.LinAlgError, cv2.error) as exc:
            return dict(parts=[], goals=[], seats={}, unresolved=[f"observation unavailable ({type(exc).__name__}: {exc})"],
                        seconds=perf_counter() - start)

    # ------------------------------------------------------------------ detection
    def detect(self, images):
        out = []
        for view, r in enumerate(self.model.predict(images, conf=self.conf, verbose=False, imgsz=640)):
            dets = []
            if r.boxes is None or r.keypoints is None:
                out.append(dets); continue
            boxes, cls, conf = r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()
            kxy = r.keypoints.xy.cpu().numpy()
            kc = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else np.ones(kxy.shape[:2])
            for i in range(len(boxes)):
                dets.append(Detection(view % 3, CLASSES[cls[i]], float(conf[i]), boxes[i], kxy[i], kc[i]))
            out.append(dets)
        return out

    # ------------------------------------------------------------------ 3D
    def locate(self, dets: list[list[Detection]], cameras: list[Camera]) -> list[dict]:
        """Match one scene's detections across its three views and place each part in the base frame."""
        table = self.fixture.table
        flat = [d for view in dets for d in view if d.cls != "fixture"]
        cands = []
        for i, a in enumerate(flat):
            for b in flat[i + 1:]:
                if a.view == b.view or a.cls.split("_")[0] != b.cls.split("_")[0]:
                    continue
                oa, da = rays(cameras[a.view], a.centre[None]); ob, db = rays(cameras[b.view], b.centre[None])
                p, gap, depth = closest(oa[0], da[0], ob[0], db[0])
                if gap < RAY_GAP and depth > 0 and table - 0.01 < p[2] < table + 0.2:
                    cands.append((gap, a, b))
        cands.sort(key=lambda c: c[0])
        groups: list[list[Detection]] = []
        owner: dict[int, int] = {}
        for gap, a, b in cands:
            ga, gb = owner.get(id(a)), owner.get(id(b))
            if ga is None and gb is None:
                owner[id(a)] = owner[id(b)] = len(groups); groups.append([a, b])
            elif ga is not None and gb is None and all(d.view != b.view for d in groups[ga]):
                owner[id(b)] = ga; groups[ga].append(b)
            elif gb is not None and ga is None and all(d.view != a.view for d in groups[gb]):
                owner[id(a)] = gb; groups[gb].append(a)
        parts = [self._fit(g, cameras) for g in groups]
        for d in flat:   # seen in one view only: on the table plane
            if id(d) in owner or d.conf < 0.5:
                continue
            p = self._fit([d], cameras)
            if all(np.linalg.norm(p["pos"][:2] - q["pos"][:2]) > MERGE for q in parts):
                parts.append(p)
        return parts

    def _fit(self, group: list[Detection], cameras: list[Camera]) -> dict:
        votes: dict[str, float] = {}
        for d in group:
            votes[d.cls] = votes.get(d.cls, 0.0) + d.conf
        cat = max(votes, key=votes.get)
        spec = self.catalogue.specs[cat]
        kind = spec["kind"]
        kp = []
        for k in range(2):
            seen = [(cameras[d.view], d.kps[k]) for d in group if d.kconf[k] > 0.5]
            kp.append(triangulate(seen) if len(seen) >= 2 else None)
        if len(group) >= 2:
            centre = triangulate([(cameras[d.view], d.centre) for d in group])
        else:
            rest = self.fixture.table + (spec["diameter"] / 2 if kind == "bolt" else spec["thickness"] / 2)
            centre = on_plane(cameras[group[0].view], group[0].centre, rest)
        R, pos, margin = yaw_rot(0.0), centre, None
        if kind == "bolt":
            L, H = spec["length"], spec["head_height"]
            if kp[0] is not None and kp[1] is not None and np.linalg.norm(kp[0] - kp[1]) > 0.5 * L:
                axis = (kp[0] - kp[1]) / np.linalg.norm(kp[0] - kp[1])
                margin = float(np.linalg.norm(kp[0] - kp[1]))
            else:
                d = group[0]
                head = on_plane(cameras[d.view], d.kps[0], self.fixture.table + spec["diameter"] / 2)
                tip = on_plane(cameras[d.view], d.kps[1], self.fixture.table + spec["diameter"] / 2)
                axis = head - tip; axis[2] = 0.0
                axis = axis / max(np.linalg.norm(axis), 1e-6)
            if abs(axis[2]) < 0.35:   # lying: the shank rests on the table
                axis[2] = 0.0; axis /= np.linalg.norm(axis)
                centre = np.r_[centre[:2], self.fixture.table + spec["diameter"] / 2]
            z = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            y = np.cross(z, axis); y /= np.linalg.norm(y)
            R = np.c_[axis, y, np.cross(axis, y)]
            pos = centre
        else:
            if kp[0] is not None and kp[1] is not None:
                n = kp[0] - kp[1]
                if np.linalg.norm(n) > 0.3 * spec["thickness"] and abs(n[2]) / np.linalg.norm(n) < 0.6:
                    n[2] = 0.0; n /= np.linalg.norm(n)   # on edge: face normal horizontal
                    up = np.array([0, 0, 1.0])   # resting on a flat: one flat normal (local +x) points straight up
                    R = np.c_[up, np.cross(n, up), n]
                    pos = np.r_[centre[:2], self.fixture.table + spec["outer_diameter" if kind == "washer" else "across_flats"] / 2]
            if R[2, 2] > 0.9:
                pos = np.r_[centre[:2], self.fixture.table + spec["thickness"] / 2]
        return dict(kind=kind, catalogue=cat, pos=np.asarray(pos, float), rot=R, views=len(group),
                    score=float(np.mean([d.conf for d in group])), axis_margin=margin,
                    centres={d.view: d.centre.tolist() for d in group})

    # ------------------------------------------------------------------ packet
    def _observe(self, obs, start):
        if not np.all(np.isfinite(obs["proprio"]["ee_pos"])):
            raise ValueError("Invalid palm position")
        live = [decode(obs["images"][c]) for c in CAMERAS]
        goal = [decode(obs["goal"][c]) for c in CAMERAS]
        camera = wrist(obs["proprio"])
        fit = fit_pose(self.fixture, [live[0], goal[0]], [camera, self.goal_camera])
        if fit is None:
            return dict(parts=[], goals=[], seats={}, unresolved=["fixture unavailable"], seconds=perf_counter() - start)
        pose = fit["pose"]
        cameras = [camera]
        for i, n in enumerate(CAMERAS[1:], 1):
            estimated = register_side(self.fixture, live[i], self.fixture.cameras[n], pose)
            cameras.append(estimated if estimated is not None else self.fixture.cameras[n])
        goal_cameras = [self.goal_camera, *cameras[1:]]
        dets = self.detect(live + goal)
        parts = self.locate(dets[:3], cameras)
        goal_parts = self.locate(dets[3:], goal_cameras)
        parts.sort(key=lambda p: (p["kind"], p["catalogue"], float(p["pos"][0]), float(p["pos"][1])))
        packets = []
        for i, p in enumerate(parts):
            spec = self.catalogue.specs[p["catalogue"]]
            dims = {k: v for k, v in spec.items() if k in ("diameter", "length", "head_height", "across_flats", "thickness",
                                                          "hole", "outer_diameter", "size")}
            if p["kind"] == "washer":
                dims["hole"] = spec["inner_diameter"]
            R, pos = p["rot"], p["pos"]
            uncertain = [] if p["views"] >= 2 else ["position"]
            out = dict(id=f'{p["kind"]}_{i}', index=i, kind=p["kind"], catalogue=p["catalogue"], score=p["score"],
                       views=p["views"], dimensions=dims, T_base_part=rigid(R, pos).tolist(),
                       axis_base=R[:, 0 if p["kind"] == "bolt" else 2].tolist(),
                       confidence=dict(silhouette_iou=p["score"], axis_margin=p["axis_margin"]), uncertain=uncertain)
            if p["kind"] == "bolt":
                L, H = dims["length"], dims["head_height"]
                axis = R[:, 0]
                out["points_base"] = {k: (pos + x * axis).tolist() for k, x in
                                      (("tip", -(L + H) / 2), ("under_head", (L - H) / 2), ("head", L / 2))}
                if p["axis_margin"] is None:
                    uncertain.append("directed_axis")
            if p["kind"] == "nut":
                if abs(R[2, 2]) > 0.8:
                    uncertain.append("flat_yaw")
                else:
                    uncertain.append("face_normal_sign")
                    out["support_flat_index"] = 1
                    out["support_flat_normal_base"] = [0.0, 0.0, -1.0]
                    out["support_flat_normal_local"] = (-R[2]).tolist()
            if p["kind"] == "washer":
                uncertain.append("yaw_unobservable")
            packets.append(out)
        seats = seat_packets(self.fixture, pose)
        goals, missing = plan_jobs(obs.get("instruction", ""), packets, goal_parts, seats)
        return dict(T_base_fixture=rigid(yaw_rot(pose[2]), [*pose[:2], self.fixture.table]).tolist(),
                    fixture_median_px=fit["median_px"], parts=packets, seats=seats, goals=goals,
                    goal_scene=[dict(catalogue=g["catalogue"], pos=g["pos"].tolist(), views=g["views"]) for g in goal_parts],
                    unresolved=missing, budget_limited=False, seconds=perf_counter() - start)
