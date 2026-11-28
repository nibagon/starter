"""Render labelled perception data from the Reality Check engine (run inside the rc-engine image).

Each episode gives 6 images (3 current views at the start pose, 3 goal views) with YOLO-pose labels:
one box per visible part or fixture, 8 keypoints each (x, y, visibility), classes in CLASSES.

    PYTHONPATH=/app MUJOCO_GL=osmesa python gen_data.py --out /tmp/yolo --episodes 200 --workers 6
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import random
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

CLASSES = ["fixture",
           "bolt_m16x50", "bolt_m24x70", "bolt_m30x100",
           "nut_m12", "nut_m16", "nut_m20", "nut_m24", "nut_m30", "nut_m36",
           "washer_m12", "washer_m16", "washer_m20", "washer_m33"]
NUM_KPT = 8
CAMS = ("wrist", "left", "right")
W, H = 640, 360
SEATS = {"bolt_m16x50": "bore_m16", "bolt_m24x70": "bore_m24", "bolt_m30x100": "bore_m30",
         "nut_m24": "hex_m24", "nut_m30": "hex_m30", "nut_m36": "hex_m36"}
SPAWNS = [([0.70, -0.15], [0.045, 0.028]), ([0.70, -0.34], [0.045, 0.028]), ([0.87, -0.07], [0.03, 0.04])]


def random_task(rng: random.Random, idx: int) -> dict:
    n = rng.choice([1, 2, 2, 3])
    names = rng.sample(CLASSES[1:], n)
    parts, goals = [], []
    for i, (name, (xy, jit)) in enumerate(zip(names, rng.sample(SPAWNS, n))):
        spawn = {"xy": xy, "jitter": jit, "yaw_deg": rng.uniform(-180, 180), "yaw_jitter_deg": 30}
        if name.startswith("nut"):
            spawn["pose"] = {"lying": 7, "on_edge": 3}
        elif name.startswith("bolt"):
            spawn["pose"] = {"lying": 7, "standing": 3}
        parts.append({"id": f"p{i}", "part": name, "spawn": spawn})
        goals.append({"part": f"p{i}", "seat": SEATS.get(name, "tray")})
    return {"task_id": f"gen_{idx}", "kind": "tabletop", "visibility": "public",
            "instruction": "Put the parts away.", "parts": parts, "goals": goals,
            "clutter": [{"part": "washer_m12"}, {"part": "washer_m16"}, {"part": "nut_m16"}, {"part": "nut_m20"}]}


def box_corners(m, d, g):
    s, R, c = m.geom_size[g], d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
    return np.array([c + R @ (np.array([a, b, e]) * s) for a in (-1, 1) for b in (-1, 1) for e in (-1, 1)])


def fixture_keypoints(m, d):
    """4 top corners of the base plate + 4 extreme top corners of the block, in world coordinates."""
    ids = [g for g in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("fixture_box_")]
    base = box_corners(m, d, ids[0]); base = base[base[:, 2] > base[:, 2].mean()]
    allc = np.vstack([box_corners(m, d, g) for g in ids])
    top = allc[allc[:, 2] > allc[:, 2].max() - 1e-4]
    cxy = top[:, :2].mean(0)
    def extreme(P, n):
        ang = np.arctan2(P[:, 1] - cxy[1], P[:, 0] - cxy[0])
        out = []
        for k in range(n):  # one corner per quadrant around the centre, ordered by angle in the fixture frame
            sel = P[(np.mod(ang - FIX_YAW[0] + math.pi / 4 - k * math.pi / 2, 2 * math.pi) < math.pi / 2)]
            out.append(sel[np.argmax(np.linalg.norm(sel[:, :2] - cxy, axis=1))] if len(sel) else P[0] * np.nan)
        return out
    return np.array(extreme(base, 4) + extreme(top, 4))


FIX_YAW = [0.0]


def part_keypoints(env, name, data):
    pos, rot = env.part_pose(name, data)
    cat = env._parts[name].part.part_id
    if cat.startswith("bolt"):
        bp = env.bolt_points(name, data)
        return [bp["head"], bp["tip"]]
    t = env._parts[name].part.thickness if hasattr(env._parts[name].part, "thickness") else 0.01
    axis = rot[:, 2] * (1 if rot[2, 2] >= 0 else -1)
    return [pos + axis * t / 2, pos - axis * t / 2]


def cam_project(m, d, cam, P):
    i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam)
    pos, R = d.cam_xpos[i], d.cam_xmat[i].reshape(3, 3)
    f = (H / 2) / math.tan(math.radians(m.cam_fovy[i]) / 2)
    q = (np.asarray(P) - pos) @ R
    z = -q[:, 2]
    return np.c_[W / 2 + f * q[:, 0] / z, H / 2 - f * q[:, 1] / z], z


def render_all(env, data, renderer, cam):
    renderer.update_scene(data, camera=cam)
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
    rgb = renderer.render().copy()
    renderer.enable_depth_rendering(); renderer.update_scene(data, camera=cam); depth = renderer.render().copy()
    renderer.disable_depth_rendering()
    renderer.enable_segmentation_rendering(); renderer.update_scene(data, camera=cam); seg = renderer.render().copy()
    renderer.disable_segmentation_rendering()
    return rgb, depth, seg


def label_view(env, data, renderer, cam, owner):
    m = env.model
    rgb, depth, seg = render_all(env, data, renderer, cam)
    geom_ids = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
    lines = []
    objects = [("fixture", "fixture", fixture_keypoints(m, data))]
    for name in env.part_body:
        if np.linalg.norm(data.xpos[env.part_body[name]][:2]) > 5:  # inactive clutter parked off-table
            continue
        cat = env._parts[name].part.part_id
        if cat in CLASSES:
            objects.append((name, cat, np.array(part_keypoints(env, name, data))))
    for name, cat, kp in objects:
        mask = np.isin(geom_ids, owner.get(name, []))
        if mask.sum() < (200 if name == "fixture" else 15):
            continue
        ys, xs = np.nonzero(mask)
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        uv, z = cam_project(m, data, cam, np.nan_to_num(kp))
        row = [CLASSES.index(cat), (x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H]
        for k in range(NUM_KPT):
            if k < len(kp) and np.isfinite(kp[k]).all() and z[k] > 0 and 0 <= uv[k, 0] < W and 0 <= uv[k, 1] < H:
                dz = depth[int(uv[k, 1]), int(uv[k, 0])]
                vis = 2 if dz > z[k] - 0.012 else 1
                row += [uv[k, 0] / W, uv[k, 1] / H, vis]
            else:
                row += [0.0, 0.0, 0]
        lines.append(" ".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in row))
    return rgb, lines


def owners(env):
    m = env.model
    body_part = {b: n for n, b in env.part_body.items()}
    out: dict[str, list[int]] = {}
    for g in range(m.ngeom):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if name.startswith("fixture_"):
            out.setdefault("fixture", []).append(g)
        elif int(m.geom_bodyid[g]) in body_part:
            out.setdefault(body_part[int(m.geom_bodyid[g])], []).append(g)
    return out


def worker(args):
    wid, jobs, out = args
    from rc_engine.tasks.tabletop import TabletopEnv, TableTask
    current, env, renderer, stats = None, None, None, [0, 0]
    for job in jobs:  # jobs are sorted by task: keep one engine at a time, or memory grows per task
        key = job["task"] if isinstance(job["task"], str) else job["task"]["task_id"]
        try:
            if key != current:
                if renderer is not None:
                    renderer.close()
                env = renderer = None
                current = key
                task = job["task"] if isinstance(job["task"], str) else TableTask.from_json(job["task"], default_visibility="public")
                env = TabletopEnv(task); env.render = False
                renderer = mujoco.Renderer(env.model, H, W)
            env.reset(job["seed"])
            FIX_YAW[0] = env.fixture_pose.yaw
            own = owners(env)
            for scene, data in (("cur", env.data), ("goal", env._goal_data)):
                mujoco.mj_forward(env.model, data)
                for cam in CAMS:
                    rgb, lines = label_view(env, data, renderer, cam, own)
                    stem = f"{key}_s{job['seed']}_{scene}_{cam}"
                    Image.fromarray(rgb).save(out / "images" / job["split"] / f"{stem}.jpg", quality=90)
                    (out / "labels" / job["split"] / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            stats[0] += 1
        except Exception as exc:  # noqa: BLE001 - skip scenes the engine rejects
            stats[1] += 1
            print(f"[w{wid}] skip {key} seed {job['seed']}: {type(exc).__name__}: {exc}", flush=True)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--random-tasks", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--public-share", type=float, default=0.3)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    for s in ("train", "val"):
        (a.out / "images" / s).mkdir(parents=True, exist_ok=True); (a.out / "labels" / s).mkdir(parents=True, exist_ok=True)
    from rc_engine.tasks.tabletop import TableTask
    tasks, i = ["bolt_and_nut_to_fixture", "bolt_to_tray"], 0
    while len(tasks) < 2 + a.random_tasks:
        t = random_task(rng, a.seed * 1000 + i); i += 1
        try:
            TableTask.from_json(t, default_visibility="public")
            tasks.append(t)
        except ValueError:
            continue
    jobs = []
    for e in range(a.episodes):
        t = rng.choice(tasks[:2]) if rng.random() < a.public_share else rng.choice(tasks[2:])
        jobs.append({"task": t, "seed": a.seed * 100000 + e, "split": "val" if e % 10 == 0 else "train"})
    jobs.sort(key=lambda j: j["task"] if isinstance(j["task"], str) else j["task"]["task_id"])
    chunks = [(i, jobs[i::a.workers], a.out) for i in range(a.workers)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.map(worker, chunks)
    print("episodes ok/skipped:", [sum(r[0] for r in res), sum(r[1] for r in res)])
    kpt_flip = [0, 1, 2, 3, 4, 5, 6, 7]
    (a.out / "data.yaml").write_text(json.dumps({
        "path": ".", "train": "images/train", "val": "images/val", "kpt_shape": [NUM_KPT, 3],
        "flip_idx": kpt_flip, "names": {i: c for i, c in enumerate(CLASSES)}}, indent=1))


if __name__ == "__main__":
    main()
