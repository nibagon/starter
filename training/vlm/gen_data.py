"""Render labelled detection data for the SmolVLM2 object finder from the Reality Check engine.

Each episode gives 6 images (wrist/left/right at the start, and the 3 goal views), rendered exactly as the
policy receives them (rooms, lights, tints, camera jitter from the variation profile). Every image gets a
text target listing the visible objects with boxes in 0..999 image coordinates:

    fixture box x0 y0 x1 y1
    tray box ...
    bore_m16 box ... point x y            (seat: box of the mouth, point = mouth centre)
    bolt_m30x100 box ... head x y tip x y
    nut_m30 box ... point x y

Run with the engine on PYTHONPATH (and MUJOCO_GL=osmesa or egl):

    python training/vlm/gen_data.py --out /tmp/vlm --packs training/vlm/packs --episodes 40 --workers 4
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

CAMS = ("wrist", "left", "right")
PARTS = ["bolt_m16x50", "bolt_m24x70", "bolt_m30x100",
         "nut_m12", "nut_m16", "nut_m20", "nut_m24", "nut_m30", "nut_m36",
         "washer_m12", "washer_m16", "washer_m20", "washer_m33"]
SEAT_IDS = ["bore_m16", "bore_m24", "bore_m30", "hex_m24", "hex_m30", "hex_m36"]
LABELS = ["fixture", "tray", *SEAT_IDS, *PARTS]
from vlm_common import PROMPT  # noqa: E402
SEAT_FOR = {"bolt_m16x50": "bore_m16", "bolt_m24x70": "bore_m24", "bolt_m30x100": "bore_m30",
            "nut_m24": "hex_m24", "nut_m30": "hex_m30", "nut_m36": "hex_m36"}
SPAWNS = [([0.70, -0.15], [0.045, 0.028]), ([0.70, -0.34], [0.045, 0.028]), ([0.87, -0.07], [0.03, 0.04])]
MIN_PART_PX, MIN_FIXTURE_PX = 15, 200


def random_task(rng: random.Random, idx: int) -> dict:
    """A random 1-3 part tabletop task (every kit part, every start pose), for wider part coverage."""
    n = rng.choice([1, 2, 2, 3])
    names = rng.sample(PARTS, n)
    parts, goals = [], []
    for i, (name, (xy, jit)) in enumerate(zip(names, rng.sample(SPAWNS, n))):
        spawn = {"xy": xy, "jitter": jit, "yaw_deg": rng.uniform(-180, 180), "yaw_jitter_deg": 30}
        if name.startswith("nut"):
            spawn["pose"] = {"lying": 7, "on_edge": 3}
        elif name.startswith("bolt"):
            spawn["pose"] = {"lying": 6, "standing": 2, "leaning": 2}
        parts.append({"id": f"p{i}", "part": name, "spawn": spawn})
        goals.append({"part": f"p{i}", "seat": SEAT_FOR.get(name, "tray")})
    clutter = [{"part": p} for p in rng.sample([p for p in PARTS if p not in names and not p.startswith("bolt")], 4)]
    return {"task_id": f"gen_{idx}", "kind": "tabletop", "visibility": "public",
            "instruction": "Put the parts away.", "parts": parts, "goals": goals, "clutter": clutter}


# ------------------------------------------------------------------ geometry

def cam_project(m, d, cam: str, P: np.ndarray, W: int, H: int) -> tuple[np.ndarray, np.ndarray]:
    i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam)
    pos, R = d.cam_xpos[i], d.cam_xmat[i].reshape(3, 3)
    f = (H / 2) / math.tan(math.radians(m.cam_fovy[i]) / 2)
    q = (np.atleast_2d(P) - pos) @ R
    z = -q[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = np.c_[W / 2 + f * q[:, 0] / z, H / 2 - f * q[:, 1] / z]
    return uv, z


def visible(uv, z, depth, W, H, tol=0.012) -> np.ndarray:
    ok = (z > 0) & np.isfinite(uv).all(1) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    out = np.zeros(len(z), bool)
    for k in np.nonzero(ok)[0]:
        out[k] = depth[int(uv[k, 1]), int(uv[k, 0])] > z[k] - tol
    return out


def q(v: float, n: int) -> int:
    return int(np.clip(round(v / n * 1000), 0, 999))


def fmt_box(x0, y0, x1, y1, W, H) -> str:
    return f"box {q(x0, W)} {q(y0, H)} {q(x1, W)} {q(y1, H)}"


def fmt_pt(name, uv, W, H) -> str:
    return f"{name} {q(uv[0], W)} {q(uv[1], H)}"


def owners(env) -> dict[str, list[int]]:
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


def depth_seg(renderer, data, cam):
    renderer.enable_depth_rendering(); renderer.update_scene(data, camera=cam); depth = renderer.render().copy()
    renderer.disable_depth_rendering()
    renderer.enable_segmentation_rendering(); renderer.update_scene(data, camera=cam); seg = renderer.render().copy()
    renderer.disable_segmentation_rendering()
    return depth, seg


def seat_ring(seat, n=16) -> np.ndarray:
    r = seat.diameter / 2 if seat.kind == "hole_vertical" else seat.across_flats / math.sqrt(3)
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.c_[seat.xy[0] + r * np.cos(a), seat.xy[1] + r * np.sin(a), np.full(n, seat.top_z)]


def tray_corners(seat) -> np.ndarray:
    hx, hy = seat.half
    pts = []
    for z in (seat.top_z, seat.floor_z):
        for lx, ly in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)):
            xy = seat.pose.to_world((0, 0)) * 0 + np.array(seat.xy) + np.array(
                [math.cos(seat.yaw) * lx - math.sin(seat.yaw) * ly, math.sin(seat.yaw) * lx + math.cos(seat.yaw) * ly])
            pts.append([xy[0], xy[1], z])
    return np.array(pts)


def part_points(env, name, data) -> dict[str, np.ndarray]:
    part = env._parts[name].part
    if part.part_id.startswith("bolt"):
        bp = env.bolt_points(name, data)
        return {"head": np.asarray(bp["head"]), "tip": np.asarray(bp["tip"])}
    pos, _rot = env.part_pose(name, data)
    return {"point": np.asarray(pos)}


def label_view(env, data, renderer, cam, own, W, H) -> tuple[list[str], list[dict]]:
    m = env.model
    depth, seg = depth_seg(renderer, data, cam)
    geom_ids = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
    lines, objs = [], []

    def mask_box(geoms, min_px):
        mask = np.isin(geom_ids, geoms)
        if mask.sum() < min_px:
            return None
        ys, xs = np.nonzero(mask)
        return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1

    b = mask_box(own.get("fixture", []), MIN_FIXTURE_PX)
    if b is not None:
        lines.append("fixture " + fmt_box(*b, W, H)); objs.append({"label": "fixture", "box_px": [int(v) for v in b]})
    tray = env.seats.get("tray")
    if tray is not None and b is not None:
        uv, z = cam_project(m, data, cam, tray_corners(tray), W, H)
        vis = visible(uv[:4], z[:4], depth, W, H, tol=0.02)
        if vis.sum() >= 2 and (z > 0).all():
            x0, y0 = np.clip(uv.min(0), 0, [W, H]); x1, y1 = np.clip(uv.max(0), 0, [W, H])
            if x1 - x0 > 4 and y1 - y0 > 4:
                lines.append("tray " + fmt_box(x0, y0, x1, y1, W, H))
                objs.append({"label": "tray", "box_px": [float(x0), float(y0), float(x1), float(y1)]})
    for sid in SEAT_IDS:
        seat = env.seats.get(sid)
        if seat is None or b is None:
            continue
        ring = seat_ring(seat)
        centre = np.array([[seat.xy[0], seat.xy[1], seat.top_z]])
        uv, z = cam_project(m, data, cam, np.vstack([centre, ring]), W, H)
        vis = visible(uv, z, depth, W, H, tol=0.01)
        if not vis[1:].mean() >= 0.5:
            continue
        x0, y0 = uv[1:].min(0); x1, y1 = uv[1:].max(0)
        lines.append(f"{sid} " + fmt_box(x0, y0, x1, y1, W, H) + " " + fmt_pt("point", uv[0], W, H))
        objs.append({"label": sid, "box_px": [float(x0), float(y0), float(x1), float(y1)], "point_px": uv[0].tolist(),
                     "world": centre[0].tolist()})
    parts = []
    for name in env.part_body:
        if np.linalg.norm(data.xpos[env.part_body[name]][:2]) > 5:
            continue
        cat = env._parts[name].part.part_id
        if cat not in PARTS:
            continue
        bb = mask_box(own.get(name, []), MIN_PART_PX)
        if bb is None:
            continue
        pts = part_points(env, name, data)
        parts.append((bb[0], name, cat, bb, pts))
    for _x, name, cat, bb, pts in sorted(parts, key=lambda t: (t[0], t[1])):
        text = f"{cat} " + fmt_box(*bb, W, H)
        obj = {"label": cat, "name": name, "box_px": [int(v) for v in bb], "world": {}}
        for k, P in pts.items():
            uv, z = cam_project(m, data, cam, P, W, H)
            obj["world"][k] = P.tolist()
            if z[0] > 0 and 0 <= uv[0, 0] < W and 0 <= uv[0, 1] < H:
                text += " " + fmt_pt(k, uv[0], W, H)
                obj[f"{k}_px"] = uv[0].tolist()
        lines.append(text); objs.append(obj)
    return lines, objs


# ------------------------------------------------------------------ workers

def load_task(job):
    from rc_engine.tasks.tabletop import TableTask
    src = job["task"]
    if isinstance(src, str) and src.endswith(".json"):
        path = Path(src)
        return TableTask.from_pack(json.loads(path.read_text()), path.parent)
    if isinstance(src, dict):
        return TableTask.from_json(src, default_visibility="public")
    return src


def worker(args):
    wid, jobs, out, eval_profile = args
    from rc_engine.tasks import variation
    from rc_engine.tasks.tabletop import TabletopEnv
    if eval_profile:
        variation.load_eval_profile(eval_profile)
    current = env = None
    renderers: dict[int, mujoco.Renderer] = {}
    ok = bad = 0
    rows = []
    for job in jobs:
        try:
            if job["key"] != current:
                if env is not None:
                    env.close()
                for r in renderers.values():
                    r.close()
                renderers.clear()
                env = TabletopEnv(load_task(job))
                env.render = True
                current = job["key"]
            obs = env.reset(job["seed"], {"profile": job["profile"]})
            goal = env.episode_goal.frames()
            own = owners(env)
            for scene, data, frames in (("cur", env.data, obs.images), ("goal", env._goal_data, goal)):
                for cam in CAMS:
                    rgb = np.asarray(frames[cam])
                    H, W = rgb.shape[:2]
                    key = (id(env.model), W, H)
                    if key not in renderers:
                        renderers[key] = mujoco.Renderer(env.model, H, W)
                    lines, objs = label_view(env, data, renderers[key], cam, own, W, H)
                    stem = f"{job['key']}_s{job['seed']}_{job['profile']}_{scene}_{cam}"
                    Image.fromarray(rgb).save(out / "images" / f"{stem}.jpg", quality=90)
                    rows.append({"image": f"images/{stem}.jpg", "split": job["split"], "task": job["key"],
                                 "seed": job["seed"], "profile": job["profile"], "scene": scene, "camera": cam,
                                 "width": W, "height": H, "prompt": PROMPT, "target": "\n".join(lines), "objects": objs})
            ok += 1
        except Exception as exc:  # noqa: BLE001 - skip scenes the engine rejects
            bad += 1
            print(f"[w{wid}] skip {job['key']} seed {job['seed']}: {type(exc).__name__}: {exc}", flush=True)
    with open(out / f"labels_w{wid}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return ok, bad


def build_jobs(packs: Path | None, episodes: int, random_tasks: int, seed: int, eval_share: float,
               val_every: int) -> list[dict]:
    from rc_engine.tasks.tabletop import TableTask
    rng = random.Random(seed)
    sources: list = [("bolt_and_nut_to_fixture", "bolt_and_nut_to_fixture"), ("bolt_to_tray", "bolt_to_tray")]
    if packs is not None:
        for p in sorted(packs.glob("*/*.json")):
            sources.append((f"{p.parent.name}__{p.stem}", str(p)))
    i = 0
    while sum(1 for k, _ in sources if k.startswith("gen_")) < random_tasks:
        t = random_task(rng, seed * 1000 + i); i += 1
        try:
            TableTask.from_json(t, default_visibility="public")
            sources.append((t["task_id"], t))
        except ValueError:
            continue
    jobs = []
    for e in range(episodes):
        key, src = sources[e % len(sources)] if e < len(sources) else rng.choice(sources)
        jobs.append({"key": key, "task": src, "seed": seed * 100000 + e,
                     "profile": "eval" if rng.random() < eval_share else "public",
                     "split": "val" if e % val_every == 0 else "train"})
    jobs.sort(key=lambda j: j["key"])
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--packs", type=Path, default=None, help="directory of <pack>/<task>.json files")
    ap.add_argument("--eval-profile", default="", help="pack dir holding profiles/eval.json (wider variation)")
    ap.add_argument("--eval-share", type=float, default=0.5)
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--random-tasks", type=int, default=60)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-every", type=int, default=10)
    ap.add_argument("--shard", default="0/1", help="i/n: only this worker shard of the job list")
    a = ap.parse_args()
    (a.out / "images").mkdir(parents=True, exist_ok=True)
    share = a.eval_share if a.eval_profile else 0.0
    jobs = build_jobs(a.packs, a.episodes, a.random_tasks, a.seed, share, a.val_every)
    si, sn = (int(v) for v in a.shard.split("/"))
    keys = sorted({j["key"] for j in jobs})
    mine = set(keys[si::sn])
    jobs = [j for j in jobs if j["key"] in mine]
    chunks = [(f"{si}_{w}", [j for j in jobs if hash(j["key"]) % a.workers == w], a.out, a.eval_profile)
              for w in range(a.workers)]
    if a.workers == 1:
        res = [worker(chunks[0])]
    else:
        with mp.get_context("spawn").Pool(a.workers) as pool:
            res = pool.map(worker, chunks)
    print("episodes ok/skipped:", sum(r[0] for r in res), sum(r[1] for r in res), flush=True)


if __name__ == "__main__":
    main()
