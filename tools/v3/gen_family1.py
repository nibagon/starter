"""Starts in which a large clutter part lies against a lying M30 bolt, found from the engine's own draw (no policy,
no pictures):  python -X utf8 gen_family1.py [--seeds 0-1499] [--within 0.008] [--out family1_seeds.txt]

Task wa_f_stand_m30_lying of my pack packs_b/wa_stand, profile eval at the limits. For every seed the layout is drawn
as the engine draws it (`_draw_episode`), and the free gap between each clutter part's outline (a disc) and the
bolt's outline (shank: capsule of the shank's radius from tip to under-head; head: disc of its corner radius) is
taken. Kept: seeds with a nut_m36, nut_m30 or washer_m33 within `within` of the bolt. Listed per start: seed, the
clutter part, the gap in mm, which end of the bolt it lies at (how far along the axis from the bolt's middle, mm,
+ toward the head), and whether a grasp from straight above across the shank between its middle and its head has
room for the pads (the two strips 15-40 mm either side of the axis, 27 mm long, clear of every clutter outline).
"""
import argparse
import math
import sys

ENGINE = "D:/Hackathon/20261128RealityCheck/organiser_pack/contestant_pack_1128b/reality-check-practice/engine"
sys.path.insert(0, ENGINE)

import numpy as np

from rc_engine.packs import load_packs
from rc_engine.tasks import builtin_catalog

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", default="0-1499")
ap.add_argument("--within", type=float, default=0.008)
ap.add_argument("--task", default="wa_f_stand_m30_lying")
ap.add_argument("--out", default="D:/Hackathon/rcsim/wp_acc/family1_seeds.txt")
ap.add_argument("--large", default="nut_m36,nut_m30,washer_m33")
args = ap.parse_args()
a, _, b = args.seeds.partition("-")
seeds = range(int(a), int(b or a) + 1)
catalog = builtin_catalog()
load_packs("D:/Hackathon/rcsim/mj/packs_b/wa_stand", catalog)
env = catalog.make(args.task)
env.render = False
env.reset(0, {"profile": "eval"})
tp = env.task.parts[0]
part = tp.part
L, H = part.length, part.head_height
tip, under, head_end = -(L + H) / 2, -(L + H) / 2 + L, (L + H) / 2
r_shank, r_head = part.diameter / 2, part.across_flats / math.sqrt(3.0)
large = set(args.large.split(","))


def radius(p):
    return 0.5 * (p.outer_diameter if p.shape == "washer" else p.across_flats / 0.866)


def bolt_gap(c, xy, axis, r):
    """Free gap (m) between a disc of radius r at c and the lying bolt, and where along the axis the nearest point is."""
    rel = np.asarray(c) - np.asarray(xy)
    t = float(rel @ axis)
    lat = float(abs(rel @ np.array([-axis[1], axis[0]])))
    ts = min(max(t, tip), under)
    d_shank = math.hypot(t - ts, lat) - r_shank
    th = min(max(t, under), head_end)
    d_head = math.hypot(t - th, lat) - r_head
    return (d_shank - r, ts) if d_shank < d_head else (d_head - r, th)


def pads_room(xy, axis, clutter):
    """The most room (m) the pads of a grasp from above between the bolt's middle and its head can have from every
    clutter outline: best over the grasp's place along the axis."""
    n = np.array([-axis[1], axis[0]])
    best = -9.0
    for xg in np.arange(0.0135, under - 0.0135 + 1e-9, 0.003):
        room = 9.0
        for c, r in clutter:
            rel = np.asarray(c) - np.asarray(xy)
            t, lat = float(rel @ axis) - xg, float(rel @ n)
            for side in (-1.0, 1.0):                          # a strip 27 mm along the axis, from 15 to 40 mm off it
                dx = max(abs(t) - 0.0135, 0.0)
                dy = max(0.015 - side * lat, side * lat - 0.040, 0.0)
                room = min(room, math.hypot(dx, dy) - r)
        best = max(best, room)
    return best


rows, drawn = [], 0
for seed in seeds:
    try:
        ep, layout = env._draw_episode(seed, "eval")
    except Exception as exc:
        continue
    drawn += 1
    st = layout[tp.name]
    if st.pose != "lying":
        continue
    axis = np.array([math.cos(st.yaw), math.sin(st.yaw)])
    clutter = [(np.asarray(xy, float), radius(env._parts[n].part), env._parts[n].part.part_id) for n, (xy, _yaw) in ep.clutter_pose.items()]
    near = []
    for c, r, pid in clutter:
        gap, where = bolt_gap(c, st.xy, axis, r)
        if pid in large and gap < args.within:
            near.append((gap, pid, where))
    if near:
        near.sort()
        room = pads_room(st.xy, axis, [(c, r) for c, r, _ in clutter])
        rows.append((seed, near, room, st.xy, math.degrees(st.yaw), ep.fixture, len(clutter)))
with open(args.out, "w", encoding="utf-8") as f:
    f.write(f"# task {args.task}, pack D:/Hackathon/rcsim/mj/packs_b/wa_stand, --profile eval; {drawn} seeds drawn, {len(rows)} with a large clutter part ({', '.join(sorted(large))}) within {args.within * 1000:.0f} mm of the lying bolt\n")
    f.write("# task seed | clutter part: gap mm @ place along the bolt's axis from its middle in mm (+ toward the head; tip -59.5, under-head +40.5, head end +59.5) | room for the pads of a from-above grasp between middle and head, mm | bolt xy, heading deg | fixture x, y, yaw deg\n")
    for seed, near, room, xy, yaw, fix, n in rows:
        f.write(f"{args.task} {seed} | " + "; ".join(f"{pid}: {gap * 1000:+.1f} @ {where * 1000:+.0f}" for gap, pid, where in near)
                + f" | {room * 1000:+.1f} | ({xy[0]:.3f}, {xy[1]:.3f}), {yaw:+.0f} | ({fix.x:.3f}, {fix.y:.3f}), {math.degrees(fix.yaw):+.0f}\n")
print(f"{drawn} seeds drawn; {len(rows)} starts with a large clutter part within {args.within * 1000:.0f} mm of the lying M30 ({100.0 * len(rows) / max(1, drawn):.1f} %); written to {args.out}")
print("first seeds:", ",".join(str(r[0]) for r in rows[:60]))
at_shank = sum(1 for r in rows if r[1][0][2] < under - 0.001)
print(f"nearest large part at the shank: {at_shank}, at the head: {len(rows) - at_shank}; a from-above grasp between middle and head has at least 2 mm of room for the pads in {sum(1 for r in rows if r[2] > 0.002)} of {len(rows)}")
