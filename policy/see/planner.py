"""Instruction + scene -> ordered jobs (part -> seat).

The instruction grammar is official_grounding.ground. Its visual evidence comes from the detected goal scene:
a part counts as moved when the goal views no longer show its catalogue type where it started, and a seat
counts as its destination when the goal views show a part of that type in the seat.
"""
from __future__ import annotations

import numpy as np

from .official_grounding import ground

NEAR_START = 0.025
IN_SEAT = 0.02


def _seat_holds(seat, pos):
    if seat["kind"] == "tray":
        c, (hx, hy), yaw = np.asarray(seat["centre_base"]), seat["tray_inner_half_xy"], seat["yaw_base"]
        d = pos[:2] - c[:2]
        x, y = np.cos(yaw) * d[0] + np.sin(yaw) * d[1], -np.sin(yaw) * d[0] + np.cos(yaw) * d[1]
        return abs(x) < hx + 0.01 and abs(y) < hy + 0.01
    return float(np.linalg.norm(pos[:2] - np.asarray(seat["centre_base"][:2]))) < IN_SEAT


def plan_jobs(instruction, packets, goal_parts, seats):
    parts = []
    for p in packets:
        T = np.asarray(p["T_base_part"])
        parts.append({**p, "pos": T[:3, 3], "rot": T[:3, :3], "refs": [0, 0, 0]})

    def moved(p):
        same = [g for g in goal_parts if g["catalogue"] == p["catalogue"]]
        return 0.0 if any(np.linalg.norm(g["pos"][:2] - p["pos"][:2]) < NEAR_START for g in same) else 1.0

    def seat_evidence(p, seat):
        same = [g for g in goal_parts if g["kind"] == p["kind"]]
        exact = [g for g in same if g["catalogue"] == p["catalogue"]]
        if any(_seat_holds(seat, g["pos"]) for g in exact):
            return 1.0
        return 0.6 if any(_seat_holds(seat, g["pos"]) for g in same) else 0.0

    plan, missing = ground(instruction, parts, seats, [None] * 3, [None] * 3, [None] * 3, [None] * 3,
                           moved=moved, seat_evidence=seat_evidence)
    index = {p["id"]: p["index"] for p in packets}
    for g in plan:
        g["part_index"] = index[g["part"]]
        g["on_index"] = index.get(g["on"])
    return plan, missing
