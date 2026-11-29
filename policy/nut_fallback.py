import math

import numpy as np


def alternatives(s, part, seat, pose, fixture):
    T = part["T"]
    if abs(T[2, 2]) > 0.8:
        for k in (1, 2):
            t = T.copy()
            t[:3, :3] = T[:3, :3] @ s._rot_z(k * math.pi / 3)
            desc = {**part, "T": t}
            yield s.plan_grasp(desc, seat, pose, fixture), desc
        return
    axis, c, thick = T[:3, 2], T[:3, 3], part["thickness"]
    proud = max(0.006, thick - (seat["top_z"] - seat["floor_z"]) - 0.003) if seat["kind"] == "hex_pocket" else thick
    for tilt in (0., 0.35, -0.35, 0.7, -0.7):
        for k in range(6):
            m = T[:3, :3] @ s._rot_z(k * math.pi / 3)[:, 0]
            if not 0.3 < m[2] < 0.7:
                continue
            d = np.cross(axis, m)
            d = s._about(m, tilt) @ (d if d[2] < 0 else -d)
            if d[2] >= -0.2:
                continue
            side = -1 if np.cross(m, d) @ axis > 0 else 1
            p = c + axis * side * (thick / 2 - proud + s.kin.PAD_HALF_WIDTH) + d * 0.004
            g = s.Grasp(d, m, p, part["across_flats"], T, kind="nut on edge", retreat=0.06, flip_ok=True)
            g.up_sign = side
            yield g, part


def retry(s, arm, g, part, seat, job, fixture, others, world, log, hand):
    status = "failed: the grasp is out of reach"
    job["nut_alt"] = True
    log(f"nut fallback: checking other grasps at step {world.step()}")
    for other, desc in alternatives(s, part, seat, job.get("pose") or "", fixture):
        other.nut_alt = True
        status = yield from s.pick(arm, other, log, world.step, fixture, None, others)
        if status != "failed: the grasp is out of reach":
            hand[0] = other.open
            return status, other, desc
    log("nut fallback: no clear alternative")
    return status, g, part


def clear_approach(s, arm, g, way, q_above, q_pick, fixture, others):
    down = s.straight(q_above, s.kin.palm(q_pick))
    if down is None:
        return False
    points = [arm.target, *way, *down]
    return all(s.path_clear(a, b, fixture, command=g.open, others=others) > 0
               for a, b in zip(points, points[1:]))
