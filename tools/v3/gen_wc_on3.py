"""A washer onto a bolt standing on its head, where the BASE BOLT is at risk (knocked over or moved 3 cm: progress 0):
 s?  the bolt standing right beside the fixture: b = under the block's -y face, t = at the tray end (+y side),
     f = on the fixture's far side (+x); the washer in the public task's region
 wt  the washer at the tray end, the bolt in the public region (the carry crosses the fixture)
 cx, cy  washer and bolt as close as the engine accepts (no jitter), along x and along y, sides swapped by seed
 oy  a second standing bolt BETWEEN washer and bolt (in line along y), the washer goes on the named one
 ox  a second standing bolt right beside the target bolt (along x)

    python -X utf8 gen_wc_on3.py OUT_DIR
"""
import json
import math
import os
import sys

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
FULL = {"16": "m16x50", "24": "m24x70", "30": "m30x100"}
FOOT = {"b16": 0.03, "b24": 0.0425, "b30": 0.05935, "w16": 0.015, "w20": 0.0185, "w33": 0.03}
NUTS = [{"part": "nut_m12"}, {"part": "nut_m16"}]
J = 0.005
SHIFT = (0.066, 0.141)                      # task coordinates = world + this
FIX_X, FIX_Y = (0.479, 0.709), (-0.116, 0.134)   # the fixture's footprint, world, nominal pose
A = ((0.634, -0.291), (0.028, 0.018))       # the public two-part task's regions, world
B = ((0.634, -0.481), (0.028, 0.018))
PAIRS = [("33", "30"), ("33", "24"), ("20", "16"), ("16", "16")]
OTHER = {"30": "24", "24": "30", "16": "30"}     # the second bolt's size beside a target of this size
PLAIN = ["Put the washer on the standing bolt.", "Slip the washer over the standing bolt.",
         "Place the washer over the standing bolt so that it rests on the bolt's head.",
         "Drop the washer over the bolt.", "Put the washer on the bolt."]
n = 0


def spawn(region, yaw_jitter, pose):
    return {"xy": [round(v + s, 4) for v, s in zip(region[0], SHIFT)], "jitter": list(region[1]), "yaw_deg": 0,
            "yaw_jitter_deg": yaw_jitter, "pose": pose}


def bolt(pid, size, region):
    return {"id": pid, "part": "bolt_" + FULL[size], "spawn": spawn(region, 30, "standing")}


def washer(pid, size, region):
    return {"id": pid, "part": "washer_m" + size, "spawn": spawn(region, 30, "lying")}


def write(task_id, words, parts, decoys=(), swap=False):
    global n
    assert len(task_id) <= 32, task_id
    task = {"task_id": task_id, "kind": "tabletop", "visibility": "public", "instructions": words, "parts": parts,
            "goals": [{"part": "washer", "on": "bolt"}], "ordered": False, "clutter": NUTS}
    if decoys:
        task["decoys"] = list(decoys)
    if swap:
        task["spawn_swap"] = True
    json.dump(task, open(os.path.join(OUT, task_id + ".json"), "w", encoding="utf-8"), indent=1)
    n += 1


def beside(key, side):
    """The region right beside the fixture on one side, as near as the engine lets this part's region come."""
    off = FOOT[key] + 0.015 + J + 0.002
    if side == "b":
        return (0.594, FIX_Y[0] - off), (0.06, J)
    if side == "t":
        return (0.594, FIX_Y[1] + off), (0.06, J)
    return (FIX_X[1] + off, 0.009), (J, 0.06)                  # f: the far side


for w, b in PAIRS:
    for side in "btf":
        write(f"s{side}_{w}_on_{b}", PLAIN, [washer("washer", w, B if side == "b" else A), bolt("bolt", b, beside("b" + b, side))])
    write(f"wt_{w}_on_{b}", PLAIN, [washer("washer", w, beside("w" + w, "t")), bolt("bolt", b, B)])
    d = FOOT["w" + w] + FOOT["b" + b] + 0.0205
    Z = (0.0, 0.0)
    write(f"cx_{w}_on_{b}", PLAIN, [washer("washer", w, ((0.62 - d / 2, -0.30), Z)), bolt("bolt", b, ((0.62 + d / 2, -0.30), Z))], swap=True)
    write(f"cy_{w}_on_{b}", PLAIN, [washer("washer", w, ((0.62, -0.30 + d / 2), Z)), bolt("bolt", b, ((0.62, -0.30 - d / 2), Z))], swap=True)
    o = OTHER[b]
    word = "smaller" if int(b) < int(o) else "larger"
    words = [f"Put the washer on the {word} bolt.", f"Slip the washer over the {word} bolt.",
             f"Place the washer over the {word} bolt so that it rests on the bolt's head.", f"Drop the washer over the {word} bolt."]
    hy = math.hypot(J, J)
    y1 = -0.25 - (FOOT["w" + w] + FOOT["b" + o] + 2 * hy + 0.012)
    y2 = y1 - (FOOT["b" + o] + FOOT["b" + b] + 2 * hy + 0.012)
    write(f"oy_{w}_on_{b}_past_{o}", words,
          [washer("washer", w, ((0.634, -0.25), (J, J))), bolt("bolt", b, ((0.634, y2), (J, J))), bolt("other", o, ((0.634, y1), (J, J)))],
          decoys=[{"part": "other", "not_in": ["tray"]}])
    dx = FOOT["b" + o] + FOOT["b" + b] + 2 * hy + 0.012
    write(f"ox_{w}_on_{b}_by_{o}", words,
          [washer("washer", w, A), bolt("bolt", b, ((0.634 - dx / 2, -0.47), (J, J))), bolt("other", o, ((0.634 + dx / 2, -0.47), (J, J)))],
          decoys=[{"part": "other", "not_in": ["tray"]}])
print(n, "tasks in", OUT)
