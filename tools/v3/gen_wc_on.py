"""A washer onto a bolt standing on its head, with what the plain pack (h2_on) left out:
 a  a second bolt on the table (the washer goes on the named one), the second standing, lying or leaning;
 b  a second washer on the table (the named one goes on);
 c  the washer starting as close to the bolt as the engine allows (along x, along y);
 d  the washer, or the bolt, starting right under the block's -y face.

    python -X utf8 gen_wc_on.py OUT_DIR
"""
import json
import math
import os
import sys

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
FULL = {"16": "m16x50", "24": "m24x70", "30": "m30x100"}
FOOT = {"b16": 0.03, "b24": 0.0425, "b30": 0.05935, "w12": 0.012, "w16": 0.015, "w20": 0.0185, "w33": 0.03}
POSE = {"l": "lying", "n": "leaning", "s": "standing"}
NUTS = [{"part": "nut_m12"}, {"part": "nut_m16"}]
J = 0.005
FACE_Y = -0.116
SHIFT = (0.066, 0.141)  # task coordinates = world + this (the engine shifts the layout to the fixture)
A = ((0.634, -0.291), (0.028, 0.018))  # world coordinates from here on
B = ((0.634, -0.481), (0.028, 0.018))
C = ((0.44, -0.40), (0.02, 0.02))
n = 0


def bolt(pid, size, region, pose="s"):
    return {"id": pid, "part": "bolt_" + FULL[size],
            "spawn": {"xy": [round(v + s, 4) for v, s in zip(region[0], SHIFT)], "jitter": list(region[1]), "yaw_deg": 0,
                      "yaw_jitter_deg": 30, "pose": POSE[pose]}}


def washer(pid, size, region):
    return {"id": pid, "part": "washer_m" + size,
            "spawn": {"xy": [round(v + s, 4) for v, s in zip(region[0], SHIFT)], "jitter": list(region[1]), "yaw_deg": 0,
                      "yaw_jitter_deg": 30, "pose": "lying"}}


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


def strip(key):
    return (0.594, FACE_Y - FOOT[key] - 0.015 - J - 0.002), (0.06, J)


# a: a second bolt
for w, target, other in (("33", "24", "30"), ("33", "30", "24"), ("16", "16", "24"), ("20", "16", "30")):
    word = "smaller" if int(target) < int(other) else "larger"
    words = [f"Put the washer on the {word} bolt.", f"Slip the washer over the {word} bolt.",
             f"Place the washer over the {word} bolt so that it rests on the bolt's head.",
             f"Drop the washer over the {word} bolt."]
    for po in POSE:
        write(f"oa_{w}_on_{target}_by_{other}{po}", words,
              [washer("washer", w, A), bolt("bolt", target, B), bolt("other", other, C, po)],
              decoys=[{"part": "other", "not_in": ["tray"]}])
# b: a second washer
for w, other, b in (("16", "20", "16"), ("20", "16", "16"), ("16", "12", "16"), ("33", "20", "24"), ("33", "16", "30")):
    word = "smaller" if int(w) < int(other) else "larger"
    words = [f"Put the {word} washer on the standing bolt.", f"Slip the {word} washer over the standing bolt.",
             f"Put the {word} washer on the bolt.", f"Drop the {word} washer over the bolt."]
    write(f"ob_{w}_not_{other}_on_{b}", words,
          [washer("washer", w, A), bolt("bolt", b, B), washer("other", other, C)],
          decoys=[{"part": "other", "not_in": ["tray"]}])
PLAIN = ["Put the washer on the standing bolt.", "Slip the washer over the standing bolt.",
         "Place the washer over the standing bolt so that it rests on the bolt's head.",
         "Drop the washer over the bolt.", "Put the washer on the bolt."]
for w, b in (("16", "16"), ("20", "16"), ("33", "24"), ("33", "30")):
    d = FOOT["w" + w] + FOOT["b" + b] + 2 * math.hypot(J, J) + 0.012
    # c: close together
    write(f"ocx_{w}_on_{b}", PLAIN, [washer("washer", w, ((0.62 - d / 2, -0.30), (J, J))),
                                      bolt("bolt", b, ((0.62 + d / 2, -0.30), (J, J)))], swap=True)
    write(f"ocy_{w}_on_{b}", PLAIN, [washer("washer", w, ((0.62, -0.30 + d / 2), (J, J))),
                                      bolt("bolt", b, ((0.62, -0.30 - d / 2), (J, J)))], swap=True)
    # d: under the block's face
    write(f"odw_{w}_on_{b}", PLAIN, [washer("washer", w, strip("w" + w)), bolt("bolt", b, B)])
    write(f"odb_{w}_on_{b}", PLAIN, [washer("washer", w, B), bolt("bolt", b, strip("b" + b))])
print(n, "tasks in", OUT)
