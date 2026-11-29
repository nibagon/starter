"""Two bolts, FIXED start poses, as close as the engine allows; the named one is to be stood on its head in the tray
(or, KIND=tray, put in it), the other must stay out of the tray. One task per (goal size+pose, other size+pose).

Layout: both not leaning -> a pair along x (DIR=y: along y) at the least distance the engine accepts;
one leaning -> the other sits in a strip right under the block's -y face (where the leaning one is);
both leaning -> both on the face (the engine keeps them 1 cm apart).

    python -X utf8 gen_wc_two.py OUT_DIR
"""
import json
import math
import os
import sys

OUT = sys.argv[1]
KIND = os.environ.get("KIND", "stand")
DIR = os.environ.get("DIR", "x")
os.makedirs(OUT, exist_ok=True)
FULL = {"16": "m16x50", "24": "m24x70", "30": "m30x100"}
FOOT = {"16": 0.03, "24": 0.0425, "30": 0.05935}
POSE = {"l": "lying", "n": "leaning", "s": "standing"}
WASHERS = [{"part": "washer_m12"}, {"part": "washer_m16"}, {"part": "washer_m20"}]
TRAY = ["Pick up the {b} and place it in the tray.", "Put the {b} in the tray.", "Drop the {b} into the tray.",
        "Move the {b} to the tray.", "Place the {b} in the tray.", "Set the {b} down in the tray."]
STAND = ["Stand the {b} on its head in the tray.", "Put the {b} in the tray, standing on its head.",
         "Place the {b} upright on its head in the tray.", "Pick up the {b} and stand it on its head in the tray.",
         "Set the {b} on its head in the tray.", "Move the {b} to the tray and stand it on its head."]
J = 0.005
FACE_Y = -0.116
SHIFT = (0.066, 0.141)  # task coordinates = world + this (the engine shifts the layout to the fixture)


def part(pid, size, xy, jitter, pose):
    return {"id": pid, "part": "bolt_" + FULL[size],
            "spawn": {"xy": [round(xy[0] + SHIFT[0], 4), round(xy[1] + SHIFT[1], 4)], "jitter": list(jitter), "yaw_deg": 0,
                      "yaw_jitter_deg": 180, "pose": POSE[pose]}}


def strip(size):
    """A strip right under the block's -y face: as near as the engine lets this part's region come."""
    return (0.594, FACE_Y - FOOT[size] - 0.015 - J - 0.002), (0.06, J)


n = 0
for a in FULL:
    for b in FULL:
        if a == b:
            continue
        for pa in POSE:
            for pb in POSE:
                swap = False
                if pa == "n" and pb == "n":
                    ra, rb = ((0.50, -0.32), (0.01, 0.01)), ((0.72, -0.32), (0.01, 0.01))
                elif pa == "n":
                    ra, rb = ((0.60, -0.42), (0.01, 0.01)), strip(b)
                elif pb == "n":
                    ra, rb = strip(a), ((0.60, -0.42), (0.01, 0.01))
                else:
                    d = FOOT[a] + FOOT[b] + 2 * math.hypot(J, J) + 0.012
                    if DIR == "x":
                        ra, rb = ((0.62 - d / 2, -0.26), (J, J)), ((0.62 + d / 2, -0.26), (J, J))
                    else:
                        ra, rb = ((0.62, -0.30 + d / 2), (J, J)), ((0.62, -0.30 - d / 2), (J, J))
                    swap = True
                word = "smaller" if int(a) < int(b) else "larger"
                pool = STAND if KIND == "stand" else TRAY
                goal = {"seat": "tray", "pose": "standing"} if KIND == "stand" else {"seat": "tray"}
                task_id = f"t{KIND[0]}{DIR}_{a}{pa}_{b}{pb}"
                task = {"task_id": task_id, "kind": "tabletop", "visibility": "public",
                        "instructions": [t.format(b=word + " bolt") for t in pool],
                        "parts": [part("goal", a, *ra, pa), part("other", b, *rb, pb)],
                        "goals": [{"part": "goal", **goal}], "ordered": False,
                        "decoys": [{"part": "other", "not_in": ["tray"]}], "clutter": WASHERS}
                if swap:
                    task["spawn_swap"] = True
                json.dump(task, open(os.path.join(OUT, task_id + ".json"), "w", encoding="utf-8"), indent=1)
                n += 1
print(n, "tasks in", OUT)
