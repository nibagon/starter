"""One bolt, one fixed start pose, tray-themed goal: which (size, start pose, goal) scores nothing, and how often.

    python -X utf8 gen_h2_pose_pack.py OUT_DIR
"""
import json
import os
import sys

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
P1 = {"xy": [0.72, -0.22], "jitter": [0.06, 0.06]}                # bolt_to_tray's region
NUTS = [{"part": "nut_m12"}, {"part": "nut_m16"}, {"part": "nut_m20"}, {"part": "nut_m24"}]
FULL = {"m16": "m16x50", "m24": "m24x70", "m30": "m30x100"}
TRAY = ["Pick up the bolt and place it in the tray.", "Put the bolt in the tray.", "Drop the bolt into the tray.",
        "Move the bolt to the tray.", "Place the bolt in the tray.", "Set the bolt down in the tray.",
        "Carry the bolt over to the tray.", "The bolt belongs in the tray."]
STAND = ["Stand the bolt on its head in the tray.", "Put the bolt in the tray, standing on its head.",
         "Place the bolt upright on its head in the tray.", "Pick up the bolt and stand it on its head in the tray.",
         "Set the bolt on its head in the tray.", "Move the bolt to the tray and stand it on its head.",
         "Carry the bolt over to the tray and stand it on its head.", "Stand the bolt upright in the tray."]
for kind, pool, goal in (("stand", STAND, {"seat": "tray", "pose": "standing"}), ("tray", TRAY, {"seat": "tray"})):
    for size, full in FULL.items():
        for pose in ("lying", "leaning", "standing"):
            task_id = f"f_{kind}_{size}_{pose}"
            task = {"task_id": task_id, "kind": "tabletop", "visibility": "public", "instructions": pool,
                    "parts": [{"id": "bolt", "part": "bolt_" + full,
                               "spawn": {**P1, "yaw_deg": 0, "yaw_jitter_deg": 180, "pose": pose}}],
                    "goals": [{"part": "bolt", **goal}], "ordered": False, "clutter": NUTS}
            json.dump(task, open(os.path.join(OUT, task_id + ".json"), "w", encoding="utf-8"), indent=1)
print(len(os.listdir(OUT)), "tasks in", OUT)
