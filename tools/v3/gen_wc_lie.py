"""ONE bolt lying close to the block's -y face (h2_pose had it 10 cm and more away, h2_near had it standing):
to be stood on its head in the tray, or put in the tray. Three distances: as near as the engine lets the spawn
region come (the bolt's outline at least 15 mm off the fixture), 3 cm and 6 cm farther out.

    python -X utf8 gen_wc_lie.py OUT_DIR
"""
import json
import os
import sys

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
FULL = {"16": "m16x50", "24": "m24x70", "30": "m30x100"}
FOOT = {"16": 0.03, "24": 0.0425, "30": 0.05935}
NUTS = [{"part": "nut_m12"}, {"part": "nut_m16"}]
TRAY = ["Pick up the bolt and place it in the tray.", "Put the bolt in the tray.", "Move the bolt to the tray."]
STAND = ["Stand the bolt on its head in the tray.", "Put the bolt in the tray, standing on its head.",
         "Place the bolt upright on its head in the tray."]
J = 0.005
FACE_Y = -0.116
SHIFT = (0.066, 0.141)  # task coordinates = world + this
n = 0
for kind, pool, goal in (("s", STAND, {"seat": "tray", "pose": "standing"}), ("t", TRAY, {"seat": "tray"})):
    for size, full in FULL.items():
        for k, out in enumerate((0.0, 0.03, 0.06)):
            y = FACE_Y - FOOT[size] - 0.015 - J - 0.002 - out
            task_id = f"l{kind}_{size}_d{k}"
            task = {"task_id": task_id, "kind": "tabletop", "visibility": "public", "instructions": pool,
                    "parts": [{"id": "bolt", "part": "bolt_" + full,
                               "spawn": {"xy": [round(0.594 + SHIFT[0], 4), round(y + SHIFT[1], 4)], "jitter": [0.06, J],
                                         "yaw_deg": 0, "yaw_jitter_deg": 180, "pose": "lying"}}],
                    "goals": [{"part": "bolt", **goal}], "ordered": False, "clutter": NUTS}
            json.dump(task, open(os.path.join(OUT, task_id + ".json"), "w", encoding="utf-8"), indent=1)
            n += 1
print(n, "tasks in", OUT)
