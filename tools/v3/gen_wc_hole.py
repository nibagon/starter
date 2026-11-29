"""ONE bolt standing (POSE=lying: lying) right under the block's -y face, to go into its own hole: does the
grasp taken there (fingers along the face) still seat the bolt.

    python -X utf8 gen_wc_hole.py OUT_DIR
"""
import json
import os
import sys

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
POSE = os.environ.get("POSE", "standing")
FULL = {"16": "m16x50", "24": "m24x70", "30": "m30x100"}
FOOT = {"16": 0.03, "24": 0.0425, "30": 0.05935}
WORD = {"16": "smallest", "24": "middle", "30": "largest"}
J = 0.005
FACE_Y = -0.116
SHIFT = (0.066, 0.141)  # task coordinates = world + this
for size, full in FULL.items():
    for k, out in enumerate((0.0, 0.03)):
        y = FACE_Y - FOOT[size] - 0.015 - J - 0.002 - out
        task_id = f"{POSE[0]}h_{size}_d{k}"
        task = {"task_id": task_id, "kind": "tabletop", "visibility": "public",
                "instructions": [f"Insert the bolt into the {WORD[size]} hole.", f"Put the bolt in the {WORD[size]} hole."],
                "parts": [{"id": "bolt", "part": "bolt_" + full,
                           "spawn": {"xy": [round(0.594 + SHIFT[0], 4), round(y + SHIFT[1], 4)], "jitter": [0.06, J],
                                     "yaw_deg": 0, "yaw_jitter_deg": 180, "pose": POSE}}],
                "goals": [{"part": "bolt", "seat": "bore_m" + size}], "ordered": False,
                "clutter": [{"part": "nut_m12"}, {"part": "nut_m16"}]}
        json.dump(task, open(os.path.join(OUT, task_id + ".json"), "w", encoding="utf-8"), indent=1)
print(len(os.listdir(OUT)), "tasks in", OUT)
