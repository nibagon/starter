# Reality Check policy

Looks once at step 0 (fixture pose, part poses and the job, from the three camera views, the three goal views, the instruction and the palm pose), then picks and places with a hand-written controller, one joint_delta per call.

- `policy/see`: perception (OpenCV, NumPy, SciPy; a small random forest marks part pixels)
- `policy/ctl`: kinematics, motion and the pick-and-place routines (NumPy)
- `policy/assets`: three JSON files from the organisers' pack (cell, fixture, fastener sizes)
- `policy/alt`: a second perception (the same pixel classifier, a detector's size votes, fits to the parts' meshes) with the controller version it was judged with, used for the tasks named in `policy/main.py`
- `policy/mesh`: the first perception with bolt and nut poses refined against the parts' meshes, used for the tasks named in `policy/main.py`
- Weights: `part_masks_v1/`, `dense_masks_v3/`, `yolo_pose/` in the model repository
