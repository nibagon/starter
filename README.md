# Reality Check policy

Looks once at step 0 (fixture pose, part poses and the job, from the three camera views, the three goal views, the instruction and the palm pose), then picks and places with a hand-written controller, one joint_delta per call.

- `policy/see`: perception (OpenCV, NumPy, SciPy; a small random forest marks part pixels)
- `policy/ctl`: kinematics, motion and the pick-and-place routines (NumPy)
- `policy/assets`: three JSON files from the organisers' pack (cell, fixture, fastener sizes)
- Weights: `part_masks_v1/` in the model repository
