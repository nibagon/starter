"""The arm's kinematics in plain numpy, from rcmj/arm_kin.json (read out of the organisers' model by
rcmj/extract_kin.py). Everything is in the robot BASE frame (UR base_link: the frame of proprio.ee_pos; the
table top is at z = -BASE_Z = -0.187).

The "palm" is the simulator's `gripperframe` site: +z the approach direction, +y along the finger opening.
The pads are 65 mm long along the approach and their far ends ("tips") reach 115 mm (open) to 138 mm (closed)
past the palm: `tip_reach(command)` and `clear_gap(command)` interpolate the measured table.
"""
import json
import math
import os

import numpy as np

_K = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "arm_kin.json")))
BASE_Z = float(_K["base_z_above_table"])
TABLE_Z = -BASE_Z
HOME_Q = np.array(_K["home_q"], float)
Q_LOW = np.array([c["range"][0] for c in _K["chain"]])
Q_HIGH = np.array([c["range"][1] for c in _K["chain"]])
_LINKS = [(np.array(c["T_parent_body"], float), np.array(c["axis"], float)) for c in _K["chain"]]
T_W3_PALM = np.array(_K["T_wrist3_palm"], float)
T_W3_CAM = np.array(_K["T_wrist3_wristcam_optical"], float)
T_PALM_CAM = np.linalg.inv(T_W3_PALM) @ T_W3_CAM
_PADS = sorted(_K["pad_boxes_by_command"], key=lambda r: r["command"])
_CMD = np.array([r["command"] for r in _PADS])
_GAP = np.array([r["clear_gap_m"] for r in _PADS])
_PADZ = np.array([0.5 * (r["left_centre"][2] + r["right_centre"][2]) for r in _PADS])
PAD_HALF_LEN = float(_K["pad_box_half_xyz_m"][1])   # along the approach
PAD_HALF_WIDTH = float(_K["pad_box_half_xyz_m"][0])  # across (palm x)
MAX_STEP = 0.05

# The real arm's safety configuration (the simulator ends the repetition on the first step outside it):
SAFE_X, SAFE_Y, SAFE_Z_MIN = (-0.50, 0.95), (-0.60, 0.45), -0.20     # box on every joint origin, base frame, metres
J1_RANGE = (float(HOME_Q[0]) - 1.5707963, float(HOME_Q[0]) + 1.5707963)
J3_RANGE = (-2.7925268, -0.5235988)                                   # -160 .. -30 degrees
FLANGE_STOP = 0.6                                                     # m/s at wrist 3's origin
JOINT_KEEP = 0.008                                                    # rad kept from the ends of the J1 and J3 ranges (0.46 deg)


def _rot(axis, angle):
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    C = 1.0 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def frames(q):
    """The six joint frames (4x4, in the base frame) after their own rotation."""
    out, T = [], np.eye(4)
    for (fixed, axis), angle in zip(_LINKS, q):
        T = T @ fixed
        R = np.eye(4)
        R[:3, :3] = _rot(axis, float(angle))
        T = T @ R
        out.append(T)
    return out


def flange(q):
    """The flange's position (wrist 3's origin, the point the tool speed limit applies to) in the base frame."""
    return frames(q)[-1][:3, 3]


def safety_margin(q):
    """How far a pose is inside the real arm's safety limits (metres; negative: outside) and which limit is nearest.
    A joint range counts as 2 cm at JOINT_KEEP from its end (the clearance checks keep 2 cm from a limit) and 0.5 m
    per radian from there, so that a pose a degree inside its range is usable and one at the end is not."""
    pts = np.array([f[:3, 3] for f in frames(q)])
    best = (float(pts[:, 2].min()) - SAFE_Z_MIN, "safety box, bottom")
    for value, name in ((float(pts[:, 0].min()) - SAFE_X[0], "safety box, back"), (SAFE_X[1] - float(pts[:, 0].max()), "safety box, front"),
                        (float(pts[:, 1].min()) - SAFE_Y[0], "safety box, right"), (SAFE_Y[1] - float(pts[:, 1].max()), "safety box, left"),
                        (0.02 + 0.5 * (min(float(q[0]) - J1_RANGE[0], J1_RANGE[1] - float(q[0])) - JOINT_KEEP), "shoulder pan range"),
                        (0.02 + 0.5 * (min(float(q[2]) - J3_RANGE[0], J3_RANGE[1] - float(q[2])) - JOINT_KEEP), "elbow range")):
        if value < best[0]:
            best = (value, name)
    return best


def palm(q):
    """4x4 pose of the palm in the base frame."""
    return frames(q)[-1] @ T_W3_PALM


def wrist_camera(q):
    """4x4 pose of the wrist camera's optical frame (x right, y down, z forward) in the base frame."""
    return frames(q)[-1] @ T_W3_CAM


def jacobian(q, point=None):
    """6x6 geometric Jacobian of the palm (linear over angular) at `point` (base frame; default the palm origin)."""
    fs = frames(q)
    p = (fs[-1] @ T_W3_PALM)[:3, 3] if point is None else np.asarray(point, float)
    J = np.zeros((6, 6))
    for i, (f, (_, axis)) in enumerate(zip(fs, _LINKS)):
        z = f[:3, :3] @ axis
        J[:3, i] = np.cross(z, p - f[:3, 3])
        J[3:, i] = z
    return J


def rot_log(R):
    """Rotation vector of a rotation matrix."""
    c = max(-1.0, min(1.0, 0.5 * (np.trace(R) - 1.0)))
    angle = math.acos(c)
    if angle < 1e-9:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if math.pi - angle < 1e-5:  # near a half turn: take the axis from the diagonal
        axis = np.sqrt(np.maximum(0.0, 0.5 * (np.diag(R) + 1.0)))
        k = int(np.argmax(axis))
        axis = np.sign(R[k] + R[:, k] + 1e-12) * axis if axis[k] > 0 else axis
        return angle * axis / (np.linalg.norm(axis) + 1e-12)
    return angle * w / (2.0 * math.sin(angle))


def pose_error(T_now, T_goal):
    """6-vector taking T_now to T_goal: position difference and rotation vector, both in the base frame."""
    return np.concatenate([T_goal[:3, 3] - T_now[:3, 3], rot_log(T_goal[:3, :3] @ T_now[:3, :3].T)])


def ik(T_goal, q0, iters=200, tol_pos=2e-4, tol_rot=2e-3, damping=0.05, weights=(1.0, 0.35)):
    """Damped least squares from q0. Returns (q, reached). Stays inside the joint limits."""
    q = np.array(q0, float)
    for _ in range(iters):
        err = pose_error(palm(q), T_goal)
        if np.linalg.norm(err[:3]) < tol_pos and np.linalg.norm(err[3:]) < tol_rot:
            return q, True
        J = jacobian(q)
        W = np.diag([weights[0]] * 3 + [weights[1]] * 3)
        A = W @ J
        dq = A.T @ np.linalg.solve(A @ A.T + damping ** 2 * np.eye(6), W @ err)
        scale = np.max(np.abs(dq)) / 0.3
        q = np.clip(q + dq / max(1.0, scale), Q_LOW, Q_HIGH)
    err = pose_error(palm(q), T_goal)
    return q, bool(np.linalg.norm(err[:3]) < 5 * tol_pos and np.linalg.norm(err[3:]) < 5 * tol_rot)


def clear_gap(command):
    """Free distance between the pad faces at a gripper command (0 closed .. 1 open), metres."""
    return float(np.interp(command, _CMD, _GAP))


def command_for_gap(gap):
    """Gripper command that leaves this free distance between the pads."""
    return float(np.clip(np.interp(gap, _GAP, _CMD), 0.0, 1.0))


def pad_centre_reach(command):
    """Distance from the palm origin along the approach to the middle of the pads."""
    return float(np.interp(command, _CMD, _PADZ))


def tip_reach(command):
    """Distance from the palm origin along the approach to the far end of the pads."""
    return pad_centre_reach(command) + PAD_HALF_LEN


def look(approach, opening):
    """Rotation whose z axis is `approach` and whose y axis is `opening` made perpendicular to it."""
    z = np.asarray(approach, float) / np.linalg.norm(approach)
    y = np.asarray(opening, float) - np.dot(opening, z) * z
    y /= np.linalg.norm(y)
    return np.column_stack([np.cross(y, z), y, z])


def pose(rotation, position):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rotation, position
    return T
