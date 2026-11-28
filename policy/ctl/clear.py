"""How close the arm's own body comes to the table and to the fixture, from its joint angles.

The forearm, wrists, wrist mount, wrist camera and gripper base are spheres fixed to the joint frames
(rcmj/arm_kin.json "spheres", read out of the organisers' model by extract_body.py). The pads and the finger
links are not included: they go next to the work on purpose.

    clearance(q, fixture) -> metres of free space (negative: inside something), and which sphere is nearest
`fixture` is (x, y, yaw) of the fixture's own frame in the base frame, or None for the table alone.
"""
import json
import math
import os

import numpy as np

from . import kin

_K = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "arm_kin.json")))
_RAW = [s for s in _K["spheres"] if not s[5].startswith("gripper/base:")]   # the base's bounding sphere is far too big
_FRAME = np.array([s[0] for s in _RAW])
_LOCAL = np.array([[s[1], s[2], s[3], 1.0] for s in _RAW])
_RADIUS = np.array([s[4] for s in _RAW])
_NAME = [s[5] for s in _RAW]
# the arm against itself: the near links (shoulder, upper arm, forearm) against the far end (wrist 2, wrist 3, the
# wrist mount and camera, the hand and what it holds). Neighbouring links cannot meet and are not checked.
_NEAR = np.array([n.startswith(("shoulder", "upper_arm", "forearm")) for n in _NAME])
_FAR = np.array([f >= 4 for f in _FRAME]) & ~_NEAR
# the gripper's base as four smaller spheres in the palm frame (the body behind the palm: about 75 mm thick)
_PALM = np.array([[0.0, 0.0, -0.02, 1.0], [0.0, 0.03, -0.06, 1.0], [0.0, -0.03, -0.06, 1.0], [0.0, 0.0, -0.09, 1.0]])
_PALM_R = np.array([0.038, 0.04, 0.04, 0.045])
# the fixture's solid parts as boxes in its own frame (metres): the raised block and the tray taken as a slab to its wall top
BLOCK = (np.array([-0.026, -0.115, 0.0]), np.array([0.125, 0.115, 0.115]))
TRAY = (np.array([-0.125, -0.115, 0.0]), np.array([-0.026, 0.115, 0.022]))


def spheres(q):
    """(centres Nx3 in the base frame, radii N, names)."""
    fs = kin.frames(q)
    pts = np.array([(fs[f] @ p)[:3] for f, p in zip(_FRAME, _LOCAL)])
    palm = fs[-1] @ kin.T_W3_PALM
    extra = (palm @ _PALM.T).T[:, :3]
    return np.vstack([pts, extra]), np.concatenate([_RADIUS, _PALM_R]), _NAME + ["gripper base"] * len(_PALM)


def _box_distance(p, lo, hi):
    c, h = 0.5 * (lo + hi), 0.5 * (hi - lo)
    d = np.abs(p - c) - h
    outside = np.linalg.norm(np.maximum(d, 0.0), axis=1)
    inside = np.minimum(np.max(d, axis=1), 0.0)
    return outside + inside


def hand_spheres(command):
    """The pads and the finger links as spheres in the palm frame for a gripper command: (Nx4 homogeneous, radii)."""
    reach, half = kin.pad_centre_reach(command), 0.5 * kin.clear_gap(command) + 0.00375
    pts, radii = [], []
    for side in (-1.0, 1.0):
        for dz in (-0.022, 0.0, 0.022):
            pts.append([0.0, side * half, reach + dz, 1.0])
            radii.append(0.0145)
        pts.append([0.0, side * (half + 0.016), reach - 0.02, 1.0])      # the link that carries the pad, behind it
        radii.append(0.022)
        pts.append([0.0, side * (half + 0.016), reach - 0.06, 1.0])
        radii.append(0.024)
        pts.append([0.0, side * 0.055, 0.015, 1.0])                      # the knuckle beside the palm
        radii.append(0.025)
    return np.array(pts), np.array(radii)


def clearance(q, fixture=None, command=None, held=None, others=None):
    """Free space round the arm's body (metres; negative: inside something) and the name of the nearest piece.
    command: also check the pads and fingers at this gripper command. held: [(x, y, z, radius)] in the palm frame,
    a part in the hand. others: [(x, y, z, radius)] in the base frame, things standing about (other parts)."""
    pts, radii, names = spheres(q)
    names = list(names)
    if command is not None or held:
        palm = kin.palm(q)
        if command is not None:
            hp, hr = hand_spheres(command)
            pts, radii = np.vstack([pts, (palm @ hp.T).T[:, :3]]), np.concatenate([radii, hr])
            names += ["fingers"] * len(hr)
        if held:
            h = np.array([[x, y, z, 1.0] for x, y, z, _ in held])
            pts, radii = np.vstack([pts, (palm @ h.T).T[:, :3]]), np.concatenate([radii, [r for *_, r in held]])
            names += ["held part"] * len(held)
    free = pts[:, 2] - kin.TABLE_Z - radii
    n_body = len(_NAME)
    near = np.zeros(len(radii), bool)
    far = np.ones(len(radii), bool)
    near[:n_body], far[:n_body] = _NEAR, _FAR
    gaps = np.linalg.norm(pts[far][:, None, :] - pts[near][None, :, :], axis=2) - radii[far][:, None] - radii[near][None, :]
    free[far] = np.minimum(free[far], gaps.min(axis=1))
    if fixture is not None:
        x, y, yaw = fixture
        c, s = math.cos(yaw), math.sin(yaw)
        local = np.column_stack([c * (pts[:, 0] - x) + s * (pts[:, 1] - y), -s * (pts[:, 0] - x) + c * (pts[:, 1] - y), pts[:, 2] - kin.TABLE_Z])
        for lo, hi in (BLOCK, TRAY):
            free = np.minimum(free, _box_distance(local, lo, hi) - radii)
    if others:
        o = np.array(others, float)
        gaps = np.linalg.norm(pts[:, None, :] - o[None, :, :3], axis=2) - radii[:, None] - o[None, :, 3]
        free = np.minimum(free, gaps.min(axis=1))
    i = int(np.argmin(free))
    safe, limit = kin.safety_margin(q)                       # the real arm's safety box and joint ranges, 2 cm kept
    if safe - 0.02 < float(free[i]):
        return safe - 0.02, limit
    return float(free[i]), names[i]
