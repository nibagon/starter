"""Refine poses against projected catalogue meshes in the calibrated first-look images."""
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .official_nut_pose import rotation
from .official_parts import view_pixels

SCALE = 2          # crop raster upsampling
SHIFT = 3          # sub-pixel bits for cv2 fills


class NutMesh:
    def __init__(self, path):
        with np.load(path) as d:
            self.v, self.f = d["v"].astype(float), d["f"]
        a, b, c = (self.v[self.f[:, i]] for i in range(3))
        n = np.cross(b - a, c - a)
        self.n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        self.centre = (a + b + c) / 3
        edges = {}
        for k, tri in enumerate(self.f):
            for i, j in ((0, 1), (1, 2), (2, 0)):
                key = (min(tri[i], tri[j]), max(tri[i], tri[j]))
                edges.setdefault(key, []).append(k)
        pairs = [(e, fs) for e, fs in edges.items() if len(fs) == 2]
        self.e = np.array([e for e, _ in pairs])
        self.ef = np.array([fs for _, fs in pairs])
        self.crease = (self.n[self.ef[:, 0]] * self.n[self.ef[:, 1]]).sum(1) < np.cos(np.radians(25))
        self.samples = np.linspace(.1, .9, 4)


class MeshNuts:
    def __init__(self, assets):
        self.meshes = {p.stem: NutMesh(p) for p in Path(assets, "meshes").glob("*.npz")}


def _targets(part, masks, lists, cameras):
    """Per view: (crop origin, crop size, upsampled target mask or None)."""
    out = []
    for j, cam in enumerate(cameras):
        ref = part["refs"][j]
        if ref < 0:
            out.append(None)
            continue
        item = lists[j][ref]
        x0, y0, x1, y1 = item["box"]
        w, h = x1 - x0, y1 - y0
        pad = max(8., .6 * max(w, h))
        X0, Y0 = int(max(0, x0 - pad)), int(max(0, y0 - pad))
        X1, Y1 = int(min(640, x1 + pad)), int(min(360, y1 + pad))
        region = np.zeros((360, 640), np.uint8)
        cv2.fillPoly(region, [item["contour"].astype(np.int32)], 1)
        region = cv2.dilate(region, np.ones((3, 3), np.uint8)) & (masks[j] > 0).astype(np.uint8)
        crop = region[Y0:Y1, X0:X1]
        crop = cv2.resize(crop, (crop.shape[1] * SCALE, crop.shape[0] * SCALE), interpolation=cv2.INTER_NEAREST)
        out.append(((X0, Y0), crop))
    return out


def _score(mesh, R, centre, cameras, maps, targets, deadline):
    if perf_counter() >= deadline:
        raise TimeoutError
    total, weights = 0., 0.
    v = mesh.v @ R.T + centre
    n = mesh.n @ R.T
    c = mesh.centre @ R.T + centre
    for j, (cam, field) in enumerate(zip(cameras, maps)):
        eye = cam.base_from_optical[:3, 3]
        front = ((eye - c) * n).sum(1) > 0
        uv = view_pixels(cam, v)
        tgt = targets[j]
        # visible sharp edges and silhouette edges, sampled against the edge field
        fa, fb = front[mesh.ef[:, 0]], front[mesh.ef[:, 1]]
        show = (mesh.crease & (fa | fb)) | (fa != fb)
        if show.any():
            p0, p1 = uv[mesh.e[show, 0]], uv[mesh.e[show, 1]]
            pts = p0[:, None] + (p1 - p0)[:, None] * mesh.samples[None, :, None]
            ij = np.rint(pts.reshape(-1, 2)).astype(int)
            ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < 640) & (ij[:, 1] < 360)
            edge = field[ij[ok, 1], ij[ok, 0]].mean() if ok.sum() > 8 else 0.
        else:
            edge = 0.
        if tgt is None:
            total += .45 * edge
            weights += .45
            continue
        (X0, Y0), want = tgt
        img = np.zeros_like(want)
        tri = np.rint((uv[mesh.f[front]] - [X0, Y0]) * SCALE * (1 << SHIFT)).astype(np.int32)
        for t in tri:
            cv2.fillConvexPoly(img, t, 1, lineType=cv2.LINE_8, shift=SHIFT)
        inter = np.count_nonzero(img & want)
        union = np.count_nonzero(img | want)
        iou = inter / union if union else 0.
        w = 2. if j == 0 else 1.
        total += w * (.6 * iou + .4 * edge)
        weights += w
    return total / max(weights, 1e-6)


def _pose(spec, table, edge, x, y, yaw):
    z = table + (spec["across_flats"] / 2 if edge else spec["thickness"] / 2)
    return rotation(yaw, edge), np.array([x, y, z])


def _yaw_of(R, edge):
    if edge:
        R = R @ rotation(np.pi / 3, False)
        return float(np.arctan2(R[1, 2], R[0, 2]))
    return float(np.arctan2(R[1, 0], R[0, 0]))


def refine(part, names, specs, meshes, cameras, maps, masks, lists, table, deadline):
    """Best (catalogue, edge, pose) over the candidate names and both resting states."""
    targets = _targets(part, masks, lists, cameras)
    x0, y0 = part["pos"][:2]
    start_edge = abs(part["rot"][2, 2]) < .7
    start_yaw = _yaw_of(part["rot"], start_edge)
    results = []
    for name in names:
        if name not in meshes.meshes:
            continue
        mesh, spec = meshes.meshes[name], specs[name]

        def f(edge, p):
            R, c = _pose(spec, table, edge, *p)
            prior = .02 * np.hypot(p[0] - x0, p[1] - y0) / .005
            return _score(mesh, R, c, cameras, maps, targets, deadline) - prior

        for edge in (False, True):
            period = np.pi if edge else np.pi / 3
            yaws = np.arange(0, period, np.radians(6))
            if edge == start_edge:
                yaws = np.append(yaws, start_yaw % period)
            s, yaw = max((f(edge, (x0, y0, a)), a) for a in yaws)
            p = np.array([x0, y0, yaw])
            for step in ((.002, np.radians(3)), (.001, np.radians(1.5)), (.0005, np.radians(.75)), (.00025, np.radians(.4))):
                moved, rounds = True, 0
                while moved and rounds < 12:
                    moved, rounds = False, rounds + 1
                    for k, d in ((0, step[0]), (1, step[0]), (2, step[1])):
                        for sgn in (1, -1):
                            q = p.copy()
                            q[k] += sgn * d
                            sq = f(edge, q)
                            if sq > s + 1e-6:
                                s, p, moved = sq, q, True
            results.append((s, name, edge, p))
    if not results:
        return None
    results.sort(key=lambda r: -r[0])
    s, name, edge, p = results[0]
    R, c = _pose(specs[name], table, edge, *p)
    if edge:
        R = R @ rotation(-np.pi / 3, False)
    margin = s - next((r[0] for r in results[1:] if (r[1], r[2]) != (name, edge)), 0.)
    return part | dict(catalogue=name, pos=c, rot=R, mesh_score=float(s), mesh_margin=float(margin))


def _turn(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def refine_rigid(part, mesh, cameras, maps, masks, lists, turn=True, flip=False, *, deadline):
    """A bolt or washer at rest: keep its fitted tilt and height, refine x, y and (turn) yaw about the vertical
    against the projected mesh; flip also tries the part turned half a turn (head and tip swapped)."""
    if "refs" not in part or not any(r >= 0 for r in part["refs"]):
        return part
    targets = _targets(part, masks, lists, cameras)
    R0, c0 = np.asarray(part["rot"], float), np.asarray(part["pos"], float)

    def f(R, p):
        return _score(mesh, _turn(p[2]) @ R, c0 + [p[0], p[1], 0.], cameras, maps, targets, deadline) - .02 * np.hypot(p[0], p[1]) / .005

    dims = (0, 1, 2) if turn else (0, 1)
    results = []
    for R in [R0] + ([_turn(np.pi) @ R0] if flip else []):
        p = np.zeros(3)
        s = f(R, p)
        for step in ((.002, np.radians(3)), (.001, np.radians(1.5)), (.0005, np.radians(.75)), (.00025, np.radians(.4))):
            moved, rounds = True, 0
            while moved and rounds < 12:
                moved, rounds = False, rounds + 1
                for k in dims:
                    for sgn in (1, -1):
                        q = p.copy()
                        q[k] += sgn * (step[1] if k == 2 else step[0])
                        sq = f(R, q)
                        if sq > s + 1e-6:
                            s, p, moved = sq, q, True
        results.append((s, R, p))
    results.sort(key=lambda r: -r[0])
    s, R, p = results[0]
    margin = s - results[1][0] if len(results) > 1 else 0.
    return part | dict(pos=c0 + [p[0], p[1], 0.], rot=_turn(p[2]) @ R, mesh_score=float(s), mesh_margin=float(margin))

def refine_goals(parts, mask_parts, plans, seats, specs, meshes, cameras, maps, masks, lists, table, deadline):
    """Refine a grounded part only when its refs came from these masks and cameras."""
    sources = {id(p) for p in mask_parts}
    targets = {g["part"]: seats[g["seat"]] for g in plans if not g.get("on") and g.get("seat") in seats}
    output = list(parts)
    # Leave time for packet construction. Keep the incoming fit if a search times out.
    deadline -= .05
    for i, part in enumerate(parts):
        seat = targets.get(part["id"])
        if seat is None or id(part) not in sources or not any(j >= 0 for j in part["refs"]):
            continue
        name = part["catalogue"]
        mesh = meshes.meshes.get(name)
        if mesh is None:
            continue
        try:
            if part["kind"] == "nut" and seat["kind"] == "hex_pocket":
                output[i] = refine(part, [name], specs, meshes, cameras, maps, masks, lists, table, deadline)
            elif part["kind"] == "bolt" and seat["kind"] == "hole_vertical":
                vertical = part["rot"][2, 0]
                lying = abs(vertical) < .5
                clearance = seat["diameter"] - specs[name]["diameter"]
                leaning_in_close_bore = -.995 < vertical < -.5 and 0. < clearance <= .006
                if lying or leaning_in_close_bore:
                    output[i] = refine_rigid(part, mesh, cameras, maps, masks, lists,
                                             turn=lying, flip=lying, deadline=deadline)
        except TimeoutError:
            break
    return output
