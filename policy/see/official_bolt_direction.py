"""Read the two ends of a table-supported bolt from calibrated live/goal photographs."""
from time import perf_counter

import cv2
import numpy as np

from .official_bolt_pose import basis, body
from .official_parts import shape, view_pixels


def source_fields(live, goal, masks, wrist_aligned):
    fields = []
    for i, (image, reference, mask) in enumerate(zip(live, goal, masks)):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), .6), 18, 54, L2gradient=True)
        distance = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)
        near_edge = np.exp(-.27 * distance**2).astype(np.float32)

        foreground = mask > 0
        if i or wrist_aligned:
            change = cv2.absdiff(image, reference).max(axis=2)
            foreground &= change >= 10
        closed = cv2.morphologyEx(foreground.astype(np.uint8), cv2.MORPH_CLOSE,
                                  np.ones((3, 3), np.uint8))
        fields.append((cv2.GaussianBlur(closed.astype(np.float32), (3, 3), .7), near_edge))
    return fields


def projected_scores(camera, fields, solids, rotation, origin, centres):
    """Score the shank and head edges independently so the long sides cannot hide a wrong head."""
    pixel = view_pixels(camera, origin[None])[0]
    polygons = [np.rint(view_pixels(camera, solid @ rotation.T + origin) - pixel).astype(np.int32)
                for solid in solids]
    points = np.vstack(polygons)
    low, high = points.min(0) - 4, points.max(0) + 5
    extent = high - low
    empty = np.zeros(len(centres))
    if np.any(extent < 5) or np.any(extent > 240):
        return empty, empty
    silhouette = np.zeros(tuple(extent[::-1]), np.uint8)
    outlines = []
    for polygon in polygons:
        hull = cv2.convexHull(polygon - low)
        cv2.fillConvexPoly(silhouette, hull, 1)
        edge = np.zeros_like(silhouette)
        cv2.polylines(edge, [hull], True, 1, 1)
        outlines.append(edge)
    border = cv2.dilate(silhouette, np.ones((7, 7), np.uint8)) - silhouette

    uv = np.rint(view_pixels(camera, centres)).astype(np.int32)
    uv_min = uv.min(0)
    x0, y0 = uv_min + low
    x1, y1 = uv.max(0) + high
    if x1 <= 1 or y1 <= 1 or x0 >= 639 or y0 >= 359 or x1-x0 > 420 or y1-y0 > 420:
        return empty, empty
    cut = np.s_[max(0, y0):min(360, y1), max(0, x0):min(640, x1)]
    padding = (max(0, -y0), max(0, y1-360), max(0, -x0), max(0, x1-640))
    def pad(data):
        return cv2.copyMakeBorder(data, *padding, cv2.BORDER_CONSTANT, value=0)
    foreground, photo = [pad(f[cut]) for f in fields]
    partial = any(padding)
    valid = pad(np.ones(fields[0][cut].shape, np.float32)) if partial else None
    xs, ys = (uv - uv_min).T

    def mean_visible(data, mask):
        kernel = mask.astype(np.float32)
        count = kernel.sum()
        if count < 1:
            return empty, empty
        sums = cv2.matchTemplate(data, kernel, cv2.TM_CCORR)[ys, xs]
        if valid is None:
            return sums / count, np.ones_like(sums)
        seen = cv2.matchTemplate(valid, kernel, cv2.TM_CCORR)[ys, xs]
        return sums / np.maximum(seen, 1), np.clip(seen / count, 0, 1)

    inside, fraction = mean_visible(foreground, silhouette)
    outside, _ = mean_visible(foreground, border)
    shaft, shaft_visible = mean_visible(photo, outlines[0])
    head, head_visible = mean_visible(photo, outlines[1])
    edge = (shaft*shaft_visible + head*head_visible) / np.maximum(.01, shaft_visible + head_visible)
    return .48*edge + .35*inside + .17*(1-outside), fraction


def directed_pair(part, spec, cameras, fields, table, deadline):
    """Optimize both signs under identical table contact, search windows and camera weights."""
    length, height = spec["length"], spec["head_height"]
    pitch = np.arctan2((spec["across_flats"] - spec["diameter"]) / 2, length)
    z = table + .5*(spec["diameter"]*np.cos(pitch) + (length+height)*np.sin(pitch))
    azimuth = np.arctan2(part["rot"][1, 0], part["rot"][0, 0])
    solids = body(spec)
    fits = []
    for initial in (azimuth, azimuth + np.pi):
        centre, yaw = part["pos"][:2], initial
        for ticks, angles in ((np.arange(-6, 7)*.004, np.arange(-28, 29, 4)),
                              (np.arange(-4, 5)*.001, np.arange(-4, 5))):
            best = None
            origin = np.r_[centre, z]
            offsets = np.stack(np.meshgrid(ticks, ticks), axis=-1).reshape(-1, 2)
            centres = np.column_stack((centre + offsets, np.full(len(offsets), z)))
            for angle in yaw + np.deg2rad(angles):
                if perf_counter() >= deadline:
                    return None
                rotation = basis(angle, pitch)
                scores, weights = [], []
                for i, (camera, field) in enumerate(zip(cameras, fields)):
                    score, visible = projected_scores(camera, field, solids, rotation, origin, centres)
                    scores.append(score)
                    weights.append(np.where(visible > .20, visible*(1.4 if i == 0 else 1.), 0.))
                weights = np.asarray(weights)
                valid = (weights > 0).sum(axis=0) >= 2
                combined = np.sum(np.asarray(scores)*weights, axis=0) / np.maximum(.001, weights.sum(axis=0))
                combined[~valid] = -1.
                idx = int(np.argmax(combined))
                if best is None or combined[idx] > best[0]:
                    votes = [s[idx] if w[idx] > 0 else 0. for s, w in zip(scores, weights)]
                    best = float(combined[idx]), centres[idx], angle, np.asarray(votes)
            centre, yaw = best[1][:2], best[2]
        fits.append((best[0], best[1], basis(best[2], pitch), best[3]))
    return fits


def needs_direction(part, spec, lists, cameras):
    if part["kind"] != "bolt" or abs(part["rot"][2, 0]) > .30:
        return False
    points, _ = shape(spec)
    wrist = view_pixels(cameras[0], points @ part["rot"].T + part["pos"])
    if np.any((wrist < [2, 2]) | (wrist > [637, 357])) or part["overlap"] < .65:
        return True
    return any(idx >= 0 and idx < len(items) and items[idx]["vote"].max() < .90
               for items, idx in zip(lists, part["refs"]))


def correct_direction(part, spec, cameras, fields, table, deadline):
    pair = directed_pair(part, spec, cameras, fields, table, deadline)
    if pair is None:
        return part
    first, other = pair
    margin = other[0] - first[0]
    if other[0] < .76 or margin < .06 or np.count_nonzero((other[3] > .68) & (other[3] > first[3]+.025)) < 2:
        return part
    return part | dict(pos=other[1], rot=other[2], axis_margin=margin)
