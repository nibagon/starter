"""Split unexplained table silhouettes using semantic labels and source/goal changes."""
from time import perf_counter

import cv2
import numpy as np

from .official_bolt_direction import correct_direction, directed_pair, needs_direction, source_fields
from .official_nut_pose import edge_maps, fit_nut
from .official_parts import component_lists, estimate_parts, pair_iou, shape, view_pixels


def projections(part, catalogue, cameras):
    points, sections = shape(catalogue.specs[part["catalogue"]])
    xyz = points @ part["rot"].T + part["pos"]
    return [(view_pixels(camera, xyz), sections) for camera in cameras]


def overlaps_box(uv, box):
    return np.all(uv.max(0) >= box[:2]) and np.all(uv.min(0) < box[2:])


def parents(masks, lists, parts, catalogue, cameras):
    """Keep the parent label even when its area exceeded the ordinary component cap."""
    projected = [projections(part, catalogue, cameras) for part in parts]
    result = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for j, (mask, items) in enumerate(zip(masks, lists)):
        closed = cv2.morphologyEx(np.uint8(mask > 0), cv2.MORPH_CLOSE, kernel)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
        areas = stats[:, cv2.CC_STAT_AREA]
        suspect = areas > 10000
        suspect[0] = False
        for item in items:
            if item["area"] < 45:
                continue
            x, y = item["contour"][0]
            index = labels[y, x]
            if not index:
                continue
            if item["vote"].max() < .90 or item["span"] > 155:
                suspect[index] = True
                continue
            explained = any(overlaps_box(views[j][0], item["box"]) and
                            pair_iou(*views[j], item) >= .58 for views in projected)
            suspect[index] = not explained
        result.append((labels, areas, suspect))
    return result


def label_children(lists, groups):
    """A split must isolate a substantial proper subset of an original foreground region."""
    for items, (labels, areas, suspect) in zip(lists, groups):
        for item in items:
            item["parent"] = 0
            if item["area"] < 18:
                continue
            contour = item["contour"]
            hits = labels[contour[:, 1], contour[:, 0]]
            hits = hits[hits != 0]
            if len(hits) == 0:
                continue
            index = np.bincount(hits).argmax()
            if suspect[index] and .055*areas[index] <= item["area"] <= .91*areas[index]:
                item["parent"] = int(index)


def semantic_lists(masks, cameras, fixture):
    separated = [[] for _ in cameras]
    for label in (1, 2, 3):
        layers = [np.where(mask == label, label, 0).astype(np.uint8) for mask in masks]
        for dest, items in zip(separated, component_lists(layers, cameras, fixture)):
            dest.extend(items)
    return separated


def changed_lists(live, goal, masks, cameras, fixture, aligned, threshold):
    layers = []
    for j, (image, target, mask) in enumerate(zip(live, goal, masks)):
        if j or aligned:
            delta = cv2.absdiff(image, target).max(axis=2)
            foreground = (mask > 0) & (delta >= threshold)
        else:
            foreground = mask == 1
        # Motion separates objects of the same predicted class. A candidate
        # must still fit the physical bolt and its two ends in multiple views.
        layers.append(foreground.astype(np.uint8))
    return component_lists(layers, cameras, fixture)


def membership(part, lists):
    return {(j, items[idx]["parent"]) for j, (items, idx) in enumerate(zip(lists, part["refs"]))
            if idx >= 0 and items[idx]["parent"]}


def raw_references(part, raw, catalogue, cameras):
    refs = []
    for (uv, sections), items in zip(projections(part, catalogue, cameras), raw):
        q, idx = max(((pair_iou(uv, sections, it), k) for k, it in enumerate(items)
                      if overlaps_box(uv, it["box"])), default=(0., -1))
        refs.append(idx if q >= .13 else -1)
    return tuple(refs)


def overlaps_existing_bolt(part, parts, catalogue):
    """Two bolts lying at table height cannot occupy the same footprint."""
    def footprint(p):
        points, _ = shape(catalogue.specs[p["catalogue"]])
        xy = (points @ p["rot"].T + p["pos"])[:, :2]
        return cv2.convexHull(xy.astype(np.float32))

    hull = footprint(part)
    for old in parts:
        if old["kind"] != "bolt" or abs(old["rot"][2, 0]) > .35:
            continue
        if np.linalg.norm(old["pos"][:2] - part["pos"][:2]) > .18:
            continue
        peer = footprint(old)
        intersection, _ = cv2.intersectConvexConvex(hull, peer)
        if intersection > .18 * min(cv2.contourArea(hull), cv2.contourArea(peer)):
            return True
    return False


def table_source(part, fixture, pose):
    xy = part["pos"][:2] - pose[:2]
    c, s = np.cos(pose[2]), np.sin(pose[2])
    local = np.array([c*xy[0] + s*xy[1], -s*xy[0] + c*xy[1]])
    return not any(np.all(local >= fixture.solid[ids, :2].min(0) - .005) and
                   np.all(local <= fixture.solid[ids, :2].max(0) + .005) for ids in fixture.cuboids)


def separated_bolt(part, lists, raw, vision, cameras, fields, deadline):
    if part["views"] < 2 or part["overlap"] < .47 or abs(part["rot"][2, 0]) > .36:
        return None
    spec = vision.catalogue.specs[part["catalogue"]]
    pair = directed_pair(part, spec, cameras, fields, vision.fixture.table, deadline)
    if pair is None:
        return None
    best, other = sorted(pair, key=lambda fit: -fit[0])
    margin = best[0] - other[0]
    if best[0] < .745 or margin < .043 or np.count_nonzero(best[3] >= .68) < 2:
        return None
    part = part | dict(pos=best[1], rot=best[2], axis_margin=margin)
    quality = [pair_iou(uv, sections, items[idx]) for (uv, sections), items, idx in
               zip(projections(part, vision.catalogue, cameras), lists, part["refs"]) if idx >= 0]
    supported = [q for q in quality if q > .50]
    if len(supported) < 2:
        return None
    return part | dict(refs=raw_references(part, raw, vision.catalogue, cameras), views=len(supported),
                       overlap=float(np.mean(supported)))


def add_neighbour_nuts(vision, parts, candidates, accepted_groups, lists, raw, cameras, live, deadline):
    for part in candidates:
        if perf_counter() >= deadline:
            return
        if part["kind"] != "nut" or part["views"] < 2 or not (membership(part, lists) & accepted_groups):
            continue
        if any(np.linalg.norm(p["pos"][:2]-part["pos"][:2]) < .04 for p in parts):
            continue
        # The split's semantic support can be only a rim on a cropped nut.
        # Fit both flat and edge poses to the hole and hex edges in the live views.
        fitted = fit_nut(part | dict(refs=(-1, -1, -1)), vision.catalogue.specs[part["catalogue"]],
                         cameras, edge_maps(live), vision.fixture.table, lists, recover=True)
        refs = raw_references(fitted, raw, vision.catalogue, cameras)
        if fitted["edge_quality"] >= .69 and sum(i >= 0 for i in refs) >= 2:
            parts.append(fitted | dict(refs=refs, views=sum(i >= 0 for i in refs)))


def revisit(vision, parts, live, goal, masks, cameras, raw, pose, aligned, deadline):
    # Defer extra work until the normal reader (including its goal-image corrections) has finished.
    fields = None
    def get_fields():
        nonlocal fields
        if fields is None:
            fields = source_fields(live, goal, masks, aligned)
        return fields

    if vision.check_cropped_bolt_direction:
        for i, part in enumerate(parts):
            spec = vision.catalogue.specs[part["catalogue"]]
            if perf_counter() >= deadline:
                return
            if needs_direction(part, spec, raw, cameras):
                parts[i] = correct_direction(part, spec, cameras, get_fields(), vision.fixture.table, deadline)
    if not vision.split_touching_groups or perf_counter() >= deadline:
        return

    groups = parents(masks, raw, parts, vision.catalogue, cameras)
    if not any(suspect.any() for _, _, suspect in groups):
        return
    previous_nuts = []
    semantic = None
    for threshold in (None, 10, 23):
        if perf_counter() >= deadline:
            return
        if threshold is None:
            lists = semantic = semantic_lists(masks, cameras, vision.fixture)
        else:
            lists = changed_lists(live, goal, masks, cameras, vision.fixture, aligned, threshold)
        label_children(lists, groups)
        if not any(item["parent"] and item["vote"][0] >= .1 for items in lists for item in items):
            continue
        # Existing parts keep their original contours, order, pose and scores.
        proposals = estimate_parts(masks, cameras, vision.fixture, vision.catalogue,
                                   refine=True, lists=lists, cropped=True, deadline=deadline)
        if threshold is None:
            previous_nuts = [p for p in proposals if p["kind"] == "nut"]
        accepted_groups = set()
        for p in proposals:
            if p["kind"] != "bolt" or not membership(p, lists) or not table_source(p, vision.fixture, pose):
                continue
            if any(np.linalg.norm(old["pos"][:2]-p["pos"][:2]) < .04 for old in parts):
                continue
            bolt = separated_bolt(p, lists, raw, vision, cameras, get_fields(), deadline)
            if bolt is not None and not overlaps_existing_bolt(bolt, parts, vision.catalogue):
                parts.append(bolt)
                accepted_groups.update(membership(p, lists))
        if accepted_groups:
            add_neighbour_nuts(vision, parts, previous_nuts, accepted_groups, semantic, raw, cameras, live, deadline)
            for j, index in accepted_groups:
                groups[j][2][index] = False
            if not any(suspect.any() for _, _, suspect in groups):
                return
