"""Verify the smallest leaning bolt against the visible part of its two-contact CAD pose."""
from functools import lru_cache
from time import perf_counter

import cv2
import numpy as np

from .official_bolt_pose import basis
from .official_fixture import rigid, wrist
from .official_occluded_source import features, obstruction
from .official_parts import shape, view_pixels, yaw_rot


def in_spawn(pos):
    # Public tabletop.SPAWN_X, SPAWN_Y and SPAWN_REACH, in the robot base.
    x, y = pos[:2]
    return (.40 + (.594 - .66) <= x <= .95 and -.42 + (.009 - .15) <= y <= .279
            and x*x + y*y <= 1.05**2)


@lru_cache(maxsize=1)
def open_pad_hulls():
    # Public 2F-140 open pad boxes in gripperframe. The wrist camera is rigid to the palm.
    camera = wrist({"ee_quat": [1, 0, 0, 0], "ee_pos": [0, 0, 0]})
    corners = np.array([[x, y, z] for x in (-.0135, .0135)
                        for y in (-.00375, .00375) for z in (-.0325, .0325)])
    return [cv2.convexHull(camera.pixels(corners + centre).astype(np.float32))
            for centre in ([0, -.0670, .0821], [0, .0679, .0817])]


def on_open_pad(part, items, vision, cameras, masks, transform):
    """Veto a pad projection only when a registered tripod sees empty space there."""
    ref = part["refs"][0]
    if part["views"] != 1 or not 0 <= ref < len(items):
        return False
    contour = items[ref]["contour"].astype(np.float32)
    if not any(np.mean([cv2.pointPolygonTest(hull, tuple(pt), True) >= -1 for pt in contour]) >= .85
               for hull in open_pad_hulls()):
        return False
    points, sections = shape(vision.catalogue.specs[part["catalogue"]])
    cloud = points @ part["rot"].T + part["pos"]
    for j, name in ((2, "right"), (1, "left")):
        if getattr(vision, "survey_side_quality", {}).get(name, {}).get("poor", True):
            continue
        uv = np.rint(view_pixels(cameras[j], cloud)).astype(np.int32)
        if not ((uv > [1,1]) & (uv < [638,358])).all():
            continue
        if obstruction(cloud, cameras[j], transform, vision.fixture).mean() > .2:
            continue
        x,y = uv.min(0)
        w,h = uv.max(0) - [x,y] + 1
        silhouette = np.zeros((h,w), np.uint8)
        for a,b in sections:
            cv2.fillConvexPoly(silhouette, cv2.convexHull(uv[a:b] - np.int32([x,y])), 1)
        if np.count_nonzero((masks[j][y:y+h,x:x+w]>0) & (silhouette>0)) < .04*silhouette.sum():
            return True
    return False


def face_geometry(fixture, pose):
    # The designated block face points toward world -y at the nominal fixture yaw.
    idx = round((-np.pi/2 - fixture.nominal[2]) / (np.pi/2)) % 4
    yaw = pose[2] + idx*np.pi/2
    outward = np.array([np.cos(yaw), np.sin(yaw)])
    tangent = np.array([-outward[1], outward[0]])
    block = fixture.spec["block"]
    depth = abs(block["xy"[idx % 2]][int(idx < 2)]) * .001
    span = np.array(block["yx"[idx % 2]]) * .001
    if idx in (1, 2):
        span = -span[::-1]
    return pose[:2] + depth*outward, outward, tangent, span


def surface(radius, x0, x1, hexagon=False):
    """Sample each axial section so an occluding fixture edge can cut its silhouette."""
    angle = np.arange(36)*np.pi/18
    if hexagon:
        radius = radius / np.cos((angle - np.pi/2 + np.pi/6) % (np.pi/3) - np.pi/6)
    rim = np.column_stack((radius*np.cos(angle), radius*np.sin(angle)))
    length = np.linspace(x0, x1, max(2, int(np.ceil(abs(x1-x0)/.002))+1))
    return np.column_stack((np.repeat(length, len(rim)), np.tile(rim, (len(length), 1))))


def bolt_surface(spec):
    half = (spec["length"]+spec["head_height"])/2
    neck = half - spec["head_height"]
    return (surface(spec["diameter"]/2, -half, neck),
            surface(spec["across_flats"]/2, neck, half, True))


def contact_poses(spec, face, outward, tangent, coordinates, table):
    length = spec["length"]+spec["head_height"]
    width = spec["across_flats"]
    tip_over = np.arctan2(width/2, length/2 - spec["com"][0])
    azimuth = np.arctan2(outward[1], outward[0])
    for theta in tip_over + np.radians([3, 4.25, 5.5, 6.75, 8]):
        c, s = np.cos(theta), np.sin(theta)
        # Shank-tip rim touches the face. The bottom edge of a head flat touches the table.
        centre = face + outward*(length*s + spec["diameter"]*c)/2
        rot = basis(azimuth, theta-np.pi/2)
        rot[:, 1:] *= -1  # public body frame: head-flat +z points inward and downward
        for along in coordinates:
            yield np.r_[centre + along*tangent, table + (length*c + width*s)/2], rot


def view_quality(clouds, camera, transform, fixture, streams):
    """Visible hulls of shaft and head, scored against dense and changed foreground."""
    hulls = []
    for cloud in clouds:
        visible = cloud[~obstruction(cloud, camera, transform, fixture)]
        if len(visible) >= 3:
            hulls.append(cv2.convexHull(np.rint(view_pixels(camera,visible)).astype(np.int32)))
    if not hulls:
        return 0., 0., 0
    points = np.concatenate(hulls)[:,0,:]
    lo = np.maximum([0,0], points.min(0)-4)
    hi = np.minimum([640,360], points.max(0)+5)
    if min(hi-lo) < 5:
        return 0., 0., 0
    rendered = np.zeros(tuple((hi-lo)[::-1]),np.uint8)
    for hull in hulls:
        cv2.fillConvexPoly(rendered, np.int32(hull-lo), 1)
    area = int(rendered.sum())
    if area < 24:
        return 0., 0., area
    observed = streams[lo[1]:hi[1], lo[0]:hi[0]]
    intersection = np.sum(observed*rendered[:,:,None], axis=(0,1))
    union = area + observed.sum(axis=(0,1)) - intersection
    scores = intersection/np.maximum(union,1)
    return float(scores[0]), float(max(scores[1:], default=0.)), area


def fit_options(poses, geometry, views, transform, fixture, deadline):
    best = None
    for pos, rot in poses:
        if perf_counter() >= deadline:
            return None
        clouds = [points@rot.T+pos for points in geometry]
        evidence = [view_quality(clouds, cam, transform, fixture, streams) for cam,streams in views]
        weights = np.array([1. if j==0 else .65 for j in range(len(evidence))])
        # A completely block-occluded view cannot constrain the pose.
        weights *= [min(1., area/60) if area>=24 else 0. for _,_,area in evidence]
        if not weights.any():
            continue
        quality = [max(dense, changed) for dense,changed,_ in evidence]
        score = float(np.average(quality,weights=weights))
        if best is None or score > best[0]:
            best = (score, pos, rot, evidence)
    return best


def revisit(vision, parts, obs, live, goal, masks, cameras, lists, pose, poor, aligned, deadline):
    transform = rigid(yaw_rot(pose[2]), [*pose[:2],vision.fixture.table])
    opened = obs["proprio"].get("gripper", 0) > .97
    parts[:] = [p for p in parts if in_spawn(p["pos"]) and not (
        opened and not poor and on_open_pad(p, lists[0], vision, cameras, masks, transform))]
    instruction = obs["instruction"].lower()
    if poor or perf_counter() >= deadline or "bolt" not in instruction:
        return
    name = "bolt_m16x50"
    spec = vision.catalogue.specs[name]
    face, outward, tangent, span = face_geometry(vision.fixture, pose)
    margin = spec["across_flats"]/np.sqrt(3) + .010
    targets = []
    for i,p in enumerate(parts):
        edge_nut = p["catalogue"] in ("nut_m16", "nut_m20") and abs(p["rot"][2,2]) < .35
        bolt = p["catalogue"] == name and p["rot"][2,0] < -.45
        if not (edge_nut or bolt):
            continue
        delta = p["pos"][:2] - face
        along, offset = delta@tangent, delta@outward
        if not (.005 < offset < .045 and span[0]+margin-.012 < along < span[1]-margin+.012):
            continue
        if edge_nut and ("nut" in instruction or any(q["kind"]=="bolt" and
                (q["views"]>=2 or q["overlap"]>.72 or np.linalg.norm(q["pos"][:2]-p["pos"][:2])<.030)
                for q in parts)):
            continue
        if bolt and abs(p["rot"][2,0] + .85) < .12 and p["rot"][:2,0]@outward > .92*np.linalg.norm(p["rot"][:2,0]):
            continue
        targets.append((i, along, edge_nut))
    if not targets:
        return
    views = []
    for j in (0,2):
        if j and getattr(vision,"survey_side_quality",{}).get("right",{}).get("poor",True):
            continue
        streams = [np.uint8(masks[j]>0)]
        if j or aligned:
            streams.extend(features(live[j],goal[j]))
        views.append((cameras[j],np.stack(streams,axis=-1)))
    geometry = bolt_surface(spec)
    recoveries = []
    for idx,along,edge_nut in targets:
        p = parts[idx]
        grid = along + np.arange(-10,11)*.0015
        grid = grid[(grid >= span[0]+margin) & (grid <= span[1]-margin)]
        options = contact_poses(spec,face,outward,tangent,grid,vision.fixture.table)
        best = fit_options(options,geometry,views,transform,vision.fixture,deadline)
        if best is None:continue
        score,pos,rot,evidence = best
        if not in_spawn(pos):
            continue
        if edge_nut:
            useful = [max(a,b) for a,b,n in evidence if n>=24]
            if len(useful)<2 or min(useful)<.50 or score<.64 or max(b for a,b,n in evidence)<.48:
                continue
            # Compare the visible outer nut wall on the same images. A tie is
            # permissible for a missing, explicitly requested bolt at its unique support face.
            rim, _ = shape(vision.catalogue.specs[p["catalogue"]])
            lo, hi = np.split(rim, 2)
            wall = np.concatenate([lo + u*(hi-lo) for u in np.linspace(0,1,9)])
            old = fit_options([(p["pos"],p["rot"])],[wall],views,transform,vision.fixture,deadline)
            if old is None or score < old[0]-.02:
                continue
        else:
            if score < .74:
                continue
            # Give the previous posture the same opportunity to correct a few mm
            # of localization error before changing the posture of a recognized bolt.
            offsets = np.arange(-3,4)*.002
            alternatives = ((p["pos"]+[x,y,0.],p["rot"]) for x in offsets for y in offsets)
            old = fit_options(alternatives,geometry,views,transform,vision.fixture,deadline)
            if old is None or score < old[0]+.12:
                continue
        nviews = sum(max(a,b)>.40 and n>=24 for a,b,n in evidence)
        corrected = dict(kind="bolt",catalogue=name,pos=pos,rot=rot,score=score,overlap=score,
                         views=nviews,axis_margin=None,refs=p["refs"],method="fixture_face_bolt")
        if edge_nut:
            recoveries.append((idx,corrected))
        else:
            parts[idx] = corrected
    # Two equally plausible nuts at the face leave the actor ambiguous.
    if recoveries and perf_counter() < deadline:
        recoveries.sort(key=lambda pair: pair[1]["score"], reverse=True)
        idx, candidate = recoveries[0]
        if len(recoveries)==1 or candidate["score"] > recoveries[1][1]["score"]+.06:
            parts[idx] = candidate

