"""Recover table-supported fasteners in a settled, calibrated wrist view."""
from time import perf_counter

import cv2
import numpy as np

from .official_bolt_pose import refine_standing_tip
from .official_fixture import Camera, wrist
from .official_fixture_bolts import in_spawn
from .official_occluded_source import features, fit
from .official_parts import component_lists, pair_iou, plane_xy, shape, view_pixels
from .official_perception import decode
from .official_reinspection import HOME_Q


# Forward kinematics of the published wrist camera at the fixed corner-look pose.
# This camera is used only to predict coverage before the move. All fits use proprioception.
CORNER_CAMERA = Camera.with_fovy(np.array([
    [-.17341304,-.97684145, .12533431, .67562036],
    [-.97893436, .18489671, .08660669,-.17170593],
    [-.10777491,-.10767534,-.98832717, .60106211],
    [0.,0.,0.,1.]]),61.1)

# Visible faces of the two open pads in the rigidly mounted 640x360 wrist camera.
# These contours were calibrated on the public, empty gripper at the corner-look pose.
OPEN_PADS = tuple(np.asarray(hull,np.float32) for hull in (
    [(244,213),(247,234),(247,247),(220,320),(217,320),(202,298),(198,276),(232,213)],
    [(435,213),(448,213),(499,276),(487,319),(472,318),(430,245),(432,225)]))


def touches_pad(blob):
    hull=cv2.convexHull(blob["contour"].astype(np.float32))
    return any(cv2.intersectConvexConvex(hull,pad)[0]>2. for pad in OPEN_PADS)


def in_corner_picture(cloud):
    uv=view_pixels(CORNER_CAMERA,cloud)
    return ((uv>=[5,5])&(uv<=[635,355])).all()


def survey_can_use_corner(vision, packet):
    by_id={p["id"]:p for p in packet["parts"]}
    for goal in packet["goals"]:
        if overlapping_support(packet,goal):
            return True
        for key in ("part","on"):
            p=by_id.get(goal.get(key))
            if p and p["kind"] in ("bolt","washer"):
                T=np.asarray(p["T_base_part"])
                pts,_=shape(vision.catalogue.specs[p["catalogue"]])
                if in_corner_picture(pts@T[:3,:3].T+T[:3,3]):
                    return True
    return False


def survey_confirms_bolts(vision, obs, packet):
    """Check complete selected bolt silhouettes in the measured shoulder wrist photograph."""
    by_id={p["id"]:p for p in packet["parts"]}
    if not packet["goals"] or any(g.get("on") or by_id[g["part"]]["kind"]!="bolt" for g in packet["goals"]):
        return False
    cam=wrist(obs["proprio"])
    projections=[]
    for goal in packet["goals"]:
        actor=by_id[goal["part"]]
        T=np.asarray(actor["T_base_part"])
        pts,sections=shape(vision.catalogue.specs[actor["catalogue"]])
        uv=view_pixels(cam,pts@T[:3,:3].T+T[:3,3])
        if not ((uv>=[5,5])&(uv<=[635,355])).all():
            return False
        projections.append((uv,sections))
    mask=vision.masks.predict(decode(obs["images"]["wrist"]))
    blobs=component_lists([mask],[cam],vision.fixture)[0]
    for uv,sections in projections:
        lo,hi=uv.min(0),uv.max(0)
        full=[b for b in blobs if b["area"]>=45 and b["vote"][0]>=.5 and
              (b["box"][:2]>=[4,4]).all() and (b["box"][2:]<=[636,356]).all() and
              (b["box"][:2]<hi).all() and (lo<b["box"][2:]).all()]
        if max((pair_iou(uv,sections,b) for b in full),default=0.)<.75:
            return False
    return True


def check_weak_direction(vision, parts, live, goal, masks, cameras, deadline):
    """Resolve an ambiguous lying-bolt head only with independent agreement in all three views."""
    from .official_bolt_direction import directed_pair,source_fields
    fields=None
    for i,p in enumerate(parts):
        margin=p.get("axis_margin")
        if (p["kind"]!="bolt" or margin is None or margin>=.012 or abs(p["rot"][2,0])>.30 or
                min(p["refs"])<0 or deadline-perf_counter()<.4):
            continue
        if fields is None:
            fields=source_fields(live,goal,masks,True)
        pair=directed_pair(p,vision.catalogue.specs[p["catalogue"]],cameras,fields,vision.fixture.table,deadline)
        if pair is None:
            continue
        original,other=pair
        gain=other[0]-original[0]
        if other[0]>=.80 and gain>=.05 and np.all(other[3]>=.75) and np.all(other[3]-original[3]>=.035):
            parts[i]=p|dict(pos=other[1],rot=other[2],axis_margin=gain)


def search_region(xy):
    x,y=xy
    return x>.60 or (x<.46 and abs(y)<.14)


def overlapping_support(packet, goal):
    by_id={p["id"]:p for p in packet["parts"]}
    washer=by_id.get(goal.get("part"))
    bolt=by_id.get(goal.get("on"))
    if not washer or not bolt or washer["kind"]!="washer" or bolt["kind"]!="bolt":
        return False
    a,b=(np.asarray(p["T_base_part"])[:2,3] for p in (washer,bolt))
    return np.linalg.norm(a-b)<.65*washer["dimensions"]["outer_diameter"]


def bolt_models(vision):
    models=[]
    for name,spec in vision.catalogue.specs.items():
        if spec["kind"]=="bolt":
            pts,sections=shape(spec)
            pitch=np.arctan2((spec["across_flats"]-spec["diameter"])/2,spec["length"])
            models.append((name,spec,pts,sections,pitch))
    return models


def fixed_source_confirms(vision, part, blob, cam, image, target):
    """Independently refit the departing metal to the complete fixed-camera photograph."""
    x,y,r,b=blob["box"]
    if min(x,y,640-r,360-b)<6 or blob["vote"][0]<.80:
        return False
    patch=np.s_[y-5:b+5,x-5:r+5]
    origin=np.array([x-5,y-5])
    mask=features(image[patch],target[patch])[0]
    region=np.zeros_like(mask)
    cv2.fillPoly(region,[(blob["contour"]-origin).astype(np.int32)],1)
    mask*=cv2.dilate(region,np.ones((3,3),np.uint8))
    if mask.sum()<45:
        return False
    pos=plane_xy(cam,blob["uv"][None],vision.fixture.table+.018)[0]
    models=bolt_models(vision)
    item=(pos,mask,*origin)
    fits=[fit(item,cam,vision,models,pose=pose) for pose in ("standing","lying")]
    fits=sorted((a for a in fits if a is not None),key=lambda a:-a[0])
    if not fits:
        return False
    for i,(score,name,centre,rot) in enumerate(fits):
        if name!=part["catalogue"] or rot[:,0]@part["rot"][:,0]<=.95:
            continue
        displacement=np.linalg.norm(centre-part["pos"])
        if i==0 and score>=.70 and displacement<.008 and (len(fits)==1 or score-fits[1][0]>=.035):
            return True
        # Viewed along its shaft, a lying bolt can outline the same pixels as a standing
        # one. Keep a confident upright HOME reading when the separate metal-only fit
        # also places its head at the measured table contact, within three millimetres.
        if (part["rot"][2,0]<-.99 and (part.get("axis_margin") or 0.)>=.012 and
                part["overlap"]>=.84 and score>=.79 and fits[0][0]-score<.012 and displacement<.003):
            return True
    return False


def needs_verification(vision, packet, parts, lists, cameras, live, goal):
    if any(overlapping_support(packet,g) for g in packet["goals"]):
        return True
    actors={g.get(k) for g in packet["goals"] for k in ("part","on")}
    for p in parts:
        if p["id"] not in actors or p["kind"]!="bolt" or p["pos"][0]<.64:
            continue
        pts,_=shape(vision.catalogue.specs[p["catalogue"]])
        cloud=pts@p["rot"].T+p["pos"]
        if not in_corner_picture(cloud):
            continue
        uv=view_pixels(cameras[0],cloud)
        if p["refs"][0]>=0 and ((uv>[3,3])&(uv<[636,356])).all():
            continue
        full=[]
        cropped=False
        for j,idx in enumerate(p["refs"]):
            if idx>=0:
                x,y,r,b=lists[j][idx]["box"]
                if min(x,y,640-r,360-b)<3:
                    cropped=True
                else:
                    px=view_pixels(cameras[j],pts@p["rot"].T+p["pos"])
                    expected=np.r_[px.min(0),px.max(0)]
                    residual=abs(expected-np.array([x,y,r-1,b-1]))
                    full.append(max(residual)<max(5.,.11*max(r-x,b-y)))
        if p["refs"][0]>=0 and len(full)>=2:
            continue
        if (cropped and not any(full)) or (p["refs"][0]<0 and
                (p["views"]==1 or (full and not any(full)))):
            if not cropped and any(full) and any(
                    idx>=0 and fixed_source_confirms(vision,p,lists[j][idx],cameras[j],live[j],goal[j])
                    for j,idx in enumerate(p["refs"]) if j):
                continue
            return True
    return False


def washer_fit(vision, image, cam, pos, mask, origin):
    # A small washer spans only 10--15 native pixels. Fit both physical rims
    # against the native photograph, including the dark table visible through the bore.
    x,y=origin
    h,w=mask.shape
    patch=cv2.cvtColor(image[y:y+h,x:x+w],cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg=float(np.median(np.r_[patch[0],patch[-1],patch[:,0],patch[:,-1]]))
    peak=float(np.percentile(patch[mask!=0],85))
    if peak-bg<20:
        return None
    observed=np.clip((patch-bg)/(peak-bg),0,1)
    scale=4
    pixels=cv2.resize(observed,None,fx=scale,fy=scale,interpolation=cv2.INTER_LINEAR)
    centre_uv=cam.pixels(pos[None])[0]
    found=[]
    for name,spec in vision.catalogue.specs.items():
        if spec["kind"]!="washer":
            continue
        z=vision.fixture.table+spec["thickness"]/2
        xyz=plane_xy(cam,centre_uv[None],z)[0]
        pts,_=shape(spec)
        outer=(view_pixels(cam,pts+xyz)-origin+.5)*scale-.5
        inner=pts.copy()
        inner[:,:2]*=spec["inner_diameter"]/spec["outer_diameter"]
        inner=(view_pixels(cam,inner+xyz)-origin+.5)*scale-.5
        lo=np.floor(outer.min(0)).astype(int)-1
        hi=np.ceil(outer.max(0)).astype(int)+2
        width,height=hi-lo
        if width>pixels.shape[1] or height>pixels.shape[0]:
            continue
        trial=np.zeros((height,width),np.float32)
        cv2.fillConvexPoly(trial,cv2.convexHull(np.rint(outer-lo).astype("int32")),1)
        a,b=np.split(inner,2)
        holes=[]
        for ring in (a,b):
            hole=np.zeros_like(trial,dtype=np.uint8)
            cv2.fillConvexPoly(hole,cv2.convexHull(np.rint(ring-lo).astype("int32")),1)
            holes.append(hole)
        trial[(holes[0]&holes[1])>0]=0
        _,overlap,_,place=cv2.minMaxLoc(cv2.matchTemplate(pixels,trial,cv2.TM_CCORR))
        # Dice against a softly antialiased JPEG target.
        score=2*overlap/max(1.,float((pixels*pixels).sum()+trial.sum()))
        delta=(np.array(place)-lo)/scale
        centre=plane_xy(cam,(centre_uv+delta)[None],z)[0]
        found.append((float(score),name,centre,np.eye(3)))
    return max(found,key=lambda a:a[0],default=None)


def candidates(vision,obs,requested,deadline):
    image=decode(obs["images"]["wrist"])
    cam=wrist(obs["proprio"])
    mask=vision.masks.predict(image)
    blobs=component_lists([mask],[cam],vision.fixture)[0]
    models=bolt_models(vision)
    found=[]
    for blob in blobs:
        if perf_counter()>=deadline:
            break
        x,y,r,b=blob["box"]
        if min(x,y)<5 or r>635 or b>=360 or not 35<=blob["area"]<=3500 or touches_pad(blob):
            continue
        pos=plane_xy(cam,blob["uv"][None],vision.fixture.table+.018)[0]
        if not search_region(pos[:2]) or (b>355 and not (pos[0]<.46 and abs(pos[1])<.14)):
            continue
        origin=np.array([x-4,y-4])
        region=np.s_[y-4:b+4,x-4:r+4]
        m=np.zeros(mask[region].shape,np.uint8)
        cv2.fillPoly(m,[(blob["contour"]-origin).astype(np.int32)],1)
        m*=mask[region]>0
        item=(pos,m,*origin)
        options=[]
        if "bolt" in requested:
            for pose in ("standing","lying"):
                result=fit(item,cam,vision,models,pose=pose)
                if result is not None:
                    options.append(result)
        if "washer" in requested:
            result=washer_fit(vision,image,cam,pos,m,origin)
            if result is not None:
                options.append(result)
        if not options:
            continue
        score,name,centre,rot=max(options,key=lambda a:a[0])
        spec=vision.catalogue.specs[name]
        pts,_=shape(spec)
        footprint=view_pixels(cam,pts@rot.T+centre)
        if not ((footprint>=[-.5,-.5])&(footprint<=[639.5,359.5])).all():
            continue
        kind=spec["kind"]
        if score < (.72 if kind=="bolt" else .78) or not in_spawn(centre):
            continue
        if kind=="bolt" and blob["vote"][0]<.20 and (rot[2,0]>-.99 or score<.77):
            continue
        p=dict(kind=kind,catalogue=name,pos=centre,rot=rot,score=score,views=1,
               overlap=score,axis_margin=None,refs=(-1,-1,-1),corner_blob=blob)
        if kind=="bolt" and rot[2,0]<-.99:
            p=refine_standing_tip(p,spec,image,cam,vision.fixture.table)
        found.append(p)
    return sorted(found,key=lambda p:-p["score"])


def locate(vision, obs, packet, budget):
    scene=getattr(vision,"_corner_scene",None)
    if scene is None or packet.get("survey_id")!=scene[0]:
        return None
    if float(obs.get("proprio",{}).get("gripper",0.))<.98:
        return None
    q=np.asarray(obs.get("proprio",{}).get("joint_pos",[]))
    speed=np.asarray(obs.get("proprio",{}).get("joint_vel",[]))
    if q.shape!=(6,) or speed.shape!=(6,) or not np.isfinite(speed).all() or max(abs(speed))>.10:
        return None
    if not any(np.all(abs(q-HOME_Q-off)<.035) for off in vision.corner_poses):
        return None
    _,baseline,context=scene
    home=context[0]
    requested={kind for kind in ("bolt","washer") if kind in home["instruction"].lower()}
    if packet.get("goals") and not packet.get("check_corner_pose"):
        return None
    packet=vision._corner_home_packet
    verify=bool(packet.get("goals")) and bool(packet.get("check_corner_pose"))
    suspect_rings={g["part"] for g in packet["goals"] if overlapping_support(packet,g)}
    present={p["kind"] for p in baseline}
    if suspect_rings:
        requested={"washer"}
    elif not verify and requested-present:
        requested-=present
    start=perf_counter()
    deadline=start+budget
    fresh=candidates(vision,obs,requested,deadline)
    if not fresh:
        return None
    parts=[p.copy() for p in baseline]
    added=[]
    cam=wrist(obs["proprio"])
    home_cam=context[7][0]
    transform=np.asarray(packet["T_base_fixture"])
    for p in fresh:
        pts,_=shape(vision.catalogue.specs[p["catalogue"]])
        xyz=pts@p["rot"].T+p["pos"]
        local=(xyz-transform[:3,3])@transform[:3,:3]
        half=np.asarray(vision.fixture.spec["footprint"])*.0005
        if np.any((abs(local[:,:2])<half+.001).all(1)):
            continue
        pix=view_pixels(home_cam,xyz)
        if p["pos"][0]>.46 and ((pix>[3,3])&(pix<[636,356])).all():
            continue
        if requested=={"bolt"} and "washer" in home["instruction"].lower() and p["rot"][2,0]>-.8:
            continue
        if verify:
            eligible={g.get(k) for g in packet["goals"] for k in ("part","on")}
            same=[(i,a) for i,a in enumerate(parts) if a["id"] in eligible and a["kind"]==p["kind"]]
            if len(same)!=1:
                continue
            i,old=same[0]
            dist=np.linalg.norm(old["pos"][:2]-p["pos"][:2])
            if old["id"] in suspect_rings:
                if dist<.06 or p["score"]<.70:
                    continue
            else:
                if dist>.12 or p["kind"]!="bolt":
                    continue
                angle=p["rot"][:,0]@old["rot"][:,0]
                if old["catalogue"]==p["catalogue"] and dist<.008 and angle>.88:
                    continue
                pts,sec=shape(vision.catalogue.specs[old["catalogue"]])
                old_iou=pair_iou(view_pixels(cam,pts@old["rot"].T+old["pos"]),sec,p["corner_blob"])
                if p["score"]<.76 or p["score"]<old_iou+.09:
                    continue
            parts[i]=p
            added.append(p)
            break
        dist,i=min(((np.linalg.norm(old["pos"][:2]-p["pos"][:2]),i) for i,old in enumerate(parts)),default=(1,-1))
        if dist<.035:
            old=parts[i]
            if old["views"]>=2 and (old["kind"]==p["kind"] or dist>.012):
                continue
            parts[i]=p
        else:
            parts.append(p)
        added.append(p)
    if not added:
        return None
    result=vision._finish_parts(parts,*context,start,deadline)
    used={g.get(k) for g in result["goals"] for k in ("part","on")}
    if result["unresolved"] or not any(p["id"] in used for p in added):
        return None
    unused={id(p) for p in added if p["id"] not in used}
    if unused:
        parts=[p for p in parts if id(p) not in unused]
        result=vision._finish_parts(parts,*context,start,deadline)
    result.update(survey=False,surveyed=True,survey_id=packet["survey_id"])
    if "side_camera_fit" in packet:
        result["side_camera_fit"]=packet["side_camera_fit"]
    return result
