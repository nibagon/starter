"""Recover table-supported fasteners in a settled, calibrated wrist view."""
from time import perf_counter

import cv2
import numpy as np

from .official_bolt_pose import refine_standing_tip
from .official_fixture import wrist
from .official_fixture_bolts import in_spawn
from .official_occluded_source import fit
from .official_parts import component_lists, pair_iou, plane_xy, shape, view_pixels
from .official_perception import decode
from .official_reinspection import HOME_Q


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


def needs_verification(vision, packet, parts, lists, cameras):
    if any(overlapping_support(packet,g) for g in packet["goals"]):
        return True
    actors={g.get(k) for g in packet["goals"] for k in ("part","on")}
    for p in parts:
        if p["id"] not in actors or p["kind"]!="bolt" or p["pos"][0]<.64:
            continue
        pts,_=shape(vision.catalogue.specs[p["catalogue"]])
        uv=view_pixels(cameras[0],pts@p["rot"].T+p["pos"])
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
    models=[]
    for name,spec in vision.catalogue.specs.items():
        if spec["kind"]=="bolt":
            pts,sec=shape(spec)
            pitch=np.arctan2((spec["across_flats"]-spec["diameter"])/2,spec["length"])
            models.append((name,spec,pts,sec,pitch))
    found=[]
    for blob in blobs:
        if perf_counter()>=deadline:
            break
        x,y,r,b=blob["box"]
        if min(x,y)<5 or r>635 or b>355 or not 35<=blob["area"]<=3500:
            continue
        pos=plane_xy(cam,blob["uv"][None],vision.fixture.table+.018)[0]
        if not search_region(pos[:2]):
            continue
        origin=np.array([x-4,y-4])
        region=np.s_[y-4:b+4,x-4:r+4]
        m=np.zeros((b-y+8,r-x+8),np.uint8)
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
            if old["kind"]==p["kind"] and old["views"]>=2 or old["views"]>=2 and dist>.012:
                continue
            parts[i]=p
        else:
            parts.append(p)
        added.append(p)
    if not added:
        return None
    previous=vision.retry_bolt_sources
    result=vision._finish_parts(parts,*context,start,deadline)
    used={g.get(k) for g in result["goals"] for k in ("part","on")}
    if result["unresolved"] or not any(p["id"] in used for p in added):
        vision.retry_bolt_sources=previous
        return None
    unused={id(p) for p in added if p["id"] not in used}
    if unused:
        parts=[p for p in parts if id(p) not in unused]
        result=vision._finish_parts(parts,*context,start,deadline)
    result.update(survey=False,surveyed=True,survey_id=packet["survey_id"])
    if "side_camera_fit" in packet:
        result["side_camera_fit"]=packet["side_camera_fit"]
    return result
