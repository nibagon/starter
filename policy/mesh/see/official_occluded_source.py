"""Single-wrist table-contact hypotheses when a block hides the source from the tripods."""
import cv2
import numpy as np
from time import perf_counter
from .official_bolt_pose import basis
from .official_parts import plane_xy,shape,view_pixels
from .official_reinspection import supported_bolt

def obstruction(points,camera,transform,geometry):
    origin=(camera.base_from_optical[:3,3]-transform[:3,3])@transform[:3,:3]
    local=(points-transform[:3,3])@transform[:3,:3]
    rays=local-origin
    rays=np.where(abs(rays)>1e-9,rays,1e-9)
    blocked=np.zeros(len(points),bool)
    for group in geometry.cuboids:
        box=geometry.solid[group]
        a=(box.min(0)-origin)/rays
        b=(box.max(0)-origin)/rays
        entry=np.minimum(a,b).max(1)
        leave=np.maximum(a,b).min(1)
        blocked|=(entry<leave)&(leave>0)&(entry<.98)
    return blocked

def features(image,target):
    source=image.astype(np.int16)
    delta=source-target
    grey=np.ptp(source,axis=2)
    absolute=np.abs(delta).max(2)
    # Bright metal, and metal in the fixture's shadow. Cast shadows are an
    # imperfect boundary; score poses against both independently.
    return [np.uint8((delta.min(2)>5)&(delta.max(2)>14)&(grey<52)),
            np.uint8((absolute>13)&(grey<40))]

def fit(item,camera,vision,models,*,pose="lying"):
    pos,mask,x,y=item
    scale=2
    shape_obs=cv2.resize(mask,None,fx=scale,fy=scale,interpolation=cv2.INTER_NEAREST)
    area=int(shape_obs.sum())
    best=None
    centroid=view_pixels(camera,pos[None])[0]
    for name,spec,points,sections,pitch in models:
        if pose=="standing":
            pitch=-np.pi/2
            z=vision.fixture.table+(spec["length"]+spec["head_height"])*.5
            angles=np.arange(0,60,10)
        else:
            z=vision.fixture.table+(spec["diameter"]*np.cos(pitch)+(spec["length"]+spec["head_height"])*np.sin(pitch))*.5
            angles=np.arange(0,360,5)
        base=plane_xy(camera,centroid[None],z)[0]
        for az in np.deg2rad(angles):
            rot=basis(az,pitch)
            uv=scale*(view_pixels(camera,points@rot.T+base)-[x,y])+.5
            lo=np.floor(uv.min(0)).astype(int)-1
            hi=np.ceil(uv.max(0)).astype(int)+2
            w,h=hi-lo
            if w<4 or h<4 or w>shape_obs.shape[1] or h>shape_obs.shape[0]:continue
            predicted=np.zeros((h,w),np.uint8)
            for a,b in sections:
                cv2.fillConvexPoly(predicted,cv2.convexHull(np.rint(uv[a:b]-lo).astype(np.int32)),1)
            _,intersection,_,place=cv2.minMaxLoc(cv2.matchTemplate(shape_obs,predicted,cv2.TM_CCORR))
            score=intersection/max(1,area+int(predicted.sum())-intersection)
            if best is None or score>best[0]:
                offset=(np.asarray(place)-lo)/scale
                centre=plane_xy(camera,(centroid+offset)[None],z)[0]
                best=float(score),name,centre,rot
    return best

def propose(vision,live,goal,cameras,transform,deadline=float("inf")):
    masks=features(live[0],goal[0])
    out=[]
    models=[]
    for name,spec in vision.catalogue.specs.items():
        if spec["kind"]!="bolt":continue
        points,sections=shape(spec)
        pitch=np.arctan2((spec["across_flats"]-spec["diameter"])/2,spec["length"])
        models.append((name,spec,points,sections,pitch))
    for mask in masks:
        joined=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        n,lab,stats,mids=cv2.connectedComponentsWithStats(joined)
        for label in range(1,n):
            if perf_counter()>=deadline:break
            x,y,w,h,area=stats[label]
            if not (50<=area<=1900 and max(w,h)<=84 and min(w,h)>=4):continue
            if x<4 or y<4 or x+w>636 or y+h>356:continue
            pos=plane_xy(cameras[0],mids[label][None],vision.fixture.table+.015)[0]
            if not (.20<pos[0]<1.18 and abs(pos[1])<.60):continue
            if not any(obstruction(pos[None],c,transform,vision.fixture)[0] for c in cameras[1:]):continue
            # An object spanning two sides of a local footprint cannot lie on the table.
            local=(pos-transform[:3,3])@transform[:3,:3]
            if any(((local[:2]>vision.fixture.solid[g,:2].min(0)-.002)&
                    (local[:2]<vision.fixture.solid[g,:2].max(0)+.002)).all() for g in vision.fixture.cuboids):continue
            offx=max(0,x-4)
            offy=max(0,y-4)
            sub=np.uint8(lab[offy:y+h+4,offx:x+w+4]==label)*mask[offy:y+h+4,offx:x+w+4]
            result=fit((pos,sub,offx,offy),cameras[0],vision,models)
            if result is None:continue
            q,name,centre,rot=result
            if q<.75:continue
            points,sections=shape(vision.catalogue.specs[name])
            cloud=points@rot.T+centre
            occlusion=[obstruction(cloud,c,transform,vision.fixture).mean() for c in cameras[1:]]
            if max(occlusion)<.60 or min(occlusion)<.12:continue
            out.append(dict(catalogue=name,kind="bolt",pos=centre,rot=rot,score=q-.20,views=1,overlap=q,
                            axis_margin=None,refs=(-1,-1,-1),method="occluded_wrist"))
    keep=[]
    for p in sorted(out,key=lambda p:-p["overlap"]):
        if not any(np.linalg.norm(p["pos"]-q["pos"])<.03 for q in keep):keep.append(p)
    return keep

def install(vision,*,requested_only=False):
    original=vision._changed_parts
    wants={"bolt":True}
    if requested_only:
        observe=vision.observe
        def observe_bolts(wire,**kwargs):
            wants["bolt"]="bolt" in wire["instruction"].lower()
            return observe(wire,**kwargs)
        vision.observe=observe_bolts
    def recovered(v,parts,live,goal,masks,cameras,transform,deadline):
        original(v,parts,live,goal,masks,cameras,transform,deadline)
        if not wants["bolt"]:return
        for p in propose(v,live,goal,cameras,transform,deadline):
            nearest=min(((np.linalg.norm(q["pos"][:2]-p["pos"][:2]),i) for i,q in enumerate(parts)),default=(1,-1))
            old=parts[nearest[1]] if nearest[0]<.045 else None
            if old is not None:
                if old["kind"]=="bolt":
                    pts,_=shape(v.catalogue.specs[old["catalogue"]])
                    if supported_bolt(old,v.catalogue.specs[old["catalogue"]],transform,v.fixture,pts@old["rot"].T+old["pos"]):continue
                    if old["views"]>1 and abs(old["rot"][2,0])<.35 and old["overlap"]>.68:continue
                elif old["views"]>1 and old["overlap"]>.68:continue
            if old is None:parts.append(p)
            else:parts[nearest[1]]=p
    vision._changed_parts=recovered
