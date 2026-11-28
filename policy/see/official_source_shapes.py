"""Compare bolt sizes and stable table postures against source changes in independent views."""
from time import perf_counter
import cv2
import numpy as np
from .official_occluded_source import features,fit,obstruction
from .official_parts import component_lists,pair_iou,plane_xy,shape,view_pixels

def agreements(p,vision,cameras,transform,lists):
    xyz,sections=shape(vision.catalogue.specs[p["catalogue"]])
    cloud=xyz@p["rot"].T+p["pos"]
    out=[]
    for j,cam in enumerate(cameras):
        uv=view_pixels(cam,cloud)
        inside=((uv>1)&(uv<[638,358])).all(1)
        visible=inside&~obstruction(cloud,cam,transform,vision.fixture)
        if visible.mean()<.52:
            out.append(0.)
            continue
        low,high=uv.min(0),uv.max(0)
        scores=[]
        for stream in lists:
            for item in stream[j]:
                bounds=item["box"]
                if (high<bounds[:2]).any() or (low>bounds[2:]).any():continue
                scores.append(pair_iou(uv,sections,item))
        out.append(max(scores,default=0.))
    return out

def proposals(vision,live,goal,cameras,transform,deadline=float("inf")):
    masks=[features(im,ref) for im,ref in zip(live,goal)]
    streams=[[m[i] for m in masks] for i in (0,1)]
    lists=[component_lists(s,cameras,vision.fixture) for s in streams]
    models=[]
    for name,spec in vision.catalogue.specs.items():
        if spec["kind"]!="bolt":continue
        points,sections=shape(spec)
        pitch=np.arctan2((spec["across_flats"]-spec["diameter"])/2,spec["length"])
        models.append((name,spec,points,sections,pitch))
    candidates=[]
    for stream,items in zip(streams,lists):
        for blob in items[0]:
            if perf_counter()>=deadline:return candidates,lists
            x,y,r,b=blob["box"]
            if not (80<=blob["area"]<=2400 and blob["span"]<105 and x>3 and y>3 and r<637 and b<357):continue
            local=np.zeros((b-y+8,r-x+8),np.uint8)
            offset=np.array([x-4,y-4])
            cv2.fillPoly(local,[(blob["contour"]-offset).astype(np.int32)],1)
            local*=stream[0][y-4:b+4,x-4:r+4]
            origin=plane_xy(cameras[0],blob["uv"][None],vision.fixture.table+.025)[0]
            if not (.21<origin[0]<1.18 and abs(origin[1])<.6):continue
            for model in models:
                for posture in ("lying","standing"):
                    t=fit((origin,local,x-4,y-4),cameras[0],vision,[model],pose=posture)
                    if t is None or t[0]<.64:continue
                    q,name,pos,rot=t
                    centre=(pos-transform[:3,3])@transform[:3,:3]
                    if any(((centre[:2]>vision.fixture.solid[g,:2].min(0)-.002)&
                            (centre[:2]<vision.fixture.solid[g,:2].max(0)+.002)).all() for g in vision.fixture.cuboids):continue
                    p=dict(catalogue=name,kind="bolt",pos=pos,rot=rot,score=0.,views=2,overlap=q,
                           refs=(-1,-1,-1),axis_margin=None,method="source_shape",posture=posture)
                    scores=agreements(p,vision,cameras,transform,lists)
                    side=max(scores[1:])
                    if side>.46 and scores[0]>.60:
                        p.update(score=.52*q+.48*side,support=scores)
                        candidates.append(p)
    return candidates,lists

def choose(candidates):
    remaining=sorted(candidates,key=lambda p:-p["score"])
    winners=[]
    while remaining:
        p=remaining[0]
        group=[q for q in remaining if np.linalg.norm(p["pos"][:2]-q["pos"][:2])<.06]
        remaining=[q for q in remaining if all(q is not x for x in group)]
        rivals=[q for q in group if q["catalogue"]!=p["catalogue"] or q["rot"][:,0]@p["rot"][:,0]<.80]
        margin=p["score"]-max((q["score"] for q in rivals),default=0.)
        winners.append(p|dict(axis_margin=margin))
    return winners

def install(vision,*,requested_only=False):
    original=vision._changed_parts
    wants={"bolt":True}
    if requested_only:
        observe=vision.observe
        def observe_bolts(wire,**kwargs):
            wants["bolt"]="bolt" in wire["instruction"].lower()
            return observe(wire,**kwargs)
        vision.observe=observe_bolts
    def recover(v,parts,live,goal,masks,cameras,transform,deadline):
        original(v,parts,live,goal,masks,cameras,transform,deadline)
        if not wants["bolt"] or deadline-perf_counter()<.50:return
        candidates,lists=proposals(v,live,goal,cameras,transform,deadline)
        for p in choose(candidates):
            if p["score"]<.74 or p["axis_margin"]<.055:continue
            near=min(((np.linalg.norm(q["pos"][:2]-p["pos"][:2]),i) for i,q in enumerate(parts)),default=(1,-1))
            old=parts[near[1]] if near[0]<.045 else None
            if old is not None:
                if old["kind"]!="bolt" and p["score"]<.79:continue
                prior=agreements(old,v,cameras,transform,lists)
                if old["catalogue"]==p["catalogue"] and old["rot"][:,0]@p["rot"][:,0]>.97 and np.linalg.norm(old["pos"]-p["pos"])<.004:continue
                if p["score"]<.52*prior[0]+.48*max(prior[1:])+.055:continue
            # Attach actual contour indices from this image, so text grounding
            # can consult the views that contained the source.
            current=component_lists(masks,cameras,v.fixture)
            pts,sec=shape(v.catalogue.specs[p["catalogue"]])
            cloud=pts@p["rot"].T+p["pos"]
            refs=[]
            for cam,stream in zip(cameras,current):
                uv=view_pixels(cam,cloud)
                q,j=max(((pair_iou(uv,sec,item),j) for j,item in enumerate(stream)),default=(0.,-1))
                refs.append(j if q>.23 else -1)
            p=p|dict(refs=tuple(refs))
            if old is None:parts.append(p)
            else:parts[near[1]]=p
    vision._changed_parts=recover
