"""Fit a table-supported bolt in a reliable high tripod when it lies outside the wrist image."""
from time import perf_counter
import cv2
import numpy as np
from .official_occluded_source import features,fit,obstruction
from .official_parts import component_lists,pair_iou,plane_xy,shape,view_pixels

def fraction(cloud,cam,T,geometry):
    uv=view_pixels(cam,cloud)
    depth=(cloud-cam.base_from_optical[:3,3])@cam.base_from_optical[:3,2]
    return float(np.mean((depth>0)&((uv>[1,1])&(uv<[638,358])).all(1)&~obstruction(cloud,cam,T,geometry)))

def proposals(v,live,goal,cams,T,deadline=float("inf"),*,check_outline=False):
    if getattr(v,"survey_side_quality",{}).get("right",{}).get("poor",True):return []
    models=[]
    for name,spec in v.catalogue.specs.items():
        if spec["kind"]=="bolt":
            pts,sec=shape(spec)
            pitch=np.arctan2((spec["across_flats"]-spec["diameter"])/2,spec["length"])
            models.append((name,spec,pts,sec,pitch))
    streams=list(zip(*(features(im,ref) for im,ref in zip(live,goal))))
    lists=[component_lists(s,cams,v.fixture) for s in streams]
    found=[]
    for stream,items in zip(streams,lists):
        for blob in items[2]:
            if perf_counter()>=deadline:return found
            x,y,r,b=blob["box"]
            if not (70<=blob["area"]<=2300 and blob["span"]<110 and x>3 and y>3 and r<637 and b<357):continue
            cam=cams[2]
            pos=plane_xy(cam,blob["uv"][None],v.fixture.table+.018)[0]
            if not (.22<pos[0]<1.17 and abs(pos[1])<.58):continue
            if fraction(pos[None],cams[0],T,v.fixture)>.25:continue
            local=(pos-T[:3,3])@T[:3,:3]
            block=v.fixture.solid[v.fixture.cuboids[1],:2]
            outside=np.maximum(block.min(0)-local[:2],local[:2]-block.max(0))
            if np.linalg.norm(np.maximum(0,outside))<(.025 if check_outline else .105):continue
            offset=np.array([x-4,y-4])
            mask=np.zeros((b-y+8,r-x+8),np.uint8)
            cv2.fillPoly(mask,[(blob["contour"]-offset).astype(np.int32)],1)
            mask*=stream[2][y-4:b+4,x-4:r+4]
            source=(pos,mask,x-4,y-4)
            lying=fit(source,cam,v,models)
            if lying is None or lying[0]<.74:continue
            standing=fit(source,cam,v,models,pose="standing")
            if standing is not None and lying[0]-standing[0]<.06:continue
            q,name,centre,rot=lying
            pts,sec=shape(v.catalogue.specs[name])
            cloud=pts@rot.T+centre
            projected=(cloud-T[:3,3])@T[:3,:3]
            if check_outline and np.any(((projected[:,:2]>block.min(0)-.004)&(projected[:,:2]<block.max(0)+.004)).all(1)):continue
            wrist=0.
            if fraction(cloud,cams[0],T,v.fixture)>.23:
                if not check_outline:continue
                from .official_survey_bolt import local_iou
                wrist=local_iou(cloud,sec,cams[0],[stream[0] for stream in streams])
                if wrist<.42:continue
            other=fraction(cloud,cams[1],T,v.fixture)
            uv=view_pixels(cams[1],cloud)
            peer=max((pair_iou(uv,sec,it) for l in lists for it in l[1]),default=0.)
            cropped=np.any((uv<[2,2])|(uv>[637,357]))
            independent_wrist=check_outline and q>=.80 and wrist>=.50
            partial_peer=cropped or other<.82
            if other>.45 and peer<.48 and not (partial_peer and independent_wrist):continue
            found.append(dict(kind="bolt",catalogue=name,pos=centre,rot=rot,score=q-.12,views=1+int(peer>.48 or independent_wrist),
                              overlap=q,refs=(-1,-1,-1),axis_margin=None,method="tripod_source"))
    return sorted(found,key=lambda p:-p["overlap"])

def install(vision,*,check_outline=False):
    original=vision._changed_parts
    observe=vision.observe
    requested={}
    def text(wire,**kwargs):
        requested["bolt"]="bolt" in wire["instruction"].lower()
        return observe(wire,**kwargs)
    vision.observe=text
    def apply(v,parts,live,goal,masks,cams,transform,deadline):
        original(v,parts,live,goal,masks,cams,transform,deadline)
        if not requested["bolt"] or deadline-perf_counter()<.25:return
        used=[]
        for p in proposals(v,live,goal,cams,transform,deadline,check_outline=check_outline):
            if any(np.linalg.norm(p["pos"]-q["pos"])<.03 for q in used):continue
            used.append(p)
            near,i=min(((np.linalg.norm(q["pos"][:2]-p["pos"][:2]),j) for j,q in enumerate(parts)),default=(1,-1))
            old=parts[i] if near<.05 else None
            if old is not None and old["kind"]=="bolt" and old["catalogue"]==p["catalogue"] and abs(old["rot"][:,0]@p["rot"][:,0])>.96 and np.linalg.norm(old["pos"]-p["pos"])<.003:
                if old["rot"][:,0]@p["rot"][:,0]>0:continue
            if old is not None and old["kind"]!="bolt" and old["views"]>=2 and old["overlap"]>.73:continue
            if old is not None:p["refs"]=old["refs"]
            if old is None:parts.append(p)
            else:parts[i]=p
    vision._changed_parts=apply
