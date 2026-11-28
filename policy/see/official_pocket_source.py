"""Read the occupied matching pocket in the goal views before settling a nut-size conflict."""
import re
from time import perf_counter
import cv2
import numpy as np
from .official_grounding import clauses,seat_packets
from .official_nut_pose import edge_maps,fit_nut
from .official_parts import component_lists,shape,view_pixels

def patch_vote(image,goal,camera,seat):
    centre=np.array(seat["centre_base"],float)
    phi=np.arange(32)*2*np.pi/32
    unit=np.c_[np.cos(phi),np.sin(phi),np.zeros(len(phi))]
    outer=view_pixels(camera,centre+.45*seat["across_flats"]*unit)
    inner=view_pixels(camera,centre+.17*seat["across_flats"]*unit)
    lo=np.maximum([0,0],np.floor(outer.min(0)).astype(int)-2)
    hi=np.minimum([640,360],np.ceil(outer.max(0)).astype(int)+3)
    if min(hi-lo)<4:return None
    area=np.zeros(tuple((hi-lo)[::-1]),np.uint8)
    for points,color in ((outer,1),(inner,0)):
        cv2.fillConvexPoly(area,cv2.convexHull(np.rint(points-lo).astype(np.int32)),color)
    used=area>0
    if used.sum()<20:return None
    sl=np.s_[lo[1]:hi[1],lo[0]:hi[0]]
    delta=cv2.absdiff(image[sl],goal[sl]).max(2)
    return float((delta[used]>16).mean())

def pocket_votes(vision,live,goal,cameras,transform):
    pose=np.r_[transform[:2,3],np.arctan2(transform[1,0],transform[0,0])]
    seats=[s for s in seat_packets(vision.fixture,pose).values() if s["kind"]=="hex_pocket"]
    votes=[]
    values=[]
    for image,target,cam in zip(live,goal,cameras):
        scores=sorted(((patch_vote(image,target,cam,s) or 0.,s["id"]) for s in seats),reverse=True)
        votes.append(scores[0][1] if scores[0][0]>.29 and scores[0][0]-scores[1][0]>.16 else None)
        values.append(dict((k,round(q,3)) for q,k in scores))
    return votes,values

def source_votes(p,vision,live,goal,cameras):
    pts,sec=shape(vision.catalogue.specs[p["catalogue"]])
    cloud=pts@p["rot"].T+p["pos"]
    votes=[]
    for image,target,cam in zip(live,goal,cameras):
        uv=view_pixels(cam,cloud)
        lo=np.maximum(0,np.floor(uv.min(0)).astype(int)-1)
        hi=np.minimum([640,360],np.ceil(uv.max(0)).astype(int)+2)
        if min(hi-lo)<5:continue
        region=np.zeros(tuple((hi-lo)[::-1]),np.uint8)
        for a,b in sec:cv2.fillConvexPoly(region,cv2.convexHull(np.rint(uv[a:b]-lo).astype(np.int32)),1)
        diff=cv2.absdiff(image[lo[1]:hi[1],lo[0]:hi[0]],target[lo[1]:hi[1],lo[0]:hi[0]]).max(2)
        if region.sum()>=20:votes.append(float((diff[region>0]>16).mean()))
    return sorted(votes,reverse=True)

def install(vision):
    original=vision._changed_parts
    observe=vision.observe
    request={}
    def requested(wire,**kw):
        nuts=[p for kind,p in clauses(wire["instruction"]) if kind=="nut"]
        request["matching"]=len(nuts)==1 and bool(re.search(r"\b(?:match\w*|own|its (?:hex )?pocket|its (?:hex )?recess)\b",nuts[0])) and not re.search(r"\bnuts\b",nuts[0])
        return observe(wire,**kw)
    vision.observe=requested
    def recovered(v,parts,live,goal,masks,cams,transform,deadline):
        original(v,parts,live,goal,masks,cams,transform,deadline)
        if not request.get("matching") or deadline-perf_counter()<.3:return
        votes,_=pocket_votes(v,live,goal,cams,transform)
        winners=[s for s in set(votes) if s and votes.count(s)>=2]
        if len(winners)!=1:return
        name="nut_"+winners[0].split("_")[-1]
        if name not in v.catalogue.specs:return
        candidates=[]
        for i,p in enumerate(parts):
            if p["kind"]!="nut":continue
            levels=source_votes(p,v,live,goal,cams)
            if len(levels)>=2 and levels[0]>.56 and levels[1]>.30:candidates.append((i,p))
        if len(candidates)!=1:return
        i,part=candidates[0]
        if part["catalogue"]==name:return
        corrected=fit_nut(part|dict(catalogue=name),v.catalogue.specs[name],cams,edge_maps(live),v.fixture.table,
                          component_lists(masks,cams,v.fixture),recover=True)
        if corrected.get("edge_quality",0)<.46 or np.linalg.norm(corrected["pos"][:2]-part["pos"][:2])>.020:return
        parts[i]=corrected|dict(method="matching_pocket_size")
    vision._changed_parts=recovered
