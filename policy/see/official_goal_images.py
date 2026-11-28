"""Compare feasible catalogue poses with the observed foreground in the goal views."""
import cv2
import numpy as np
from .official_parts import KINDS, shape, view_pixels, yaw_rot


def target_poses(part,seats,parts,compatible):
    dims=part["dimensions"]
    kind=part["kind"]
    for sid,s in seats.items():
        if not compatible(part,s):continue
        centre=np.array(s["centre_base"])
        R=yaw_rot(s["yaw_base"])
        if s["kind"]=="tray":
            # Goal objects may occupy separate slots along the long side.
            for u in (0.,-.5,.5,-2/3,2/3):
                p=centre+u*s["tray_inner_half_xy"][1]*R[:,1]
                p[2]=s["floor_z_base"]+.5*dims.get("thickness",dims.get("across_flats",.02))
                yield (sid,None,None),p,yaw_rot(s["yaw_base"]+np.pi/2)
                if kind=="bolt":
                    p=p.copy()
                    p[2]=s["floor_z_base"]+.5*(dims["length"]+dims["head_height"])
                    yield (sid,None,"standing"),p,R@np.array([[0,1,0],[0,0,-1],[-1,0,0]])
        elif kind=="bolt":
            centre[2]-=(dims["length"]-dims["head_height"])/2
            yield (sid,None,None),centre,R@np.array([[0,1,0],[0,0,1],[1,0,0]])
        else:
            centre[2]=(s["floor_z_base"] if kind=="nut" else s["top_z_base"])+dims["thickness"]/2
            yield (sid,None,None),centre,R
    if kind=="washer":
        for bolt in parts:
            if bolt["kind"]!="bolt" or bolt["rot"][2,0]>-.9:continue
            d=bolt["dimensions"]
            if dims["hole"]<=d["diameter"]:continue
            p=bolt["pos"]+.5*(d["length"]-d["head_height"])*bolt["rot"][:,0]
            yield (None,bolt["id"],None),p+[0,0,dims["thickness"]/2],np.eye(3)


def visual_goal(part,seats,parts,compatible,current,goal,cameras,blocked):
    points,sections=shape(dict(part["dimensions"],kind=part["kind"]))
    if part["kind"]=="washer":
        # The central opening exposes the support, particularly on a standing bolt.
        hole=points.copy()
        hole[:,:2]*=part["dimensions"]["hole"]/part["dimensions"]["outer_diameter"]
    label=KINDS.index(part["kind"])+1
    scores={}
    for key,centre,R in target_poses(part,seats,parts,compatible):
        if key[0] in blocked:continue
        xyz=points@R.T+centre
        views=[]
        for j,(mask,cam) in enumerate(zip(goal,cameras)):
            uv=np.rint(view_pixels(cam,xyz)).astype(np.int32)
            lo=np.maximum(0,uv.min(0)-3)
            hi=np.minimum(mask.shape[1::-1],uv.max(0)+4)
            if np.any(hi-lo<5):continue
            region=np.s_[lo[1]:hi[1],lo[0]:hi[0]]
            area=np.zeros(tuple((hi-lo)[::-1]),np.uint8)
            for a,b in sections:
                cv2.fillConvexPoly(area,cv2.convexHull(uv[a:b]-lo),1)
            if part["kind"]=="washer":
                opening=np.rint(view_pixels(cam,hole@R.T+centre)).astype(np.int32)-lo
                lower=np.zeros_like(area)
                upper=np.zeros_like(area)
                half=len(opening)//2
                cv2.fillConvexPoly(lower,cv2.convexHull(opening[:half]),1)
                cv2.fillConvexPoly(upper,cv2.convexHull(opening[half:]),1)
                area[(lower&upper)>0]=0
            inside=area>0
            if inside.sum()<15:continue
            observed=mask[region]
            occupied=observed>0
            overlap=(inside&occupied).sum()/max(1,(inside|occupied).sum())
            coverage=occupied[inside].mean()
            correct=(observed[inside]==label).mean()
            if j:
                change=(occupied&~(current[j][region]>0))[inside].mean()
            else:
                change=coverage  # different wrist poses at survey and goal
            views.append(.45*overlap+.2*coverage+.15*correct+.2*change)
        if len(views)>=2:
            # An occluded wrist view is common in the supplied goal pose.
            # Require agreement from two views, including a stationary camera.
            first,second=sorted(views,reverse=True)[:2]
            value=.5*(first+second) if second>=.2 else 0.
            scores[key]=max(value,scores.get(key,0.))
    ranked=sorted(scores,key=scores.get,reverse=True)
    if not ranked or scores[ranked[0]]<.35:return None
    if len(ranked)>1 and scores[ranked[0]]-scores[ranked[1]]<.055:return None
    seat,on,pose=ranked[0]
    return dict(part=part["id"],seat=seat,on=on,pose=pose,clause="placement visible in goal images")
