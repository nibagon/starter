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


def visual_goal(part,seats,parts,compatible,current,goal,cameras,blocked,require_agreement=False):
    points,sections=shape(dict(part["dimensions"],kind=part["kind"]))
    if part["kind"]=="washer":
        # The central opening exposes the support, particularly on a standing bolt.
        hole=points.copy()
        hole[:,:2]*=part["dimensions"]["hole"]/part["dimensions"]["outer_diameter"]
    label=KINDS.index(part["kind"])+1
    scores={}
    view_scores=[{} for _ in cameras] if require_agreement else None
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
            value=.45*overlap+.2*coverage+.15*correct+.2*change
            views.append(value)
            if require_agreement:
                view_scores[j][key]=max(value,view_scores[j].get(key,0.))
        if len(views)>=2:
            # An occluded wrist view is common in the supplied goal pose.
            # Require agreement from two views, including a stationary camera.
            first,second=sorted(views,reverse=True)[:2]
            value=.5*(first+second) if second>=.2 else 0.
            scores[key]=max(value,scores.get(key,0.))
    ranked=sorted(scores,key=scores.get,reverse=True)
    if not ranked or scores[ranked[0]]<.35:return None
    if len(ranked)>1 and scores[ranked[0]]-scores[ranked[1]]<.055:return None
    if require_agreement:
        votes=0
        for view in view_scores:
            winner=view.get(ranked[0],0.)
            alternative=max((v for k,v in view.items() if k!=ranked[0]),default=0.)
            votes+=winner>=.4 and winner-alternative>=.04
        if votes<2:return None
    seat,on,pose=ranked[0]
    return dict(part=part["id"],seat=seat,on=on,pose=pose,clause="placement visible in goal images")


def source_votes(part,live,goal,current_masks,goal_masks,cameras,aligned_wrist):
    """Votes on whether the originally observed surface stayed at its starting pose."""
    pts,sections=shape(dict(part["dimensions"],kind=part["kind"]))
    xyz=pts@part["rot"].T+part["pos"]
    label=KINDS.index(part["kind"])+1
    votes=[]
    for j,cam in enumerate(cameras):
        if (not j and not aligned_wrist) or (part["refs"][j]<0 and part.get("method")!="source_ring_change"):continue
        uv=np.rint(view_pixels(cam,xyz)).astype(np.int32)
        lo=np.maximum(0,uv.min(0))
        hi=np.minimum(current_masks[j].shape[1::-1],uv.max(0)+1)
        if np.any(hi-lo<4):continue
        sl=np.s_[lo[1]:hi[1],lo[0]:hi[0]]
        region=np.zeros(tuple((hi-lo)[::-1]),np.uint8)
        for a,b in sections:cv2.fillConvexPoly(region,cv2.convexHull(uv[a:b]-lo),1)
        active=(region>0)&(current_masks[j][sl]==label)
        if active.sum()<18 or active.sum()<.18*region.sum():continue
        change=cv2.absdiff(live[j][sl],goal[j][sl]).max(2)[active]
        retained=(goal_masks[j][sl][active]==label).mean()
        if retained<.22 and (change>=12).mean()>.55:votes.append("moved")
        elif retained>.80 and (change<=8).mean()>.82:votes.append("stayed")
    return votes


def reconcile(plan,parts,seats,compatible,live,goal,masks,goal_masks,cameras,goal_cameras,aligned_wrist):
    """Check actor identity and count against the registered start and goal pictures."""
    votes={p["id"]:source_votes(p,live,goal,masks,goal_masks,cameras,aligned_wrist) for p in parts}
    assigned={g["part"] for g in plan}
    support={g["on"] for g in plan if g["on"]}
    by_id={p["id"]:p for p in parts}
    inferred=[]
    audit=[]
    for part in parts:
        name=part["id"]
        if name in assigned or name in support or "moved" not in votes[name]:continue
        goal_job=None
        if votes[name].count("moved")>=2 and "stayed" not in votes[name]:
            goal_job=visual_goal(part,seats,parts,compatible,masks,goal_masks,goal_cameras,set(),require_agreement=True)
        if goal_job is None:
            audit.append(dict(part=name,decision="uncertain",reason="possible missing actor"))
        else:inferred.append(dict(goal_job,image_verified=True))
    new_plan=[]
    for item in plan:
        name=item["part"]
        if item.get("clause")=="placement visible in goal images":
            verified=None
            if votes[name].count("moved")>=2 and "stayed" not in votes[name]:
                verified=visual_goal(by_id[name],seats,parts,compatible,masks,goal_masks,goal_cameras,
                                     set(),require_agreement=True)
            if verified is None:
                audit.append(dict(part=name,decision="uncertain",reason="source or destination lacks two-view confirmation"))
                continue
            new_plan.append(dict(verified,image_verified=True))
            audit.append(dict(part=name,decision="pictures",reason="source departure and destination confirmed"))
            continue
        if item.get("text_actor"):
            original=item["text_actor"]
            verified=votes[name].count("moved")>=2 and votes[original].count("stayed")>=2
            audit.append(dict(part=original,replacement=name,decision="pictures" if verified else "uncertain",
                              reason="text selector and source change disagree"))
        if item.get("unmentioned_actor"):
            verified=votes[name].count("moved")>=2
            audit.append(dict(part=name,decision="pictures" if verified else "uncertain",
                              reason="unmentioned actor inferred by goal fit"))
        stayed=votes[name].count("stayed")
        if not stayed or name in support:
            new_plan.append(item)
            continue
        if stayed<2 or "moved" in votes[name]:
            new_plan.append(item)
            audit.append(dict(part=name,decision="uncertain",reason="possible stationary actor"))
            continue
        targets=[g for g in inferred if by_id[g["part"]]["kind"]==by_id[name]["kind"] and
                 (g["seat"],g["pose"])==(item["seat"],item["pose"])]
        if len(targets)==1:
            replacement=targets[0]
            new_plan.append({**replacement,"on":item["on"] or replacement["on"]})
            inferred.remove(replacement)
            audit.append(dict(part=name,replacement=replacement["part"],decision="pictures",reason="actor replaced"))
        else:
            audit.append(dict(part=name,decision="pictures",reason="actor stationary in two views"))
    for g in inferred:
        occupants=[p for p in new_plan if p["seat"]==g["seat"] and g["seat"] not in (None,"tray")]
        if len(occupants)==1 and seats[g["seat"]]["kind"]=="hole_vertical":
            old=occupants[0]
            pair={by_id[job["part"]]["kind"]:job for job in (old,g)}
            if set(pair)=={"bolt","washer"}:
                bolt,washer=pair["bolt"],pair["washer"]
                ring=by_id[washer["part"]]["dimensions"]["hole"]
                diameter=by_id[bolt["part"]]["dimensions"]["diameter"]
                if ring>diameter and bolt["on"] in (None,washer["part"]):
                    index=new_plan.index(old)
                    new_plan[index:index+1]=[washer,{**bolt,"on":washer["part"]}]
                    audit.append(dict(part=g["part"],decision="pictures",reason="through assembly restored"))
                    continue
        if occupants:
            audit.append(dict(part=g["part"],decision="uncertain",reason="shared destination"))
        else:
            new_plan.append(g)
            audit.append(dict(part=g["part"],decision="pictures",reason="missing actor restored"))
    return new_plan,audit
