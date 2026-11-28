"""Classify the goal bolt using the two fixed views of the tray."""
import cv2
import numpy as np
from .official_parts import KINDS, shape, view_pixels, yaw_rot


def classify(part, tray, slots, live_masks, goal_masks, goal_cameras):
    dimensions=part["dimensions"]
    points,sections=shape(dict(dimensions,kind="bolt"))
    base=np.array(tray["centre_base"])
    fixture_R=yaw_rot(tray["yaw_base"])
    poses=(yaw_rot(tray["yaw_base"]+np.pi/2),fixture_R@np.array([[0,1,0],[0,0,-1],[-1,0,0]]))
    heights=(dimensions["across_flats"]/2,(dimensions["length"]+dimensions["head_height"])/2)
    label=1+KINDS.index("bolt")
    votes=[]
    for view in (1,2,0):
        camera=goal_cameras[view]
        best=[0.,0.]
        for slot in range(slots):
            centre=base+((2*slot+1)/slots-1)*tray["tray_inner_half_xy"][1]*fixture_R[:,1]
            outlines=[]
            for rotation,height in zip(poses,heights):
                centre[2]=tray["floor_z_base"]+height
                outlines.append(np.rint(view_pixels(camera,points@rotation.T+centre)).astype(np.int32))
            both=np.vstack(outlines)
            lo=np.maximum(0,both.min(0)-4)
            hi=np.minimum([640,360],both.max(0)+5)
            if np.any(hi-lo<6):
                continue
            sl=np.s_[lo[1]:hi[1],lo[0]:hi[0]]
            # In the goal pictures the object has appeared in the tray. Foreground
            # that was there at the start supplies weaker evidence of its outline.
            g=goal_masks[view][sl]
            present=(g==label).astype(np.float32)+.55*((g>0)&(g!=label))
            if view:
                present*=np.where(live_masks[view][sl]>0,.45,1.)
            for i,outline in enumerate(outlines):
                silhouette=np.zeros(tuple((hi-lo)[::-1]),np.uint8)
                for a,b in sections:
                    cv2.fillConvexPoly(silhouette,cv2.convexHull(outline[a:b]-lo),1)
                area=int(silhouette.sum())
                if area<14:
                    continue
                # Small calibration differences can displace both hypotheses.
                padded=np.pad(present.astype(np.float32),2)
                overlap=cv2.matchTemplate(padded,silhouette.astype(np.float32),cv2.TM_CCORR).max()
                dice=2*float(overlap)/max(1.,area+float(present.sum()))
                best[i]=max(best[i],dice)
        high=int(best[1]>best[0])
        decision=("lying","standing")[high] if best[high]>=.42 and best[high]-best[1-high]>=.09 else "unsure"
        votes.append(dict(vote=decision,lying=round(best[0],3),standing=round(best[1],3)))
    choices=[v["vote"] for v in votes]
    decision=next((pose for pose in ("lying","standing") if choices.count(pose)>=2
                   and all(v in (pose,"unsure") for v in choices)),"unsure")
    return decision,votes


def apply(plans, parts, seats, live_masks, goal_masks, cameras):
    by_id={p["id"]:p for p in parts}
    tray_jobs=[g for g in plans if g.get("seat")=="tray"]
    bolts=[g for g in tray_jobs if by_id[g["part"]]["kind"]=="bolt"]
    for job in bolts:
        word=job.get("pose")=="standing" and job.get("clause")!="placement visible in goal images"
        # More than one bolt requires slot-to-actor association before using a pose.
        picture,votes=(classify(by_id[job["part"]],seats["tray"],len(tray_jobs),live_masks,goal_masks,cameras)
                       if len(bolts)==1 else ("unsure",[]))
        if word or picture=="standing":
            job["pose"]="standing"
        else:
            job["pose"]=None
        job["tray_pose"]=dict(words_standing=word,pictures=picture,side_votes=votes[:2],wrist_vote=votes[2] if len(votes)>2 else None)
        job["pose_unsure"]=not word and picture=="unsure"
