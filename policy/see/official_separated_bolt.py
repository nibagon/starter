"""Check a moving wrist silhouette when a tripod mask joins it to a second bolt."""
import cv2
import numpy as np
from time import perf_counter
from .official_parts import component_lists, pair_iou, plane_xy, shape, view_pixels
from .official_bolt_pose import basis, fit_bolt, refine_standing_tip
from .official_nut_pose import edge_maps
from .official_occluded_source import features, fit, obstruction
from .official_survey_bolt import local_iou
from .official_reinspection import supported_bolt


def compare_silhouettes(cam, streams, first, second, persistent):
    """Compare both shapes on the same pixels, including shank pixels above a nut."""
    shapes = [(np.rint(view_pixels(cam, xyz)).astype(np.int32), sections) for xyz,sections in (first,second)]
    uv = np.concatenate([p for p,_ in shapes])
    lo = np.maximum([0,0],uv.min(0)-3)
    hi = np.minimum([640,360],uv.max(0)+4)
    if min(hi-lo)<4:
        return 0.,0.
    scores=[]
    for pts,sections in shapes:
        mask=np.zeros(tuple((hi-lo)[::-1]),np.uint8)
        for a,b in sections:
            cv2.fillConvexPoly(mask,cv2.convexHull(pts[a:b]-lo),1)
        mask[persistent[lo[1]:hi[1],lo[0]:hi[0]]]=0
        scores.append(max(np.count_nonzero(mask & img[lo[1]:hi[1],lo[0]:hi[0]]) /
                          max(1,np.count_nonzero(mask | img[lo[1]:hi[1],lo[0]:hi[0]])) for img in streams))
    return tuple(scores)


def recover(v, parts, live, goal, masks, cams, transform, deadline):
    bolts = [p for p in parts if p["kind"] == "bolt"]
    if not bolts or getattr(v,"survey_side_quality",{}).get("right", {}).get("poor", True):
        return
    lists = component_lists(masks, cams, v.fixture)
    wrist, right = cams[0], cams[2]
    diff = [features(live[i], goal[i]) for i in (0, 2)]
    persistent=(masks[2]>0)&(np.max(cv2.absdiff(live[2],goal[2]),axis=2)<12)
    def cloud(p):
        points, sections = shape(v.catalogue.specs[p["catalogue"]])
        return points @ p["rot"].T + p["pos"], sections
    def agreement(p, cam, images):
        xyz, sections = cloud(p)
        return local_iou(xyz, sections, cam, images)
    # When a well-supported moving bolt and a second corroborated bolt exist, a
    # wrist-only object in a visibly empty part of the tripod image is a false detection.
    if len(bolts) >= 3:
        confirmed = [p for p in bolts if p["views"] >= 2]
        if len(confirmed) >= 2 and any(agreement(p,wrist,diff[0])>.64 and agreement(p,right,diff[1])>.46 for p in confirmed):
            for p in bolts:
                if p["refs"][0]<0 or p["views"]!=1:
                    continue
                xyz, sections=cloud(p)
                uv=view_pixels(right,xyz)
                if np.all((uv>[3,3]) & (uv<[636,356])) and not obstruction(xyz,right,transform,v.fixture).any():
                    if local_iou(xyz,sections,right,[np.uint8(masks[2]>0)])<.04 and agreement(p,wrist,diff[0])<.07:
                        parts[:]=[other for other in parts if other is not p]
    for idx, blob in enumerate(lists[0]):
        if perf_counter() >= deadline:
            return
        x,y,r,b = blob["box"]
        if min(x,y)<4 or r>635 or b>355 or not 80<=blob["area"]<=2300 or blob["span"]>100:
            continue
        mid=plane_xy(wrist,blob["uv"][None],v.fixture.table+.025)[0]
        near=min(parts,key=lambda p: np.linalg.norm(p["pos"][:2]-mid[:2]))
        distance=np.linalg.norm(near["pos"][:2]-mid[:2])
        old=near if distance<.043 else None
        if old is not None:
            if old["kind"]=="washer" or (old["kind"]=="nut" and old["views"]>=2):
                continue
            if old["kind"]=="bolt":
                if abs(old["rot"][2,0])<.45 or abs(old["rot"][2,0])>.95:
                    continue
                if supported_bolt(old,v.catalogue.specs[old["catalogue"]],transform,v.fixture,cloud(old)[0]):
                    continue
        elif blob["vote"][0]<.6:
            continue
        patch=np.zeros((b-y+8,r-x+8),np.uint8)
        off=np.array([x-4,y-4])
        cv2.fillPoly(patch,[(blob["contour"]-off).astype(np.int32)],1)
        if max(np.sum(patch*m[y-4:b+4,x-4:r+4])/max(1,patch.sum()) for m in diff[0])<.52:
            continue
        source=(mid,patch,x-4,y-4)
        choices=[]
        for name,spec in v.catalogue.specs.items():
            if spec["kind"]!="bolt":
                continue
            xyz,sections=shape(spec)
            pitch=np.arctan2((spec["across_flats"]-spec["diameter"])/2,spec["length"])
            model=(name,spec,xyz,sections,pitch)
            for pose in ("standing","lying"):
                if old is not None and old["kind"]=="nut" and pose!="standing":
                    continue
                fit_result=fit(source,wrist,v,[model],pose=pose)
                if fit_result is None or fit_result[0]<.72:
                    continue
                wrist_q,_,pos,rot=fit_result
                if pose=="standing":
                    refined=refine_standing_tip(dict(kind="bolt",pos=pos,rot=rot),spec,live[0],wrist,v.fixture.table)
                    pos=refined["pos"]
                points=xyz@rot.T+pos
                uv=view_pixels(right,points)
                # Only revisit crowded parts: the tripod segmentation actually
                # overlaps a separate, already recognized bolt at this location.
                neighbours=[p for p in bolts if p is not old and np.linalg.norm(p["pos"][:2]-pos[:2])>.035 and p["refs"][2]>=0]
                shared=max((pair_iou(uv,sections,lists[2][p["refs"][2]]) for p in neighbours),default=0.)
                if shared<.16:
                    continue
                if obstruction(points,right,transform,v.fixture).mean()>.48:
                    continue
                wrist_delta=local_iou(points,sections,wrist,diff[0])
                side_delta=local_iou(points,sections,right,diff[1])
                if wrist_delta<.54 or side_delta<.25:
                    continue
                choices.append((.45*wrist_q+.15*wrist_delta+.4*side_delta,side_delta,wrist_q,name,pos,rot))
        if not choices:
            continue
        choices.sort(key=lambda c:-c[0])
        score,side,wrist_q,name,pos,rot=choices[0]
        if score<.60 or (len(choices)>1 and score-choices[1][0]<.045):
            continue
        part=dict(kind="bolt",catalogue=name,pos=pos,rot=rot,score=score,views=2,overlap=wrist_q,
                  axis_margin=None,refs=(idx,-1,-1),method="separated_bolt")
        if old is not None:
            confirmed_lean=False
            if old["kind"]=="nut" and rot[2,0]<-.95:
                yaw=np.arctan2(transform[1,0],transform[0,0])
                # Exclude the upright posture from this comparison. The
                # competing hypothesis must touch both the table and the face.
                lean_seed=dict(part,rot=basis(yaw,-np.pi/3))
                fit_pose=fit_bolt(lean_seed,v.catalogue,v.fixture,np.r_[transform[:2,3],yaw],cams,edge_maps(live),lists)
                if -.95<fit_pose["rot"][2,0]<-.45 and supported_bolt(fit_pose,v.catalogue.specs[name],transform,v.fixture,cloud(fit_pose)[0]):
                    lean_q,stand_q=compare_silhouettes(right,diff[1],cloud(fit_pose),cloud(part),persistent)
                    if lean_q>stand_q+.06 and agreement(fit_pose,wrist,diff[0])>.58:
                        part=fit_pose
                        confirmed_lean=(abs(old["rot"][2,2])<.3 and blob["vote"][0]>.78 and
                                        fit_pose.get("edge_quality",0)>.70 and lean_q>.60)
            new_q,old_q=compare_silhouettes(right,diff[1],cloud(part),cloud(old),persistent)
            # A leaning pose also needs a supporting face. A detached lean
            # sharing its wrist contour with the neighbour cannot be the actor.
            conflicting_ref = old["kind"]=="bolt" and old["refs"][0]!=idx and any(
                p is not old and p["refs"][0]==old["refs"][0] for p in bolts)
            if new_q<old_q+.055 and not (confirmed_lean and new_q>=old_q-.015) and not (conflicting_ref and name==old["catalogue"] and rot[2,0]>-.2):
                continue
        if old is None:
            parts.append(part)
        else:
            parts[next(i for i,p in enumerate(parts) if p is old)]=part
