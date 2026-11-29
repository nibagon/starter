"""Relocate original part identities for a conservative table retry from the home pose."""
from time import perf_counter

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .official_bolt_pose import fit_bolt, refine_standing_tip
from .official_fixture import register_side, rigid, wrist
from .official_nut_pose import edge_maps, fit_nut
from .official_parts import (component_lists, estimate_parts, fit_anchor, pair_iou,
                                  refine_flat_washer, shape, view_pixels, work_roi, yaw_rot)
from .official_perception import CAMERAS, decode

# Radians at the public survey pose, expressed in joint order from proprioception.
HOME_Q=np.array([-2.932028,-1.278959,-2.076159,-1.365526,1.570474,.615173307])


def table_clearance(cloud,fixture,footprint):
    local=(cloud-fixture[:3,3])@fixture[:3,:3]
    half=np.asarray(footprint)*.0005
    return float(np.maximum(local[:,:2].min(0)-half,-local[:,:2].max(0)-half).max())


def supported_bolt(part,spec,fixture,geometry,cloud):
    """Check table contact at the head and, for an inclined bolt, contact at a block face."""
    axis=part["rot"][:,0]
    if axis[2]>-.48 or abs(cloud[:,2].min()-geometry.table)>.006:return False
    half=np.asarray(geometry.spec["footprint"])*.0005
    if axis[2]<-.96:
        # A head on the table can stand immediately beside the block. A seated
        # or tray-supported head has its projection inside the footprint.
        return table_clearance(cloud,fixture,geometry.spec["footprint"])>=.002
    centre=(part["pos"]-fixture[:3,3])@fixture[:3,:3]
    direction=axis@fixture[:3,:3]
    tip=centre-.5*(spec["length"]+spec["head_height"])*direction
    head=centre+.5*spec["length"]*direction
    block=geometry.spec["block"]
    bounds=.001*np.asarray([block["x"],block["y"]])
    if np.max(abs(head[:2])-half)<.30*spec["across_flats"]:return False
    for i in (0,1):
        j=1-i
        outward=np.sign(direction[i])
        face=bounds[i,int(outward>0)]
        gap=outward*(tip[i]-face)
        if (abs(direction[i])>.85*np.linalg.norm(direction[:2]) and
                -.003<=gap<=.5*spec["diameter"]+.005 and
                bounds[j,0]-.003<=tip[j]<=bounds[j,1]+.003 and .010<tip[2]<.001*block["top_z"]+.005):
            return True
    return False


def remember_bolts(parts,jobs,live,goal,cameras,aligned):
    """Keep small, object-specific RGB samples from the first look for occluded retries."""
    wanted={g.get(k) for g in jobs for k in ("part","on")}
    reference={}
    for part in parts:
        if part["id"] not in wanted or part["kind"]!="bolt" or part["rot"][2,0]>-.48:continue
        spec=dict(part["dimensions"],kind="bolt")
        points,sections=shape(spec)
        cloud=points@part["rot"].T+part["pos"]
        samples=[]
        for j,(image,target,camera) in enumerate(zip(live,goal,cameras)):
            if j==0 and not aligned:continue
            uv=np.rint(view_pixels(camera,cloud)).astype(np.int32)
            region=np.zeros(image.shape[:2],np.uint8)
            for a,b in sections:cv2.fillConvexPoly(region,cv2.convexHull(uv[a:b]),1)
            # Pick only pixels that belonged to the source in the goal comparison.
            valid=(region>0)&(cv2.absdiff(image,target).max(2)>22)
            y,x=np.nonzero(valid)
            if len(x)<35:continue
            take=np.linspace(0,len(x)-1,min(300,len(x))).astype(int)
            x,y=x[take],y[take]
            samples.append((j,x,y,image[y,x].copy(),target[y,x].copy()))
        reference[part["id"]]=(part["pos"].copy(),part["rot"][:,0].copy(),samples)
    return reference


def still_at_source(vision,expected,part,live):
    for old in expected.get("parts",[]):
        if old["catalogue"]!=part["catalogue"]:continue
        reference=getattr(vision,"retry_bolt_sources",{}).get(old["id"])
        if reference is None:continue
        pos,axis,samples=reference
        if np.linalg.norm(part["pos"]-pos)>.006 or part["rot"][:,0]@axis<.992:continue
        votes=0
        for j,x,y,source,empty in samples:
            # A few millimetres of part motion or HOME tracking error can shift
            # the whole patch one pixel. Use one displacement for every sample.
            for dx,dy in ((0,0),(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)):
                current=live[j][(y+dy).clip(0,359),(x+dx).clip(0,639)].astype(np.int16)
                distance=np.abs(current-source).max(1)
                background=np.abs(current-empty).max(1)
                if np.mean((distance<15)&(distance+10<background))>=.60:
                    votes+=1
                    break
        if votes>=2:return True
    return False


def directed_fit(proposal,vision,pose,cameras,edges,lists):
    fit=lambda p:fit_bolt(p,vision.catalogue,vision.fixture,pose,cameras,edges,lists)
    first=fit(proposal)
    if abs(first["rot"][2,0])>.34:return first
    reverse=fit(proposal|dict(rot=yaw_rot(np.pi)@proposal["rot"]))
    def score(p):
        spec=vision.catalogue.specs[p["catalogue"]]
        points,sections=shape(spec)
        cloud=points@p["rot"].T+p["pos"]
        overlap=[pair_iou(view_pixels(cam,cloud),sections,items[i])
                 for cam,items,i in zip(cameras,lists,p["refs"]) if i>=0]
        return .5*p.get("edge_quality",0.)+.5*np.mean(overlap)
    difference=score(first)-score(reverse)
    if abs(difference)<.025:return None
    return first if difference>0 else reverse


def upright_proposals(vision,catalogue,prior,cameras,lists,deadline):
    """Refit a known bolt size to live components, including partially visible outlines."""
    bank=vision.catalogue.bank["bolt"]
    keep=(np.asarray(bank["names"])==catalogue)&(bank["rot"][:,2,0]<-.48)
    subset=dict(rel=bank["rel"][keep],rot=bank["rot"][keep],names=np.asarray(bank["names"])[keep],sections=bank["sections"])
    picks=[]
    for j in (0,2,1):
        for item in lists[j]:
            if perf_counter()>=deadline:return picks
            if item["area"]<12 or item["span"]>150:continue
            p=fit_anchor(j,item,"bolt",lists,cameras,subset,vision.fixture.table,cropped=True)
            if p is not None and p["views"]>=2 and p["overlap"]>=.50:picks.append(p)
    if prior[2,0]<-.48:
        points,sections=shape(vision.catalogue.specs[catalogue])
        cloud=points@prior[:3,:3].T+prior[:3,3]
        overlaps=[]
        refs=[]
        for camera,items in zip(cameras,lists):
            uv=view_pixels(camera,cloud)
            value,i=max(((pair_iou(uv,sections,item),i) for i,item in enumerate(items)),default=(0.,-1))
            refs.append(i if value>.18 else -1)
            if value>.18:overlaps.append(value)
        if len(overlaps)>=2:
            picks.append(dict(kind="bolt",catalogue=catalogue,pos=prior[:3,3],rot=prior[:3,:3],refs=tuple(refs),
                              views=len(overlaps),overlap=float(np.mean(overlaps)),score=float(np.mean(overlaps)),axis_margin=None))
    return sorted(picks,key=lambda p:p["overlap"],reverse=True)


def observations(vision,obs,expected,deadline):
    live=[decode(obs["images"][name]) for name in CAMERAS]
    fixture=np.asarray(expected["T_base_fixture"],float)
    if fixture.shape!=(4,4) or not np.isfinite(fixture).all():return []
    pose=np.r_[fixture[:2,3],np.arctan2(fixture[1,0],fixture[0,0])]
    cameras=[wrist(obs["proprio"])]
    for index,name in enumerate(CAMERAS[1:],1):
        camera=getattr(vision,"side_cameras",{}).get(name)
        if camera is None:
            camera=register_side(vision.fixture,live[index],vision.fixture.cameras[name],pose)
        if camera is None:return []
        cameras.append(camera)
    masks=[vision.masks.predict(im,work_roi(cam,vision.fixture)) for im,cam in zip(live,cameras)]
    lists=component_lists(masks,cameras,vision.fixture)
    parts=estimate_parts(masks,cameras,vision.fixture,vision.catalogue,refine=True,lists=lists,deadline=deadline)
    edges=edge_maps(live)
    wanted={g.get(k) for g in expected.get("goals",[]) for k in ("part","on")}
    wanted_bolts={p["catalogue"] for p in expected.get("parts",[]) if p.get("id") in wanted and p.get("kind")=="bolt"}
    for catalogue in wanted_bolts:
        priors=[p for p in expected["parts"] if p["catalogue"]==catalogue]
        if len(priors)!=1:continue
        if any(p["catalogue"]==catalogue and p["views"]>=2 and p["overlap"]>.75 for p in parts):continue
        prior=np.asarray(priors[0]["T_base_part"])
        alternatives=upright_proposals(vision,catalogue,prior,cameras,lists,deadline)
        extra=[]
        for p in alternatives:
            if any(np.linalg.norm(p["pos"]-q["pos"])<.008 and p["rot"][:,0]@q["rot"][:,0]>.97 for q in extra):continue
            extra.append(p|dict(retry_size_prior=True))
            if len(extra)>=3:break
        parts.extend(extra)
    found=[]
    for part in parts:
        if perf_counter()>=deadline:break
        if part["views"]<2:continue
        kind=part["kind"]
        spec=vision.catalogue.specs[part["catalogue"]]
        if kind=="bolt":
            part=directed_fit(part,vision,pose,cameras,edges,lists)
            if part is None:continue
            spec=vision.catalogue.specs[part["catalogue"]]
            part=refine_standing_tip(part,spec,live[0],cameras[0],vision.fixture.table)
        elif kind=="nut":
            part=fit_nut(part,spec,cameras,edges,vision.fixture.table,lists,recover=True)
        elif kind=="washer":
            measurements=[]
            for ref,image,camera in zip(part["refs"],live,cameras):
                if ref<0:continue
                fit=refine_flat_washer(part,spec,image,camera,vision.fixture.table)
                if fit is not part:measurements.append(fit["pos"])
            if len(measurements)<2:continue
            measurements=np.array(measurements)
            distances=np.linalg.norm(measurements[:,None]-measurements[None],axis=2)
            np.fill_diagonal(distances,np.inf)
            i,j=np.unravel_index(distances.argmin(),distances.shape)
            if distances[i,j]>.005:continue
            part=part|dict(pos=.5*(measurements[i]+measurements[j]),rot=np.eye(3))
        points,sections=shape(spec)
        cloud=points@part["rot"].T+part["pos"]
        if kind=="bolt" and part["refs"][0]<0 and abs(part["rot"][2,0])<.34:
            # For a lying bolt near the wrist frame edge, the side-camera fits
            # can agree on the direction but slide along the table by a centimetre.
            uv=view_pixels(cameras[0],cloud)
            if np.any(uv.min(0)<[3,3]) or np.any(uv.max(0)>[636,356]):continue
        supported=(kind=="bolt" and part["catalogue"] in wanted_bolts and
                   supported_bolt(part,spec,fixture,vision.fixture,cloud))
        if not supported and table_clearance(cloud,fixture,vision.fixture.spec["footprint"])<.030:continue
        if abs(cloud[:,2].min()-vision.fixture.table)>.008:continue
        overlaps=sorted((pair_iou(view_pixels(cam,cloud),sections,items[i])
                         for cam,items,i in zip(cameras,lists,part["refs"]) if i>=0),reverse=True)
        # Thin rings and the two ends of a bolt give weak centre/axis cues in
        # partial silhouettes. Require a closer outline match in both views.
        minimum={"washer":.70,"bolt":.62,"nut":.46}[kind]
        if supported and len(overlaps)>=2 and overlaps[0]>=.76 and still_at_source(vision,expected,part,live):
            minimum=.34
        if len(overlaps)<2 or overlaps[1]<minimum:continue
        if kind=="bolt" and .34<abs(part["rot"][2,0])<.96 and not supported:continue
        duplicate=next((i for i,p in enumerate(found) if p["catalogue"]==part["catalogue"] and
                        np.linalg.norm(p["pos"]-part["pos"])<.012),None)
        if duplicate is None:found.append(part|dict(confidence=float(overlaps[1])))
        elif overlaps[1]>found[duplicate]["confidence"]:found[duplicate]=part|dict(confidence=float(overlaps[1]))
    rejected=set()
    for i,first in enumerate(found):
        for j,second in enumerate(found[:i]):
            if first["catalogue"]==second["catalogue"] or not (first.get("retry_size_prior") or second.get("retry_size_prior")):continue
            if sum(a>=0 and a==b for a,b in zip(first["refs"],second["refs"]))<2:continue
            # The same two component observations cannot identify two different bolts.
            if first["confidence"]<second["confidence"]+.08:rejected.add(i)
            if second["confidence"]<first["confidence"]+.08:rejected.add(j)
    return [p for i,p in enumerate(found) if i not in rejected]


def locate_again(vision,obs,expected,*,budget_seconds=5.):
    """Return one row per step-zero part. A missing pose means the retry must abstain.

    Inputs are the current three camera JPEGs and proprioception at HOME_Q, plus
    the original survey packet. Confidence is the second-best silhouette IoU.
    """
    if not isinstance(expected,dict) or not isinstance(expected.get("parts"),list):return []
    parts=expected["parts"]
    if not all(isinstance(p,dict) and "id" in p and "catalogue" in p for p in parts):return []
    rows=[dict(id=p["id"],catalogue=p["catalogue"],T_base_part=None,on_table=False,confidence=0.) for p in parts]
    try:
        q=np.asarray(obs["proprio"]["joint_pos"],float)
        if q.shape!=(6,) or not np.isfinite(q).all() or np.max(abs(q-HOME_Q))>.04:return rows
        deadline=perf_counter()+budget_seconds
        found=observations(vision,obs,expected,deadline)
        for catalogue in {p["catalogue"] for p in parts}:
            old=[i for i,p in enumerate(parts) if p["catalogue"]==catalogue]
            new=[p for p in found if p["catalogue"]==catalogue]
            if not new:continue
            # A seated member of an identical group could have swapped places with
            # its neighbour. A single end photograph cannot attribute that move.
            if len(old)>1 and len(new)!=len(old):continue
            origins=np.array([np.asarray(parts[i]["T_base_part"])[:3,3] for i in old])
            costs=np.linalg.norm(origins[:,None]-np.array([p["pos"] for p in new])[None],axis=2)
            for a,b in zip(*linear_sum_assignment(costs)):
                # A unique catalogue may move far. Identical instances need a close, unambiguous anchor.
                if len(old)>1 and (costs[a,b]>.025 or np.min(np.delete(costs[:,b],a))<costs[a,b]+.035):continue
                if len(new)>1 and np.min(np.delete(costs[a],b))<costs[a,b]+.035:continue
                p=new[b]
                T=rigid(p["rot"],p["pos"])
                if not np.isfinite(T).all():continue
                packet_part=parts[old[a]].copy()
                for key in ("support_flat_index","support_flat_normal_base","support_flat_normal_local","points_base"):
                    packet_part.pop(key,None)
                kind=p["kind"]
                axis=T[:3,0 if kind=="bolt" else 2]
                uncertain=[]
                if kind=="bolt":
                    dim=packet_part["dimensions"]
                    length,height=dim["length"],dim["head_height"]
                    packet_part["points_base"]={key:(T[:3,3]+offset*axis).tolist() for key,offset in
                                      (("tip",-(length+height)/2),("under_head",(length-height)/2),("head",(length+height)/2))}
                    if p.get("axis_margin") is None or p["axis_margin"]<.012:uncertain.append("directed_axis")
                elif kind=="nut" and abs(T[2,2])<.8:
                    uncertain.append("face_normal_sign")
                    packet_part.update(support_flat_index=1,support_flat_normal_base=[0.,0.,-1.],
                                       support_flat_normal_local=(-T[2,:3]).tolist())
                else:uncertain.append("flat_yaw" if kind=="nut" else "yaw_unobservable")
                packet_part.update(T_base_part=T.tolist(),axis_base=axis.tolist(),views=p["views"],score=float(p["score"]),
                                   uncertain=uncertain,confidence=dict(silhouette_iou=p["confidence"],axis_margin=p.get("axis_margin")))
                rows[old[a]].update(T_base_part=T.tolist(),on_table=True,confidence=p["confidence"],packet_part=packet_part)
        return rows
    except (ValueError,KeyError,IndexError,TypeError,ArithmeticError,MemoryError,np.linalg.LinAlgError,cv2.error):
        return [dict(id=r["id"],catalogue=r["catalogue"],T_base_part=None,on_table=False,confidence=0.) for r in rows]
