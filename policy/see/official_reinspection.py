"""Relocate original part identities for a conservative table retry from the home pose."""
from time import perf_counter

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .official_bolt_pose import fit_bolt, refine_standing_tip
from .official_fixture import register_side, rigid, wrist
from .official_nut_pose import edge_maps, fit_nut
from .official_parts import (component_lists, estimate_parts, pair_iou,
                                  refine_flat_washer, shape, view_pixels, work_roi, yaw_rot)
from .official_perception import CAMERAS, decode

# Radians at the public survey pose, expressed in joint order from proprioception.
HOME_Q=np.array([-2.932028,-1.278959,-2.076159,-1.365526,1.570474,.615173307])


def table_clearance(cloud,fixture,footprint):
    local=(cloud-fixture[:3,3])@fixture[:3,:3]
    half=np.asarray(footprint)*.0005
    return float(np.maximum(local[:,:2].min(0)-half,-local[:,:2].max(0)-half).max())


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
        if table_clearance(cloud,fixture,vision.fixture.spec["footprint"])<.030:continue
        if abs(cloud[:,2].min()-vision.fixture.table)>.008:continue
        overlaps=sorted((pair_iou(view_pixels(cam,cloud),sections,items[i])
                         for cam,items,i in zip(cameras,lists,part["refs"]) if i>=0),reverse=True)
        # Thin rings and the two ends of a bolt give weak centre/axis cues in
        # partial silhouettes. Require a closer outline match in both views.
        minimum={"washer":.70,"bolt":.62,"nut":.46}[kind]
        if len(overlaps)<2 or overlaps[1]<minimum:continue
        if kind=="bolt" and .34<abs(part["rot"][2,0])<.96:continue
        found.append(part|dict(confidence=float(overlaps[1])))
    return found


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
