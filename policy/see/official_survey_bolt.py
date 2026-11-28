"""Compare a lying bolt against registered source silhouettes in two wrist photographs."""
import cv2
import numpy as np
from time import perf_counter
from . import official_perception as op
from .official_parts import shape,view_pixels,plane_xy
from .official_bolt_pose import basis

def features(image,target):
    source=image.astype(np.int16)
    delta=source-target
    grey=np.ptp(source,axis=2)
    absolute=np.abs(delta).max(2)
    # Bright metal, and metal in the fixture's shadow. Cast shadows are an
    # imperfect boundary; score poses against both independently.
    return [np.uint8((delta.min(2)>5)&(delta.max(2)>14)&(grey<52)),
            np.uint8((absolute>13)&(grey<40))]

def fit(item,camera,table,spec,points,sections,pitch):
    pos,mask,x,y=item
    scale=2
    shape_obs=cv2.resize(mask,None,fx=scale,fy=scale,interpolation=cv2.INTER_NEAREST)
    area=int(shape_obs.sum())
    best=None
    centroid=view_pixels(camera,pos[None])[0]
    z=table+(spec["diameter"]*np.cos(pitch)+(spec["length"]+spec["head_height"])*np.sin(pitch))*.5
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
            best=float(score),centre,rot
    return best

def table_ref(im,old,new,height):
    xy=np.array([[.2,-.45],[1.05,-.45],[1.05,.35],[.2,.35]])
    world=np.c_[xy,np.full(4,height)]
    H=cv2.getPerspectiveTransform(view_pixels(old,world).astype('f'),view_pixels(new,world).astype('f'))
    return cv2.warpPerspective(im,H,(640,360),borderMode=cv2.BORDER_CONSTANT)

def local_iou(cloud,sections,cam,masks):
    uv=np.rint(view_pixels(cam,cloud)).astype('i')
    lo=np.maximum([0,0],uv.min(0)-3)
    hi=np.minimum([640,360],uv.max(0)+4)
    if np.any(hi-lo<5):return 0.
    support=np.zeros(tuple((hi-lo)[::-1]),np.uint8)
    for a,b in sections:cv2.fillConvexPoly(support,cv2.convexHull(uv[a:b]-lo),1)
    if support.sum()<40:return 0.
    sl=np.s_[lo[1]:hi[1],lo[0]:hi[0]]
    return max(float((support&m[sl]).sum()/max(1,(support|m[sl]).sum())) for m in masks)

def candidates(v,home,second,centre,name,deadline):
    cams=[op.wrist(w['proprio']) for w in (home,second)]
    live=[op.decode(w['images']['wrist']) for w in (home,second)]
    target=op.decode(home['goal']['wrist'])
    warped=table_ref(target,*cams,v.fixture.table)
    views=[features(live[0],target),features(live[1],warped)]
    views[1]=[a*(warped.max(2)>0) for a in views[1]]
    ml=v.masks.predict(live[1])
    views[1].append(np.uint8(ml>0))
    spec=v.catalogue.specs[name]
    pts,sections=shape(spec)
    pitch=np.arctan2((spec['across_flats']-spec['diameter'])/2,spec['length'])
    output=[]
    for j,(cam,thresholds) in enumerate(zip(cams,views)):
        for m in thresholds:
            count,lab,stats,uvs=cv2.connectedComponentsWithStats(m)
            for i in range(1,count):
                if perf_counter()>=deadline:return []
                x,y,w,h,n=stats[i]
                if not 55<=n<=3800 or min(x,y)<3 or x+w>637 or y+h>357 or max(w,h)>110:continue
                pos=plane_xy(cam,uvs[i:i+1],v.fixture.table+.012)[0]
                if np.linalg.norm(pos[:2]-centre[:2])>.125:continue
                x0,y0=x-3,y-3
                item=(pos,np.uint8(lab[y0:y+h+3,x0:x+w+3]==i),x0,y0)
                ans=fit(item,cam,v.fixture.table,spec,pts,sections,pitch)
                if not ans or ans[0]<.58:continue
                score,p,R=ans
                peer=local_iou(pts@R.T+p,sections,cams[1-j],views[1-j])
                output.append((min(score,peer),score,peer,j,p,R))
    return sorted(output,key=lambda x:-(x[1]+x[2]))


def corroborated(vision,home,obs,first,deadline,failed_part=None):
    jobs=first.get("goals",[])
    goals=[g for g in jobs if failed_part is None or g["part"]==failed_part]
    if len(goals)!=1 or goals[0].get("on"):return None
    part=next((p for p in first["parts"] if p["id"]==goals[0]["part"]),None)
    if part is None or part["kind"]!="bolt" or (part["views"]!=1 and failed_part is None):return None
    original=np.asarray(part["T_base_part"])
    choices=candidates(vision,home,obs,original[:3,3],part["catalogue"],deadline)
    if not choices:return None
    minimum,a,b,_,centre,rotation=choices[0]
    if minimum<.56 or max(a,b)<.75 or (a+b)/2<.68:return None
    for _,x,y,_,p,R in choices[1:]:
        if (np.linalg.norm(p-centre)>.005 or rotation[:,0]@R[:,0]<.90) and a+b-x-y<.10:return None
    if np.linalg.norm(original[:3,3]-centre)<.003 and original[:3,0]@rotation[:,0]>.97:return None
    if any(p["id"]!=part["id"] and p["views"]>=2 and np.linalg.norm(
            np.asarray(p["T_base_part"])[:3,3]-centre)<.022 for p in first["parts"]):return None
    spec=vision.catalogue.specs[part["catalogue"]]
    pts,_=shape(spec)
    xyz=pts@rotation.T+centre
    T=np.asarray(first["T_base_fixture"])
    local=(xyz-T[:3,3])@T[:3,:3]
    for idx in vision.fixture.cuboids:
        box=vision.fixture.solid[idx]
        if np.any(((local>box.min(0)-.001)&(local<box.max(0)+.001)).all(1)):return None
    new_T=np.eye(4)
    new_T[:3,:3],new_T[:3,3]=rotation,centre
    axis=rotation[:,0]
    L,H=spec["length"],spec["head_height"]
    corrected=part|dict(T_base_part=new_T.tolist(),axis_base=axis.tolist(),views=2,
        confidence=dict(silhouette_iou=min(a,b),axis_margin=None,survey_wrist_iou=[a,b]),
        uncertain=[u for u in part["uncertain"] if u not in ("position","directed_axis")],
        points_base={k:(centre+d*axis).tolist() for k,d in (("tip",-(L+H)/2),("under_head",(L-H)/2),("head",L/2))})
    return first|dict(parts=[corrected if p is part else p for p in first["parts"]],survey=False,surveyed=True)

