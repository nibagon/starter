"""Check competing initial poses against foreground removed in the goal views."""
import cv2
import numpy as np
from .official_parts import component_lists,estimate_parts,pair_iou,shape
from .official_table_registration import HEIGHT,LOW,STEP,WIDTH,table_camera
from .official_nut_pose import rotation


def raster(image,camera,z):
    # The low camera has workspace corners behind its optical centre. Project
    # the table grid directly so clipping those corners cannot rotate the grid.
    transform=camera.base_from_optical
    origin=np.r_[LOW,z]-transform[:3,3]
    h=camera.K@transform[:3,:3].T@np.column_stack(([STEP,0,0],[0,STEP,0],origin))
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    return cv2.warpPerspective(gray,h,(WIDTH,HEIGHT),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)


def changed_parts(vision,parts,live,goal,masks,cameras,transform,deadline):
    z=vision.fixture.table
    views=list(cameras)
    right=table_camera(raster(live[0],views[0],z),raster(live[2],views[2],z),views[2],transform,z)
    if right is not None:
        views[2]=right
        left=table_camera(raster(live[2],right,z),raster(live[1],views[1],z),views[1],transform,z)
        if left is not None:views[1]=left
    changed=[]
    for image,target,mask in zip(live,goal,masks):
        delta=cv2.absdiff(image,target).max(2)
        brighter=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY).astype(np.int16)-cv2.cvtColor(target,cv2.COLOR_BGR2GRAY)
        neutral=np.ptp(image.astype(np.int16),axis=2)<35
        changed.append(np.where((delta>=14)&((mask>0)|((brighter>18)&neutral)),np.maximum(mask,1),0).astype(np.uint8))
    lists=component_lists(changed,views,vision.fixture)
    altered=estimate_parts(changed,views,vision.fixture,vision.catalogue,refine=True,lists=lists,deadline=deadline,cropped=True)
    for alt in altered:
        lean=alt["kind"]=="bolt" and -.97<alt["rot"][2,0]<-.52
        edge=alt["kind"]=="nut" and abs(alt["rot"][2,2])<.30
        flat_bolt=alt["catalogue"]=="bolt_m16x50" and abs(alt["rot"][2,0])<.32
        if not (lean or edge or flat_bolt) or alt["views"]<2:continue
        near=[(np.linalg.norm(q["pos"]-alt["pos"]),i) for i,q in enumerate(parts) if q["kind"]==alt["kind"]]
        dist,index=min(near,default=(np.inf,-1))
        existing=parts[index] if dist<.055 else None
        if existing is not None:
            if existing["catalogue"]!=alt["catalogue"]:continue
            if lean and -.97<existing["rot"][2,0]<-.52:continue
            if edge and abs(existing["rot"][2,2])<.5:continue
            if flat_bolt:
                if existing["rot"][:,0]@alt["rot"][:,0]>.3:continue
                if existing["views"]>=2 and existing["overlap"]>.68:continue
        elif not lean:continue
        def support(p):
            spec=vision.catalogue.specs[p["catalogue"]]
            pts,sections=shape(spec)
            world=pts@p["rot"].T+p["pos"]
            return np.array([pair_iou(cam.pixels(world),sections,items[i]) for cam,items,i in zip(views,lists,alt["refs"]) if i>=0])
        candidate=support(alt)
        original=support(existing) if existing is not None else np.zeros_like(candidate)
        minimum=.045 if flat_bolt else .14
        if sum(candidate>.55)<2 or np.mean(candidate-original)<minimum:continue
        if flat_bolt:
            from .official_reinspection import directed_fit
            from .official_nut_pose import edge_maps
            pose=np.r_[transform[:2,3],np.arctan2(transform[1,0],transform[0,0])]
            refined=directed_fit(alt,vision,pose,views,edge_maps(live),lists)
            if refined is None or refined["rot"][:,0]@alt["rot"][:,0]<.85:continue
            alt=refined
        if edge:
            # A nut supported on a flat has a horizontal face axis. Keep the
            # packet's convention that flat index one is the supporting flat.
            normal=alt["rot"][:,2]
            yaw=np.arctan2(normal[1],normal[0])
            spec=vision.catalogue.specs[alt["catalogue"]]
            alt=alt|dict(rot=rotation(yaw,True)@rotation(-np.pi/3,False),
                         pos=np.r_[alt["pos"][:2],z+.5*spec["across_flats"]])
        if existing is not None:parts[index]=alt
        elif not any(np.linalg.norm(q["pos"]-alt["pos"])<.04 for q in parts):parts.append(alt)
