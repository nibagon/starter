"""Measure the side cameras' contribution to actor XY error on a known height plane."""
import argparse
import json
from pathlib import Path
import numpy as np
import cv2
from . import official_perception as op
from .official_changed_parts import raster
from .official_parts import plane_xy,view_pixels
from .official_table_registration import LOW,STEP,table_camera

def correlation(reference,candidate,transform):
    """Check patch correlations at locations between the calibration grid points."""
    a,b=[cv2.GaussianBlur(im,(3,3),.7).astype(np.float32) for im in (reference,candidate)]
    mean=lambda im:cv2.blur(im,(15,15))
    m,n=mean(a),mean(b)
    va=np.maximum(0,mean(a*a)-m*m)
    vb=np.maximum(0,mean(b*b)-n*n)
    rho=(mean(a*b)-m*n)/np.sqrt(np.maximum(1,va*vb))
    valid=(va>9)&(vb>9)&(cv2.erode(reference,np.ones((15,15),np.uint8))>2)&(cv2.erode(candidate,np.ones((15,15),np.uint8))>2)
    h,w=reference.shape
    y,x=np.mgrid[33:h-25:17,37:w-25:17]
    xy=LOW+STEP*np.stack((x,y),axis=2)
    loc=(xy-transform[:2,3])@transform[:2,:2]
    use=valid[y,x]&(xy[:,:,0]>.24)&(abs(loc)>[.17,.16]).any(2)
    values=rho[y[use],x[use]]
    return float(np.quantile(values,.67)) if len(values)>=12 else None

def registered(vision,imgs,pose,wr,*,chain=False,consensus=False,wide=False,outline=False,register=None,quality=None):
    wide=wide or outline
    views=[wr]
    for i,name in enumerate(op.CAMERAS[1:],1):
        nominal=vision.cameras[name]
        fit=(register or op.register_side)(vision,imgs[i],nominal,pose)
        views.append(fit if fit is not None else nominal)
    transform=op.rigid(op.yaw_rot(pose[2]),[*pose[:2],vision.table])
    plane=[raster(im,c,vision.table) for im,c in zip(imgs,views)]
    right=table_camera(plane[0],plane[2],views[2],transform,vision.table)
    if wide:
        from .official_wide_side import recover
        nominal=vision.cameras["right"]
        def wrist_score(cam):
            if cam is None:return -1.
            q=correlation(plane[0],raster(imgs[2],cam,vision.table),transform)
            return q if q is not None else -1.
        qr=wrist_score(right)
        if qr<.48:
            broad=recover(plane[0],imgs[2],nominal,nominal,transform,vision.table)
            score=wrist_score(broad)
            if score>.40 and score>qr+.035:right,qr=broad,score
        if quality is not None:
            quality.update(left=dict(texture_score=None,poor=True),right=dict(texture_score=qr if qr>=0 else None,poor=qr<.40))
    left=None if chain else table_camera(plane[0],plane[1],views[1],transform,vision.table)
    if (consensus or wide) and right is not None:
        right_plane=raster(imgs[2],right,vision.table)
        through=table_camera(right_plane,plane[1],views[1],transform,vision.table)
        choices=[]
        for cam in [c for c in (views[1],left,through) if c is not None]:
            candidate=raster(imgs[1],cam,vision.table)
            vals=[correlation(ref,candidate,transform) for ref in (plane[0],right_plane)]
            valid=[a for a in vals if a is not None]
            if valid:choices.append((np.mean(valid),cam))
        if choices:left=max(choices,key=lambda pair:pair[0])[1]
    if left is None and right is not None:
        left=table_camera(raster(imgs[2],right,vision.table),plane[1],views[1],transform,vision.table)
    if left is None and chain:
        left=table_camera(plane[0],plane[1],views[1],transform,vision.table)
    if wide and right is not None:
        right_plane=raster(imgs[2],right,vision.table)
        def support(cam):
            if cam is None:return -1.
            q=correlation(right_plane,raster(imgs[1],cam,vision.table),transform)
            return q if q is not None else -1.
        best=support(left)
        if outline and best<.56:
            from .official_outline_camera import fit as fit_outline
            init=fit_outline(vision,imgs[1],vision.cameras["left"],pose)
            if init is not None:
                fine=table_camera(right_plane,raster(imgs[1],init,vision.table),init,transform,vision.table)
                for candidate in (init,fine):
                    value=support(candidate)
                    if value>.25 and value>best+.025:left,best=candidate,value
        if best<.52:
            nominal=vision.cameras["left"]
            for start in (nominal,views[1]):
                candidate=recover(right_plane,imgs[1],start,nominal,transform,vision.table)
                score=support(candidate)
                if score>.40 and score>best+.035:
                    left,best=candidate,score
                if best>=.60:break
        if quality is not None:
            quality.update(left=dict(texture_score=best if best>=0 else None,poor=best<.40))
    return views,[wr,left,right]

