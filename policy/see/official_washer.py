"""Locate the source of a moved washer from the two stationary camera pairs."""
import cv2
import numpy as np

def moved_washer(live,goal,cameras,fixture_pose,table,catalogue):
    # Rectify current/goal change onto the table. A washer has a changed annulus
    # surrounding an unchanged hole. Background beyond the outer rim is also unchanged.
    step=.002
    xs=.20+np.arange(490)*step
    ys=-.62+np.arange(620)*step
    corner_idx=np.float32([[0,0],[len(xs)-1,0],[len(xs)-1,len(ys)-1],[0,len(ys)-1]])
    xy=np.column_stack([xs[corner_idx[:,0].astype(int)],ys[corner_idx[:,1].astype(int)]])
    delta=[np.float32(np.clip((cv2.absdiff(a,b).max(2).astype(float)-5)/22,0,1)) for a,b in zip(live[1:],goal[1:])]
    x,y=np.meshgrid(xs-fixture_pose[0],ys-fixture_pose[1])
    c,s=np.cos(fixture_pose[2]),np.sin(fixture_pose[2])
    in_fixture=(abs(c*x+s*y)<.128)&(abs(-s*x+c*y)<.118)
    best=None
    for name,spec in catalogue.specs.items():
        if spec["kind"]!="washer":continue
        z=table+spec["thickness"]
        outer=spec["outer_diameter"]/(2*step)
        inner=spec["inner_diameter"]/(2*step)
        n=int(np.ceil(outer+4))
        gy,gx=np.mgrid[-n:n+1,-n:n+1]
        radius=np.hypot(gx,gy)
        ring=(radius>=inner+.3)&(radius<=outer-.4)
        hole=radius<max(1.5,inner-1)
        surround=(radius>outer+1)&(radius<=outer+3.5)
        kernel=(ring/ring.sum()-.5*hole/hole.sum()-.5*surround/surround.sum()).astype("float32")
        scores=[]
        for cam,change in zip(cameras[1:],delta):
            uv=cam.pixels(np.c_[xy,np.full(4,z)]).astype("float32")
            transform=cv2.getPerspectiveTransform(uv,corner_idx)
            raster=cv2.warpPerspective(change,transform,(len(xs),len(ys)))
            scores.append(cv2.filter2D(raster,-1,kernel,borderType=cv2.BORDER_CONSTANT))
        lo,hi=np.minimum(*scores),np.maximum(*scores)
        evidence=.60*hi+.40*lo
        evidence[in_fixture]=-1
        iy,ix=np.unravel_index(evidence.argmax(),evidence.shape)
        strength=float(evidence[iy,ix])
        if strength<.30 or hi[iy,ix]<.43 or (best and best["score"]>=strength):continue
        best=dict(kind="washer",catalogue=name,pos=np.array([xs[ix],ys[iy],table+spec["thickness"]/2]),
                  rot=np.eye(3),score=strength,views=int(1+(lo[iy,ix]>.16)),overlap=strength,
                  refs=(-1,-1,-1),axis_margin=None,method="source_ring_change")
    return best
