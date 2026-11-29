"""Locate the source of a moved washer from the two stationary camera pairs."""
import cv2
import numpy as np

def moved_washer(live,goal,cameras,fixture_pose,table,catalogue,occupied=()):
    # Rectify current/goal change onto the table. A washer has a changed annulus
    # surrounding an unchanged hole. Background beyond the outer rim is also unchanged.
    step=.002
    xs=.20+np.arange(490)*step
    ys=-.62+np.arange(620)*step
    delta=[np.float32(np.clip((cv2.absdiff(a,b).max(2).astype(float)-5)/22,0,1)) for a,b in zip(live[1:],goal[1:])]
    x,y=np.meshgrid(xs-fixture_pose[0],ys-fixture_pose[1])
    c,s=np.cos(fixture_pose[2]),np.sin(fixture_pose[2])
    in_fixture=(abs(c*x+s*y)<.128)&(abs(-s*x+c*y)<.118)
    excluded=in_fixture.copy()
    for part in occupied:
        excluded |= (xs[None,:]-part["pos"][0])**2+(ys[:,None]-part["pos"][1])**2 < .035**2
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
            origin=np.array([xs[0],ys[0],z])-cam.base_from_optical[:3,3]
            transform=cam.K@cam.base_from_optical[:3,:3].T@np.column_stack(([step,0,0],[0,step,0],origin))
            raster=cv2.warpPerspective(change,transform,(len(xs),len(ys)),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
            if occupied:
                visible=cv2.warpPerspective(np.ones_like(change),transform,(len(xs),len(ys)),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
                values=[]
                coverage=[]
                for region in (ring,hole,surround):
                    weight=(region/region.sum()).astype("float32")
                    fraction=cv2.filter2D(visible,-1,weight,borderType=cv2.BORDER_CONSTANT)
                    coverage.append(fraction)
                    values.append(cv2.filter2D(raster,-1,weight,borderType=cv2.BORDER_CONSTANT)/np.maximum(.15,fraction))
                score=values[0]-.5*(values[1]+values[2])
                partial=cv2.filter2D(raster,-1,kernel,borderType=cv2.BORDER_CONSTANT)
                scores.append(np.where(np.minimum.reduce(coverage)>.15,score,partial))
            else:
                scores.append(cv2.filter2D(raster,-1,kernel,borderType=cv2.BORDER_CONSTANT))
        lo,hi=np.minimum(*scores),np.maximum(*scores)
        evidence=.60*hi+.40*lo
        evidence[excluded]=-1
        if occupied:
            evidence[(lo<.12)&(hi<.68)]=-1
        iy,ix=np.unravel_index(evidence.argmax(),evidence.shape)
        strength=float(evidence[iy,ix])
        if strength<.30 or hi[iy,ix]<.43 or (best and best["score"]>=strength):continue
        best=dict(kind="washer",catalogue=name,pos=np.array([xs[ix],ys[iy],table+spec["thickness"]/2]),
                  rot=np.eye(3),score=strength,views=int(1+(lo[iy,ix]>.16)),overlap=strength,
                  refs=(-1,-1,-1),axis_margin=None,method="source_ring_change")
    return best
