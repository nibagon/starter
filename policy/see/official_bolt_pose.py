"""Use table contact and the surveyed block face to refine a detected bolt."""
import cv2
import numpy as np
from .official_parts import DIRS, ring, view_pixels

def body(spec):
    L,H=spec["length"],spec["head_height"]
    lo,hi=-(L+H)/2,(L-H)/2
    shaft=np.vstack([ring(spec["diameter"]/2,z,20) for z in (lo,hi)])[:,[2,0,1]]
    a=np.arange(6)*np.pi/3
    head=np.vstack([np.column_stack([np.full(6,x),np.cos(a)*spec["across_flats"]/np.sqrt(3),
                                      np.sin(a)*spec["across_flats"]/np.sqrt(3)]) for x in (hi,hi+H)])
    return shaft,head

def basis(yaw,elev):
    c,s=np.cos(yaw),np.sin(yaw)
    co,si=np.cos(elev),np.sin(elev)
    return np.array([[c*co,-s,-c*si],[s*co,c,-s*si],[si,0,co]])

def fit_bolt(p,catalogue,fixture,pose,cameras,maps,lists):
    axis=p["rot"][:,0]
    centre=p["pos"]
    if axis[2]>.55:return p
    idx=int(np.rint((-np.pi/2-fixture.nominal[2])/(np.pi/2)))%4
    direction=np.array([np.cos(pose[2]+idx*np.pi/2),np.sin(pose[2]+idx*np.pi/2)])
    edge=fixture.spec["block"]["xy"[idx%2]][1 if idx<2 else 0]
    face=pose[:2]+direction*abs(edge)*.001
    tangent=np.array([-direction[1],direction[0]])
    off=(centre[:2]-face)@direction
    along=(centre[:2]-face)@tangent
    az=np.arctan2(axis[1],axis[0])
    best=None
    for name,spec in catalogue.specs.items():
        if spec["kind"]!="bolt":continue
        weak=p["overlap"]<.68 and axis[2]<-.45
        if name!=p["catalogue"] and not weak:continue
        L,H,d,w=[spec[k] for k in ("length","head_height","diameter","across_flats")]
        shaft,head=body(spec)
        grid=np.arange(-5,6)*.0035
        xy=centre[:2]+np.stack(np.meshgrid(grid,grid),axis=-1).reshape(-1,2)
        candidates=[]
        if axis[2]>-.55:
            elev=np.arctan2((w-d)/2,L)
            z=fixture.table+(d*np.cos(elev)+(L+H)*np.sin(elev))/2
            for a in az+np.radians(np.arange(-8,9,2)):
                candidates.append((basis(a,elev),np.c_[xy,np.full(len(xy),z)]))
        else:
            if axis[2]<-.93:
                for a in az+np.radians([0,20,40]):
                    candidates.append((basis(a,-np.pi/2),np.c_[xy,np.full(len(xy),fixture.table+(L+H)/2)]))
            if -.01<off<(L+H)*.65+.035:
                angles=np.radians(np.arange(12,53,2))
                for theta in angles:
                    c,s=np.cos(theta),np.sin(theta)
                    R=basis(np.arctan2(direction[1],direction[0]),theta-np.pi/2)
                    normal_distance=(s*(L+H)+c*d)/2
                    line=face+direction*normal_distance+(along+grid[:,None])*tangent
                    z=fixture.table+(c*(L+H)+s*w)/2
                    candidates.append((R,np.c_[line,np.full(len(line),z)]))
        for R,centres in candidates:
            score=np.zeros(len(centres))
            total=np.zeros(len(centres))
            for j,(cam,field) in enumerate(zip(cameras,maps)):
                if p["refs"][j]<0:continue
                points=[]
                for geom in (shaft,head):
                    rel=geom@R.T
                    uv=view_pixels(cam,rel+centres.mean(axis=0))
                    hull=cv2.convexHull(uv.astype("float32"),returnPoints=False).ravel()
                    a,b=rel[hull],np.roll(rel[hull],-1,axis=0)
                    for start,end in zip(a,b):
                        n=max(1,int(np.ceil(np.linalg.norm(start-end)/.005)))
                        points.extend(start+(end-start)*((np.arange(n)+.5)/n)[:,None])
                pix=np.rint(view_pixels(cam,np.asarray(points)[None,:,:]+centres[:,None,:])).astype(int)
                x,y=pix[...,0],pix[...,1]
                visible=(x>0)&(y>0)&(x<639)&(y<359)
                wgt=visible.sum(axis=1)
                # The wrist extrinsics come directly from the reported palm. The
                # side cameras have residual pose error after fixture registration.
                weight=np.where((j==0)&(wgt>.55*len(points)),6.,1.)
                photo=(field[y.clip(0,359),x.clip(0,639)]*visible).sum(axis=1)/np.maximum(wgt,1)
                outline=view_pixels(cam,np.vstack([shaft,head])@R.T+centres[:,None,:]).clip([0,0],[639,359])
                observed=lists[j][p["refs"][j]]["support"]
                residual=(outline@DIRS.T).max(axis=1)-observed
                silhouette=np.mean(np.exp(-.08*residual**2),axis=1)
                score+=weight*(.52*photo+.48*silhouette)
                total+=weight*(wgt>0)
            score=score/np.maximum(total,1)-.04*np.minimum(2,np.linalg.norm(centres[:,:2]-centre[:2],axis=1)/.012)
            if name!=p["catalogue"]:score-=.045
            i=score.argmax()
            if best is None or score[i]>best[0]:best=(score[i],name,R,centres[i])
    if best is None:return p
    value,name,R,pos=best
    return p|dict(catalogue=name,rot=R,pos=pos,edge_quality=float(value))
