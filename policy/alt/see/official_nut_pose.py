"""Fit the visible outlines and bore of a table-supported nut to native RGB edges."""
import cv2
import numpy as np

from .official_parts import DIRS, shape, view_pixels

def edge_maps(images):
    maps=[]
    for img in images:
        gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        edges=cv2.Canny(cv2.GaussianBlur(gray,(3,3),.6),18,54,L2gradient=True)
        dist=cv2.distanceTransform(255-edges,cv2.DIST_L2,3)
        maps.append(np.exp(-.40*dist**2))
    return maps

def templates(spec):
    af,h=spec["across_flats"],spec["thickness"]
    a=np.arange(6)*np.pi/3
    radial=np.column_stack([np.cos(a),np.sin(a),np.zeros(6)])
    tangent=radial[:,[1,0,2]]*[-1,1,1]
    normal=np.array([0.,0.,1.])
    groups=[]
    # The chamfer of the visual mesh leaves less straight wall near the corners.
    for face in (-1,1):
        line=af/2*radial[:,None]+np.linspace(-.23,.23,7)[None,:,None]*af*tangent[:,None]+face*.39*h*normal
        groups.append((line.reshape(-1,3),np.repeat(radial,7,axis=0),np.tile(face*normal,(42,1)),False))
        phi=np.arange(24)*np.pi/12
        hole=np.stack([np.cos(phi)*spec["hole"]/2,np.sin(phi)*spec["hole"]/2,np.full(24,face*.49*h)],axis=1)
        groups.append((hole,np.tile(face*normal,(24,1)),np.zeros((24,3)),True))
    return groups

def rotation(angle,edge):
    # local X is one of six equivalent outward flat normals. On its side choose
    # that local normal straight down; the face axis lies in the support plane.
    c,s=np.cos(angle),np.sin(angle)
    if edge:return np.array([[0,-s,c],[0,c,s],[-1,0,0.]])
    return np.array([[c,-s,0],[s,c,0],[0,0,1.]])

def fit_nut(part,spec,cameras,maps,table,lists,recover=False,both=False):
    groups=templates(spec)
    vertices,_=shape(spec)
    radius=spec["across_flats"]/2
    def evaluate(edge,angles,xy):
        z=table+(radius if edge else spec["thickness"]/2)
        centres=np.column_stack([xy,np.full(len(xy),z)])
        R=np.array([rotation(a,edge) for a in angles])
        mid=centres.mean(axis=0)
        scores=np.zeros((len(R),len(xy)))
        weights=np.zeros_like(scores)
        for j,(cam,field) in enumerate(zip(cameras,maps)):
            toward=cam.base_from_optical[:3,3]-mid
            toward/=np.linalg.norm(toward)
            observed=np.zeros_like(scores)
            denom=np.zeros_like(scores)
            for pts,n1,n2,hole in groups:
                rel=pts@R.transpose(0,2,1)
                front=(n1@R.transpose(0,2,1))@toward
                if hole:vis=np.maximum(0,front-.30)*.8
                else:
                    side=(n2@R.transpose(0,2,1))@toward
                    vis=np.where(front*side<0,1.,.0)
                uv=view_pixels(cam,rel[:,None,:,:]+centres[None,:,None,:])
                ij=np.rint(uv).astype(int)
                x,y=ij[...,0],ij[...,1]
                inside=(x>=1)&(y>=1)&(x<639)&(y<359)
                w=vis[:,None,:]*inside
                observed+=(w*field[y.clip(0,359),x.clip(0,639)]).sum(2)
                denom+=w.sum(2)
            valid=denom>14
            # A camera with no segmented component may still see a clean outline.
            weight=(5. if j==0 else 1.) if part["refs"][j]>=0 else .45
            weights+=valid*weight
            photo=np.divide(observed,np.maximum(denom,1))
            if part["refs"][j]>=0:
                cloud=(vertices@R.transpose(0,2,1))[:,None]+centres[None,:,None,:]
                outline=view_pixels(cam,cloud).clip([0,0],[639,359])
                support=lists[j][part["refs"][j]]["support"]
                residual=(outline@DIRS.T).max(axis=2)-support
                photo=.55*photo+.45*np.exp(-.10*residual**2).mean(axis=2)
            scores+=photo*valid*weight
        scores/=np.maximum(weights,.1)
        if not recover:
            scores-=.05*np.linalg.norm(xy-part["pos"][:2],axis=1)/.005
        k,i=np.unravel_index(scores.argmax(),scores.shape)
        return float(scores[k,i]),centres[i],angles[k],edge
    def grid(c,step,n):
        t=np.arange(-n,n+1)*step
        return c+np.stack(np.meshgrid(t,t),axis=-1).reshape(-1,2)
    coarse=grid(part["pos"][:2],.004,4)
    initial_edge=abs(part["rot"][2,2])<.7
    states=(False,True) if recover or both or (initial_edge and part["views"]==1) else (initial_edge,)
    picks=[]
    for e in states:
        angles=np.radians(np.arange(0,180 if e else 60,10))
        if e and initial_edge and not recover:
            initial=np.arctan2(part["rot"][1,2],part["rot"][0,2])
            angles=initial+np.radians([-4,0,4])
        picks.append(evaluate(e,angles,coarse))
    best=max(picks,key=lambda p:p[0])
    val,pos,angle,e=best
    fine_angles=angle+np.radians(np.arange(-8,9,2))
    if e and initial_edge and not recover:fine_angles=np.array([initial])
    fine=evaluate(e,fine_angles,grid(pos[:2],.001,3))
    val,pos,angle,e=fine
    R=rotation(angle,e)
    if e:
        # Label the equivalent flats using the public on_edge spawn convention:
        # the outward local normal at +60 degrees points into the table.
        R=R@rotation(-np.pi/3,False)
    return part|dict(pos=pos,rot=R,edge_quality=val)
