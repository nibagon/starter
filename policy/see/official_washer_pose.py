"""Fit both concentric washer rims in cameras registered to the tabletop."""
import numpy as np
from .official_rim import RimImage,circle,xy_grid
from .official_parts import view_pixels


def fit_washer_ring(part,spec,views,table):
    centre=np.asarray(part["pos"])[:2]
    inner=spec["inner_diameter"]/2
    outer=spec["outer_diameter"]/2
    h=spec["thickness"]
    z=table+h
    rings=[circle(radius,z,48) for radius in (inner,outer)]
    usable=[]
    for image,cam in views:
        uv=view_pixels(cam,rings[1][0]+[*centre,0])
        if np.mean(np.all((uv>1)&(uv<[638,358]),axis=1))<.30:continue
        usable.append((RimImage(image),cam))
    if not usable:return part
    def search(centres):
        total=np.zeros(len(centres))
        weight=np.zeros(len(centres))
        for field,cam in usable:
            arc=[]
            for ring in rings:
                e,vis=field.scores(cam,*ring,centres)
                sums=e.reshape(-1,8,6).sum(2)
                n=vis.reshape(-1,8,6).sum(2)
                arc.append(np.where(n>=3,sums/np.maximum(n,1),np.nan))
            combined=np.minimum(*arc)
            mask=np.isfinite(combined)
            n=mask.sum(1)
            mean=np.nansum(combined,axis=1)/np.maximum(n,1)
            w=np.where(n>=4,n/8,0.)
            total+=w*mean
            weight+=w
        return total/np.maximum(1.,weight)
    coarse=xy_grid(centre,.0025,12)
    scores=search(coarse)
    if scores.max()<38:return part
    fine=xy_grid(coarse[scores.argmax()],.0004,5)
    values=search(fine)
    xy=fine[values.argmax()]
    return part|dict(pos=np.r_[xy,table+h/2],rot=np.eye(3),rim_quality=float(values.max()))
