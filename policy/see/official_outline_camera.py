"""Initialize a tripod from the stepped exterior of the calibrated cyan fixture."""
import cv2
import numpy as np
from scipy.optimize import least_squares,linear_sum_assignment
from scipy.spatial.transform import Rotation
from .official_fixture import Camera,Observation,rigid

def silhouette(uv,geometry):
    raster=np.zeros((360,640),np.uint8)
    for group in geometry.cuboids:
        hull=cv2.convexHull(np.rint(uv[group]).astype(np.int32))
        cv2.fillConvexPoly(raster,hull,1)
    shells,_=cv2.findContours(raster,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not shells:return None,raster
    return max(shells,key=cv2.contourArea),raster

def fit(geometry,image,nominal,pose):
    try:obs=Observation(image,nominal,geometry)
    except ValueError:return None
    xyz=geometry.world(geometry.solid,pose)
    start=nominal.base_from_optical
    def camera(x):
        return Camera(rigid(Rotation.from_rotvec(x[3:]).as_matrix()@start[:3,:3],start[:3,3]+x[:3]),nominal.K)
    best=None
    for epsilon in (1.9,3.2,4.5):
        observed=cv2.approxPolyDP(obs.contour.astype(np.float32),epsilon,True)[:,0]
        observed=observed[((observed>[2,2])&(observed<[637,357])).all(1)]
        if len(observed)<5:continue
        x=np.zeros(6)
        for _ in range(3):
            cam=camera(x)
            uv=cam.pixels(xyz)
            contour,_=silhouette(uv,geometry)
            if contour is None:break
            predicted=cv2.approxPolyDP(contour.astype(np.float32),epsilon,True)[:,0]
            nd=np.linalg.norm(predicted[:,None]-uv,axis=2)
            indices=np.unique(nd.argmin(1)[nd.min(1)<3.5])
            if len(indices)<5:break
            coords=uv[indices]
            # The survey determines the order of the corners even when the whole
            # silhouette moved tens of pixels due to the camera perturbation.
            aligned=observed.min(0)+(coords-predicted.min(0))*np.ptp(observed,axis=0)/np.maximum(1,np.ptp(predicted,axis=0))
            costs=np.linalg.norm(aligned[:,None]-observed,axis=2)
            a,b=linear_sum_assignment(costs)
            keep=costs[a,b]<max(9.,.095*np.linalg.norm(np.ptp(observed,axis=0)))
            ids,target=indices[a[keep]],observed[b[keep]]
            if len(ids)<5:break
            def residual(dx):
                err=camera(dx).pixels(xyz[ids])-target
                return np.r_[err.ravel(),dx[:3]/.055,dx[3:]/.08]
            span=np.r_[[.11]*3,[.23]*3]
            sol=least_squares(residual,x,bounds=(-span,span),loss="soft_l1",f_scale=1.5,max_nfev=45)
            x=sol.x
            cam=camera(x)
            _,mask=silhouette(cam.pixels(xyz),geometry)
            iou=(mask&obs.mask).sum()/max(1,(mask|obs.mask).sum())
            err=np.linalg.norm(cam.pixels(xyz[ids])-target,axis=1)
            score=iou-.008*np.median(err)-.05*np.linalg.norm(x[:3])
            if best is None or score>best[0]:best=(score,cam)
    return best[1] if best is not None and best[0]>.83 else None
