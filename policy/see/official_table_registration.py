"""Align the visible tabletop texture in each fixed camera to the calibrated wrist."""
import cv2
import numpy as np
from .official_fixture import Camera

STEP=.0025
LOW=np.array([.18,-.67])
WIDTH,HEIGHT=364,530
CORNERS=np.float32([[0,0],[WIDTH-1,0],[WIDTH-1,HEIGHT-1],[0,HEIGHT-1]])


def raster(image,cam,z):
    xy=LOW+CORNERS*STEP
    uv=cam.pixels(np.c_[xy,np.full(4,z)]).astype(np.float32)
    transform=cv2.getPerspectiveTransform(uv,CORNERS)
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    return cv2.warpPerspective(gray,transform,(WIDTH,HEIGHT))


def table_camera(reference,side,cam,fixture,z):
    """Recover metric optical pose from planar patches seen in both camera images."""
    xy=[]; matched=[]
    invR=fixture[:2,:2]
    size,search=13,10
    for y in range(25,HEIGHT-25,20):
        for x in range(25,WIDTH-25,20):
            centre=LOW+np.array([x,y])*STEP
            local=(centre-fixture[:2,3])@invR
            if centre[0]<.24 or np.all(abs(local)<[.17,.16]):continue
            patch=reference[y-size:y+size+1,x-size:x+size+1]
            if patch.min()<3 or patch.std()<4:continue
            k=size+search
            area=side[y-k:y+k+1,x-k:x+k+1]
            if area.min()<2:continue
            values=cv2.matchTemplate(area,patch,cv2.TM_CCOEFF_NORMED)
            j,i=np.unravel_index(values.argmax(),values.shape)
            best=values[j,i]
            if best<.55 or min(i,j)<1 or max(i,j)>=2*search:continue
            runner=values.copy()
            runner[max(0,j-3):j+4,max(0,i-3):i+4]=-1
            if best-runner.max()<.065:continue
            def sub(a,b,c):return float(np.clip(.5*(a-c)/min(-.0001,a+c-2*b),-.7,.7))
            dx=sub(values[j,i-1],best,values[j,i+1])
            dy=sub(values[j-1,i],best,values[j+1,i])
            xy.append(centre)
            matched.append(centre+STEP*np.array([i+dx-search,j+dy-search]))
    if len(xy)<14:return None
    xy=np.array(xy);matched=np.array(matched)
    H,inliers=cv2.findHomography(xy,matched,cv2.RANSAC,.004)
    if H is None:return None
    keep=inliers.ravel()>0
    if keep.sum()<12 or np.any(np.ptp(xy[keep],axis=0)<.17):return None
    points=np.c_[xy[keep],np.full(keep.sum(),z)]
    uv=cam.pixels(np.c_[matched[keep],np.full(keep.sum(),z)])
    origin=np.linalg.inv(cam.base_from_optical)
    rv=cv2.Rodrigues(origin[:3,:3])[0]
    ok,rv,tv=cv2.solvePnP(points,uv,cam.K,None,rv,origin[:3,3].copy(),True)
    if not ok:return None
    optical=np.eye(4)
    optical[:3,:3]=cv2.Rodrigues(rv)[0]
    optical[:3,3]=tv.ravel()
    corrected=np.linalg.inv(optical)
    if np.linalg.norm(corrected[:3,3]-cam.base_from_optical[:3,3])>.06:return None
    refined=Camera(corrected,cam.K)
    residual=np.linalg.norm(refined.pixels(points)-uv,axis=1)
    if np.median(residual)>1.8:return None
    return refined
