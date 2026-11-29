"""Acquire a low tripod from photographed table texture over a wider camera displacement."""
import cv2
import numpy as np
from .official_fixture import Camera
from .official_table_registration import LOW,STEP,table_camera
from .official_changed_parts import raster

def table_mask(image,fixture):
    h,w=image.shape
    y,x=np.mgrid[:h,:w]
    xy=LOW+STEP*np.stack((x,y),axis=2)
    local=(xy-fixture[:2,3])@fixture[:2,:2]
    valid=(cv2.erode(image,np.ones((9,9),np.uint8))>2)&(xy[:,:,0]>.24)&(abs(local)>[.18,.17]).any(2)
    return np.uint8(valid)*255

def keys(reference,side,transform):
    sift=cv2.SIFT_create(nfeatures=1000,contrastThreshold=.012,edgeThreshold=14)
    a,da=sift.detectAndCompute(reference,table_mask(reference,transform))
    b,db=sift.detectAndCompute(side,table_mask(side,transform))
    if da is None or db is None or min(len(da),len(db))<10:return [],[]
    matches=cv2.BFMatcher().knnMatch(da,db,k=2)
    p=[];q=[]
    for m,n in matches:
        if m.distance>.83*n.distance:continue
        x=np.array(a[m.queryIdx].pt)
        y=np.array(b[m.trainIdx].pt)
        if np.linalg.norm(y-x)>130:continue
        p.append(x);q.append(y)
    return p,q

def patches(reference,side,transform):
    good=table_mask(reference,transform)
    h,w=side.shape
    p=[];q=[]
    size=10
    search=58
    for y in range(26,h-26,24):
        for x in range(26,w-26,24):
            patch=reference[y-size:y+size+1,x-size:x+size+1]
            if not good[y,x] or patch.min()<3 or patch.std()<4:continue
            u,v=max(0,x-size-search),max(0,y-size-search)
            area=side[v:min(h,y+size+search+1),u:min(w,x+size+search+1)]
            values=cv2.matchTemplate(area,patch,cv2.TM_CCOEFF_NORMED)
            _,best,_,(i,j)=cv2.minMaxLoc(values)
            if best<.65:continue
            values[max(0,j-4):j+5,max(0,i-4):i+5]=-1.
            if best-values.max()<.055:continue
            p.append([x,y]);q.append([u+i+size,v+j+size])
    return p,q

def camera_from_matches(p,q,base,nominal,z):
    if len(p)<12:return None
    xy=LOW+STEP*np.asarray(p)
    observed=LOW+STEP*np.asarray(q)
    H,mask=cv2.findHomography(xy,observed,cv2.RANSAC,.005, maxIters=3000)
    if H is None:return None
    keep=mask.ravel()>0
    if keep.sum()<11 or np.any(np.ptp(xy[keep],axis=0)<.14):return None
    points=np.c_[xy[keep],np.full(keep.sum(),z)]
    uv=base.pixels(np.c_[observed[keep],np.full(keep.sum(),z)])
    return physical_camera(points,uv,nominal,z)

def physical_camera(points,uv,nominal,z):
    inside=((uv>[2,2])&(uv<[637,357])).all(1)
    points,uv=points[inside],uv[inside]
    if len(points)<10 or np.any(np.ptp(uv,axis=0)<[60,22]):return None
    optical=np.linalg.inv(nominal.base_from_optical)
    rv=cv2.Rodrigues(optical[:3,:3])[0]
    ok,rv,tv=cv2.solvePnP(points,uv,nominal.K,None,rv,optical[:3,3].copy(),True)
    if not ok:return None
    optical[:3,:3]=cv2.Rodrigues(rv)[0]
    optical[:3,3]=tv.ravel()
    transform=np.linalg.inv(optical)
    offset=transform[:3,3]-nominal.base_from_optical[:3,3]
    delta=transform[:3,:3]@nominal.base_from_optical[:3,:3].T
    if np.linalg.norm(offset)>.15 or np.linalg.norm(cv2.Rodrigues(delta)[0])>.24:return None
    cam=Camera(transform,nominal.K)
    residual=np.linalg.norm(cam.pixels(points)-uv,axis=1)
    if np.median(residual)>2.:return None
    return cam

def sensor_camera(reference,image,nominal,transform,z,debug=None):
    """Compare a predicted low-camera image of the tabletop with the native sensor raster."""
    t=nominal.base_from_optical
    plane=nominal.K@t[:3,:3].T@np.column_stack(([STEP,0,0],[0,STEP,0],np.r_[LOW,z]-t[:3,3]))
    predicted=cv2.warpPerspective(reference,plane,(640,360))
    valid=cv2.warpPerspective(table_mask(reference,transform),plane,(640,360),flags=cv2.INTER_NEAREST)
    valid=cv2.erode(valid,np.ones((9,9),np.uint8))
    actual=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    a=[];b=[]
    sift=cv2.SIFT_create(nfeatures=1400,contrastThreshold=.010,edgeThreshold=14)
    kp,dp=sift.detectAndCompute(predicted,valid)
    kq,dq=sift.detectAndCompute(actual,None)
    if dp is not None and dq is not None and len(dq)>=2:
        for m,n in cv2.BFMatcher().knnMatch(dp,dq,k=2):
            p,q=np.array(kp[m.queryIdx].pt),np.array(kq[m.trainIdx].pt)
            if m.distance<.83*n.distance and np.linalg.norm(p-q)<125:a.append(p);b.append(q)
    n_sift=len(a)
    origins=cv2.goodFeaturesToTrack(predicted,450,.006,6,mask=valid,blockSize=5)
    if origins is not None:
        cfg=dict(winSize=(29,29),maxLevel=4,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,32,.015))
        tracked,status,_=cv2.calcOpticalFlowPyrLK(predicted,actual,origins,None,**cfg)
        if tracked is not None:
            back,reverse,_=cv2.calcOpticalFlowPyrLK(actual,predicted,tracked,None,**cfg)
            if back is not None:
                keep=(status.ravel()>0)&(reverse.ravel()>0)&(np.linalg.norm((back-origins)[:,0],axis=1)<1.3)
                a.extend(origins[keep,0]);b.extend(tracked[keep,0])
    if debug is not None:debug.update(sift=n_sift,flow=len(a)-n_sift)
    if len(a)<12:return None
    xy=LOW+STEP*cv2.perspectiveTransform(np.float64(a).reshape(-1,1,2),np.linalg.inv(plane))[:,0]
    uv=np.float64(b)
    if debug is not None:debug.update(xy=xy,uv=uv)
    H,mask=cv2.findHomography(xy,uv,cv2.RANSAC,1.6,maxIters=5000)
    if H is None:return None
    keep=mask.ravel()>0
    if debug is not None:debug.update(inliers=int(keep.sum()),spread=np.ptp(xy[keep],axis=0))
    if keep.sum()<12 or np.any(np.ptp(xy[keep],axis=0)<.15):return None
    return physical_camera(np.c_[xy[keep],np.full(keep.sum(),z)],uv[keep],nominal,z)

def recover(reference,image,base,nominal,transform,z,*,sensor=False):
    if sensor:
        candidate=sensor_camera(reference,image,nominal,transform,z)
        if candidate is not None:
            refined=table_camera(reference,raster(image,candidate,z),candidate,transform,z)
            return refined if refined is not None else candidate
    side=raster(image,base,z)
    for detect in (keys,patches):
        p,q=detect(reference,side,transform)
        candidate=camera_from_matches(p,q,base,nominal,z)
        if candidate is None:continue
        refined=table_camera(reference,raster(image,candidate,z),candidate,transform,z)
        return refined if refined is not None else candidate
    return None
