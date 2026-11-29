"""Check a lifted bolt against its expected body pose in the calibrated wrist image."""
import base64
from functools import lru_cache
import json
import os
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .official_bolt_pose import body
from .official_fixture import wrist
from .official_masks import PartMasks

# Public ISO 4017 kit dimensions in metres (shank diameter, length, head height, across flats).
SIZES = {"bolt_m16x50":(.016,.050,.010,.024), "bolt_m24x70":(.024,.070,.015,.036),
         "bolt_m30x100":(.030,.100,.0187,.046)}


@lru_cache(maxsize=3)
def meshes(catalogue):
    return body(dict(zip(("diameter","length","head_height","across_flats"),SIZES[catalogue])))


def outlines(cam, T, shapes):
    hulls=[]
    for shape in shapes:
        uv=cam.pixels(shape@T[:3,:3].T+T[:3,3]).astype(np.float32)
        indices=cv2.convexHull(uv,returnPoints=False).ravel()
        hulls.append((shape[indices],uv[indices]))
    points, angles, regions=[],[],[]
    for j,(corners,pixels) in enumerate(hulls):
        for k in range(len(corners)):
            v=pixels[k-1]-pixels[k]
            length=np.linalg.norm(v)
            if length<2:
                continue
            normal=np.arctan2(v[1],v[0])+np.pi/2
            count=max(2,int(np.ceil(length/3)))
            for t in (np.arange(count)+.5)/count:
                uv=pixels[k]+t*v
                if cv2.pointPolygonTest(hulls[1-j][1],tuple(uv),True) > 1:
                    continue
                points.append(corners[k]*(1-t)+corners[k-1]*t)
                angles.append(normal)
                regions.append(j)
    return np.asarray(points),np.asarray(angles),np.asarray(regions)


@lru_cache(maxsize=1)
def deployed_masks():
    root=Path(os.environ.get("RC_WEIGHTS_DIR","/weights"))/"part_masks_v1"
    manifest=json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    return PartMasks(str(root/manifest["file"]))


def measure(obs, expected, catalogue, masks=None):
    """Fit the directed axis and origin. The caller can leave bolt roll at its expected value."""
    if catalogue not in SIZES:
        return None
    T=np.asarray(expected,float)
    if T.shape!=(4,4) or not np.isfinite(T).all():
        return None
    image=obs["images"]["wrist"]
    if not isinstance(image,np.ndarray):
        data=base64.b64decode(image) if isinstance(image,str) else image
        image=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    if image is None or image.ndim!=3:
        return None
    cam=wrist(obs["proprio"])
    optical=cam.base_from_optical[:3,:3]
    if (T[:3,3]-cam.base_from_optical[:3,3])@optical[:,2] < .055:
        return None
    points,normals,regions=outlines(cam,T,meshes(catalogue))
    if len(points)<18 or min(np.count_nonzero(regions==j) for j in (0,1))<5:
        return None
    uv0=cam.pixels(points@T[:3,:3].T+T[:3,3])
    lo=np.maximum(0,np.floor(uv0.min(axis=0)-24).astype(int))
    hi=np.minimum(image.shape[1::-1],np.ceil(uv0.max(axis=0)+25).astype(int))
    if min(hi-lo)<20 or np.mean(np.all((uv0>=lo+1)&(uv0<hi-2),axis=1))<.8:
        return None
    tile=image[lo[1]:hi[1],lo[0]:hi[0]]
    masks=masks if masks is not None else deployed_masks()
    segmentation=masks.predict(tile)>0
    gray=cv2.GaussianBlur(cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY),(3,3),.65)
    edges=cv2.Canny(gray,18,50,L2gradient=True)>0
    gx=cv2.Sobel(gray,cv2.CV_32F,1,0)
    gy=cv2.Sobel(gray,cv2.CV_32F,0,1)
    ori=np.arctan2(gy,gx)
    bins=8
    indices=np.rint(normals*bins/np.pi).astype(int)%bins
    fields=np.stack([cv2.distanceTransform(np.uint8(~(edges&(np.abs(np.cos(ori-i*np.pi/bins))>.86))),
                                            cv2.DIST_L2,cv2.DIST_MASK_PRECISE).clip(0,15) for i in range(bins)])
    def transform(v):
        result=T.copy()
        result[:3,3]+=optical@v[:3]*.001
        result[:3,:3]=T[:3,:3]@Rotation.from_rotvec(np.deg2rad([0.,v[3],v[4]])).as_matrix()
        return result
    def distances(v):
        current=transform(v)
        pix=cam.pixels(points@current[:3,:3].T+current[:3,3])-lo
        pix=np.clip(pix,[0,0],hi-lo-2)
        x,y=pix.astype(int).T
        dx,dy=(pix-pix.astype(int)).T
        return ((1-dy)*((1-dx)*fields[indices,y,x]+dx*fields[indices,y,x+1])
                +dy*((1-dx)*fields[indices,y+1,x]+dx*fields[indices,y+1,x+1]))
    def residual(v):
        return np.r_[distances(v),v*np.array([.75,.75,1.8,.58,.58])]
    sol=least_squares(residual,np.zeros(5),bounds=([-12]*3+[-18]*2,[12]*3+[18]*2),
                      loss="soft_l1",f_scale=1.35,max_nfev=22)
    ds=distances(sol.x)
    agreement=[float(np.mean(np.exp(-.5*(ds[regions==j]/1.6)**2))) for j in (0,1)]
    result=transform(sol.x)
    for shape in meshes(catalogue):
        pixels=cam.pixels(shape@result[:3,:3].T+result[:3,3])-lo
        interior=np.zeros(gray.shape,np.uint8)
        cv2.fillConvexPoly(interior,cv2.convexHull(np.rint(pixels).astype(np.int32)),1)
        core=cv2.erode(interior,np.ones((3,3),np.uint8))>0
        agreement.append(float(segmentation[core].mean()) if core.any() else 0.)
    return result, agreement, float(np.linalg.norm(sol.x[:3])), float(np.linalg.norm(sol.x[3:]))


def accepts(quality, shift_mm, tilt_deg):
    shaft_edge,head_edge,shaft_fill,head_fill=quality
    return (shaft_edge>=.48 and head_edge>=.56 and .5*(shaft_fill+head_fill)>=.15
            and max(shaft_fill,head_fill)>.20 and shift_mm<=5 and tilt_deg<=5)


def side_depth(obs, pose, catalogue, cameras, masks):
    """Search the weak wrist-depth dimension along its viewing ray using both fixed tripods."""
    cam_wrist=wrist(obs["proprio"])
    ray=pose[:3,3]-cam_wrist.base_from_optical[:3,3]
    ray=ray/np.linalg.norm(ray)
    depth=np.arange(-24,25,1.)
    scores=[]
    weights=[]
    for name,cam in cameras.items():
        if name not in obs["images"]:
            continue
        image=obs["images"][name]
        if not isinstance(image,np.ndarray):
            data=base64.b64decode(image) if isinstance(image,str) else image
            image=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
        if image is None:
            continue
        points,angles,regions=outlines(cam,pose,meshes(catalogue))
        if min(np.count_nonzero(regions==j) for j in (0,1))<4:
            continue
        world=points@pose[:3,:3].T+pose[:3,3]
        uv=cam.pixels((world[None,:,:]+depth[:,None,None]*.001*ray).reshape(-1,3)).reshape(len(depth),-1,2)
        scale=np.linalg.norm(uv[-1].mean(axis=0)-uv[0].mean(axis=0))/48
        if scale<.20:
            continue
        lo=np.maximum(0,np.floor(uv.min(axis=(0,1))-14).astype(int))
        hi=np.minimum(image.shape[1::-1],np.ceil(uv.max(axis=(0,1))+15).astype(int))
        if min(hi-lo)<20 or np.mean(np.all((uv[24]>=lo+2)&(uv[24]<hi-3),axis=1))<.8:
            continue
        tile=image[lo[1]:hi[1],lo[0]:hi[0]]
        seg=(masks.predict(tile)>0).astype(np.float32)
        gray=cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY)
        canny=cv2.Canny(gray,18,54,L2gradient=True)>0
        direction=np.arctan2(cv2.Sobel(gray,cv2.CV_32F,0,1),cv2.Sobel(gray,cv2.CV_32F,1,0))
        uv=(uv-lo).astype(np.float32)
        pix=uv[24]
        # Outward direction per shape edge. Its sign is irrelevant to the angle comparison.
        normals=np.column_stack((np.cos(angles),np.sin(angles)))
        for j in (0,1):
            ix=regions==j
            sign=np.sign(((pix[ix]-pix[ix].mean(axis=0))*normals[ix]).sum(axis=1))
            normals[ix]*=sign[:,None]
        normals=normals.astype(np.float32)
        def sample(field, coords):
            return cv2.remap(field,coords[:,:,0],coords[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        edge_fit=np.zeros(uv.shape[:2])
        bins=np.rint(angles*8/np.pi).astype(int)%8
        for k in set(bins):
            aligned=canny&(np.abs(np.cos(direction-k*np.pi/8))>.80)
            d=cv2.distanceTransform(np.uint8(~aligned),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
            edge_fit[:,bins==k]=np.exp(-.5*(sample(d,uv[:,bins==k])/1.05)**2)
        inner=sample(seg,uv-2.2*normals)
        outer=sample(seg,uv+2.2*normals)
        evidence=.56*edge_fit+.44*(inner-outer)
        score=np.mean([evidence[:,regions==j].mean(axis=1) for j in (0,1)],axis=0)
        scores.append(score)
        weights.append(scale*(score.max()-np.median(score)+.03))
    if not scores:
        return None
    score=np.average(scores,axis=0,weights=weights)
    k=int(np.argmax(score))
    corrected=pose.copy()
    corrected[:3,3]+=depth[k]*.001*ray
    return corrected,float(score[k]),float(score[k]-np.median(score))


def verify_held(obs, expected_T_base_part, catalogue, *, masks=None, side_cameras=None):
    """Return (consistent_with_expected_grasp, None). False requests another look or a retry.

    Call after lifting clear. Pass vision.masks to reuse the loaded pixel classifier.
    The monocular fit measures silhouette agreement. Its metric corrections did
    not improve the nominal grasp estimates in development, so none is issued.
    """
    fit=measure(obs,expected_T_base_part,catalogue,masks)
    if fit is None:
        return False,None
    pose,quality,shift_mm,tilt_deg=fit
    if not accepts(quality,shift_mm,tilt_deg) or not side_cameras:
        return False,None
    depth=side_depth(obs,pose,catalogue,side_cameras,masks if masks is not None else deployed_masks())
    if depth is None:
        return False,None
    corrected,agreement,prominence=depth
    distance_mm=1000*np.linalg.norm(corrected[:3,3]-np.asarray(expected_T_base_part)[:3,3])
    return bool(distance_mm<=5 and agreement>=.22 and prominence>=.07),None



def held_pose(obs, expected_T_base_part, catalogue, *, masks=None, side_cameras=None):
    """The held bolt's measured pose in the base frame (wrist fit, depth from the side cameras), or None when the
    fit is not trusted."""
    fit=measure(obs,expected_T_base_part,catalogue,masks)
    if fit is None:
        return None
    pose,quality,shift_mm,tilt_deg=fit
    if not accepts(quality,shift_mm,tilt_deg) or not side_cameras:
        return None
    depth=side_depth(obs,pose,catalogue,side_cameras,masks if masks is not None else deployed_masks())
    if depth is None:
        return None
    corrected,agreement,prominence=depth
    if agreement<.22 or prominence<.07:
        return None
    return corrected
