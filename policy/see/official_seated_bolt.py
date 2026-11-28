"""Locate the exposed hex head of a bolt resting in a bore, relative to its fixture."""
import cv2
import numpy as np
from .official_fixture import wrist
from .official_parts import plane_xy
from .official_rim import bgr
from .official_seat import observe_seat


def observe_seated_bolt(image,proprio,seat_id,seats,dimensions):
    """Return head-minus-bore XY in base metres, or None if either fit is weak.

    The bearing face must be resting on the block or bore chamfer. The image
    measures an exposed head centre. It cannot observe the hidden shank tip.
    """
    im=bgr(image)
    if im is None:return None
    seat=seats[seat_id]
    if seat["kind"]!="hole_vertical":return None
    cam=wrist(proprio)
    if cam.base_from_optical[2,2]>-.32:return None
    bore,quality=observe_seat(im,proprio,seat_id,seats)
    if bore is None:return None
    width=dimensions["across_flats"]
    # A resting shank fits within the bore's radial clearance. A fitted head far
    # beyond that envelope is still moving, tilted, or partly occluded.
    max_offset=.5*(seat["diameter"]-dimensions["diameter"])+.0015
    sink=np.clip(seat["diameter"]/2+seat["chamfer"]-width/np.sqrt(3),0.,seat["chamfer"])
    z=seat["top_z_base"]-sink+dimensions["head_height"]
    uv=cam.pixels(np.array([[*bore[:2],z]]))[0]
    x,y=np.rint(uv).astype(int)
    if not (3<=x<im.shape[1]-3 and 3<=y<im.shape[0]-3):return None
    # The top face is approximately uniform. Test several colour tolerances
    # and verify the dimensions and all six flats in the calibrated top plane.
    colour=np.median(im[y-2:y+3,x-2:x+3].reshape(-1,3),axis=0)
    best=None
    for tolerance in (9,17,30,46):
        mask=cv2.inRange(im,np.maximum(0,colour-tolerance),np.minimum(255,colour+tolerance))
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if cv2.pointPolygonTest(contour,(float(x),float(y)),False)<0:continue
            hull=cv2.convexHull(contour)[:,0,:]
            if len(hull)<6:continue
            xy=plane_xy(cam,hull+.5,z)[:,:2]-bore[:2]
            poly=xy.astype(np.float32)
            m=cv2.moments(poly)
            area=m["m00"]
            if not .78<area/(np.sqrt(3)*width**2/2)<1.12:continue
            centre=np.array([m["m10"],m["m01"]])/area
            if np.linalg.norm(centre)>max_offset:continue
            a=np.deg2rad(np.arange(60))[:,None]+np.arange(6)*np.pi/3
            normals=np.stack([np.cos(a),np.sin(a)],axis=-1)
            support=np.einsum("ki,afi->afk",xy-centre,normals).max(axis=2)
            error=np.min(np.sqrt(np.mean((support-width/2)**2,axis=1)))/width
            if error<.037 and (best is None or error<best[0]):best=error,centre
    return None if best is None else best[1]
