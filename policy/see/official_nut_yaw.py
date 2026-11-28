"""Measure a flat ISO nut from a near-vertical wrist view."""
import base64
import cv2
import numpy as np
from .official_fixture import wrist
from .official_parts import plane_xy

# Across flats and thickness in metres, from the public catalogue.
NUT_SIZE = {"nut_m12": (.018,.0108), "nut_m16": (.024,.0148), "nut_m20": (.030,.018),
            "nut_m24": (.036,.0215), "nut_m30": (.046,.0256), "nut_m36": (.055,.031)}

def observe_nut_yaw(image, proprio, expected_centre, catalogue_id):
    """Return base-frame local-X yaw in degrees [0,60), and uncalibrated edge agreement [0,1].

    The centre is the body's 3D origin in base metres. Input is a BGR array, JPEG bytes or wire base64.
    Zero confidence indicates inadequate visible flats.
    """
    if not isinstance(image,np.ndarray):
        data=base64.b64decode(image) if isinstance(image,str) else image
        image=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    if image is None or catalogue_id not in NUT_SIZE:return 0.,0.
    af,h=NUT_SIZE[catalogue_id]
    camera=wrist(proprio)
    centre=np.asarray(expected_centre,float)
    if camera.base_from_optical[2,2]>-.85:return 0.,0.
    plane=centre[2]+h*.36
    c=camera.pixels(np.array([[*centre[:2],plane]]))[0]
    depth=(centre-camera.base_from_optical[:3,3])@camera.base_from_optical[:3,2]
    if depth<=0:return 0.,0.
    half=int(np.ceil(camera.K[0,0]*(af*.68+.012)/depth))
    x,y=np.maximum(0,np.floor(c-half).astype(int))
    r,b=np.minimum(image.shape[1::-1],np.ceil(c+half).astype(int))
    if min(r-x,b-y)<12:return 0.,0.
    grey=cv2.cvtColor(image[y:b,x:r],cv2.COLOR_BGR2GRAY)
    lines=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(grey)[0]
    if lines is None:return 0.,0.
    ends=plane_xy(camera,lines.reshape(-1,2)+[x,y],plane)[:,:2].reshape(-1,2,2)
    v=ends[:,1]-ends[:,0]
    length=np.linalg.norm(v,axis=1)
    normals=np.column_stack([-v[:,1],v[:,0]])/np.maximum(length[:,None],1e-8)
    offsets=ends.mean(axis=1)-centre[:2]
    radius=np.abs(np.sum(offsets*normals,axis=1))
    along=np.abs(np.sum(offsets*v,axis=1))/np.maximum(length,1e-8)
    good=(length>af*.135)&(length<af*.80)&(abs(radius-af*.50)<.007)&(along<af*.42+.003)
    if good.sum()<2:return 0.,0.
    angle=np.arctan2(normals[good,1],normals[good,0])
    weights=length[good]**2
    phases=np.exp(6j*angle)
    # Find the dominant group of parallel hex flats before averaging.
    agree=np.real(phases[:,None]*phases.conj()[None,:])
    support=np.maximum(0.,(agree-.70)/.30)@weights
    best=np.argmax(support)
    inliers=agree[best]>.70
    phase=np.sum(weights[inliers]*phases[inliers])
    yaw=float(np.degrees(np.angle(phase))/6%60)
    confidence=float(abs(phase)/weights.sum()*min(1.,length[good][inliers].sum()/(1.1*af)))
    return yaw,confidence
