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


def observe_flat_nut(image, proprio, expected_centre, catalogue_id, table_z=-.187):
    """Return (body centre in base metres, X yaw modulo 60 degrees, agreement), or (None, 0, 0).

    Use a nut resting on a face and a near-downward wrist. table_z is the support plane.
    """
    from .official_rim import RimImage, bgr, circle, polygon_normals, xy_grid
    if catalogue_id not in NUT_SIZE:return None,0.,0.
    image=bgr(image)
    if image is None:return None,0.,0.
    width,h=NUT_SIZE[catalogue_id]
    centre=np.array(expected_centre,float)
    centre[2]=table_z+h/2
    yaw,confidence=observe_nut_yaw(image,proprio,centre,catalogue_id)
    if confidence<=0:return None,0.,0.
    cam=wrist(proprio)
    field=RimImage(image)
    # Outer flats and the bore constrain the same centre. Equalise directions
    # so one high-contrast facet cannot pull the fit to an adjacent edge.
    outer=polygon_normals(.5*width,np.radians(yaw),table_z+.90*h)
    bore=float(catalogue_id.split("_m")[-1])*.001
    inner=circle(bore*.50,table_z+h)
    def search(xy,step,n):
        centres=xy_grid(xy,step,n)
        e,visible=field.scores(cam,*outer,centres)
        inner_e,inner_v=field.scores(cam,*inner,centres)
        groups=e.reshape(len(centres),6,-1).mean(axis=2)
        opposite=np.minimum(groups[:,:3],groups[:,3:])
        score=.45*opposite.mean(axis=1)+.35*groups.mean(axis=1)+.20*inner_e.mean(axis=1)
        score=np.where((visible.mean(axis=1)>.75)&(inner_v.mean(axis=1)>.7),score,0.)
        k=np.argmax(score)
        return centres[k],score[k]
    xy,q=search(centre[:2],.0015,5)
    xy,q=search(xy,.00025,5)
    if q<28:return None,0.,0.
    centre[:2]=xy
    refined,quality=observe_nut_yaw(image,proprio,centre,catalogue_id)
    yaw=refined if quality>0 else yaw
    # Subpixel opposing flats give the centre independent of their apparent
    # common radius. The broad rim search above selects the correct instance.
    uv=cam.pixels(np.array([[*xy,table_z+h]]))[0]
    depth=(centre-cam.base_from_optical[:3,3])@cam.base_from_optical[:3,2]
    half=int(np.ceil(cam.K[0,0]*(.68*width+.004)/depth))
    lo=np.maximum(0,np.floor(uv-half).astype(int))
    hi=np.minimum(image.shape[1::-1],np.ceil(uv+half).astype(int))
    patch=cv2.cvtColor(image[lo[1]:hi[1],lo[0]:hi[0]],cv2.COLOR_BGR2GRAY)
    lines=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(patch)[0]
    if lines is not None:
        ends=plane_xy(cam,lines.reshape(-1,2)+lo,table_z+h)[:,:2].reshape(-1,2,2)
        mid=ends.mean(axis=1)-xy
        v=ends[:,1]-ends[:,0]
        length=np.linalg.norm(v,axis=1)
        # Re-estimate orientation from lines on the known top-plane apothem.
        # Wood grain beside a flat can have comparable length and contrast.
        direction=v/np.maximum(length[:,None],1e-9)
        normal=np.c_[-direction[:,1],direction[:,0]]
        radial=np.sum(mid*normal,axis=1)
        normal*=np.sign(radial)[:,None]
        along=np.abs(np.sum(mid*direction,axis=1))
        use=(length>.12*width)&(length<.76*width)&(np.abs(abs(radial)-width/2)<.002)&(along+length*.36<.36*width)
        if use.sum()>=3:
            angles=np.arctan2(normal[use,1],normal[use,0])
            weights=length[use]**1.5
            agreement=np.cos(6*(angles[:,None]-angles))
            best=np.argmax(np.maximum(0.,(agreement-.8)/.2)@weights)
            group=agreement[best]>.91
            faces=np.rint((angles[group]-angles[best])/(np.pi/3)).astype(int)%6
            if len(set(faces))>=3:
                phase=np.sum(weights[group]*np.exp(6j*angles[group]))
                yaw=float(np.degrees(np.angle(phase))/6%60)
        phase=np.deg2rad(yaw)+np.arange(6)*np.pi/3
        normals=np.c_[np.cos(phase),np.sin(phase)]
        which=np.argmax(mid@normals.T,axis=1)
        radius=np.sum(mid*normals[which],axis=1)
        angle=np.abs(np.sum(v*normals[which],axis=1))/np.maximum(length,1e-9)
        good=(length>width*.13)&(length<width*.82)&(np.abs(radius-width/2)<.003)&(angle<.095)
        chosen=[]
        for k in range(6):
            valid=np.flatnonzero(good&(which==k))
            if len(valid):chosen.append(valid[np.argmax(length[valid])])
        if len(chosen)>=4:
            design=np.c_[normals[which[chosen]],np.ones(len(chosen))]
            shift=np.linalg.lstsq(design,radius[chosen],rcond=None)[0]
            if np.linalg.norm(shift[:2])<.0028 and abs(shift[2]-width/2)<.0025:
                centre[:2]+=shift[:2]
    return centre,yaw,min(confidence,q/120.,1.)
