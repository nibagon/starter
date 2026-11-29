"""Refine a fixture seat using visible bore and pocket boundaries in the wrist JPEG."""
import cv2
import numpy as np
from .official_fixture import wrist
from .official_parts import view_pixels
from .official_rim import bgr, circle, polygon_normals


def _boundaries(seats):
    points, tangents, groups = [], [], []
    for seat in seats.values():
        kind = seat["kind"]
        if kind not in ("hole_vertical", "hex_pocket"):
            continue
        centre = np.array(seat["centre_base"])
        z = seat["top_z_base"]
        lead = seat["chamfer"]
        bore = kind == "hole_vertical"
        radius = seat["diameter" if bore else "across_flats"] / 2
        rings = [(radius + lead, z), (radius, z - lead)]
        if not bore:
            rings.append((radius, seat["floor_z_base"]))
        for r, h in rings:
            if bore:
                p, t = circle(r, h, 48)
            else:
                p, t = polygon_normals(r, seat["flat_normal_yaw_base"], h, 8)
            p[:, :2] += centre[:2]
            groups.extend([len(points)] * len(p))
            points.append(p)
            tangents.append(t)
    return np.vstack(points), np.vstack(tangents), np.array(groups)


def observe_seat(image, proprio, seat_id, seats):
    """Return (seat top centre in base metres or None, visual agreement).

    seats is the complete step-zero seat_packets dictionary. Correct the rigid
    fixture in XY and yaw, using visible neighbouring seats as additional anchors.
    """
    if seat_id not in seats or seats[seat_id]["kind"] not in ("hole_vertical","hex_pocket"):
        return None, 0.
    cam = wrist(proprio)
    if cam.base_from_optical[2,2] > -.32:
        return None, 0.
    im = bgr(image)
    if im is None:
        return None, 0.
    centre = np.array(seats[seat_id]["centre_base"])
    points, tangents, groups = _boundaries(seats)
    uv = view_pixels(cam, points)
    du = view_pixels(cam, points + [.001,0,0]) - uv
    dv = view_pixels(cam, points + [0,.001,0]) - uv
    tangent = du*tangents[:,:1] + dv*tangents[:,1:]
    normal = tangent[:,[1,0]] * [1,-1]
    normal /= np.maximum(np.linalg.norm(normal,axis=1,keepdims=True), 1e-6)
    # Signed screen displacement in pixels for 1 mm of translation in X/Y,
    # and for one degree of fixture rotation about the requested seat.
    nx, ny = (np.sum(normal*j,axis=1) for j in (du,dv))
    rel = (points[:,:2]-centre[:2])*1000*np.pi/180
    design = np.c_[nx,ny,-nx*rel[:,1]+ny*rel[:,0]]
    span = 12
    offsets = np.linspace(-span,span,4*span+1)
    pixels = uv[:,None] + normal[:,None]*offsets[None,:,None]
    x,y = (pixels[:,:,i].astype(np.float32) for i in (0,1))
    grey = cv2.GaussianBlur(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(3,3),.55)
    def sample(array):
        return cv2.remap(array,x,y,cv2.INTER_LINEAR)
    gx = sample(cv2.Sobel(grey,cv2.CV_32F,1,0))
    gy = sample(cv2.Sobel(grey,cv2.CV_32F,0,1))
    hsv = cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    cyan = ((hsv[:,:,0]>=77)&(hsv[:,:,0]<=116)&(hsv[:,:,1]>62)&(hsv[:,:,2]>36)).astype(np.float32)
    visible = sample(cv2.blur(cyan,(5,5)))>.70
    edge = np.abs(gx*normal[:,:1]+gy*normal[:,1:])*visible
    scale = np.max(edge,axis=1)
    keep = (scale>23)&(uv[:,0]>5)&(uv[:,0]<634)&(uv[:,1]>5)&(uv[:,1]<354)
    if keep.sum()<75 or len(set(groups[keep]))<3:
        return None, 0.
    design = design[keep]
    profiles = (np.minimum(edge,200)/(45+np.minimum(scale[:,None],200)))[keep]
    indices = np.arange(len(profiles))
    # Search the three rigid parameters together. The same shift must align
    # rims on opposite sides of the block despite moving shadows and fingers.
    def select(origin,xy_step,xy_n,yaw_step,yaw_n):
        dx = np.arange(-xy_n,xy_n+1)*xy_step
        da = np.arange(-yaw_n,yaw_n+1)*yaw_step
        choices = origin + np.stack(np.meshgrid(dx,dx,da),axis=-1).reshape(-1,3)
        best, value = None, -1.
        for chunk in np.array_split(choices, max(1,(len(choices)+63)//64)):
            u = np.clip((chunk@design.T+span)*2,0,len(offsets)-1.001)
            k = u.astype(int)
            fraction = u-k
            values = (profiles[indices,k]*(1-fraction)+profiles[indices,k+1]*fraction).mean(axis=1)
            i = np.argmax(values)
            if values[i]>value:
                best, value = chunk[i], values[i]
        return best,value
    shift,q = select(np.zeros(3),1.,4,.7,3)
    shift,q = select(shift,.2,4,.16,4)
    if q<.22 or np.max(np.abs(shift[:2]))>4.6:
        return None, 0.
    centre[:2] += shift[:2]*.001
    return centre,float(q)

