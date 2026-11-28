"""Second wrist look at a hex nut resting on a flat, using its unsigned face axis."""
import base64
import cv2
import numpy as np

from .official_fixture import wrist
from .official_nut_yaw import NUT_SIZE


def observe_edge_nut(image, proprio, expected, catalogue):
    """Return (4x4 base pose, edge agreement) or (None, 0). Aim a near-downward wrist at the nut.

    Input 'expected' is the initial on-edge body transform. Either face and equivalent
    flats give identical grasps. The outward normal of the local +60 degree flat points down.
    """
    if catalogue not in NUT_SIZE:
        return None, 0.
    cam = wrist(proprio)
    initial = np.asarray(expected, float)
    if cam.base_from_optical[2, 2] > -.90 or abs(initial[2, 2]) > .45:
        return None, 0.
    if not isinstance(image, np.ndarray):
        data = base64.b64decode(image) if isinstance(image, str) else image
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return None, 0.
    width, thickness = NUT_SIZE[catalogue]
    centre = initial[:3, 3]
    angle = np.arctan2(initial[1, 2], initial[0, 2])
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 22, 65, L2gradient=True)
    field = cv2.distanceTransform(255-edges, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    # Upper half of the hex cross section. Coordinates are (axis, transverse, up).
    side = width / np.sqrt(3)
    profile = np.array([[-side, 0], [-side/2, width/2], [side/2, width/2], [side, 0]])
    points = []
    def line(a, b):
        points.extend(a + np.linspace(.12, .88, 12)[:, None]*(b-a))
    for face in [-1, 1]:
        section = np.column_stack([np.full(4, face*thickness/2), profile])
        for a, b in zip(section, section[1:]):
            line(a, b)
    for y, z in profile:
        line(np.array([-thickness/2, y, z]), np.array([thickness/2, y, z]))
    points = np.array(points)
    def search(xy, yaw, offsets, turns):
        dx, dy, da = np.meshgrid(offsets, offsets, np.deg2rad(turns), indexing="ij")
        dx, dy, da = (a.ravel() for a in (dx, dy, da))
        yaw = yaw + da
        c, s = np.cos(yaw)[:,None], np.sin(yaw)[:,None]
        x, y, z = points.T
        coords = np.stack((xy[0]+dx[:,None]+c*x-s*y, xy[1]+dy[:,None]+s*x+c*y,
                           np.broadcast_to(centre[2]+z,c.shape[:1]+z.shape)), axis=2)
        uv = cam.pixels(coords.reshape(-1,3)).reshape(len(dx),-1,2).astype(np.float32)
        d = cv2.remap(field, uv[:,:,0], uv[:,:,1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=20)
        # A few rear edges can be occluded when viewed slightly off axis.
        groups = np.exp(-.5*(d/1.25)**2).reshape(len(dx),-1,12).mean(axis=2)
        match = np.sort(groups,axis=1)[:,1:].mean(axis=1)
        displacement = np.hypot(xy[0]+dx-centre[0], xy[1]+dy-centre[1])
        score = match - 8*displacement
        k = np.argmax(score)
        return xy + [dx[k],dy[k]], yaw[k], float(match[k])
    xy, angle, _ = search(centre[:2], angle, np.arange(-4,5)*.002, np.arange(-20,21,4))
    xy, angle, quality = search(xy, angle, np.arange(-4,5)*.0004, np.arange(-4,4.1,.8))
    if quality < .45:
        return None, 0.
    c, s = np.cos(angle), np.sin(angle)
    # Rotate the equivalent flat labels to the convention used by ControllerWorld.
    base = np.array([[0,-s,c],[0,c,s],[-1,0,0.]])
    h = np.sqrt(3)/2
    result = np.eye(4)
    result[:3,:3] = base @ np.array([[.5,h,0],[-h,.5,0],[0,0,1.]])
    result[:3,3] = [*xy,centre[2]]
    return result, quality

