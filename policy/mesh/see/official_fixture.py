"""Public competition CAD and RGB registration. All transforms map optical or fixture coordinates to robot base."""
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def rigid(rotation, translation):
    t = np.eye(4)
    t[:3,:3] = rotation
    t[:3,3] = translation
    return t


def xyaxes_to_optical(axes):
    x,up = np.asarray(axes,dtype=float).reshape(2,3)
    x = x/np.linalg.norm(x)
    up = up-x*(up@x)
    up /= np.linalg.norm(up)
    return np.stack((x,-up,-np.cross(x,up)),axis=1)


@dataclass
class Camera:
    base_from_optical: np.ndarray
    K: np.ndarray

    @classmethod
    def with_fovy(cls, transform, degrees):
        f = 180./np.tan(np.deg2rad(degrees)/2)
        return cls(transform,np.array([[f,0,319.5],[0,f,179.5],[0,0,1.]]))

    def pixels(self, xyz):
        t = self.base_from_optical
        cam = (xyz-t[:3,3]) @ t[:3,:3]
        return cam[:,:2]/np.maximum(cam[:,2,None],.005)*self.K[[0,1],[0,1]] + self.K[:2,2]


def wrist(proprio):
    # Shared tool_mount. From embodiment.py and 2f140.xml: 24.4 mm spacer,
    # 7 mm base_mount offset and 100 mm gripperframe offset.
    mount_from_palm = rigid(Rotation.from_euler("z",-90,degrees=True).as_matrix(),[0,0,.1314])
    mount_from_optical = rigid(xyaxes_to_optical([-1,0,0,0,.92388,.38268]),[.014,.1103,.0649])
    w,x,y,z = proprio["ee_quat"]
    base_from_palm = rigid(Rotation.from_quat([x,y,z,w]).as_matrix(),proprio["ee_pos"])
    return Camera.with_fovy(base_from_palm@np.linalg.inv(mount_from_palm)@mount_from_optical,61.1)


def rectangle(x,y,z):
    return np.array([[x[0],y[0],z],[x[1],y[0],z],[x[1],y[1],z],[x[0],y[1],z]])


def sample_polygon(vertices, n):
    t = np.arange(n)/n
    return (vertices[:,None]*(1-t[None,:,None])+np.roll(vertices,-1,axis=0)[:,None]*t[None,:,None]).reshape(-1,3)


class Fixture:
    def __init__(self,assets):
        cell = json.loads((assets/"cell/cell.json").read_text())
        self.spec = spec = json.loads((assets/"fixture/fixture_v3.json").read_text())
        self.table = cell["table_z_in_base"]
        nom = cell["fixture"]["nominal"]
        self.nominal = np.r_[nom["xy"],np.deg2rad(nom["yaw_deg"])]
        self.cameras = {c:Camera.with_fovy(rigid(xyaxes_to_optical(s["xyaxes"]),s["pos"]),s["fovy"])
                        for c,s in cell["cameras"].items() if c in ("left","right")}
        h = spec["height"]
        block = spec["block"]
        tx,ty = np.array(spec["footprint"])/2
        block_base = rectangle(block["x"],block["y"],0)
        tray_base = rectangle([-tx,block["x"][0]],[-ty,ty],0)
        roof = rectangle(block["x"],block["y"],h)
        lip = rectangle([-tx,block["x"][0]],[-ty,ty],spec["tray"]["wall_top_z"])
        self.solid = .001*np.vstack((tray_base,lip,block_base,roof))
        self.cuboids = [list(range(8)),list(range(8,16))]
        edges = [sample_polygon(roof,16),sample_polygon(lip,12)]
        self.sites = {}
        for s in spec["bores"]+spec["hex_pockets"]:
            xy = s["xy"]
            self.sites[s["id"]] = .001*np.r_[xy,h]
            if s["kind"]=="bore":
                theta=np.arange(28)*2*np.pi/28
                rad=s["diameter"]/2+s["mouth_chamfer"]
                ring=np.c_[xy[0]+rad*np.cos(theta),xy[1]+rad*np.sin(theta),np.full(len(theta),h)]
            else:
                theta=np.arange(6)*np.pi/3
                rad=(s["across_flats"]/2+s["mouth_chamfer"])/np.cos(np.pi/6)
                vertices=np.c_[xy[0]+rad*np.cos(theta),xy[1]+rad*np.sin(theta),np.full(6,h)]
                ring=sample_polygon(vertices,5)
            edges.append(ring)
        tray=spec["tray"]
        self.sites["tray"]=.001*np.array([np.mean(tray["inner_x"]),np.mean(tray["inner_y"]),tray["wall_top_z"]])
        self.edges=.001*np.vstack(edges)

    def world(self,points,pose):
        return points@Rotation.from_euler("z",pose[2]).as_matrix().T+[*pose[:2],self.table]


def cyan_mask(image):
    h,s,v = cv2.split(cv2.cvtColor(image,cv2.COLOR_BGR2HSV))
    mask = ((h>=78)&(h<=112)&(s>=70)&(v>=42)).astype("uint8")
    return cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))


class Observation:
    def __init__(self,image,camera,fixture):
        raw=cyan_mask(image)
        expected=camera.pixels(fixture.world(fixture.solid,fixture.nominal))
        centre=np.clip(np.mean(expected,axis=0),[0,0],[639,359])
        count,labels,stats,centres=cv2.connectedComponentsWithStats(raw)
        candidates=[i for i in range(1,count) if stats[i,4]>=80 and np.linalg.norm(centres[i]-centre)<215]
        if not candidates:
            raise ValueError("No cyan fixture candidate in frame")
        i=max(candidates,key=lambda i:stats[i,4]/(1+np.linalg.norm(centres[i]-centre)/80)**2)
        self.mask=np.uint8(labels==i)
        contours,_=cv2.findContours(self.mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        self.contour=max(contours,key=cv2.contourArea)[:,0]
        self.mask[:]=0
        cv2.fillPoly(self.mask,[self.contour],1)
        lum=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        grad=cv2.Canny(cv2.GaussianBlur(lum,(3,3),.6),18,45)
        cv2.polylines(grad,[self.contour],True,255,1)
        self.distance=cv2.distanceTransform(np.uint8(grad==0),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        self.camera=camera

    def contour_residual(self, uv, fixture):
        a,b=[cv2.convexHull(uv[idx].astype("float32"))[:,0] for idx in fixture.cuboids]
        # Sample the measured exterior boundary against the union of two projected
        # solids. Ignore clipped sensor borders where an object edge is unobservable.
        p=self.contour[::max(1,len(self.contour)//85)]
        p=p[(p[:,0]>1)&(p[:,0]<638)&(p[:,1]>1)&(p[:,1]<358)]
        return np.array([max(cv2.pointPolygonTest(a,(float(x),float(y)),True),
                             cv2.pointPolygonTest(b,(float(x),float(y)),True)) for x,y in p])

    def edge_residual(self,pixels):
        x=np.clip(pixels[:,0],0,638.999)
        y=np.clip(pixels[:,1],0,358.999)
        i,j=x.astype(int),y.astype(int)
        u,v=x-i,y-j
        d=self.distance
        value=(1-u)*(1-v)*d[j,i]+u*(1-v)*d[j,i+1]+(1-u)*v*d[j+1,i]+u*v*d[j+1,i+1]
        inside=(pixels[:,0]>1)&(pixels[:,0]<638)&(pixels[:,1]>1)&(pixels[:,1]<358)
        return np.where(inside,value,0.)


def fit_pose(fixture,images,cameras):
    obs=[]
    for image,camera in zip(images,cameras):
        try:
            obs.append(Observation(image,camera,fixture))
        except ValueError:
            continue
    if not obs:
        return None
    def residual(p):
        solid=fixture.world(fixture.solid,p)
        edges=fixture.world(fixture.edges,p)
        values=[]
        for o in obs:
            values.extend([o.contour_residual(o.camera.pixels(solid),fixture),.60*o.edge_residual(o.camera.pixels(edges))])
        return np.concatenate(values)
    # A quick coarse search uses the bounding extents of the projected CAD.
    def box_error(p):
        solid=fixture.world(fixture.solid,p)
        value=0.
        for o in obs:
            uv=np.clip(o.camera.pixels(solid),[0,0],[639,359])
            value+=sum(np.linalg.norm(a(uv,axis=0)-a(o.contour,axis=0)) for a in (np.min,np.max))
        return value
    seeds=[fixture.nominal+[x,y,a] for x in (-.04,0,.04) for y in (-.04,0,.04)
           for a in np.deg2rad([-16,-8,0,8,16])]
    def jac(p):
        base=residual(p)
        delta=np.array([.00015,.00015,.0007])
        return np.column_stack([(residual(p+v)-base)/d for v,d in zip(np.diag(delta),delta)])
    def refine(seed,span):
        return least_squares(residual,seed,jac=jac,bounds=(fixture.nominal-span,fixture.nominal+span),
                             x_scale=[.04,.04,.2],loss="soft_l1",f_scale=2.,max_nfev=24)
    def contour_error(p):
        uv=fixture.world(fixture.solid,p)
        values=np.concatenate([abs(o.contour_residual(o.camera.pixels(uv),fixture)) for o in obs])
        return float(np.median(values)) if len(values) else np.inf
    span=np.array([.085,.085,np.deg2rad(27)])
    best=min((refine(seed,span) for seed in sorted(seeds,key=box_error)[:3]),key=lambda fit:fit.cost)
    if abs(best.x[2]-fixture.nominal[2])>np.deg2rad(22) or contour_error(best.x)>1.75:
        span=np.array([.105,.105,np.deg2rad(48)])
        # Refine starts on both sides of the public range. The signed exterior
        # contour distinguishes the wide rotations whose bounding boxes coincide.
        wide=[fixture.nominal+[x,y,a] for x in (-.06,0,.06) for y in (-.06,0,.06)
              for a in np.deg2rad([-40,-30,30,40])]
        short=sorted(wide,key=box_error)[:8]
        trials=[best.x,*sorted(short,key=lambda p:contour_error(p)+.04*box_error(p))[:3]]
        best=min([best,*[refine(seed,span) for seed in trials]],key=lambda fit:fit.cost)
    centre_error=contour_error(best.x)
    median=float(np.median(abs(best.fun)))
    coverage=[]
    for o in obs:
        uv=np.rint(o.camera.pixels(fixture.world(fixture.solid,best.x))).astype(np.int32)
        silhouette=np.zeros_like(o.mask)
        for group in fixture.cuboids:
            cv2.fillConvexPoly(silhouette,cv2.convexHull(uv[group]),1)
        coverage.append(np.count_nonzero(o.mask&silhouette)/max(1,np.count_nonzero(silhouette)))
    visible=float(max(coverage))
    poor=centre_error>2.5 or median>1.4 or visible<.64 or bool(np.any(np.abs(best.x-fixture.nominal)>.98*span))
    return dict(pose=best.x,median_px=median,contour_px=centre_error,visible=visible,views=len(obs),poor=poor)


def register_side(fixture, image, nominal, pose):
    """Fit a tripod's episode perturbation with the board fixed by the wrist."""
    try:
        obs=Observation(image,nominal,fixture)
    except ValueError:
        return None
    solid=fixture.world(fixture.solid,pose)
    edges=fixture.world(fixture.edges,pose)
    def camera(delta):
        t=nominal.base_from_optical
        return Camera(rigid(Rotation.from_rotvec(delta[3:]).as_matrix()@t[:3,:3],
                            t[:3,3]+delta[:3]),nominal.K)
    def residual(delta):
        view=camera(delta)
        return np.r_[obs.contour_residual(view.pixels(solid),fixture),
                     .6*obs.edge_residual(view.pixels(edges)),delta[:3]/.012,delta[3:]/.018]
    def jac(delta):
        r=residual(delta)
        step=np.array([.00015]*3+[.0004]*3)
        return np.column_stack([(residual(delta+v)-r)/s for v,s in zip(np.diag(step),step)])
    span=np.r_[[.045]*3,[.07]*3]
    fit=least_squares(residual,np.zeros(6),jac=jac,bounds=(-span,span),loss="soft_l1",f_scale=2.,max_nfev=25)
    if np.any(abs(fit.x)>.92*span) or np.median(abs(fit.fun[:-6]))>1.4:
        wide=np.r_[[.085]*3,[.16]*3]
        fit=least_squares(residual,fit.x,jac=jac,bounds=(-wide,wide),loss="soft_l1",f_scale=2.,max_nfev=32)
    return camera(fit.x)
