"""Fit the public fastener geometries to RGB component silhouettes in calibrated cameras."""
import json
from time import perf_counter
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from .official_masks import components

KINDS=("bolt","nut","washer")
ANGLES=np.arange(8)*np.pi/4
DIRS=np.stack((np.cos(ANGLES),np.sin(ANGLES)),axis=1)


def ring(radius,z,n=24,hexagon=False):
    angle=np.arange(n)*2*np.pi/n
    if hexagon:
        radius=radius/np.cos((angle+np.pi/6)%(np.pi/3)-np.pi/6)
    return np.stack((radius*np.cos(angle),radius*np.sin(angle),np.full(n,z)),axis=1)


def yaw_rot(yaw):
    return Rotation.from_euler("z",yaw).as_matrix()


def shape(d):
    kind=d["kind"]
    if kind=="bolt":
        L,H=d["length"],d["head_height"]
        under=(L-H)/2
        tip=-(L+H)/2
        a=[ring(d["diameter"]/2,tip),ring(d["diameter"]/2,under),
           ring(d["across_flats"]/2,under,hexagon=True),ring(d["across_flats"]/2,under+H,hexagon=True)]
        # Bolt body +x points towards the head. Model a flat on the table at zero roll.
        points=np.vstack(a)[:,[2,0,1]]
        return points,[(0,48),(48,96)]
    r=(d["across_flats"] if kind=="nut" else d["outer_diameter"])/2
    h=d["thickness"]/2
    p=np.vstack((ring(r,-h,hexagon=kind=="nut"),ring(r,h,hexagon=kind=="nut")))
    return p,[(0,48)]


def hypothesis_rotations(kind):
    if kind=="bolt":
        for elevation in (0.,-56.,-72.,-90.):
            for yaw in np.arange(0,360,15 if elevation!=-90 else 60):
                yield Rotation.from_euler("ZYX",[yaw,-elevation,0],degrees=True).as_matrix()
    if kind=="nut":
        for yaw in range(0,60,10):
            yield yaw_rot(np.deg2rad(yaw))
        for yaw in range(0,360,15):
            yield Rotation.from_euler("ZYX",[yaw,90,0],degrees=True).as_matrix()
    if kind=="washer":
        yield np.eye(3)


def view_pixels(camera, points):
    t=camera.base_from_optical
    c=(points-t[:3,3])@t[:3,:3]
    return c[...,:2]/np.maximum(.005,c[...,2:])*camera.K[[0,1],[0,1]]+camera.K[:2,2]


def plane_xy(camera,pixels,z):
    t=camera.base_from_optical
    optical=np.column_stack(((pixels-camera.K[:2,2])/camera.K[[0,1],[0,1]],np.ones(len(pixels))))
    rays=optical@t[:3,:3].T
    depth=(z-t[2,3])/np.minimum(rays[:,2],-.015)
    return t[:3,3]+depth[:,None]*rays


class Catalogue:
    def __init__(self,assets):
        specs=json.loads((assets/"fasteners/manifest.json").read_text())["parts"]
        self.specs={s["file"][:-4]:s for s in specs}
        self.bank={}
        for kind in KINDS:
            points,rotations,names=[],[],[]
            for name,s in self.specs.items():
                if s["kind"]!=kind:continue
                part,sections=shape(s)
                for R in hypothesis_rotations(kind):
                    points.append(part@R.T)
                    rotations.append(R)
                    names.append(name)
            self.bank[kind]=dict(rel=np.asarray(points),rot=np.asarray(rotations),names=names,sections=sections)


def work_roi(camera,fixture):
    xyz=np.array([[x,y,z] for x in (.20,1.18) for y in (-.62,.62) for z in (fixture.table,fixture.table+.18)])
    pts=camera.pixels(xyz)
    mask=np.zeros((360,640),np.uint8)
    cv2.fillConvexPoly(mask,cv2.convexHull(np.clip(pts,-4096,4096).astype("int32")),1)
    return mask


def component_lists(masks,cameras,fixture):
    lists=[]
    for mask,cam in zip(masks,cameras):
        items=components(mask*work_roi(cam,fixture))
        for item in items:
            item["support"]=(item["contour"]@DIRS.T).max(0)
            item["span"]=np.linalg.norm(item["box"][2:]-item["box"][:2])
        lists.append(items)
    return lists


def pair_iou(uv,sections,item):
    lo=np.floor(np.minimum(item["box"][:2],uv.min(0))).astype(int)-1
    hi=np.ceil(np.maximum(item["box"][2:],uv.max(0))).astype(int)+2
    lo=np.maximum([0,0],lo)
    hi=np.minimum([640,360],hi)
    w,h=hi-lo
    if min(w,h)<=0 or w*h>50000:return 0.
    predicted=np.zeros((h,w),np.uint8)
    observed=np.zeros_like(predicted)
    cv2.fillPoly(observed,[(item["contour"]-lo).astype("int32")],1)
    for a,b in sections:
        cv2.fillConvexPoly(predicted,cv2.convexHull(np.rint(uv[a:b]-lo).astype("int32")),1)
    return np.count_nonzero(predicted&observed)/max(1,np.count_nonzero(predicted|observed))


def fit_anchor(index,anchor,kind,all_parts,cameras,bank,table,*,cropped=False):
    rel=bank["rel"]
    z=table-rel[:,:,2].min(1)
    mid=(anchor["box"][:2]+anchor["box"][2:]-1)/2
    H=len(rel)
    camera=cameras[index]
    centres=plane_xy(camera,np.broadcast_to(mid,(H,2)),z)
    valid=np.ones(H,dtype=bool)
    for _ in range(2):
        uv=view_pixels(camera,rel+centres[:,None,:])
        off=(uv.min(1)+uv.max(1))*.5-view_pixels(camera,centres)
        if cropped:
            for dim,limit in enumerate((640,360)):
                if anchor["box"][dim]<=1:
                    off[:,dim]=mid[dim]-anchor["box"][dim+2]+1+uv[:,:,dim].max(1)-view_pixels(camera,centres)[:,dim]
                elif anchor["box"][dim+2]>=limit-1:
                    off[:,dim]=mid[dim]-anchor["box"][dim]+uv[:,:,dim].min(1)-view_pixels(camera,centres)[:,dim]
        centres=plane_xy(camera,mid-off,z)
    valid &= (centres[:,0]>.20)&(centres[:,0]<1.18)&(abs(centres[:,1])<.65)
    only=anchor.get("only")
    if only and only[0]==kind:
        valid &= np.asarray(bank["names"])==only[1]
    if not valid.any():return None
    ids=np.arange(H)
    total=np.zeros(H)
    weights=np.zeros(H)
    peers,projections=[],[]
    kind_id=KINDS.index(kind)
    for j,(view,items) in enumerate(zip(cameras,all_parts)):
        uv=view_pixels(view,rel+centres[:,None,:])
        projections.append(uv)
        if not items:
            peers.append(np.full(H,-1))
            continue
        visible=np.clip(uv,[0,0],[639,359]) if cropped else uv
        support=(visible@DIRS.T).max(1)
        pwh=visible.max(1)-visible.min(1)
        midpoint=(visible.max(1)+visible.min(1))/2
        spans=np.maximum(7,np.linalg.norm(pwh,axis=1))
        obs=np.array([v["support"] for v in items])
        err=np.abs(support[:,None,:]-obs[None,:,:]).mean(2)/spans[:,None]
        votes=np.array([v["vote"][kind_id] for v in items])
        err+=.04*(1-votes[None,:])
        if j==index:
            idx=next(k for k,v in enumerate(items) if v is anchor)
            selected=np.full(H,idx)
        else:
            selected=err.argmin(1)
        quality=err[ids,selected]
        eligible=(quality<.32)&(midpoint[:,0]>1)&(midpoint[:,0]<638)&(midpoint[:,1]>1)&(midpoint[:,1]<358)
        if j==index:eligible[:]=True
        peers.append(np.where(eligible,selected,-1))
        total+=np.where(eligible,np.minimum(quality,.7),0.)
        weights+=eligible
    cost=total/np.maximum(weights,1)+.14/np.maximum(weights,1)
    cost[~valid]=999
    best=None
    for k in np.argsort(cost)[:7]:
        if cost[k]>.55:continue
        overlaps=[pair_iou(uv[k],bank["sections"],items[ix[k]]) for uv,ix,items in zip(projections,peers,all_parts) if ix[k]>=0]
        if not overlaps:continue
        rank=float(np.mean(overlaps))-.16/len(overlaps)-.55*cost[k]
        if best is None or rank>best["score"]:
            margin=None
            if kind=="bolt":
                axis=bank["rot"][k][:,0]
                alternatives=(np.asarray(bank["names"])==bank["names"][k])&((bank["rot"][:,:,0]@axis)<.70)
                if alternatives.any():margin=float(cost[alternatives].min()-cost[k])
            best=dict(catalogue=bank["names"][k],kind=kind,pos=centres[k],rot=bank["rot"][k],score=rank,
                      views=len(overlaps),overlap=float(np.mean(overlaps)),axis_margin=margin,refs=tuple(int(ix[k]) for ix in peers))
    return best


def refine_part(item,lists,cameras,spec,table):
    points,sections=shape(spec)
    original=np.asarray(item["rot"])
    base=np.asarray(item["pos"])
    useful=[]
    for j,idx in enumerate(item["refs"]):
        if idx<0:continue
        detection=lists[j][idx]
        view=cameras[j]
        overlap=pair_iou(view_pixels(view,points@original.T+base),sections,detection)
        if overlap>=.50:
            useful.append((view,detection))
    if not useful:return item
    def pose(x):
        rotation=Rotation.from_rotvec(x[2:5]).as_matrix()@original
        cloud=points@rotation.T
        centre=np.r_[base[:2]+x[:2],table-cloud[:,2].min()+x[5]]
        return rotation,centre,cloud+centre
    def residual(x):
        _,_,cloud=pose(x)
        errors=[]
        for view,d in useful:
            uv=view_pixels(view,cloud)
            values=(uv@DIRS.T).max(0)-d["support"]
            # Truncated masks at the sensor boundary do not constrain that extremum.
            v=np.argmax(uv@DIRS.T,axis=0)
            inside=((uv[v]>[1,1])&(uv[v]<[638,358])).all(axis=1)
            errors.extend(np.where(inside,values,0.))
        return np.r_[errors,x[:2]/.020,x[2:5]/.12,x[5]/.002]
    scale=np.r_[[.01]*2,[.09]*3,.002]
    span=np.r_[[.014]*2,[.33]*3,.006]
    fit=least_squares(residual,np.zeros(6),bounds=(-span,span),x_scale=scale,max_nfev=24,loss="soft_l1",f_scale=1.6)
    rotation,centre,_=pose(fit.x)
    return item|dict(pos=centre,rot=rotation)


def refine_flat_washer(part, spec, image, camera, table):
    """Locate both circular edges in the calibrated wrist view at the survey height."""
    if part["kind"] != "washer" or abs(part["rot"][2,2]) < .90:
        return part
    angles = np.arange(64) * (2*np.pi/64)
    circle = np.column_stack((np.cos(angles), np.sin(angles)))
    centre = np.r_[part["pos"][:2], table + spec["thickness"]]
    radii = np.array([spec["outer_diameter"], spec["inner_diameter"]]) / 2
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    grad = [cv2.Sobel(grey, cv2.CV_32F, *orders, ksize=3) for orders in ((1,0),(0,1))]
    def score(offsets):
        ring_xy = centre[:2] + offsets[:,None,None,:] + radii[None,:,None,None]*circle
        xyz = np.empty((*ring_xy.shape[:-1],3))
        xyz[...,:2] = ring_xy
        xyz[...,2] = centre[2]
        uv = view_pixels(camera,xyz)
        along = np.roll(uv, -1, axis=2) - np.roll(uv, 1, axis=2)
        length = np.linalg.norm(along,axis=3)
        normal = np.stack((along[...,1],-along[...,0]),axis=3)/np.maximum(length[...,None],1.e-5)
        x,y = [uv[...,i].reshape(len(offsets),-1).astype("float32") for i in (0,1)]
        visible = (x>1)&(x<638)&(y>1)&(y<358)
        samples = [cv2.remap(g,x,y,cv2.INTER_LINEAR) for g in grad]
        value = np.abs(sum(a*b.reshape(x.shape) for a,b in zip(samples,(normal[...,0],normal[...,1]))))
        # Partial arcs at the sensor boundary still constrain both coordinates.
        # Require at least a third of each circle to avoid following a lone straight edge.
        counts = visible.reshape(len(offsets),2,-1).sum(axis=2)
        enough = (counts >= 24).all(axis=1)
        return np.where(enough, np.sum(np.minimum(value,180)*visible,axis=1)/np.maximum(1,visible.sum(axis=1)),0.)
    def grid(scale):
        u = np.arange(-4,5)*scale
        return np.stack(np.meshgrid(u,u),axis=-1).reshape(-1,2)
    coarse = grid(.0025)
    values = score(coarse)
    if values.max()<22:
        return part
    fine = coarse[values.argmax()]+grid(.0005)
    offset = fine[score(fine).argmax()]
    return part|dict(pos=np.r_[centre[:2]+offset,table+spec["thickness"]/2],rot=np.eye(3))


def estimate_parts(masks,cameras,fixture,catalogue,refine=False,lists=None,deadline=float("inf"),*,cropped=False):
    if lists is None:lists=component_lists(masks,cameras,fixture)
    proposals=[]
    # Wrist and high-side anchors provide a useful support-plane intersection.
    for j in ((0,2,1) if cropped else (0,2)):
        for item in lists[j]:
            if perf_counter()>=deadline:break
            if item["area"]<12 or item["span"]>155:continue
            for k,kind in enumerate(KINDS):
                if item["vote"][k]<.10:continue
                p=fit_anchor(j,item,kind,lists,cameras,catalogue.bank[kind],fixture.table,cropped=cropped)
                if p is not None and p["score"]>.26 and (p["views"]>=2 or p["overlap"]>.69):
                    proposals.append(p)
    # A truncated contour can fit a smaller catalogue bolt in isolation. Compare
    # its *visible* pixels to independently triangulated silhouettes in that view.
    confirmed=[p for p in proposals if p["views"]>=2]
    def duplicate_fragment(p):
        if p["views"]!=1:return False
        j=next(i for i,ref in enumerate(p["refs"]) if ref>=0)
        obs=lists[j][p["refs"][j]]
        x,y,r,b=obs["box"]
        if x>1 and y>1 and r<639 and b<359:return False
        for q in confirmed:
            if q["kind"]!=p["kind"] or q["overlap"]<.60:continue
            points,sections=shape(catalogue.specs[q["catalogue"]])
            uv=view_pixels(cameras[j],points@q["rot"].T+q["pos"])
            if pair_iou(uv,sections,obs)>.50:return True
        return False
    def classification_score(p):
        votes=[lists[j][i]["vote"][KINDS.index(p["kind"])] for j,i in enumerate(p["refs"]) if i>=0]
        return p["score"] + .22*np.mean(votes)
    selected=[]
    for p in sorted(proposals,key=classification_score,reverse=True):
        if duplicate_fragment(p):continue
        if any(np.linalg.norm(p["pos"]-s["pos"])<.018 for s in selected):
            continue
        shared=[any(i>=0 and i==s["refs"][j] for s in selected) for j,i in enumerate(p["refs"])]
        if any(shared):
            # Two objects may merge in one camera. Require two independent contours
            # in the other cameras before retaining the second instance.
            refs=tuple(-1 if used else i for used,i in zip(shared,p["refs"]))
            if sum(i>=0 for i in refs)<2:continue
            p=p|dict(refs=refs,views=sum(i>=0 for i in refs))
        selected.append(refine_part(p,lists,cameras,catalogue.specs[p["catalogue"]],fixture.table)
                        if refine and perf_counter()<deadline else p)
    return selected


def nut_alternatives(masks,cameras,fixture,catalogue,deadline=float("inf")):
    """Revisit side-view components with ambiguous forest votes when a requested nut is missing."""
    lists=component_lists(masks,cameras,fixture)
    choices=[]
    for j in (2,1,0):
        for item in lists[j]:
            if perf_counter()>=deadline:break
            if not (15<=item["area"] and item["span"]<100 and item["vote"][1]>.035):continue
            p=fit_anchor(j,item,"nut",lists,cameras,catalogue.bank["nut"],fixture.table)
            if p and p["overlap"]>.50 and p["score"]>.23:
                choices.append(p)
    return sorted(choices,key=lambda p:-p["score"])
