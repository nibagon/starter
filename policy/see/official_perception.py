"""Step-zero, observation-only competition perception for the public MuJoCo cell."""
import base64
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .official_fixture import Camera, Fixture, fit_pose, register_side, rigid, wrist
from .official_grounding import ground, seat_packets
from .official_masks import PartMasks
from .official_parts import Catalogue, estimate_parts, refine_flat_washer, work_roi, yaw_rot

CAMERAS=("wrist","left","right")


def decode(value):
    if isinstance(value,np.ndarray):return value
    data=value if isinstance(value,bytes) else base64.b64decode(value)
    image=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    if image is None or image.shape!=(360,640,3):raise ValueError("Expected a native 640x360 JPEG")
    return image


class OfficialPerception:
    def __init__(self,assets,weights):
        assets,weights=Path(assets),Path(weights)
        self.fixture=Fixture(assets)
        self.catalogue=Catalogue(assets)
        path=weights/"masks.xml"
        meta=json.loads((weights/"manifest.json").read_text())
        if hashlib.sha256(path.read_bytes()).hexdigest()!=meta["sha256"]:
            raise ValueError("Part-mask weights do not match their manifest")
        self.masks=PartMasks(path)
        setup=json.loads((weights/"goal_camera.json").read_text())
        self.goal_camera=Camera.with_fovy(np.array(setup["T_base_optical"]),setup["fovy_deg"])

    def observe(self,obs):
        """Use JPEG bytes/base64 or native BGR arrays. No task id, seed or scorer fields are read."""
        start=perf_counter()
        live=[decode(obs["images"][c]) for c in CAMERAS]
        goal=[decode(obs["goal"][c]) for c in CAMERAS]
        camera=wrist(obs["proprio"])
        fit=fit_pose(self.fixture,[live[0],goal[0]],[camera,self.goal_camera])
        if fit is None:
            return dict(parts=[],goals=[],seats={},unresolved=["fixture unavailable"],seconds=perf_counter()-start)
        pose=fit["pose"]
        cameras=[camera]
        for i,n in enumerate(CAMERAS[1:],1):
            nominal=self.fixture.cameras[n]
            estimated=register_side(self.fixture,live[i],nominal,pose)
            cameras.append(estimated if estimated is not None else nominal)
        goal_cameras=[self.goal_camera,*cameras[1:]]
        masks=[self.masks.predict(image,work_roi(cam,self.fixture)) for image,cam in zip(live,cameras)]
        goal_masks=[self.masks.predict(image,work_roi(cam,self.fixture)) for image,cam in zip(goal,goal_cameras)]
        parts=estimate_parts(masks,cameras,self.fixture,self.catalogue,refine=True)
        parts=[refine_flat_washer(p,self.catalogue.specs[p["catalogue"]],live[0],camera,self.fixture.table) for p in parts]
        parts.sort(key=lambda p:(p["kind"],p["catalogue"],float(p["pos"][0]),float(p["pos"][1])))
        for i,p in enumerate(parts):
            p["id"]=f'{p["kind"]}_{i}'
            p["dimensions"]={k:v for k,v in self.catalogue.specs[p["catalogue"]].items() if k in
                             ("diameter","length","head_height","across_flats","thickness","hole","outer_diameter","size")}
            if p["kind"]=="washer":
                p["dimensions"]["hole"]=self.catalogue.specs[p["catalogue"]]["inner_diameter"]
        seats=seat_packets(self.fixture,pose)
        plans,missing=ground(obs["instruction"],parts,seats,masks,goal_masks,cameras,goal_cameras)
        packets=[]
        for i,p in enumerate(parts):
            pos,R=p["pos"],p["rot"]
            axis=R[:,0 if p["kind"]=="bolt" else 2]
            out={k:p[k] for k in ("id","kind","catalogue","score","views","dimensions")}
            uncertain=[]
            if p["views"]<2 or p["overlap"]<.65:uncertain.append("position")
            if p["kind"]=="bolt" and (p["axis_margin"] is None or p["axis_margin"]<.012):
                uncertain.append("directed_axis")
            if p["kind"]=="nut":uncertain.append("flat_yaw")
            if p["kind"]=="washer":uncertain.append("yaw_unobservable")
            out.update(index=i,T_base_part=rigid(R,pos).tolist(),axis_base=axis.tolist(),
                       confidence=dict(silhouette_iou=p["overlap"],axis_margin=p["axis_margin"]),uncertain=uncertain)
            if p["kind"]=="bolt":
                L,H=p["dimensions"]["length"],p["dimensions"]["head_height"]
                out["points_base"]={k:(pos+x*axis).tolist() for k,x in
                                    (("tip",-(L+H)/2),("under_head",(L-H)/2),("head",L/2))}
            packets.append(out)
        indices={p["id"]:p["index"] for p in packets}
        for g in plans:
            g["part_index"]=indices[g["part"]]
            g["on_index"]=indices.get(g["on"])
        return dict(T_base_fixture=rigid(yaw_rot(pose[2]),[*pose[:2],self.fixture.table]).tolist(),
                    fixture_median_px=fit["median_px"],parts=packets,seats=seats,goals=plans,
                    unresolved=missing,seconds=perf_counter()-start)


class ControllerWorld:
    """Read a frozen step-zero packet with rcmj's world interface. Caller advances step_index."""
    def __init__(self,packet):
        self.packet=packet
        self.by_id={p["id"]:p for p in packet["parts"]}
        self.step_index=0

    def step(self):
        return self.step_index

    def fixture(self):
        transform=np.asarray(self.packet["T_base_fixture"])
        return (float(transform[0,3]),float(transform[1,3]),float(np.arctan2(transform[1,0],transform[0,0])))

    def part(self,name):
        p=self.packet["parts"][name] if isinstance(name,int) else self.by_id[name]
        dims={k:p["dimensions"].get(k,0.) for k in ("diameter","length","head_height","across_flats","thickness","outer_diameter","hole")}
        return dict(T=np.array(p["T_base_part"]),shape=p["kind"],catalogue=p["catalogue"],**dims,
                    confidence=p["confidence"],uncertain=p["uncertain"])

    def seat(self,seat_id):
        s=self.packet["seats"][seat_id]
        return dict(kind=s["kind"],xy=np.array(s["centre_base"][:2]),top_z=s["top_z_base"],floor_z=s["floor_z_base"],
                    yaw=s["yaw_base"],half=np.array(s.get("tray_inner_half_xy",[0.,0.])),diameter=s.get("diameter",0.),
                    across_flats=s.get("across_flats",0.),flat_normal_yaw=s.get("flat_normal_yaw_base",0.),
                    chamfer=s.get("chamfer",0.))
