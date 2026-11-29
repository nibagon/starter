"""Step-zero, observation-only competition perception for the public MuJoCo cell."""
from .official_threads import configure_environment, bound_loaded_pools
configure_environment()
import base64
import hashlib
import json
import re
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .official_fixture import Camera, Fixture, fit_pose, register_side, rigid, wrist
from .official_grounding import clauses, disappeared, ground, seat_packets, unresolved_after_images
from .official_goal_images import reconcile
from .official_grounding import fits
from .official_goal_camera import choose_goal_camera
from .official_masks import PartMasks
from .official_washer import moved_washer
from .official_table_registration import raster,table_camera
from .official_washer_pose import fit_washer_ring
from .official_nut_pose import edge_maps, fit_nut
from .official_nut_yaw import observe_nut_yaw
from .official_bolt_pose import fit_bolt, refine_standing_tip
from .official_parts import Catalogue, component_lists, estimate_parts, nut_alternatives, refine_flat_washer, work_roi, yaw_rot

CAMERAS=("wrist","left","right")


def decode(value):
    if isinstance(value,np.ndarray):
        image=value
    else:
        data=value if isinstance(value,bytes) else base64.b64decode(value)
        image=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    if image is None or image.shape!=(360,640,3) or image.dtype!=np.uint8:raise ValueError("Expected a native 640x360 JPEG")
    return image


def discard_bolt_head_jobs(plans, parts, audit):
    """A single hex head can also be fitted as an edge-on nut in the source images."""
    inferred = [g for g in plans if g.get("image_verified") and g["seat"]=="tray" and
                g.get("clause")=="placement visible in goal images" and not g.get("on")]
    if not inferred:
        return plans
    by_id = {p["id"]:p for p in parts}
    explicit = {g.get(k) for g in plans if g.get("clause")!="placement visible in goal images"
                for k in ("part","on")}
    bolts = [by_id[g["part"]] for g in plans if not g.get("image_verified") and
             g["seat"]=="tray" and not g.get("on") and by_id[g["part"]]["kind"]=="bolt"]
    duplicates = set()
    for job in inferred:
        nut = by_id[job["part"]]
        if nut["id"] in explicit or nut["kind"]!="nut" or abs(nut["rot"][2,2])>.25:
            continue
        for bolt in bolts:
            axis = bolt["rot"][:,0]
            dims = bolt["dimensions"]
            if abs(axis[2])>.25 or abs(nut["dimensions"]["across_flats"]-dims["across_flats"])>1e-6:
                continue
            offset = nut["pos"]-(bolt["pos"]+.5*dims["length"]*axis)
            depth = float(offset@axis)
            radial = np.linalg.norm(offset-depth*axis)
            if abs(depth)<=.5*dims["head_height"] and radial<=.25*dims["across_flats"]:
                duplicates.add(nut["id"])
                break
    if duplicates:
        audit[:] = [a for a in audit if a["part"] not in duplicates]
        audit.extend(dict(part=part,decision="duplicate",reason="inferred nut centre inside assigned bolt head")
                     for part in sorted(duplicates))
    return [g for g in plans if g["part"] not in duplicates]


class OfficialPerception:
    def locate_surveyed(self,obs,packet,*,failed_part=None,budget_seconds=8.):
        """Check an empty-hand survey. An explicitly rejected first grasp may name its actor."""
        from .official_survey import locate
        result=locate(self,obs,packet,budget_seconds,failed_part)
        if self.check_corner_sources and result is not None and (
                packet.get("check_corner_pose") or (not packet.get("goals") and
                any(p["kind"] in ("bolt","washer") for p in result.get("parts",())))):
            from .official_corner_sources import survey_confirms_bolts, survey_can_use_corner
            try:
                verified=survey_confirms_bolts(self,obs,result)
            except (MemoryError,cv2.error):
                verified=False
            if verified:
                result.pop("check_corner_pose",None)
                if packet.get("check_corner_pose"):
                    result["corner_pose_verified"]=True
            elif survey_can_use_corner(self,result):
                result["check_corner_pose"]=True
            else:
                result.pop("check_corner_pose",None)
        return result

    def locate_again(self,obs,expected,*,budget_seconds=5.):
        """Check original part identities against a fresh HOME_Q photograph in this episode."""
        from .official_reinspection import locate_again
        return locate_again(self,obs,expected,budget_seconds=budget_seconds)

    def verify_held(self,obs,expected_T_base_part,catalogue):
        """Test a lifted bolt with the step-zero camera calibrations and the loaded pixel classifier."""
        from .official_held_bolt import verify_held
        return verify_held(obs,expected_T_base_part,catalogue,masks=self.masks,
                           side_cameras=getattr(self,"side_cameras",{}))

    split_touching_groups = False
    check_cropped_bolt_direction = False
    check_fixture_bolts = False
    check_corner_sources = False
    corner_poses = ((-.19, 0., 0., .52, 0., 0.),)

    def locate_corner(self, obs, home_packet, *, budget_seconds=5.):
        """Read a fresh wrist photograph against the retained first-look scene."""
        if not self.check_corner_sources:
            return None
        from .official_corner_sources import locate
        previous = self.retry_bolt_sources
        accepted = False
        try:
            packet = locate(self, obs, home_packet, budget_seconds)
            if packet is not None:
                json.dumps(packet, allow_nan=False)
                accepted = True
            return packet
        except (ValueError, TypeError, KeyError, IndexError, ArithmeticError, MemoryError,
                np.linalg.LinAlgError, cv2.error):
            return None
        finally:
            if not accepted:
                self.retry_bolt_sources = previous


    def __init__(self,assets,weights):
        self._cpu_limits=bound_loaded_pools(cv2)
        assets,weights=Path(assets),Path(weights)
        self.fixture=Fixture(assets)
        self.catalogue=Catalogue(assets)
        meta=json.loads((weights/"manifest.json").read_text())
        path=weights/meta.get("file","masks.xml.gz")
        if path.name not in ("masks.xml","masks.xml.gz") or path.parent!=weights:
            raise ValueError("Unknown mask model file")
        if not path.is_file():
            path=weights/("masks.xml" if path.name.endswith(".gz") else "masks.xml.gz")
        expected_hash=meta.get("sha256_gz",meta["sha256"]) if path.suffix==".gz" else meta["sha256"]
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected_hash:
            raise ValueError("Part-mask weights do not match their manifest")
        self.masks=PartMasks(path)
        from .official_yolo_hints import load
        self.hints=load(weights.parent)
        from .official_changed_parts import changed_parts
        self._changed_parts=changed_parts
        self._fit_nut=fit_nut
        self._nut_alternatives=nut_alternatives
        dense_path=weights.parent/"dense_masks_v3"/"masks.onnx"
        self.dense=dense_path.is_file()
        if self.dense:
            from .official_dense_runtime import install
            install(self,dense_path)
        setup=json.loads((weights/"goal_camera.json").read_text())
        self.goal_camera=Camera.with_fovy(np.array(setup["T_base_optical"]),setup["fovy_deg"])

    def observe(self,obs,*,budget_seconds=8.):
        """Use JPEG bytes/base64 or native BGR arrays. No task id, seed or scorer fields are read."""
        start=perf_counter()
        self.side_cameras={}
        self.retry_bolt_sources={}
        if obs.get("step")==0:
            self._corner_scene=None
            self._corner_home_packet=None
        try:
            packet=self._observe(obs,start,start+budget_seconds)
            if packet.get("budget_limited") and not packet.get("goals"):
                packet.update(reading_failed=True,reading_failure="deadline")
            if self.dense:packet["side_camera_fit"]=getattr(self,"survey_side_quality",{})
            # Reject invalid numeric geometry before it can enter the arm's planners.
            json.dumps(packet,allow_nan=False)
            return self._survey_packet(obs,packet)
        except Exception as exc:
            if obs.get("step")==0:
                self._corner_home_packet=None
                self._corner_scene=None
            self.side_cameras={}
            self.retry_bolt_sources={}
            if isinstance(exc,MemoryError) or (isinstance(exc,(cv2.error,RuntimeError)) and
                    any(s in str(exc).lower() for s in ("insufficient memory","bad allocation","out of memory","failed to allocate","bad_alloc"))):
                reason="allocation"
            elif isinstance(exc,TimeoutError):
                reason="deadline"
            else:
                reason="exception"
            return self._survey_packet(obs,dict(parts=[],goals=[],seats={},fixture_fit_poor=True,uncertain_goals=True,
                        reading_failed=True,reading_failure=reason,
                        unresolved=[f"observation unavailable ({type(exc).__name__})"],seconds=perf_counter()-start))

    def _survey_packet(self,obs,packet):
        from .official_survey import requested
        serial=getattr(self,"_survey_serial",0)+1
        self._survey_serial=serial
        needed=requested(packet)
        home=dict(images={"wrist":obs["images"]["wrist"]},proprio=obs["proprio"],goal=obs.get("goal")) if "wrist" in obs.get("images",{}) and "proprio" in obs else None
        self._survey_context=(serial,obs.get("goal"),obs.get("instruction",""),home)
        packet.update(survey=needed,survey_id=serial)
        return packet

    def _observe(self,obs,start,deadline):
        def exhausted():
            return dict(parts=[],goals=[],seats={},fixture_fit_poor=True,uncertain_goals=True,unresolved=["observation budget exhausted"],
                        budget_limited=True,seconds=perf_counter()-start)
        if perf_counter()>=deadline:return exhausted()
        if not np.all(np.isfinite(obs["proprio"]["ee_pos"])):raise ValueError("Invalid palm position")
        live=[decode(obs["images"][c]) for c in CAMERAS]
        goal=[decode(obs["goal"][c]) for c in CAMERAS]
        camera=wrist(obs["proprio"])
        goal_camera,goal_pose,_=choose_goal_camera(live[0],goal[0],camera,self.goal_camera,self.fixture)
        fit=fit_pose(self.fixture,[live[0],goal[0]],[camera,goal_camera])
        if fit is None:
            return dict(parts=[],goals=[],seats={},fixture_fit_poor=True,uncertain_goals=True,
                        reading_failed=True,reading_failure="fixture_unavailable",unresolved=["fixture unavailable"],seconds=perf_counter()-start)
        pose=fit["pose"]
        if self.dense:
            from .official_dense_runtime import cameras as dense_cameras
            cameras=dense_cameras(self,live,pose,camera)
            self.side_cameras.update(zip(CAMERAS[1:],cameras[1:]))
        else:
            cameras=[camera]
            for i,n in enumerate(CAMERAS[1:],1):
                if perf_counter()>=deadline:return exhausted()
                nominal=self.fixture.cameras[n]
                estimated=register_side(self.fixture,live[i],nominal,pose)
                if estimated is not None:
                    self.side_cameras[n]=estimated
                cameras.append(estimated if estimated is not None else nominal)
        goal_cameras=[goal_camera,*cameras[1:]]
        if perf_counter()>=deadline:return exhausted()
        if self.dense:
            home=np.array([-2.932028,-1.278959,-2.076159,-1.365526,1.570474,.615173307])
            q=np.asarray(obs.get("proprio",{}).get("joint_pos",[]))
            aligned=q.shape==(6,) and np.max(np.abs(q-home))<.025
            masks=[self.masks.paired(im,target if i or aligned else im,work_roi(cam,self.fixture))
                   for i,(im,target,cam) in enumerate(zip(live,goal,cameras))]
            goal_masks=[self.masks.paired(im,target if i or aligned else im,work_roi(cam,self.fixture))
                        for i,(im,target,cam) in enumerate(zip(goal,live,goal_cameras))]
        else:
            masks=[self.masks.predict(image,work_roi(cam,self.fixture)) for image,cam in zip(live,cameras)]
            goal_masks=[self.masks.predict(image,work_roi(cam,self.fixture)) for image,cam in zip(goal,goal_cameras)]
        lists=component_lists(masks,cameras,self.fixture)
        if self.hints is not None:
            from .official_yolo_hints import apply
            before=perf_counter()
            apply(lists,masks,self.hints.detect(live),self.hints.mode)
            deadline+=perf_counter()-before
        parts=estimate_parts(masks,cameras,self.fixture,self.catalogue,refine=True,lists=lists,deadline=deadline)
        requested_nut="nut" in obs["instruction"].lower()
        if requested_nut or any(p["kind"] in ("nut","bolt") for p in parts):
            edges=edge_maps(live)
            parts=[fit_bolt(p,self.catalogue,self.fixture,pose,cameras,edges,lists)
                   if p["kind"]=="bolt" and perf_counter()<deadline else p for p in parts]
            parts=[refine_standing_tip(p,self.catalogue.specs[p["catalogue"]],live[0],camera,self.fixture.table)
                   if p["kind"]=="bolt" else p for p in parts]
            parts=[self._fit_nut(p,self.catalogue.specs[p["catalogue"]],cameras,edges,self.fixture.table,lists)
                   if p["kind"]=="nut" and perf_counter()<deadline else p for p in parts]
            def moved_nut(p):
                evidence=[disappeared(p,cameras[i],masks[i],goal_masks[i]) for i in (1,2) if p["refs"][i]>=0]
                return max((x for x in evidence if x is not None),default=0.)
            nut_clauses=[phrase for kind,phrase in clauses(obs["instruction"]) if kind=="nut"]
            minimum=sum(3 if re.search(r"\bthree nuts\b",phrase) else
                        2 if re.search(r"\bnuts\b|\b(?:each|every) nut\b",phrase) else 1 for phrase in nut_clauses)
            found=[p for p in parts if p["kind"]=="nut" and moved_nut(p)>=.45]
            if requested_nut and len(found)<max(1,minimum):
                choices=[]
                for p in self._nut_alternatives(masks,cameras,self.fixture,self.catalogue,deadline):
                    if perf_counter()>=deadline:break
                    if moved_nut(p)<.45:continue
                    if any(np.linalg.norm(q["pos"]-p["pos"])<.035 for q in found):continue
                    if minimum>1 and any(q["kind"]!="nut" and q["kind"] in obs["instruction"].lower()
                                         and np.linalg.norm(q["pos"]-p["pos"])<.035 for q in parts):continue
                    p=self._fit_nut(p,self.catalogue.specs[p["catalogue"]],cameras,edges,self.fixture.table,lists,recover=True)
                    if p["edge_quality"]>.38:choices.append(p)
                    if len(choices)>=4:break
                for nut in sorted(choices,key=lambda p:p["edge_quality"]+.25*p["score"],reverse=True):
                    if len(found)>=max(1,minimum):break
                    if any(np.linalg.norm(q["pos"]-nut["pos"])<.035 for q in found):continue
                    parts=[p for p in parts if np.linalg.norm(p["pos"]-nut["pos"])>=.035 and
                           sum(i>=0 and i==j for i,j in zip(p["refs"],nut["refs"]))<2]+[nut]
                    found.append(nut)
        rings=sum(p["kind"]=="washer" for p in parts)
        washer_clauses=sum(kind=="washer" for kind,_ in clauses(obs["instruction"]))
        if perf_counter()<deadline and "washer" in obs["instruction"].lower() and rings<max(1,washer_clauses):
            named={kind for kind,_ in clauses(obs["instruction"])}
            protected=[p for p in parts if p["kind"] in named] if rings else ()
            ring=moved_washer(live,goal,cameras,pose,self.fixture.table,self.catalogue,protected)
            if ring is not None:
                parts=[p for p in parts if np.linalg.norm(p["pos"]-ring["pos"])>.018]+[ring]
        parts=[refine_flat_washer(p,self.catalogue.specs[p["catalogue"]],live[0],camera,self.fixture.table)
               if perf_counter()<deadline else p for p in parts]
        if any(p["kind"]=="washer" for p in parts) and perf_counter()<deadline:
            table=self.fixture.table
            transform=rigid(yaw_rot(pose[2]),[*pose[:2],table])
            right=table_camera(raster(live[0],camera,table),raster(live[2],cameras[2],table),cameras[2],transform,table)
            views=[(live[0],camera)]
            if right is not None:views.append((live[2],right))
            parts=[fit_washer_ring(p,self.catalogue.specs[p["catalogue"]],views,table)
                   if p["kind"]=="washer" and perf_counter()<deadline else p for p in parts]
        if (goal_pose=="home" and deadline-perf_counter()>1.2 and
                np.linalg.norm(camera.base_from_optical-goal_camera.base_from_optical)<.02 and
                any(word in obs["instruction"].lower() for word in ("bolt","nut"))):
            self._changed_parts(self,parts,live,goal,masks,cameras,
                          rigid(yaw_rot(pose[2]),[*pose[:2],self.fixture.table]),deadline)
            if (getattr(self,"check_crowded_bolts",False) and "bolt" in obs["instruction"].lower()
                    and all(kind=="bolt" for kind,_ in clauses(obs["instruction"])) and deadline-perf_counter()>.18):
                from .official_separated_bolt import recover
                recover(self,parts,live,goal,masks,cameras,rigid(yaw_rot(pose[2]),[*pose[:2],self.fixture.table]),deadline)
        if ((self.split_touching_groups or self.check_cropped_bolt_direction)
                and "bolt" in obs["instruction"].lower() and perf_counter() < deadline):
            from .official_touching_groups import revisit
            aligned_views = np.linalg.norm(camera.base_from_optical-goal_camera.base_from_optical) < .02
            revisit(self,parts,live,goal,masks,cameras,lists,pose,aligned_views,deadline)
        if self.check_fixture_bolts:
            from .official_fixture_bolts import revisit as check_face
            aligned = np.linalg.norm(camera.base_from_optical-goal_camera.base_from_optical) < .02
            check_face(self,parts,obs,live,goal,masks,cameras,lists,pose,fit["poor"],aligned,deadline)
        if self.check_corner_sources and obs.get("step")==0 and goal_pose=="home" and (
                np.linalg.norm(camera.base_from_optical-goal_camera.base_from_optical)<.02):
            from .official_corner_sources import check_weak_direction
            check_weak_direction(self,parts,live,goal,masks,cameras,deadline)
        packet = self._finish_parts(parts, obs, fit, pose, live, goal, masks, goal_masks, cameras,
                                    goal_cameras, goal_pose, start, deadline)
        if self.check_corner_sources and obs.get("step") == 0:
            self._corner_home_packet = packet
            self._corner_scene = (getattr(self, "_survey_serial", 0) + 1, tuple(parts),
                                  (obs, fit, pose, live, goal, masks, goal_masks, cameras, goal_cameras, goal_pose))
            from .official_corner_sources import needs_verification
            if needs_verification(self, packet, parts, lists, cameras, live, goal):
                packet["check_corner_pose"] = True
        return packet

    def _finish_parts(self, parts, obs, fit, pose, live, goal, masks, goal_masks, cameras,
                      goal_cameras, goal_pose, start, deadline):
        camera, goal_camera = cameras[0], goal_cameras[0]
        parts.sort(key=lambda p:(p["kind"],p["catalogue"],float(p["pos"][0]),float(p["pos"][1])))
        for i,p in enumerate(parts):
            p["id"]=f'{p["kind"]}_{i}'
            p["dimensions"]={k:v for k,v in self.catalogue.specs[p["catalogue"]].items() if k in
                             ("diameter","length","head_height","across_flats","thickness","hole","outer_diameter","size")}
            if p["kind"]=="washer":
                p["dimensions"]["hole"]=self.catalogue.specs[p["catalogue"]]["inner_diameter"]
        seats=seat_packets(self.fixture,pose)
        plans,missing=ground(obs["instruction"],parts,seats,masks,goal_masks,cameras,goal_cameras)
        aligned=np.linalg.norm(camera.base_from_optical-goal_camera.base_from_optical)<.02
        plans,audit=reconcile(plans,parts,seats,fits,live,goal,masks,goal_masks,cameras,goal_cameras,aligned)
        if self.check_corner_sources:
            plans=discard_bolt_head_jobs(plans,parts,audit)
        missing=unresolved_after_images(missing,plans,parts)
        from .official_tray_pose import apply as read_tray_poses
        read_tray_poses(plans,parts,seats,masks,goal_masks,goal_cameras)
        from .official_reinspection import remember_bolts
        self.retry_bolt_sources=remember_bolts(parts,plans,live,goal,cameras,aligned)
        packets=[]
        for i,p in enumerate(parts):
            pos,R=p["pos"],p["rot"]
            axis=R[:,0 if p["kind"]=="bolt" else 2]
            out={k:p[k] for k in ("id","kind","catalogue","score","views","dimensions")}
            uncertain=[]
            if p["views"]<2 or p["overlap"]<.65:uncertain.append("position")
            if p["kind"]=="bolt" and (p["axis_margin"] is None or p["axis_margin"]<.012):
                uncertain.append("directed_axis")
            if p["kind"]=="nut":
                if abs(R[2,2])>.8:
                    uncertain.append("flat_yaw")
                    if p["refs"][0]<0:uncertain.append("side_only_position")
                else:
                    uncertain.append("face_normal_sign")
                    out["support_flat_index"]=1
                    out["support_flat_normal_base"]=[0.,0.,-1.]
                    out["support_flat_normal_local"]=(-R[2]).tolist()
            if p["kind"]=="washer":uncertain.append("yaw_unobservable")
            out.update(index=i,T_base_part=rigid(R,pos).tolist(),axis_base=axis.tolist(),
                       confidence=dict(silhouette_iou=p["overlap"],axis_margin=p["axis_margin"]),uncertain=uncertain)
            if p.get("method")=="source_ring_change":
                out["confidence"].update(silhouette_iou=None,ring_change=p["score"])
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
                    fixture_median_px=fit["median_px"],fixture_contour_px=fit["contour_px"],fixture_visible_fraction=fit["visible"],fixture_fit_poor=fit["poor"],
                    goal_camera_pose=goal_pose,parts=packets,seats=seats,goals=plans,
                    unresolved=missing,goal_view_audit=audit,uncertain_goals=bool(missing or not plans or any(a["decision"]=="uncertain" for a in audit)),
                    budget_limited=perf_counter()>=deadline,seconds=perf_counter()-start)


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
                    confidence=p["confidence"],uncertain=p["uncertain"],
                    **{key:p[key] for key in ("support_flat_index","support_flat_normal_base","support_flat_normal_local") if key in p})

    def seat(self,seat_id):
        s=self.packet["seats"][seat_id]
        return dict(kind=s["kind"],xy=np.array(s["centre_base"][:2]),top_z=s["top_z_base"],floor_z=s["floor_z_base"],
                    yaw=s["yaw_base"],half=np.array(s.get("tray_inner_half_xy",[0.,0.])),diameter=s.get("diameter",0.),
                    across_flats=s.get("across_flats",0.),flat_normal_yaw=s.get("flat_normal_yaw_base",0.),
                    chamfer=s.get("chamfer",0.))
