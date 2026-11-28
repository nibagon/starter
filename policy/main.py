"""Reality Check policy: look once, then pick and place by hand-written control.

Step 0 of a repetition: the perception stage (policy/see) reads the six JPEGs, the instruction and the palm pose
and returns where the fixture and the parts are and which part goes to which seat. From then on the controller
(policy/ctl) plays a pick-and-place routine, one joint_delta per /act call, using only proprio for feedback.

Nothing is learned on the organisers' data except a small random forest that marks part pixels; it is in the
model snapshot (/weights/part_masks_v1). No network, no files written.
"""
from __future__ import annotations

import os
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

try:
    from rc_sdk.policy import Policy
except ImportError:  # local runs outside the image
    class Policy:  # type: ignore[no-redef]
        pass

HERE = Path(__file__).resolve().parent


def weights_dir() -> Path:
    return Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")


def hold(gripper: float = 1.0) -> dict[str, Any]:
    return {"type": "joint_delta", "values": [0.0] * 6, "gripper": float(gripper)}


class World:
    """What the controller asks about the scene: the step-0 perception packet, plus a second look at a flat nut's
    angle from the wrist camera when the hand is above it (the first look can be off by a whole flat)."""

    def __init__(self, base, nut_yaw):
        self.base, self.nut_yaw = base, nut_yaw
        self.step_index = 0

    def step(self):
        return self.step_index

    def fixture(self):
        return self.base.fixture()

    def parts(self):
        return list(self.base.by_id)

    def part(self, name):
        return self.base.part(name)

    def seat(self, seat_id):
        return self.base.seat(seat_id)

    def wants_second_look(self, part, seat):
        return part["shape"] == "nut" and abs(part["T"][2, 2]) > 0.8 and seat["kind"] == "hex_pocket"

    def refine(self, name, part, seat, obs):
        raw = obs.get("raw")
        if raw is None:
            return None
        T = np.array(part["T"], float)
        try:
            centre, degrees, confidence = self.nut_yaw(raw["images"]["wrist"], raw["proprio"], T[:3, 3], part["catalogue"])
        except Exception as exc:  # a failed second look must not cost the job
            print(f"[rc] second look failed: {type(exc).__name__}: {exc}", flush=True)
            return None
        if confidence <= 0.0:
            print(f"[rc] second look at {name}: nothing usable", flush=True)
            return None
        yaw = np.radians(degrees)
        before = np.arctan2(T[1, 0], T[0, 0])
        turn = (yaw - before + np.pi / 6) % (np.pi / 3) - np.pi / 6        # the same flats, by the nearest sixth of a turn
        c, s_ = np.cos(turn), np.sin(turn)
        T[:3, :3] = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]]) @ T[:3, :3]
        moved = 0.0
        if centre is not None and np.all(np.isfinite(centre)):
            centre = np.asarray(centre, float)
            moved = float(np.linalg.norm(centre[:2] - T[:2, 3]))
            if moved < 0.02:                                   # a correction of more than 2 cm is a different object: keep the first look
                T[:2, 3] = centre[:2]
        print(f"[rc] second look at {name}: flats turned by {np.degrees(turn):+.1f} deg, centre moved {moved * 1000:.1f} mm "
              f"(confidence {confidence:.2f})", flush=True)
        return {**part, "T": T}


class RCPolicy(Policy):
    def load(self) -> None:
        from .ctl import kin, motion, skills  # noqa: F401  (imports numpy only)
        from .see.official_nut_yaw import observe_flat_nut
        from .see.official_perception import ControllerWorld, OfficialPerception

        self.nut_yaw = observe_flat_nut

        self.kin, self.motion, self.skills = kin, motion, skills
        self.ControllerWorld = ControllerWorld
        self.vision = OfficialPerception(HERE / "assets", weights_dir() / "part_masks_v1")
        self.episode: Any = None
        self.skill = None
        self.last_grip = 1.0
        print(f"[rc] loaded: perception weights from {weights_dir() / 'part_masks_v1'}", flush=True)

    # ------------------------------------------------------------------ one repetition
    def _start(self, obs: dict[str, Any]) -> None:
        t0 = time.perf_counter()
        self.arm = self.motion.Arm()
        self.skill, self.status, self.last_grip = None, "", 1.0
        packet = self.vision.observe(obs)
        world = World(self.ControllerWorld(packet), self.nut_yaw)
        self.world = world
        goals = packet.get("goals", [])
        # one job per goal, in the order perception read from the instruction: a part into a seat, optionally "on"
        # another part (a bolt through a washer, a washer over a standing bolt) or in a required pose (standing)
        jobs = [{"part": g["part"], "seat": g.get("seat") or "", "on": g.get("on") or "", "pose": g.get("pose") or ""}
                for g in goals if g.get("part") and (g.get("seat") or g.get("on"))]
        print(f"[rc] episode {obs.get('episode_id')} task {obs.get('task_id')}: {obs.get('instruction')!r}", flush=True)
        print(f"[rc] saw {[(p['id'], p['catalogue']) for p in packet.get('parts', [])]}; "
              f"jobs {[(j['part'], j['seat'] or 'on ' + j['on'], j['pose']) for j in jobs]}; "
              f"unresolved {packet.get('unresolved')}; perception {time.perf_counter() - t0:.2f} s", flush=True)
        if jobs:
            self.skill = self.skills.run_jobs(self.arm, world, jobs, log=lambda m: print(f"[rc] {m}", flush=True))
            self.action = next(self.skill)

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        try:
            if obs.get("episode_id") != self.episode or int(obs.get("step", 0)) == 0:
                self.episode = obs.get("episode_id")
                self._start(obs)
                if self.skill is None:
                    return hold()
            elif self.skill is not None:
                self.world.step_index = int(obs.get("step", 0))
                p = obs["proprio"]
                proprio = {"joint_pos": np.asarray(p["joint_pos"], float), "joint_vel": np.asarray(p["joint_vel"], float),
                           "gripper": float(p["gripper"]), "raw": obs}
                try:
                    self.action = self.skill.send(proprio)
                except StopIteration as stop:
                    print(f"[rc] routine ended at step {obs.get('step')}: {stop.value}", flush=True)
                    self.skill = None
            if self.skill is None:
                return hold(self.last_grip)
            values, grip = self.action
            self.last_grip = float(grip)
            return {"type": "joint_delta", "values": [float(v) for v in values], "gripper": float(grip)}
        except Exception as exc:  # never crash a repetition: hold still and say why
            print(f"[rc] act failed at step {obs.get('step')}: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
            self.skill = None
            return hold(self.last_grip)
