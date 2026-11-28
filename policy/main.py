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


class RCPolicy(Policy):
    def load(self) -> None:
        from .ctl import kin, motion, skills  # noqa: F401  (imports numpy only)
        from .see.official_perception import ControllerWorld, OfficialPerception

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
        world = self.ControllerWorld(packet)
        self.world = world
        goals = packet.get("goals", [])
        # what the controller can do today: a part into a plain seat. A goal "on" another part or with a required
        # pose (a standing bolt) is left alone rather than attempted wrongly.
        jobs = [(g["part"], g["seat"]) for g in goals if g.get("seat") and not g.get("on") and not g.get("pose")]
        if len(jobs) != len(goals):
            print(f"[rc] {len(goals) - len(jobs)} goal(s) not supported yet: {[g for g in goals if (g.get('part'), g.get('seat')) not in jobs]}", flush=True)
        print(f"[rc] episode {obs.get('episode_id')} task {obs.get('task_id')}: {obs.get('instruction')!r}", flush=True)
        print(f"[rc] saw {[(p['id'], p['catalogue']) for p in packet.get('parts', [])]}; jobs {jobs}; "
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
                           "gripper": float(p["gripper"])}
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
