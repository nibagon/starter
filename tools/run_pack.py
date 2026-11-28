"""Run the hand-written skills with TRUE positions on any task the engine can serve: the two public ones or a task
from a pack directory of our own guesses at hidden tasks (D:\\Hackathon\\rcsim\\mj\\packs\\<dir>\\<task>.json).

    D:\\Hackathon\\rcsim\\rc_engine_env\\Scripts\\python.exe -X utf8 rcmj\\run_pack.py --pack D:/Hackathon/rcsim/mj/packs/round22_a --seeds 242-245 [--task local_bolt_decoy] [--video DIR]
    ... rcmj\\run_pack.py --task bolt_and_nut_to_fixture --seeds 0-7

Jobs come from the task's own goal list (part, seat, on, pose) in its order. Development only.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ENGINE = "D:/Hackathon/20261128RealityCheck/organiser_pack/contestant_pack_1128b/reality-check-practice/engine"
sys.path.insert(0, ENGINE)

import numpy as np  # noqa: E402

import motion  # noqa: E402
import skills  # noqa: E402
from rc_engine import cell  # noqa: E402
from rc_engine.packs import load_packs  # noqa: E402
from rc_engine.schema import JointDelta  # noqa: E402
from rc_engine.tasks import builtin_catalog  # noqa: E402


class TruthWorld:
    def __init__(self, env):
        self.env = env

    def step(self):
        return self.env.step_count

    def parts(self):
        return [tp.name for tp in self.env.task.parts] + list(self.env.active_clutter)

    def part(self, name):
        p = self.env._parts[name].part
        pos, rot = self.env.part_pose(name)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = rot, pos - [0.0, 0.0, cell.BASE_Z]
        return {"T": T, "shape": p.shape, "catalogue": p.part_id, "diameter": p.diameter, "length": p.length, "head_height": p.head_height,
                "across_flats": p.across_flats, "thickness": p.thickness, "outer_diameter": p.outer_diameter, "hole": p.hole}

    def seat(self, seat_id):
        s = self.env.seats[seat_id]
        return {"kind": s.kind, "xy": np.array(s.xy), "top_z": s.top_z - cell.BASE_Z, "floor_z": s.floor_z - cell.BASE_Z, "yaw": s.yaw,
                "half": np.array(s.half), "diameter": s.diameter, "across_flats": s.across_flats, "flat_normal_yaw": s.flat_normal_yaw,
                "chamfer": s.chamfer}

    def fixture(self):
        f = self.env.fixture_pose
        return (f.x, f.y, f.yaw)

    def look_again(self, obs):
        """Goal parts that are back on the table (true positions): low, and outside the tray."""
        import math
        f = self.env.fixture_pose
        c, s = math.cos(f.yaw), math.sin(f.yaw)
        out = []
        for g in self.env.task.goals:
            pos, _ = self.env.part_pose(g.part)
            x, y = c * (pos[0] - f.x) + s * (pos[1] - f.y), -s * (pos[0] - f.x) + c * (pos[1] - f.y)
            near_fixture = -0.145 < x < 0.145 and -0.135 < y < 0.135
            if pos[2] - cell.BASE_Z < -0.187 + 0.06 and not near_fixture and not self.goal_met(g):
                out.append(g.part)
        return out

    def goal_met(self, g):
        try:
            return bool(self.env._goal_ok(g))
        except Exception:
            return False


def watch_limits(env):
    """Record the flange's top speed and the smallest room inside the safety box over a repetition (the engine
    checks both every 5 ms; this listens in). Returns the dict it keeps: v (m/s), room (m)."""
    peak = {"v": 0.0, "room": 9.0}
    box = getattr(env, "_box", None)
    if box is None:
        return peak
    if getattr(box, "_watched", None) is not None:        # already listening: start a new count
        box._watched.update(v=0.0, room=9.0)
        return box._watched
    box._watched = peak
    from rc_engine import arm_limits
    inner = box.check

    def check(data):
        peak["v"] = max(peak["v"], box.speed(data))
        peak["room"] = min(peak["room"], arm_limits.box_margin(box.points(data)))
        return inner(data)
    box.check = check
    return peak


def describe(part):
    T = part["T"]
    if part["shape"] == "bolt":
        a = T[:3, 0]
        return "lying" if abs(a[2]) < 0.6 else ("on its head %d deg off" % round(np.degrees(np.arccos(min(1.0, -a[2])))) if a[2] < 0 else "head up")
    return "flat" if abs(T[2, 2]) > 0.8 else "on edge"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default="")
    ap.add_argument("--task", default="")
    ap.add_argument("--seeds", default="242-245")
    ap.add_argument("--video", default="")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--max_steps", type=int, default=600)
    ap.add_argument("--match", default="", help="only the tasks whose id matches this regular expression")
    ap.add_argument("--shard", default="", help="i/n: every n-th task starting at the i-th (to run a pack in parallel)")
    args = ap.parse_args()
    seeds = []
    for chunk in args.seeds.split(","):
        a, _, b = chunk.partition("-")
        seeds += list(range(int(a), int(b or a) + 1))
    catalog = builtin_catalog()
    tasks = [args.task] if args.task else []
    if args.pack:
        added = load_packs(args.pack, catalog)
        tasks = tasks or added
    if args.match:
        import re
        tasks = [t for t in tasks if re.search(args.match, t)]
    if args.shard:
        i, n = (int(v) for v in args.shard.split("/"))
        tasks = sorted(tasks)[i::n]
    totals = {}
    for task in tasks:
        env = catalog.make(task)
        env.render = bool(args.video)
        world = TruthWorld(env)
        peak = watch_limits(env)
        scores = []
        for seed in seeds:
            env.reset(seed)
            peak = watch_limits(env)                      # a reset may build a new model, and with it a new box
            arm = motion.Arm()
            notes = []
            goals = [dict(part=g.part, seat=g.seat, on=g.on, pose=g.pose) for g in env.task.goals]
            starts = ", ".join(f"{world.part(g['part'])['catalogue']} {describe(world.part(g['part']))}" for g in goals)
            frames, result, status = [], None, "ran out of steps"
            try:
                skill = skills.run_jobs(arm, world, goals, log=notes.append)
                action = next(skill)
                while env.step_count < args.max_steps:
                    result = env.step(JointDelta(values=[float(v) for v in action[0]], gripper=float(action[1])))
                    if args.video and env.step_count % 2 == 0:
                        cams = {c.name: c for c in env.spec.cameras}
                        frames.append(np.concatenate([env._grab(env.data, n, (cams[n].width, cams[n].height)) for n in ("right", "left")], axis=1))
                    if result.done:
                        status = "simulator says done"
                        break
                    raw = result.obs
                    try:
                        action = skill.send({"joint_pos": np.array(raw.joint_pos), "joint_vel": np.array(raw.joint_vel), "gripper": float(raw.gripper)})
                    except StopIteration as stop:
                        status = stop.value or "skill ended"
                        break
            except Exception as exc:  # a planning error: say which, score what the simulator gives
                status = f"{type(exc).__name__}: {exc}"
            ok = bool(result and result.success)
            score = float(result.score) if result else 0.0
            scores.append(score)
            q = f", precision {result.quality:.2f} ({result.quality_limit})" if ok and result.quality < 0.999 else ""
            peaks = getattr(env, "safety_peaks", {}) or {}
            force, power = peaks.get("tcp_force_n", 0.0), peaks.get("power_w", 0.0)
            if force > 150 or power > 300:      # what would stop the real arm (not scored in simulation)
                q += f" | SAFETY force {force:.0f} N power {power:.0f} W"
            stop = getattr(env, "protective_stop", None)
            if stop:                                    # the real arm's safety limits: the repetition was ended
                q += f" | PROTECTIVE STOP {stop.get('limit')} {stop.get('value')} at step {stop.get('step')}"
            q += f" | flange peak {peak['v']:.2f} m/s, box room {peak['room'] * 100:.0f} cm"
            tail = "" if args.quiet else " | " + "; ".join(notes)
            print(f"{task} seed {seed}: {env.episode.instruction!r} [{starts}] -> {'SUCCESS' if ok else 'no'} in {env.step_count} steps, "
                  f"score {score:.1f}{q} | {status}{tail}", flush=True)
            if args.video and frames:
                import imageio.v2 as imageio
                os.makedirs(args.video, exist_ok=True)
                imageio.mimsave(os.path.join(args.video, f"{task}_s{seed}.mp4"), frames, fps=10, macro_block_size=1)
        totals[task] = (float(np.mean(scores)), sum(s >= 70 for s in scores), len(scores))
        env.close()
    for task, (mean, wins, n) in totals.items():
        print(f"== {task}: {wins} of {n}, mean {mean:.1f}")


if __name__ == "__main__":
    main()
