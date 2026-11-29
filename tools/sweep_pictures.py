"""Run the assembled policy FROM PICTURES on many practice tasks and record, for every run, what the policy saw
against the truth, which jobs it issued against the task's goals, how each job ended and what the simulator scored:
enough to say of every miss whether it was seen wrong, read wrong or handled wrong.

    D:\\Hackathon\\rcsim\\rc_engine_env\\Scripts\\python.exe -X utf8 rcmj\\sweep_pictures.py --pack D:/Hackathon/rcsim/mj/packs/matrix_double
        --seeds 300-301 [--match REGEX] [--shard i/n] --out D:/Hackathon/rcsim/logs/pics/double_0.jsonl
    ... rcmj\\sweep_pictures.py --summary D:/Hackathon/rcsim/logs/pics        (reads every .jsonl in the folder)

Development only; the truth is read from the simulator beside the policy and never reaches it.
"""
import argparse
import contextlib
import glob
import io
import json
import math
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.environ.get("RC_ENGINE_DIR") or "D:/Hackathon/20261128RealityCheck/organiser_pack/contestant_pack_1128b/reality-check-practice/engine"
POLICY = os.environ.get("RC_POLICY_DIR") or "D:/Hackathon/rcsim/mj/rcpolicy"


def kind_of(goal):
    if goal["on"] and not goal["seat"]:
        return "on_bolt"
    if goal["on"]:
        return "through"
    if goal["seat"] == "tray":
        return "stand" if goal["pose"] == "standing" else "tray"
    return "pocket" if goal["seat"].startswith("hex") else ("ring" if goal["shape"] == "washer" else "hole")


def summary(folder):
    rows = []
    for path in sorted(glob.glob(os.path.join(folder, "*.jsonl"))):
        rows += [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    if not rows:
        print("no runs")
        return
    def cause(r):
        if r["success"]:
            return "completed"
        if r.get("stop"):
            return f"protective stop: {r['stop'].get('limit')}"
        if not r["jobs_ok"]:
            return "read wrong (jobs differ from the goals)"
        if any("skipped" in s for s in r["notes"]):
            return "no routine (job skipped)"
        seen = max([g["pos_mm"] for g in r["goals"] if g["pos_mm"] is not None] or [0.0])
        if any(g["pos_mm"] is None for g in r["goals"]):
            return "seen wrong (goal part not found)"
        failed = [s for s in r["notes"] if "failed" in s]
        tag = "seen wrong (> 6 mm)" if seen > 6.0 else "handled wrong"
        return f"{tag}: {failed[0].split('failed: ')[1].split(' at step')[0] if failed else 'every job reported done'}"
    by_kind, causes = {}, {}
    for r in rows:
        key = "+".join(sorted(g["kind"] for g in r["goals"])) if len(r["goals"]) > 1 and not any(g["kind"] == "through" for g in r["goals"]) \
            else ("through" if any(g["kind"] == "through" for g in r["goals"]) else r["goals"][0]["kind"])
        b = by_kind.setdefault(key, [0, 0, 0.0, 0, 0.0])
        b[0] += r["success"]; b[1] += 1; b[2] += r["score"]
        if r["success"]:
            b[3] += r["steps"]; b[4] += r["quality"]
        c = cause(r)
        if c != "completed":
            causes.setdefault(c, []).append(f"{r['task']}/{r['seed']}")
    total = sum(b[0] for b in by_kind.values()), sum(b[1] for b in by_kind.values())
    print(f"{total[0]} of {total[1]} completed from pictures; mean score {sum(b[2] for b in by_kind.values()) / total[1]:.1f}")
    for key, b in sorted(by_kind.items()):
        print(f"  {key:16s} {b[0]:3d} of {b[1]:3d}  mean score {b[2] / b[1]:6.1f}  steps {b[3] / max(1, b[0]):4.0f}  precision {b[4] / max(1, b[0]):.2f}")
    print("misses by cause:")
    for c, where in sorted(causes.items(), key=lambda kv: -len(kv[1])):
        print(f"  {len(where):3d}  {c}: {', '.join(where[:6])}{' ...' if len(where) > 6 else ''}")
    errs = [g["pos_mm"] for r in rows for g in r["goals"] if g["pos_mm"] is not None]
    if errs:
        errs.sort()
        print(f"goal part position error at the first look: median {errs[len(errs) // 2]:.1f} mm, 90% {errs[int(len(errs) * 0.9)]:.1f} mm, worst {errs[-1]:.1f} mm")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", action="append", default=[])
    ap.add_argument("--task", default="")
    ap.add_argument("--match", default="")
    ap.add_argument("--shard", default="")
    ap.add_argument("--seeds", default="300-301")
    ap.add_argument("--max_steps", type=int, default=600)
    ap.add_argument("--out", default="")
    ap.add_argument("--summary", default="")
    ap.add_argument("--profile", default="public", choices=["public", "eval"],
                    help="eval: the pack's own profiles/eval.json (our guess at the wider judged variation)")
    args = ap.parse_args()
    if args.summary:
        return summary(args.summary)
    sys.path.insert(0, ENGINE)
    sys.path.insert(0, POLICY)
    sys.path.insert(0, HERE)
    os.environ.setdefault("RC_WEIGHTS_DIR", "D:/Hackathon/rcsim/mj/weights")
    import numpy as np
    from rc_engine import cell
    from rc_engine.packs import load_packs
    from rc_engine.schema import JointDelta
    from rc_engine.tasks import builtin_catalog
    from run_policy import encode_obs
    from policy.main import RCPolicy
    from rc_engine import arm_limits
    peak = [0.0]                                              # the flange's real speed, highest physics substep of the run
    real_speed = arm_limits.SafetyBox.speed

    def watched(self, data):
        v = real_speed(self, data)
        peak[0] = max(peak[0], v)
        return v
    arm_limits.SafetyBox.speed = watched

    seeds = []
    for chunk in args.seeds.split(","):
        a, _, b = chunk.partition("-")
        seeds += list(range(int(a), int(b or a) + 1))
    catalog = builtin_catalog()
    tasks = []
    for pack in args.pack:
        tasks += load_packs(pack, catalog)
    tasks = [args.task] if args.task else (tasks or ["bolt_to_tray", "bolt_and_nut_to_fixture"])
    if args.match:
        tasks = [t for t in tasks if re.search(args.match, t)]
    if args.shard:
        i, n = (int(v) for v in args.shard.split("/"))
        tasks = sorted(tasks)[i::n]
    policy = RCPolicy()
    with contextlib.redirect_stdout(io.StringIO()):
        policy.load()
    out = open(args.out, "a", encoding="utf-8") if args.out else None

    def truth(env, name):
        p = env._parts[name].part
        pos, rot = env.part_pose(name)
        return {"catalogue": p.part_id, "shape": p.shape, "p": np.array(pos) - [0.0, 0.0, cell.BASE_Z], "R": np.array(rot)}

    for task in tasks:
        env = catalog.make(task)
        pass                                             # pictures are rendered: the policy works from them
        for seed in seeds:
            raw = env.reset(seed) if args.profile == "public" else env.reset(seed, {"profile": args.profile})
            names = [tp.name for tp in env.task.parts]
            start = {n: truth(env, n) for n in names}
            goals = [{"part": g.part, "seat": g.seat or "", "on": g.on or "", "pose": g.pose or "", "shape": start[g.part]["shape"],
                      "catalogue": start[g.part]["catalogue"]} for g in env.task.goals]
            for g in goals:
                g["kind"] = kind_of(g)
            log, result, first, spent, idle, fixture_seen = io.StringIO(), None, True, 0.0, 0, None
            peak[0] = 0.0
            while env.step_count < args.max_steps:
                body = encode_obs(env.spec, env.step_count, raw, 90)
                body["episode_id"] = f"{task}-{seed}"
                if env.spec.visibility != "public":
                    body["task_id"] = env.spec.wire_id
                t0 = time.perf_counter()
                with contextlib.redirect_stdout(log):
                    action = policy.act(body)
                spent += time.perf_counter() - t0
                if first:                                     # what the policy saw and decided, against the truth
                    first = False
                    seen = {}
                    try:
                        fixture_seen = [round(float(v), 4) for v in policy.world.fixture()]
                    except Exception:
                        fixture_seen = None
                    try:
                        for pid in policy.world.parts():
                            p = policy.world.part(pid)
                            seen[pid] = {"catalogue": p["catalogue"], "T": np.array(p["T"], float)}
                    except Exception:
                        pass
                    def match(pid):                           # the true part a seen part is: same catalogue and nearest, within 8 cm
                        s = seen.get(pid)
                        if s is None:
                            return None
                        near = sorted((float(np.linalg.norm(start[n]["p"][:2] - s["T"][:2, 3])), n) for n in names)
                        same = [(d, n) for d, n in near if start[n]["catalogue"] == s["catalogue"] and d < 0.08]
                        return same[0][1] if same else (near[0][1] + "?" if near and near[0][0] < 0.04 else None)
                    issued = []
                    try:
                        text = log.getvalue()
                        jobs_line = [l for l in text.splitlines() if "jobs [" in l]
                        skill_jobs = getattr(policy, "last_jobs", None)
                    except Exception:
                        jobs_line, skill_jobs = [], None
                    m = re.search(r"jobs (\[.*?\]); unresolved", jobs_line[0]) if jobs_line else None
                    for part_id, seat, pose in (eval(m.group(1)) if m else []):
                        on = seat[3:] if seat.startswith("on ") else ""
                        issued.append((match(part_id), "" if on else seat, match(on) if on else "", pose))
                    wanted = [(g["part"], g["seat"] if not (g["on"] and not g["seat"]) else "", g["on"], g["pose"]) for g in goals]
                    # a bolt through a washer is named in the task as seat + on; the policy's job carries both too
                    issued_cmp = sorted((str(a), b, str(c or ""), d) for a, b, c, d in issued)
                    wanted_cmp = sorted((str(a), b, str(c or ""), d) for a, b, c, d in wanted)
                    jobs_ok = [x[:2] + x[3:] for x in issued_cmp] == [x[:2] + x[3:] for x in wanted_cmp]
                    for g in goals:                           # how well the goal part was located
                        best = None
                        for pid, s in seen.items():
                            if match(pid) == g["part"]:
                                best = s
                        if best is None:
                            g["pos_mm"], g["axis_deg"] = None, None
                            continue
                        t = start[g["part"]]
                        g["pos_mm"] = round(float(np.linalg.norm(best["T"][:2, 3] - t["p"][:2])) * 1000, 1)
                        k = 0 if g["shape"] == "bolt" else 2    # a bolt's axis is its x, a nut's or washer's its z
                        c = float(best["T"][:3, k] @ t["R"][:, k])
                        g["axis_deg"] = round(math.degrees(math.acos(min(1.0, abs(c) if g["shape"] != "bolt" else max(-1.0, c)))), 1)
                for one in (action["actions"] if action.get("type") == "action_chunk" else [action]):
                    result = env.step(JointDelta(values=one["values"], gripper=one["gripper"]))
                    if result.done or env.step_count >= args.max_steps:
                        break
                raw = result.obs
                idle = idle + 1 if action.get("type") == "action_chunk" else 0
                if result.done or idle >= 2:                  # the routine has ended and nothing moved for 32 steps: no point in waiting
                    break
            for g in goals:                                   # where each goal part ended, against its seat (truth)
                try:
                    end = truth(env, g["part"])
                    g["end_z_mm"] = round(float(end["p"][2] + 0.187) * 1000, 1)        # above the table
                    k = 0 if g["shape"] == "bolt" else 2
                    g["end_tilt_deg"] = round(math.degrees(math.acos(min(1.0, abs(float(end["R"][2, k]))))), 1)
                    if g["seat"]:
                        seat = env.seats[g["seat"]]
                        g["end_off_mm"] = [round(float(end["p"][0] - seat.xy[0]) * 1000, 1), round(float(end["p"][1] - seat.xy[1]) * 1000, 1)]
                        g["seat_top_mm"] = round(float(seat.top_z - cell.BASE_Z + 0.187) * 1000, 1)
                    g["met"] = bool(env._goal_ok(env.task.goals[goals.index(g)]))
                except Exception as exc:
                    g["end_error"] = f"{type(exc).__name__}: {exc}"
            peaks = getattr(env, "safety_peaks", {}) or {}
            notes = [l[5:] for l in log.getvalue().splitlines() if l.startswith("[rc] ") and ("->" in l or "failed" in l or "skipped" in l or "look" in l or "stopped in" in l or "held back" in l
                                                                                   or "nothing between" in l or "let go over" in l or "trying again" in l)]
            row = {"task": task, "seed": seed, "instruction": env.episode.instruction, "success": bool(result.success), "score": round(float(result.score), 2),
                   "steps": int(env.step_count), "quality": round(float(result.quality), 3), "limit": str(result.quality_limit or ""),
                   "jobs_ok": bool(jobs_ok), "issued": [list(map(str, x)) for x in issued], "goals": goals, "notes": notes,
                   "force": round(float(peaks.get("tcp_force_n", 0.0))), "power": round(float(peaks.get("power_w", 0.0))), "act_s": round(spent, 1), "flange_peak": round(peak[0], 3),
                   "stop": getattr(env, "protective_stop", None), "profile": args.profile,
                   "fixture": [round(float(v), 4) for v in (env.fixture_pose.x, env.fixture_pose.y, env.fixture_pose.yaw)],
                   "fixture_seen": fixture_seen}
            line = json.dumps(row)
            if out:
                out.write(line + "\n")
                out.flush()
            worst = max([g["pos_mm"] for g in goals if g["pos_mm"] is not None] or [0.0])
            print(f"{task} seed {seed}: {'SUCCESS' if row['success'] else 'no'} in {row['steps']} steps, score {row['score']:.1f}, precision {row['quality']:.2f}"
                  f" {row['limit']} | jobs {'ok' if jobs_ok else 'WRONG ' + str(row['issued'])} | seen within {worst:.1f} mm | "
                  + "; ".join(n for n in notes if "failed" in n or "skipped" in n)
                  + (f" | PROTECTIVE STOP {row['stop']}" if row["stop"] else ""), flush=True)
        env.close()


if __name__ == "__main__":
    main()
