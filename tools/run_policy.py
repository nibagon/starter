"""Drive the assembled submission (D:\\Hackathon\\rcsim\\mj\\rcpolicy) against the organisers' simulator in process,
with exactly what the wire carries: the /act request body (six base64 JPEGs, instruction, proprio) goes in, one
action comes out. No truth reaches the policy. A quick stand-in for the practice tool, not a replacement.

    set PYTHONPATH=D:\\Hackathon\\rcsim\\mj\\vision_cv413
    D:\\Hackathon\\rcsim\\rc_engine_env\\Scripts\\python.exe -X utf8 rcmj\\run_policy.py --task bolt_to_tray --seeds 0-3 [--video DIR]
"""
import argparse
import os
import sys
import time

REPO = "D:/Hackathon/rcsim/mj/rcpolicy"
WEIGHTS = "D:/Hackathon/rcsim/mj/weights"
ENGINE = "D:/Hackathon/20261128RealityCheck/organiser_pack/contestant_pack_1128b/reality-check-practice/engine"
sys.path.insert(0, ENGINE)
sys.path.insert(0, REPO)
os.environ.setdefault("RC_WEIGHTS_DIR", WEIGHTS)

import numpy as np  # noqa: E402

from rc_engine.schema import JointDelta, encode_obs  # noqa: E402
from rc_engine.packs import load_packs  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_pack import watch_limits  # noqa: E402
from rc_engine.tasks import builtin_catalog  # noqa: E402

from policy.main import RCPolicy  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="")
    ap.add_argument("--pack", default="", help="a directory of our own task files (guesses at hidden tasks)")
    ap.add_argument("--seeds", default="0-3")
    ap.add_argument("--video", default="")
    ap.add_argument("--max_steps", type=int, default=1200)
    args = ap.parse_args()
    seeds = []
    for chunk in args.seeds.split(","):
        a, _, b = chunk.partition("-")
        seeds += list(range(int(a), int(b or a) + 1))
    policy = RCPolicy()
    policy.load()
    catalog = builtin_catalog()
    tasks = [args.task] if args.task else []
    if args.pack:
        added = load_packs(args.pack, catalog)
        tasks = tasks or added
    for task in tasks or ["bolt_to_tray"]:
        run(policy, catalog.make(task), task, seeds, args)


def run(policy, env, task, seeds, args):
    args.task = task
    scores, act_seconds = [], []
    for seed in seeds:
        raw = env.reset(seed)
        peak = watch_limits(env)
        frames, result, spent = [], None, 0.0
        while env.step_count < args.max_steps:
            body = encode_obs(env.spec, env.step_count, raw, 90)
            body["episode_id"] = f"{args.task}-{seed}"
            if env.spec.visibility != "public":
                body["task_id"] = env.spec.wire_id          # a hidden task reaches the policy under its anonymous id
            t0 = time.perf_counter()
            action = policy.act(body)
            spent += time.perf_counter() - t0
            for one in (action["actions"] if action.get("type") == "action_chunk" else [action]):   # a chunk: one step each
                result = env.step(JointDelta(values=one["values"], gripper=one["gripper"]))
                if result.done or env.step_count >= args.max_steps:
                    break
            raw = result.obs
            if args.video and env.step_count % 2 == 0:
                frames.append(np.concatenate([raw.images["right"], raw.images["left"]], axis=1))
            if result.done:
                break
        ok = bool(result and result.success)
        scores.append(float(result.score))
        act_seconds.append(spent)
        q = f", precision {result.quality:.2f} ({result.quality_limit})" if ok and result.quality < 0.999 else ""
        stop = getattr(env, "protective_stop", None)
        if stop:
            q += f", PROTECTIVE STOP {stop.get('limit')} {stop.get('value')} at step {stop.get('step')}"
        q += f", flange peak {peak['v']:.2f} m/s, box room {peak['room'] * 100:.0f} cm"
        print(f"== {args.task} seed {seed}: {'SUCCESS' if ok else 'no'} in {env.step_count} steps, score {result.score:.1f}{q}, "
              f"policy time {spent:.1f} s", flush=True)
        if args.video and frames:
            import imageio.v2 as imageio
            os.makedirs(args.video, exist_ok=True)
            imageio.mimsave(os.path.join(args.video, f"policy_{args.task}_s{seed}.mp4"), frames, fps=10, macro_block_size=1)
    print(f"== mean score over {len(scores)} seeds: {np.mean(scores):.2f}; successes {sum(s >= 70 for s in scores)} of {len(scores)}; "
          f"policy time per repetition up to {max(act_seconds):.1f} s")


if __name__ == "__main__":
    main()
