"""Evaluate the policy on many task/seed pairs in parallel Modal containers (CPU, osmesa rendering).

Runs in the judged policy image (same Python packages as judging) with the organisers' engine copied in.
    python3 -m modal run training/modal_eval.py --packs hard_eval,hard_phrase --seeds 100-101 --weights run1
`--packs public` plays the two public tasks; `--packs all` every pack folder.
"""
from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from pathlib import Path

import modal

HOME = Path.home()
ENGINE = Path(os.environ.get("RC_ENGINE_DIR", HOME / "repos/full-contents/engine"))
PACKS = Path(os.environ.get("RC_PACKS_DIR", HOME / "eval-scenes-v2/packs"))
WEIGHT_SETS = Path(os.environ.get("RC_WEIGHT_SETS", HOME / "rcw-sets"))
TRYOUT = Path(os.environ.get("RC_TRYOUT_DIR", HOME / "tryout-wt"))                 # a checkout of the tryout branch
TRYOUT_WEIGHTS = Path(os.environ.get("RC_TRYOUT_WEIGHTS", HOME / "tryout-weights"))  # Shawn404/realitycheck-policy
REPO = Path(__file__).resolve().parents[1]
JUDGED = "ghcr.io/lucasucal/rc-policy@sha256:2f1c2229eb45fd94bba7bdaf0bee623246d96f2664f24396ff41adc872842f99"

image = (
    modal.Image.from_registry(JUDGED)
    .entrypoint([])
    .run_commands("mkdir -p /scratch")
    .env({"MUJOCO_GL": "osmesa", "PYTHONPATH": "/engine:/repo", "YOLO_OFFLINE": "1"})
    .add_local_dir(ENGINE / "rc_engine", "/engine/rc_engine", ignore=["**/__pycache__", "**/*Zone.Identifier"])
    .add_local_dir(REPO / "policy", "/repo/policy", ignore=["**/__pycache__"])
    .add_local_dir(REPO / "rc_sdk", "/repo/rc_sdk", ignore=["**/__pycache__"])
    .add_local_file(REPO / "training/eval_episode.py", "/repo/eval_episode.py")
    .add_local_dir(PACKS, "/packs")
    .add_local_dir(WEIGHT_SETS, "/weight_sets")
    .add_local_dir(TRYOUT / "policy", "/tryout/policy", ignore=["**/__pycache__"])
    .add_local_dir(TRYOUT / "rc_sdk", "/tryout/rc_sdk", ignore=["**/__pycache__"])
    .add_local_dir(TRYOUT_WEIGHTS, "/tryout_weights", ignore=[".cache/**"])
)
app = modal.App("rc-eval", image=image)


@app.function(cpu=2, memory=8192, timeout=60 * 60, max_containers=int(os.environ.get("RC_MAX_CONTAINERS", "50")))
def batch(jobs: list[tuple[str, str, int]], weights: str, policy: str = "ours", env: str = "") -> list[dict]:
    """Several episodes in one container: the policy loads once. Rendering is lazy and an episode ends once the
    policy has held still for 32 steps (see eval_episode.py), so most episodes take seconds, not minutes."""
    import sys
    for kv in filter(None, env.split(",")):
        k, _, v = kv.partition("=")
        os.environ[k] = v
    if policy == "tryout":                     # the tryout branch's policy and its own weights, same evaluator
        os.environ["RC_WEIGHTS_DIR"] = "/tryout_weights"
        sys.path.insert(0, "/repo")
        sys.path.insert(0, "/tryout")
    else:
        os.environ["RC_WEIGHTS_DIR"] = f"/weight_sets/{weights}"
        sys.path.insert(0, "/repo")
    import eval_episode

    out = []
    for pack, task, seed in jobs:
        t0 = time.time()
        profile = "eval" if os.path.exists(f"/packs/{pack}/profiles/eval.json") else ""
        fn = eval_episode.perceive if os.environ.get("RC_MODE") == "perceive" else eval_episode.run
        r = fn(f"/packs/{pack}" if pack != "public" else "", task, seed, profile=profile)
        r["wall_s"] = round(time.time() - t0, 1)
        r["weights"] = (weights if policy == "ours" else "tryout") + (f"[{env}]" if env else "")
        out.append(r)
    return out


@app.function(gpu=["L4", "A10G", "L40S", "T4", "A100"], cpu=2, memory=16384, timeout=60 * 60, max_containers=20)
def batch_gpu(jobs: list[tuple[str, str, int]], weights: str, policy: str = "ours", env: str = "") -> list[dict]:
    """The same batch on a GPU container, for policies that run a model on the GPU (the judged runs have one)."""
    return batch.local(jobs, weights, policy, env)


def _jobs(packs: str, seeds: list[int]):
    names = []
    for name in packs.split(","):
        names += sorted(p.name for p in PACKS.iterdir() if p.is_dir()) if name == "all" else [name]
    jobs = []
    for name in names:
        if name == "public":
            tasks = ["bolt_and_nut_to_fixture", "bolt_to_tray"]
        else:
            if not (PACKS / name).is_dir():
                raise SystemExit(f"no pack folder {PACKS / name}")
            tasks = []
            for f in sorted((PACKS / name).glob("*.json")):
                d = json.loads(f.read_text())
                tasks += [d["task_id"]] if "task_id" in d else [t["task_id"] for t in d["tasks"]]
        jobs += [(name, t, s) for t in tasks for s in seeds]
    return jobs


@app.local_entrypoint()
def main(packs: str = "public", seeds: str = "100-101", weights: str = "run0", out: str = "", limit: int = 0,
         per_container: int = 8, policy: str = "ours", env: str = "", gpu: bool = False):
    seed_list = []
    for chunk in seeds.split(","):
        a, _, b = chunk.partition("-")
        seed_list += list(range(int(a), int(b or a) + 1))
    jobs = _jobs(packs, seed_list)
    if limit:
        jobs = jobs[:limit]
    out = out or f"eval_{weights if policy == 'ours' else 'tryout'}_{int(time.time())}.jsonl"
    print(f"{len(jobs)} episodes -> {out}")
    by_pack = defaultdict(list)
    with open(out, "w") as fh:
        groups = [jobs[i::max(1, len(jobs) // per_container)] for i in range(max(1, len(jobs) // per_container))]
        for group, rs in zip(groups, (batch_gpu if gpu else batch).starmap([(g, weights, policy, env) for g in groups], return_exceptions=True)):
            if isinstance(rs, Exception):
                rs = [{"pack": p, "task": t, "seed": s, "success": False, "score": 0.0, "error": repr(rs)} for p, t, s in group]
            for r in rs:
                fh.write(json.dumps(r) + "\n"); fh.flush()
                by_pack[r["pack"]].append(r)
                print(f"{r['pack']}/{r['task']} s{r['seed']}: {'OK ' if r.get('success') else 'no '} {r.get('score', 0) or 0:6.1f}"
                      f"{'  ERROR' if r.get('error') else ''}", flush=True)
    _summary(by_pack)


def _summary(by_pack):
    print("\npack            episodes  success  mean score")
    for p, rs in sorted(by_pack.items()):
        print(f"{p:16s}{len(rs):8d}{sum(r.get('success', False) for r in rs) / len(rs):9.0%}{sum(r.get('score', 0) for r in rs) / len(rs):11.1f}")
    allr = [r for rs in by_pack.values() for r in rs]
    print(f"{'ALL':16s}{len(allr):8d}{sum(r.get('success', False) for r in allr) / max(1, len(allr)):9.0%}"
          f"{sum(r.get('score', 0) for r in allr) / max(1, len(allr)):11.1f}")
