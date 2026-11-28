"""Play one task/seed in process with the organisers' engine, feeding the policy exactly the /act body.

Needs the engine (`reality-check-practice/engine`) and this repo on PYTHONPATH and RC_WEIGHTS_DIR set.
    python3 training/eval_episode.py --pack /path/to/packs/hard_eval --task e_bolt_to_tray --seed 100
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import time
import traceback

_policy = None
LAZY = os.environ.get("RC_EVAL_LAZY", "1") != "0"
IDLE_STOP = os.environ.get("RC_EVAL_IDLE_STOP", "1") != "0"


class _LazyImages(dict):
    """The current views, rendered and encoded only when the policy reads one. Rendering is ~99% of a step's
    cost and the policy looks at pictures only at step 0 and on its wrist re-looks."""

    def __init__(self, env, encode):
        super().__init__()
        self._env, self._encode, self._step = env, encode, env.step_count
        self._names = [c.name for c in env.spec.cameras]

    def _fill(self):
        if self._env.step_count != self._step:
            raise RuntimeError("lazy images read after the simulator stepped")
        if not dict.__len__(self):
            frames = {c.name: self._env._grab(self._env.data, c.name, (c.width, c.height)) for c in self._env.spec.cameras}
            dict.update(self, self._encode(frames, 90))

    def __getitem__(self, k):
        self._fill()
        return dict.__getitem__(self, k)

    def __contains__(self, k):
        return k in self._names

    def __iter__(self):
        return iter(self._names)

    def __len__(self):
        return len(self._names)

    def keys(self):
        return list(self._names)

    def items(self):
        self._fill()
        return dict.items(self)

    def values(self):
        self._fill()
        return dict.values(self)

    def get(self, k, default=None):
        return self[k] if k in self._names else default


class _Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def run(pack: str, task: str, seed: int, max_steps: int = 1200, profile: str = "") -> dict:
    global _policy
    import sys

    from rc_engine.packs import load_packs
    from rc_engine.schema import JointDelta, encode_obs, encode_policy_images, encode_proprio
    from rc_engine.tasks import builtin_catalog

    log = io.StringIO()
    out = {"pack": os.path.basename(pack.rstrip("/")) or "public", "task": task, "seed": seed}
    with contextlib.redirect_stdout(_Tee(sys.stdout, log)):
        try:
            if _policy is None:
                from policy.main import RCPolicy
                _policy = RCPolicy()
                _policy.load()
            catalog = builtin_catalog()
            if pack:
                load_packs(pack, catalog)
            env = catalog.make(task)
            env.render = True
            raw = env.reset(seed, {"profile": profile} if profile else None)
            first = encode_obs(env.spec, env.step_count, raw, 90)
            env.render = not LAZY
            spent, result, idle = 0.0, None, 0
            while env.step_count < max_steps:
                if env.step_count == 0:
                    body = dict(first)
                elif LAZY:
                    body = {**first, "step": env.step_count, "images": _LazyImages(env, encode_policy_images),
                            "proprio": encode_proprio(raw)}
                else:
                    body = encode_obs(env.spec, env.step_count, raw, 90)
                body["episode_id"] = f"{task}-{seed}"
                out.setdefault("instruction", body.get("instruction", ""))
                if env.spec.visibility != "public":
                    body["task_id"] = env.spec.wire_id
                t0 = time.perf_counter()
                action = _policy.act(body)
                spent += time.perf_counter() - t0
                for one in (action["actions"] if action.get("type") == "action_chunk" else [action]):
                    result = env.step(JointDelta(values=one["values"], gripper=one["gripper"]))
                    if result.done or env.step_count >= max_steps:
                        break
                raw = result.obs
                if result.done:
                    break
                idle = idle + 1 if action.get("type") == "action_chunk" else 0
                if IDLE_STOP and idle >= 2:   # routine over and 32 steps held: parts have settled, the score stands
                    out["idle_stop"] = True
                    break
            stop = getattr(env, "protective_stop", None)
            out.update(success=bool(result and result.success), score=float(result.score) if result else 0.0,
                       steps=int(env.step_count), quality=float(getattr(result, "quality", 0.0) or 0.0),
                       quality_limit=getattr(result, "quality_limit", None), act_s=round(spent, 2),
                       protective_stop=stop if stop else None)
        except Exception:
            out.update(success=False, score=0.0, error=traceback.format_exc()[-2000:])
    out["log"] = [l for l in log.getvalue().splitlines() if l.startswith("[rc]")][-40:]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default="")
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=1200)
    ap.add_argument("--profile", default="")
    a = ap.parse_args()
    print(json.dumps(run(a.pack, a.task, a.seed, a.max_steps, a.profile)))


_vision = None


def perceive(pack: str, task: str, seed: int, profile: str = "") -> dict:
    """Step-0 perception only, scored against the simulator: each true part (catalogue, base-frame pose) and each
    perceived part packet. The arm never moves."""
    global _vision
    import numpy as np
    from rc_engine.packs import load_packs
    from rc_engine.schema import encode_obs
    from rc_engine.tasks import builtin_catalog

    out = {"pack": os.path.basename(pack.rstrip("/")) or "public", "task": task, "seed": seed}
    try:
        if _vision is None:
            from policy.main import HERE, weights_dir
            from policy.see.official_perception import OfficialPerception
            _vision = OfficialPerception(HERE / "assets", weights_dir() / "part_masks_v1")
        catalog = builtin_catalog()
        if pack:
            load_packs(pack, catalog)
        env = catalog.make(task)
        env.render = True
        raw = env.reset(seed, {"profile": profile} if profile else None)
        body = dict(encode_obs(env.spec, env.step_count, raw, 90))
        body["episode_id"] = f"{task}-{seed}"
        t0 = time.perf_counter()
        packet = _vision.observe(body)
        out["seconds"] = round(time.perf_counter() - t0, 2)
        m, d = env.model, env.data
        b = m.body("base_link").id
        Rb, tb = d.xmat[b].reshape(3, 3), d.xpos[b]
        truth = []
        for name, tp in env._parts.items():
            i = env.part_body[name]
            pos = Rb.T @ (d.xpos[i] - tb)
            if not (0.1 < pos[0] < 1.3 and abs(pos[1]) < 0.8 and pos[2] > -0.3):
                continue
            truth.append({"name": name, "catalogue": tp.part.part_id, "pos": pos.tolist(),
                          "rot": (Rb.T @ d.xmat[i].reshape(3, 3)).tolist()})
        out["truth"] = truth
        out["parts"] = [{k: p.get(k) for k in ("id", "kind", "catalogue", "T_base_part", "views", "confidence", "uncertain")}
                        for p in packet.get("parts", [])]
        out["goals"] = packet.get("goals")
        out["unresolved"] = packet.get("unresolved")
    except Exception:
        out["error"] = traceback.format_exc()[-2000:]
    return out
