"""Instruction + perceived scene -> ordered jobs (part -> seat, optionally on another part or in a pose).

The one place the plan is made. Perception hands over the parts and seats it found plus the evidence a planner may
use (part masks and calibrated cameras of the current and goal views); the planner returns
(goals, unresolved) with goals = [{"part", "seat", "on", "pose"}, ...] naming ids from `parts` and `seats`.
With an LLM under /weights/llm (llm_planner.py) the LLM writes the plan as constrained JSON; otherwise, or if
it fails or plans nothing, the rule grounding does.
"""
from __future__ import annotations

from time import perf_counter

import numpy as np

from .see.official_grounding import disappeared, fits, goal_evidence, ground

LLM = None


def load(weights_root):
    global LLM
    from . import llm_planner
    LLM = llm_planner.load(weights_root)


def _hints(parts, seats, current_masks, goal_masks, current_cameras, goal_cameras):
    """Goal-picture evidence as text: parts that leave their place and the seat that looks filled by them."""
    out = {}
    for p in parts:
        shifts = [disappeared(p, current_cameras[i], current_masks[i], goal_masks[i])
                  for i in (1, 2) if p["refs"][i] >= 0 or p.get("method") == "source_ring_change"]
        shifts = [x for x in shifts if x is not None]
        if not shifts or np.mean(shifts) < .4:
            continue
        scored = [(goal_evidence(p, s, goal_masks, goal_cameras), s["id"]) for s in seats.values()
                  if s["kind"] != "tray" and fits(p, s)]
        best = max(scored, default=(0., None))
        out[p["id"]] = "; goal pictures: it has moved" + (f", likely to {best[1]}" if best[0] > .5 else "")
    return out


def _supports_first(plan):
    for goal in list(plan):
        if not goal["seat"] or not goal["on"]:
            continue
        support = next((g for g in plan if g["part"] == goal["on"]), None)
        if support is None:
            plan.insert(plan.index(goal), dict(part=goal["on"], seat=goal["seat"], on=None, pose=None, clause="llm"))
        elif plan.index(support) > plan.index(goal):
            plan.remove(support)
            plan.insert(plan.index(goal), support)
    return plan


def plan(instruction, parts, seats, current_masks, goal_masks, current_cameras, goal_cameras):
    rule = ground(instruction, parts, seats, current_masks, goal_masks, current_cameras, goal_cameras)
    if LLM is None or not parts:
        return rule
    t0 = perf_counter()
    try:
        hints = _hints(parts, seats, current_masks, goal_masks, current_cameras, goal_cameras)
        jobs = _supports_first(LLM.plan(instruction, parts, seats, fits, hints))
    except Exception as exc:  # any model failure falls back to the rules
        print(f"[rc] planner: LLM failed ({type(exc).__name__}: {exc}); using rules", flush=True)
        return rule
    show = lambda js: [(j["part"], j["seat"] or f"on {j['on']}", j["pose"] or "") for j in js]
    print(f"[rc] planner: LLM {show(jobs)} in {perf_counter() - t0:.2f} s; rules {show(rule[0])}", flush=True)
    if not jobs:
        return rule
    return jobs, []
