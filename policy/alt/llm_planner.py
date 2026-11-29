"""Offline LLM planner: instruction + perceived scene -> ordered jobs as JSON.

The model (an instruct LLM under /weights/llm) reads a text description of the parts and seats that perception
found and writes a JSON list of jobs. Decoding is constrained token by token to a grammar built from the scene:
every job is one of the placements the scene allows (a part into a seat it fits, a bolt standing in the tray, a
bolt through a washer, a washer onto a standing bolt), no part twice, so the output always parses and only names
real ids. Metric poses stay with perception and the controller; the LLM only chooses which part goes where, in
which order.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from time import perf_counter

import numpy as np

SYSTEM = """You plan pick-and-place jobs for a robot arm working on a fixture with vertical holes, hex pockets and a tray.
You get the instruction and the parts and seats the cameras found. Answer with a JSON list of jobs in execution order.
Each job is {"part": id, "seat": id or null, "on": id or null, "pose": null or "standing"}.
Rules:
- One job per part the instruction asks to move. Never move a part the instruction does not ask for.
- Follow the order the instruction gives (first, then, before, after); otherwise keep the order of mention.
- "Matching", "its" or "that fits" hole/pocket means the seat with the same M size as the part. A bolt goes in a hole, a nut in a hex pocket.
- "Smaller/shorter/larger/longer" compare parts of the same kind in the list. "Nearest/farthest" use the distances given.
- Plural or "both/all/each" means every part of that kind.
- A bolt standing on its head in the tray: seat "tray", pose "standing".
- A washer laid over a hole goes into that hole. A bolt through a washer: the washer job first, then the bolt into the same hole with "on" set to the washer.
- A washer put onto a standing bolt: seat null, "on" set to the bolt.
- When the instruction only says to arrange parts as in the goal pictures, use the goal hints."""

EXAMPLE_SCENE = """Parts:
- bolt_0: M16x50 bolt, length 50 mm, lying, 0.62 m from the robot
- bolt_1: M24x70 bolt, length 70 mm, lying, 0.71 m from the robot
- nut_2: M30 nut, lying flat, 0.55 m from the robot
Seats:
- bore_m16: M16 hole
- bore_m24: M24 hole
- hex_m30: M30 hex pocket
- tray: tray"""


def _example(instruction, answer):
    return [{"role": "user", "content": f"{EXAMPLE_SCENE}\nInstruction: {instruction}"},
            {"role": "assistant", "content": answer}]


EXAMPLES = (_example("After seating the nut in its pocket, put the longer bolt in the tray.",
                     '[{"part": "nut_2", "seat": "hex_m30", "on": null, "pose": null}, '
                     '{"part": "bolt_1", "seat": "tray", "on": null, "pose": null}]')
            + _example("Stand both bolts on their heads in the tray.",
                       '[{"part": "bolt_0", "seat": "tray", "on": null, "pose": "standing"}, '
                       '{"part": "bolt_1", "seat": "tray", "on": null, "pose": "standing"}]'))


def _size(p):
    m = re.search(r"_(m\d+(?:x\d+)?)", p["catalogue"])
    return m.group(1).upper() if m else p["catalogue"]


def _pose(p):
    R = np.asarray(p["rot"])
    if p["kind"] == "bolt":
        z = abs(R[2, 0])
        return "standing" if z > .7 else "leaning" if z > .3 else "lying"
    if p["kind"] == "nut":
        return "lying flat" if abs(R[2, 2]) > .8 else "standing on an edge"
    return "lying flat"


def describe(instruction, parts, seats, hints):
    tray = np.asarray(seats["tray"]["centre_base"][:2]) if "tray" in seats else None
    lines = ["Parts:"]
    for p in parts:
        d = p["dimensions"]
        extra = f", length {1000 * d['length']:.0f} mm" if "length" in d else ""
        pos = np.asarray(p["pos"])
        where = f"{np.linalg.norm(pos[:2]):.2f} m from the robot"
        if tray is not None:
            where += f", {np.linalg.norm(pos[:2] - tray):.2f} m from the tray"
        lines.append(f"- {p['id']}: {_size(p)} {p['kind']}{extra}, {_pose(p)}, {where}{hints.get(p['id'], '')}")
    lines.append("Seats:")
    for s in seats.values():
        name = {"hole_vertical": "hole", "hex_pocket": "hex pocket", "tray": "tray"}[s["kind"]]
        lines.append(f"- {s['id']}: " + (f"{s['intended_size'].upper()} {name}" if s["kind"] != "tray" else "tray"))
    lines.append(f"Instruction: {instruction}")
    return "\n".join(lines)


STAND = re.compile(r"\bstand|\bupright|\bon (?:its|their) heads?\b|\bvertical", re.I)


def candidates(parts, seats, fits, instruction=""):
    out = []
    standing = bool(STAND.search(instruction))
    washers = [p for p in parts if p["kind"] == "washer"]
    for p in parts:
        for s in seats.values():
            if not fits(p, s):
                continue
            out.append((p["id"], s["id"], None, None))
            if p["kind"] == "bolt" and s["kind"] == "tray" and standing:
                out.append((p["id"], s["id"], None, "standing"))
            if p["kind"] == "bolt" and s["kind"] == "hole_vertical":
                out += [(p["id"], s["id"], w["id"], None) for w in washers]
        if p["kind"] == "washer":
            out += [(p["id"], None, b["id"], None) for b in parts if b["kind"] == "bolt" and np.asarray(b["rot"])[2, 0] < -.7]
    return out


def job_text(j):
    return json.dumps(dict(part=j[0], seat=j[1], on=j[2], pose=j[3]))


class LLMPlanner:
    def __init__(self, path: Path):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(str(path))
        self.model = AutoModelForCausalLM.from_pretrained(str(path), dtype=torch.bfloat16).to(self.device).eval()
        self.name = path.name

    def _encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def plan(self, instruction, parts, seats, fits, hints):
        cands = candidates(parts, seats, fits, instruction)
        messages = [{"role": "system", "content": SYSTEM}, *EXAMPLES,
                    {"role": "user", "content": describe(instruction, parts, seats, hints)}]
        prompt = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False,
                                              enable_thinking=False) + "["
        # Options are encoded as the text that follows what is already written, ending each job before its
        # closing brace, so the tokens match how the model writes JSON ('},' ' {"' ... '}]').
        body = lambda j: job_text(j)[:-1]
        jobs, used = [], set()
        torch = self.torch
        with torch.inference_mode():
            out = self.model(torch.tensor([self._encode(prompt)], device=self.device), use_cache=True)
            past, logits = out.past_key_values, out.logits[0, -1]
            pending = []

            def choose(options):
                """Greedy choice among token sequences; forced tokens are fed in one batch."""
                nonlocal past, logits, pending
                live, depth = list(range(len(options))), 0
                while True:
                    done = [i for i in live if len(options[i]) == depth]
                    if done:
                        return done[0]
                    nxt = {options[i][depth] for i in live}
                    if len(nxt) > 1:
                        if pending:
                            o = self.model(torch.tensor([pending], device=self.device), past_key_values=past, use_cache=True)
                            past, logits, pending = o.past_key_values, o.logits[0, -1], []
                        allowed = torch.tensor(sorted(nxt), device=logits.device)
                        t = int(allowed[logits[allowed].argmax()])
                    else:
                        t = nxt.pop()
                    pending.append(t)
                    live = [i for i in live if options[i][depth] == t]
                    depth += 1

            while True:
                open_ = [j for j in cands if j[0] not in used]
                lead, close = ("}, ", "}]") if jobs else ("", "]")
                options = [self._encode(lead + body(j)) for j in open_] + [self._encode(close)]
                k = choose(options)
                if k == len(open_):
                    break
                jobs.append(open_[k])
                used.add(open_[k][0])
        return [dict(part=a, seat=b, on=c, pose=d, clause="llm") for a, b, c, d in jobs]


def load(weights_root: Path):
    root = Path(weights_root) / "llm"
    if os.environ.get("RC_PLANNER", "llm") != "llm" or not root.is_dir():
        return None
    models = sorted(p for p in root.iterdir() if (p / "config.json").is_file())
    if not models:
        return None
    t0 = perf_counter()
    planner = LLMPlanner(models[0])
    print(f"[rc] loaded: LLM planner {models[0].name} on {planner.device} in {perf_counter() - t0:.1f} s", flush=True)
    return planner
