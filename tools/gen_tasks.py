"""Write a practice task for every goal the organisers' task format can express, to test the controller and the
perception on all of them, not on two public tasks and a few guesses.

    D:\\Hackathon\\rcsim\\rc_engine_env\\Scripts\\python.exe -X utf8 rcmj\\gen_tasks.py [--out D:/Hackathon/rcsim/mj/packs]

Writes two folders of task files (visibility "public", so one folder may hold many):
  matrix_single   every legal single goal: part x seat (also seats that are not the part's own size) x start pose,
                  each once plain and, where a look-alike exists, once with a decoy of another size
  matrix_double   two-goal tasks: pairs of the above on different parts, half of them in a required order
A task that the engine's own validator rejects is not written (the reason is printed). The sentences follow the
public pools' style (parts named by kind and size, seats by kind and size) so that the perception stage is tested
on wording it could meet; they are our wording, not the organisers'.
"""
import argparse
import itertools
import json
import os
import random
import sys

ENGINE = "D:/Hackathon/20261128RealityCheck/organiser_pack/contestant_pack_1128b/reality-check-practice/engine"
sys.path.insert(0, ENGINE)
from rc_engine.tasks.tabletop import TableTask  # noqa: E402

BOLTS = {"bolt_m16x50": 16, "bolt_m24x70": 24, "bolt_m30x100": 30}
NUTS = {"nut_m24": 24, "nut_m30": 30, "nut_m36": 36}
BORES = {"bore_m16": "smallest hole", "bore_m24": "middle hole", "bore_m30": "largest hole"}
POCKETS = {"hex_m24": "smallest hex pocket", "hex_m30": "middle hex pocket", "hex_m36": "largest hex pocket"}
BOLT_IN = [("bolt_m16x50", "bore_m16"), ("bolt_m24x70", "bore_m24"), ("bolt_m24x70", "bore_m30"), ("bolt_m30x100", "bore_m30")]
NUT_IN = [("nut_m24", "hex_m24"), ("nut_m24", "hex_m30"), ("nut_m24", "hex_m36"), ("nut_m30", "hex_m30"), ("nut_m30", "hex_m36"),
          ("nut_m36", "hex_m36")]
SLOTS = [(0.70, -0.15), (0.72, -0.36), (0.87, -0.08), (0.88, -0.30)]
SIZE_WORD = {0: "smaller", 1: "larger"}


def spawn(slot, pose):
    return {"xy": list(SLOTS[slot]), "jitter": [0.015, 0.015], "yaw_deg": 0, "yaw_jitter_deg": 180 if pose == "lying" else 30, "pose": pose}


def kind_of(part):
    return part.split("_")[0]


def name_for(part, others):
    """How a sentence names a part among the other parts of its kind: by kind alone, or by size."""
    same = sorted({p for p in others if kind_of(p) == kind_of(part)} | {part}, key=lambda p: int("".join(c for c in p.split("_")[1][1:3] if c.isdigit())))
    if len(same) == 1:
        return kind_of(part)
    if len(same) == 2:
        return f"{SIZE_WORD[same.index(part)]} {kind_of(part)}"
    return f"{['smallest', 'middle', 'largest'][same.index(part)]} {kind_of(part)}"


def atom(goal_kind, part, seat="", pose="", support=""):
    return {"kind": goal_kind, "part": part, "seat": seat, "start": pose, "support": support}


def atoms():
    out = []
    for b in BOLTS:
        for start in ("lying", "leaning", "standing"):
            out.append(atom("tray", b, "tray", start))
            out.append(atom("stand", b, "tray", start))
    for n in NUTS:
        for start in ("lying", "on_edge"):
            out.append(atom("tray", n, "tray", start))
    out.append(atom("tray", "washer_m33", "tray", "lying"))
    for b, bore in BOLT_IN:
        for start in ("lying", "leaning", "standing"):
            out.append(atom("hole", b, bore, start))
    for n, pocket in NUT_IN:
        for start in ("lying", "on_edge"):
            out.append(atom("pocket", n, pocket, start))
    for bore in BORES:
        out.append(atom("ring", "washer_m33", bore, "lying"))
    for b, bore in (("bolt_m30x100", "bore_m30"), ("bolt_m24x70", "bore_m24"), ("bolt_m24x70", "bore_m30")):
        for start in ("lying", "leaning", "standing"):
            out.append(atom("through", b, bore, start))
    for b in ("bolt_m30x100", "bolt_m24x70"):
        out.append(atom("on_bolt", "washer_m33", "", "lying", support=b))
    return out


def decoy_for(part):
    """A look-alike of another size, or None."""
    pool = BOLTS if kind_of(part) == "bolt" else NUTS if kind_of(part) == "nut" else {}
    others = [p for p in pool if p != part]
    return others[0] if others else None


def build(task_id, items, ordered=False, decoy=False, rng=None):
    """One task from one or two atoms. Returns the task dict."""
    parts, goals, decoys, said = [], [], [], []
    names = {}
    slot = 0
    all_parts = [a["part"] for a in items] + [a["support"] for a in items if a["support"]]
    extra = decoy_for(items[0]["part"]) if decoy else None
    if extra in all_parts:
        extra = None
    crowd = all_parts + ([extra] if extra else [])
    for i, a in enumerate(items):
        pid = f"p{i}"
        names[a["part"]] = pid
        parts.append({"id": pid, "part": a["part"], "spawn": spawn(slot, a["start"])})
        slot += 1
        word = name_for(a["part"], crowd)
        if a["kind"] == "tray":
            goals.append({"part": pid, "seat": "tray"})
            said.append(f"put the {word} in the tray")
        elif a["kind"] == "stand":
            goals.append({"part": pid, "seat": "tray", "pose": "standing"})
            said.append(f"stand the {word} on its head in the tray")
        elif a["kind"] == "hole":
            goals.append({"part": pid, "seat": a["seat"]})
            said.append(f"insert the {word} into the {BORES[a['seat']]}")
        elif a["kind"] == "pocket":
            goals.append({"part": pid, "seat": a["seat"]})
            said.append(f"seat the {word} in the {POCKETS[a['seat']]}")
        elif a["kind"] == "ring":
            goals.append({"part": pid, "seat": a["seat"]})
            said.append(f"lay the washer flat over the {BORES[a['seat']]}")
        elif a["kind"] == "through":
            ring = f"r{i}"
            parts.append({"id": ring, "part": "washer_m33", "spawn": spawn(slot, "lying")})
            slot += 1
            goals.append({"part": ring, "seat": a["seat"]})
            goals.append({"part": pid, "seat": a["seat"], "on": ring})
            said.append(f"place the washer over the {BORES[a['seat']]}, then insert the {word} through the washer into that hole")
        elif a["kind"] == "on_bolt":
            post = f"s{i}"
            parts.append({"id": post, "part": a["support"], "spawn": spawn(slot, "standing")})
            slot += 1
            goals.append({"part": pid, "on": post})
            said.append("slip the washer over the standing bolt so that it rests on the bolt's head")
    if extra:
        parts.append({"id": "decoy", "part": extra, "spawn": spawn(slot, "lying")})
        seats = list(BORES) if kind_of(extra) == "bolt" else list(POCKETS)
        decoys.append({"part": "decoy", "not_in": seats})
    joiner = ", then " if ordered else " and "
    text = joiner.join(said)
    task = {"task_id": task_id, "kind": "tabletop", "visibility": "public", "instructions": [text[0].upper() + text[1:] + "."],
            "parts": parts, "goals": goals, "ordered": bool(ordered or any(a["kind"] == "through" for a in items))}
    if decoys:
        task["decoys"] = decoys
    return task


def write(folder, task):
    try:
        TableTask.from_json(task, default_visibility="public")
    except ValueError as exc:
        return str(exc)
    json.dump(task, open(os.path.join(folder, task["task_id"] + ".json"), "w"), indent=1)
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="D:/Hackathon/rcsim/mj/packs")
    ap.add_argument("--doubles", type=int, default=40)
    args = ap.parse_args()
    rng = random.Random(1)
    single, double = os.path.join(args.out, "matrix_single"), os.path.join(args.out, "matrix_double")
    for folder in (single, double):
        os.makedirs(folder, exist_ok=True)
        for old in os.listdir(folder):
            os.remove(os.path.join(folder, old))
    everything = atoms()
    made = rejected = 0
    for i, a in enumerate(everything):
        short = f"{a['kind']}_{a['part'].split('_')[1]}_{(a['seat'] or a['support']).replace('bore_', 'b').replace('hex_', 'h').replace('bolt_', '')}_{a['start']}"
        short = "".join(ch if ch.isalnum() else "_" for ch in short).lower()
        for with_decoy in (False, True):
            if with_decoy and (not decoy_for(a["part"]) or a["kind"] in ("through", "on_bolt")):
                continue
            task = build(f"s{i:02d}{'d' if with_decoy else ''}_{short}"[:32], [a], decoy=with_decoy)
            why = write(single, task)
            made += not why
            rejected += bool(why)
            if why:
                print(f"  not written: {task['task_id']}: {why}")
    pairs = [(a, b) for a, b in itertools.combinations(everything, 2)
             if a["part"] != b["part"] and a["part"] != b["support"] and b["part"] != a["support"]
             and not (a["seat"] == b["seat"] and a["seat"] != "tray") and not (a["support"] and b["support"])
             and len({a["part"], b["part"], a["support"], b["support"]} - {""}) + (a["kind"] == "through") + (b["kind"] == "through") <= 4
             and not (a["kind"] == "through" and b["part"] == "washer_m33") and not (b["kind"] == "through" and a["part"] == "washer_m33")]
    rng.shuffle(pairs)
    count = 0
    for a, b in pairs:
        if count >= args.doubles:
            break
        items = [a, b] if rng.random() < 0.5 else [b, a]
        task = build(f"d{count:02d}_{items[0]['kind']}_{items[1]['kind']}", items, ordered=rng.random() < 0.5)
        if not write(double, task):
            count += 1
    print(f"matrix_single: {made} tasks ({rejected} rejected by the engine's validator); matrix_double: {count} tasks")


if __name__ == "__main__":
    main()
