"""Write HARD practice task folders under D:/Hackathon/rcsim/mj/packs/hard_<name>/ (our guesses at what the hidden tasks
may hold, pushed to what the organisers' task format allows). Every task is validated by the engine (TableTask.from_json)
and reset for a few seeds before it is kept. Our wording and layouts, not the organisers'.

    D:\\Hackathon\\rcsim\\rc_engine_env\\Scripts\\python.exe -X utf8 rcmj\\matrix\\gen_hard.py
"""
import copy
import itertools
import json
import math
import os
import random
import sys

ENGINE = "D:/Hackathon/20261128RealityCheck/organiser_pack/contestant_pack_1128/reality-check-practice/engine"
sys.path.insert(0, ENGINE)
from rc_engine.tasks import tabletop as tt  # noqa: E402
from rc_engine.tasks.tabletop import TableTask  # noqa: E402

OUT = "D:/Hackathon/rcsim/mj/packs"
SHIFT = tt.LAYOUT_SHIFT                       # task files carry reference coordinates: world = file + SHIFT
FIX_C = (0.594, 0.009)                        # nominal fixture centre (world)
# Zones in world coordinates, around the nominal fixture footprint x [0.479, 0.709], y [-0.116, 0.134]
ZONES = {"S": ((0.40, 0.95), (-0.52, -0.12)),     # the robot's right of the fixture (where the public tasks spawn)
         "N": ((0.40, 0.95), (0.14, 0.27)),       # behind the tray side
         "E": ((0.71, 0.97), (-0.40, 0.25)),      # beyond the fixture, far from the robot
         "W": ((0.34, 0.48), (-0.40, 0.25)),      # between the robot and the fixture
         "any": ((0.34, 0.97), (-0.52, 0.27))}
BOLT_SIZE = {"bolt_m16x50": 0, "bolt_m24x70": 1, "bolt_m30x100": 2}


def kind(part):
    return part.split("_")[0]


def entry_for(task_id, parts, goals, text, decoys=(), ordered=False, swap=False, clutter=(), layout=None, jitter=0.02, extra=None):
    """parts: [(id, kit part, pose or {pose: w}, zone)]; layout: {id: world xy}."""
    out_parts = []
    for pid, part, pose, zone in parts:
        x, y = layout[pid]
        lying_bolt = kind(part) == "bolt" and pose == "lying"
        out_parts.append({"id": pid, "part": part, "spawn": {"xy": [round(x - SHIFT[0], 4), round(y - SHIFT[1], 4)], "jitter": [jitter, jitter],
                                                            "yaw_deg": 0, "yaw_jitter_deg": 180 if (lying_bolt or kind(part) != "bolt") else 60,
                                                            "pose": pose}})
    e = {"task_id": task_id, "kind": "tabletop", "visibility": "public"}
    if isinstance(text, list):
        e["instructions"] = text
    else:
        e["instruction"] = text
    e.update({"parts": out_parts, "goals": goals, "ordered": bool(ordered)})
    if decoys:
        e["decoys"] = list(decoys)
    if swap:
        e["spawn_swap"] = True
    if clutter:
        e["clutter"] = [{"part": c} for c in clutter]
    if extra:
        e.update(extra)
    return e


def valid(e):
    try:
        TableTask.from_json(e, default_visibility="public")
        return ""
    except ValueError as exc:
        return str(exc)


def tight_layout(task_id, parts, goals, text, rng, jitter=0.02, tries=3000, **kw):
    """Sample spawn points in each part's zone; keep the valid layout whose parts sit closest to the fixture and each other."""
    best, best_cost, last_err = None, 1e9, ""
    for _ in range(tries):
        lay = {}
        for pid, part, pose, zone in parts:
            (x0, x1), (y0, y1) = ZONES[zone]
            lay[pid] = (rng.uniform(x0, x1), rng.uniform(y0, y1))
        e = entry_for(task_id, parts, goals, text, layout=lay, jitter=jitter, **kw)
        cost = sum(math.hypot(x - FIX_C[0], y - FIX_C[1]) for x, y in lay.values())
        if cost >= best_cost:
            continue
        err = valid(e)
        if err:
            last_err = err
            continue
        best, best_cost = e, cost
    if best is None:
        raise ValueError(f"{task_id}: no valid layout ({last_err})")
    return best


def reset_ok(e, seeds=(300, 301, 302)):
    task = TableTask.from_json(e, default_visibility="public")
    env = tt.TabletopEnv(task)
    env.render = False
    try:
        for s in seeds:
            env.reset(s)
        return ""
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"
    finally:
        env.close()


class Pack:
    def __init__(self, name, what):
        self.name, self.what, self.tasks, self.rejected = name, what, [], []
        self.dir = os.path.join(OUT, f"hard_{name}")

    def add(self, e):
        why = valid(e) or reset_ok(e)
        if why:
            self.rejected.append((e["task_id"], why))
            print(f"  [{self.name}] rejected {e['task_id']}: {why}")
            return
        self.tasks.append(e)

    def write(self):
        os.makedirs(self.dir, exist_ok=True)
        for old in os.listdir(self.dir):
            if old.endswith(".json"):
                os.remove(os.path.join(self.dir, old))
        for e in self.tasks:
            json.dump(e, open(os.path.join(self.dir, e["task_id"] + ".json"), "w"), indent=1)
        print(f"hard_{self.name}: {len(self.tasks)} tasks ({len(self.rejected)} rejected)")


ALL_BORES = ["bore_m16", "bore_m24", "bore_m30"]
ALL_POCKETS = ["hex_m24", "hex_m30", "hex_m36"]
NUT_CLUTTER = ["nut_m12", "nut_m16", "nut_m20"]
WASHER_CLUTTER = ["washer_m12", "washer_m16", "washer_m20"]


def dec(pid, seats):
    return {"part": pid, "not_in": seats}


# ----------------------------------------------------------------------------------------------------- crowd
def crowd(rng):
    p = Pack("crowd", "4 parts, look-alikes of every other size as decoys, 4-part clutter pool (public profile draws 0-2), "
                      "tightest spawns the validator allows next to the fixture, yaw any, jitter 2 cm")
    T = []
    T.append(("c01_mid_bolt_hole_3bolts_nut",
              [("a", "bolt_m16x50", "lying", "S"), ("b", "bolt_m24x70", "lying", "S"), ("c", "bolt_m30x100", "lying", "S"), ("n", "nut_m30", "lying", "S")],
              [{"part": "b", "seat": "bore_m24"}, {"part": "n", "seat": "hex_m30"}],
              "Insert the middle bolt into the hole that matches its size, then seat the nut in the hex pocket that matches its size.",
              [dec("a", ALL_BORES), dec("c", ALL_BORES)], WASHER_CLUTTER + ["washer_m33"][:0]))
    T.append(("c02_big_nut_3nuts_bolt",
              [("a", "nut_m24", "lying", "S"), ("b", "nut_m30", "lying", "S"), ("c", "nut_m36", "lying", "S"), ("k", "bolt_m16x50", "lying", "S")],
              [{"part": "c", "seat": "hex_m36"}],
              "Seat the largest nut in the hex pocket that matches its size.",
              [dec("a", ALL_POCKETS), dec("b", ALL_POCKETS), dec("k", ALL_BORES)], WASHER_CLUTTER))
    T.append(("c03_mid_nut_and_ring",
              [("a", "nut_m24", "lying", "S"), ("b", "nut_m30", "on_edge", "S"), ("c", "nut_m36", "lying", "S"), ("w", "washer_m33", "lying", "S")],
              [{"part": "b", "seat": "hex_m30"}, {"part": "w", "seat": "bore_m30"}],
              "Seat the middle nut in its matching hex pocket and lay the washer flat over the largest hole.",
              [dec("a", ALL_POCKETS), dec("c", ALL_POCKETS)], []))
    T.append(("c04_through_mismatch_3bolts",
              [("a", "bolt_m16x50", "lying", "S"), ("b", "bolt_m24x70", "lying", "S"), ("c", "bolt_m30x100", "lying", "S"), ("w", "washer_m33", "lying", "S")],
              [{"part": "w", "seat": "bore_m30"}, {"part": "b", "seat": "bore_m30", "on": "w"}],
              "Place the washer over the largest hole, then insert the middle bolt through the washer into that hole.",
              [dec("a", ALL_BORES), dec("c", ALL_BORES)], NUT_CLUTTER, True))
    T.append(("c05_two_bolts_tray_one_decoy",
              [("a", "bolt_m16x50", "lying", "S"), ("b", "bolt_m24x70", "lying", "S"), ("c", "bolt_m30x100", "lying", "S"), ("n", "nut_m36", "lying", "S")],
              [{"part": "a", "seat": "tray"}, {"part": "c", "seat": "tray"}],
              "Put the smallest bolt and the largest bolt in the tray.",
              [dec("b", ["tray"] + ALL_BORES), dec("n", ["tray"] + ALL_POCKETS)], WASHER_CLUTTER))
    T.append(("c06_cross_bolt_nut_decoys",
              [("a", "bolt_m16x50", "lying", "S"), ("c", "bolt_m30x100", "lying", "S"), ("m", "nut_m24", "lying", "S"), ("n", "nut_m36", "lying", "S")],
              [{"part": "c", "seat": "bore_m30"}, {"part": "m", "seat": "hex_m24"}],
              "Insert the larger bolt into its matching hole and seat the smaller nut in its matching hex pocket.",
              [dec("a", ALL_BORES), dec("n", ALL_POCKETS)], WASHER_CLUTTER))
    T.append(("c07_stand_small_bolt_crowd",
              [("a", "bolt_m16x50", "lying", "S"), ("b", "bolt_m24x70", "standing", "S"), ("c", "bolt_m30x100", "leaning", "S"), ("n", "nut_m30", "on_edge", "S")],
              [{"part": "a", "seat": "tray", "pose": "standing"}],
              "Stand the smallest bolt on its head in the tray.",
              [dec("b", ["tray"] + ALL_BORES), dec("c", ["tray"] + ALL_BORES)], WASHER_CLUTTER))
    T.append(("c08_washer_on_bolt_two_standing",
              [("s", "bolt_m30x100", "standing", "S"), ("t", "bolt_m24x70", "standing", "S"), ("w", "washer_m33", "lying", "S"), ("n", "nut_m24", "lying", "S")],
              [{"part": "w", "on": "s"}],
              "Slip the washer over the larger standing bolt so that it rests on the bolt's head.",
              [dec("n", ALL_POCKETS)], NUT_CLUTTER[:0] + ["washer_m12", "washer_m16"]))
    T.append(("c09_north_side_bolt_nut",
              [("a", "bolt_m24x70", "lying", "N"), ("b", "bolt_m16x50", "lying", "N"), ("n", "nut_m24", "lying", "E"), ("m", "nut_m30", "lying", "E")],
              [{"part": "a", "seat": "bore_m24"}, {"part": "n", "seat": "hex_m24"}],
              "Insert the larger bolt into its matching hole, then seat the smaller nut in its matching hex pocket.",
              [dec("b", ALL_BORES), dec("m", ALL_POCKETS)], WASHER_CLUTTER))
    T.append(("c10_near_robot_parts",
              [("a", "bolt_m30x100", "lying", "W"), ("b", "bolt_m24x70", "lying", "W"), ("n", "nut_m36", "lying", "W"), ("m", "nut_m30", "lying", "S")],
              [{"part": "a", "seat": "bore_m30"}, {"part": "n", "seat": "hex_m36"}],
              "Insert the larger bolt into the hole that matches its size and seat the larger nut in the hex pocket that matches its size.",
              [dec("b", ALL_BORES), dec("m", ALL_POCKETS)], WASHER_CLUTTER))
    T.append(("c11_far_side_parts",
              [("a", "bolt_m16x50", "lying", "E"), ("b", "bolt_m30x100", "lying", "E"), ("w", "washer_m33", "lying", "E"), ("n", "nut_m30", "lying", "E")],
              [{"part": "a", "seat": "bore_m16"}, {"part": "w", "seat": "bore_m24"}],
              "Insert the smaller bolt into its matching hole and lay the washer flat over the middle hole.",
              [dec("b", ALL_BORES), dec("n", ALL_POCKETS)], NUT_CLUTTER[:0] + ["washer_m12", "washer_m16", "washer_m20"]))
    T.append(("c12_everything_any_zone",
              [("a", "bolt_m24x70", {"lying": 1, "standing": 1, "leaning": 1}, "any"), ("b", "bolt_m30x100", {"lying": 1, "standing": 1}, "any"),
               ("n", "nut_m30", {"lying": 1, "on_edge": 1}, "any"), ("m", "nut_m36", {"lying": 1, "on_edge": 1}, "any")],
              [{"part": "a", "seat": "bore_m30"}, {"part": "n", "seat": "hex_m36"}],
              "Insert the smaller bolt into the largest hole, then seat the smaller nut in the largest hex pocket.",
              [dec("b", ALL_BORES), dec("m", ALL_POCKETS)], WASHER_CLUTTER, True))
    for item in T:
        tid, parts, goals, text, decoys, clutter = item[:6]
        ordered = item[6] if len(item) > 6 else False
        try:
            p.add(tight_layout(tid, parts, goals, text, rng, jitter=0.02, decoys=decoys, ordered=ordered, clutter=clutter))
        except ValueError as exc:
            p.rejected.append((tid, str(exc)))
            print("  ", exc)
    return p


# ----------------------------------------------------------------------------------------------------- poses
def poses(rng):
    p = Pack("poses", "every start pose of the goal part AND of its look-alike decoys (lying, leaning, standing; nut lying, on edge), "
                      "two leaning bolts at once, standing decoys next to standing goal bolts")
    bolt_goal = {"tray": ("tray", "Put the {w} in the tray."), "stand": ("tray", "Stand the {w} on its head in the tray."),
                 "hole": (None, "Insert the {w} into the hole that matches its size.")}
    pairs = [("bolt_m16x50", "bolt_m24x70"), ("bolt_m24x70", "bolt_m30x100"), ("bolt_m30x100", "bolt_m16x50")]
    n = 0
    for (gp, dp), goal_kind in itertools.product(pairs, ("hole", "stand", "tray")):
        for gpose, dpose in (("leaning", "standing"), ("standing", "leaning"), ("lying", "standing"), ("leaning", "leaning")):
            if goal_kind == "tray" and gpose == "lying":
                continue
            word = "smaller bolt" if BOLT_SIZE[gp] < BOLT_SIZE[dp] else "larger bolt"
            seat, text = bolt_goal[goal_kind]
            seat = seat or {"bolt_m16x50": "bore_m16", "bolt_m24x70": "bore_m24", "bolt_m30x100": "bore_m30"}[gp]
            goal = {"part": "g", "seat": seat}
            if goal_kind == "stand":
                goal["pose"] = "standing"
            tid = f"p{n:02d}_{goal_kind}_{gp[5:8]}_{gpose[:4]}_dec_{dp[5:8]}_{dpose[:4]}"
            n += 1
            try:
                p.add(tight_layout(tid, [("g", gp, gpose, "S"), ("d", dp, dpose, "S")], [goal], text.format(w=word), rng,
                                   decoys=[dec("d", ALL_BORES + (["tray"] if seat == "tray" else []))], clutter=NUT_CLUTTER, swap=True))
            except ValueError as exc:
                print("  ", exc)
    for (gn, dn), (gpose, dpose) in itertools.product([("nut_m24", "nut_m30"), ("nut_m30", "nut_m36"), ("nut_m36", "nut_m24")],
                                                      [("on_edge", "on_edge"), ("on_edge", "lying"), ("lying", "on_edge")]):
        word = "smaller nut" if gn < dn else "larger nut"
        seat = "hex_" + gn.split("_")[1]
        tid = f"p{n:02d}_pocket_{gn[4:]}_{gpose[:4]}_dec_{dn[4:]}_{dpose[:4]}"
        n += 1
        try:
            p.add(tight_layout(tid, [("g", gn, gpose, "S"), ("d", dn, dpose, "S")], [{"part": "g", "seat": seat}],
                               f"Seat the {word} in the hex pocket that matches its size.", rng, decoys=[dec("d", ALL_POCKETS)],
                               clutter=WASHER_CLUTTER, swap=True))
        except ValueError as exc:
            print("  ", exc)
    # nut on edge to the tray, and a washer to the tray next to two on-edge nuts
    for gn in ("nut_m24", "nut_m30", "nut_m36"):
        tid = f"p{n:02d}_tray_{gn[4:]}_edge"
        n += 1
        p.add(tight_layout(tid, [("g", gn, "on_edge", "S")], [{"part": "g", "seat": "tray"}], "Put the nut in the tray.", rng,
                           clutter=WASHER_CLUTTER))
    return p


# ----------------------------------------------------------------------------------------------------- mismatched and small parts
def mismatch(rng):
    p = Pack("mismatch", "every legal seat that is not the part's own size, the seat named by size or position (never 'matching'), "
                         "with the part that matches that seat present as a decoy; goals on the small M12-M20 nuts and washers")
    rows = [  # id, goal part, seat, decoy (the seat's own part), sentence
        ("m01", "bolt_m24x70", "bore_m30", "bolt_m30x100", "Insert the smaller bolt into the largest hole."),
        ("m02", "bolt_m24x70", "bore_m30", "bolt_m30x100", "Put the shorter bolt into the widest hole."),
        ("m03", "bolt_m24x70", "bore_m30", "bolt_m16x50", "Insert the larger bolt into the hole nearest the robot."),
        ("m04", "nut_m24", "hex_m30", "nut_m30", "Seat the smaller nut in the larger nut's pocket."),
        ("m05", "nut_m24", "hex_m30", "nut_m36", "Seat the smaller nut in the middle hex pocket."),
        ("m06", "nut_m24", "hex_m36", "nut_m36", "Seat the smaller nut in the largest hex pocket."),
        ("m07", "nut_m24", "hex_m36", "nut_m30", "Put the M24 nut in the biggest hex pocket."),
        ("m08", "nut_m30", "hex_m36", "nut_m36", "Seat the smaller nut in the largest hex pocket."),
        ("m09", "nut_m30", "hex_m36", "nut_m24", "Seat the larger nut in the hex pocket in the middle of the row."),
        ("m10", "washer_m33", "bore_m16", "", "Lay the washer flat over the smallest hole."),
        ("m11", "washer_m33", "bore_m24", "", "Lay the washer flat over the middle-sized hole."),
        ("m12", "washer_m33", "bore_m30", "", "Cover the hole nearest the robot with the washer."),
        ("m13", "nut_m30", "hex_m36", "nut_m24", "Place the larger nut in the 60 mm hex pocket."),
        ("m14", "bolt_m24x70", "bore_m30", "bolt_m16x50", "Insert the M24 bolt into the M30 hole."),
    ]
    for tid, part, seat, decoy, text in rows:
        parts = [("g", part, "lying", "S")]
        decoys = []
        if decoy:
            parts.append(("d", decoy, "lying", "S"))
            decoys.append(dec("d", ALL_BORES if kind(decoy) == "bolt" else ALL_POCKETS))
        tid = f"{tid}_{part.split('_')[1]}_in_{seat.split('_')[1]}"
        p.add(tight_layout(tid, parts, [{"part": "g", "seat": seat}], text, rng, decoys=decoys,
                           clutter=WASHER_CLUTTER if kind(part) != "washer" else NUT_CLUTTER, swap=bool(decoy)))
    # small parts as goal parts (kit parts no public task gives a goal)
    n = 20
    for nut in ("nut_m12", "nut_m16", "nut_m20"):
        for pocket, word in zip(ALL_POCKETS, ("smallest", "middle", "largest")):
            p.add(tight_layout(f"m{n}_{nut[4:]}_in_{pocket[4:]}", [("g", nut, "lying", "S"), ("w", "washer_m33", "lying", "S")],
                               [{"part": "g", "seat": pocket}], f"Seat the nut in the {word} hex pocket.", rng,
                               decoys=[dec("w", ["tray"] + ALL_BORES)], clutter=["washer_m12", "washer_m16"]))
            n += 1
    for small in ("nut_m12", "nut_m16", "nut_m20", "washer_m12", "washer_m16", "washer_m20"):
        p.add(tight_layout(f"m{n}_{small.replace('_', '')}_tray", [("g", small, "lying", "S")], [{"part": "g", "seat": "tray"}],
                           f"Put the {kind(small)} in the tray.", rng))
        n += 1
    p.add(tight_layout(f"m{n}_washer20_over_b16", [("g", "washer_m20", "lying", "S")], [{"part": "g", "seat": "bore_m16"}],
                       "Lay the washer flat over the smallest hole.", rng)); n += 1
    p.add(tight_layout(f"m{n}_b16_through_w20", [("w", "washer_m20", "lying", "S"), ("b", "bolt_m16x50", "lying", "S")],
                       [{"part": "w", "seat": "bore_m16"}, {"part": "b", "seat": "bore_m16", "on": "w"}],
                       "Place the washer over the smallest hole, then insert the bolt through the washer into that hole.", rng, ordered=True)); n += 1
    for w in ("washer_m16", "washer_m20"):
        p.add(tight_layout(f"m{n}_{w.replace('_', '')}_on_b16", [("w", w, "lying", "S"), ("s", "bolt_m16x50", "standing", "S")],
                           [{"part": "w", "on": "s"}], "Slip the washer over the standing bolt so that it rests on the bolt's head.", rng)); n += 1
    return p


# ----------------------------------------------------------------------------------------------------- phrasings
def phrasing(rng):
    p = Pack("phrase", "one fixed sentence per task (to test reading in pictures mode): parts by size only, by position only "
                       "(nearer/farther, tray/robot), metric names, 'both', 'before/after', 'first', pools with when-conditions, "
                       "spawn_swap, variants")
    two_bolts = [("s", "bolt_m16x50", "lying", "S"), ("l", "bolt_m24x70", "lying", "S"), ("n", "nut_m30", "lying", "S")]
    g2 = [{"part": "s", "seat": "bore_m16"}, {"part": "n", "seat": "hex_m30"}]
    dl = [dec("l", ALL_BORES)]
    sentences = [
        "Insert the M16 bolt into its hole and seat the M30 nut in its hex pocket.",
        "Insert the shorter bolt into the hole it fits and put the nut into the hex pocket it fits.",
        "Before seating the nut in its matching hex pocket, insert the smaller bolt into its matching hole.",
        "After inserting the smaller bolt into its matching hole, seat the nut in its matching hex pocket.",
        "First insert the smaller bolt into its matching hole; second, seat the nut in its matching hex pocket.",
        "The smaller bolt goes into its matching hole and the nut goes into its matching hex pocket.",
        "Seat the nut in the hex pocket for its size. Insert the thinner bolt into the hole for its size.",
        "Take the little bolt and stand it head-up in the hole sized for it, then drop the nut flat into the pocket sized for it.",
        "Insert the 16 mm bolt into the 20 mm hole, then seat the nut in the 51 mm hex pocket.",
    ]
    for i, s in enumerate(sentences):
        p.add(tight_layout(f"f{i:02d}_bolt_nut", two_bolts, g2, s, rng, decoys=dl, swap=True, clutter=WASHER_CLUTTER))
    # position phrasings with their when-conditions: a pool whose position entries only fire when true
    pos = [("near_tray", "Insert the bolt nearer the tray into the hole that matches its size.", "nearest:s:tray"),
           ("near_robot", "Insert the bolt closest to the robot into the hole that matches its size.", "nearest:s:robot"),
           ("far_tray", "Insert the bolt farther from the tray into the hole that matches its size.", "nearest:l:tray"),
           ("far_robot", "Insert the bolt farthest from the robot into the hole that matches its size.", "nearest:l:robot")]
    for i, (name, text, cond) in enumerate(pos):
        # the bolt to move is the small one; arrange the layout so that the condition holds on every seed
        zone_s, zone_l = ("N", "S") if "tray" in cond and cond.split(":")[1] == "s" else ("S", "N") if "tray" in cond else \
                         ("W", "E") if cond.split(":")[1] == "s" else ("E", "W")
        parts = [("s", "bolt_m16x50", "lying", zone_s), ("l", "bolt_m24x70", "lying", zone_l)]
        pool = ["Insert the smaller bolt into the hole that matches its size.", {"text": text, "when": [cond]}]
        e = tight_layout(f"f{10 + i}_pos_{name}", parts, [{"part": "s", "seat": "bore_m16"}], pool, rng, decoys=[dec("l", ALL_BORES)])
        # keep only the position phrasing when it is chosen by the engine; check that it fires on the test seeds
        p.add(e)
        e2 = copy.deepcopy(e)        # the same layout with ONLY the position phrasing (always true by construction)
        e2["task_id"] = f"f{10 + i}x_pos_{name}_only"
        e2.pop("instructions")
        e2["instruction"] = text
        p.add(e2)
    # same kind, size only, three parts named by size; nut by position
    three = [("a", "nut_m24", "lying", "S"), ("b", "nut_m30", "lying", "S"), ("c", "nut_m36", "lying", "S")]
    for i, (text, goal) in enumerate([("Seat the medium nut in its matching hex pocket.", "b"), ("Put the biggest nut into the biggest hex pocket.", "c"),
                                      ("Seat the tiniest nut in the hex pocket that fits it best.", "a"),
                                      ("Seat the M36 nut in its pocket.", "c")]):
        seat = {"a": "hex_m24", "b": "hex_m30", "c": "hex_m36"}[goal]
        p.add(tight_layout(f"f2{i}_nuts_by_size", three, [{"part": goal, "seat": seat}], text, rng,
                           decoys=[dec(x, ALL_POCKETS) for x in "abc" if x != goal], clutter=WASHER_CLUTTER))
    # both / plural
    p.add(tight_layout("f30_both_bolts_tray", [("a", "bolt_m16x50", "lying", "S"), ("b", "bolt_m30x100", "lying", "S")],
                       [{"part": "a", "seat": "tray"}, {"part": "b", "seat": "tray"}], "Put both bolts in the tray.", rng, clutter=NUT_CLUTTER))
    p.add(tight_layout("f31_both_nuts_pockets", [("a", "nut_m24", "lying", "S"), ("b", "nut_m36", "lying", "S")],
                       [{"part": "a", "seat": "hex_m24"}, {"part": "b", "seat": "hex_m36"}], "Seat each nut in the hex pocket that matches its size.", rng,
                       clutter=WASHER_CLUTTER))
    p.add(tight_layout("f32_all_three_bolts", [("a", "bolt_m16x50", "lying", "S"), ("b", "bolt_m24x70", "lying", "S"), ("c", "bolt_m30x100", "lying", "S")],
                       [{"part": "a", "seat": "bore_m16"}, {"part": "b", "seat": "bore_m24"}, {"part": "c", "seat": "bore_m30"}],
                       "Insert every bolt into the hole that matches its size.", rng, clutter=NUT_CLUTTER))
    p.add(tight_layout("f33_nut_and_washer_tray", [("a", "nut_m36", "lying", "S"), ("b", "washer_m33", "lying", "S")],
                       [{"part": "a", "seat": "tray"}, {"part": "b", "seat": "tray"}], "Put the nut and the washer in the tray.", rng))
    # variants (seed % count picks one): the format the public bolt_to_tray uses
    v = {"task_id": "f40_variants_three", "kind": "tabletop", "visibility": "public", "ordered": False,
         "instruction": "Put the part in its place.", "variants": []}
    for parts, goals, text in [([("n", "nut_m36", "on_edge", "S")], [{"part": "n", "seat": "hex_m36"}], ["Seat the nut in the hex pocket that matches its size."]),
                               ([("b", "bolt_m24x70", "leaning", "S")], [{"part": "b", "seat": "tray", "pose": "standing"}], ["Stand the bolt on its head in the tray."]),
                               ([("w", "washer_m33", "lying", "S")], [{"part": "w", "seat": "bore_m24"}], ["Lay the washer flat over the middle hole."])]:
        e = tight_layout("tmp", parts, goals, text, rng)
        v["variants"].append({"parts": e["parts"], "goals": e["goals"], "instructions": text})
    v.pop("instruction")
    v["instructions"] = ["Put the part in its place."]
    p.add(v)
    return p


# ----------------------------------------------------------------------------------------------------- every pair of goal kinds
KIND_ATOMS = {   # kind -> list of (parts, goals, phrase) with part ids local to the atom (prefix added later)
    "tray": [([("x", "nut_m36", "lying")], [{"part": "x", "seat": "tray"}], "put the {n} in the tray")],
    "stand": [([("x", "bolt_m30x100", "lying")], [{"part": "x", "seat": "tray", "pose": "standing"}], "stand the {b} on its head in the tray")],
    "hole": [([("x", "bolt_m24x70", "lying")], [{"part": "x", "seat": "bore_m24"}], "insert the {b} into the hole that matches its size")],
    "pocket": [([("x", "nut_m24", "lying")], [{"part": "x", "seat": "hex_m24"}], "seat the {n} in the hex pocket that matches its size")],
    "ring": [([("x", "washer_m33", "lying")], [{"part": "x", "seat": "bore_m30"}], "lay the washer flat over the largest hole")],
    "through": [([("w", "washer_m20", "lying"), ("x", "bolt_m16x50", "lying")], [{"part": "w", "seat": "bore_m16"}, {"part": "x", "seat": "bore_m16", "on": "w"}],
                 "place the {sw} over the smallest hole and insert the {b} through it into that hole")],
    "on_bolt": [([("w", "washer_m33", "lying"), ("s", "bolt_m30x100", "standing")], [{"part": "w", "on": "s"}], "slip the {lw} over the standing {b}")],
}
# second atom of the same or a clashing kind: other parts/seats
KIND_ALT = {
    "tray": ([("x", "washer_m16", "lying")], [{"part": "x", "seat": "tray"}], "put the {sw} in the tray"),
    "stand": ([("x", "bolt_m16x50", "lying")], [{"part": "x", "seat": "tray", "pose": "standing"}], "stand the {b} on its head in the tray"),
    "hole": ([("x", "bolt_m30x100", "lying")], [{"part": "x", "seat": "bore_m30"}], "insert the {b} into the hole that matches its size"),
    "pocket": ([("x", "nut_m30", "on_edge")], [{"part": "x", "seat": "hex_m30"}], "seat the {n} in the hex pocket that matches its size"),
    "ring": ([("x", "washer_m20", "lying")], [{"part": "x", "seat": "bore_m16"}], "lay the {sw} flat over the smallest hole"),
    "through": ([("w", "washer_m33", "lying"), ("x", "bolt_m30x100", "lying")], [{"part": "w", "seat": "bore_m30"}, {"part": "x", "seat": "bore_m30", "on": "w"}],
                "place the {lw} over the largest hole and insert the {b} through it into that hole"),
    "on_bolt": ([("w", "washer_m16", "lying"), ("s", "bolt_m16x50", "standing")], [{"part": "w", "on": "s"}], "slip the {sw} over the standing {b}"),
}


def doubles(rng):
    p = Pack("pairs", "every pair of the seven goal kinds (tray, stand, hole, pocket, ring, through, on_bolt) incl. same-kind pairs, "
                      "both orders, required order on one and free order on the other; stacks next to another goal")
    kinds = list(KIND_ATOMS)
    n = 0
    for a, b in itertools.combinations_with_replacement(kinds, 2):
        A = KIND_ATOMS[a][0]
        B = KIND_ALT[b] if (a == b or _clash(A, KIND_ATOMS[b][0])) else KIND_ATOMS[b][0]
        if _clash(A, B):
            B = KIND_ALT[b] if B is not KIND_ALT[b] else None
        if B is None or _clash(A, B):
            print(f"  no pair for {a}+{b}")
            continue
        for order, ordered, names in (((A, B), True, (a, b)), ((B, A), False, (b, a))):
            parts, goals, phrases = [], [], []
            for j, (aparts, agoals, phrase) in enumerate(order):
                pre = "ab"[j]
                for pid, part, pose in aparts:
                    parts.append((pre + pid, part, pose, "S"))
                for g in agoals:
                    g2 = {k: (pre + v if k in ("part", "on") and v else v) for k, v in g.items()}
                    goals.append(g2)
                phrases.append(phrase)
            if len(parts) > 4:
                continue
            words = _words(parts)
            texts = []
            for j, phrase in enumerate(phrases):
                pre = "ab"[j]
                b_id = next((pid for pid, part, _, _ in parts if pid.startswith(pre) and kind(part) == "bolt"), None)
                texts.append(phrase.format(b=words.get(b_id, "bolt"), sw=words.get(_first(parts, pre, "washer"), "washer"),
                                           lw=words.get(_first(parts, pre, "washer"), "washer"), n=words.get(_first(parts, pre, "nut"), "nut")))
            sentence = (", then " if ordered else " and ").join(texts)
            sentence = sentence[0].upper() + sentence[1:] + "."
            tid = f"q{n:02d}_{names[0]}_{names[1]}_{'ord' if ordered else 'free'}"
            n += 1
            try:
                p.add(tight_layout(tid[:32], parts, goals, sentence, rng, ordered=ordered or any(g.get("on") and g.get("seat") for g in goals)))
            except ValueError as exc:
                print("  ", exc)
    return p


def _first(parts, pre, k):
    return next((pid for pid, part, _, _ in parts if pid.startswith(pre) and kind(part) == k), None)


def _kind_name(atom):
    for k, v in list(KIND_ATOMS.items()):
        if atom is v[0]:
            return k
    for k, v in KIND_ALT.items():
        if atom is v:
            return k + "2"
    return "?"


def _clash(A, B):
    pa = {part for _, part, _ in A[0]}
    pb = {part for _, part, _ in B[0]}
    sa = {g.get("seat") for g in A[1] if g.get("seat") not in (None, "", "tray")}
    sb = {g.get("seat") for g in B[1] if g.get("seat") not in (None, "", "tray")}
    standing = any(pose == "standing" for _, _, pose in A[0]) and any(pose == "standing" for _, _, pose in B[0])
    return bool(pa & pb) or bool(sa & sb) or standing and False


def _words(parts):
    """Name each bolt and washer by size among the parts of its kind."""
    out = {}
    for k, order in (("bolt", ["bolt_m16x50", "bolt_m24x70", "bolt_m30x100"]), ("washer", ["washer_m12", "washer_m16", "washer_m20", "washer_m33"]),
                     ("nut", ["nut_m12", "nut_m16", "nut_m20", "nut_m24", "nut_m30", "nut_m36"])):
        same = sorted([(order.index(part), pid) for pid, part, _, _ in parts if kind(part) == k])
        for i, (_, pid) in enumerate(same):
            out[pid] = k if len(same) == 1 else (["smaller", "larger"][i] + " " + k if len(same) == 2 else ["smallest", "middle", "largest"][i] + " " + k)
    return out


# ----------------------------------------------------------------------------------------------------- eval profile
def evalpack(rng, sources):
    p = Pack("eval", "a harsher variation profile (profiles/eval.json at the validator's bounds: fixture +-6 cm / +-35 deg, cameras +-5 cm / "
                     "+-4 deg, wide light and tints, 0-4 clutter that may touch the parts) on clones of the public tasks and a spread of the "
                     "hard tasks; novel phrasings from the profile")
    pub = os.path.join(ENGINE, "rc_engine/assets/tasks")
    for name in ("bolt_and_nut_to_fixture", "bolt_to_tray"):
        e = json.load(open(os.path.join(pub, name + ".json")))
        e["task_id"] = "e_" + name[:28]
        e.pop("wire_id", None)
        p.add(e)
    for e in sources:
        e = copy.deepcopy(e)
        e["task_id"] = ("e_" + e["task_id"])[:32]
        if not e.get("clutter") and "variants" not in e:
            used = {pp["part"].split("_")[0] for pp in e["parts"]}
            e["clutter"] = [{"part": c} for c in (WASHER_CLUTTER + ["washer_m12"] if "washer" not in used else NUT_CLUTTER + ["nut_m12"])][:4]
            if "nut" in used and "washer" in used:
                e.pop("clutter")
        p.add(e)
    profile = {
        "profile": "eval",
        "light": {"azimuth_deg": 90, "elevation_deg": [35, 85], "intensity": [0.6, 1.4], "kelvin": [3500, 8000], "ambient": [0.7, 1.3]},
        "table_tint": 0.15, "fixture_shade": 0.15, "part_shade": 0.10,
        "camera_jitter": {"pos_m": 0.05, "rot_deg": 4.0},
        "sky_rotation": True,
        "rooms": ["workshop", "office", "industrial_bay", "real_cell"],
        "fixture_pose": {"xy_m": 0.06, "yaw_deg": 35},
        "clutter": {"max": 4, "touching": True},
        "instructions": {
            "e_bolt_and_nut_to_fixture": ["Put the M16 bolt head-up in the 20 mm hole and the M30 nut flat in the 51 mm hex pocket.",
                                          "Fit the thinner bolt into the hole it was made for, then the nut into its hex recess."],
        },
        "notes": "Tester's guess at a harsher profile, at the bounds variation.Profile.from_json allows (fixture xy 0.06, yaw 35, camera pos 0.05); "
                 "camera rot, light and tints have no validator bound and are set about 2.5x the public ranges.",
    }
    return p, profile


def retext(pack_fn, name):
    """Rewrite only the instruction text of an existing pack's tasks (and their e_ copies) from the current wording."""
    fresh = {e["task_id"]: e.get("instruction") for e in pack_fn(random.Random(7)).tasks}
    for folder, prefix in ((f"hard_{name}", ""), ("hard_eval", "e_")):
        for tid, text in fresh.items():
            path = os.path.join(OUT, folder, (prefix + tid)[:32] + ".json")
            if text and os.path.exists(path):
                e = json.load(open(path))
                if e.get("instruction") != text:
                    print(f"  {folder}/{e['task_id']}: {e.get('instruction')!r} -> {text!r}")
                    e["instruction"] = text
                    json.dump(e, open(path, "w"), indent=1)


def main():
    if "--retext-pairs" in sys.argv:
        retext(doubles, "pairs")
        return
    rng = random.Random(7)
    packs = [crowd(rng), poses(rng), mismatch(rng), phrasing(rng), doubles(rng)]
    for pk in packs:
        pk.write()
    # the eval pack: public clones + every third task of each pack
    sources = [e for pk in packs for e in pk.tasks[::4]]
    ev, profile = evalpack(rng, sources)
    ev.write()
    os.makedirs(os.path.join(ev.dir, "profiles"), exist_ok=True)
    json.dump(profile, open(os.path.join(ev.dir, "profiles", "eval.json"), "w"), indent=1)
    # check that the eval profile loads and resets
    from rc_engine.packs import load_packs
    from rc_engine.tasks import builtin_catalog
    cat = builtin_catalog()
    ids = load_packs(ev.dir, cat)
    bad = []
    for tid in ids:
        env = cat.make(tid)
        env.render = False
        try:
            for s in (300, 301):
                env.reset(s, {"profile": "eval"})
        except Exception as exc:  # noqa: BLE001
            bad.append((tid, str(exc)))
        env.close()
    print(f"hard_eval: eval profile loads; {len(ids) - len(bad)} of {len(ids)} reset under it; bad: {bad}")
    index = ["# Hard practice packs (tester's guesses, not the organisers' tasks)", "",
             "Written by rcmj/matrix/gen_hard.py; each task validated by TableTask.from_json and reset on seeds 300-302.", "",
             "| folder | stresses | tasks |", "|---|---|---|"]
    for pk in packs + [ev]:
        index.append(f"| {pk.dir} | {pk.what} | {len(pk.tasks)} |")
    open(os.path.join(OUT, "HARD_INDEX.md"), "w", encoding="utf-8").write("\n".join(index) + "\n")


if __name__ == "__main__":
    main()
