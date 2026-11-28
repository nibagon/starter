# Evaluation scenes

Practice tasks for the Reality Check simulator, written by us in the organisers' task format. They are our own
guesses at what hidden tasks may look like, not the organisers' tasks. Each `.json` file in `packs/` holds one task.

## What is here

```
packs/   the task folders (one task per .json file) and HARD_INDEX.md
tools/   the scripts that wrote and ran them (gen_tasks.py, matrix/gen_hard.py, run_pack.py, run_policy.py, sweep_pictures.py)
```

| Pack | Tasks | What it contains |
|---|---|---|
| `matrix_single` | 111 | Every legal single goal: part x seat (including seats that are not the part's own size) x start pose. Each once plain and, where a look-alike exists, once with a decoy of another size. Written by `gen_tasks.py`. |
| `matrix_double` | 40 | Two-goal tasks built from pairs of the single goals on different parts; half of them in a required order. Written by `gen_tasks.py`. |
| `hard_pairs` | 56 | Every pair of the seven goal kinds, including same-kind pairs, both orders, required order on one and free order on the other; stacks next to another goal. |
| `hard_phrase` | 26 | One fixed sentence per task: parts named by size only, by position only (nearer/farther, tray/robot), metric names, "both", "before/after", "first", sentence pools with when-conditions, spawn swap, variants. |
| `hard_poses` | 45 | Every start pose of the goal part and of its look-alike decoys (lying, leaning, standing; nuts lying or on edge), two leaning bolts at once, standing decoys next to standing goal bolts. |
| `hard_crowd` | 12 | Four parts, look-alikes of every other size as decoys, a four-part clutter pool, the tightest spawns the validator allows next to the fixture, any yaw, 2 cm jitter. |
| `hard_mismatch` | 33 | Every legal seat that is not the part's own size, the seat named by size or position (never "matching"), with the part that does match that seat present as a decoy. |
| `hard_eval` | 47 | Clones of the two public tasks and every 4th task of the other hard packs, played under a harsher variation profile in `hard_eval/profiles/eval.json` (fixture +-6 cm / +-35 deg, cameras +-5 cm / +-4 deg, wide light and tints, 0-4 clutter that may touch the parts). Not a task file: the profile. |
| `round22_a` | 4 | Hand-written: M24 bolt to its bore with a decoy bolt, M36 nut to its pocket, two bolts in a required order, washer in tray plus nut in pocket. |
| `round22_b` | 4 | Hand-written: bolt through a washer into the M16 bore, bolt standing on its head in the tray, two nuts in their pockets, washer flat over the M30 bore. |
| `hand_a` | 4 | Hand-written: largest bolt to its hole, smallest nut to its pocket, washer over a standing bolt, washer then bolt through it into the largest hole. |
| `hand_mismatch` | 4 | Hand-written mismatches: smaller nut in the larger pocket, medium bolt in the largest hole, M24 nut in the largest pocket, washer over the smallest bore. |

Total: 386 tasks. The `matrix_*` and `hard_*` tasks have `"visibility": "public"`; the four hand-written packs use
`"visibility": "hidden"` with a `wire_id`. `HARD_INDEX.md` is the index `gen_hard.py` writes; it also mentions
`hard_evalcam`, `hard_evallight`, `hard_evalfix`, `hard_evalclutter` and a runner `hard_run.py`, which are not in
this branch.

## The seven goal kinds

The task format can express these goals (the names are the ones `gen_tasks.py` and `gen_hard.py` use):

| Kind | Goal | In the task file |
|---|---|---|
| tray | a part in the tray | `{"part": p, "seat": "tray"}` |
| stand | a bolt standing on its head in the tray | `{"part": p, "seat": "tray", "pose": "standing"}` |
| hole | a bolt head-up in a hole | `{"part": p, "seat": "bore_m16" / "bore_m24" / "bore_m30"}` |
| pocket | a nut in a hex pocket | `{"part": p, "seat": "hex_m24" / "hex_m30" / "hex_m36"}` |
| ring | a washer flat over a hole | `{"part": washer, "seat": "bore_..."}` |
| through | a bolt in a hole through a washer | washer goal on the bore, then `{"part": bolt, "seat": "bore_...", "on": washer}` |
| on_bolt | a washer over a standing bolt | `{"part": washer, "on": standing_bolt}` |

## Loading a pack

The task files need only the organisers' contestant pack (its `engine` folder on the Python path). This is how
`tools/run_pack.py` does it:

```python
import sys
sys.path.insert(0, "<contestant pack>/reality-check-practice/engine")

from rc_engine.packs import load_packs
from rc_engine.tasks import builtin_catalog

catalog = builtin_catalog()
task_ids = load_packs("packs/round22_a", catalog)   # registers every task in the folder, returns their ids
env = catalog.make(task_ids[0])
env.reset(0)                                        # seed
```

Loading `hard_eval` also mounts its `profiles/eval.json` for the whole process (see `HARD_INDEX.md`).

Since the organisers' pack update of 28 Nov afternoon, the simulator ends a repetition with a protective stop
(`end_reason: "protective_stop"`) when the arm leaves the safety limits in that pack's `contestants/SAFETY.md`
(safety box, J1 and J3 ranges, 0.6 m/s tool speed).

## The scripts

The generators (`gen_tasks.py`, `matrix/gen_hard.py`) need only the engine. The runners do not run on their own:
`run_pack.py` imports our controller modules (`motion`, `skills`), and `run_policy.py` and `sweep_pictures.py`
import our assembled policy (`policy.main.RCPolicy`) and its weights. None of those are in this branch.

All five hard-code Windows paths that a teammate must change:

| Script | Path | What it is |
|---|---|---|
| `gen_tasks.py` | `ENGINE = D:/Hackathon/20261128RealityCheck/organiser_pack/contestant_pack_1128b/reality-check-practice/engine` | organisers' engine |
| `gen_tasks.py` | `--out` default `D:/Hackathon/rcsim/mj/packs` | output folder |
| `matrix/gen_hard.py` | `ENGINE = D:/Hackathon/20261128RealityCheck/organiser_pack/contestant_pack_1128/reality-check-practice/engine` | organisers' engine (the earlier `1128` pack, not `1128b`) |
| `matrix/gen_hard.py` | `OUT = D:/Hackathon/rcsim/mj/packs` | output folder |
| `run_pack.py` | `ENGINE = .../contestant_pack_1128b/reality-check-practice/engine` | organisers' engine |
| `run_policy.py` | `ENGINE = .../contestant_pack_1128b/reality-check-practice/engine` | organisers' engine |
| `run_policy.py` | `REPO = D:/Hackathon/rcsim/mj/rcpolicy` | our assembled policy |
| `run_policy.py` | `WEIGHTS = D:/Hackathon/rcsim/mj/weights` | policy weights |
| `sweep_pictures.py` | `ENGINE = .../contestant_pack_1128b/reality-check-practice/engine` | organisers' engine |
| `sweep_pictures.py` | `POLICY = D:/Hackathon/rcsim/mj/rcpolicy` | our assembled policy |
| `sweep_pictures.py` | `RC_WEIGHTS_DIR` default `D:/Hackathon/rcsim/mj/weights` | policy weights |

The usage lines in the docstrings also name `D:\Hackathon\rcsim\rc_engine_env\Scripts\python.exe` (the engine's
Python environment) and example pack and log folders under `D:/Hackathon/rcsim/`. `run_policy.py` says to
set `PYTHONPATH=D:\Hackathon\rcsim\mj\vision_cv413` before running it.

Note (28 Nov, afternoon pack): the updated engine refuses one task, `hard_pairs/q55_on_bolt_on_bolt_free.json`, because a spawn area reaches outside its new limits, and it then refuses the whole folder. Remove that file (or load the tasks one by one) when you use `hard_pairs` with the updated engine.
