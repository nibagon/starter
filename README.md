# Evaluation scenes, version 3

Practice tasks for the Reality Check simulator, written by us in the organisers' task format. They are our own
guesses at what hidden tasks may look like, not the organisers' tasks. Each `.json` file in `packs/` holds one task.

This branch is for the organisers' pack as updated on the afternoon of 28 Nov (the one with
`contestants/SAFETY.md`). The first version of these scenes is on the branch `eval-scenes`, the second on
`eval-scenes-v2`. Everything of version 2 is still here unchanged; version 3 adds 15 packs (316 tasks).

## What changed since version 2

Version 3 is about two goals, a bolt stood on its head in the tray and a washer put over a standing bolt, and about
what makes a policy that normally completes them score nothing. Two such cases turned up in our own simulation under
a wide variation profile. Both leave the arm standing still for the whole repetition (score 0.0), and each has a
start here that reproduces it:

1. **Clutter against the tip of a lying bolt.** With `clutter.touching` the simulator lays clutter 0-6 mm from a
   task part, but never inside the part's grasp zone (`rc_engine/tasks/variation.py`, `grasp_zone`). For a lying
   bolt that zone runs from 2 cm on the tip side of its middle to the under-head, so touching clutter can only end
   up at the tip half, and only the long M30x100 sticks far enough out of the zone for a large part (the M36 nut,
   the M33 washer) to lie against its tip. A reader that takes parts from their outlines can then lose the bolt (it
   and the part beside it are one outline) or read it end for end (the tip looks like a head).
   `wa_stand/wa_f_stand_m30_lying`, seed 12, profile `eval`: the bolt is not reported. Seeds 9, 66, 192, 215, 495
   and 557 of the same task: read end for end. `tools/v3/family1_seeds.txt` lists the 86 seeds of 0-599 that have
   a large part within 8 mm of the tip (`family1_seeds_600_2399.txt`: 310 more), written by `tools/v3/gen_family1.py`
   from the simulator's own draw. A policy that stands a lying bolt by gripping its tip half meets the clutter
   exactly where it grips; the half from the middle to the head is always free.
2. **A leaning bolt with the fixture turned.** `ws_clutter/wsc_m30_leaning`, seed 45, profile `eval`: the fixture
   is turned about 25 degrees, so the face the bolt leans on looks toward the robot. The bolt is seen exactly, but a
   grasp that comes square to the wall from the open side has its stand-off pose outside the arm's safety box. The
   same grasp turned 25 degrees about the bolt is within reach.

Also new: 70 single-sentence tasks with wordings that are not in any practice pool (`h2_words`), and dense layouts
of two bolts and of a washer with its bolt (`wc_*`). `tools/sweep_pictures.py` is the current version (it adds
`--max_steps`; with `--max_steps 1` a run stops after the first look, which is enough to test how an instruction is
read).

| Pack | Tasks | What it contains |
|---|---|---|
| `h2_pose` | 18 | One bolt (M16x50, M24x70 or M30x100) starting lying, leaning or standing, in the public tray task's spawn square; goal: into the tray, or standing on its head in the tray. |
| `h2_on` | 4 | A washer over a standing bolt, the four pairs that fit: M16 on M16, M20 on M16, M33 on M24, M33 on M30. |
| `h2_two_bolts` | 18 | Stand a bolt in the tray: alone, or named by size beside a second bolt of another size. |
| `h2_two_bolts_wide` | 18 | The same tasks with a `profiles/eval.json` at the validator's bounds. |
| `h2_words` | 70 | One sentence per task: 30 new wordings of "stand the bolt on its head in the tray" (`wa00`-`wa29`) and 40 of "put the washer over the standing bolt" (`wb00`-`wb39`). |
| `wc_two` | 54 | Two bolts in every combination of size and start pose (lying, leaning, standing), as close together as the simulator allows; the named one is to be stood in the tray. |
| `wc_on` | 33 | A washer over a standing bolt with a second bolt or a second washer on the table, and close starts. |
| `wc_on3` | 32 | A washer over a standing bolt in 32 fixed layouts: washer or bolt at the tray end of the fixture, the bolt under the block's face, a second standing bolt in line. |
| `wc_lie` | 18 | One lying bolt 5-14 cm from the fixture block, to be stood in the tray. |
| `wc_std` | 18 | One standing bolt 5-14 cm from the block. (The simulator shifts every task xy by (-0.066, -0.141): the block's -y face is at task y = +0.025.) |
| `wc_hole` | 6 | The same starts with a hole as the goal. |
| `wa_stand` | 9 | The nine stand tasks of `h2_pose` with a profile at the bounds: fixture 6 cm / 35 deg, side cameras 5 cm / 4 deg, light 0.6-1.4 and 3500-8000 K, up to four touching clutter parts from M36 nut, M33 washer, M12 nut, M12 washer. |
| `wa_on` | 4 | `h2_on` with the same profile. |
| `ws_clutter` | 6 | One bolt to stand (three sizes, lying or leaning) with a profile at the bounds and a clutter pool of washers M12-M33 and nuts M16-M36. |
| `ws_washer` | 8 | A washer over a standing bolt with that profile; in half the tasks two washers of other sizes are in the clutter pool. |

## Checking a build against the two cases

`packs/fix_check` holds the four tasks the two cases were found on (the same task files and wide profile as in
`packs/wa_stand`: load one folder or the other, not both in one process), and `tools/v3/fix_check_seeds.txt` holds
the seeds, one line per task, ready to paste after `--seeds`. Play them under the profile `eval`:

```
python tools/sweep_pictures.py --pack packs/fix_check --match "wa_f_stand_m30_leaning$" --seeds 45,59,70 --profile eval --max_steps 1200 --out runs.jsonl
```

(`sweep_pictures.py` runs our policy; wire in your own as described under "The scripts". A build that branches on
`task_id` has to treat these task ids as it treats the task it is meant for: ours reads the ids from the
environment variables `RC_CAREFUL_TASKS`, `RC_STAND_TASKS`, `RC_SECOND_TASKS`, `RC_RELIT_TASKS`, `RC_SPLIT_TASKS`
and `RC_TIP_CHECK=1`.)

| Seeds | Without the fix | With it (our build `tryout` at 41a84b8) |
|---|---|---|
| Leaning M30x100, 123 seeds (`wa_f_stand_m30_leaning`) | every one: "failed: the grasp is out of reach at step 0", nothing moves, 0.0 | 118 completed with true part poses (mean of the completed 102); from pictures, on the 23 such starts of `ws_clutter`: 23 of 23 |
| Leaning M24x70, 29 seeds | 0.0 | 27 completed |
| Leaning M16x50, 29 seeds | 0.0 | 1 completed: not solved yet for the small bolt |
| Lying M30x100, seed 12 | bolt not reported, nothing moves, 0.0 | completed (98) |
| Lying M30x100, seeds 9, 66, 192, 215, 495, 557 | read end for end, stood on its tip, about 3 points | all completed (98-106) |

Why the leaning grasp is refused: the grasp pose itself is within reach, but the stand-off pose 7 cm back from it
(away from the wall the bolt leans on) misses a plane of the arm's safety box by a few millimetres. That happens
when the fixture is pushed 3.5 cm or more toward -y, or turned +20 degrees or more with the bolt beyond x 0.70
(`tools/v3/leaning_refused_seeds.txt` has the fixture pose, the bolt's place and the region for every seed). It is
6 % of leaning M30 starts under the wide profile and 1 % inside the practice ranges.

Where the fixes are in our policy (branch `tryout`):

- leaning bolt out of reach, taken with the hand turned about the bolt: `policy/ctl/skills.py`, the `REACH_TURN`
  block in `_one_job` and the `reach_now` branch in `_pass` (commits 049b97d and 41a84b8);
- a group of touching parts taken apart instead of dropped, and the direction of a bolt the wrist picture cuts
  off: `policy/see/official_touching_groups.py`, `official_bolt_direction.py` and their two switches in
  `policy/main.py` (`SPLIT_TASKS`; commit b8b56e8);
- a lying bolt found to be held by its head, turned round: `TIP_CHECK` in `policy/ctl/skills.py` (commit 9029c08).

## The packs of version 2

## What changed since version 1

- Every task here loads in the updated simulator. One task of version 1 is gone
  (`hard_pairs/q55_on_bolt_on_bolt_free.json`): a spawn area reached outside the simulator's new limits, and the
  simulator then refused the whole folder.
- Five packs are new: four wide-variation ablation packs (`hard_evalcam`, `hard_evalclutter`, `hard_evalfix`,
  `hard_evallight`) and `round24_phrase`.
- The runners report what the updated simulator now enforces: a repetition that ends in a protective stop (which
  limit, the value, the step), the flange's top speed and the smallest room left inside the safety box.
- `tools/sweep_pictures.py` has a `--profile eval` option, records where every goal part ended against its seat,
  whether each goal was met, and the fixture pose as seen and as it really was.

## What is here

```
packs/   the task folders (one task per .json file) and HARD_INDEX.md
tools/   the scripts that wrote and ran them (gen_tasks.py, matrix/gen_hard.py, run_pack.py, run_policy.py, sweep_pictures.py)
tools/v3/  the generators of version 3's packs and the seed lists of the two cases above
```

| Pack | Tasks | What it contains |
|---|---|---|
| `matrix_single` | 111 | Every legal single goal: part x seat (including seats that are not the part's own size) x start pose. Each once plain and, where a look-alike exists, once with a decoy of another size. Written by `gen_tasks.py`. |
| `matrix_double` | 40 | Two-goal tasks built from pairs of the single goals on different parts; half of them in a required order. Written by `gen_tasks.py`. |
| `hard_pairs` | 55 | Every pair of the seven goal kinds, including same-kind pairs, both orders, required order on one and free order on the other; stacks next to another goal. |
| `hard_phrase` | 26 | One fixed sentence per task: parts named by size only, by position only (nearer/farther, tray/robot), metric names, "both", "before/after", "first", sentence pools with when-conditions, spawn swap, variants. |
| `hard_poses` | 45 | Every start pose of the goal part and of its look-alike decoys (lying, leaning, standing; nuts lying or on edge), two leaning bolts at once, standing decoys next to standing goal bolts. |
| `hard_crowd` | 12 | Four parts, look-alikes of every other size as decoys, a four-part clutter pool, the tightest spawns the validator allows next to the fixture, any yaw, 2 cm jitter. |
| `hard_mismatch` | 33 | Every legal seat that is not the part's own size, the seat named by size or position (never "matching"), with the part that does match that seat present as a decoy. |
| `hard_eval` | 47 | Clones of the two public tasks and every 4th task of the other hard packs, to be played under the wide variation profile in `hard_eval/profiles/eval.json`. |
| `hard_evalfix` | 16 | 16 of the `hard_eval` tasks; its profile is the public one except the fixture: +-6 cm, +-35 deg. |
| `hard_evalcam` | 16 | The same 16 tasks; public profile except the two side cameras: +-5 cm, +-4 deg. |
| `hard_evallight` | 16 | The same 16 tasks; public profile except light and tints (about 2.5 times the public ranges). |
| `hard_evalclutter` | 16 | The same 16 tasks; public profile except clutter: up to 4 parts, which may lie against a task part. |
| `round22_a` | 4 | Hand-written: M24 bolt to its bore with a decoy bolt, M36 nut to its pocket, two bolts in a required order, washer in tray plus nut in pocket. |
| `round22_b` | 4 | Hand-written: bolt through a washer into the M16 bore, bolt standing on its head in the tray, two nuts in their pockets, washer flat over the M30 bore. |
| `round24_phrase` | 3 | Hand-written, parts named together: "Put the nuts and the washer in the tray", "Insert both bolts into their matching holes", "Stand the two bolts on their heads in the tray". |
| `hand_a` | 4 | Hand-written: largest bolt to its hole, smallest nut to its pocket, washer over a standing bolt, washer then bolt through it into the largest hole. |
| `hand_mismatch` | 4 | Hand-written mismatches: smaller nut in the larger pocket, medium bolt in the largest hole, M24 nut in the largest pocket, washer over the smallest bore. |

Version 2's total: 452 task files; with version 3's packs 768 in 33 folders (`fix_check` repeats four of them). The `matrix_*` and `hard_*` tasks have `"visibility": "public"`; the hand-written packs use
`"visibility": "hidden"` with a `wire_id`. `HARD_INDEX.md` is the index `gen_hard.py` writes; it also mentions a
runner `hard_run.py`, which is not in this branch (`sweep_pictures.py --profile eval` does the same job).

## The wide variation profiles are our guess

The organisers judge one of the four repetitions of every task under a wider variation than practice. Their profile
is private. The simulator's own validator shows how far such a profile may go: the fixture up to +-6 cm and
+-35 deg (practice: +-4 cm, +-15 deg), the side cameras up to +-5 cm, up to four clutter parts that may lie
against a task part, extra clutter kinds, and instruction wordings not in the practice pools. Each `hard_eval*`
folder carries a `profiles/eval.json` written by us at those bounds. They are not the organisers' numbers.

Loading a folder that has `profiles/eval.json` mounts that profile for the whole process; an episode then plays it
when it is reset with `{"profile": "eval"}`.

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

A task has one or two placements and at most four parts. It may also require its goals in order, add decoys that
must stay out of the seats, swap the first two parts' start areas on odd seeds, or hold several complete scenes
that the seed picks between.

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
env.reset(0)                                        # seed; env.reset(0, {"profile": "eval"}) for a mounted wide profile
```

The updated simulator ends a repetition with a protective stop (`end_reason: "protective_stop"`) when the arm
leaves the safety limits in the pack's `contestants/SAFETY.md`: every arm joint origin inside a box, the shoulder
pan and elbow inside their ranges, and the flange never faster than 0.6 m/s. After a run, `env.protective_stop`
is `None` or `{limit, value, step}`.

## The scripts

The generators (`gen_tasks.py`, `matrix/gen_hard.py`) need only the engine. The runners do not run on their own:
`run_pack.py` imports our controller modules (`motion`, `skills`), and `run_policy.py` and `sweep_pictures.py`
import our assembled policy (`policy.main.RCPolicy`) and its weights. None of those are in this branch. Read them
as a pattern for wiring your own policy to these tasks.

| Script | What it does | Options worth knowing |
|---|---|---|
| `run_pack.py` | Plays tasks with true part positions fed to the controller. One line per run: completed or not, steps, score, precision and what limited it, protective stop, flange peak, box room. | `--pack DIR`, `--task ID`, `--match REGEX`, `--shard i/n`, `--seeds a-b`, `--quiet`, `--video DIR` |
| `run_policy.py` | Plays the assembled policy from pictures on one task or pack, as the judged run would feed it. | `--task`, `--pack`, `--seeds`, `--max_steps`, `--video` |
| `sweep_pictures.py` | Plays the assembled policy from pictures on many packs and writes one JSON line per run: what was seen against the truth, the jobs issued against the task's goals, where each goal part ended, whether each goal was met, protective stops. `--summary DIR` then prints completion by goal kind and misses by cause. | `--pack DIR` (repeatable), `--match`, `--shard i/n`, `--seeds`, `--profile public\|eval`, `--out FILE.jsonl`, `--summary DIR` |

All five hard-code Windows paths that a teammate must change:

| Script | Path | What it is |
|---|---|---|
| `gen_tasks.py` | `ENGINE = D:/Hackathon/20261128RealityCheck/organiser_pack/contestant_pack_1128b/reality-check-practice/engine` | organisers' engine (updated pack) |
| `gen_tasks.py` | `--out` default `D:/Hackathon/rcsim/mj/packs` | output folder |
| `matrix/gen_hard.py` | `ENGINE = D:/Hackathon/20261128RealityCheck/organiser_pack/contestant_pack_1128/reality-check-practice/engine` | organisers' engine (still the earlier pack: point it at the updated one) |
| `matrix/gen_hard.py` | `OUT = D:/Hackathon/rcsim/mj/packs` | output folder |
| `run_pack.py` | `ENGINE = .../contestant_pack_1128b/reality-check-practice/engine` | organisers' engine |
| `run_policy.py` | `ENGINE = .../contestant_pack_1128b/reality-check-practice/engine` | organisers' engine |
| `run_policy.py` | `REPO = D:/Hackathon/rcsim/mj/rcpolicy` | our assembled policy |
| `run_policy.py` | `WEIGHTS = D:/Hackathon/rcsim/mj/weights` | policy weights |
| `sweep_pictures.py` | `ENGINE = .../contestant_pack_1128b/reality-check-practice/engine` | organisers' engine |
| `sweep_pictures.py` | `POLICY = D:/Hackathon/rcsim/mj/rcpolicy` | our assembled policy |
| `sweep_pictures.py` | `RC_WEIGHTS_DIR` default `D:/Hackathon/rcsim/mj/weights` | policy weights |

The usage lines in the docstrings also name `D:\Hackathon\rcsim\rc_engine_env\Scripts\python.exe` (the engine's
Python environment) and example pack and log folders under `D:/Hackathon/rcsim/`. The policy runners need
`PYTHONPATH=D:\Hackathon\rcsim\mj\vision_cv413` set before they start.

On a laptop, set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` before running several of these at once:
otherwise each process reserves several gigabytes and the machine runs out of memory.
