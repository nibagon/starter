# Hard practice packs (tester's guesses, not the organisers' tasks)

Written by rcmj/matrix/gen_hard.py; each task validated by TableTask.from_json and reset on seeds 300-302.

| folder | stresses | tasks |
|---|---|---|
| D:/Hackathon/rcsim/mj/packs/hard_crowd | 4 parts, look-alikes of every other size as decoys, 4-part clutter pool (public profile draws 0-2), tightest spawns the validator allows next to the fixture, yaw any, jitter 2 cm | 12 |
| D:/Hackathon/rcsim/mj/packs/hard_poses | every start pose of the goal part AND of its look-alike decoys (lying, leaning, standing; nut lying, on edge), two leaning bolts at once, standing decoys next to standing goal bolts | 45 |
| D:/Hackathon/rcsim/mj/packs/hard_mismatch | every legal seat that is not the part's own size, the seat named by size or position (never 'matching'), with the part that matches that seat present as a decoy; goals on the small M12-M20 nuts and washers | 33 |
| D:/Hackathon/rcsim/mj/packs/hard_phrase | one fixed sentence per task (to test reading in pictures mode): parts by size only, by position only (nearer/farther, tray/robot), metric names, 'both', 'before/after', 'first', pools with when-conditions, spawn_swap, variants | 26 |
| D:/Hackathon/rcsim/mj/packs/hard_pairs | every pair of the seven goal kinds (tray, stand, hole, pocket, ring, through, on_bolt) incl. same-kind pairs, both orders, required order on one and free order on the other; stacks next to another goal | 56 |
| D:/Hackathon/rcsim/mj/packs/hard_eval | a harsher variation profile (profiles/eval.json at the validator's bounds: fixture +-6 cm / +-35 deg, cameras +-5 cm / +-4 deg, wide light and tints, 0-4 clutter that may touch the parts) on clones of the public tasks and a spread of the hard tasks; novel phrasings from the profile | 47 |

Total 219 tasks (hard_eval holds clones of both public tasks plus every 4th task of the other packs, and
`profiles/eval.json`: fixture ±6 cm / ±35°, cameras ±5 cm / ±4°, light azimuth ±90°, elevation 35-85°, intensity 0.6-1.4,
3500-8000 K, tints 0.15, 0-4 clutter that may touch the parts, two novel phrasings for e_bolt_and_nut_to_fixture).
Loading hard_eval mounts its eval profile process-wide; reset with `{"profile": "eval"}` to play it.

Run (tester's runner, frozen policy, chunk-aware):
    D:\Hackathon\rcsim\rc_engine_env\Scripts\python.exe -X utf8 rcmj\matrix\hard_run.py --pack D:/Hackathon/rcsim/mj/packs/hard_<name>
        --seeds 300-301 [--mode pictures] [--profile eval] [--policy rcmj/matrix/policy_snapshot_1413] [--jsonl out.jsonl]
    (pictures needs PYTHONPATH=D:/Hackathon/rcsim/mj/vision_cv413; run at most ~10 tasks per process, the engine leaks memory)
Results and report: D:\Hackathon\20261128RealityCheck\rcmj\matrix\report_hard.md
| D:/Hackathon/rcsim/mj/packs/hard_evalcam | ablation: 16 tasks from hard_eval that failed from pictures, profile = public except camera jitter at the hard_eval level (±5 cm, ±4°) | 16 |
| D:/Hackathon/rcsim/mj/packs/hard_evallight | ablation: the same 16 tasks, profile = public except light, table tint, fixture and part shade at the hard_eval levels | 16 |
| D:/Hackathon/rcsim/mj/packs/hard_evalfix | ablation: the same 16 tasks, profile = public except the fixture pose range at the hard_eval level (±6 cm, ±35°) | 16 |
| D:/Hackathon/rcsim/mj/packs/hard_evalclutter | ablation: the same 16 tasks, profile = public except clutter 0-4, touching allowed | 16 |
