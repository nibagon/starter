"""packs_b/h2_words: one task per NEW wording of the two task-2 goals (stand a bolt in the tray; washer over a standing
bolt), each with a single instruction, parts as in h2_pose/f_stand_m30_lying and h2_on/o_m33_on_m30. For reading the
instruction only (run with --max_steps 1)."""
import json
from pathlib import Path

root = Path("D:/Hackathon/rcsim/mj/packs_b")
out = root / "h2_words"
out.mkdir(exist_ok=True)
stand = json.loads((root / "h2_pose/f_stand_m30_lying.json").read_text(encoding="utf-8"))
on = json.loads((root / "h2_on/o_m33_on_m30.json").read_text(encoding="utf-8"))

A = [
    "The bolt belongs in the tray, standing on its head.",
    "The bolt belongs upright in the tray.",
    "Stand the bolt head-down in the tray.",
    "Leave the bolt standing on its head in the tray.",
    "The bolt should end up on its head in the tray.",
    "Set the bolt in the tray with its head down.",
    "Set the bolt in the tray with its head on the tray floor.",
    "Put the bolt in the tray so that it stands on its head.",
    "Put the bolt in the tray, threads pointing up.",
    "Place the bolt in the tray with its threaded end up.",
    "Rest the bolt on its head inside the tray.",
    "Balance the bolt on its head in the tray.",
    "Stand the bolt up in the tray.",
    "The bolt goes in the tray, head first, and stays standing.",
    "Place the bolt in the tray with the shank pointing straight up.",
    "Upend the bolt in the tray.",
    "The bolt stands in the tray.",
    "Get the bolt into the tray and leave it stood on its head.",
    "Tray: the bolt, on its head.",
    "Drop the bolt into the tray so it sits on its head.",
    "Park the bolt upright in the tray.",
    "Put the bolt in the tray head downwards.",
    "Bring the bolt to the tray and set it down on its hex head.",
    "Stand the bolt on its hex in the tray.",
    "Move the bolt into the tray, tip up.",
    "The tray needs the bolt standing on its head.",
    "Leave the bolt in the tray, vertical, head at the bottom.",
    "Seat the bolt head-down in the tray.",
    "In the tray, stand the bolt on its head.",
    "Stand the bolt on end in the tray.",
]
B = [
    "The washer belongs on the standing bolt.",
    "The washer belongs on the bolt.",
    "The washer belongs over the bolt.",
    "Drop the washer onto the standing bolt.",
    "Slide the washer down over the bolt.",
    "Slide the washer down the bolt's shank.",
    "Thread the washer onto the bolt.",
    "Hang the washer on the bolt.",
    "Ring the bolt with the washer.",
    "Fit the washer to the bolt.",
    "Fit the washer over the bolt's shank so it rests on the head.",
    "Lower the washer over the bolt until it sits on the head.",
    "Pick up the washer and put it on the bolt.",
    "Pick up the washer and drop it over the upright bolt.",
    "Place the washer around the bolt.",
    "Put the washer on the bolt that stands on its head.",
    "The bolt gets the washer.",
    "Give the bolt its washer.",
    "Crown the standing bolt with the washer.",
    "Top the bolt with the washer.",
    "Stack the washer on the bolt.",
    "Seat the washer on the bolt.",
    "Seat the washer on the head of the standing bolt.",
    "Let the washer drop down the shank of the standing bolt.",
    "The washer goes over the bolt.",
    "The washer goes on the bolt's shank.",
    "Slip the washer onto the upright bolt.",
    "Sleeve the bolt with the washer.",
    "Pass the bolt's shank through the washer.",
    "Put the washer over the thread of the standing bolt.",
    "Mount the washer on the bolt.",
    "Set the washer down over the bolt so the shank passes through it.",
    "Loop the washer over the bolt.",
    "Leave the washer resting on the bolt's head, around its shank.",
    "Assemble the washer onto the bolt.",
    "Drop the washer over the bolt standing on the table.",
    "Take the washer to the bolt and slip it over the shank.",
    "Move the washer onto the bolt.",
    "The washer should end up around the standing bolt.",
    "Carry the washer over to the bolt and lower it over the shank.",
]
for old in out.glob("*.json"):
    old.unlink()
for prefix, base, texts in (("wa", stand, A), ("wb", on, B)):
    for i, text in enumerate(texts):
        task = json.loads(json.dumps(base))
        task["task_id"] = f"{prefix}{i:02d}"
        task["instructions"] = [text]
        (out / f"{prefix}{i:02d}.json").write_text(json.dumps(task, indent=1) + "\n", encoding="utf-8", newline="\n")
print(len(A), len(B), "tasks in", out)
