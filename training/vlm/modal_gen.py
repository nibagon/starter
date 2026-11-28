"""Render the SmolVLM2 detection dataset on Modal (CPU, osmesa) into the `rc-vlm-data` volume.

    modal run training/vlm/modal_gen.py --run v1 --episodes 6000 --shards 50
"""
from __future__ import annotations

from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/")
IGN = ["**/*:Zone.Identifier", "**/__pycache__", "**/.venv"]
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libosmesa6", "libgl1", "libegl1", "libglib2.0-0")
    .pip_install("mujoco==4.0.1", "numpy==2.4.6", "pillow==13.0.0")
    .add_local_dir(ROOT / "engine" / "rc_engine", "/engine/rc_engine", ignore=IGN)
    .add_local_dir(ROOT / "training" / "vlm", "/vlm", ignore=IGN)
)
app = modal.App("rc-vlm-gen", image=image)
data = modal.Volume.from_name("rc-vlm-data", create_if_missing=True)


@app.function(cpu=8.0, memory=16384, timeout=3 * 3600, volumes={"/data": data})
def shard(run: str, i: int, n: int, episodes: int, random_tasks: int, eval_share: float) -> str:
    import os, subprocess
    out = f"/data/{run}/shard_{i:03d}"
    env = dict(os.environ, MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa", PYTHONPATH="/engine")
    r = subprocess.run(["python", "/vlm/gen_data.py", "--out", out, "--packs", "/vlm/packs",
                        "--eval-profile", "/vlm/packs/hard_eval", "--eval-share", str(eval_share),
                        "--episodes", str(episodes), "--random-tasks", str(random_tasks), "--workers", "6",
                        "--shard", f"{i}/{n}"], env=env, capture_output=True, text=True)
    data.commit()
    return f"shard {i}: " + (r.stdout.strip().splitlines() or ["?"])[-1] + ("\n" + r.stderr[-800:] if r.returncode else "")


@app.local_entrypoint()
def main(run: str = "v1", episodes: int = 6000, shards: int = 50, random_tasks: int = 150, eval_share: float = 0.5):
    for line in shard.starmap([(run, i, shards, episodes, random_tasks, eval_share) for i in range(shards)]):
        print(line, flush=True)
