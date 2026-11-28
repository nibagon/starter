"""LeRobot SmolVLA adapter for the Reality Check policy contract."""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from rc_sdk.contract import CAMERA_VIEWS, MAX_JOINT_DELTA
from rc_sdk.policy import Policy

MODEL_ID = "lerobot/smolvla_base"
CAMERA_KEYS = (
    "observation.images.camera1",
    "observation.images.camera2",
    "observation.images.camera3",
)


def _weights_source() -> str:
    weights_dir = Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")
    if weights_dir.is_dir() and any(weights_dir.iterdir()):
        return str(weights_dir)
    if os.environ.get("RC_ALLOW_BASE_MODEL_FALLBACK") == "1":
        print("[smolvla] WARNING: using development-only public base model fallback", flush=True)
        return MODEL_ID
    raise RuntimeError(f"pinned weights are missing from {weights_dir}")


def _jpeg_chw(payload: str, view: str) -> torch.Tensor:
    with Image.open(io.BytesIO(base64.b64decode(payload, validate=True))) as image:
        if image.format != "JPEG" or image.size != (640, 360):
            raise ValueError(f"images.{view} must be a 640x360 JPEG")
        image = image.convert("RGB")
        array = np.asarray(image, dtype=np.float32) / 255.0
        return torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1)))


def _observation_images(obs: dict[str, Any]) -> dict[str, torch.Tensor]:
    return {key: _jpeg_chw(obs["images"][view], view) for key, view in zip(CAMERA_KEYS, CAMERA_VIEWS)}


def _first_action_row(action: Any) -> torch.Tensor:
    if isinstance(action, dict):
        action = action["action"]
    if not isinstance(action, torch.Tensor):
        action = torch.as_tensor(action, dtype=torch.float32)
    vector = action.detach().to(dtype=torch.float32, device="cpu")
    while vector.ndim > 1:
        vector = vector[0]
    return vector.reshape(-1)


def _joint_delta(vector: torch.Tensor) -> dict[str, Any]:
    if vector.numel() not in (6, 7) or not torch.isfinite(vector).all():
        raise ValueError("SmolVLA checkpoint must return six or seven finite values")
    clipped = [max(-MAX_JOINT_DELTA, min(MAX_JOINT_DELTA, float(v))) for v in vector[:6].tolist()]
    gripper = float(vector[6].clamp(0.0, 1.0).item()) if vector.numel() == 7 else 0.0
    return {"type": "joint_delta", "values": clipped, "gripper": gripper}


class ExamplePolicy(Policy):
    def load(self) -> None:
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        source = _weights_source()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[smolvla] loading from {source} on {device}", flush=True)
        config = PreTrainedConfig.from_pretrained(source)
        config.device = device
        self.policy = SmolVLAPolicy.from_pretrained(source, config=config)
        self.policy.eval()
        self.preprocess, self.postprocess = make_pre_post_processors(
            self.policy.config,
            pretrained_path=source,
            preprocessor_overrides={"device_processor": {"device": device}},
        )
        self.policy.reset()
        self._episode: Any = None
        self._memo: tuple[Any, Any, dict[str, Any]] | None = None

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        episode_id = obs.get("episode_id")
        step = obs.get("step")
        if self._memo is not None and self._memo[0] == episode_id and self._memo[1] == step:
            return self._memo[2]
        if episode_id != self._episode or step == 0:
            self._episode = episode_id
            self.policy.reset()

        frame: dict[str, Any] = {
            "observation.state": torch.tensor(obs["proprio"]["joint_pos"], dtype=torch.float32),
            "task": obs["instruction"],
        }
        frame.update(_observation_images(obs))
        batch = self.preprocess(frame)
        with torch.inference_mode():
            action = self.policy.select_action(batch)
            action = self.postprocess(action)
        out = _joint_delta(_first_action_row(action))
        self._memo = (episode_id, step, out)
        return out
