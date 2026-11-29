"""Recurrent actor layers and checkpoint schema validation."""
from functools import lru_cache

import numpy as np
import torch
from torch import nn

from embodied_project.policy.contract import Contract, history_window
from embodied_project.policy.recurrent import sample_action, select_device


TASKS = ("lift", "stack", "sort")
HISTORY = 4
FRAME_SIZE = 48
ACTION_LIMITS = np.array([.32, .50, .50, .40, .30, .80], dtype=np.float32)


def _joint(values):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim < 1 or values.shape[-1] != 6 or not np.isfinite(values).all():
        raise ValueError("Expected six finite SO-101 joint values")
    return values


@lru_cache(maxsize=1)
def _limits():
    bounds = Contract.nominal("stack")
    return np.asarray((bounds.lower, bounds.upper), dtype=np.float32)


def window(frames):
    """Repeat the first frame during startup; reset history at every new skill or arm."""
    frames = tuple(frames)
    if not frames:
        raise ValueError("A contact window needs a frame")
    result = np.stack(history_window(frames, HISTORY)).astype(np.float32, copy=False)
    if result.shape != (HISTORY, FRAME_SIZE):
        raise ValueError("Incompatible neural contact frame shape")
    return result


class ContactActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.fusion = nn.Sequential(nn.Linear(FRAME_SIZE, 128), nn.LayerNorm(128), nn.SiLU())
        self.memory = nn.GRU(128, 256, batch_first=True)
        self.mean = nn.Linear(256, 6)
        self.log_std = nn.Linear(256, 6)
        nn.init.zeros_(self.mean.bias)
        nn.init.zeros_(self.log_std.weight)
        nn.init.constant_(self.log_std.bias, -2.5)

    def distribution(self, windows):
        if windows.ndim != 3 or windows.shape[1:] != (HISTORY, FRAME_SIZE):
            raise ValueError("Expected neural contact windows with shape [batch, 4, 48]")
        _, state = self.memory(self.fusion(windows.float()))
        return self.mean(state[-1]), self.log_std(state[-1]).clamp(-5., 1.)

    def forward(self, windows):
        mean, _ = self.distribution(windows)
        return mean.tanh()

    def sample(self, windows):
        return sample_action(*self.distribution(windows))


def _load_typed_actor(path, actor_type, artifact_format, schema, *, task, device, vision_sha256, actor_selector=None):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if (data.get("format") != artifact_format or data.get("schema") != schema or data.get("task") not in TASKS
            or ("action_contract" in schema and data.get("action_contract") != schema["action_contract"])
            or not isinstance(data.get("camera_stride"), int) or data["camera_stride"] < 1
            or (task is not None and data["task"] != task)
            or (vision_sha256 is not None and data.get("vision_sha256") != vision_sha256)):
        raise ValueError("Neural contact artifact metadata or sensor contract mismatch")
    weights = data.pop("actor")
    actor = (actor_selector(data) if actor_selector is not None else actor_type)()
    actor.load_state_dict(weights)
    if any(not torch.isfinite(p).all().item() for p in actor.parameters()):
        raise ValueError("Neural contact artifact contains nonfinite weights")
    return actor.to(select_device(str(device))).eval(), data
