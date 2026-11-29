"""Causal observation and action contract shared by imitation, SAC and deployment."""
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import nn

from embodied_project.conventions import ARM_NAMES
from embodied_project.strategies.control.contract import Contract, history_window
from embodied_project.strategies.control.recurrent import sample_action, select_device
from embodied_project.strategies.structured.geometry import FIELDS, OBJECTS


TASKS = ("lift", "stack", "sort")
SKILLS = ("pick", "place")
HISTORY = 4
FRAME_SIZE = 48
TICK_SCALE = 50.
ACTION_LIMITS = np.array([.32, .50, .50, .40, .30, .80], dtype=np.float32)
ACTION_LIMITS.setflags(write=False)
FORMAT = "neural_contact_gru_v1"


def _joint(values):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim < 1 or values.shape[-1] != 6 or not np.isfinite(values).all():
        raise ValueError("Expected six finite SO-101 joint values")
    return values


def encode_action(measured, target):
    """Encode an issued target; relative angles cancel a hardware encoder's arbitrary zero."""
    return np.clip((_joint(target) - _joint(measured)) / ACTION_LIMITS, -1., 1.)


@lru_cache(maxsize=1)
def _limits():
    bounds = Contract.nominal("stack")
    return np.asarray((bounds.lower, bounds.upper), dtype=np.float32)


def decode_action(measured, action):
    """Decode all six joint deltas against the current measurement, including the jaw."""
    target = _joint(measured) + ACTION_LIMITS * np.clip(_joint(action), -1., 1.)
    return np.clip(target, *_limits())


def frame(objects, measured, origin, previous, task, arm, skill, tick):
    """Build a single frame or a batch using only measurements already available at the tick."""
    objects = np.asarray(objects, dtype=np.float32)
    if objects.shape[-3:] != (2, len(OBJECTS), len(FIELDS)) or not np.isfinite(objects).all():
        raise ValueError("Expected finite geometry from the front and active wrist cameras")
    batch = objects.shape[:-3]
    def feature(values, width):
        return np.broadcast_to(values, (*batch, width))
    def category(values, value):
        return feature(np.eye(len(values), dtype=np.float32)[values.index(value)], len(values))
    ticks = np.asarray(tick, dtype=np.float32)
    if not np.isfinite(ticks).all() or np.any(ticks < 0):
        raise ValueError("Elapsed contact ticks must be finite and nonnegative")
    return np.concatenate((objects.reshape(*batch, -1), feature(_joint(measured) - _joint(origin), 6),
                           feature(_joint(previous), 6), category(TASKS, task), category(ARM_NAMES, arm),
                           category(SKILLS, skill), feature(np.expand_dims(ticks / TICK_SCALE, -1), 1)),
                          axis=-1).astype(np.float32, copy=False)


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


def _schema():
    return dict(history=HISTORY, frame_size=FRAME_SIZE, vision=["front", "active_wrist"],
                objects=list(OBJECTS), geometry=list(FIELDS), image_stride_clock="per_skill_from_zero",
                proprio=["q_minus_skill_entry", "previous_normalized_command"],
                tasks=list(TASKS), arms=list(ARM_NAMES), skills=list(SKILLS),
                tick_scale=TICK_SCALE, joint_command="measured_plus_normalized_delta",
                limits_rad=ACTION_LIMITS.tolist(), fusion=128, gru=256)


def save_actor(path, actor, *, task, vision, vision_sha256, stage, parent_sha256=None,
               planner_sha256=None, camera_stride=2):
    return _save_typed_actor(path, actor, FORMAT, _schema(), task=task, vision=vision,
                             vision_sha256=vision_sha256, stage=stage, parent_sha256=parent_sha256,
                             planner_sha256=planner_sha256, camera_stride=camera_stride)


def _save_typed_actor(path, actor, artifact_format, schema, *, task, vision, vision_sha256, stage,
                      parent_sha256, planner_sha256, camera_stride):
    if task not in TASKS or not isinstance(camera_stride, int) or camera_stride < 1 or not stage:
        raise ValueError("Invalid neural contact artifact metadata")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(format=artifact_format, schema=schema, task=task, vision=str(vision), vision_sha256=vision_sha256,
                planner_sha256=planner_sha256, stage=stage, parent_sha256=parent_sha256, camera_stride=camera_stride)
    if "action_contract" in schema:
        meta["action_contract"] = schema["action_contract"]
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as stream:
        pending = Path(stream.name)
    try:
        torch.save(dict(meta, actor=actor.state_dict()), pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    return path


def load_actor(path, *, task=None, device="cpu", vision_sha256=None):
    return _load_typed_actor(path, ContactActor, FORMAT, _schema(), task=task, device=device,
                             vision_sha256=vision_sha256)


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
