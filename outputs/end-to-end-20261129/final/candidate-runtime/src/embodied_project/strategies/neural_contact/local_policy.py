"""RGB-conditioned local corrections to the unmodified tabletop planner."""
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from embodied_project.conventions import ARM_INDEX, ARM_NAMES, JOINT_NAMES
from embodied_project.perception.outline import OutlineEstimator
from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control.contract import rgb_views
from embodied_project.strategies.control.recurrent import select_device
from embodied_project.strategies.hybrid.policy import LearnedMasks, LIMITS_RAD as HYBRID_LIMITS
from embodied_project.strategies.structured.geometry import OBJECTS, FIELDS
from embodied_project.strategies.tabletop.policy import make_policy
from embodied_project.strategies.tabletop.residual import Residual
from .model import FRAME_SIZE, HISTORY, TASKS, ContactActor, _joint, _limits, _load_typed_actor, _save_typed_actor, window
from .policy import _detector, detector_path


FORMAT = "neural_local_residual_gru_v1"
PHASES = (1, 2, 5, 6)
PHASE_NAMES = ("descend", "close", "lower", "release")
LOCAL_LIMITS = np.array(HYBRID_LIMITS, dtype=np.float32, copy=True)
LOCAL_LIMITS.setflags(write=False)
LIMITS_RAD = LOCAL_LIMITS
WAYPOINT_SCALE_RAD = .5
FEATURE_CLIP = 4.


def frame(objects, measured, nominal, waypoint, task, arm, phase):
    """Encode this wrist's planned motion and latest observations, before its correction."""
    objects = np.asarray(objects, dtype=np.float32)
    if objects.shape[-3:] != (2, len(OBJECTS), len(FIELDS)) or not np.isfinite(objects).all():
        raise ValueError("Expected finite front-camera and active-wrist cube geometry")
    if arm not in ARM_NAMES or task not in TASKS or phase not in PHASES:
        raise ValueError("Unknown local contact phase, task or arm")
    shape = objects.shape[:-3]
    def feature(x, count):
        return np.broadcast_to(x, (*shape, count))
    track = np.clip((_joint(nominal) - _joint(measured)) / LOCAL_LIMITS, -FEATURE_CLIP, FEATURE_CLIP)
    remaining = np.clip((_joint(waypoint) - _joint(nominal)) / WAYPOINT_SCALE_RAD, -FEATURE_CLIP, FEATURE_CLIP)
    stage = np.eye(len(PHASES), dtype=np.float32)[PHASES.index(phase)]
    task_code = np.eye(len(TASKS), dtype=np.float32)[TASKS.index(task)]
    return np.concatenate((objects.reshape(*shape, 28), feature(track, 6), feature(remaining, 6),
                           feature(stage, 4), feature(float(arm == "left"), 1), feature(task_code, 3)),
                          axis=-1).astype(np.float32, copy=False)


def encode_action(nominal, target):
    """Encode a teacher's absolute joint target relative to the actual planner command."""
    return np.clip((_joint(target) - _joint(nominal)) / LOCAL_LIMITS, -1., 1.)


def decode_action(nominal, action):
    """Apply the bounded joint correction; leave every untouched planner coordinate bit-identical."""
    base = np.asarray(nominal)
    _joint(base)
    if not np.issubdtype(base.dtype, np.floating):
        base = base.astype(np.float32)
    delta = np.clip(_joint(action), -1., 1.) * LOCAL_LIMITS
    corrected = np.clip(base + delta, *_limits())
    return np.where(delta == 0., base, corrected).astype(base.dtype, copy=False)


class LocalActor(ContactActor):
    """The initial deterministic action is exactly zero for every input."""
    def __init__(self):
        super().__init__()
        nn.init.zeros_(self.mean.weight)


def _schema():
    return dict(action_contract=FORMAT, history=HISTORY, frame_size=FRAME_SIZE, fusion=128, gru=256,
                cameras=["front", "active_wrist"], objects=list(OBJECTS), geometry=list(FIELDS),
                tracking="(nominal - measured) / limits_rad", remaining="(waypoint - nominal) / waypoint_scale_rad",
                waypoint_scale_rad=WAYPOINT_SCALE_RAD, feature_clip=FEATURE_CLIP,
                phases=list(PHASES), phase_names=list(PHASE_NAMES), arm_flag="left", tasks=list(TASKS),
                joint_order=list(JOINT_NAMES), limits_rad=LOCAL_LIMITS.tolist(),
                joint_command="nominal_plus_bounded_residual", reset_history="on_arm_or_phase_change",
                image_stride_clock="per_phase_from_zero")


def save_actor(path, actor, *, task, vision, vision_sha256, stage, parent_sha256=None,
               planner_sha256=None, camera_stride=2):
    if not isinstance(actor, LocalActor):
        raise ValueError("A local-residual checkpoint requires a LocalActor")
    return _save_typed_actor(path, actor, FORMAT, _schema(), task=task, vision=vision,
                             vision_sha256=vision_sha256, stage=stage, parent_sha256=parent_sha256,
                             planner_sha256=planner_sha256, camera_stride=camera_stride)


def load_actor(path, *, task=None, device="cpu", vision_sha256=None):
    return _load_typed_actor(path, LocalActor, FORMAT, _schema(), task=task, device=device, vision_sha256=vision_sha256)


@dataclass(frozen=True)
class Decision:
    window: np.ndarray
    measured: np.ndarray
    nominal: np.ndarray
    waypoint: np.ndarray
    arm: str
    phase: int
    skill: str
    tick: int


class LocalPolicy:
    """The planner advances once on every physical tick and keeps ownership of its own commands."""
    def __init__(self, planner, detector, actor, task, *, camera_stride=2):
        if task not in TASKS or not isinstance(camera_stride, int) or camera_stride < 1:
            raise ValueError("Invalid local neural contact control configuration")
        self.planner, self.detector, self.actor = planner, detector, actor
        self.task, self.camera_stride = task, camera_stride
        self.override = None
        self.reset()

    def reset(self):
        self.planner.reset()
        self.diagnostics = dict(self.planner.diagnostics, neural_actions=0, neural_rgb_updates=0)
        self.frames = deque(maxlen=HISTORY)
        self.active = self._objects = None
        self._observation = self._decision = None
        self.last_nominal = self.last_decision = self.last_action = None

    @property
    def required_cameras(self):
        cameras = self.planner.required_cameras
        phase = self.planner.motion_phase
        if phase and phase[1] in PHASES:
            arm, stage, tick, _ = phase
            if self.active != (arm, stage) or tick % self.camera_stride == 0:
                return tuple(dict.fromkeys((*cameras, "front", arm + "_wrist")))
        return cameras

    def prepare(self, obs):
        """Fetch this tick's unmodified nominal once, even when called again before act()."""
        if obs is self._observation:
            return self._decision
        if self._observation is not None:
            raise ValueError("Consume the prepared local contact observation before advancing")
        phase = self.planner.motion_phase
        # A fresh copy prevents corrections from aliasing the planner's internal state.
        self.last_nominal = np.array(self.planner(obs), copy=True)
        self.diagnostics.update(self.planner.diagnostics)
        self._decision = None
        if phase and phase[1] in PHASES and "rejection" not in self.planner.diagnostics:
            arm, stage, tick, _ = phase
            first = self.active != (arm, stage)
            if first:
                self.frames.clear()
                self.active = (arm, stage)
            if first or tick % self.camera_stride == 0:
                self._objects = self.detector.measure(rgb_views(("front", arm + "_wrist"), obs["images"]))
                self.diagnostics["neural_rgb_updates"] += 1
            row = ARM_INDEX[arm]
            measured = np.array(obs["joint_position"][row], copy=True)
            nominal = self.last_nominal[row].copy()
            waypoint = np.array(self.planner.target, copy=True)
            self.frames.append(frame(self._objects, measured, nominal, waypoint, self.task, arm, stage))
            self._decision = Decision(window(self.frames), measured, nominal, waypoint, arm, stage,
                                      "pick" if stage <= 2 else "place", tick)
        else:
            self.active = None
            self.frames.clear()
        self._observation = obs
        return self._decision

    def act(self, obs, action=None):
        decision = self.prepare(obs)
        command = self.last_nominal.copy()
        if decision is None:
            if action is not None:
                raise ValueError("A local correction requires an active local phase")
            self.last_action = None
        else:
            if action is None:
                if self.override is not None:
                    action = self.override(decision)
                else:
                    device = next(self.actor.parameters()).device
                    with torch.inference_mode():
                        batch = torch.as_tensor(decision.window[None], device=device)
                        action = self.actor(batch)[0].cpu().numpy()
            raw = _joint(action)
            if raw.shape != (6,):
                raise ValueError("Expected one six-joint local correction")
            self.last_action = np.clip(raw, -1., 1.)
            command[ARM_INDEX[decision.arm]] = decode_action(decision.nominal, self.last_action)
            self.diagnostics["neural_actions"] += 1
        self.last_decision = decision
        self._observation = self._decision = None
        return command

    def __call__(self, obs):
        return self.act(obs)


def build_policy(root, task, actor, vision, device="cpu", camera_stride=2):
    if not isinstance(actor, LocalActor):
        raise ValueError("Local deployment requires the local-residual actor contract")
    root = Path(root)
    device = select_device(str(device))
    path = (root / vision).resolve()
    detector = _detector(path, digest(path), device)
    prior = Residual.load(root / "configs" / "policies" / (task + ".json"), task)
    planner = make_policy(task, prior, OutlineEstimator(LearnedMasks(detector)))
    return LocalPolicy(planner, detector, actor.to(device), task, camera_stride=camera_stride)


def load_policy(root, path, *, device="cpu", task=None, vision=None):
    root = Path(root)
    actor, meta = load_actor(root / path, task=task, device=device)
    detector = detector_path(root, meta, vision)
    planner = root / "configs" / "policies" / (meta["task"] + ".json")
    if meta.get("planner_sha256") and digest(planner) != meta["planner_sha256"]:
        raise ValueError("Local neural contact coarse planner fingerprint mismatch")
    return build_policy(root, meta["task"], actor, detector, device, camera_stride=meta["camera_stride"])
