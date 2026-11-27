"""Compose the coarse planner and learned contact skills for collection and deployment."""
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path, PurePosixPath

import numpy as np
import torch

from embodied_project.conventions import ARM_INDEX
from embodied_project.perception.outline import OutlineEstimator
from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control.contract import rgb_views
from embodied_project.strategies.control.recurrent import select_device
from embodied_project.strategies.hybrid.policy import LearnedMasks
from embodied_project.strategies.structured.vision import load_detector
from embodied_project.strategies.tabletop.policy import make_policy
from embodied_project.strategies.tabletop.residual import Residual
from .model import HISTORY, TASKS, decode_action, frame, load_actor, window


PHASE_SKILL = {1: "pick", 2: "pick", 3: "pick", 5: "place", 6: "place"}


@dataclass(frozen=True)
class Decision:
    window: np.ndarray
    measured: np.ndarray
    arm: str
    skill: str
    tick: int
    phase: int


class ContactPolicy:
    def __init__(self, planner, detector, actor, task, *, camera_stride=2):
        if task not in TASKS or not isinstance(camera_stride, int) or camera_stride < 1:
            raise ValueError("Invalid neural contact control configuration")
        self.planner = planner
        self.detector = detector
        self.actor = actor
        self.task = task
        self.camera_stride = camera_stride
        self.override = None
        self.reset()

    def reset(self):
        self.planner.reset()
        self.diagnostics = self.planner.diagnostics
        self.diagnostics.update(neural_actions=0, neural_rgb_updates=0)
        self.active = None
        self.frames = deque(maxlen=HISTORY)
        self.elapsed = 0
        self.last_action = None
        self.last_decision = None
        self._observation = None
        self._decision = None
        self._objects = None

    @property
    def required_cameras(self):
        phase = self.planner.motion_phase
        if phase and phase[1] in PHASE_SKILL:
            arm, index, _, _ = phase
            if self.active != (arm, PHASE_SKILL[index]) or self.elapsed % self.camera_stride == 0:
                return ("front", arm + "_wrist")
            return ()
        return self.planner.required_cameras

    def prepare(self, obs):
        """Expose the pre-action window. Re-reading this observation neither steps the clock nor adds a frame."""
        if obs is self._observation:
            return self._decision
        if self._observation is not None:
            raise ValueError("Consume the prepared observation before preparing the next control tick")
        phase = self.planner.motion_phase
        self._decision = None
        if phase and phase[1] in PHASE_SKILL:
            arm, index, _, _ = phase
            skill = PHASE_SKILL[index]
            q = np.asarray(obs["joint_position"][ARM_INDEX[arm]], dtype=np.float32)
            if self.active != (arm, skill):
                self.active = (arm, skill)
                self.origin = q.copy()
                self.elapsed = 0
                self.last_action = np.zeros(6, dtype=np.float32)
                self.frames.clear()
            if self.elapsed % self.camera_stride == 0:
                views = rgb_views(("front", arm + "_wrist"), obs["images"])
                self._objects = self.detector.measure(views)
                self.diagnostics["neural_rgb_updates"] += 1
            self.frames.append(frame(self._objects, q, self.origin, self.last_action,
                                     self.task, arm, skill, self.elapsed))
            self._decision = Decision(window(self.frames), q.copy(), arm, skill, self.elapsed, index)
        self._observation = obs
        return self._decision

    def _advance_contact(self, phase):
        # Consume the existing schedule without asking IK for a contact command. The
        # next coarse phase builds its waypoint at tick zero from the physical handoff.
        planner = self.planner
        planner.tick += 1
        if planner.tick < phase[3]:
            return
        planner.tick = 0
        if self.task == "stack":
            planner.index += 1
        else:
            planner.phase += 1
            if planner.phase == len(planner.motions):
                planner.motions = []
                planner.phase = 0
                planner.leg += 1
                planner.finished = planner.leg >= (2 if self.task == "sort" else 1)

    def act(self, obs, action=None):
        decision = self.prepare(obs)
        if decision is None:
            if action is not None:
                raise ValueError("A neural command requires an active contact skill")
            if self.active is not None:
                # Stack's coarse interpolator starts from planner.command. Replace the
                # last neural target by the latest measured pose before its first step.
                row = ARM_INDEX[self.active[0]]
                self.planner.command[row] = obs["joint_position"][row]
                self.active = None
                self.frames.clear()
                self.last_action = None
            command = self.planner(obs)
        else:
            if action is None:
                if self.override is not None:
                    action = self.override(decision)
                else:
                    device = next(self.actor.parameters()).device
                    with torch.inference_mode():
                        batch = torch.as_tensor(decision.window[None], device=device)
                        action = self.actor(batch)[0].cpu().numpy()
            raw = np.asarray(action, dtype=np.float32)
            if raw.shape != (6,) or not np.isfinite(raw).all():
                raise ValueError("Expected one finite normalized six-joint contact action")
            self.last_action = np.clip(raw, -1., 1.)
            row = ARM_INDEX[decision.arm]
            command = np.array(self.planner.command if self.planner.command is not None
                               else obs["joint_position"], copy=True)
            command[row] = decode_action(decision.measured, self.last_action)
            self.planner.command = command.copy()
            self._advance_contact(self.planner.motion_phase)
            self.elapsed += 1
            self.diagnostics["neural_actions"] += 1
        self.last_decision = decision
        self._observation = self._decision = None
        return command

    def __call__(self, obs):
        return self.act(obs)


@lru_cache(maxsize=6)
def _detector(path, fingerprint, device):
    return load_detector(path, device).requires_grad_(False).eval()


def build_policy(root, task, actor, vision, device="cpu", camera_stride=2):
    root = Path(root)
    device = select_device(str(device))
    path = (root / vision).resolve()
    detector = _detector(path, digest(path), device)
    prior = Residual.load(root / "configs" / "policies" / (task + ".json"), task)
    planner = make_policy(task, prior, OutlineEstimator(LearnedMasks(detector)))
    return ContactPolicy(planner, detector, actor.to(device), task, camera_stride=camera_stride)


def detector_path(root, meta, override=None):
    root = Path(root)
    path = root / (override if override is not None else meta["vision"])
    if not path.is_file() and override is None:
        # Early runs on a mounted dataset recorded the server-side absolute path.
        parts = PurePosixPath(str(meta["vision"]).replace("\\","/")).parts
        if "outputs" in parts:
            path = root.joinpath(*parts[parts.index("outputs"):])
    if not path.is_file() or digest(path) != meta["vision_sha256"]:
        raise ValueError("Neural contact detector fingerprint mismatch")
    return path


def load_policy(root, path, *, device="cpu", task=None, vision=None):
    root = Path(root)
    actor, meta = load_actor(root / path, task=task, device=select_device(str(device)))
    vision = detector_path(root,meta,vision)
    planner = root / "configs" / "policies" / (meta["task"] + ".json")
    if meta.get("planner_sha256") and digest(planner) != meta["planner_sha256"]:
        raise ValueError("Neural contact coarse planner fingerprint mismatch")
    return build_policy(root, meta["task"], actor, vision, device, camera_stride=meta["camera_stride"])
