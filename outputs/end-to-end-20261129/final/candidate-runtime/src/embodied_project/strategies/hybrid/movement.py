"""Demonstration-trained contact motions shared by imitation, RL and execution."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from embodied_project.conventions import ARM_INDEX
from embodied_project.perception.outline import OutlineEstimator
from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control.contract import Contract, rgb_views
from embodied_project.strategies.control.recurrent import select_device
from embodied_project.strategies.structured.vision import load_detector
from embodied_project.strategies.tabletop.policy import make_policy
from embodied_project.strategies.tabletop.residual import Residual
from .policy import LearnedMasks, LIMITS_RAD


PHASES = (1, 2, 3, 5, 6)  # descend, close, lift, lower, release
PHASE_NAMES = ("descend", "close", "lift", "lower", "release")
FEATURES = ("intercept", "progress", "midpoint", "skew", "curvature", "nominal_travel",
            "tracking_error", "object_x", "object_y", "object_visible",
            "red_minus_green_x", "red_minus_green_y", "pair_visible")
SHAPE = (len(PHASES), 6, len(FEATURES))
FORMAT = "demonstrated_contact_v2"


def features(progress, travel, tracking, view, arm, task):
    """All joint inputs are relative angles. Missing objects have their own validity bits."""
    t = float(progress)
    obj = view[int(arm == "left")]
    visible = float(obj[-1] > 0)
    pair = float(task == "stack" and view[0, -1] > 0 and view[1, -1] > 0)
    relative = (view[0, :2] - view[1, :2]) * pair
    bump = 4*t*(1-t)
    row = np.array([1., t, bump, bump*(2*t-1), bump*(2*t-1)**2, 0., 0., obj[0]*visible,
                    obj[1]*visible, visible, *relative, pair], dtype=np.float32)
    result = np.tile(row, (6, 1))
    result[:, 5] = np.clip(travel / .5, -3., 3.)
    result[:, 6] = np.clip(tracking / LIMITS_RAD, -3., 3.)
    return result


def correction(weights, inputs):
    return np.clip((weights * inputs).sum(axis=-1), -1., 1.) * LIMITS_RAD


class ContactPolicy:
    def __init__(self, planner, detector, task, weights, stride):
        self.planner, self.detector = planner, detector
        self.contract = Contract.nominal(task)
        self.weights = np.array(weights, dtype=np.float32)
        if self.weights.shape != SHAPE or not np.isfinite(self.weights).all() or stride < 1:
            raise ValueError("Invalid contact movement weights or camera stride")
        self.stride = stride
        self.observe_action = None
        self.reset()

    def reset(self):
        self.planner.reset()
        self.view = self.last_phase = None
        self.diagnostics = self.planner.diagnostics
        self.diagnostics.update(local_updates=0)

    @property
    def required_cameras(self):
        phase = self.planner.motion_phase
        if phase and phase[1] in PHASES:
            arm, index, tick, _ = phase
            if self.last_phase != (arm, index) or tick % self.stride == 0:
                return tuple(dict.fromkeys((*self.planner.required_cameras, arm + "_wrist")))
        return self.planner.required_cameras

    def __call__(self, obs):
        phase = self.planner.motion_phase
        nominal = self.planner(obs)
        if not phase or phase[1] not in PHASES:
            self.last_phase = None
            return nominal
        arm, index, tick, duration = phase
        if self.last_phase != (arm, index) or tick % self.stride == 0:
            self.view = self.detector.measure(rgb_views((arm + "_wrist",), obs["images"]))[0]
        self.last_phase = (arm, index)
        row = ARM_INDEX[arm]
        inputs = features((tick + 1) / duration, self.planner.target - self.planner.start,
                          nominal[row] - obs["joint_position"][row], self.view, arm, self.contract.task)
        command = nominal.copy()
        command[row] = np.clip(nominal[row] + correction(self.weights[PHASES.index(index)], inputs),
                               self.contract.lower, self.contract.upper)
        if self.observe_action is not None:
            self.observe_action(arm, index, inputs, nominal[row], command[row])
        self.diagnostics["local_updates"] += 1
        return command


def sources_for(root, task, vision):
    paths = {"vision": str(vision), "planner": f"configs/policies/{task}.json"}
    return {k: {"path": v, "sha256": digest(root / v)} for k, v in paths.items()}


@lru_cache(maxsize=6)
def _components(root, task, encoded, device):
    sources = json.loads(encoded)
    for ref in sources.values():
        if digest(root / ref["path"]) != ref["sha256"]:
            raise ValueError("Contact model source fingerprint mismatch")
    detector = load_detector(root / sources["vision"]["path"], select_device(device))
    return detector, Residual.load(root / sources["planner"]["path"], task)


def policy_for(root, model, device):
    detector, residual = _components(Path(root), model["task"], json.dumps(model["sources"], sort_keys=True), device)
    planner = make_policy(model["task"], residual, OutlineEstimator(LearnedMasks(detector)))
    return ContactPolicy(planner, detector, model["task"], model["weights"], model["camera_stride"])


def model_data(task, sources, weights, stride, stage, *, parent_sha256=None):
    return dict(format=FORMAT, task=task, sources=sources, weights=np.asarray(weights).tolist(),
                features=FEATURES, phases=PHASE_NAMES, camera_stride=stride, stage=stage,
                parent_sha256=parent_sha256)


def load_movement(path, task):
    data = json.loads(Path(path).read_bytes())
    if (data.get("format") != FORMAT or data.get("task") != task or tuple(data.get("features", ())) != FEATURES
            or tuple(data.get("phases", ())) != PHASE_NAMES or np.shape(data["weights"]) != SHAPE
            or not np.isfinite(data["weights"]).all()):
        raise ValueError(f"Invalid demonstrated contact model for {task}")
    return data
