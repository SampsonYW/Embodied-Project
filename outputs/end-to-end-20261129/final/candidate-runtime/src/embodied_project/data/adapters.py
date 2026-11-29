"""Adapt live observations to the same view order and units as training data."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from embodied_project.conventions import ARM_INDEX, CAMERA_INDEX
from embodied_project.tasks import TaskLayout
from .preprocessing import joints


@dataclass(frozen=True)
class JointCalibration:
    """Dataset units = simulator radians * scale + offset, in active joint order."""
    scale: tuple[float, ...]
    offset: tuple[float, ...]

    def __post_init__(self):
        if len(self.scale) not in (6, 12) or np.any(joints(self.scale, len(self.scale)) == 0):
            raise ValueError("Expected 6 or 12 nonzero calibrated scales")
        joints(self.offset, len(self.scale))

    def from_radians(self, values):
        return (joints(values, len(self.scale)) * self.scale + self.offset).astype(np.float32)

    def to_radians(self, values):
        return ((joints(values, len(self.scale)) - self.offset) / self.scale).astype(np.float32)

    @classmethod
    def from_file(cls, path, layout: TaskLayout):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if tuple(data["joint_fields"]) != layout.joint_fields:
            raise ValueError("Calibration joint fields differ from the policy layout")
        result = cls(tuple(data["scale"]), tuple(data["offset"]))
        if len(result.scale) != len(layout.joint_fields):
            raise ValueError("Calibration size differs from the policy layout")
        return result


def course_input(layout: TaskLayout, observation):
    images = {c: observation["images"][layout.course_camera(c)] for c in layout.cameras}
    state = observation["state"]
    if len(layout.arms) == 2 and not all(f"{arm}_arm" in state for arm in layout.arms):
        values = joints(state["arm"], 12)  # requires confirmed left-then-right order
    else:
        values = np.concatenate([joints(state[f"{arm}_arm"], 6) for arm in layout.arms])
    return {"images": images, "state": values, "prompt": observation.get("prompt", "")}


def sim_input(layout: TaskLayout, observation, calibration: JointCalibration):
    if observation["task_id"] != layout.task:
        raise ValueError("The policy task and simulation task differ")
    if not all(observation["arm_control_mask"][ARM_INDEX[a]] for a in layout.arms):
        raise ValueError("Required policy arm is unavailable")
    if not all(observation["camera_mask"][CAMERA_INDEX[c]] for c in layout.cameras):
        raise ValueError("Enable native rendering for all policy cameras")
    images = {c: observation["images"][c] for c in layout.cameras}
    angles = np.concatenate([observation["joint_position"][ARM_INDEX[a]] for a in layout.arms])
    return {"images": images, "state": calibration.from_radians(angles), "prompt": observation.get("prompt", "")}


def sim_action(layout, target, calibration):
    radians = calibration.to_radians(joints(target, len(layout.joint_fields)))
    result = np.zeros((2, 6), dtype=np.float32)
    for row, arm in enumerate(layout.arms):
        result[ARM_INDEX[arm]] = radians[6 * row:6 * (row + 1)]
    return result


def action_at_time(chunk, elapsed_s, fps):
    """Zero-order hold. Request a new chunk once its time span expires."""
    if not np.isfinite(elapsed_s) or not np.isfinite(fps) or elapsed_s < 0 or fps <= 0:
        raise ValueError("Invalid elapsed time or action frequency")
    index = int(np.floor(elapsed_s * fps + 1e-9))
    if index >= len(chunk):
        raise IndexError("Action chunk exhausted")
    return chunk[index]
