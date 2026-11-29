"""Observation and action conventions shared by demonstrations, simulation and deployment."""
from dataclasses import asdict, dataclass
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from embodied_project.conventions import ARM_INDEX, JOINT_NAMES
from embodied_project.rig import SO101_URDF
from embodied_project.tasks import TASKS
from embodied_project.policy.interfaces import COURSE_TASKS


CONTROL_HZ = 20
IMAGE_HW = (96, 128)


@dataclass(frozen=True)
class Contract:
    task: str
    lower: tuple
    upper: tuple
    history: int = 4
    max_delta_rad: float = 0.12

    def __post_init__(self):
        if self.task not in COURSE_TASKS:
            raise ValueError(f"Unsupported joint-control task: {self.task}")
        bounds = np.asarray((self.lower, self.upper))
        if (bounds.shape != (2, 6) or not np.isfinite(bounds).all()
                or np.any(bounds[0] >= bounds[1])):
            raise ValueError("Expected ordered SO-101 joint limits in radians")
        if not 1 <= self.history <= 16 or not np.isfinite(self.max_delta_rad) or self.max_delta_rad <= 0:
            raise ValueError("Invalid history length or joint increment")

    @classmethod
    def nominal(cls, task, **options):
        robot = ET.parse(SO101_URDF).getroot()
        limits = [robot.find(f"joint[@name='{name}']/limit") for name in JOINT_NAMES]
        return cls(task, *(tuple(float(limit.attrib[key]) for limit in limits)
                           for key in ("lower", "upper")), **options)

    @property
    def layout(self):
        return TASKS[self.task]

    @property
    def rows(self):
        return [ARM_INDEX[name] for name in self.layout.arms]

    @property
    def actions(self):
        return len(self.layout.joint_fields)

    @property
    def proprio_size(self):
        return 2 * self.actions + len(COURSE_TASKS)

    def manifest(self):
        return {**asdict(self), "cameras": list(self.layout.cameras),
                "joint_fields": list(self.layout.joint_fields), "image_hw": list(IMAGE_HW),
                "control_hz": CONTROL_HZ, "action_units": "joint_delta_rad_and_absolute_gripper"}

    def active(self, measured):
        values = np.asarray(measured, dtype=np.float32)
        if values.shape != (2, 6) or not np.isfinite(values[self.rows]).all():
            raise ValueError("Expected measured joint angles for active arms in a [2, 6] array")
        return values[self.rows].reshape(-1)

    def proprio(self, measured, previous):
        q = measured.reshape(-1, 6)
        q = 2 * (q - self.lower) / np.subtract(self.upper, self.lower) - 1
        task_id = np.eye(len(COURSE_TASKS), dtype=np.float32)[COURSE_TASKS.index(self.task)]
        return np.concatenate((q.ravel(), previous, task_id)).astype(np.float32)

    def label(self, measured, target):
        """Encode absolute demonstration targets, including at physical joint limits."""
        target = np.clip(target.reshape(-1, 6), self.lower, self.upper)
        command = (target - measured.reshape(-1, 6)) / self.max_delta_rad
        command[:, -1] = 2 * (target[:, -1] - self.lower[-1]) / (self.upper[-1] - self.lower[-1]) - 1
        return np.clip(command.ravel(), -1, 1).astype(np.float32)

    def absolute(self, measured, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (self.actions,) or not np.isfinite(action).all():
            raise ValueError("Expected a finite normalized command for every active joint")
        command = np.clip(action.reshape(-1, 6), -1, 1)
        active = self.active(measured).reshape(-1, 6) + self.max_delta_rad * command
        active[:, -1] = self.lower[-1] + (command[:, -1] + 1) * (self.upper[-1] - self.lower[-1]) / 2
        result = np.array(measured, dtype=np.float32, copy=True)
        result[self.rows] = np.clip(active, self.lower, self.upper)
        return result


def rgb_views(cameras, images):
    views = []
    for camera in cameras:
        if camera not in images:
            raise ValueError(f"Required RGB camera is missing: {camera}")
        frame = np.asarray(images[camera])
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError(f"Expected uint8 HWC RGB from {camera}")
        resized = cv2.resize(frame, IMAGE_HW[::-1], interpolation=cv2.INTER_AREA)
        views.append(resized.transpose(2, 0, 1))
    return np.stack(views)


def rgb_batch(images):
    """Convert a batch of raw HWC exposures to the same uint8 BCHW input as rgb_views."""
    batch = np.asarray(images)
    if batch.ndim != 4 or batch.shape[-1] != 3 or batch.dtype != np.uint8 or not len(batch):
        raise ValueError("Expected one or more uint8 HWC RGB images of the same size")
    if tuple(batch.shape[1:3]) == IMAGE_HW:
        return np.ascontiguousarray(batch.transpose(0, 3, 1, 2))
    return np.stack([rgb_views(("view",), {"view": frame})[0] for frame in batch])


def history_window(items, length):
    """Repeat the first available observation at episode start, identically in all stages."""
    recent = tuple(items)[-length:]
    return (recent[0],) * (length - len(recent)) + recent
