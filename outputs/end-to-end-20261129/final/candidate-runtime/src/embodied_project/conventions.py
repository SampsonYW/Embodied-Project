"""Canonical arm, joint and camera ordering shared by simulation and policies."""

from __future__ import annotations

ARM_NAMES = ("left", "right")
JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
CAMERA_NAMES = ("front", "left_wrist", "right_wrist")

DEFAULT_ACTION_NOISE_STD_RAD = 0.003

NUM_ARMS = len(ARM_NAMES)
JOINTS_PER_ARM = len(JOINT_NAMES)

ARM_INDEX = {name: index for index, name in enumerate(ARM_NAMES)}
CAMERA_INDEX = {name: index for index, name in enumerate(CAMERA_NAMES)}

