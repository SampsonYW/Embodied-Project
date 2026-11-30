"""Canonical arm, joint and camera ordering shared by simulation and policies."""

from __future__ import annotations

import numpy as np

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
DEFAULT_INITIAL_QPOS_RAD = (0.0, 0.0, 0.0, 0.0, 0.0, 1.0)

NUM_ARMS = len(ARM_NAMES)
JOINTS_PER_ARM = len(JOINT_NAMES)

ARM_INDEX = {name: index for index, name in enumerate(ARM_NAMES)}
CAMERA_INDEX = {name: index for index, name in enumerate(CAMERA_NAMES)}

# Per-joint step bounds for the original contact-motion primitive, in radians.
CONTACT_STEP_LIMIT_RAD = np.array([.035, .045, .045, .05, .07, .22], dtype=np.float32)
