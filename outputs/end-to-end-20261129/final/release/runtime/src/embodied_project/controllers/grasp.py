"""Validated metric grasp settings for the pose controller."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GraspConfig:
    tool_point_m: tuple
    hover_m: float
    lift_m: float
    open_rad: float
    closed_rad: float
    phase_steps: tuple
    min_outline_iou: float
    max_wrist_correction_m: float

    def __post_init__(self):
        if len(self.phase_steps) != 4 or any(type(n) != int or n < 2 for n in self.phase_steps):
            raise ValueError("Expected four positive grasp phase durations of at least two steps")
        if np.shape(self.tool_point_m) != (3,) or not np.all(np.isfinite(self.tool_point_m)):
            raise ValueError("Expected a finite 3D grasp point")
        if not (0 < self.hover_m and 0.05 < self.lift_m and self.closed_rad < self.open_rad
                and 0 < self.min_outline_iou <= 1 and self.max_wrist_correction_m > 0):
            raise ValueError("Invalid tabletop grasp settings")
