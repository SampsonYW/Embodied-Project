"""Configuration and seeded reset distribution for the right-arm Lift task."""

from dataclasses import dataclass

import numpy as np

from embodied_project.rig import LIFT_CELL
from embodied_project.sim.layout import sample_region
from embodied_project.rig import CUBE_HALF_SIZE_M, RIGHT_BASE_XYZ
from embodied_project.sim.settings import ArmPlacement


@dataclass(frozen=True)
class LiftTaskConfig:
    """Task-specific settings for the right-arm Lift benchmark."""

    cube_half_size_m: float = CUBE_HALF_SIZE_M
    # Optional overrides specify center coordinates, including fixed test poses.
    cube_initial_x_m: tuple[float, float] | None = None
    cube_initial_y_m: tuple[float, float] | None = None
    cube_initial_yaw_deg: float = 0.0
    reserve_rotated_footprint: bool = False
    lift_clearance_m: float = 0.05
    success_hold_steps: int = 5
    max_episode_steps: int | None = 200
    right_arm_placement: ArmPlacement = ArmPlacement(RIGHT_BASE_XYZ)

    def __post_init__(self) -> None:
        if not np.isfinite(self.cube_initial_yaw_deg):
            raise ValueError("cube_initial_yaw_deg must be finite")
        if self.cube_half_size_m <= 0:
            raise ValueError("cube_half_size_m must be positive")
        xmin, xmax, ymin, ymax = LIFT_CELL
        inset = self.cube_half_size_m
        if self.cube_initial_x_m is None:
            object.__setattr__(self, "cube_initial_x_m", (xmin + inset, xmax - inset))
        if self.cube_initial_y_m is None:
            object.__setattr__(self, "cube_initial_y_m", (ymin + inset, ymax - inset))
        if self.cube_initial_x_m[0] > self.cube_initial_x_m[1]:
            raise ValueError("cube_initial_x_m must be ordered")
        if self.cube_initial_y_m[0] > self.cube_initial_y_m[1]:
            raise ValueError("cube_initial_y_m must be ordered")
        if self.lift_clearance_m <= 0:
            raise ValueError("lift_clearance_m must be positive")
        if self.success_hold_steps <= 0:
            raise ValueError("success_hold_steps must be positive")
        if self.max_episode_steps is not None and self.max_episode_steps <= 0:
            raise ValueError("max_episode_steps must be positive or None")

    def sample_cube_xy(self, rng: np.random.Generator, region=None) -> np.ndarray:
        low, high = zip(self.cube_initial_x_m, self.cube_initial_y_m)
        legal_bounds = None
        if self.reserve_rotated_footprint or self.cube_initial_yaw_deg:
            xmin, xmax, ymin, ymax = LIFT_CELL
            yaw = np.deg2rad(self.cube_initial_yaw_deg)
            extent = np.sqrt(2) if self.reserve_rotated_footprint else abs(np.cos(yaw)) + abs(np.sin(yaw))
            radius = self.cube_half_size_m * extent
            legal_bounds = ([xmin + radius, ymin + radius], [xmax - radius, ymax - radius])
        return sample_region(rng, low, high, [[0, 0], [1, 1]] if region is None else region,
                             legal_bounds=legal_bounds).astype(np.float32)
