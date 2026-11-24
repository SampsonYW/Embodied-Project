"""Configuration and seeded reset distribution for the right-arm Lift task."""

from dataclasses import dataclass

import numpy as np

from embodied_project.sim.layout import LIFT_CELL
from embodied_project.sim.settings import ArmPlacement


@dataclass(frozen=True)
class LiftTaskConfig:
    """Task-specific settings for the right-arm Lift benchmark."""

    task_id: str = "lift"
    prompt: str = "Lift the red cube at least 5 centimeters above the table."
    cube_half_size_m: float = 0.015
    # Optional overrides specify center coordinates, including fixed test poses.
    cube_initial_x_m: tuple[float, float] | None = None
    cube_initial_y_m: tuple[float, float] | None = None
    lift_clearance_m: float = 0.05
    success_hold_steps: int = 5
    max_episode_steps: int | None = 200
    right_arm_placement: ArmPlacement = ArmPlacement(position_m=(0.0, -0.18, 0.0))

    def __post_init__(self) -> None:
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

    def sample_cube_xy(self, rng: np.random.Generator) -> np.ndarray:
        return np.array(
            [
                rng.uniform(*self.cube_initial_x_m),
                rng.uniform(*self.cube_initial_y_m),
            ],
            dtype=np.float32,
        )
