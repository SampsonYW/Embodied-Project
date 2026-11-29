"""Configuration objects for shared simulation and robot settings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from embodied_project.workspace import PROJECT_ROOT
from embodied_project.rig import SO101_URDF

DEFAULT_SO101_COLLISION_URDF = (
    PROJECT_ROOT / "assets" / "robots" / "so101" / "so101_collision.urdf"
)


@dataclass(frozen=True)
class SimulationConfig:
    """Settings that are shared by every task environment."""

    sim_hz: int = 240
    control_hz: int = 20
    image_width: int = 640
    image_height: int = 480
    # None uses the measured front-camera intrinsics from the course handout.
    front_camera_fov_y_deg: float | None = None
    wrist_camera_fov_y_deg: float = 50.0
    settle_steps: int = 24
    enable_rendering: bool = False
    wrist_camera_profile: Literal["eai", "course"] = "eai"
    state_only: bool = False

    def __post_init__(self) -> None:
        if self.sim_hz <= 0 or self.control_hz <= 0:
            raise ValueError("sim_hz and control_hz must be positive")
        if self.sim_hz % self.control_hz != 0:
            raise ValueError("sim_hz must be divisible by control_hz")
        if self.image_width <= 0 or self.image_height <= 0:
            raise ValueError("image dimensions must be positive")
        if self.settle_steps < 0:
            raise ValueError("settle_steps must be non-negative")
        if self.wrist_camera_profile not in ("eai", "course"):
            raise ValueError("wrist_camera_profile must be 'eai' or 'course'")

    @property
    def sim_dt_s(self) -> float:
        return 1.0 / self.sim_hz

    @property
    def control_dt_s(self) -> float:
        return 1.0 / self.control_hz

    @property
    def sim_steps_per_control(self) -> int:
        return self.sim_hz // self.control_hz


@dataclass(frozen=True)
class SO101Config:
    """Robot asset, placement and joint-controller settings."""

    urdf_path: Path = SO101_URDF
    collision_urdf_path: Path = DEFAULT_SO101_COLLISION_URDF
    initial_qpos: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    stiffness: tuple[float, ...] = (45.0, 45.0, 35.0, 25.0, 18.0, 12.0)
    damping: tuple[float, ...] = (4.5, 4.5, 3.5, 2.5, 1.8, 1.2)
    force_limit: tuple[float, ...] = (10.0, 10.0, 10.0, 8.0, 6.0, 5.0)

    def __post_init__(self) -> None:
        for name in ("initial_qpos", "stiffness", "damping", "force_limit"):
            values = getattr(self, name)
            if len(values) != 6:
                raise ValueError(f"{name} must contain exactly 6 values")


@dataclass(frozen=True)
class ArmPlacement:
    """One SO-101 base pose in the canonical world frame."""

    position_m: tuple[float, float, float]
    orientation_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
