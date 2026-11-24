"""Compatibility imports for the original combined configuration module."""

from embodied_project.sim.settings import (
    DEFAULT_SO101_COLLISION_URDF, DEFAULT_SO101_URDF, PACKAGE_ROOT,
    ArmPlacement, SimulationConfig, SO101Config,
)
from embodied_project.sim.envs.lift.config import LiftTaskConfig

__all__ = [
    "ArmPlacement", "DEFAULT_SO101_COLLISION_URDF", "DEFAULT_SO101_URDF",
    "LiftTaskConfig", "PACKAGE_ROOT", "SO101Config", "SimulationConfig",
]
