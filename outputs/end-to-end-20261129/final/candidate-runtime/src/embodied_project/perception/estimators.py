"""Optional perception contract for controllers that consume planar object poses."""
from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np

from embodied_project.plugins import discover
from embodied_project.workspace import PROJECT_ROOT


@dataclass(frozen=True)
class CubeEstimate:
    xy_m: tuple[float, float]
    heading_deg: float
    source: str
    outline_iou: float | None = None


@dataclass(frozen=True)
class PlanarPose:
    xy_m: np.ndarray
    yaw_rad: float


class PoseUnavailable(ValueError):
    """A well-formed camera observation withheld the requested target."""


class PoseEstimator(Protocol):
    cameras: tuple[str, ...]

    def estimate(self, observation, objects: tuple[str, ...], diagnostics: dict) -> dict[str, PlanarPose]: ...


@dataclass(frozen=True)
class EstimatorSpec:
    id: str
    build: Callable[[], PoseEstimator]
    label: str = ""
    description: str = ""
    diagnostics: dict = field(default_factory=dict)


def estimator_spec(name, root=PROJECT_ROOT):
    registry = discover("pose_estimators", EstimatorSpec, root=root)
    if name not in registry:
        raise ValueError(f"Unknown pose estimator: {name}")
    return registry[name]
