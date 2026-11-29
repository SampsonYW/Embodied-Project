"""Optional metric front-camera XY for the Lift planner."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from embodied_project.perception.estimators import PlanarPose
from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control.contract import rgb_views
from embodied_project.strategies.control.recurrent import select_device
from .model import load_model


@lru_cache(maxsize=4)
def _load_frozen(path, fingerprint, device):
    return load_model(path, device).requires_grad_(False)


class FrontPredictor:
    """One unaligned HWC front RGB exposure to the red cube's world XY in metres."""

    def __init__(self, network, device):
        self.network, self.device = network, device

    @classmethod
    def from_checkpoint(cls, path, device, expected_sha256=None):
        path = Path(path).resolve()
        fingerprint = digest(path)
        if expected_sha256 is not None and expected_sha256 != fingerprint:
            raise ValueError("Metric front-camera checkpoint has changed")
        device = select_device(str(device))
        return cls(_load_frozen(path, fingerprint, device), device)

    @torch.inference_mode()
    def __call__(self, image):
        front = rgb_views(("front",), {"front": image})
        tensor = torch.as_tensor(front, device=self.device)
        return self.network.predict_front(tensor)[0].cpu().numpy()


class FrontXYEstimator:
    """Keep the original contour acceptance and yaw for every new Lift plan."""

    def __init__(self, original, predictor):
        self.original, self.predictor = original, predictor
        self.cameras = original.cameras

    def estimate(self, observation, objects, diagnostics):
        poses = self.original.estimate(observation, objects, diagnostics)
        if "red" not in poses:
            return poses
        red = poses["red"]
        diagnostics["red_outline_xy_m"] = np.asarray(red.xy_m).tolist()
        if self.predictor is None:
            return poses
        xy = np.asarray(self.predictor(observation["images"]["front"]), dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError("Invalid initial front-camera XY prediction")
        diagnostics["red_xy_m"] = xy.tolist()
        return {**poses, "red": PlanarPose(xy, red.yaw_rad)}
