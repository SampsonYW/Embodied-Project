"""A bounded Cartesian correction conditioned on grasp location in the arm frame."""
import json
from pathlib import Path

import numpy as np
from .settings import DEFAULT_ESTIMATOR


PRIORS = {"lift": "lift-cartesian-board-v1", "stack": "stack-demonstration-board-v1", "sort": "sort-cartesian-board-v1"}


class Residual:
    shape = (2, 3, 3)  # pick/place, radial/tangential/vertical, affine input
    limit_m = np.array([0.012, 0.012, 0.009])

    def __init__(self, weights=None, *, estimator=DEFAULT_ESTIMATOR):
        self.estimator = estimator
        self.weights = np.zeros(self.shape) if weights is None else np.array(weights, dtype=float)
        if self.weights.shape != self.shape or not np.isfinite(self.weights).all():
            raise ValueError(f"Expected finite residual weights of shape {self.shape}")

    def offset(self, xy, base, *, placing):
        radial = np.asarray(xy) - np.asarray(base)[:2]
        radius = np.linalg.norm(radial)
        radial = radial / max(radius, 1e-6)
        features = [1., np.clip((radius - 0.23) / 0.09, -2, 2), radial[1]]
        along, across, dz = self.limit_m * np.tanh(self.weights[int(placing)] @ features)
        return np.array([along * radial[0] - across * radial[1], along * radial[1] + across * radial[0], dz])

    def save(self, path, task):
        Path(path).write_text(json.dumps({"format": 1, "task": task, "prior": PRIORS[task], "estimator": self.estimator, "weights": self.weights.tolist()},
                                         indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path, task):
        model = json.loads(Path(path).read_bytes())
        if model["format"] != 1 or model["task"] != task or model["prior"] != PRIORS[task]:
            raise ValueError(f"Expected tabletop residual for {task}")
        return cls(model["weights"], estimator=model.get("estimator", DEFAULT_ESTIMATOR))
