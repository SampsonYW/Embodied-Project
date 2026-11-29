"""Portable model references and identities for the planner, vision and demonstration prior."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from embodied_project.perception.outline import OutlineEstimator
from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control.recurrent import select_device
from embodied_project.strategies.structured.artifacts import load_actor
from embodied_project.strategies.structured.vision import load_detector
from embodied_project.strategies.tabletop.policy import make_policy
from embodied_project.strategies.tabletop.residual import Residual
from embodied_project.workspace import write_json
from .policy import HybridPolicy, LearnedMasks, WEIGHT_SHAPE


def pin_sources(task, root, vision, imitation):
    paths = {"vision": vision, "imitation": imitation, "planner": f"configs/policies/{task}.json"}
    return {name: {"path": str(path), "sha256": digest(root / path)} for name, path in paths.items()}


@lru_cache(maxsize=4)
def _models(task, root, references, device_name):
    pins = json.loads(references)
    paths = {name: root / pins[name]["path"] for name in ("vision", "imitation", "planner")}
    for name, path in paths.items():
        if digest(path) != pins[name]["sha256"]:
            raise ValueError(f"Hybrid {name} weights differ from training")
    device = select_device(device_name)
    prior, _ = load_actor(paths["imitation"], task, device, vision_sha256=pins["vision"]["sha256"], stage="imitation")
    return load_detector(paths["vision"], device), prior, Residual.load(paths["planner"], task)


def factory(task, root, sources, device, stride):
    detector, prior, base = _models(task, Path(root), json.dumps(sources, sort_keys=True), device)
    def create(weights, front):
        if front not in ("learned", "outline"):
            raise ValueError(f"Unknown front detector {front}")
        estimator = OutlineEstimator(LearnedMasks(detector) if front == "learned" else None)
        return HybridPolicy(make_policy(task, base, estimator), detector, prior, weights, stride)
    return create


def save_model(path, task, sources, weights, front, stride):
    write_json(path, {"format": "local_grasp_v1", "task": task, "sources": sources, "front": front,
                      "camera_stride": stride, "weights": np.asarray(weights).tolist()})


def read_model(path, task):
    data = json.loads(Path(path).read_bytes())
    if data.get("format") != "local_grasp_v1" or data.get("task") != task or np.shape(data["weights"]) != WEIGHT_SHAPE:
        raise ValueError(f"Invalid hybrid model for {task}")
    return data
