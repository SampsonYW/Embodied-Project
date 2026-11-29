"""Native course resets with optional full-strength, camera-only perturbations."""

import json

import numpy as np

from embodied_project.sim.training_episode import sample_case


def scene_record(task, seed, condition):
    """Return the per-camera mounts and RGB effects. Reset the native environment directly with seed."""
    if condition not in ("normal", "strong"):
        raise ValueError("Expected a normal or strong camera condition")
    name = "baseline" if condition == "normal" else "strong_observation"
    effects = dict(name=name, scene={}, mounts={}, images={}, robot=dict(action_noise_std_rad=0.))
    if condition == "strong":
        sample = sample_case(task, np.random.default_rng(seed), 1.)
        camera = json.loads(json.dumps({"mounts":sample.mounts, "images":sample.optics},
                                      default=lambda a: np.asarray(a).tolist()))
        effects.update(camera)
    return effects
