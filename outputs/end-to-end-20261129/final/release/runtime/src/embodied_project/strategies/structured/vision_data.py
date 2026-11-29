"""Supervised camera exposures sampled over manipulation trajectories."""
import cv2
import numpy as np

from embodied_project.controllers.demonstrations import DEMOS, demonstration_policy
from embodied_project.sim.camera_effects import apply_mounts, image_observation, radial_warp
from embodied_project.sim.labels import cube_labels
from embodied_project.sim.scenarios import make_environment
from embodied_project.tasks import TASKS
from ..control.contract import IMAGE_HW
from ..control.simulation import sample_case


def collect(tasks, seeds, options, stopped):
    images, labels, views = [], [], []
    for task in tasks:
        duration = sum(row[-1] for row in DEMOS[task].phases)
        for seed in seeds:
            if stopped():
                return None
            rng = np.random.default_rng(seed)
            case = sample_case(task, rng, options["randomization_strength"])
            # The two partitions use disjoint layout seeds as well as independent camera draws.
            with make_environment(task, cameras=True, on_demand=True, scene=case.scene) as env:
                observation, _ = env.reset(seed=int(seed))
                apply_mounts(env, case.mounts)
                policy = demonstration_policy(task)
                end = min(duration, env.unwrapped.max_episode_steps or duration, options["phase_steps"])
                # Sampling across the full trajectory also covers Sort's later left-arm phases.
                samples = min(options["frames_per_scene"], end + 1)
                edges = np.linspace(0, end + 1, samples + 1, dtype=int)
                ticks = rng.integers(edges[:-1], edges[1:])
                cameras = TASKS[task].cameras
                for tick in range(int(ticks[-1]) + 1):
                    if tick in ticks:
                        frames = env.unwrapped.capture_images(cameras)
                        small = {c: cv2.resize(frames[c], IMAGE_HW[::-1], interpolation=cv2.INTER_AREA) for c in cameras}
                        small = image_observation({"images": small}, case.optics)["images"]
                        for camera in cameras:
                            mask = cv2.resize(cube_labels(env, camera), IMAGE_HW[::-1], interpolation=cv2.INTER_NEAREST)
                            k1 = case.optics.get(camera, {}).get("radial_k1", 0)
                            labels.append(radial_warp(mask, k1, cv2.INTER_NEAREST))
                            images.append(small[camera].transpose(2, 0, 1))
                            views.append(camera)
                    if tick < ticks[-1]:
                        observation, _, terminal, truncated, _ = env.step(policy(observation))
                        if terminal or truncated:
                            break
    return np.stack(images), np.stack(labels), np.asarray(views)
