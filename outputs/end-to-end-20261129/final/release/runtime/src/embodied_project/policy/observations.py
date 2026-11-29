"""Build policy inputs from the camera streams actually supplied to inference."""
import numpy as np

from embodied_project.conventions import CAMERA_NAMES


def camera_observation(observation, images):
    return dict(observation, images=images, camera_mask=np.array([c in images for c in CAMERA_NAMES], dtype=np.int8))


def state_observation(observation):
    if "images" not in observation:
        return observation
    state = dict(observation)
    del state["images"]
    state["camera_mask"] = np.zeros(len(CAMERA_NAMES), dtype=np.int8)
    return state
