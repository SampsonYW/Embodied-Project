"""Training-only semantic labels aligned to the latest raw front RGB exposure."""
import cv2
import numpy as np

from embodied_project.perception.camera_model import front_sensor_map


def front_cube_labels(env):
    scene = env.unwrapped
    ids = scene.cameras["front"].get_picture("Segmentation")[..., 1]
    labels = np.zeros(ids.shape, dtype=np.uint8)
    for value, name in enumerate(("red_cube", "green_cube"), start=1):
        entity = getattr(scene, name, None)
        if entity is not None:
            labels[ids == entity.per_scene_id] = value
    height, width = ids.shape
    if scene.sim_config.front_camera_fov_y_deg is None:
        return cv2.remap(labels, front_sensor_map(width, height), None, cv2.INTER_NEAREST)
    return labels
