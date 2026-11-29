"""Apply the same camera mount and RGB effects during simulation and pose playback."""
from functools import lru_cache

import cv2
import numpy as np


def mount_offset(params):
    """Camera-local translation and Z-Y-X rotation, shared by rendering and projection."""
    import sapien

    xyz = np.asarray(params.get("translation_mm", (0, 0, 0))) / 1000
    cr, cp, cy = np.cos(np.deg2rad(params.get("rotation_deg", (0, 0, 0))) / 2)
    sr, sp, sy = np.sin(np.deg2rad(params.get("rotation_deg", (0, 0, 0))) / 2)
    return sapien.Pose(xyz, [cr*cp*cy + sr*sp*sy, sr*cp*cy - cr*sp*sy,
                             cr*sp*cy + sr*cp*sy, cr*cp*sy - sr*sp*cy])


def apply_mounts(env, mounts):
    for name, params in mounts.items():
        camera = env.unwrapped.cameras[name]
        camera.local_pose = camera.local_pose * mount_offset(params)


@lru_cache(maxsize=16)
def _radial_map(width, height, k1):
    # Residual warp on the delivered RGB, centered and normalized by half the long edge.
    u, v = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    x, y = u - (width - 1)/2, v - (height - 1)/2
    delta = k1 * (x*x + y*y) / (max(width, height)/2)**2
    return u + x*delta, v + y*delta


def radial_warp(image, k1, interpolation):
    if not k1:
        return image
    h, w = image.shape[:2]
    return cv2.remap(image, *_radial_map(w, h, k1), interpolation, borderMode=cv2.BORDER_REPLICATE)


def image_observation(obs, effects):
    if not effects or not obs.get("images"):
        return obs
    images = dict(obs["images"])
    for camera, params in effects.items():
        if camera not in images:
            continue
        image = images[camera]
        k1 = params.get("radial_k1", 0)
        image = radial_warp(image, k1, cv2.INTER_LINEAR)
        sigma = params.get("blur_sigma", 0)
        if sigma:
            image = cv2.GaussianBlur(image, (0, 0), sigma)
        gain = np.asarray(params.get("rgb_gain", (1, 1, 1)), dtype=np.float32) * 2**params.get("exposure_ev", 0)
        images[camera] = np.clip(image * gain, 0, 255).astype(np.uint8)
    return {**obs, "images": images}
