"""Apply the same camera mount and RGB effects during simulation and pose playback."""
from functools import lru_cache

import cv2
import numpy as np


def apply_mounts(env, mounts):
    """Compose local translation and yaw-pitch-roll (Z-Y-X) with nominal optical pose."""
    import sapien

    for name, params in mounts.items():
        camera = env.unwrapped.cameras[name]
        xyz = np.asarray(params.get("translation_mm", (0, 0, 0))) / 1000
        half_angles = np.deg2rad(params.get("rotation_deg", (0, 0, 0))) / 2
        cr, cp, cy = np.cos(half_angles)
        sr, sp, sy = np.sin(half_angles)
        quat = [cr*cp*cy + sr*sp*sy, sr*cp*cy - cr*sp*sy,
                cr*sp*cy + sr*cp*sy, cr*cp*sy - sr*sp*cy]
        pose = sapien.Pose(xyz, quat)
        camera.local_pose = camera.local_pose * pose


@lru_cache(maxsize=16)
def _radial_map(width, height, k1):
    # Residual warp on the delivered RGB, centered and normalized by half the long edge.
    u, v = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    x, y = u - (width - 1)/2, v - (height - 1)/2
    delta = k1 * (x*x + y*y) / (max(width, height)/2)**2
    return u + x*delta, v + y*delta


def image_observation(obs, effects):
    if not effects or not obs.get("images"):
        return obs
    images = dict(obs["images"])
    for camera, params in effects.items():
        if camera not in images:
            continue
        image = images[camera]
        k1 = params.get("radial_k1", 0)
        if k1:
            h, w = image.shape[:2]
            image = cv2.remap(image, *_radial_map(w, h, k1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        sigma = params.get("blur_sigma", 0)
        if sigma:
            image = cv2.GaussianBlur(image, (0, 0), sigma)
        gain = np.asarray(params.get("rgb_gain", (1, 1, 1)), dtype=np.float32) * 2**params.get("exposure_ev", 0)
        images[camera] = np.clip(image * gain, 0, 255).astype(np.uint8)
    return {**obs, "images": images}
