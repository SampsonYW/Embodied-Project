"""Camera calibration and projection math in the SO-101 base/world frame."""
from functools import lru_cache

import cv2
import numpy as np

from embodied_project.rig import TABLE


def front_camera_intrinsics(width: int, height: int) -> tuple[float, float, float, float]:
    """Scale the course's 640 x 480 pinhole calibration to the output resolution."""
    sx, sy = width / 640, height / 480
    return 570.21740069 * sx, 570.1797441 * sy, 327.45975405 * sx, 260.83642155 * sy


def front_render_intrinsics(width, height):
    # Intermediate wide-angle pinhole frame from the course front_camera.py.
    return (width / (2 * np.tan(np.deg2rad(117.12 / 2))),
            height / (2 * np.tan(np.deg2rad(73.63 / 2))), width / 2, height / 2)


@lru_cache(maxsize=4)
def front_sensor_map(width: int, height: int) -> np.ndarray:
    """Map each raw front-sensor pixel to a pixel in the wide render."""
    fx, fy, cx, cy = front_camera_intrinsics(width, height)
    v, u = np.indices((height, width), dtype=np.float64)
    xy = np.stack(((u - cx) / fx, (v - cy) / fy), axis=-1)
    radius = np.linalg.norm(xy, axis=-1, keepdims=True)
    direction = xy / np.maximum(radius, 1e-12)
    dist = np.array([-0.735413911, 0.949258417, 0.000189059234, -0.00200351391, -0.864150312])

    def undistort(points):
        return cv2.undistortPointsIter(
            points.reshape(-1, 1, 2), np.eye(3), dist, None, None,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 1e-10),
        ).reshape(points.shape)

    # The course radial polynomial turns back at large radii. Continue the
    # last reliable ray slope into the corners to avoid folding the image.
    limit = 0.52
    rays = undistort(direction * np.minimum(radius, limit))
    outer = radius[..., 0] > limit
    if outer.any():
        inner_rays = undistort(direction[outer] * (limit - 0.01))
        rays[outer] += (radius[outer] - limit) * (rays[outer] - inner_rays) / 0.01
    fx, fy, cx, cy = front_render_intrinsics(width, height)
    return (rays * [fx, fy] + [cx, cy]).astype(np.float32)


def look_at_matrix(
    eye: tuple[float, float, float] | np.ndarray,
    target: tuple[float, float, float] | np.ndarray,
    up: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """Return a world pose whose local +X axis looks at ``target``."""

    eye_array = np.asarray(eye, dtype=np.float64)
    target_array = np.asarray(target, dtype=np.float64)
    up_array = np.asarray(up, dtype=np.float64)

    forward = target_array - eye_array
    forward_norm = np.linalg.norm(forward)
    if forward_norm < 1e-9:
        raise ValueError("eye and target must be different")
    forward /= forward_norm

    left = np.cross(up_array, forward)
    left_norm = np.linalg.norm(left)
    if left_norm < 1e-9:
        raise ValueError("up vector must not be parallel to the viewing direction")
    left /= left_norm
    camera_up = np.cross(forward, left)

    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = np.column_stack((forward, left, camera_up))
    transform[:3, 3] = eye_array
    return transform


def front_camera_matrix() -> np.ndarray:
    """Figure 2 optical center and orientation fitted to the real front_camera.png."""
    eye = np.array([TABLE[0] + 0.260, TABLE[3] - 0.316, 0.407])
    # World directions of the optical axis and image up. See docs/simulation-architecture.md.
    forward = np.array([0.06359316, -0.01202317, -0.99790348])
    image_up = (-0.99781931, 0.01694716, -0.06379198)
    return look_at_matrix(eye, eye + forward, up=image_up)


def front_pixels_on_plane(pixels, height_m, width=640, height=480):
    """Intersect raw sensor pixel rays with a horizontal plane in world coordinates."""
    pixels = np.asarray(pixels, dtype=int)
    u, v = pixels.T
    mapped = front_sensor_map(width, height)[v, u]
    fx, fy, cx, cy = front_render_intrinsics(width, height)
    rays = np.column_stack((np.ones(len(u)), -(mapped[:, 0] - cx) / fx, -(mapped[:, 1] - cy) / fy))
    pose = front_camera_matrix()
    directions = rays @ pose[:3, :3].T
    return pose[:3, 3] + directions * ((height_m - pose[2, 3]) / directions[:, 2:3])


def wrist_mount_matrix(profile, arm_name, gripper_from_mount):
    """Optical transform relative to the camera link for the chosen mounting profile."""
    if profile == "course":
        return np.eye(4)
    half_turn = np.diag([-1., -1., 1., 1.])
    opposite = np.linalg.inv(gripper_from_mount) @ half_turn @ gripper_from_mount
    pitch, yaw = np.deg2rad({"right": (2.5, -2.9), "left": (6.6, -2.3)}[arm_name])
    forward = (np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch))
    return opposite @ look_at_matrix((0, 0, 0), forward)
