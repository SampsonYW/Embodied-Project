"""Camera helpers using SAPIEN's +X-forward camera convention."""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
import sapien
from sapien.pysapien.render import RenderCameraComponent

from embodied_project.sim.layout import TABLE
from embodied_project.sim.settings import SimulationConfig


def front_camera_intrinsics(width: int, height: int) -> tuple[float, float, float, float]:
    """Scale the course's 640 x 480 pinhole calibration to the output resolution."""
    sx, sy = width / 640, height / 480
    return 570.21740069 * sx, 570.1797441 * sy, 327.45975405 * sx, 260.83642155 * sy


def _front_render_intrinsics(width, height):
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
    fx, fy, cx, cy = _front_render_intrinsics(width, height)
    return (rays * [fx, fy] + [cx, cy]).astype(np.float32)


def look_at_pose(
    eye: tuple[float, float, float] | np.ndarray,
    target: tuple[float, float, float] | np.ndarray,
    up: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 1.0),
) -> sapien.Pose:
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
    return sapien.Pose(transform)


def front_camera_pose() -> sapien.Pose:
    """Figure 2 optical center and orientation fitted to the real front_camera.png."""
    eye = np.array([TABLE[0] + 0.260, TABLE[3] - 0.316, 0.407])
    # World directions of the optical axis and image up. See docs/simulation-architecture.md.
    forward = np.array([0.06359316, -0.01202317, -0.99790348])
    image_up = (-0.99781931, 0.01694716, -0.06379198)
    return look_at_pose(eye, eye + forward, up=image_up)


def add_camera(
    scene: sapien.Scene,
    *,
    name: str,
    width: int,
    height: int,
    fovy_rad: float | None = None,
    intrinsics: tuple[float, float, float, float] | None = None,
    near: float = 0.01,
    far: float = 10.0,
    mount=None,
    pose: sapien.Pose | None = None,
) -> RenderCameraComponent:
    """Add a free or link-mounted RGB camera to a scene."""

    if (fovy_rad is None) == (intrinsics is None):
        raise ValueError("Specify either fovy_rad or pinhole intrinsics")
    camera = RenderCameraComponent(width, height)
    camera.name = name
    if intrinsics is not None:
        camera.set_perspective_parameters(near, far, *intrinsics, 0.0)
    else:
        camera.set_fovy(fovy_rad, compute_x=True)
        camera.near = near
        camera.far = far
    pose = pose or sapien.Pose()
    if mount is None:
        entity = sapien.Entity()
        entity.name = f"{name}_mount"
        entity.add_component(camera)
        scene.add_entity(entity)
        entity.set_pose(pose)
    else:
        mount.add_component(camera)
        camera.local_pose = pose
    return camera


def add_front_camera(scene: sapien.Scene, config: SimulationConfig) -> RenderCameraComponent:
    """Create the fixed tabletop camera with calibrated or explicitly overridden optics."""
    width, height = config.image_width, config.image_height
    intrinsics = None
    fovy_rad = None
    if config.front_camera_fov_y_deg is None:
        intrinsics = _front_render_intrinsics(width, height)
    else:
        fovy_rad = np.deg2rad(config.front_camera_fov_y_deg)
    return add_camera(
        scene, name="front", width=width, height=height, pose=front_camera_pose(),
        intrinsics=intrinsics, fovy_rad=fovy_rad, far=100.0,
    )


def add_wrist_camera(
    scene: sapien.Scene, config: SimulationConfig, arm_name: str, mount: sapien.Entity
) -> RenderCameraComponent:
    """Attach the course wrist camera to the robot's camera_link."""
    return add_camera(
        scene, name=f"{arm_name}_wrist", width=config.image_width, height=config.image_height,
        fovy_rad=np.deg2rad(config.wrist_camera_fov_y_deg), mount=mount, far=100.0,
    )


def read_rgb(camera: RenderCameraComponent, sensor_map: np.ndarray | None = None) -> np.ndarray:
    """Read one camera frame as contiguous uint8 RGB in HWC order."""

    camera.take_picture()
    rgba = camera.get_picture("Color")
    rgb = np.clip(rgba[..., :3] * 255.0, 0.0, 255.0).astype(np.uint8)
    if sensor_map is not None:
        return cv2.remap(rgb, sensor_map, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.ascontiguousarray(rgb)

