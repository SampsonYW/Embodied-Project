"""Camera helpers using SAPIEN's +X-forward camera convention."""

from __future__ import annotations


import cv2
import numpy as np
import sapien
from sapien.pysapien.render import RenderCameraComponent

from embodied_project.perception.camera_model import (
    front_camera_intrinsics, front_camera_matrix, front_pixels_on_plane, front_render_intrinsics, front_sensor_map,
    look_at_matrix, wrist_mount_matrix,
)
from embodied_project.sim.settings import SimulationConfig


def look_at_pose(eye, target, up=(0.0, 0.0, 1.0)):
    return sapien.Pose(look_at_matrix(eye, target, up))


def front_camera_pose():
    return sapien.Pose(front_camera_matrix())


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
        intrinsics = front_render_intrinsics(width, height)
    else:
        fovy_rad = np.deg2rad(config.front_camera_fov_y_deg)
    return add_camera(
        scene, name="front", width=width, height=height, pose=front_camera_pose(),
        intrinsics=intrinsics, fovy_rad=fovy_rad, far=100.0,
    )


def wrist_camera_pose(
    config: SimulationConfig, arm_name: str, gripper_from_mount: sapien.Pose,
) -> sapien.Pose:
    """Optical pose relative to the URDF camera_link."""
    transform = wrist_mount_matrix(config.wrist_camera_profile, arm_name,
                                  gripper_from_mount.to_transformation_matrix())
    return sapien.Pose(transform)


def add_wrist_camera(
    scene: sapien.Scene, config: SimulationConfig, arm_name: str,
    camera_link: sapien.physx.PhysxArticulationLinkComponent,
) -> RenderCameraComponent:
    """Attach either the reference or EAI optical pose to the same rigid link."""
    joint = camera_link.joint
    gripper_from_mount = joint.pose_in_parent * joint.pose_in_child.inv()
    pose = wrist_camera_pose(config, arm_name, gripper_from_mount)
    return add_camera(
        scene, name=f"{arm_name}_wrist", width=config.image_width, height=config.image_height,
        fovy_rad=np.deg2rad(config.wrist_camera_fov_y_deg), mount=camera_link.entity,
        pose=pose, far=100.0,
    )


def read_rgb(camera: RenderCameraComponent, sensor_map: np.ndarray | None = None) -> np.ndarray:
    """Read one camera frame as contiguous uint8 RGB in HWC order."""

    camera.take_picture()
    rgba = camera.get_picture("Color")
    # Keep the native RGBA buffer contiguous through scaling. Removing alpha first leaves
    # a strided float view. Drop it after the same clipping and truncation instead.
    scaled = rgba * 255.0
    scaled.clip(0.0, 255.0, out=scaled)
    rgb = cv2.cvtColor(scaled.astype(np.uint8), cv2.COLOR_RGBA2RGB)
    if sensor_map is not None:
        return cv2.remap(rgb, sensor_map, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.ascontiguousarray(rgb)

