"""Training-only approximation of the detector's image measurements without RGB rendering."""
from itertools import product

import cv2
import numpy as np

from embodied_project.perception.camera_model import front_render_intrinsics, front_sensor_map
from embodied_project.sim.camera_effects import mount_offset, radial_warp
from embodied_project.sim.cameras import front_camera_pose, wrist_camera_pose
from ..control.contract import IMAGE_HW
from .geometry import describe


def transform(points, pose):
    matrix = pose.to_transformation_matrix()
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def silhouette(parts, camera_pose, intrinsics):
    """Rasterize convex silhouettes in depth order, including the two gripper jaws."""
    h, w = IMAGE_HW
    fx, fy, cx, cy = intrinsics
    matrix = camera_pose.to_transformation_matrix()
    polygons = []
    for label, world in parts:
        local = (world - matrix[:3, 3]) @ matrix[:3, :3]
        if local[:, 0].max() <= 0.01:
            continue
        depth = np.maximum(local[:, 0], 0.01)
        uv = np.column_stack((cx - fx*local[:, 1]/depth, cy - fy*local[:, 2]/depth))
        hull = cv2.convexHull(np.rint(uv).astype(np.int32))
        polygons.append((float(depth.mean()), label, hull))
    canvas = np.zeros((h, w), np.uint8)
    for _, label, hull in sorted(polygons, key=lambda part: -part[0]):
        cv2.fillConvexPoly(canvas, hull, label)
    return canvas


class ProjectedSensor:
    def __init__(self, episode):
        env, case = episode.env.unwrapped, episode.case
        self.cubes = episode.cubes
        self.corners = np.array(list(product((-1., 1.), repeat=3))) * env.task_config.cube_half_size_m
        self.cameras = {}
        self.jaws = []
        config = env.sim_config
        h, w = IMAGE_HW
        focal = h / (2 * np.tan(np.deg2rad(config.wrist_camera_fov_y_deg)/2))
        for camera in episode.contract.layout.cameras:
            offset = mount_offset(case.mounts.get(camera, {}))
            k1 = case.optics.get(camera, {}).get("radial_k1", 0)
            if camera == "front":
                self.cameras[camera] = (None, front_camera_pose()*offset, front_render_intrinsics(w, h), k1)
                continue
            arm = camera.removesuffix("_wrist")
            links = {link.name: link for link in env.robots[arm].articulation.links}
            link = links["camera_link"]
            mount = link.joint.pose_in_parent * link.joint.pose_in_child.inv()
            self.cameras[camera] = (link, wrist_camera_pose(config, arm, mount)*offset, (focal, focal, w/2, h/2), k1)
            for name in ("gripper_link", "moving_jaw_so101_v1_link"):
                jaw = links[name]
                for shape in jaw.collision_shapes:
                    vertices = transform(np.asarray(shape.vertices)*shape.scale, shape.local_pose)
                    self.jaws.append((jaw, vertices))

    def measure(self):
        h, w = IMAGE_HW
        parts = [(i, transform(self.corners, cube.get_pose())) for i, cube in enumerate(self.cubes, 1)]
        parts.extend((0, transform(vertices, jaw.entity_pose)) for jaw, vertices in self.jaws)
        slots = []
        for camera, (link, local, intrinsics, k1) in self.cameras.items():
            pose = local if link is None else link.entity_pose * local
            mask = silhouette(parts, pose, intrinsics)
            if camera == "front":
                mask = cv2.remap(mask, front_sensor_map(w, h), None, cv2.INTER_NEAREST)
            slots.append(describe(radial_warp(mask, k1, cv2.INTER_NEAREST)))
        return np.stack(slots)


class SensorError:
    """Episode-local image errors. Delayed samples always come from the same camera and episode."""
    def __init__(self, rng, position_noise, dropout, delay):
        self.rng = rng
        self.sigma, self.dropout, self.delay = position_noise, dropout, delay
        self.previous = None

    def __call__(self, slots):
        out = slots.copy()
        visible = slots[..., -1] > 0
        if self.sigma and visible.any():
            selected = out[visible]
            selected[:, :2] = np.clip(selected[:, :2] + self.rng.normal(0, self.sigma, (len(selected), 2)), -1, 1)
            selected[:, 2:4] = np.clip(selected[:, 2:4] * self.rng.lognormal(0, 3*self.sigma, (len(selected), 2)), 0, 1)
            angle = np.arctan2(selected[:, 5], selected[:, 4]) + self.rng.normal(0, 8*self.sigma, len(selected))
            selected[:, 4:6] = np.column_stack((np.cos(angle), np.sin(angle)))
            selected[:, -1] = self.rng.uniform(0.55, 1, len(selected))
            out[visible] = selected
        out[self.rng.random(visible.shape) < self.dropout] = 0
        current = out.copy()
        if self.previous is not None:
            delayed = self.rng.random(len(out)) < self.delay
            out[delayed] = self.previous[delayed]
        self.previous = current
        return out
