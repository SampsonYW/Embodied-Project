from __future__ import annotations

import gymnasium as gym
import numpy as np

from embodied_project.sim.cameras import (
    front_camera_intrinsics, front_camera_pose, front_sensor_map, look_at_pose, wrist_camera_pose,
)
from embodied_project.sim.settings import SimulationConfig


def test_look_at_pose_points_local_x_at_target() -> None:
    eye = np.array([1.0, 0.0, 1.0])
    target = np.array([0.0, 0.0, 0.0])
    pose = look_at_pose(eye, target)
    transform = pose.to_transformation_matrix()
    expected_forward = (target - eye) / np.linalg.norm(target - eye)
    np.testing.assert_allclose(transform[:3, 0], expected_forward, atol=1e-6)
    np.testing.assert_allclose(transform[:3, 3], eye, atol=1e-6)


def test_front_camera_projects_table_markings_onto_course_photo() -> None:
    # First four tape centers were used to fit orientation. The outer corner was held out.
    world_xy = [(0.135, -0.087), (0.135, 0.087), (0.317, -0.087), (0.317, 0.087),
                (0.317, -0.271)]
    observed_uv = np.array([(231, 91), (468, 89), (236, 342), (474, 339), (45, 327)])
    points = np.column_stack([world_xy, np.zeros(len(world_xy))])
    pose = front_camera_pose().to_transformation_matrix()
    depth, left, up = ((points - pose[:3, 3]) @ pose[:3, :3]).T
    assert np.all(depth > 0)
    x, y = -left / depth, -up / depth

    # Compare in raw photo pixels using the course's OpenCV distortion model.
    k1, k2, p1, p2, k3 = -0.735413911, 0.949258417, 0.000189059234, -0.00200351391, -0.864150312
    r2 = x*x + y*y
    radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    xd = x * radial + 2*p1*x*y + p2*(r2 + 2*x*x)
    yd = y * radial + p1*(r2 + 2*y*y) + 2*p2*x*y
    fx, fy, cx, cy = front_camera_intrinsics(640, 480)
    predicted_uv = np.column_stack([fx*xd + cx, fy*yd + cy])
    error_px = np.linalg.norm(predicted_uv - observed_uv, axis=1)
    assert error_px[:4].max() < 11
    assert error_px[4] < 6

    # The actual raw-image remap must sample the wide render at those rays.
    u, v = predicted_uv.round().astype(int).T
    source = front_sensor_map(640, 480)
    source_uv = np.column_stack([320 + x * 320 / np.tan(np.deg2rad(117.12 / 2)),
                                 240 + y * 240 / np.tan(np.deg2rad(73.63 / 2))])
    np.testing.assert_allclose(source[v, u], source_uv, atol=1)


def test_front_sensor_edges_stay_in_frame_without_folding():
    for width, height in [(640, 480), (320, 240), (160, 96)]:
        source = front_sensor_map(width, height)
        assert source.shape == (height, width, 2)
        assert np.all(source >= 0) and np.all(source <= [width - 1, height - 1])
        assert np.all(np.diff(source[..., 0], axis=1) > 0)
        assert np.all(np.diff(source[..., 1], axis=0) > 0)


def test_wrist_pose_projects_fixed_and_moving_fingers_like_eai():
    # Points on the two visual finger pads, expressed in their own URDF frames.
    landmarks = {
        "gripper_link": [-0.009489, 0.003824, -0.100844, 1],
        "moving_jaw_so101_v1_link": [-0.012036, -0.075484, 0.014193, 1],
    }
    config = SimulationConfig()
    f = 240 / np.tan(np.deg2rad(config.wrist_camera_fov_y_deg / 2))
    with gym.make("SO101Sort-v0") as env:
        env.reset(seed=0)
        for arm, robot in env.unwrapped.robots.items():
            links = {link.name: link for link in robot.articulation.get_links()}
            mount = links["camera_link"]
            relative = links["gripper_link"].entity_pose.inv() * mount.entity_pose
            local = wrist_camera_pose(config, arm, relative)
            course = wrist_camera_pose(SimulationConfig(wrist_camera_profile="course"), arm, relative)
            np.testing.assert_allclose(course.to_transformation_matrix(), np.eye(4), atol=1e-6)
            moving_x = []
            for opening in (-0.10, 0.0):
                robot.reset([0.2, -0.1, 0.4, 1.2, 0.1, opening])
                view = (mount.entity_pose * local).inv()
                uv = {}
                for name, point in landmarks.items():
                    forward, left, up, _ = (view * links[name].entity_pose).to_transformation_matrix() @ point
                    assert forward > 0
                    uv[name] = np.array([320, 240]) - f * np.array([left, up]) / forward
                # Left-wrist footage shows the fixed fingertip higher in the frame.
                expected = (193, 378) if arm == "left" else (185, 419)
                np.testing.assert_allclose(uv["gripper_link"], expected, atol=4)
                moving_x.append(uv["moving_jaw_so101_v1_link"][0])
            assert moving_x[1] - moving_x[0] > 75

