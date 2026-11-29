"""Right-arm Lift benchmark built on the reusable SO-101 environment."""

from __future__ import annotations

from typing import Any

import numpy as np

from embodied_project.sim.envs.base import BaseSO101Env
from embodied_project.sim.scene.cubes import build_cube, reset_cube
from .config import LiftTaskConfig


class LiftEnv(BaseSO101Env):
    """Lift a 3 cm red cube at least 5 cm clear of the tabletop."""

    config_type = LiftTaskConfig
    task_id = "lift"
    prompt = "Lift the red cube at least 5 centimeters above the table."

    def _load_task_assets(self) -> None:
        self.red_cube, self._red_cube_body = build_cube(
            self.scene, "red", self.task_config.cube_half_size_m, self.sim_config.enable_rendering
        )

        links = {link.name: link for link in self.robots["right"].articulation.links}
        # Pad landmarks in the respective URDF frames, also visible in the wrist camera.
        self._pads = (
            (links["gripper_link"], [-0.009489, 0.003824, -0.100844, 1]),
            (links["moving_jaw_so101_v1_link"], [-0.012036, -0.075484, 0.014193, 1]),
        )

    def _reset_task(self, region=None) -> None:
        config = self.task_config
        cube_xy = config.sample_cube_xy(self.np_random, region)
        reset_cube(self.red_cube, self._red_cube_body, cube_xy, config.cube_half_size_m,
                   yaw_deg=config.cube_initial_yaw_deg)
        self._success_streak = 0
        self._min_gripper_distance = np.inf
        self._max_contacting_fingers = 0
        self._two_finger_lift_streak = self._max_two_finger_lift_streak = 0

    def _finger_contacts(self):
        touching = set()
        for contact in self.scene.get_contacts():
            bodies = contact.bodies
            if self._red_cube_body not in bodies:
                continue
            for link, _ in self._pads:
                if link in bodies and any(np.linalg.norm(p.impulse) > 1e-8 for p in contact.points):
                    touching.add(link.name)
        return len(touching)

    def _evaluate_task(self) -> dict[str, Any]:
        pose = self.red_cube.get_pose()
        cube_position = np.asarray(pose.p, dtype=np.float32)
        # Project all three local half-axes onto world Z to find the lowest corner.
        vertical_extent = self.task_config.cube_half_size_m * np.abs(
            pose.to_transformation_matrix()[2, :3]
        ).sum()
        cube_bottom_height = float(cube_position[2] - vertical_extent)
        pads = np.array([(link.entity_pose.to_transformation_matrix() @ point)[:3] for link, point in self._pads])
        distance = float(np.linalg.norm(pads.mean(axis=0) - cube_position))
        self._min_gripper_distance = min(self._min_gripper_distance, distance)
        fingers = self._finger_contacts()
        self._max_contacting_fingers = max(self._max_contacting_fingers, fingers)
        lifted_now = cube_bottom_height >= self.task_config.lift_clearance_m
        self._two_finger_lift_streak = self._two_finger_lift_streak + 1 if lifted_now and fingers == 2 else 0
        self._max_two_finger_lift_streak = max(self._max_two_finger_lift_streak, self._two_finger_lift_streak)
        if lifted_now:
            self._success_streak += 1
        else:
            self._success_streak = 0
        success = self._success_streak >= self.task_config.success_hold_steps
        return {
            "min_pad_midpoint_to_cube_center_m": self._min_gripper_distance,
            "max_simultaneous_contacting_fingers": self._max_contacting_fingers,
            "max_two_finger_lift_streak": self._max_two_finger_lift_streak,
            "success": success,
            "lifted_now": lifted_now,
            "success_streak": self._success_streak,
            "cube_position_world_m": cube_position,
            "cube_bottom_height_m": cube_bottom_height,
            "required_clearance_m": self.task_config.lift_clearance_m,
        }
