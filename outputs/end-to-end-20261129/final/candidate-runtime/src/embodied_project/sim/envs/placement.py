"""Shared reset, support-contact and settling checks for two-block tasks."""
from dataclasses import dataclass

import numpy as np

from embodied_project.sim.envs.base import BaseSO101Env
from embodied_project.sim.layout import sample_region
from embodied_project.sim.scene.cubes import build_cube, reset_cube
from embodied_project.rig import CUBE_HALF_SIZE_M, RIGHT_BASE_XYZ
from embodied_project.sim.settings import ArmPlacement


@dataclass(frozen=True)
class PlacementConfig:
    max_episode_steps: int | None = 400
    success_hold_steps: int = 8
    cube_half_size_m: float = CUBE_HALF_SIZE_M
    cube_initial_yaw_deg: float = 0.0
    green_initial_yaw_deg: float = 0.0
    reserve_rotated_footprint: bool = False
    right_arm_placement: ArmPlacement = ArmPlacement(RIGHT_BASE_XYZ)

    def __post_init__(self):
        if not np.isfinite((self.cube_initial_yaw_deg, self.green_initial_yaw_deg)).all():
            raise ValueError("Cube headings must be finite")
        if self.max_episode_steps is not None and self.max_episode_steps < 1:
            raise ValueError("max_episode_steps must be positive or None")
        if self.success_hold_steps < 1 or self.cube_half_size_m <= 0:
            raise ValueError("Hold duration and cube size must be positive")


class PlacementEnv(BaseSO101Env):
    requires_settled_release = True

    def __init__(self, *, task_config=None, **kwargs):
        task_config = task_config or self.config_type()
        xmin, xmax, ymin, ymax = self.start_cell
        spans = (xmax - xmin, ymax - ymin)
        side = 2 * max(self._radii(task_config))
        if not (side <= min(spans) and 2 * side + 0.002 < max(spans)):
            raise ValueError("The start cell must fit two separated cubes")
        super().__init__(task_config=task_config, **kwargs)

    def _load_task_assets(self):
        args = self.task_config.cube_half_size_m, self.sim_config.enable_rendering
        self.red_cube, self.red_body = build_cube(self.scene, "red", *args)
        self.green_cube, self.green_body = build_cube(self.scene, "green", *args)

    @staticmethod
    def _radii(config):
        angles = np.deg2rad([config.cube_initial_yaw_deg, config.green_initial_yaw_deg])
        factors = np.full(2, np.sqrt(2.)) if config.reserve_rotated_footprint else np.abs(np.cos(angles)) + np.abs(np.sin(angles))
        return config.cube_half_size_m * factors

    def _reset_task(self, region=None):
        xmin, xmax, ymin, ymax = self.start_cell
        half = self.task_config.cube_half_size_m
        red_r, green_r = self._radii(self.task_config)
        near, far = np.array([xmin, ymin]), np.array([xmax, ymax])
        red_low, red_high = near + red_r, far - red_r
        green_low, green_high = near + green_r, far - green_r
        for _ in range(10000):
            red = self.np_random.uniform(red_low, red_high) if region is None else sample_region(self.np_random, red_low, red_high, region)
            green = self.np_random.uniform(green_low, green_high)
            if np.max(np.abs(red - green)) > red_r + green_r + 0.002:
                break
        else:
            raise ValueError("No separated two-cube layout fits this spawn region")
        reset_cube(self.red_cube, self.red_body, red, half, yaw_deg=self.task_config.cube_initial_yaw_deg)
        reset_cube(self.green_cube, self.green_body, green, half, yaw_deg=self.task_config.green_initial_yaw_deg)
        self._success_streak = 0

    def _in_cell(self, transform, bounds):
        extent = self.task_config.cube_half_size_m * np.abs(transform[:2, :3]).sum(axis=1)
        x, y = transform[:2, 3]
        xmin, xmax, ymin, ymax = bounds
        return (xmin <= x - extent[0] and x + extent[0] <= xmax and
                ymin <= y - extent[1] and y + extent[1] <= ymax)

    def _evaluate_task(self):
        red = self.red_cube.get_pose().to_transformation_matrix()
        green = self.green_cube.get_pose().to_transformation_matrix()
        contacts = set()
        held = False
        for contact in self.scene.get_contacts():
            if not any(np.linalg.norm(p.impulse) > 1e-8 for p in contact.points):
                continue
            a, b = contact.bodies
            contacts.add(frozenset((a.entity, b.entity)))
            for block, other in ((a, b), (b, a)):
                if block in (self.red_body, self.green_body) and other.entity not in (
                    self.tabletop.ground, self.red_cube, self.green_cube
                ):
                    held = True
        stable = all(np.linalg.norm(body.linear_velocity) < 0.02 and
                     np.linalg.norm(body.angular_velocity) < 0.5
                     for body in (self.red_body, self.green_body))
        placed, metrics = self._placement(red, green, contacts)
        qualifies = placed and (not self.requires_settled_release or (stable and not held))
        self._success_streak = self._success_streak + 1 if qualifies else 0
        return dict(metrics, success=self._success_streak >= self.task_config.success_hold_steps,
                    success_streak=self._success_streak, stable=stable, robot_contact=held,
                    red_position_m=red[:3, 3].copy(), green_position_m=green[:3, 3].copy())
