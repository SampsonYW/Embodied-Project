"""Right-arm Lift benchmark built on the reusable SO-101 environment."""

from __future__ import annotations

from typing import Any

import numpy as np
import sapien

from embodied_project.sim.settings import SO101Config, SimulationConfig
from .config import LiftTaskConfig
from embodied_project.sim.envs.base import BaseSO101Env


class LiftEnv(BaseSO101Env):
    """Lift a 3 cm red cube at least 5 cm clear of the tabletop."""

    def __init__(
        self,
        *,
        task_config: LiftTaskConfig | None = None,
        sim_config: SimulationConfig | None = None,
        robot_config: SO101Config | None = None,
        render_mode: str | None = None,
    ) -> None:
        self.task_config = task_config or LiftTaskConfig()
        self._success_streak = 0
        super().__init__(
            sim_config=sim_config,
            robot_config=robot_config,
            render_mode=render_mode,
        )

    @property
    def task_id(self) -> str:
        return self.task_config.task_id

    @property
    def prompt(self) -> str:
        return self.task_config.prompt

    @property
    def arm_control_mask(self) -> np.ndarray:
        return np.array([False, True], dtype=bool)

    @property
    def max_episode_steps(self) -> int | None:
        return self.task_config.max_episode_steps

    def _load_robots(self) -> None:
        self._add_robot("right", self.task_config.right_arm_placement)

    def _load_task_assets(self) -> None:
        half_size = self.task_config.cube_half_size_m
        builder = self.scene.create_actor_builder()
        cube_material = sapien.physx.PhysxMaterial(1.0, 0.85, 0.0)
        builder.add_box_collision(half_size=[half_size] * 3, material=cube_material)
        if self.sim_config.enable_rendering:
            material = sapien.render.RenderMaterial()
            material.base_color = np.array(
                [0.9, 0.05, 0.04, 1.0], dtype=np.float32
            )
            material.roughness = 0.65
            builder.add_box_visual(half_size=[half_size] * 3, material=material)
        self.red_cube = builder.build(name="red_cube")
        self._red_cube_body = self.red_cube.find_component_by_type(
            sapien.physx.PhysxRigidDynamicComponent
        )
        if self._red_cube_body is None:
            raise RuntimeError("Red cube is missing its dynamic rigid-body component")
        # A small contact margin suits a 30 mm cube between two fingertips.
        self._red_cube_body.collision_shapes[0].contact_offset = 0.001

    def _reset_task(self) -> None:
        cube_xy = self.task_config.sample_cube_xy(self.np_random)
        cube_z = self.task_config.cube_half_size_m
        self.red_cube.set_pose(sapien.Pose(p=[cube_xy[0], cube_xy[1], cube_z]))
        self._red_cube_body.set_linear_velocity([0.0, 0.0, 0.0])
        self._red_cube_body.set_angular_velocity([0.0, 0.0, 0.0])
        self._success_streak = 0

    def _evaluate_task(self) -> dict[str, Any]:
        pose = self.red_cube.get_pose()
        cube_position = np.asarray(pose.p, dtype=np.float32)
        # Project all three local half-axes onto world Z to find the lowest corner.
        vertical_extent = self.task_config.cube_half_size_m * np.abs(
            pose.to_transformation_matrix()[2, :3]
        ).sum()
        cube_bottom_height = float(cube_position[2] - vertical_extent)
        lifted_now = cube_bottom_height >= self.task_config.lift_clearance_m
        if lifted_now:
            self._success_streak += 1
        else:
            self._success_streak = 0
        success = self._success_streak >= self.task_config.success_hold_steps
        return {
            "success": success,
            "lifted_now": lifted_now,
            "success_streak": self._success_streak,
            "cube_position_world_m": cube_position,
            "cube_bottom_height_m": cube_bottom_height,
            "required_clearance_m": self.task_config.lift_clearance_m,
        }
