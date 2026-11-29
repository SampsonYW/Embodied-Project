"""Task-independent Gymnasium environment for SO-101 tabletop tasks."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
import string
from typing import Any

import gymnasium as gym
import numpy as np
import sapien

from embodied_project.sim.cameras import front_sensor_map, read_rgb
from embodied_project.sim.settings import ArmPlacement, SO101Config, SimulationConfig
from embodied_project.conventions import ARM_INDEX, ARM_NAMES, CAMERA_NAMES, JOINTS_PER_ARM, NUM_ARMS
from embodied_project.sim.robot import SO101Robot
from embodied_project.sim.scene import TabletopScene
from embodied_project.tasks import TASKS


class BaseSO101Env(gym.Env, ABC):
    """Common simulation lifecycle for registered tabletop tasks."""

    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 20}

    def __init__(
        self,
        *,
        task_config=None,
        sim_config: SimulationConfig | None = None,
        robot_config: SO101Config | None = None,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if render_mode not in (None, "rgb_array", "human"):
            raise ValueError(f"Unsupported render_mode: {render_mode}")

        self.task_config = task_config or self.config_type()
        self._success_streak = 0
        self.sim_config = sim_config or SimulationConfig()
        self.robot_config = robot_config or SO101Config()
        self.render_mode = render_mode
        self.metadata = dict(self.metadata, render_fps=self.sim_config.control_hz)

        systems = [sapien.physx.PhysxCpuSystem()]
        if self.sim_config.enable_rendering:
            systems.append(sapien.render.RenderSystem())
        self.scene = sapien.Scene(systems)
        self.scene.set_timestep(self.sim_config.sim_dt_s)
        self.tabletop = TabletopScene(self.scene, self.sim_config)
        self.robots: dict[str, SO101Robot] = {}
        self.cameras = {}
        self._sensor_maps = {}
        if self.tabletop.front_camera is not None:
            self.cameras["front"] = self.tabletop.front_camera
            if self.sim_config.front_camera_fov_y_deg is None:
                self._sensor_maps["front"] = front_sensor_map(
                    self.sim_config.image_width, self.sim_config.image_height
                )
        self._viewer = None
        self._elapsed_steps = 0
        self._sim_time_s = 0.0

        self._load_robots()
        self._load_task_assets()
        self._image_names = () if self.sim_config.state_only else CAMERA_NAMES
        self._build_spaces()

    def _load_robots(self) -> None:
        # Retain right-then-left loading order for seeded two-arm simulations.
        for arm in reversed(TASKS[self.task_id].arms):
            self._add_robot(arm, getattr(self.task_config, f"{arm}_arm_placement"))

    def _add_robot(self, name: str, placement: ArmPlacement) -> None:
        robot = SO101Robot(
            self.scene,
            name=name,
            config=self.robot_config,
            sim_config=self.sim_config,
            root_pose=sapien.Pose(p=placement.position_m, q=placement.orientation_wxyz),
        )
        self.robots[name] = robot
        if robot.wrist_camera is not None:
            self.cameras[f"{name}_wrist"] = robot.wrist_camera

    @abstractmethod
    def _load_task_assets(self) -> None:
        """Load task-specific dynamic and static actors."""

    @abstractmethod
    def _reset_task(self, region=None) -> None:
        """Reset task-specific actors using ``self.np_random``."""

    @abstractmethod
    def _evaluate_task(self) -> Mapping[str, Any]:
        """Return task metrics including a boolean ``success`` field."""

    @property
    @abstractmethod
    def task_id(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def prompt(self) -> str:
        raise NotImplementedError

    @property
    def arm_control_mask(self) -> np.ndarray:
        return np.asarray([arm in self.robots for arm in ARM_NAMES], dtype=bool)

    @property
    def max_episode_steps(self) -> int | None:
        return self.task_config.max_episode_steps

    def _build_spaces(self) -> None:
        height = self.sim_config.image_height
        width = self.sim_config.image_width
        camera_spaces = {}
        if self._image_names:
            image_space = gym.spaces.Box(0, 255, shape=(height, width, 3), dtype=np.uint8)
            camera_spaces["images"] = gym.spaces.Dict({name: image_space for name in self._image_names})
        # The absent arm retains the same SO-101 action space as the installed arm.
        installed_robot = next(iter(self.robots.values()))
        joint_limits = np.stack([
            self.robots.get(name, installed_robot).joint_limits for name in ARM_NAMES
        ])
        self.action_space = gym.spaces.Box(
            low=joint_limits[:, :, 0],
            high=joint_limits[:, :, 1],
            dtype=np.float32,
        )
        self.observation_space = gym.spaces.Dict(
            {
                "timestamp_s": gym.spaces.Box(0.0, np.inf, shape=(), dtype=np.float64),
                **camera_spaces,
                "camera_mask": gym.spaces.MultiBinary(len(CAMERA_NAMES)),
                "joint_position": gym.spaces.Box(
                    low=joint_limits[:, :, 0],
                    high=joint_limits[:, :, 1],
                    dtype=np.float32,
                ),
                "arm_present_mask": gym.spaces.MultiBinary(NUM_ARMS),
                "arm_control_mask": gym.spaces.MultiBinary(NUM_ARMS),
                "task_id": gym.spaces.Text(
                    min_length=1, max_length=64, charset=string.printable
                ),
                "prompt": gym.spaces.Text(
                    min_length=1, max_length=512, charset=string.printable
                ),
            }
        )

    def _simulate(self, steps: int) -> None:
        for _ in range(steps):
            for robot in self.robots.values():
                robot.apply_passive_force()
            self.scene.step()
            self._sim_time_s += self.sim_config.sim_dt_s

    def _apply_action(self, action: np.ndarray) -> np.ndarray:
        array = np.asarray(action, dtype=np.float32)
        if array.shape != self.action_space.shape:
            raise ValueError(f"Action must have shape {self.action_space.shape}, got {array.shape}")
        if not np.all(np.isfinite(array)):
            raise ValueError("Action must contain only finite values")

        executed = np.zeros_like(array)
        for arm_name, robot in self.robots.items():
            arm_index = ARM_INDEX[arm_name]
            if self.arm_control_mask[arm_index]:
                executed[arm_index] = robot.set_target_qpos(array[arm_index])
            else:
                executed[arm_index] = robot.get_qpos()
        return executed

    def _joint_position(self) -> tuple[np.ndarray, np.ndarray]:
        qpos = np.zeros((NUM_ARMS, JOINTS_PER_ARM), dtype=np.float32)
        present = np.zeros(NUM_ARMS, dtype=np.int8)
        for arm_name, robot in self.robots.items():
            arm_index = ARM_INDEX[arm_name]
            qpos[arm_index] = robot.get_qpos()
            present[arm_index] = 1
        return qpos, present

    def capture_images(self, names):
        """Sample selected RGB cameras without advancing the physics clock."""
        if not names:
            return {}
        self.scene.update_render()
        return {name: read_rgb(self.cameras[name], self._sensor_maps.get(name)) for name in names}

    def _get_observation(self) -> dict[str, Any]:
        if self._image_names and self.sim_config.enable_rendering:
            self.scene.update_render()
        height = self.sim_config.image_height
        width = self.sim_config.image_width
        images = {}
        camera_mask = np.zeros(len(CAMERA_NAMES), dtype=np.int8)
        for index, name in enumerate(self._image_names):
            if name in self.cameras:
                images[name] = read_rgb(self.cameras[name], self._sensor_maps.get(name))
                camera_mask[index] = 1
            else:
                images[name] = np.zeros((height, width, 3), dtype=np.uint8)

        qpos, present = self._joint_position()
        return {
            "timestamp_s": np.asarray(self._sim_time_s, dtype=np.float64),
            **({"images": images} if self._image_names else {}),
            "camera_mask": camera_mask,
            "joint_position": qpos,
            "arm_present_mask": present,
            "arm_control_mask": self.arm_control_mask.astype(np.int8, copy=True),
            "task_id": self.task_id,
            "prompt": self.prompt,
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        options = options or {}
        if options.keys() - {"spawn_region"}:
            raise ValueError(f"Unsupported reset options: {list(options)}")
        super().reset(seed=seed)
        self._elapsed_steps = 0
        self._sim_time_s = 0.0
        for robot in self.robots.values():
            robot.reset(self.robot_config.initial_qpos)
        self._reset_task(options.get("spawn_region"))
        self._simulate(self.sim_config.settle_steps)
        self._sim_time_s = 0.0

        metrics = dict(self._evaluate_task())
        observation = self._get_observation()
        headings = {}
        for color in ("red", "green"):
            cube = getattr(self, color + "_cube", None)
            if cube is not None:
                rotation = cube.get_pose().to_transformation_matrix()
                headings[color] = float(np.rad2deg(np.arctan2(rotation[1, 0], rotation[0, 0])))
        return observation, {"task_metrics": metrics, "seed": seed, "initial_cube_yaw_deg": headings}

    def step(
        self, action: np.ndarray
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        executed_action = self._apply_action(action)
        self._simulate(self.sim_config.sim_steps_per_control)
        self._elapsed_steps += 1

        metrics = dict(self._evaluate_task())
        terminated = bool(metrics["success"])
        limit = self.max_episode_steps
        truncated = limit is not None and self._elapsed_steps >= limit and not terminated
        reward = float(terminated)
        observation = self._get_observation()
        info = {
            "task_metrics": metrics,
            "executed_target_joint_position": executed_action,
            "elapsed_steps": self._elapsed_steps,
        }

        if self.render_mode == "human":
            self.render()
        return observation, reward, terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if not self.sim_config.enable_rendering:
            raise RuntimeError(
                "Rendering is disabled. Construct SimulationConfig(enable_rendering=True) "
                "on a machine with a working Vulkan driver."
            )
        self.scene.update_render()
        if self.render_mode == "human":
            if self._viewer is None:
                self._viewer = self.scene.create_viewer()
                self._viewer.set_camera_xyz(x=-0.8, y=0.0, z=0.55)
                self._viewer.set_camera_rpy(r=0.0, p=-0.35, y=0.0)
            self._viewer.render()
            return None
        return read_rgb(self.tabletop.front_camera, self._sensor_maps.get("front"))

    def close(self) -> None:
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
