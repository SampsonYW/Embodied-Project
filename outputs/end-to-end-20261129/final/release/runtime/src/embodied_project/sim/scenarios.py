"""Create benchmark environments and expose their simulation diagnostics."""
import gymnasium as gym
import numpy as np

from embodied_project.tasks import TASKS
from .envs import SCENES
from .settings import SimulationConfig, SO101Config


def make_environment(task, *, cameras=False, max_steps=None, scene=None, robot=None, reserve_rotation=False, on_demand=False):
    if on_demand and not cameras:
        raise ValueError("On-demand RGB needs cameras")
    overrides = dict(scene or {})
    if max_steps is not None:
        overrides["max_episode_steps"] = max_steps
    if reserve_rotation:
        overrides["reserve_rotated_footprint"] = True
    robot_config = SO101Config(initial_qpos=tuple(robot["initial_qpos_rad"])) if robot and "initial_qpos_rad" in robot else None
    return gym.make(TASKS[task].gym_id, robot_config=robot_config,
                    sim_config=SimulationConfig(enable_rendering=cameras, state_only=on_demand or not cameras),
                    render_mode="rgb_array" if on_demand else None,
                    task_config=SCENES[task].config_type(**overrides))


def red_cube_xy_yaw(env):
    """Read world XY in metres and heading in degrees for a diagnostic reference."""
    pose = env.unwrapped.red_cube.get_pose()
    rotation = pose.to_transformation_matrix()
    yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    return tuple(pose.p[:2]), float(np.rad2deg(yaw))


def task_metadata(task):
    from dataclasses import asdict
    from embodied_project.conventions import JOINT_NAMES
    layout = TASKS[task]
    return {"gym_id": layout.gym_id, "course_benchmark": layout.course_benchmark,
            "arms": layout.arms, "cameras": layout.cameras, "joint_order": JOINT_NAMES,
            "action_unit": "rad", "target": "absolute_joint_position",
            "task_defaults": asdict(SCENES[task].config_type()), "simulation_defaults": asdict(SimulationConfig())}
