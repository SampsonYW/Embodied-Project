"""Simulation-only sampling, critic observations and training reward."""
from dataclasses import dataclass

import numpy as np

from embodied_project.rig import CUBE_HALF_SIZE_M
from embodied_project.policy.observations import camera_observation
from embodied_project.sim.actuation import JointActuator
from embodied_project.sim.camera_effects import apply_mounts, image_observation
from embodied_project.tasks import TASKS


# Maximum absolute deviations at strength 1. Independent draws per camera and episode.
CAMERA_RANGES = {"translation_mm": 6., "rotation_deg": 4., "radial_k1": 0.06,
                 "exposure_ev": 0.35, "rgb_gain_delta": 0.15, "blur_sigma": 0.65}


@dataclass
class Case:
    scene: dict
    mounts: dict
    optics: dict
    layout_seed: int
    actuator_seed: int


def sample_case(task, rng, strength):
    def draw(key, size=None):
        bound = CAMERA_RANGES[key] * strength
        return rng.uniform(-bound, bound, size)

    scene = {"reserve_rotated_footprint": True, "cube_initial_yaw_deg": rng.uniform(-180, 180) * strength}
    if task != "lift":
        scene["green_initial_yaw_deg"] = rng.uniform(-180, 180) * strength
    mounts, optics = {}, {}
    if strength:
        for cam in TASKS[task].cameras:
            mounts[cam] = {"translation_mm": draw("translation_mm", 3), "rotation_deg": draw("rotation_deg", 3)}
            optics[cam] = {"radial_k1": draw("radial_k1"), "exposure_ev": draw("exposure_ev"),
                           "rgb_gain": 1 + draw("rgb_gain_delta", 3),
                           "blur_sigma": rng.uniform(0, CAMERA_RANGES["blur_sigma"] * strength)}
    layout_seed, actuator_seed = rng.integers(2**31, size=2)
    return Case(scene, mounts, optics, int(layout_seed), int(actuator_seed))


class SimEpisode:
    def __init__(self, env, contract, case, noise):
        self.env = env
        self.contract = contract
        self.case = case
        self.actuate = JointActuator(contract.layout.arms, case.actuator_seed, noise)
        self.robots = [env.unwrapped.robots[a] for a in contract.layout.arms]
        self.tips = [next(link for link in r.articulation.links if link.name == "gripper_frame_link")
                     for r in self.robots]
        self.cubes = [env.unwrapped.red_cube]
        if contract.task != "lift":
            self.cubes.append(env.unwrapped.green_cube)
        apply_mounts(env, case.mounts)

    def observe(self, state):
        images = self.env.unwrapped.capture_images(self.contract.layout.cameras)
        return image_observation(camera_observation(state, images), self.case.optics)

    def reset(self):
        state, info = self.env.reset(seed=self.case.layout_seed)
        return self.observe(state), info["task_metrics"]

    def step(self, command):
        state, reward, terminated, truncated, info = self.env.step(self.actuate(command))
        return self.observe(state), reward, terminated, truncated, info["task_metrics"]

    def critic_input(self, observation, previous, metrics):
        joint = self.contract.active(observation["joint_position"])
        poses = [cube.get_pose() for cube in self.cubes]
        tips = [np.asarray(link.entity_pose.p) for link in self.tips]
        flags = [metrics.get(key, 0.) for key in ("robot_contact", "stable", "stack_supported",
                 "red_in_target", "green_in_target", "max_simultaneous_contacting_fingers", "success_streak")]
        parts = [joint, previous, *(robot.get_qvel() for robot in self.robots), *tips]
        for pose in poses:
            parts.extend((pose.p, pose.q))
        state = np.concatenate([*parts, flags]).astype(np.float32)
        potential = self._potential(tips, [pose.p for pose in poses])
        return state, potential

    def _potential(self, tips, cubes):
        task = self.contract.task
        red = cubes[0]
        grasp = np.exp(-np.linalg.norm(tips[-1] - red) / 0.07)
        lift = np.clip((red[2] - CUBE_HALF_SIZE_M) / 0.05, 0, 1)
        if task == "lift":
            return float((grasp + lift) / 2)
        green = cubes[1]
        if task == "stack":
            target = green + np.array([0, 0, 2 * CUBE_HALF_SIZE_M])
            place = np.exp(-np.linalg.norm(red - target) / 0.05)
            return float((grasp + lift + place) / 3)
        config = self.env.unwrapped.task_config
        grasp += np.exp(-np.linalg.norm(tips[0] - green) / 0.07)
        placements = []
        for cube, bounds in zip(cubes, (config.red_target, config.green_target), strict=True):
            center = np.asarray(bounds).reshape(2, 2).mean(axis=1)
            placements.append(np.exp(-np.linalg.norm(cube[:2] - center) / 0.07))
        return float((grasp + sum(placements)) / 4)


def shaped_reward(reward, current, following, gamma, terminal, weight):
    # Time limits bootstrap from the last physical state. Task success is absorbing.
    return float(reward + weight * (gamma * (0. if terminal else following) - current))
