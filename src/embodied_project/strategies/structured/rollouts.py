"""Persistent CPU workers, each advancing an ordered group of independent scenes."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, replace
from multiprocessing import get_context
from multiprocessing.util import Finalize

import cv2
import numpy as np
import sapien

from embodied_project.sim.scenarios import make_environment
from ..control.simulation import PhysicsEpisode, sample_case, shaped_reward
from .projection import ProjectedSensor, SensorError


@dataclass
class Reading:
    objects: np.ndarray
    proprio: np.ndarray
    critic: np.ndarray


class PhysicsWorker:
    def __init__(self, contract, options, seed):
        self.contract, self.options = contract, options
        self.case_rng, self.sensor_rng, self.physics_rng = (
            np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3))
        self.env = make_environment(contract.task, cameras=False, reserve_rotation=True,
                                    max_steps=options["episode_steps"] or None)
        scene = self.env.unwrapped
        cubes = [scene.red_cube] if contract.task == "lift" else [scene.red_cube, scene.green_cube]
        bodies = [cube.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent) for cube in cubes]
        self.body_defaults = [(body, body.mass, body.inertia.copy()) for body in bodies]

    def _read(self, obs, previous, metrics):
        self.measured = obs["joint_position"]
        state, self.potential = self.sim.critic_input(obs, previous, metrics)
        q = self.contract.proprio(self.contract.active(self.measured), previous)
        return Reading(self.error(self.sensor.measure()), q, state)

    def reset(self):
        opts = self.options
        strength = opts["randomization_strength"]
        case = sample_case(self.contract.task, self.case_rng, strength)
        scene = self.env.unwrapped
        scene.task_config = replace(scene.task_config, **case.scene)
        for body, mass, inertia in self.body_defaults:
            scale = self.physics_rng.uniform(1-.2*strength, 1+.2*strength)
            body.mass, body.inertia = mass*scale, inertia*scale
            friction = self.physics_rng.uniform(1-.25*strength, 1+.25*strength)
            material = body.collision_shapes[0].physical_material
            material.static_friction, material.dynamic_friction = friction, .85*friction
        self.sim = PhysicsEpisode(self.env, self.contract, case, opts["action_noise_std_rad"])
        self.sensor = ProjectedSensor(self.sim)
        self.error = SensorError(self.sensor_rng, opts["position_noise"], opts["dropout"], opts["delay"])
        obs, metrics = self.sim.reset()
        return self._read(obs, np.zeros(self.contract.actions, np.float32), metrics)

    def step(self, action):
        potential = self.potential
        target = self.contract.absolute(self.measured, action)
        obs, reward, terminal, truncated, metrics = self.sim.step(target)
        final = self._read(obs, action, metrics)
        value = shaped_reward(reward, potential, self.potential, self.options["gamma"], terminal,
                              self.options["shaping_weight"])
        reset = self.reset() if terminal or truncated else None
        return final, value, terminal, reset, bool(metrics["success"])


def _init_worker(contract, options, seeds):
    global _scenes
    cv2.setNumThreads(1)
    _scenes = []
    for seed in seeds:
        scene = PhysicsWorker(contract, options, seed)
        Finalize(scene, scene.env.close, exitpriority=10)
        _scenes.append(scene)


def _first():
    return [scene.reset() for scene in _scenes]


def _step(actions):
    # The last batch may contain fewer actions than assigned scenes.
    return [scene.step(action) for scene, action in zip(_scenes, actions)]


def _collect(futures):
    return [row for future in futures for row in future.result()]


class Workers(ExitStack):
    def __init__(self, contract, options, seed):
        super().__init__()
        self.groups = []
        seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(seed).spawn(options["num_envs"])]
        groups = np.array_split(seeds, min(len(seeds), options["physics_workers"]))
        start = 0
        try:
            for group in groups:
                pool = ProcessPoolExecutor(1, mp_context=get_context("spawn"), initializer=_init_worker,
                                           initargs=(contract, options, group.tolist()))
                end = start + len(group)
                self.groups.append((slice(start, end), self.enter_context(pool)))
                start = end
        except BaseException:
            self.close()
            raise

    def reset(self):
        return _collect([pool.submit(_first) for _, pool in self.groups])

    def step(self, actions):
        return _collect([pool.submit(_step, actions[indices]) for indices, pool in self.groups
                         if indices.start < len(actions)])
