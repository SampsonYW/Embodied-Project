"""Bridge Gym observations and SAPIEN geometry to portable trajectory and replay files."""
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote

import numpy as np

from embodied_project.conventions import ARM_INDEX, CAMERA_INDEX
from embodied_project.data.trajectory import Trajectory
from embodied_project.replay import ReplayWriter
from embodied_project.tasks import TASKS
from .inspection import CollisionView
from .pose_replay import view_settings


class CameraRecorder:
    def __init__(self, output):
        self.writer = ReplayWriter(output)
        self.scene = None

    def __call__(self, episode, env, step, obs, info):
        if step == 0:
            names = TASKS[obs["task_id"]].cameras
            if not all(obs["camera_mask"][CAMERA_INDEX[name]] for name in names):
                raise ValueError("Full replay requires active native cameras")
            self.scene = CollisionView(env.unwrapped)
            self.writer.begin(episode, names, self.scene.geometry, env.unwrapped.sim_config.control_hz)
        self.writer.append(step, float(obs["timestamp_s"]), obs["images"], self.scene.poses())

    def finalize(self, episode_id):
        self.scene = None
        return self.writer.finalize(episode_id)


class SimulationRecorder:
    def __init__(self, output, mode):
        self.output = Path(output)
        self.camera = CameraRecorder(output) if mode == "full" else None
        self.times, self.states, self.actions, self.executed = [], [], [], []
        self.rewards, self.terminated, self.truncated = [], [], []
        self.paths = defaultdict(list)
        self.orientations = defaultdict(list)
        self.trace = None

    def __call__(self, episode, env, step, obs, info):
        if step != len(self.times):
            raise ValueError("Trajectory frames must be consecutive")
        if self.camera:
            self.camera(episode, env, step, obs, info)
        if step == 0:
            layout = TASKS[obs["task_id"]]
            self.rows = [ARM_INDEX[arm] for arm in layout.arms]
            self.meta = {"source": "simulation", "task": layout.task, "episode_id": episode["episode_id"],
                         "seed": episode["seed"], "controller": episode["controller"], "unit": "rad",
                         "joints": list(layout.joint_fields), "fps": env.unwrapped.sim_config.control_hz,
                         "prompt": obs["prompt"], "cameras": list(layout.cameras) if self.camera else [],
                         "pose_replay": view_settings(env.unwrapped, episode.get("perturbation", {}))}
            self.tools = {arm: next(link for link in robot.articulation.links if link.name == "gripper_link")
                          for arm, robot in env.unwrapped.robots.items()}
            self.cubes = {k: getattr(env.unwrapped, k + "_cube") for k in ("red", "green")
                          if hasattr(env.unwrapped, k + "_cube")}
        if step:
            self.actions.append(np.asarray(info["commanded_action"])[self.rows].flatten())
            self.executed.append(np.asarray(info["executed_target_joint_position"])[self.rows].flatten())
            self.rewards.append(info["reward"])
            self.terminated.append(info["terminated"])
            self.truncated.append(info["truncated"])
        self.times.append(float(obs["timestamp_s"]))
        self.states.append(obs["joint_position"][self.rows].flatten())
        for arm, link in self.tools.items():
            self.paths[arm + "_gripper"].append(link.entity_pose.p.copy())
        for name, cube in self.cubes.items():
            pose = cube.get_pose()
            self.paths[name].append(pose.p.copy())
            self.orientations[name].append(pose.q.copy())

    def finalize(self, episode_id):
        if self.times:
            dims = len(self.meta["joints"])
            trace = Trajectory(self.meta, np.asarray(self.times), np.asarray(self.states),
                               np.asarray(self.actions, dtype=np.float32).reshape(-1, dims),
                               np.asarray(self.executed, dtype=np.float32).reshape(-1, dims),
                               np.asarray(self.rewards), np.asarray(self.terminated, dtype=bool),
                               np.asarray(self.truncated, dtype=bool), {k: np.asarray(v) for k, v in self.paths.items()},
                               {k: np.asarray(v) for k, v in self.orientations.items()})
            target = self.output / "trajectories" / (quote(episode_id, safe="") + ".npz")
            trace.save(target)
            self.trace = target.relative_to(self.output).as_posix()
        return self.camera.finalize(episode_id) if self.camera else None
