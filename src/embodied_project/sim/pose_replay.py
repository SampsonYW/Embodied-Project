"""Render native camera and orbit views from measured poses without running a policy."""
import gymnasium as gym
import sapien

from embodied_project.tasks import TASKS
from .camera_effects import apply_mounts, image_observation
from .envs import SCENES
from .inspection import CollisionView
from .settings import SimulationConfig


def _pose_values(pose):
    return [*pose.p.tolist(), *pose.q.tolist()]


def view_settings(base, perturbation, *, origin="recorded"):
    optics = ("image_width", "image_height", "front_camera_fov_y_deg", "wrist_camera_fov_y_deg", "wrist_camera_profile")
    return {"origin": origin, "optics": {key: getattr(base.sim_config, key) for key in optics},
            "arm_bases": {arm: _pose_values(robot.articulation.get_root_pose()) for arm, robot in base.robots.items()},
            "cube_half_size_m": base.task_config.cube_half_size_m,
            "camera_poses": {name: _pose_values(camera.local_pose) for name, camera in base.cameras.items()},
            "mounts": perturbation.get("mounts", {}), "images": perturbation.get("images", {})}


class PoseReplay:
    def __init__(self, trace):
        self.trace = trace
        layout = TASKS[trace.metadata["task"]]
        self.arms, self.cameras = layout.arms, layout.cameras
        cfg = trace.metadata["pose_replay"]
        self.image_effects = cfg["images"]
        self.env = gym.make(layout.gym_id, sim_config=SimulationConfig(enable_rendering=True, state_only=True, **cfg["optics"]),
                            task_config=SCENES[layout.task].config_type(cube_half_size_m=cfg["cube_half_size_m"]))
        try:
            # SAPIEN initializes articulation kinematics on reset. Subsequent seeks only assign poses.
            self.env.reset(seed=0)
            base = self.env.unwrapped
            for arm, pose in cfg["arm_bases"].items():
                base.robots[arm].articulation.set_root_pose(sapien.Pose(pose[:3], pose[3:]))
            apply_mounts(self.env, {name: mount for name, mount in cfg["mounts"].items() if name not in cfg["camera_poses"]})
            for camera, pose in cfg["camera_poses"].items():
                base.cameras[camera].local_pose = sapien.Pose(pose[:3], pose[3:])
            self.cubes = {k: getattr(base, k + "_cube") for k in trace.orientations}
            self.orbit_view = None
            self.index = None
            self.images = {}
        except BaseException:
            self.env.close()
            raise

    def seek(self, index):
        if not 0 <= index < len(self.trace.times):
            raise IndexError("Frame outside this episode")
        if index != self.index:
            base = self.env.unwrapped
            for arm, joints in zip(self.arms, self.trace.states[index].reshape(len(self.arms), -1), strict=True):
                base.robots[arm].restore_qpos(joints)
            for name, cube in self.cubes.items():
                cube.set_pose(sapien.Pose(self.trace.paths[name][index], self.trace.orientations[name][index]))
            self.index = index
            self.images.clear()

    def camera_images(self, names):
        missing = [name for name in names if name not in self.images]
        if missing:
            images = self.env.unwrapped.capture_images(missing)
            self.images.update(image_observation({"images": images}, self.image_effects)["images"])
        return [self.images[name] for name in names]

    @property
    def collision(self):
        if self.orbit_view is None:
            self.orbit_view = CollisionView(self.env.unwrapped)
        return self.orbit_view

    def close(self):
        self.env.close()
