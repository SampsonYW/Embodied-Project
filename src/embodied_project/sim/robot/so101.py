"""SAPIEN wrapper for one SO-101 arm."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import sapien

from embodied_project.sim.cameras import add_wrist_camera
from embodied_project.sim.settings import SO101Config, SimulationConfig
from embodied_project.conventions import JOINT_NAMES


class SO101Robot:
    """Load and control one fixed-base SO-101 in canonical joint order."""

    def __init__(
        self,
        scene: sapien.Scene,
        *,
        name: str,
        config: SO101Config,
        sim_config: SimulationConfig,
        root_pose: sapien.Pose,
    ) -> None:
        self.name = name
        self.config = config
        self.sim_config = sim_config

        urdf_path = (
            config.urdf_path if sim_config.enable_rendering else config.collision_urdf_path
        ).resolve()
        if not urdf_path.is_file():
            raise FileNotFoundError(
                f"SO-101 URDF not found at {urdf_path}. "
                "Copy the course SO101 assets into assets/robots/so101."
            )

        loader = scene.create_urdf_loader()
        loader.fix_root_link = True
        self.articulation = loader.load(str(urdf_path))
        if self.articulation is None:
            raise RuntimeError(f"Failed to load SO-101 URDF: {urdf_path}")
        self.articulation.name = name
        self.articulation.set_root_pose(root_pose)

        active_joints = list(self.articulation.get_active_joints())
        sim_index = {joint.name: index for index, joint in enumerate(active_joints)}
        missing = [name for name in JOINT_NAMES if name not in sim_index]
        if missing:
            raise RuntimeError(f"SO-101 URDF is missing active joints: {missing}")

        self._canonical_to_sim = np.array(
            [sim_index[name] for name in JOINT_NAMES], dtype=np.int64
        )
        self._canonical_joints = [active_joints[i] for i in self._canonical_to_sim]

        for index, joint in enumerate(self._canonical_joints):
            joint.set_drive_properties(
                stiffness=config.stiffness[index],
                damping=config.damping[index],
                force_limit=config.force_limit[index],
            )

        self._joint_limits = np.stack(
            [np.asarray(joint.get_limits(), dtype=np.float32).reshape(-1, 2)[0] for joint in self._canonical_joints]
        )
        self.reset(np.asarray(config.initial_qpos, dtype=np.float32))

        self.wrist_camera = None
        if sim_config.enable_rendering:
            camera_links = [
                link for link in self.articulation.get_links() if link.name == "camera_link"
            ]
            if len(camera_links) != 1:
                raise RuntimeError("Expected exactly one camera_link in the SO-101 URDF")
            self.wrist_camera = add_wrist_camera(scene, sim_config, name, camera_links[0])

    @property
    def joint_limits(self) -> np.ndarray:
        return self._joint_limits.copy()

    def _canonical_from_sim(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=np.float32)[self._canonical_to_sim]

    def _sim_from_canonical(self, values: Sequence[float]) -> np.ndarray:
        canonical = np.asarray(values, dtype=np.float32)
        if canonical.shape != (6,):
            raise ValueError(f"Expected a 6D joint vector, got shape {canonical.shape}")
        sim_values = np.zeros(self.articulation.dof, dtype=np.float32)
        sim_values[self._canonical_to_sim] = canonical
        return sim_values

    def get_qpos(self) -> np.ndarray:
        return self._canonical_from_sim(self.articulation.get_qpos())

    def restore_qpos(self, measured: Sequence[float]) -> None:
        """Place links at recorded joint readings without clamping or stepping physics."""
        self.articulation.set_qpos(self._sim_from_canonical(measured))

    def get_qvel(self) -> np.ndarray:
        return self._canonical_from_sim(self.articulation.get_qvel())

    def clamp_target(self, target_qpos: Sequence[float]) -> np.ndarray:
        target = np.asarray(target_qpos, dtype=np.float32)
        if target.shape != (6,):
            raise ValueError(f"Expected a 6D joint target, got shape {target.shape}")
        if not np.all(np.isfinite(target)):
            raise ValueError("Joint target must contain only finite values")
        return np.clip(target, self._joint_limits[:, 0], self._joint_limits[:, 1])

    def set_target_qpos(self, target_qpos: Sequence[float]) -> np.ndarray:
        clipped = self.clamp_target(target_qpos)
        for joint, value in zip(self._canonical_joints, clipped, strict=True):
            joint.set_drive_target(float(value))
        return clipped

    def reset(self, qpos: Sequence[float]) -> None:
        clipped = self.clamp_target(qpos)
        self.articulation.set_qpos(self._sim_from_canonical(clipped))
        self.articulation.set_qvel(np.zeros(self.articulation.dof, dtype=np.float32))
        self.set_target_qpos(clipped)

    def apply_passive_force(self) -> None:
        qf = self.articulation.compute_passive_force(
            gravity=True,
            coriolis_and_centrifugal=True,
        )
        self.articulation.set_qf(qf)
