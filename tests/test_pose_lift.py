import gymnasium as gym
import numpy as np
import pytest

from embodied_project.policy import PolicyContext, policies
from embodied_project.evaluation.config import read_suite
from embodied_project.perception.cube import cube_pose
from embodied_project.sim.settings import SimulationConfig
from embodied_project.workspace import PROJECT_ROOT


def test_pose_sources_use_identical_grasp_settings_and_layouts():
    configs = PROJECT_ROOT / "configs/evaluation"
    camera, = read_suite(configs / "lift-pose.yaml")["jobs"]
    truth, = read_suite(configs / "lift-oracle.yaml")["jobs"]
    assert camera["parameters"].pop("pose_source") == "camera"
    assert truth["parameters"].pop("pose_source") == "sim_truth"
    assert camera == truth


def test_front_localization_and_encoder_kinematics_match_scene():
    job, = read_suite(PROJECT_ROOT / "configs/evaluation/lift-pose.yaml")["jobs"]
    policy = policies()[job["controller"]].build(PolicyContext(job["task"]), job["parameters"])
    with gym.make("SO101Lift-v0", sim_config=SimulationConfig(enable_rendering=True)) as env:
        obs, info = env.reset(seed=4)
        xy, angle, score = cube_pose(obs["images"]["front"], policy.half)
        assert 0.6 < score <= 1
        assert abs(angle) < 6
        np.testing.assert_allclose(xy, info["task_metrics"]["cube_position_world_m"][:2], atol=0.004)
        robot = env.unwrapped.robots["right"]
        link = next(link for link in robot.articulation.links if link.name == "gripper_link")
        for q in ([0, 0, 0, 0, 0, 1], [0.3, -0.4, 0.5, 0.9, -0.2, 0.4]):
            robot.reset(q)
            np.testing.assert_allclose(policy.arm.gripper(q), link.entity_pose.to_transformation_matrix(), atol=2e-6)
        with pytest.raises(ValueError, match="red"):
            cube_pose(np.zeros_like(obs["images"]["front"]), policy.half)
