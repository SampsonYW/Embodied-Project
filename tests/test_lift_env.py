from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest
import sapien

import embodied_project.sim  # noqa: F401 - registers environments
from embodied_project.rig import LIFT_CELL


def test_cube_footprint_resets_inside_right_cell() -> None:
    with gym.make("SO101Lift-v0") as env:
        xmin, xmax, ymin, ymax = LIFT_CELL
        half = env.unwrapped.task_config.cube_half_size_m
        for seed in range(32):
            _, info = env.reset(seed=seed)
            x, y, _ = info["task_metrics"]["cube_position_world_m"]
            assert xmin <= x - half <= x + half <= xmax
            assert ymin <= y - half <= y + half <= ymax


def test_tilted_cube_must_clear_table_with_lowest_corner() -> None:
    with gym.make("SO101Lift-v0") as env:
        env.reset(seed=0)
        base = env.unwrapped
        # At 45 degrees around X, the lowest corner is sqrt(2) half-sides below center.
        tilted_pose = sapien.Pose(
            p=[0.23, -0.18, 0.067],
            q=[np.cos(np.pi / 8), np.sin(np.pi / 8), 0, 0],
        )
        base.red_cube.set_pose(tilted_pose)
        metrics = base._evaluate_task()
        assert metrics["cube_bottom_height_m"] == pytest.approx(0.067 - np.sqrt(2) * 0.015)
        assert not metrics["lifted_now"]


def test_lift_reset_and_step_follow_contract() -> None:
    env = gym.make("SO101Lift-v0")
    observation, info = env.reset(seed=11)
    assert env.observation_space.contains(observation)
    assert observation["camera_mask"].tolist() == [0, 0, 0]
    assert observation["arm_present_mask"].tolist() == [0, 1]
    assert observation["arm_control_mask"].tolist() == [0, 1]

    action = observation["joint_position"].astype(np.float32, copy=True)
    next_observation, reward, terminated, truncated, step_info = env.step(action)
    assert env.observation_space.contains(next_observation)
    assert reward == 0.0
    assert not terminated
    assert not truncated
    assert step_info["executed_target_joint_position"].shape == (2, 6)
    assert info["seed"] == 11
    env.close()


def test_lift_reset_is_reproducible() -> None:
    env = gym.make("SO101Lift-v0")
    _, first = env.reset(seed=3)
    _, second = env.reset(seed=3)
    np.testing.assert_allclose(
        first["task_metrics"]["cube_position_world_m"],
        second["task_metrics"]["cube_position_world_m"],
        atol=1e-6,
    )
    env.close()


def test_lift_requires_clearance_for_consecutive_steps() -> None:
    env = gym.make("SO101Lift-v0", disable_env_checker=True)
    observation, _ = env.reset(seed=0)
    base_env = env.unwrapped
    cube_position = np.asarray(base_env.red_cube.get_pose().p, dtype=np.float32)
    cube_position[2] = (
        base_env.task_config.cube_half_size_m
        + base_env.task_config.lift_clearance_m
        + 0.04
    )

    def place_cube_above_threshold() -> None:
        base_env.red_cube.set_pose(sapien.Pose(p=cube_position))
        base_env._red_cube_body.set_linear_velocity([0.0, 0.0, 0.0])
        base_env._red_cube_body.set_angular_velocity([0.0, 0.0, 0.0])

    action = observation["joint_position"].astype(np.float32, copy=True)
    for _ in range(base_env.task_config.success_hold_steps - 1):
        place_cube_above_threshold()
        _, _, terminated, _, _ = env.step(action)
        assert not terminated
    place_cube_above_threshold()
    _, reward, terminated, truncated, info = env.step(action)
    assert terminated
    assert not truncated
    assert reward == 1.0
    assert info["task_metrics"]["success"]
    env.close()


def test_finger_contact_metrics_reset_between_episodes():
    from embodied_project.controllers.demonstrations import demonstration_policy
    from embodied_project.evaluation.rollout import play_episode

    with gym.make("SO101Lift-v0") as env:
        metrics = []
        result = play_episode(env, demonstration_policy("lift"), 0,
                              observe=lambda step, obs, info: metrics.append(info["task_metrics"]))
        assert result.success
        assert metrics[-1]["max_simultaneous_contacting_fingers"] == 2
        _, info = env.reset(seed=0)
        assert info["task_metrics"]["max_simultaneous_contacting_fingers"] == 0
        assert info["task_metrics"]["min_pad_midpoint_to_cube_center_m"] > metrics[-1]["min_pad_midpoint_to_cube_center_m"]
