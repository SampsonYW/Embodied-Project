import gymnasium as gym
import numpy as np
import pytest

from embodied_project.sim.envs.sort import SortTaskConfig
from embodied_project.sim.envs.stack import StackTaskConfig


@pytest.mark.parametrize("task,mask,config", [
    ("Stack", [0, 1], StackTaskConfig), ("Sort", [1, 1], SortTaskConfig)
])
def test_two_cube_reset_and_timeout(task, mask, config):
    with gym.make(f"SO101{task}-v0", task_config=config(max_episode_steps=2)) as env:
        xmin, xmax, ymin, ymax = env.unwrapped.start_cell
        half = env.unwrapped.task_config.cube_half_size_m
        for seed in range(8):
            obs, info = env.reset(seed=seed)
            assert env.observation_space.contains(obs)
            assert obs["arm_control_mask"].tolist() == obs["arm_present_mask"].tolist() == mask
            red, green = (info["task_metrics"][f"{color}_position_m"] for color in ("red", "green"))
            for x, y, z in (red, green):
                assert xmin + half <= x <= xmax - half
                assert ymin + half <= y <= ymax - half
            assert np.max(np.abs(red[:2] - green[:2])) > 2 * half
            _, repeat = env.reset(seed=seed)
            np.testing.assert_allclose(red, repeat["task_metrics"]["red_position_m"], atol=1e-6)
            np.testing.assert_allclose(green, repeat["task_metrics"]["green_position_m"], atol=1e-6)
            for step in (1, 2):
                _, reward, done, timeout, info = env.step(obs["joint_position"])
                assert not done and reward == 0 and timeout == (step == 2)
