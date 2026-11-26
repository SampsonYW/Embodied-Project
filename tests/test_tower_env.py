import gymnasium as gym
import sapien

from embodied_project.sim.envs.tower import TowerTaskConfig
from embodied_project.sim.scene.cubes import reset_cube


def test_preassembled_tower_cannot_skip_building_in_middle():
    with gym.make("SO101Tower-v0", task_config=TowerTaskConfig(max_episode_steps=20)) as env:
        obs, _ = env.reset(seed=0)
        base = env.unwrapped
        reset_cube(base.green_cube, base.green_body, [0.22, 0], 0.015)
        base.red_cube.set_pose(sapien.Pose([0.22, 0, 0.045]))
        for _ in range(20):
            _, reward, done, timeout, info = env.step(obs["joint_position"])
            assert not done and reward == 0
        m = info["task_metrics"]
        assert timeout and m["tower_intact"] and m["in_target"] and m["stage"] == "base"
