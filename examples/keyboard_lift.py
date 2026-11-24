"""Operate Lift with the keyboard or verify the seed-0 demonstration."""

import argparse

import gymnasium as gym

from embodied_project.extensions.keyboard.demo import check_demonstration
from embodied_project.sim.envs.lift import LiftTaskConfig
from embodied_project.sim.settings import SimulationConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true", help="Use the Vulkan front and wrist cameras.")
    parser.add_argument("--check", action="store_true", help="Run the demonstration without a window.")
    args = parser.parse_args()
    config = SimulationConfig(enable_rendering=args.native)
    task = LiftTaskConfig() if args.check else LiftTaskConfig(max_episode_steps=None)
    with gym.make("SO101Lift-v0", sim_config=config, task_config=task) as env:
        if args.check:
            check_demonstration(env)
        else:
            from embodied_project.extensions.keyboard.window import LiftWindow

            LiftWindow(env).run()


if __name__ == "__main__":
    main()
