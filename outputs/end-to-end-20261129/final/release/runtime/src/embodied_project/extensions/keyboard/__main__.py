"""Operate a course task with the keyboard or verify the fixed-seed demonstration."""

import argparse

import gymnasium as gym

from embodied_project.extensions.keyboard.demo import DEMOS, check_demonstration
from embodied_project.sim.envs import SCENES
from embodied_project.sim.settings import SimulationConfig
from embodied_project.tasks import TASKS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tuple(SCENES), default="lift")
    parser.add_argument("--native", action="store_true", help="Use the native front and wrist cameras.")
    parser.add_argument("--check", action="store_true", help="Run the demonstration without a window.")
    parser.add_argument("--record", action="store_true", help="Save attempts to the workbench trajectory library.")
    args = parser.parse_args()
    if args.check and args.task not in DEMOS:
        parser.error(f"No keyboard demonstration for {args.task}")
    config = SimulationConfig(enable_rendering=args.native)
    overrides = {} if args.check else {"max_episode_steps": None}
    task_config = SCENES[args.task].config_type(**overrides)
    env = gym.make(TASKS[args.task].gym_id, sim_config=config, task_config=task_config)
    if args.record:
        from embodied_project.extensions.collection import RecordDemonstrations
        env = RecordDemonstrations(env)
        print(env.folder, flush=True)
    with env:
        if args.check:
            check_demonstration(env)
        else:
            from embodied_project.extensions.display import desktop_dpi
            from embodied_project.extensions.keyboard.window import KeyboardWindow

            with desktop_dpi():
                KeyboardWindow(env, stop_requested=env.stop_requested if args.record else None).run()


if __name__ == "__main__":
    main()
