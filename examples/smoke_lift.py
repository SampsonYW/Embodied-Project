"""Create the Lift environment, run safe hold actions and save camera frames."""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
from PIL import Image

import embodied_project.sim  # noqa: F401 - registers environments
from embodied_project.sim.settings import SimulationConfig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/smoke_lift"))
    parser.add_argument(
        "--render",
        action="store_true",
        help="Enable Vulkan cameras and save RGB frames.",
    )
    args = parser.parse_args()

    if args.steps < 1:
        parser.error("--steps must be at least 1")

    sim_config = SimulationConfig(enable_rendering=args.render)
    with gym.make(
        "SO101Lift-v0",
        sim_config=sim_config,
        render_mode="rgb_array" if args.render else None,
    ) as env:
        observation, info = env.reset(seed=args.seed)

        initial_cube_position = info["task_metrics"]["cube_position_world_m"]
        print(f"seed={args.seed} cube_position={initial_cube_position.tolist()}")
        print(f"camera_mask={observation['camera_mask'].tolist()}")
        print(f"arm_present_mask={observation['arm_present_mask'].tolist()}")
        print(f"arm_control_mask={observation['arm_control_mask'].tolist()}")

        if args.render:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(observation["images"]["front"]).save(
                args.output_dir / "front.png"
            )
            Image.fromarray(observation["images"]["right_wrist"]).save(
                args.output_dir / "right_wrist.png"
            )

        action = observation["joint_position"].astype(np.float32, copy=True)
        for _ in range(args.steps):
            observation, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        print(
            f"steps={info['elapsed_steps']} reward={reward} "
            f"terminated={terminated} truncated={truncated}"
        )
        print(f"task_metrics={info['task_metrics']}")


if __name__ == "__main__":
    main()
