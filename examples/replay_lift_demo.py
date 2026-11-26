"""Compare recorded Lift states and actions with the nominal simulator mapping."""
import argparse
from dataclasses import replace
from pathlib import Path

import gymnasium as gym
import numpy as np
from PIL import Image, ImageDraw

from embodied_project.data.adapters import JointCalibration, sim_action
from embodied_project.data.eai import EaiDataset
from embodied_project.perception.cube import cube_pose
from embodied_project.sim.envs.lift import LiftTaskConfig
from embodied_project.sim.settings import SimulationConfig, SO101Config
from embodied_project.workspace import PROJECT_ROOT, write_json


def add_views(sheet, row, column, images):
    for offset, name in enumerate(("front", "right_wrist")):
        tile = Image.fromarray(images[name]).resize((256, 192), Image.Resampling.LANCZOS)
        sheet.paste(tile, (256 * column, 30 + 210 * (row + offset)))


def replay(episode_id, frames, calibration_path, directory):
    data = EaiDataset(PROJECT_ROOT / "datasets/eai/lift", task="lift")
    frames = sorted(set(frames))
    times, states, actions = data.read_joints(episode_id)
    if not frames or frames[0] < 0 or frames[-1] >= len(times):
        raise ValueError(f"Select frames between 0 and {len(times)-1}")
    calibration = JointCalibration.from_file(calibration_path, data.layout)
    sheet = Image.new("RGB", (256 * len(frames), 6 * 210 + 30), "#152029")
    draw = ImageDraw.Draw(sheet)
    real = {index: {} for index in {0, *frames}}
    for name in data.layout.cameras:
        for index, rgb in enumerate(data.video_frames(episode_id, name)):
            if index in real:
                real[index][name] = rgb
            if index == frames[-1]:
                break
    for column, index in enumerate(frames):
        draw.text((column * 256 + 6, 7), f"Frame {index}    {times[index]:.2f} s", fill="white")
        add_views(sheet, 0, column, real[index])
    for row, label in enumerate(("Recorded / front", "Recorded / wrist", "Mapped state / front",
                                 "Mapped state / wrist", "Action replay / front", "Action replay / wrist")):
        draw.text((6, 222 + row * 210), label, fill="white")

    xy, yaw, silhouette_iou = cube_pose(real[0]["front"], LiftTaskConfig().cube_half_size_m)
    task = LiftTaskConfig(cube_initial_x_m=(xy[0], xy[0]), cube_initial_y_m=(xy[1], xy[1]),
                          cube_initial_yaw_deg=yaw, max_episode_steps=None)
    sim = SimulationConfig(enable_rendering=True, control_hz=data.fps)
    joints = np.stack([calibration.to_radians(state) for state in states])
    robot_config = SO101Config(initial_qpos=tuple(joints[0]))
    options = dict(robot_config=robot_config, task_config=task, sim_config=sim)
    with gym.make(data.layout.gym_id, **options) as env:
        env.reset(seed=0)
        base = env.unwrapped
        robot = base.robots["right"]
        for col, index in enumerate(frames):
            robot.reset(joints[index])
            add_views(sheet, 2, col, base._get_observation()["images"])

        obs, info = env.reset(seed=0)
        limits = robot.joint_limits.T
        target_errors = []
        clips = []
        heights = []
        tracking_errors = []
        selected = {}
        success_frame = None
        for index in range(len(times)):
            # At time i the recorded state and the replay observation precede action i.
            metrics = info["task_metrics"]
            heights.append(metrics["cube_bottom_height_m"])
            tracking_errors.append(obs["joint_position"][1] - joints[index])
            if index in frames:
                add_views(sheet, 4, frames.index(index), obs["images"])
                selected[index] = {"time_s": float(times[index]), "cube_xy_m": metrics["cube_position_world_m"][:2].tolist(),
                                   "min_distance_so_far_m": metrics["min_pad_midpoint_to_cube_center_m"],
                                   "gripper_sim_rad": float(obs["joint_position"][1, 5]),
                                   "gripper_recorded_state_rad": float(joints[index, 5]),
                                   "gripper_recorded_target_rad": float(calibration.to_radians(actions[index])[5])}
            if index == len(times) - 1:
                break
            target = sim_action(data.layout, actions[index], calibration)
            clips.append((target[1] < limits[0]) | (target[1] > limits[1]))
            obs, _, terminated, _, info = env.step(target)
            target_errors.append(obs["joint_position"][1] - np.clip(target[1], *limits))
            if terminated:
                success_frame = index + 1
                heights.append(info["task_metrics"]["cube_bottom_height_m"])
                metrics = info["task_metrics"]
                break

    report = {"episode": episode_id, "calibration": str(calibration_path), "fps": data.fps,
              "initial_cube_xy_m": xy, "estimated_yaw_deg": yaw, "silhouette_iou_on_top_plane": silhouette_iou,
              "initial_qpos_rad": joints[0].tolist(), "frames": len(heights), "selected_frames": selected,
              "min_pad_midpoint_to_cube_center_m": metrics["min_pad_midpoint_to_cube_center_m"],
              "max_simultaneous_contacting_fingers": metrics["max_simultaneous_contacting_fingers"],
              "max_cube_bottom_m": max(heights), "success": metrics["success"], "success_frame": success_frame,
              "action_clip_counts": np.sum(clips, axis=0).tolist(),
              "state_clip_counts": np.sum((joints < limits[0]) | (joints > limits[1]), axis=0).tolist(),
              "mae_vs_recorded_state_rad": np.abs(tracking_errors).mean(axis=0).tolist(),
              "mae_vs_command_after_one_step_rad": np.abs(target_errors).mean(axis=0).tolist()}
    # The first frame places the cube near the negative-Y boundary. Probe
    # lateral error and inward offsets without sampling outside the start cell.
    targets = [sim_action(data.layout, action, calibration) for action in actions[:-1]]
    sensitivity = []
    for dx in (-8, 0, 8):
        for dy in (0, 6, 12):
            x, y = np.array(xy) + np.array([dx, dy]) / 1000
            variant = replace(task, cube_initial_x_m=(x, x), cube_initial_y_m=(y, y))
            with gym.make(data.layout.gym_id, robot_config=robot_config, task_config=variant,
                          sim_config=replace(sim, enable_rendering=False)) as env:
                env.reset(seed=0)
                max_height = 0.0
                for target in targets:
                    _, _, success, _, info = env.step(target)
                    m = info["task_metrics"]
                    max_height = max(max_height, m["cube_bottom_height_m"])
                    if success:
                        break
                sensitivity.append({"offset_mm": [dx, dy], "success": success, "max_cube_bottom_m": max_height,
                                    "contacting_fingers": m["max_simultaneous_contacting_fingers"],
                                    "min_distance_m": m["min_pad_midpoint_to_cube_center_m"]})
    report["position_sensitivity"] = sensitivity
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "replay.json", report)
    sheet.save(directory / "comparison.jpg", quality=92)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--frames", type=int, nargs="+", default=[0, 75, 135, 175])
    parser.add_argument("--calibration", type=Path, default=PROJECT_ROOT / "configs/calibration/lift-sim-nominal.json")
    args = parser.parse_args()
    out = PROJECT_ROOT / "outputs/diagnostics" / f"lift-demo-{args.episode:03d}"
    replay(args.episode, args.frames, args.calibration, out)
    print(out)
