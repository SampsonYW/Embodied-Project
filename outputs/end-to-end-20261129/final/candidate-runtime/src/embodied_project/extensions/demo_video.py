"""Export a synchronized EAI demonstration for playback in a video player."""
import argparse
from pathlib import Path

from embodied_project.data.eai import EaiDataset
from embodied_project.replay.video import export_demonstration
from embodied_project.workspace import PROJECT_ROOT


def export_demo(task, episode, destination):
    data = EaiDataset(PROJECT_ROOT / "datasets/eai" / task, task=task)
    if episode not in data.episodes:
        raise ValueError(f"Unknown {task} episode {episode}")
    return export_demonstration(data, episode, destination), data.fps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("lift", "stack", "sort"), default="lift")
    parser.add_argument("--episode", type=int, default=0)
    args = parser.parse_args()
    path = PROJECT_ROOT / "outputs/demos" / f"{args.task}-{args.episode:03d}.mp4"
    length, fps = export_demo(args.task, args.episode, path)
    print(f"{path} ({length} frames, {fps} fps)")


if __name__ == "__main__":
    main()
