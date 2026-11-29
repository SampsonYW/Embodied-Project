"""Open real demonstrations or locally captured episodes with the same access pattern."""
import json
from pathlib import Path

import numpy as np

from .trajectory import Trajectory


class RecordedDataset:
    def __init__(self, source, task):
        self.episodes = {}
        candidates = [source] if source.is_file() else sorted((source / "trajectories").glob("*.npz"))
        for file in candidates:
            with np.load(file, allow_pickle=False) as archive:
                meta = json.loads(str(archive["metadata"]))
            if meta["task"] == task:
                self.episodes[meta["episode_id"]] = file
        if not self.episodes:
            raise ValueError(f"No recorded {task} trajectories in {source}")

    def read_episode(self, episode_id):
        return Trajectory.load(self.episodes[episode_id])

    def video_frames(self, episode_id, camera, start_frame=0):
        from embodied_project.replay import Replay
        file = self.episodes[episode_id]
        replay = Replay(file.parents[1], episode_id)
        if camera not in replay.cameras or start_frame not in replay.steps:
            raise ValueError("Camera or starting frame unavailable")
        for index in replay.steps:
            if index >= start_frame:
                yield np.asarray(replay.read(index).images[camera])

    def synchronized_frames(self, episode_id, cameras, start_frame=0):
        from embodied_project.replay import Replay
        replay = Replay(self.episodes[episode_id].parents[1], episode_id)
        if not set(cameras).issubset(replay.cameras):
            raise ValueError(f"Missing requested RGB streams in episode {episode_id}")
        for index in replay.steps:
            if index >= start_frame:
                images = replay.read(index).images
                yield index, {name: np.asarray(images[name]) for name in cameras}


def open_dataset(source, *, task):
    source = Path(source)
    if (source / "meta/info.json").is_file():
        from .eai import EaiDataset
        return EaiDataset(source, task=task)
    return RecordedDataset(source, task)
