"""Episode-level access to the course LeRobot v3 Parquet and video shards."""

import json
from contextlib import ExitStack, closing
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq

from embodied_project.tasks import TASKS
from .trajectory import Trajectory


def split_episodes(episode_ids, seed=0, *, validation_fraction=0.1, test_fraction=0.1):
    """Split whole demonstrations, independent of input order (80/10/10 by default)."""
    ids = sorted(episode_ids)
    if len(ids) < 3 or len(set(ids)) != len(ids):
        raise ValueError("Expected at least three distinct episode IDs")
    shuffled = np.random.default_rng(seed).permutation(ids).tolist()
    if not (0 < validation_fraction < 1 and 0 < test_fraction < 1 - validation_fraction):
        raise ValueError("Invalid held-out fractions")
    n_test = max(1, int(len(ids) * test_fraction))
    end_validation = n_test + max(1, int(len(ids) * validation_fraction))
    if end_validation >= len(ids):
        raise ValueError("No episodes left for training")
    return {
        "train": tuple(shuffled[end_validation:]),
        "validation": tuple(shuffled[n_test:end_validation]),
        "test": tuple(shuffled[:n_test]),
    }


class EaiDataset:
    def __init__(self, root, *, task):
        self.root = Path(root)
        self.layout = TASKS[task]
        self.info = json.loads((self.root / "meta/info.json").read_text(encoding="utf-8"))
        if self.info["codebase_version"] != "v3.0":
            raise ValueError("Expected a LeRobot v3.0 dataset")
        self.fps = self.info["fps"]
        features = self.info["features"]
        self.orders = {}
        expected = self.layout.joint_fields
        for key in ("observation.state", "action"):
            names = features[key]["names"]
            if sorted(names) != sorted(expected):
                raise ValueError(f"Unexpected {key} joint names: {names}")
            self.orders[key] = [names.index(name) for name in expected]
        self.video_keys = ["observation.images." + self.layout.course_camera(camera)
                           for camera in self.layout.cameras]
        columns = ["episode_index", "tasks", "length", "data/chunk_index", "data/file_index"]
        for key in self.video_keys:
            if features[key]["info"]["video.fps"] != self.fps:
                raise ValueError(f"Frame rate differs for {key}")
            columns.extend(f"videos/{key}/{field}" for field in
                           ("chunk_index", "file_index", "from_timestamp", "to_timestamp"))
        files = sorted((self.root / "meta/episodes").glob("chunk-*/*.parquet"))
        rows = pq.read_table(files, columns=columns).to_pylist()
        self.episodes = {row["episode_index"]: row for row in rows}
        if len(self.episodes) != len(rows) or len(rows) != self.info["total_episodes"]:
            raise ValueError("Episode index is duplicated or incomplete")

    def _path(self, row, kind, key=None):
        prefix = "data" if kind == "data" else f"videos/{key}"
        return self.root / self.info[f"{kind}_path"].format(
            chunk_index=row[f"{prefix}/chunk_index"], file_index=row[f"{prefix}/file_index"],
            video_key=key,
        )

    def read_joints(self, episode_id):
        row = self.episodes[episode_id]
        columns = ["frame_index", "timestamp", *self.orders]
        table = pq.read_table(self._path(row, "data"), columns=columns,
                              filters=[("episode_index", "=", episode_id)]).sort_by("frame_index")
        indices = np.arange(row["length"])
        times = table["timestamp"].to_numpy()
        if not np.array_equal(table["frame_index"].to_numpy(), indices) or not np.allclose(
            times, indices / self.fps, atol=1e-5, rtol=0
        ):
            raise ValueError(f"Invalid frame sequence in episode {episode_id}")
        arrays = []
        for key, order in self.orders.items():
            values = np.asarray(table[key].to_pylist(), dtype=np.float32)[:, order]
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite {key} in episode {episode_id}")
            arrays.append(values)
        states, actions = arrays
        return times, states, actions

    def video_frames(self, episode_id, camera, start_frame=0):
        """Yield original RGB frames for one camera, aligned to episode frame indices."""
        with closing(self._decoded_frames(episode_id, camera, start_frame)) as stream:
            for frame in stream:
                yield frame.to_ndarray(format="rgb24")

    def _decoded_frames(self, episode_id, camera, start_frame):
        row = self.episodes[episode_id]
        key = "observation.images." + self.layout.course_camera(camera)
        if key not in self.video_keys:
            raise ValueError(f"Unknown camera {camera}")
        prefix = f"videos/{key}"
        start = row[f"{prefix}/from_timestamp"]
        first = round(start * self.fps)
        stop = round(row[f"{prefix}/to_timestamp"] * self.fps)
        if stop - first != row["length"]:
            raise ValueError(f"Video duration disagrees with episode length for {key}")
        if not 0 <= start_frame < row["length"]:
            raise IndexError("Frame outside this episode")
        with av.open(str(self._path(row, "video", key))) as container:
            stream = container.streams.video[0]
            container.seek(int(((first + start_frame) / self.fps) / stream.time_base), stream=stream, backward=True)
            count = start_frame
            for frame in container.decode(stream):
                index = round(frame.pts * frame.time_base * self.fps) - first
                if index < start_frame:
                    continue
                if index != count:
                    raise ValueError(f"Discontinuous video timestamps for {key}")
                yield frame
                count += 1
                if count == row["length"]:
                    return
            raise ValueError(f"Video ended early for {key} in episode {row['episode_index']}")

    def video_location(self, episode_id, camera):
        row = self.episodes[episode_id]
        key = "observation.images." + self.layout.course_camera(camera)
        if key not in self.video_keys:
            raise ValueError(f"Unknown camera {camera}")
        return self._path(row, "video", key), row[f"videos/{key}/from_timestamp"]

    def synchronized_frames(self, episode_id, cameras, start_frame=0):
        """Yield source frame indices and all requested cameras at the same exposure index."""
        with ExitStack() as stack:
            streams = [stack.enter_context(closing(self.video_frames(episode_id, c, start_frame))) for c in cameras]
            for index, frames in enumerate(zip(*streams, strict=True), start_frame):
                yield index, dict(zip(cameras, frames))

    def synchronized_frames_at(self, episode_id, cameras, indices):
        """Decode sequentially and convert only requested exposures to full-resolution RGB."""
        indices = np.asarray(indices)
        if indices.ndim != 1:
            raise ValueError("Expected a vector of frame indices")
        if not len(indices):
            return
        if (indices.dtype.kind not in "iu" or np.any(indices[1:] <= indices[:-1]) or indices[0] < 0
                or indices[-1] >= self.episodes[episode_id]["length"]):
            raise ValueError("Expected increasing frame indices inside the episode")
        first = int(indices[0])
        wanted = iter(indices)
        next_index = next(wanted)
        with ExitStack() as stack:
            streams = [stack.enter_context(closing(self._decoded_frames(episode_id, c, first))) for c in cameras]
            for index, frames in enumerate(zip(*streams, strict=True), first):
                if index == next_index:
                    yield index, {c: frame.to_ndarray(format="rgb24") for c, frame in zip(cameras, frames, strict=True)}
                    next_index = next(wanted, None)
                    if next_index is None:
                        return

    def read_episode(self, episode_id):
        row = self.episodes[episode_id]
        times, states, actions = self.read_joints(episode_id)
        meta = {"source": "eai", "task": self.layout.task, "episode_id": episode_id,
                "prompt": row["tasks"][0], "fps": self.fps, "unit": "EAI .pos",
                "joints": list(self.layout.joint_fields), "cameras": list(self.layout.cameras)}
        return Trajectory(meta, times, states, actions)

    def train_statistics(self, train_ids):
        """Fit joint statistics on an explicit ID split without decoding video."""
        states, actions = [], []
        for episode_id in train_ids:
            _, state, action = self.read_joints(episode_id)
            states.append(state)
            actions.append(action)
        if not states:
            raise ValueError("Empty training split")
        stats = {}
        for key, rows in (("state", states), ("action", actions)):
            values = np.concatenate(rows)
            stats[key + "_mean"] = values.mean(axis=0, dtype=np.float64).astype(np.float32)
            std = values.std(axis=0, dtype=np.float64).astype(np.float32)
            stats[key + "_std"] = np.where(std < 1e-6, 1.0, std)
        return stats
