"""Record policy-camera frames and scene poses; replay without a running simulator."""
from dataclasses import dataclass, fields
from io import BytesIO
import json
from pathlib import Path
from urllib.parse import quote, unquote

import numpy as np
from PIL import Image

from embodied_project.workspace import write_json
from .geometry import SceneGeometry


def _episode_dir(run_dir, episode_id):
    return Path(run_dir) / "replays" / ("ep-" + quote(episode_id, safe=""))


def _publish(path, **arrays):
    # Readers can seek while recording. Only publish complete archives.
    temporary = path.with_suffix(".part")
    with temporary.open("wb") as stream:
        np.savez(stream, **arrays)
    temporary.replace(path)


def available_episodes(run_dir):
    root = Path(run_dir) / "replays"
    return sorted(unquote(p.parent.name[3:]) for p in root.glob("ep-*/scene.npz"))


def episode_context(run_dir, episode_id):
    return json.loads((_episode_dir(run_dir, episode_id) / "episode.json").read_bytes())


class ReplayWriter:
    def __init__(self, run_dir):
        self.run_dir = Path(run_dir)
        self.episode_id = None
        self.frames = 0

    def begin(self, episode, cameras, geometry, fps):
        episode_id = episode["episode_id"]
        self.folder = _episode_dir(self.run_dir, episode_id)
        self.folder.mkdir(parents=True, exist_ok=False)
        self.cameras = tuple(cameras)
        write_json(self.folder / "episode.json", episode)
        _publish(self.folder / "scene.npz", cameras=np.array(self.cameras), fps=float(fps),
                 **{f.name: getattr(geometry, f.name) for f in fields(geometry)})
        self.episode_id = episode_id

    def append(self, step, time_s, images, poses):
        if step != self.frames:
            raise ValueError(f"Expected control step {self.frames}, received {step}")
        encoded = {}
        for name in self.cameras:
            buffer = BytesIO()
            Image.fromarray(images[name]).save(buffer, format="PNG", compress_level=1)
            encoded[name] = np.frombuffer(buffer.getvalue(), dtype=np.uint8)
        _publish(self.folder / f"step-{step:07d}.npz", time_s=time_s,
                 poses=poses, **encoded)
        self.frames += 1

    def finalize(self, episode_id):
        if self.episode_id != episode_id:
            return None
        frames = self.frames
        self.frames = 0
        self.episode_id = None
        if not frames:
            return None
        if sum(1 for _ in self.folder.glob("step-*.npz")) != frames:
            raise ValueError("Recorded frame count differs from the published replay")
        return {"path": self.folder.relative_to(self.run_dir).as_posix(), "frames": frames}


@dataclass
class ReplayFrame:
    time_s: float
    images: dict[str, Image.Image]
    poses: np.ndarray


class Replay:
    def __init__(self, run_dir, episode_id):
        self.folder = _episode_dir(run_dir, episode_id)
        with np.load(self.folder / "scene.npz", allow_pickle=False) as archive:
            self.fps = float(archive["fps"])
            self.cameras = tuple(archive["cameras"].tolist())
            self.geometry = SceneGeometry(**{f.name: archive[f.name] for f in fields(SceneGeometry)})
        self.refresh()

    def refresh(self):
        self.steps = tuple(sorted(int(p.stem[5:]) for p in self.folder.glob("step-*.npz")))

    def read(self, step):
        with np.load(self.folder / f"step-{step:07d}.npz", allow_pickle=False) as archive:
            images = {}
            for name in self.cameras:
                with Image.open(BytesIO(archive[name].tobytes())) as image:
                    images[name] = image.convert("RGB")
            return ReplayFrame(float(archive["time_s"]), images, archive["poses"])

    def orbit(self, frame, azimuth, elevation, zoom, size=(640, 420)):
        return self.geometry.orbit(frame.poses, azimuth, elevation, zoom, size)
