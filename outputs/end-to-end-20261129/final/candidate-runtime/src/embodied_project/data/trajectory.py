"""One episode on its original clock. Actions at index t lead to observation t+1."""
from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np


@dataclass
class Trajectory:
    metadata: dict
    times: np.ndarray
    states: np.ndarray
    actions: np.ndarray
    executed: np.ndarray | None = None
    rewards: np.ndarray | None = None
    terminated: np.ndarray | None = None
    truncated: np.ndarray | None = None
    paths: dict = field(default_factory=dict)
    orientations: dict = field(default_factory=dict)

    def __post_init__(self):
        n = len(self.times)
        d = len(self.metadata["joints"])
        if (not n or self.times.shape != (n,) or self.states.shape != (n, d) or
                not np.isfinite(self.times).all() or np.any(np.diff(self.times) <= 0)):
            raise ValueError("Invalid episode clock or joint layout")
        if self.actions.shape not in ((n - 1, d), (n, d)):
            raise ValueError("Actions must align with the source observations")
        if self.executed is not None and self.executed.shape != (n - 1, d):
            raise ValueError("Executed targets must align with transitions")
        for values in (self.rewards, self.terminated, self.truncated):
            if values is not None and values.shape != (n - 1,):
                raise ValueError("Transition fields must have one value per step")
        if any(track.shape != (n, 3) for track in self.paths.values()):
            raise ValueError("World paths must provide one XYZ position per frame")
        for name, rotation in self.orientations.items():
            if (name not in self.paths or rotation.shape != (n, 4) or
                    not np.allclose(np.linalg.norm(rotation, axis=1), 1, atol=1e-4)):
                raise ValueError(f"Expected a unit WXYZ quaternion for each position of {name}")

    def transition(self, index):
        if not 0 <= index < len(self.times) - 1:
            raise IndexError("Transition outside this episode")
        return {"state": self.states[index], "next_state": self.states[index + 1],
                "action": self.actions[index], "time_s": self.times[index],
                **{("reward" if name == "rewards" else name): value[index] for name in ("executed", "rewards", "terminated", "truncated")
                   if (value := getattr(self, name)) is not None}}

    def timeline(self):
        result = dict(self.metadata, times=self.times.tolist(), states=self.states.tolist(),
                      actions=self.actions.tolist(), paths={k: v.tolist() for k, v in self.paths.items()})
        for name in ("executed", "rewards", "terminated", "truncated"):
            values = getattr(self, name)
            if values is not None:
                result[name] = values.tolist()
        return result

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fields = {key: value for key in ("times", "states", "actions", "executed", "rewards", "terminated", "truncated")
                  if (value := getattr(self, key)) is not None}
        pending = path.with_suffix(".part")
        with pending.open("wb") as stream:
            np.savez_compressed(stream, format=1, metadata=json.dumps(self.metadata, ensure_ascii=False),
                                **fields, **{"xyz_" + k: v for k, v in self.paths.items()},
                                **{"quat_" + k: v for k, v in self.orientations.items()})
        pending.replace(path)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            if int(data["format"]) != 1:
                raise ValueError("Unknown trajectory format")
            fields = {k: data[k] for k in data if k not in ("format", "metadata") and not k.startswith(("xyz_", "quat_"))}
            return cls(json.loads(str(data["metadata"])), **fields,
                       paths={k[4:]: data[k] for k in data if k.startswith("xyz_")},
                       orientations={k[5:]: data[k] for k in data if k.startswith("quat_")})
