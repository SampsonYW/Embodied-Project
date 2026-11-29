"""Record a local Gym session controlled by an operator, including interrupted attempts."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path

import gymnasium as gym
import numpy as np
import yaml

from embodied_project.experiments.manifest import create_manifest
from embodied_project.evaluation.report import summarize
from embodied_project.sim.recording import SimulationRecorder
from embodied_project.workspace import EVALUATION_OUTPUT, new_run_path, provenance, write_json


class RecordDemonstrations(gym.Wrapper):
    """Each reset starts an attempt. Idle resets do not count as demonstrations."""

    def __init__(self, env, *, output_dir=None):
        super().__init__(env)
        self.folder = Path(output_dir) if output_dir else new_run_path(EVALUATION_OUTPUT)
        self.task = env.unwrapped.task_id
        self.mode = "full" if env.unwrapped.sim_config.enable_rendering else "trajectory"
        self.records = []
        self.writer = None
        self.initial = None
        self.is_open = False
        self.closed = False

    def _publish(self, status):
        planned = len(self.records) + int(self.writer is not None)
        scores = summarize(self.records, planned)
        state = {key: scores[key] for key in ("planned", "completed", "errors", "interrupted", "pending")}
        state.update(state=status, supports_stop=True, pid=os.getpid(), started_at=self.started,
                     cases_by_task={self.task: ["baseline"]})
        if status != "running":
            state["ended_at"] = datetime.now(timezone.utc).isoformat()
        write_json(self.folder / "summary.json", scores)
        write_json(self.folder / "run-state.json", state)

    def _begin(self):
        if self.initial is None:
            raise RuntimeError("Reset the environment before recording another attempt")
        if not self.is_open:
            self.folder.mkdir(parents=True, exist_ok=False)
            self.started = datetime.now(timezone.utc).isoformat()
            write_json(self.folder / "environment.json", provenance() | {"policies": {"keyboard": {
                "id": "keyboard", "label": "键盘示教", "description": "由操作者逐步控制机械臂。"}}})
            self.is_open = True
        obs, info = self.initial
        seed = info["seed"]
        self.episode = {"task": self.task, "case": "baseline", "controller": "keyboard",
                        "observation_source": "operator", "seed": seed, "cell": [0, 0],
                        "region": [[0, 0], [1, 1]], "layout_id": f"x0-y0-s{seed}",
                        "episode_id": f"{self.task}--manual-{len(self.records):04d}--s{seed}",
                        "steps": 0, "metrics": {}, "perturbation": {"name": "baseline"}}
        seeds = list(dict.fromkeys([r["seed"] for r in self.records] + [seed]))
        config = {"jobs": [{"task": self.task, "controller": "keyboard", "recording": self.mode,
                             "seeds": seeds, "cases": [{"name": "baseline"}]}]}
        if not self.records:
            create_manifest(self.folder, "capture", config, title=f"{self.task.title()} · 键盘示教")
        else:
            from embodied_project.experiments.manifest import manifest
            write_json(self.folder / "run.json", dict(manifest(self.folder), config=config))
        path = self.folder / "resolved.yaml"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        temporary.replace(path)
        self.writer = SimulationRecorder(self.folder, self.mode)
        self.writer(self.episode, self.env, 0, obs, info)
        self._publish("running")

    def _finish(self, status, reason):
        if self.writer is None:
            return
        row = dict(self.episode, status=status, termination_reason=reason)
        row["replay"] = self.writer.finalize(row["episode_id"])
        row["trajectory"] = self.writer.trace
        with (self.folder / "episodes.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        self.records.append(row)
        self.writer = self.initial = None
        self._publish("running")

    def reset(self, **kwargs):
        self._finish("failure", "operator_reset")
        if kwargs.get("seed") is None:
            kwargs["seed"] = int(np.random.SeedSequence().generate_state(1)[0])
        self.initial = self.env.reset(**kwargs)
        return self.initial

    def step(self, action):
        if self.writer is None:
            self._begin()
        try:
            obs, reward, terminated, truncated, info = self.env.step(action)
            self.episode["steps"] += 1
            metrics = self.episode["metrics"]
            for name, value in info["task_metrics"].items():
                if np.isscalar(value):
                    metrics[name] = value.item() if isinstance(value, np.generic) else value
            if "cube_bottom_height_m" in metrics:
                metrics["max_cube_bottom_height_m"] = max(metrics.get("max_cube_bottom_height_m", 0),
                                                           metrics["cube_bottom_height_m"])
            self.writer(self.episode, self.env, self.episode["steps"], obs,
                        dict(info, commanded_action=action, reward=reward, terminated=terminated, truncated=truncated))
            if terminated or truncated:
                success = bool(info["task_metrics"]["success"])
                self._finish("success" if success else "failure", "success" if success else "time_limit" if truncated else "terminated")
            return obs, reward, terminated, truncated, info
        except Exception as exc:
            if self.writer is not None:
                self.episode["error"] = str(exc)
                self._finish("error", "error")
            raise

    def stop_requested(self):
        return self.is_open and (self.folder / "stop.request").exists()

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self._finish("interrupted", "user_stop")
            if self.is_open:
                interrupted = self.stop_requested() or (self.records and self.records[-1]["status"] == "interrupted")
                status = "interrupted" if interrupted else "error" if any(r["status"] == "error" for r in self.records) else "completed"
                self._publish(status)
        finally:
            self.env.close()
