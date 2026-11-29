"""Run a locally registered trainer and publish arbitrary scalar metrics and artifacts."""
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path

import yaml

from embodied_project.experiments.manifest import create_manifest, manifest
from embodied_project.plugins import describe, provider_metadata
from embodied_project.workspace import PROJECT_ROOT, new_run_path, provenance, write_json
from .registry import configure


class TrainingContext:
    def __init__(self, directory, recipe, root):
        self.root = root
        self.directory = directory
        self.task = recipe["task"]
        self.seed = recipe["seed"]
        self.dataset = (root / recipe["dataset"]).resolve() if recipe.get("dataset") else None

    def stop_requested(self):
        return (self.directory / "stop.request").exists()

    def report(self, step, **metrics):
        if type(step) is not int or step < 0 or not metrics or not all(math.isfinite(v) for v in metrics.values()):
            raise ValueError("Report a non-negative step and finite numeric metrics")
        row = {"step": step, "metrics": {key: float(v) for key, v in metrics.items()}}
        with (self.directory / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        print(json.dumps(row, ensure_ascii=False), flush=True)

    def open_dataset(self):
        from embodied_project.data import open_dataset
        if self.dataset is None:
            raise ValueError("This trainer has not requested a dataset")
        return open_dataset(self.dataset, task=self.task)

    def record_metadata(self, **values):
        file = self.directory / "environment.json"
        data = json.loads(file.read_text(encoding="utf-8"))
        data.setdefault("training", {}).update(values)
        write_json(file, data)

    def environment(self, *, cameras=False, on_demand=False, robot=None, scene=None):
        from embodied_project.sim.scenarios import make_environment
        return make_environment(self.task, cameras=cameras, on_demand=on_demand, robot=robot, scene=scene)


def run_training(recipe, *, output_dir=None, root=PROJECT_ROOT):
    config, spec = configure(recipe, root)
    directory = Path(output_dir) if output_dir else new_run_path(root / "outputs/training")
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "resolved.yaml").open("x", encoding="utf-8") as stream:
        yaml.safe_dump(config, stream, sort_keys=False, allow_unicode=True)
    if manifest(directory) is None:
        create_manifest(directory, "training", config)
    now = lambda: datetime.now(timezone.utc).isoformat()
    state = {"state": "running", "pid": os.getpid(), "supports_stop": True, "started_at": now()}
    write_json(directory / "run-state.json", state)
    try:
        environment = provenance(root)
        environment["trainer"] = describe(spec) | provider_metadata(spec.id, spec.run)
        if config.get("dataset"):
            from hashlib import sha256
            source = root / config["dataset"]
            dataset_manifest = source / "meta/info.json" if source.is_dir() else source
            environment["dataset"] = {"source": config["dataset"]}
            if dataset_manifest.is_file():
                environment["dataset"]["manifest_sha256"] = sha256(dataset_manifest.read_bytes()).hexdigest()
        write_json(directory / "environment.json", environment)
        context = TrainingContext(directory, config, root)
        artifacts = {} if context.stop_requested() else (spec.run(context, config["parameters"]) or {})
        if not isinstance(artifacts, dict):
            raise ValueError("A trainer returns a mapping of artifact names to local files")
        paths = {}
        for name, item in artifacts.items():
            path = (directory / item).resolve()
            if not path.is_relative_to(directory.resolve()) or not path.is_file():
                raise ValueError(f"Missing training artifact {name}")
            paths[name] = path.relative_to(directory.resolve()).as_posix()
        write_json(directory / "result.json", {"artifacts": paths})
        state["state"] = "interrupted" if context.stop_requested() else "completed"
    except BaseException as exc:
        state.update(state="error", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(directory / "run-state.json", dict(state, ended_at=now()))
    return directory
