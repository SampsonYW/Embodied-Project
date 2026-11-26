"""Validate and submit local work. The worker owns its run after launch."""
from copy import deepcopy
from datetime import datetime, timezone
import os
import subprocess
import sys

from embodied_project.conventions import DEFAULT_ACTION_NOISE_STD_RAD
from embodied_project.workspace import new_run_path, write_json
from .manifest import create_manifest
from .runs import read_run, resolve_run


def validate(root, payload):
    if not isinstance(payload, dict):
        raise ValueError("Expected a job request")
    kind, config = payload.get("kind"), payload.get("config")
    if kind not in ("evaluation", "capture", "training") or not isinstance(config, dict):
        raise ValueError("Choose a job type and configuration")
    base = {"kind": kind, "title": str(payload.get("title", "")).strip()[:140]}
    if kind == "training":
        from embodied_project.training.registry import configure
        resolved, _ = configure(config, root)
        return dict(base, config=resolved)
    from embodied_project.evaluation.config import configure_suite, plan_suite
    noise = 0.0 if kind == "capture" else DEFAULT_ACTION_NOISE_STD_RAD
    resolved = configure_suite(config, root=root, default_noise_std_rad=noise,
                               default_recording="full" if kind == "capture" else "trajectory")
    workers = payload.get("workers", 1)
    if type(workers) is not int or workers < 1:
        raise ValueError("Workers must be a positive integer")
    chosen = payload.get("selection") or {}
    if (not isinstance(chosen, dict) or chosen.keys() - {"episode_ids", "cases"} or
            any(not isinstance(v, list) or not all(isinstance(x, str) for x in v) for v in chosen.values())):
        raise ValueError("Invalid episode or case selection")
    plan = plan_suite(resolved, **chosen)
    return dict(base, config=resolved, workers=workers, selection=chosen, planned=sum(len(items) for _, items in plan))


def submit(root, payload, *, parent=None):
    spec = validate(root, payload)
    training = spec["kind"] == "training"
    if not training:
        from .lineage import training_sources
        spec["training_runs"] = training_sources(root, spec["config"]["jobs"], datetime.now(timezone.utc).isoformat())
    path = new_run_path(root / "outputs" / ("training" if training else "evaluation"))
    path.mkdir(parents=True)
    key = ("t~" if training else "e~") + path.name
    create_manifest(path, parent=parent, **spec)
    try:
        with (path / "run.log").open("wb") as log:
            process = subprocess.Popen([sys.executable, "-m", "embodied_project.experiments.worker", key],
                                       cwd=root, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                       env=dict(os.environ, EMBODIED_PROJECT_ROOT=str(root),
                                                PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8"),
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        write_json(path / "process.json", {"pid": process.pid})
    except OSError as exc:
        write_json(path / "worker.json", {"state": "error", "error": str(exc)})
        raise
    return {"id": key, "kind": spec["kind"]}


def rerun(root, key, selection):
    if not isinstance(selection, dict) or selection.keys() - {"episode_ids", "cases"}:
        raise ValueError("Expected a case or episode selection")
    source = read_run(root, key)
    if not source["rerunnable"]:
        raise ValueError("The policy or its effective run configuration is unavailable")
    payload = {"kind": source["kind"], "config": deepcopy(source["config"]),
               "title": "复测 · " + source["title"], "workers": source["control"].get("workers", 1),
               "selection": selection or source["request"].get("selection", {})}
    return submit(root, payload, parent=key)


def stop(root, key):
    path = resolve_run(root, key)
    if read_run(root, key)["state"] not in {"running", "queued", "stopping"}:
        raise ValueError("This run has already ended")
    (path / "stop.request").touch(exist_ok=True)
    return {"id": key, "state": "stopping"}
