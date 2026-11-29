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


def submit(root, payload, *, parent=None, released_source=None):
    spec = validate(root, payload)
    training = spec["kind"] == "training"
    if not training:
        from .lineage import training_sources
        spec["training_runs"] = training_sources(root, spec["config"]["jobs"], datetime.now(timezone.utc).isoformat())
    path = new_run_path(root / "outputs" / ("training" if training else "evaluation"))
    path.mkdir(parents=True)
    key = ("t~" if training else "e~") + path.name
    runtime, provenance = released_source if released_source is not None else (None,None)
    create_manifest(path, parent=parent, provenance=provenance, **spec)
    try:
        command = [sys.executable, "-m", "embodied_project.experiments.worker", key]
        env = dict(os.environ, EMBODIED_PROJECT_ROOT=str(root), PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        if runtime is not None:
            command.extend(["--workspace",str(root)])
            env.update(EMBODIED_PROJECT_ROOT=str(runtime),PYTHONPATH=str(runtime/"src"))
        with (path / "run.log").open("wb") as log:
            process = subprocess.Popen(command, cwd=runtime or root, stdout=log, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, env=env,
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
    provenance = source["request"].get("provenance") or {}
    context = None
    if "frozen_release" in provenance:
        # Only a previously published local release can authorize its archived executable tree.
        # An incoming evaluation recipe can select typed data assets, never a Python search path.
        from embodied_project.evaluation.config import policy_asset_root
        from embodied_project.strategies.control.release_assets import read, verify_files
        jobs = payload["config"]["jobs"]
        reference = provenance["frozen_release"]
        if (len(jobs)!=1 or jobs[0].get("frozen_release")!=reference or reference.get("sha256")!=provenance.get("deployment_sha256")
                or jobs[0]["task"]!=provenance.get("task") or jobs[0]["parameters"].get("sha256")!=provenance.get("actor_sha256")):
            raise ValueError("Published workbench provenance disagrees with the frozen source")
        runtime = policy_asset_root(jobs[0],root)
        manifest = read(root/reference["manifest"])
        verify_files(runtime,manifest["common"])
        context = runtime,provenance
    return submit(root, payload, parent=key, released_source=context)


def stop(root, key):
    path = resolve_run(root, key)
    if read_run(root, key)["state"] not in {"running", "queued", "stopping"}:
        raise ValueError("This run has already ended")
    (path / "stop.request").touch(exist_ok=True)
    return {"id": key, "state": "stopping"}
