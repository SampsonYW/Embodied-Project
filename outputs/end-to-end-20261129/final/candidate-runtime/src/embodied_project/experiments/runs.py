"""Query runs through their explicit manifest and published lifecycle state."""
import json
import re
from urllib.parse import quote

from embodied_project.evaluation.report import summarize
from embodied_project.evaluation.results import records
from .manifest import manifest
from .process import alive

_COMPONENT = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]*\Z")
_FOLDERS = {"e": "evaluation", "t": "training"}


def components(key, count=None):
    parts = key.split("~")
    if (count is not None and len(parts) != count) or not all(_COMPONENT.fullmatch(p) for p in parts):
        raise ValueError("Invalid local resource ID")
    return parts


def read_json(file, fallback=None):
    return json.loads(file.read_bytes()) if file.is_file() else fallback


def resolve_run(root, key):
    prefix, name = components(key, 2)
    if prefix not in _FOLDERS:
        raise ValueError("Invalid run type")
    parent = (root / "outputs" / _FOLDERS[prefix]).resolve()
    path = (parent / name).resolve()
    if path.parent != parent or manifest(path) is None:
        raise FileNotFoundError(key)
    return path


def directories(root, prefixes=("e", "t")):
    for prefix in prefixes:
        folder = _FOLDERS[prefix]
        for file in (root / "outputs" / folder).glob("*/run.json"):
            path = file.parent
            if _COMPONENT.fullmatch(path.name) and manifest(path) is not None:
                yield prefix + "~" + path.name, path


def summary_row(key, path, spec=None, environment=None):
    spec = spec or manifest(path)
    if spec is None:
        raise FileNotFoundError(key)
    kind, config = spec["kind"], spec["config"]
    jobs = config.get("jobs", [])
    task_ids = [config["task"]] if kind == "training" else list(dict.fromkeys(j["task"] for j in jobs))
    policy_ids = list(dict.fromkeys(j["controller"] for j in jobs))
    environment = read_json(path / "environment.json", {}) if environment is None else environment
    labels = {pid: value["label"] for pid, value in environment.get("policies", {}).items() if "label" in value}
    trainer_label = environment.get("trainer", {}).get("label")
    state = read_json(path / "run-state.json", {})
    worker = read_json(path / "worker.json", {})
    status = state.get("state") or worker.get("state", "queued")
    issue = worker.get("error") or state.get("error")
    if worker.get("state") == "error":
        status = "error"
    elif status in ("queued", "running", "stopping"):
        pid = worker.get("pid") or state.get("pid") or read_json(path / "process.json", {}).get("pid")
        if pid and not alive(pid):
            status, issue = "error", "本机作业进程已退出。"
        elif (path / "stop.request").exists():
            status = "stopping"
    return {"id": key, "kind": kind, "title": spec["title"], "task": ", ".join(task_ids),
            "task_ids": task_ids, "policy_ids": policy_ids, "trainer": config.get("trainer"),
            "policy_labels": labels, "trainer_label": trainer_label,
            "state": status, "started_at": spec["created_at"], "error": issue}


def list_runs(root, prefixes=("e", "t")):
    return sorted((summary_row(k, p) for k, p in directories(root, prefixes)), key=lambda row: row["started_at"], reverse=True)


def tail(path, limit=32768):
    if not path.is_file():
        return ""
    with path.open("rb") as stream:
        stream.seek(max(0, stream.seek(0, 2) - limit))
        return stream.read().decode("utf-8", errors="replace")


def read_run(root, key):
    path = resolve_run(root, key)
    spec = manifest(path)
    state = read_json(path / "run-state.json", {})
    environment = read_json(path / "environment.json", {})
    detail = dict(summary_row(key, path, spec, environment), config=spec["config"], request=spec, control=state,
                  environment=environment, log=tail(path / "run.log"),
                  episodes=[], summary={}, training_runs={}, rerunnable=False,
                  stop_requested=(path / "stop.request").exists())
    if spec["kind"] == "training":
        detail["result"] = read_json(path / "result.json", {})
        detail["metrics"] = list(records(path / "metrics.jsonl"))
        return detail
    rows = list(records(path / "episodes.jsonl"))
    for row in rows:
        row["trajectory_id"] = f"sim~{path.name}~{row['episode_id']}" if row.get("trajectory") else None
        if row.get("replay") and not (path / "replays" / ("ep-" + quote(row["episode_id"], safe="")) / "scene.npz").is_file():
            row["replay"] = None
    detail["episodes"] = rows
    detail["summary"] = read_json(path / "summary.json") or summarize(rows, state.get("planned", spec["planned"] or 0))
    detail["training_runs"] = spec.get("training_runs", {})
    jobs = spec["config"]["jobs"]
    detail["rerunnable"] = bool(jobs) and all({"seeds", "cases", "grid"} <= job.keys() for job in jobs)
    return detail
