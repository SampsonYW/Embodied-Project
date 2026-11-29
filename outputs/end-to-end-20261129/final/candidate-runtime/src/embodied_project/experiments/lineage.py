"""Identify optional training artifacts once, when an evaluation is published."""
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256

from .manifest import manifest
from .runs import read_json


@lru_cache(maxsize=256)
def _artifact_digest(path, size, mtime_ns, ctime_ns):
    """A new file revision gets a new cache key; large weights are read in chunks."""
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def training_sources(root, jobs, evaluated_at):
    wanted = {job["task"]: job["parameters"] for job in jobs
              if job.get("parameters", {}).get("artifact") and job["parameters"].get("sha256")}
    if not wanted:
        return {}
    training_root = (root / "outputs/training").resolve()
    direct = {}
    for task, parameters in wanted.items():
        path = (root / parameters["artifact"]).resolve()
        if path.is_relative_to(training_root):
            direct[task] = path
    matches = defaultdict(list)
    for file in training_root.glob("*/run.json"):
        directory = file.parent
        spec = manifest(directory)
        if spec is None or spec["kind"] != "training":
            continue
        key = "t~" + directory.name
        task = spec["config"]["task"]
        if task not in wanted or spec["created_at"] > evaluated_at:
            continue
        finished = read_json(directory / "run-state.json", {}).get("ended_at")
        if finished and finished > evaluated_at:
            continue
        result = read_json(directory / "result.json", {})
        for artifact in set(result.get("artifacts", {}).values()):
            file = (directory / artifact).resolve()
            if (task in direct and file != direct[task]) or not file.is_relative_to(directory.resolve()):
                continue
            if not file.is_file():
                continue
            stat = file.stat()
            if _artifact_digest(file, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns) == wanted[task]["sha256"]:
                matches[task].append({"id": key, "title": spec["title"]})
                break
    return {task: sources[0] for task, sources in matches.items() if len(sources) == 1}
