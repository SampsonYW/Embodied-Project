"""File-backed control for an evaluation run, usable from another process."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from embodied_project.workspace import write_json


def _now():
    return datetime.now(timezone.utc).isoformat()


def request_stop(run_dir):
    """Return True when a running evaluation accepts a cooperative stop request."""
    run = Path(run_dir)
    try:
        state = json.loads((run / "run-state.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, NotADirectoryError, json.JSONDecodeError):
        return False
    if state.get("state") not in {"running", "stopping"} or not state.get("supports_stop"):
        return False
    (run / "stop.request").touch(exist_ok=True)
    return True


class RunControl:
    def __init__(self, directory, planned, config_path, workers, cases_by_task):
        self.directory = directory
        config_path = Path(config_path).resolve()
        self.state = {"state": "running", "pid": os.getpid(), "supports_stop": True,
                      "source_config": str(config_path), "workers": workers, "cases_by_task": cases_by_task,
                      "started_at": _now(), "ended_at": None, "planned": planned,
                      "pending": planned, "completed": 0, "errors": 0, "interrupted": 0}
        self.publish()

    def publish(self):
        write_json(self.directory / "run-state.json", self.state)

    def stop_requested(self):
        if self.state["state"] == "stopping":
            return True
        if (self.directory / "stop.request").exists():
            self.state["state"] = "stopping"
            self.publish()
            return True
        return False

    def record(self, result):
        key = {"error": "errors", "interrupted": "interrupted"}.get(result["status"], "completed")
        self.state[key] += 1
        self.state["pending"] -= 1
        self.publish()

    def finish(self, state, message=None):
        self.state.update(state=state, ended_at=_now())
        if message is not None:
            self.state["error"] = message
        self.publish()
