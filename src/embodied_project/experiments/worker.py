"""Independent process entry for a previously validated local submission."""
import os
import sys
import traceback

from embodied_project.workspace import PROJECT_ROOT, write_json
from .manifest import manifest
from .runs import read_json, resolve_run


def main():
    key = sys.argv[1]
    path = resolve_run(PROJECT_ROOT, key)
    spec = manifest(path)
    write_json(path / "worker.json", {"state": "running", "pid": os.getpid()})
    try:
        if spec["kind"] == "training":
            from embodied_project.training.runner import run_training
            run_training(spec["config"], output_dir=path)
        else:
            from embodied_project.evaluation.runner import run_suite
            run_suite(spec["config"], output_dir=path, workers=spec["workers"], **spec["selection"])
        state = read_json(path / "run-state.json")["state"]
        write_json(path / "worker.json", {"state": state})
    except BaseException as exc:
        write_json(path / "worker.json", {"state": "error", "error": f"{type(exc).__name__}: {exc}"})
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
