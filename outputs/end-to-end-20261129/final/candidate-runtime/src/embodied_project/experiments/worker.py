"""Independent process entry for a previously validated local submission."""
import argparse
import os
from pathlib import Path
import traceback

from embodied_project.workspace import PROJECT_ROOT, write_json
from .manifest import manifest
from .runs import read_json, resolve_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key")
    parser.add_argument("--workspace",type=Path,default=PROJECT_ROOT)
    args=parser.parse_args()
    path = resolve_run(args.workspace, args.key)
    spec = manifest(path)
    write_json(path / "worker.json", {"state": "running", "pid": os.getpid()})
    try:
        if spec["kind"] == "training":
            from embodied_project.training.runner import run_training
            run_training(spec["config"], output_dir=path)
        else:
            from embodied_project.evaluation.runner import run_suite
            run_suite(spec["config"], output_dir=path, workers=spec["workers"], root=args.workspace, **spec["selection"])
        state = read_json(path / "run-state.json")["state"]
        write_json(path / "worker.json", {"state": state})
    except BaseException as exc:
        write_json(path / "worker.json", {"state": "error", "error": f"{type(exc).__name__}: {exc}"})
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
