"""Submit work to this machine using the same service as the browser."""
import argparse
from pathlib import Path
import time

import yaml

from embodied_project.workspace import PROJECT_ROOT
from .jobs import stop, submit
from .runs import read_run, resolve_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("capture", "evaluation", "training"))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--title", default="")
    parser.add_argument("--wait", action="store_true", help="Wait for the submitted process to finish")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    job = submit(PROJECT_ROOT, {"kind": args.kind, "config": config, "workers": args.workers, "title": args.title})
    key = job["id"]
    print(f"{key}\n{resolve_run(PROJECT_ROOT, key)}", flush=True)
    if args.wait:
        try:
            while True:
                run = read_run(PROJECT_ROOT, key)
                if run["state"] in ("completed", "interrupted", "error"):
                    print(run.get("error") or run["state"])
                    return 0 if run["state"] == "completed" else 1
                time.sleep(0.5)
        except KeyboardInterrupt:
            stop(PROJECT_ROOT, key)
            return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
