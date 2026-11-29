"""Rebuild the published vision components from their supervised inputs."""
import argparse
import shlex
import subprocess
import sys
from pathlib import Path

from embodied_project.workspace import PROJECT_ROOT
from .recipe import alignment_steps, bind_models, front_steps, wrist_steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "wrist", "front", "alignment", "bind"), default="all")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--front-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    root, out = PROJECT_ROOT, args.output.resolve()
    if args.workers < 1:
        parser.error("--workers must be positive")
    full = args.stage == "all"
    stages = {"wrist": wrist_steps(root, out, args.device),
              "front": front_steps(root, out, args.front_device, new_wrist=full),
              "alignment": alignment_steps(root, out, args.device, args.workers, new_wrist=full)}
    for stage, steps in stages.items():
        if full or args.stage == stage:
            for module, options in steps:
                cmd = [sys.executable, "-m", "embodied_project.training." + module]
                for key, value in options.items():
                    if value is False:
                        continue
                    cmd.append("--" + key.replace("_", "-"))
                    if value is not True:
                        cmd.extend(str(x) for x in (value if isinstance(value, list) else [value]))
                print(shlex.join(cmd), flush=True)
                if not args.plan:
                    subprocess.run(cmd, cwd=root, check=True)
    if (full or args.stage == "bind") and not args.plan:
        print(bind_models(root, out))


if __name__ == "__main__":
    main()
