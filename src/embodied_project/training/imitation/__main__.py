"""Prepare or run the three-task imitation recipe using the existing dedicated trainers."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import yaml

from embodied_project.artifacts import digest
from embodied_project.workspace import PROJECT_ROOT


def training_steps(recipe, task, stage, output, device, collector_device, workers):
    if stage == "placement" and task not in ("all", "stack"):
        raise ValueError("Precision placement belongs to Stack")
    steps = []
    if stage != "placement":
        for name, options in recipe["tasks"].items():
            if task in ("all", name):
                steps.append(("contact", dict(
                    recipe["contact"], **options, task=name, output=output/name/"contact",
                    device=device, collector_device=collector_device, workers=workers)))
    if task in ("all", "stack") and stage != "contact":
        placement = recipe["stack_placement"]
        stack = output/"stack"
        steps.append(("collect_placement", dict(placement["collect"], prefix=stack/"contact/bc.pt",
                      bc_vision=recipe["tasks"]["stack"]["bundle"], output=stack/"placement-demos",
                      device=collector_device, workers=workers)))
        steps.append(("placement", dict(placement["fit"], features=stack/"placement-demos/precision_features.npz",
                      output=stack/"placement", device=device)))
    return steps


def main(argv=None, *, stop_requested=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT/"configs/training/metric-imitation.yaml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", choices=("all", "lift", "stack", "sort"), default="all")
    parser.add_argument("--stage", choices=("all", "contact", "placement"), default="all")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--collector-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, help="Override the published imitation seed")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--plan", action="store_true", help="Print the resolved steps without creating files or loading models")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    recipe = yaml.safe_load(args.config.read_bytes())
    steps = training_steps(recipe, args.task, args.stage, args.output, args.device, args.collector_device, args.workers)
    if args.seed is not None:
        for _, options in steps:
            if "seed" in options:
                options["seed"] = args.seed
    if args.plan:
        print(json.dumps([dict(module=module, parameters=p) for module, p in steps], indent=2, default=str))
        return
    if any(module == "collect_placement" for module, _ in steps):
        placement = recipe["stack_placement"]
        if digest(PROJECT_ROOT/placement["collect"]["alignment"]) != placement["alignment_sha256"]:
            raise ValueError("Stack alignment checkpoint SHA256 mismatch")
    for module, options in steps:
        if stop_requested and stop_requested():
            return
        command = [sys.executable, "-m", "embodied_project.training.imitation." + module]
        for key, value in options.items():
            command.append("--" + key.replace("_", "-"))
            command.extend(map(str, value if isinstance(value, list) else [value]))
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)


if __name__ == "__main__":
    main()
