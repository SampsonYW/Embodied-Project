"""Submit matched tests of scripted, geometry and learned policies in the local workbench."""
import argparse
from copy import deepcopy

import yaml

from embodied_project.experiments.jobs import submit
from embodied_project.workspace import PROJECT_ROOT

POLICIES = {"scripted": "固定脚本", "tabletop_geometry": "视觉先验", "tabletop_residual": "视觉残差"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=POLICIES, action="append")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    path = PROJECT_ROOT / "configs/evaluation/combined-random.yaml"
    recipe = yaml.safe_load(path.read_text(encoding="utf-8"))
    for name in args.policy or POLICIES:
        config = deepcopy(recipe)
        for job in config["jobs"]:
            job["controller"] = name
        run = submit(PROJECT_ROOT, {"kind": "evaluation", "config": config, "workers": args.workers,
                                    "title": "组合随机评测 · " + POLICIES[name]})
        print(name, run["id"])


if __name__ == "__main__":
    main()
