"""Run the three registered trainers and then the RGB evaluation suite from one recipe."""
import argparse
import json
from pathlib import Path

import yaml

from embodied_project.training.runner import run_training
from embodied_project.workspace import PROJECT_ROOT, new_run_path, write_json
from ..control import COURSE_TASKS


def run(config, output, device, *, root=PROJECT_ROOT):
    from embodied_project.evaluation.runner import run_suite
    output = Path(output).resolve()
    tasks = config["tasks"]
    if not tasks or set(tasks) - set(COURSE_TASKS):
        raise ValueError("Select course tasks with demonstration datasets")
    output.mkdir(parents=True, exist_ok=False)
    seed = config["seed"]
    def reference(path):
        return path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)

    def train(trainer, task, options, stage, artifact, stage_seed, dataset=None):
        recipe = {"trainer": trainer, "task": task, "seed": stage_seed, "parameters": {**options, "device": device}}
        if dataset:
            recipe["dataset"] = dataset
        directory = run_training(recipe, output_dir=output / stage, root=root)
        state = json.loads((directory / "run-state.json").read_bytes())["state"]
        files = json.loads((directory / "result.json").read_bytes())["artifacts"]
        if state != "completed" or artifact not in files:
            raise RuntimeError(f"{stage} ended with {state} and artifacts {list(files)}")
        return reference(directory / files[artifact])

    vision = train("object_vision", next(iter(tasks)), config["vision"], "vision", "vision", seed)
    result = {"vision": vision, "tasks": {}}
    jobs = []
    for task, source in tasks.items():
        bc_options = dict(config["imitation"], vision=vision)
        if source.get("calibration"):
            bc_options["calibration"] = source["calibration"]
        prior = train("object_imitation", task, bc_options, task+"-bc", "actor", seed+1, source["dataset"])
        policy = train("object_sac", task, dict(config["sac"], initial_actor=prior), task+"-sac", "actor", seed+2)
        result["tasks"][task] = {"imitation": prior, "sac": policy}
        jobs.append(dict(config["evaluation"], task=task, controller="object_gru",
                         parameters={"artifact": policy, "vision": vision, "device": device}))
        write_json(output / "pipeline.json", result)
    evaluation = run_suite({"jobs": jobs}, output_dir=output / "evaluation", root=root)
    summary = json.loads((evaluation / "summary.json").read_bytes())
    result["evaluation"] = reference(evaluation / "summary.json")
    write_json(output / "pipeline.json", result)
    if summary["completed"] != summary["planned"]:
        raise RuntimeError(f"RGB evaluation incomplete, see {evaluation / 'episodes.jsonl'}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/training/structured-smoke.yaml")
    parser.add_argument("--output", type=Path, help="New directory for this pipeline run")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    output = args.output or new_run_path(PROJECT_ROOT / "outputs/structured")
    print(run(config, output, args.device), flush=True)


if __name__ == "__main__":
    main()
