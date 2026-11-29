"""Train a hybrid skill, select on matched layouts, and evaluate from the course start."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import yaml

from embodied_project.workspace import PROJECT_ROOT, new_run_path, write_json


def train_one(task, recipe, prior, output, root, device):
    from embodied_project.training.runner import run_training
    options = dict(recipe["training"], vision=prior["vision"], imitation=prior["tasks"][task]["imitation"], device=device)
    return run_training(dict(trainer="hybrid_grasp_rl", task=task, parameters=options, seed=recipe["seed"]),
                        output_dir=output/task, root=root)


def select_one(task, recipe, output, root, device):
    from .training import select
    seeds = range(recipe["selection_seed"], recipe["selection_seed"]+recipe["selection_layouts"])
    return select(task, root, output/(task+"-selection"), output/task/"candidate.json", seeds,
                  recipe["training"]["action_noise_std_rad"], device)["selected"]


def run(recipe, input_pipeline, output, device="auto", *, root=PROJECT_ROOT, check_only=False, pretraining=None):
    if recipe.get("version") == 2:
        from .workflow import run as run_contact
        return run_contact(root,recipe,input_pipeline,output,device,check_only=check_only,pretraining=pretraining)
    if check_only or pretraining:
        raise ValueError("Pretraining checks require the demonstrated-contact recipe (version 2)")
    from embodied_project.evaluation.runner import run_suite
    prior = json.loads(Path(input_pipeline).read_bytes())
    tasks = list(prior["tasks"])
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output/"recipe.yaml").write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")
    def ref(p):
        return p.relative_to(root).as_posix() if p.is_relative_to(root) else str(p)
    pipeline = {"source_pipeline":ref(Path(input_pipeline).resolve()), "tasks":{}}
    start = monotonic()
    with ProcessPoolExecutor(len(tasks), mp_context=get_context("spawn")) as workers:
        jobs = [workers.submit(train_one,t,recipe,prior,output,root,device) for t in tasks]
        for job in jobs:
            job.result()
        pipeline["fit_wall_seconds"] = round(monotonic() - start, 2)
        times = {}
        for task in tasks:
            meta = json.loads((output/task/"environment.json").read_bytes())["training"]
            times[task] = {"search": meta["search_seconds"], "development_validation": meta["validation_seconds"]}
            pipeline["tasks"][task] = {"candidate":ref(output/task/"candidate.json")}
        pipeline["timing_by_task"] = times
        pipeline["training_seconds"] = max(v["search"] for v in times.values())
        write_json(output/"pipeline.json",pipeline)
        if any((output/t/"stop.request").exists() for t in tasks):
            return output
        print("training completed", pipeline["training_seconds"], flush=True)
        selection_start = monotonic()
        jobs = {t:workers.submit(select_one,t,recipe,output,root,device) for t in tasks}
        for task, job in jobs.items():
            pipeline["tasks"][task].update(choice=job.result(), selected=ref(output/(task+"-selection")/"selected.json"))
            write_json(output/"pipeline.json",pipeline)
    pipeline["selection_seconds"] = round(monotonic()-selection_start, 2)
    start = monotonic()
    seeds = list(range(recipe["evaluation_seed"], recipe["evaluation_seed"]+recipe["evaluation_layouts"]))
    result = {}
    zero_tasks = [t for t in tasks if pipeline["tasks"][t]["choice"] == "learned_vision"]
    for name, field, selected_tasks in (("candidate","candidate",tasks), ("incumbent",None,tasks),
                                         ("learned_vision","selected",zero_tasks)):
        if not selected_tasks:
            continue
        jobs = [dict(task=t, controller="hybrid_grasp", parameters={"artifact":pipeline["tasks"][t][field],
            "device":device}, seeds=seeds, cases=recipe["cases"], recording="trajectory",
            actuation_group="hybrid-grasp-paired") if field else
            dict(task=t, controller="tabletop_residual", parameters={}, seeds=seeds, cases=recipe["cases"],
                 recording="trajectory", actuation_group="hybrid-grasp-paired") for t in selected_tasks]
        path = run_suite({"jobs": jobs}, output_dir=output/("evaluation-"+name),
                         workers=recipe["evaluation_workers"], root=root)
        summary = json.loads((path/"summary.json").read_bytes())
        if summary["completed"] != summary["planned"]:
            raise RuntimeError(f"Incomplete {name} evaluation")
        result[name] = ref(path/"summary.json")
        pipeline["evaluation"] = result
        write_json(output/"pipeline.json",pipeline)
    from embodied_project.evaluation.report import summarize
    rows, sources = [], {}
    for task in tasks:
        choice = pipeline["tasks"][task]["choice"]
        source = result["candidate" if choice == "trained_local" else choice]
        sources[task] = source
        lines = (root/source).with_name("episodes.jsonl").read_bytes().splitlines()
        rows.extend(row for row in map(json.loads,lines) if row["task"] == task)
    write_json(output/"selected-results.json", dict(summarize(rows,len(tasks)*len(seeds)*len(recipe["cases"])),
                                                    sources_by_task=sources))
    result["selected"] = ref(output/"selected-results.json")
    pipeline["evaluation_seconds"] = round(monotonic()-start, 2)
    write_json(output/"pipeline.json",pipeline)
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pipeline", type=Path, required=True)
    p.add_argument("--config", type=Path, default=PROJECT_ROOT/"configs/training/hybrid-grasp.yaml")
    p.add_argument("--output", type=Path)
    p.add_argument("--device", choices=("auto","cpu","cuda"), default="auto")
    p.add_argument("--check-only", action="store_true", help="Run imitation, simulation alignment and frozen checks")
    p.add_argument("--pretrained-run", type=Path, help="Reuse a matching real and simulation imitation run")
    args=p.parse_args()
    recipe=yaml.safe_load(args.config.read_text(encoding="utf-8"))
    print(run(recipe,args.pipeline,args.output or new_run_path(PROJECT_ROOT/"outputs/hybrid"),args.device,
              check_only=args.check_only,pretraining=args.pretrained_run),flush=True)


