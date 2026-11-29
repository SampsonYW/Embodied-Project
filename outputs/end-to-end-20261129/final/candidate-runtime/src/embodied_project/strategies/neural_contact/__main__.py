"""Run independent neural SAC fits and evaluate their frozen policies on matched course cases."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

import yaml

from embodied_project.policy.artifacts import digest
from embodied_project.workspace import PROJECT_ROOT, provenance, write_json
from .evaluate import compare, evaluate, readiness


def online(root, recipe, bc, output, seconds, device):
    from .checkpoint import policy_module
    from .sac import actor_hash, train
    if not 0 < seconds <= recipe["training_budget_seconds"]:
        raise ValueError("Online budget must be positive and within the experiment budget")
    optseeds = recipe["optimization_seeds"]
    if not optseeds or len(set(optseeds))!=len(optseeds):
        raise ValueError("Supply distinct optimizer seeds")
    training = recipe["training"]
    training_range=range(training["seed_start"],training["seed_start"]+training["seed_span"])
    dev,test = ({*range(recipe[k]["first"],recipe[k]["first"]+recipe[k]["count"])} for k in ("development","evaluation"))
    if not dev or not test or dev & test or any(n in training_range for n in dev|test):
        raise ValueError("Training, development and final course resets must be disjoint")
    actor,meta = policy_module(bc).load_actor(bc,task=recipe["task"])
    from .local_policy import FORMAT as LOCAL_FORMAT
    expected_stage = "local_physical_bc" if meta["format"] == LOCAL_FORMAT else "bc"
    if meta.get("stage") != expected_stage:
        raise ValueError(f"Expected a supervised checkpoint, got {meta['stage']!r}")
    if meta["camera_stride"]!=recipe["camera_stride"] or digest(root/recipe["vision"])!=meta["vision_sha256"]:
        raise ValueError("Experiment observation contract differs from the initialization")
    output.mkdir(parents=True,exist_ok=False)
    (output/"recipe.yaml").write_text(yaml.safe_dump(recipe,sort_keys=False),encoding="utf8")
    protocol=dict(task=recipe["task"],initial_checkpoint=bc.relative_to(root).as_posix() if bc.is_relative_to(root) else str(bc),
                  initial_sha256=digest(bc),initial_weights_sha256=actor_hash(actor),stage=meta["stage"],
                  neural_parameters=sum(p.numel() for p in actor.parameters()),training_wall_seconds=seconds,
                  optimization_seeds=optseeds,parallel_fits=len(optseeds),training_options=training,
                  development_layouts=sorted(dev),test_layouts=sorted(test),cases=recipe["evaluation"]["cases"],
                  checkpoints=["initial","middle","final"],primary="paired complete-task successes on held-out course layouts",
                  provenance=provenance(root))
    write_json(output/"protocol.json",protocol)
    development = evaluate(root, recipe, bc, output / "development-bc", "development", device)
    result = readiness(development)
    write_json(output / "readiness.json", dict(result, checkpoint_sha256=protocol["initial_sha256"]))
    if not result["ready"]:
        return False
    with ProcessPoolExecutor(len(optseeds),mp_context=get_context("spawn")) as pool:
        jobs={s:pool.submit(train,root,bc,output/f"seed-{s}",seconds=seconds,seed=s,device=device,
                            stop_file=output/"stop.request",**training)
              for s in optseeds}
        summaries={str(s):str(f.result().relative_to(output)) for s,f in jobs.items()}
    write_json(output/"training.json",dict(runs=summaries))
    return True


def assess(root, output, device, nominal=None):
    gate = output / "readiness.json"
    if gate.is_file() and not json.loads(gate.read_bytes())["ready"]:
        return {}
    recipe=yaml.safe_load((output/"recipe.yaml").read_bytes())
    protocol=json.loads((output/"protocol.json").read_bytes())
    bc=root/protocol["initial_checkpoint"]
    if digest(bc)!=protocol["initial_sha256"]:
        raise ValueError("Behavior-cloning checkpoint changed since training")
    reports={}
    prior=output/"course-bc"
    if not (prior/"summary.json").is_file():
        evaluate(root,recipe,bc,prior,"evaluation",device)
    reports["bc"]=prior
    hashes={protocol["initial_weights_sha256"]:prior}
    for seed in recipe["optimization_seeds"]:
        directory=output/f"seed-{seed}"
        summary=json.loads((directory/"summary.json").read_bytes())
        if summary["checkpoints"]["initial"]["weights_sha256"]!=protocol["initial_weights_sha256"]:
            raise ValueError("Optimizer did not start from the recorded BC weights")
        for stage in recipe.get("report_checkpoints", ("middle", "final")):
            if stage not in summary["checkpoints"]:
                continue
            cp=summary["checkpoints"][stage]
            artifact=directory/cp["file"]
            if digest(artifact)!=cp["artifact_sha256"]:
                raise ValueError(f"Changed checkpoint {artifact}")
            label=f"{seed}-{stage}"
            if cp["weights_sha256"] not in hashes:
                dest=output/("course-"+label)
                if not (dest/"summary.json").is_file():
                    evaluate(root,recipe,artifact,dest,"evaluation",device)
                hashes[cp["weights_sha256"]]=dest
            reports[label]=hashes[cp["weights_sha256"]]
    result = compare(output/"paired_course.json",reports)
    if nominal is not None:
        reference = output / "course-nominal"
        if not (reference / "summary.json").is_file():
            evaluate(root, recipe, nominal, reference, "evaluation", device)
        compare(output / "paired_against_nominal.json", dict(reports, nominal=reference), baseline="nominal")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("train","assess","run"))
    p.add_argument("--config",type=Path,default=PROJECT_ROOT/"configs/training/neural-contact-stack.yaml")
    p.add_argument("--bc",type=Path)
    p.add_argument("--nominal", type=Path, help="Include the frozen zero-correction policy in the final matched comparison")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seconds",type=int,help="Shared GPU wall time for parallel online runs")
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args=p.parse_args()
    ready = True
    if args.mode in ("train","run"):
        if not args.bc:
            p.error("--bc must identify the demonstration-pretrained actor")
        cfg=yaml.safe_load(args.config.read_bytes())
        ready = online(PROJECT_ROOT,cfg,args.bc.resolve(),args.output.resolve(),
                       args.seconds if args.seconds is not None else cfg["training_budget_seconds"],args.device)
    if args.mode == "assess" or (args.mode == "run" and ready and not (args.output / "stop.request").exists()):
        assess(PROJECT_ROOT,args.output.resolve(),args.device,args.nominal)
