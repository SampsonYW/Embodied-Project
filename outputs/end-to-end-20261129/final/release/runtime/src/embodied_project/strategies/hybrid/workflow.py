"""Real demonstrations → simulation alignment → skill RL → paired course evaluation."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
from importlib.metadata import version
import json
from multiprocessing import get_context
from pathlib import Path
from shutil import copytree

import numpy as np
import yaml

from embodied_project.data.eai import EaiDataset, split_episodes
from embodied_project.policy.artifacts import digest
from embodied_project.workspace import write_json
from .demonstrations import data_fingerprint, fit_demonstrations
from .movement import PHASE_NAMES, SHAPE, load_movement, sources_for
from .rollouts import Rollouts, carried_arms, frozen_check, summarize
from .sim_demonstrations import adapt
from .sim_teacher import ALIGNMENT_METHOD
from .skill_training import fit_online


def seeds(section):
    return range(section["seed"], section["seed"] + section["layouts"])


def check_splits(recipe):
    groups = [set(seeds(recipe[name])) for name in ("alignment","development","selection","evaluation")]
    if any(not g for g in groups) or any(a & b for i,a in enumerate(groups) for b in groups[i+1:]):
        raise ValueError("Alignment, development, selection and evaluation require disjoint nonempty layouts")
    # layout_batches uses these six anchors and draws 3 * [34000,299999) + [0,2].
    if any(any(100002 <= s < 100008 or 102000 <= s < 899997 for s in g) for g in groups[1:]):
        raise ValueError("Held-out layouts overlap the online training range")


def bridge_signature():
    package = Path(__file__).resolve().parents[2]
    files = {path for path in (package/"sim").rglob("*.py")}
    files.update(Path(__file__).with_name(name+".py") for name in
                 ("sim_demonstrations", "sim_teacher", "training", "movement", "rollouts"))
    for family in ("tabletop", "control"):
        files.update((package/"strategies"/family).glob("*.py"))
    signature = hashlib.sha256()
    for path in sorted(files):
        signature.update(path.relative_to(package).as_posix().encode() + bytes.fromhex(digest(path)))
    for name in ("sapien","numpy","torch"):
        signature.update((name+"="+version(name)).encode())
    return signature.hexdigest()


def reusable(root, source, task, data, vision, recipe):
    initial, aligned = source/"bc/imitation.json", source/"alignment/aligned.json"
    if not initial.is_file() or not (source/"bc/fit.json").is_file():
        return False, False
    base = load_movement(initial,task)
    fit = json.loads((source/"bc/fit.json").read_bytes())
    dataset = EaiDataset(root/data["dataset"],task=task)
    split = split_episodes(dataset.episodes,recipe["seed"])
    opt = recipe["imitation"]
    expected_ids = {s:list(split[s])[:opt.get("max_"+("train" if s=="train" else "validation"),0) or None]
                    for s in ("train","validation")}
    checks = (base["stage"]=="imitation", base["sources"]==sources_for(root,task,vision),
        base["camera_stride"]==recipe["camera_stride"],
        base["demonstrations"]["calibration_sha256"]==digest(root/data["calibration"]),
        base["demonstrations"].get("dataset_sha256")==data_fingerprint(root/data["dataset"]),
        fit["sampled"]==expected_ids, fit["ridge"]==opt["ridge"],
        digest(initial)==fit["model_sha256"])
    if not all(checks):
        return False, False
    if not aligned.is_file() or not (source/"alignment/alignment.json").is_file():
        return True, False
    adapted = load_movement(aligned,task)
    bridge = json.loads((source/"alignment/alignment.json").read_bytes())
    return True, all((adapted["stage"]=="sim_imitation", base["sources"]==adapted["sources"],
        base["camera_stride"]==adapted["camera_stride"],
        fit["model_sha256"]==adapted["parent_sha256"]==bridge["initial_sha256"],
        digest(aligned)==bridge["aligned_sha256"], bridge["training_seeds"]==list(seeds(recipe["alignment"])),
        bridge["prior_strength"]==recipe["alignment"]["prior_strength"],
        bridge.get("action_noise_std_rad")==recipe["action_noise_std_rad"],
        bridge.get("alignment_method")==ALIGNMENT_METHOD, bridge.get("code_and_runtime_sha256")==bridge_signature()))


def readiness(task, fit, bridge, aligned_episodes):
    phases = PHASE_NAMES[:3] if task=="lift" else PHASE_NAMES
    demonstrated = all(fit["training"].get(p,{}).get("samples",0)>0 for p in phases)
    trained_carry = any(row.get("pinched_lifts",0)>0 for row in bridge.get("teacher_outcomes",{}).values())
    observed = any(r["success"] or carried_arms(task,r) for r in aligned_episodes)
    ready = bool(demonstrated and aligned_episodes and (observed or trained_carry))
    return dict(ready_for_rl=ready, demonstrations_cover_skills=demonstrated,
                physical_signal_on_development=observed, physical_signal_in_training=trained_carry)


def task_flow(root, output, task, recipe, vision, device, check_only, pretraining):
    directory = output/task
    directory.mkdir()
    data, offline = recipe["tasks"][task], recipe["imitation"]
    initial = directory/"bc/imitation.json"
    aligned = directory/"alignment/aligned.json"
    workers = recipe["rollout_workers"]
    noise = recipe["action_noise_std_rad"]
    stop = output/"stop.request"
    source = pretraining/task if pretraining else None
    reuse_bc, reuse_bridge = reusable(root,source,task,data,vision,recipe) if source else (False, False)
    if reuse_bc:
        copytree(source/"bc",initial.parent)
    else:
        fit_demonstrations(root,task,data["dataset"],data["calibration"],vision,initial.parent,seed=recipe["seed"],
            device=device,stride=recipe["camera_stride"],**offline)
    if reuse_bridge:
        copytree(source/"alignment",aligned.parent)
    else:
        adapt(root,initial,aligned.parent,task=task,device=device,workers=workers,noise=noise,
              seeds=seeds(recipe["alignment"]),stop_file=stop,prior_strength=recipe["alignment"]["prior_strength"])
        receipt = aligned.parent/"alignment.json"
        write_json(receipt,dict(json.loads(receipt.read_bytes()),code_and_runtime_sha256=bridge_signature()))
    raw = load_movement(initial,task)
    planner = directory/"planner.json"
    write_json(planner,dict(raw,stage="planner",weights=np.zeros(SHAPE).tolist()))
    paths = {"planner":planner,"imitation":initial,"aligned":aligned}
    models = {name:load_movement(p,task) for name,p in paths.items()}
    with Rollouts(root,device,workers,noise,stop) as runner:
        dev = frozen_check(runner,models,seeds(recipe["development"]))
        summary = {k:summarize(task,r) for k,r in dev.items()}
        competitive = summary["aligned"]["successes"] >= summary["planner"]["successes"]
        bridge = json.loads((aligned.parent/"alignment.json").read_bytes())
        fit = json.loads((initial.parent/"fit.json").read_bytes())
        availability = readiness(task,fit,bridge,dev["aligned"])
        ready = availability["ready_for_rl"]
        write_json(directory/"development.json",dict(seeds=list(seeds(recipe["development"])),summary=summary,
            episodes=dev,competitive_with_planner_on_development=competitive, **availability))
        status = "checked" if ready else "insufficient_skill_experience"
        if ready and not check_only:
            paths["reinforcement"] = fit_online(runner,aligned,dev["aligned"],directory/"rl",recipe["training"],recipe["seed"])
            status = "trained"
        result = dict(status=status,ready_for_rl=ready,development=summary,
                      artifacts={k:p.relative_to(output).as_posix() for k,p in paths.items()})
    if not check_only and not stop.exists():
        scores = {}
        for stage, path in paths.items():
            report = course_report(root, directory/("selection-"+stage), {task:path}, recipe,
                                   list(seeds(recipe["selection"])), device, workers)
            rows = json.loads((report/"summary.json").read_bytes())["by_case"]
            scores[stage] = dict(successes=sum(r["successes"] for r in rows), by_case=rows)
        result["selected"] = max(scores,key=lambda k:scores[k]["successes"])
        write_json(directory/"selection.json",dict(selected=result["selected"],summary=scores,
            seeds=list(seeds(recipe["selection"])),cases=recipe["evaluation"]["cases"]))
    write_json(directory/"result.json",result)
    return result


def course_report(root, output, models, recipe, layouts, device, workers):
    from embodied_project.evaluation.runner import run_suite
    jobs = []
    for task,path in models.items():
        ref = path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)
        jobs.append(dict(task=task,controller="hybrid_grasp",parameters=dict(artifact=ref,device=device),
            actuation_group="contact-matched-v2",seeds=layouts,cases=recipe["evaluation"]["cases"],recording="trajectory"))
    report = run_suite({"jobs":jobs},output_dir=output,workers=workers,root=root)
    summary = json.loads((report/"summary.json").read_bytes())
    if summary["completed"]!=summary["planned"] or summary["errors"]:
        raise RuntimeError(f"Incomplete course evaluation at {report}")
    return report


def run(root, recipe, source, output, device, *, check_only=False, pretraining=None):
    check_splits(recipe)
    root,output = Path(root).resolve(),Path(output).resolve()
    pretraining = Path(pretraining).resolve() if pretraining else None
    prior = json.loads(Path(source).read_bytes())
    output.mkdir(parents=True,exist_ok=False)
    (output/"recipe.yaml").write_text(yaml.safe_dump(recipe,sort_keys=False,allow_unicode=True),encoding="utf-8")
    result = dict(version=2,check_only=check_only,vision=prior["vision"],tasks={})
    write_json(output/"pipeline.json",result)
    with ProcessPoolExecutor(len(recipe["tasks"]),mp_context=get_context("spawn")) as workers:
        jobs = {t:workers.submit(task_flow,root,output,t,recipe,prior["vision"],device,check_only,pretraining)
                for t in recipe["tasks"]}
        for t,future in jobs.items():
            result["tasks"][t] = future.result()
            write_json(output/"pipeline.json",result)
    if check_only or (output/"stop.request").exists():
        return output
    # Report every stage separately, on identical course cases and actuator draws.
    ev = recipe["evaluation"]
    result["evaluation"] = {}
    for name in ("planner","imitation","aligned","reinforcement"):
        models = {t:output/r["artifacts"][name] for t,r in result["tasks"].items() if name in r["artifacts"]}
        if models:
            report = course_report(root,output/("evaluation-"+name),models,recipe,list(seeds(ev)),device,ev["workers"])
            result["evaluation"][name] = (report/"summary.json").relative_to(output).as_posix()
            write_json(output/"pipeline.json",result)
    for task,record in result["tasks"].items():
        stage = record["selected"]
        record["selected_model"] = record["artifacts"][stage]
        record["selected_evaluation"] = result["evaluation"][stage]
    write_json(output/"pipeline.json",result)
    return output
