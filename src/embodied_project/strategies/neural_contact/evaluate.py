"""Deterministic full-course evaluation on paired layouts, loaded through the registry."""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from embodied_project.evaluation.runner import run_suite
from embodied_project.policy.artifacts import digest
from embodied_project.workspace import PROJECT_ROOT, write_json


def evaluate(root, recipe, artifact, output, split, device, workers=None, *, metric_front=None, metric_front_sha256=None):
    root, artifact = Path(root).resolve(), Path(artifact).resolve()
    ref = artifact.relative_to(root).as_posix() if artifact.is_relative_to(root) else str(artifact)
    section = recipe[split]
    layouts = list(range(section["first"], section["first"]+section["count"]))
    params = dict(artifact=ref, device=device)
    for key, override in (("metric_front", metric_front), ("metric_front_sha256", metric_front_sha256)):
        value = override if override is not None else recipe["evaluation"].get(key)
        if value is not None:
            params[key] = str(value)
    job = dict(task=recipe["task"],controller="neural_contact",parameters=params,
               seeds=layouts,cases=recipe["evaluation"]["cases"],recording="trajectory",
               actuation_group="neural-contact-v1-paired")
    path=run_suite({"jobs":[job]},output_dir=output,workers=workers or recipe["evaluation"]["workers"],root=root)
    summary=json.loads((path/"summary.json").read_bytes())
    if summary["completed"]!=summary["planned"] or summary["errors"] or summary["planned"]!=len(layouts)*len(job["cases"]):
        raise RuntimeError(f"Neural contact {split} evaluation incomplete at {path}")
    return path


def readiness(directory):
    """Count complete course outcomes using only unattended policy executions."""
    episodes = [json.loads(line) for line in (directory / "episodes.jsonl").read_bytes().splitlines()]
    if not episodes or any(row["status"] not in ("success", "failure") for row in episodes):
        raise ValueError("Readiness requires completed development episodes")
    cases = {}
    for row in episodes:
        case = cases.setdefault(row["case"], dict(episodes=0, successes=0, verified_grasps=0))
        case["episodes"] += 1
        case["successes"] += int(row["status"] == "success")
        case["verified_grasps"] += int(row["metrics"].get("max_two_finger_lift_streak", 0) >= 3)
    successes = sum(case["successes"] for case in cases.values())
    return dict(episodes=len(episodes), successes=successes, cases=cases, ready=successes > 0,
                episodes_sha256=digest(directory / "episodes.jsonl"))


def compare(output, runs, baseline="bc"):
    def read(folder):
        result={}
        for line in (folder/"episodes.jsonl").read_bytes().splitlines():
            r=json.loads(line)
            key=(r["task"],r["case"],r["seed"],tuple(r["cell"]))
            if key in result or r["status"] not in ("success","failure"):
                raise ValueError(f"Invalid paired episode at {folder}: {key}")
            result[key]=r
        return result
    ref=read(runs[baseline])
    report={}
    for name,path in runs.items():
        data=read(path)
        if not ref or data.keys()!=ref.keys():
            raise ValueError("Course runs use different layouts")
        cases={}
        for key,b in ref.items():
            a=data[key]
            if a.get("actuation")!=b.get("actuation") or a["perturbation"]!=b["perturbation"]:
                raise ValueError(f"Perturbation or action-noise mismatch on {key}")
            for obj,xyz in b["initial_positions_m"].items():
                np.testing.assert_allclose(a["initial_positions_m"][obj],xyz,atol=1e-6,rtol=0)
            j=cases.setdefault(a["case"],dict(layouts=0,successes=0,gained=[],lost=[],neural_actions=0,
                final_supported=0,final_xy_offsets_mm=[]))
            j["layouts"]+=1
            j["neural_actions"]+=int(a["diagnostics"]["neural_actions"])
            ok=a["status"]=="success"
            j["successes"]+=int(ok)
            if ok!=(b["status"]=="success"):
                j["gained" if ok else "lost"].append(a["seed"])
            j["final_supported"]+=int(a["metrics"].get("stack_supported",False))
            if "center_offset_m" in a["metrics"]:
                j["final_xy_offsets_mm"].append(1000*a["metrics"]["center_offset_m"])
        for j in cases.values():
            offsets=j.pop("final_xy_offsets_mm")
            j["median_final_xy_mm"]=float(np.median(offsets)) if offsets else None
        report[name]=dict(course_directory=path.name,cases=cases,episodes_sha256=digest(path/"episodes.jsonl"))
    write_json(output,dict(reference=baseline,matched_reset_and_noise=True,runs=report))
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,default=PROJECT_ROOT/"configs/training/neural-contact-stack.yaml")
    p.add_argument("--artifact",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--split",choices=("development","evaluation"),default="evaluation")
    p.add_argument("--device",default="cuda")
    p.add_argument("--workers",type=int)
    p.add_argument("--metric-front", type=Path, help="Optional frozen metric XY checkpoint for Lift")
    p.add_argument("--metric-front-sha256", help="Expected metric XY checkpoint fingerprint")
    a=p.parse_args()
    evaluate(PROJECT_ROOT,yaml.safe_load(a.config.read_bytes()),a.artifact,a.output,a.split,a.device,a.workers,
             metric_front=a.metric_front, metric_front_sha256=a.metric_front_sha256)
