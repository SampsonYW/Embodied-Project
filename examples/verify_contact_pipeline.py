"""Exercise the BC → RL → course reload contract with bounded real rollouts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import yaml

from embodied_project.evaluation.runner import run_suite
from embodied_project.policy import PolicyContext, policies
from embodied_project.policy.artifacts import digest
from embodied_project.policy.observations import camera_observation
from embodied_project.sim.scenarios import make_environment
from embodied_project.strategies.hybrid.movement import load_movement, policy_for
from embodied_project.strategies.hybrid.rollouts import Rollouts
from embodied_project.strategies.hybrid.skill_training import fit_online
from embodied_project.workspace import PROJECT_ROOT, write_json


def verify_task(root, run, out, task, device, recipe):
    source = run/task/"alignment/aligned.json"
    dev = json.loads((run/task/"development.json").read_bytes())["episodes"]["aligned"]
    opts = dict(recipe["training"],iterations=2,directions=2,layouts=2,search_seconds=0)
    with Rollouts(root,device,2,recipe["action_noise_std_rad"],out/"stop.request") as sampler:
        artifact = fit_online(sampler,source,dev,out/task,opts,recipe["seed"])
    start = load_movement(out/task/"initial.json",task)
    model = load_movement(artifact,task)
    expected = load_movement(source,task)
    if start["parent_sha256"] != digest(source) or model["parent_sha256"] != digest(source):
        raise AssertionError("Incorrect supervised parent")
    np.testing.assert_array_equal(start["weights"],expected["weights"])
    direct = policy_for(root,model,device)
    spec = policies(root)["hybrid_grasp"]
    settings = spec.configure(task,{"artifact":str(artifact),"device":device},root)
    reloaded = spec.build(PolicyContext(task,root=root),settings)
    max_error = max_correction = 0.
    count = 0
    def record(arm,phase,inputs,nominal,command):
        nonlocal max_correction, count
        count += 1
        max_correction = max(max_correction,float(np.max(np.abs(command-nominal))))
    direct.observe_action = record
    with make_environment(task,cameras=True,on_demand=True) as env:
        state,_ = env.reset(seed=71701)
        for _ in range(env.unwrapped.max_episode_steps):
            assert direct.required_cameras == reloaded.required_cameras
            images = env.unwrapped.capture_images(direct.required_cameras) if direct.required_cameras else {}
            obs = camera_observation(state,images)
            a,b = direct(obs),reloaded(obs)
            max_error = max(max_error,float(np.max(np.abs(a-b))))
            np.testing.assert_array_equal(a,b)
            state,_,done,limit,_ = env.step(b)
            if done or limit:
                break
    if not count or max_correction <= 0:
        raise AssertionError("No nonzero demonstrated contact action reached the simulator")
    return dict(parent_sha256=digest(source),candidate_sha256=digest(artifact),initial_weights_equal=True,
                compared_contact_steps=count,maximum_reload_error_rad=max_error,maximum_correction_rad=max_correction)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--device",default="cpu",choices=("cpu","cuda","auto"))
    args = parser.parse_args()
    run,out = args.run.resolve(),args.output.resolve()
    recipe = yaml.safe_load((run/"recipe.yaml").read_bytes())
    out.mkdir(parents=True,exist_ok=False)
    tasks = list(recipe["tasks"])
    with ProcessPoolExecutor(len(tasks),mp_context=get_context("spawn")) as pool:
        jobs = {t:pool.submit(verify_task,PROJECT_ROOT,run,out,t,args.device,recipe) for t in tasks}
        report = {t:f.result() for t,f in jobs.items()}
    write_json(out/"reload.json",report)
    for stage in ("initial","candidate"):
        jobs = []
        for t in tasks:
            path = out/t/(stage+".json")
            ref = path.relative_to(PROJECT_ROOT).as_posix() if path.is_relative_to(PROJECT_ROOT) else str(path)
            jobs.append(dict(task=t,controller="hybrid_grasp",parameters=dict(artifact=ref,device=args.device),
                seeds=[71701],cases=recipe["evaluation"]["cases"],actuation_group="contact-smoke-v2",recording="trajectory"))
        d = run_suite({"jobs":jobs},output_dir=out/("course-"+stage),workers=3,root=PROJECT_ROOT)
        summary=json.loads((d/"summary.json").read_bytes())
        assert summary["completed"]==summary["planned"]==len(tasks)*len(recipe["evaluation"]["cases"])
        assert summary["errors"]==0
    def records(stage):
        return {(r["task"],r["case"],r["seed"],tuple(r["cell"])): r for r in
                map(json.loads,(out/("course-"+stage)/"episodes.jsonl").read_bytes().splitlines())}
    a,b=records("initial"),records("candidate")
    assert a.keys()==b.keys()
    for key in a:
        assert a[key].get("actuation")==b[key].get("actuation") and a[key]["perturbation"]==b[key]["perturbation"]
        for obj,x in a[key]["initial_positions_m"].items():
            np.testing.assert_allclose(x,b[key]["initial_positions_m"][obj],atol=1e-6,rtol=0)
    write_json(out/"verified.json",dict(tasks=report,matched_course_cases=len(a),course_episodes=2*len(a),
                                       purpose="bounded integration smoke"))


if __name__=="__main__":
    main()
