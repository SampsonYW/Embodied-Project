"""Collect real camera features and oracle-labelled fine-placement actions on frozen Stack roll-ins."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from embodied_project.conventions import DEFAULT_ACTION_NOISE_STD_RAD
from embodied_project.policy.artifacts import digest
from embodied_project.strategies.metric_contact import policy as coarse
from embodied_project.strategies.metric_contact import feedback as stage_control
from embodied_project.strategies.metric_contact.imitation import atomic_npz
from embodied_project.strategies.metric_contact.stack_place_probe import branch_snapshot, compare_prefix, observation
from embodied_project.strategies.neural_contact.sampler import EpisodeSampler, contacting_pads
from embodied_project.workspace import PROJECT_ROOT, write_json
from . import policy
from .sampler import original_policy, prefix_feedback


METHOD = "oracle_placement_relative_pose_increment_v3"


def expert_action(red_minus_green_xy, gap, measured=None, nominal=None, attachment=None):
    """Use cube displacement for the label. Older callers may also supply the loaded gripper's servo state."""
    return policy.alignment_action(red_minus_green_xy, gap)


def truth(sim):
    red,green = (cube.get_pose().to_transformation_matrix() for cube in (sim.red_cube,sim.green_cube))
    half = sim.task_config.cube_half_size_m
    red_bottom = red[2,3]-half*np.abs(red[2,:3]).sum()
    green_top = green[2,3]+half*np.abs(green[2,:3]).sum()
    return red[:2,3]-green[:2,3],float(red_bottom-green_top)


_sampler = _student = _fine = _original = _args = _signature = None


def initialize(args,source,signature):
    global _sampler,_student,_fine,_original,_args,_signature
    _args,_signature = args,signature
    prefix_path = policy.source_path(args.root,source,"prefix")
    prefix,meta = coarse.load_actor(prefix_path,task="stack")
    if digest(args.root/"configs/policies/stack.json")!=meta["planner_sha256"]:
        raise ValueError("Frozen prefix planner fingerprint mismatch")
    policy.source_path(args.root,source,"vision")
    alignment = policy.source_path(args.root,source,"alignment")
    # Each top-level controller owns its own retry state. Never attach a second monitor on the shared prefix.
    meta.pop("feedback",None)
    meta.pop("retry_monitor_sha256",None)
    _sampler = EpisodeSampler(args.root,meta,args.device,.99,args.noise,0,None,
                              observation_only=getattr(args,"observation_only",False))
    _sampler.actor.load_state_dict(prefix.state_dict())
    _fine = policy.wrap_prefix(_sampler.policy,policy.LocalActor().to(args.device).eval(),alignment)
    _student = stage_control.apply(_fine,"stack",args.root,args.feedback,precision=True,retry_monitor_sha256=args.retry_monitor_sha256)
    _original = original_policy(_fine,args.root,args.feedback,args.retry_monitor_sha256)


@torch.inference_mode()
def episode(seed,mode,split):
    args,sampler,student = _args,_sampler,_student
    case,physics,state,result = sampler.reset(seed)
    sim = sampler.env.unwrapped
    policy_used = _original if mode=="original_bc" else student
    policy_used.reset()
    prefix = dict(commands=[],snapshot=None)
    rows = []
    entry_pads = None
    recorder = None
    if args.alignment_data and mode=="expert":
        from embodied_project.strategies.metric_contact.stack_alignment_data import AlignmentRecorder
        recorder = AlignmentRecorder(seed,split,roll_in="oracle")
    for t in range(sim.max_episode_steps):
        original_phase = policy_used.planner.motion_phase
        if mode=="original_bc" or _fine.mode=="prefix":
            phase,tick = original_phase[1:3] if original_phase else (7,0)
        else:
            phase,tick = _fine.sampling_phase()
        obs = observation(sampler,state,case,policy_used.required_cameras)
        if recorder is not None and phase in (2,3,4,5,6,7,8) and all(c in obs["images"] for c in policy.CAMERAS):
            recorder.capture(sim,state,obs["images"]["front"],obs["images"]["right_wrist"],phase,tick,step=t)
        if mode=="original_bc":
            command = policy_used(obs)
            entered = bool(original_phase and original_phase[1:3] == (6,0) and not policy_used.planner.rejected)
        else:
            decision = student.prepare(obs)
            entered = decision is not None
            if decision is None:
                command = student.act(obs)
            elif mode=="zero":
                command = student.act(obs,action=np.zeros(4,np.float32))
            else:
                if entry_pads is None:
                    entry_pads = contacting_pads(sim, sim.red_cube, sampler.pads["right"])
                xy,gap = truth(sim)
                action = expert_action(xy,gap)
                command = student.act(obs,action=action)
                rows.append((decision.window,student.last_action.copy(),np.r_[xy,gap],decision.tick,
                             decision.measured,decision.nominal,command[policy.RIGHT].copy()))
        if entered and prefix["snapshot"] is None:
            prefix["snapshot"] = branch_snapshot(sim,state)
        elif prefix["snapshot"] is None:
            prefix["commands"].append(command[policy.RIGHT].copy())
        state,_,done,truncated,result = physics.step(command)
        if done or truncated or policy_used.diagnostics.get("control_failure"):
            break
    success = bool(result["success"])
    if recorder is not None:
        directory = args.root/args.alignment_data/split
        directory.mkdir(parents=True,exist_ok=True)
        recorder.save(directory/f"scene-{seed:010d}.npz",success=success)
    info = dict(success=success,steps=t+1,entered_precision=prefix["snapshot"] is not None,
                alignment_ticks=len(rows) if mode=="expert" else (student.local_steps if mode=="zero" else 0),
                opened_by_vote=student.opened_by_vote if mode!="original_bc" else None,
                forced_release=student.forced_release if mode!="original_bc" else None,
                center_error_m=float(result["center_offset_m"]),supported=bool(result["stack_supported"]),
                stable=bool(result["stable"]),robot_contact=bool(result["robot_contact"]),
                course_streak=int(result["success_streak"]),entry_pads=entry_pads,
                qualified=bool(success and rows and entry_pads == 2))
    if (prefix_feedback(args.feedback) if mode=="original_bc" else args.feedback):
        info["stage_feedback"] = stage_control.diagnostics(policy_used)
        if (info["stage_feedback"].get("post_placement", {}).get("attempted") or
                info["stage_feedback"].get("placement_guard", {}).get("recenter_ticks", 0)):
            info["qualified"] = False
    return info,rows,prefix


def collect_one(job):
    split,seed,path,paired = job
    expert,rows,prefix = episode(seed,"expert",split)
    controls = {}
    if paired:
        for mode in ("original_bc","zero"):
            info,_,other = episode(seed,mode,split)
            info["prefix_comparison"] = compare_prefix(prefix,other)
            controls[mode] = info
    info = dict(split=split,seed=seed,expert=expert,controls=controls)
    fields = (("windows",(4,48)),("actions",(4,)),("truth_red_minus_green_and_gap_m",(3,)),
              ("tick",()),("measured_rad",(6,)),("previous_command_rad",(6,)),("issued_rad",(6,)))
    arrays = {k:np.asarray([r[i] for r in rows],dtype=np.int32 if k=="tick" else np.float32).reshape(-1,*shape)
              for i,(k,shape) in enumerate(fields)}
    arrays.update(signature=_signature,info=json.dumps(info))
    atomic_npz(path,arrays)
    return info


def collection_seeds(first,count,observation_only):
    if not observation_only:
        return list(range(first,first+count))
    if first % 3:
        raise ValueError("Native BC collection must start with a normal camera seed (divisible by 3)")
    # Match the final native RL mixture: one normal and two independently randomized full-camera layouts.
    return [first+6*(i//3)+(0,2,5)[i%3] for i in range(count)]


def run(args):
    native=getattr(args,"observation_only",False)
    if args.noise is None:
        args.noise=0. if native else DEFAULT_ACTION_NOISE_STD_RAD
    if native and args.noise!=0.:
        raise ValueError("Native camera-only BC collection requires unperturbed actuation")
    if min(args.train_layouts,args.validation_layouts,args.workers)<1 or args.training_controls<0 or args.noise<0:
        raise ValueError("Invalid collection counts or actuator noise")
    args.root = args.root.resolve()
    out = args.root/args.output
    out.mkdir(parents=True,exist_ok=True)
    source = policy.sources(args.root,args.prefix,args.alignment)
    _,prefix_meta = coarse.load_actor(policy.source_path(args.root,source,"prefix"),task="stack")
    controls = stage_control.control_fields("stack",prefix_meta,getattr(args,"feedback",None),precision=True,
                                           retry_monitor_sha256=getattr(args,"retry_monitor_sha256",None))
    args.feedback,args.retry_monitor_sha256 = controls["feedback"],controls.get("retry_monitor_sha256")
    if getattr(args, "bc_vision", None) is not None:
        expected = dict(controls, feedback=prefix_feedback(args.feedback))
        if (prefix_meta["stage"] != "metric_physical_bc" or prefix_meta["vision_sha256"] != digest(args.root/args.bc_vision)
                or not stage_control.same_recorded_controls(expected, prefix_meta)):
            raise ValueError("Stack placement requires the contact BC with the specified vision and grasp controls")
    trains = collection_seeds(args.train_seed,args.train_layouts,native)
    val = collection_seeds(args.validation_seed,args.validation_layouts,native)
    if min(trains+val)<0 or set(trains)&set(val):
        raise ValueError("Training and validation require nonnegative disjoint layout seeds")
    meta = dict(format=policy.FORMAT,action_contract=policy.FORMAT,**source,method=METHOD,noise_std_rad=args.noise,
                schema=policy.SCHEMA,teacher_source_sha256=digest(__file__),policy_source_sha256=digest(policy.__file__),
                **controls,original_prefix_feedback=prefix_feedback(args.feedback))
    if native:
        meta.update(observation_only=True,physical_distribution="native_course_camera_only",
                    camera_layout_mix=dict(normal=1,strong=2))
    signature = json.dumps(meta,sort_keys=True)
    if (out/"protocol.json").exists():
        prior = json.loads((out/"protocol.json").read_text(encoding="utf-8"))
        if any(prior.get(k,{} if k in ("feedback","original_prefix_feedback") else None)!=v for k,v in meta.items()):
            raise ValueError("Collection output belongs to different frozen inputs or stage controls")
    if args.alignment_data:
        directory = args.root/args.alignment_data
        directory.mkdir(parents=True,exist_ok=True)
        manifest = directory/"rollin-protocol.json"
        if manifest.exists():
            if json.loads(manifest.read_text(encoding="utf-8"))!=meta:
                raise ValueError("Alignment frames belong to a different rollout protocol")
        elif any(directory.glob("*/scene-*.npz")):
            raise ValueError("Existing alignment scene shards have no recorded rollout protocol")
        else:
            write_json(manifest,meta)
    meta.update(training_seeds=trains,validation_seeds=val,training_controls=args.training_controls,
                qualification="two pads touching red at precision entry, course success without pre-release recentering or post-release regrasp, whole layouts split",
                teacher="privileged red-green displacement and support gap, applied with the student's RGB/q attachment")
    write_json(out/"protocol.json",meta)
    jobs,missing = [],[]
    for split,seeds in (("training",trains),("validation",val)):
        directory = out/"scenes"/split
        directory.mkdir(parents=True,exist_ok=True)
        for j,seed in enumerate(seeds):
            path = directory/f"scene-{seed:010d}.npz"
            other = "validation" if split=="training" else "training"
            if (out/"scenes"/other/path.name).exists():
                raise ValueError(f"Scene {seed} already belongs to the other split")
            paired = not args.recorder_only and (split=="validation" or j<args.training_controls)
            jobs.append((split,seed,path,paired))
            if path.is_file():
                with np.load(path,allow_pickle=False) as shard:
                    if str(shard["signature"].item())!=signature:
                        raise ValueError(f"Frozen source mismatch at {path}")
                    info = json.loads(str(shard["info"].item()))
                if ((not paired or info["controls"]) and (not args.alignment_data or
                        (args.root/args.alignment_data/split/path.name).is_file())):
                    continue
            missing.append(jobs[-1])
    pool = None
    started = monotonic()
    try:
        if missing and args.workers>1:
            pool = ProcessPoolExecutor(args.workers,mp_context=get_context("spawn"),initializer=initialize,initargs=(args,source,signature))
            results = pool.map(collect_one,missing)
        elif missing:
            initialize(args,source,signature)
            results = map(collect_one,missing)
        else:
            results = ()
        for i,info in enumerate(results,1):
            print(json.dumps(dict(split=info["split"],seed=info["seed"],progress=[i,len(missing)],seconds=round(monotonic()-started,1),
                       expert=info["expert"]["success"],ticks=info["expert"]["alignment_ticks"],
                       controls={k:v["success"] for k,v in info["controls"].items()})),flush=True)
    finally:
        if pool is not None:
            pool.shutdown(wait=True,cancel_futures=True)
    info_rows,groups = [],{"training":[],"validation":[]}
    with (out/"episodes.jsonl").open("w",encoding="utf-8") as log:
        for split,seed,path,paired in jobs:
            with np.load(path,allow_pickle=False) as shard:
                info = json.loads(str(shard["info"].item()))
                if (str(shard["signature"].item())!=signature or info["seed"]!=seed or info["split"]!=split):
                    raise ValueError(f"Invalid physical provenance in {path}")
                info_rows.append(info)
                print(json.dumps(info),file=log)
                if info["expert"]["qualified"]:
                    groups[split].append((shard["windows"],shard["actions"],np.full(len(shard["tick"]),seed,np.int64),
                                          shard["tick"],shard["truth_red_minus_green_and_gap_m"]))
    summary = {}
    for split in groups:
        rs = [r for r in info_rows if r["split"]==split]
        scores = {}
        for mode in ("zero","original_bc"):
            matched = [r for r in rs if r["controls"].get(mode,{}).get("prefix_comparison",{}).get("matched")]
            scores[mode] = dict(matched=len(matched),successes=sum(r["controls"][mode]["success"] for r in matched),
                expert_successes=sum(r["expert"]["success"] for r in matched),
                gained=[r["seed"] for r in matched if r["expert"]["success"] and not r["controls"][mode]["success"]],
                lost=[r["seed"] for r in matched if not r["expert"]["success"] and r["controls"][mode]["success"]])
        summary[split] = dict(layouts=len(rs),expert_successes=sum(r["expert"]["success"] for r in rs),
                              qualified_layouts=len(groups[split]),qualified_ticks=sum(len(r[0]) for r in groups[split]),paired=scores)
    write_json(out/"teacher_summary.json",summary)
    if args.recorder_only:
        print(json.dumps(summary),flush=True)
        return args.root/args.alignment_data
    if any(not items for items in groups.values()):
        raise ValueError(f"Missing physically successful expert placement in a split. See {out/'teacher_summary.json'}")
    payload = dict(metadata=json.dumps(meta),action_contract=policy.FORMAT)
    for split,keys in (("training",("windows","actions","train_seed","train_tick","train_error_m")),
                       ("validation",("val_windows","val_actions","validation_seed","validation_tick","validation_error_m"))):
        payload.update({k:np.concatenate(v) for k,v in zip(keys,zip(*groups[split],strict=True),strict=True)})
    path = out/"precision_features.npz"
    atomic_npz(path,payload)
    print(json.dumps(summary),flush=True)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=PROJECT_ROOT)
    p.add_argument("--prefix",type=Path,required=True)
    p.add_argument("--bc-vision",type=Path,help="Require a physical BC prefix fitted with this vision bundle and grasp feedback")
    p.add_argument("--alignment",type=Path,help="Optional frozen alignment observer checkpoint")
    p.add_argument("--alignment-data",type=Path,help="Save alignment recorder views from all expert trajectories")
    p.add_argument("--recorder-only",action="store_true",help="Collect all alignment data; skip paired control runs and the BC cache")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--train-seed",type=int,default=41_000_000)
    p.add_argument("--validation-seed",type=int,default=43_000_000)
    p.add_argument("--train-layouts",type=int,default=256)
    p.add_argument("--validation-layouts",type=int,default=64)
    p.add_argument("--training-controls",type=int,default=8)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--noise",type=float)
    p.add_argument("--observation-only",action="store_true",help="Original course physics with normal or full-perturbation cameras")
    stage_control.cli(p)
    args = p.parse_args()
    if args.recorder_only and not args.alignment_data:
        p.error("--recorder-only requires --alignment-data")
    print(run(args),flush=True)


if __name__=="__main__":
    main()
