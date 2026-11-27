"""Real-image representation pretraining and physically verified local residual imitation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from copy import deepcopy
import json
from multiprocessing import get_context
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from embodied_project.conventions import ARM_INDEX, JOINT_NAMES
from embodied_project.data.adapters import JointCalibration
from embodied_project.data.eai import EaiDataset, split_episodes
from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control.contract import Contract, rgb_views
from embodied_project.strategies.control.demonstrations import control_frames
from embodied_project.strategies.control.recurrent import select_device
from embodied_project.strategies.hybrid.demonstrations import contact_segments, data_fingerprint
from embodied_project.strategies.hybrid.rollouts import carried_arms
from embodied_project.strategies.hybrid.sim_teacher import ALIGNMENT_METHOD, CartesianTeacher
from embodied_project.strategies.hybrid.training import trial
from embodied_project.strategies.structured.vision import load_detector
from embodied_project.tasks import TASKS
from embodied_project.workspace import PROJECT_ROOT, write_json
from . import local_policy as local
from .model import ACTION_LIMITS as AUXILIARY_LIMITS


PHASES = {"lift":(1,2), "stack":(1,2,5,6)}
COLUMNS = ("obs","actions","raw_delta_rad","seed","arm","phase")


def source_location(root, supplied):
    # Keep the project entry point in artifacts even when the file lives on a mounted volume.
    # abspath normalizes "." and ".." without resolving the final symlink.
    entry=Path(os.path.abspath(root/supplied))
    reference=entry.relative_to(root).as_posix() if entry.is_relative_to(root) else str(entry)
    return entry.resolve(),reference


def pack(rows, *, physical=False):
    if not rows:
        raise ValueError("No qualifying local contact supervision")
    columns=COLUMNS+(("nominal_rad","issued_rad","measured_rad") if physical else ())
    return {k:np.asarray(col,dtype=np.int64 if k in ("seed","arm","phase") else np.float32)
            for k,col in zip(columns,zip(*rows),strict=True)}


def real_episode(dataset, ident, calibration, detector, stride):
    times, state, command = dataset.read_joints(ident)
    idx=control_frames(times,len(command))
    q=np.asarray(state[idx]/calibration.scale,np.float32)
    u=np.asarray(command[idx]/calibration.scale,np.float32)
    task=dataset.layout.task
    result=[]
    # An EAI trajectory supplies actual RGB and issued/measured joint differences.
    # Its simulated nominal and task-space waypoint are unobserved.
    masked=np.zeros(6,np.float32)
    for ai,arm in enumerate(dataset.layout.arms):
        joints=slice(6*ai,6*ai+6)
        sections=contact_segments(u[:,joints][:,-1],task)
        clips={p:range(sections[p][0]+1,sections[p][1]+1) for p in PHASES[task] if p in sections}
        wanted=sorted({i for clip in clips.values() for i in clip[::stride]})
        if not wanted:
            continue
        cams=("front",arm+"_wrist")
        with closing(dataset.synchronized_frames_at(ident,cams,idx[wanted])) as stream:
            rgb=[rgb_views(cams,frames) for _,frames in stream]
        if len(rgb)!=len(wanted):
            raise ValueError(f"Missing EAI exposures for {task} episode {ident}")
        geometry=dict(zip(wanted,detector.measure(np.stack(rgb)),strict=True))
        for phase,clip in clips.items():
            history=[]
            for tick,i in enumerate(clip):
                objects=geometry[clip[(tick//stride)*stride]]
                features=local.frame(objects,masked,masked,masked,task,arm,phase)
                features[28:40]=0.   # both six-joint planner feature slots explicitly unavailable
                history.append(features)
                raw=u[i,joints]-q[i,joints]
                result.append((local.window(history[-local.HISTORY:]),np.clip(raw/AUXILIARY_LIMITS,-1.,1.),
                               raw,ident,ARM_INDEX[arm],phase))
    return result


def real_source(root, args, device, vision):
    dataset,dataset_ref=source_location(root,args.dataset or f"datasets/eai/{args.task}")
    calibration,calibration_ref=source_location(root,args.calibration or "configs/calibration/lift-sim-nominal.json")
    data=EaiDataset(dataset,task=args.task)
    converter=JointCalibration.from_file(calibration,TASKS[args.task])
    detector=load_detector(vision,device)
    ids={s:list(v) for s,v in split_episodes(data.episodes,args.seed).items()}
    groups={}
    for part in ("train","validation"):
        rows=[]
        for i,episode in enumerate(ids[part],1):
            rows.extend(real_episode(data,episode,converter,detector,args.camera_stride))
            if i%20==0 or i==len(ids[part]):
                print(f"EAI {part}: {i}/{len(ids[part])} trajectories, {len(rows)} contact ticks",flush=True)
        groups[part]=pack(rows)
    return groups,dict(dataset=dataset_ref,calibration=calibration_ref,split_episodes=ids,
        dataset_sha256=data_fingerprint(dataset),calibration_sha256=digest(calibration),
        masked_feature_channels=[28,40],auxiliary_label="recorded issued minus measured joint radians",
        feature_inputs="front/wrist RGB geometry, task, arm and contact phase; planner features masked",
        auxiliary_limits_rad=AUXILIARY_LIMITS.tolist(), transfer=["fusion","memory"], auxiliary_head_discarded=True)


class CachedNominal:
    """Present this tick's single planner call to the teacher, without advancing its clock."""
    def __init__(self, student, task):
        self.student=student
        self.planner=student.planner
        self.contract=Contract.nominal(task)
        self.observe_action=None
        self.phase=None
        self.command=None

    @property
    def diagnostics(self):
        return self.student.diagnostics

    def __call__(self, obs):
        if self.phase and self.phase[1] in (1,2,3,5,6):
            arm,index,_,_=self.phase
            nominal=self.command[ARM_INDEX[arm]]
            self.observe_action(arm,index,None,nominal,nominal)
        return self.command.copy()


class LocalTeacherRollout:
    def __init__(self, student, task):
        self.student=student
        self.planner=student.planner
        self.source=CachedNominal(student,task)
        self.teacher=CartesianTeacher(self.source,task,teach_pick=True,teach_place=task=="stack")
        self.rows=[]
        self.max_programmed_error=0.
        self.max_label_replay_error=0.

    @property
    def required_cameras(self):
        return self.student.required_cameras

    @property
    def diagnostics(self):
        return self.student.diagnostics

    def __call__(self, obs):
        phase=self.planner.motion_phase
        decision=self.student.prepare(obs)
        self.source.phase=phase
        self.source.command=np.asarray(self.student.last_nominal).copy()
        proposed=self.teacher(obs)
        if decision is None:
            # In particular, the teacher observes phase 3 for contact verification;
            # the commanded lift itself is always the original planner's action.
            issued=self.student.act(obs)
            self.max_programmed_error=max(self.max_programmed_error,float(np.abs(issued-self.source.command).max()))
            return issued
        row=ARM_INDEX[decision.arm]
        if decision.phase not in PHASES[self.student.task] or not np.array_equal(decision.nominal,self.source.command[row]):
            raise ValueError("Teacher and student do not share this tick's nominal")
        wanted=proposed[row]
        normalized=local.encode_action(decision.nominal,wanted)
        issued=self.student.act(obs,action=normalized)
        replay=local.decode_action(decision.nominal,normalized)
        self.max_label_replay_error=max(self.max_label_replay_error,float(np.abs(issued[row]-replay).max()))
        # Supervise the target actually executed after residual and robot joint bounds.
        label=local.encode_action(decision.nominal,issued[row])
        self.rows.append((decision.arm,decision.phase,decision.window.copy(),label,wanted-decision.nominal,
                          decision.nominal.copy(),issued[row].copy(),decision.measured.copy()))
        if decision.phase in (5,6) and decision.arm in self.teacher.last_place_command:
            self.teacher.last_place_command[decision.arm]=issued[row].copy()
        return issued


def init_worker(root, task, vision, device, stride, noise, stop):
    global _student, _task, _noise, _stop
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    _student=local.build_policy(root,task,local.LocalActor(),vision,device=device,camera_stride=stride)
    _task,_noise,_stop=task,noise,stop


def physical_episode(item):
    part,seed=item
    _student.reset()
    collector=LocalTeacherRollout(_student,_task)
    row=trial(_task,collector,seed,_noise,_stop.is_file,on_reset=collector.teacher.bind)
    if row is None:
        raise InterruptedError("Physical demonstration collection stopped")
    if max(collector.max_programmed_error,collector.max_label_replay_error)>2e-6:
        raise ValueError("Physical expert command differs from the deployed local-action contract")
    held=set(carried_arms(_task,row)) & collector.teacher.picked
    out=[(x,y,raw,seed,ARM_INDEX[arm],phase,nominal,issued,q) for arm,phase,x,y,raw,nominal,issued,q in collector.rows
         if arm in held and (row["success"] or (_task=="stack" and phase in (1,2)))]
    return part,dict(row,verified_pinches=sorted(held),qualified_ticks=len(out),
        maximum_programmed_action_error_rad=collector.max_programmed_error,
        maximum_label_replay_error_rad=collector.max_label_replay_error),out


def collect_physics(root, out, args, vision):
    spans={s:list(range(start,start+n)) for s,start,n in
           (("train",args.train_seed,args.train_layouts),("validation",args.validation_seed,args.validation_layouts))}
    if set(spans["train"]) & set(spans["validation"]):
        raise ValueError("Train and validation simulation layouts overlap")
    jobs=[(p,seed) for p,seeds in spans.items() for seed in seeds]
    params=(root,args.task,vision,args.device,args.camera_stride,args.noise,out/"stop.request")
    pool=None
    if args.workers>1:
        pool=ProcessPoolExecutor(args.workers,mp_context=get_context("spawn"),initializer=init_worker,initargs=params)
        results=pool.map(physical_episode,jobs)
    else:
        init_worker(*params)
        results=map(physical_episode,jobs)
    groups={s:[] for s in spans}
    stats={s:dict(layouts=len(v),successes=0,pinched_lifts=0,qualified_layouts=0,ticks=0) for s,v in spans.items()}
    try:
        with (out/"teacher_episodes.jsonl").open("x",encoding="utf-8") as stream:
            for count,(s,record,rows) in enumerate(results,1):
                print(json.dumps(dict(split=s,**record)),file=stream,flush=True)
                groups[s].extend(rows)
                stats[s]["successes"]+=int(record["success"])
                stats[s]["pinched_lifts"]+=int(bool(record["verified_pinches"]))
                stats[s]["qualified_layouts"]+=int(bool(rows))
                stats[s]["ticks"]+=len(rows)
                if count%8==0 or count==len(jobs):
                    print(f"Physical teacher {count}/{len(jobs)} layouts: {stats}",flush=True)
    finally:
        if pool:
            pool.shutdown(wait=True,cancel_futures=True)
    write_json(out/"teacher_summary.json",stats)
    for s,rows in groups.items():
        missing=set(PHASES[args.task])-{r[5] for r in rows}
        if missing:
            raise ValueError(f"{s} has no physically verified labels for phases {sorted(missing)}; see teacher_summary.json")
    return {s:pack(v,physical=True) for s,v in groups.items()},spans,stats


@torch.inference_mode()
def predictions(actor,x):
    actor.eval()
    return torch.cat([actor(batch) for batch in x.split(512)])


def fit_stage(actor,groups,limits,epochs,batch_size,lr,seed,device,stage,out):
    x=torch.as_tensor(groups["train"]["obs"],device=device)
    y=torch.as_tensor(groups["train"]["actions"],device=device)
    v=torch.as_tensor(groups["validation"]["obs"],device=device)
    truth=torch.as_tensor(groups["validation"]["actions"],device=device)
    val_phases=groups["validation"]["phase"]
    masks=[torch.as_tensor(val_phases==p,device=device) for p in np.unique(val_phases)]
    rng=np.random.default_rng(seed)
    optimizer=torch.optim.AdamW(actor.parameters(),lr=lr,weight_decay=1e-4)
    best,best_epoch,state=float("inf"),None,None
    start=monotonic()
    with (out/(stage+"_metrics.jsonl")).open("x",encoding="utf-8") as stream:
        for epoch in range(epochs+1):
            if epoch:
                actor.train()
                perm=rng.permutation(len(x))
                for begin in range(0,len(x),batch_size):
                    i=torch.as_tensor(perm[begin:begin+batch_size],device=device)
                    loss=F.smooth_l1_loss(actor(x[i]),y[i],beta=.1)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(actor.parameters(),2.)
                    optimizer.step()
            errors=(predictions(actor,v)-truth).abs()
            score=float(torch.stack([errors[m].mean() for m in masks]).mean())
            if not np.isfinite(score):
                raise ValueError("Nonfinite imitation validation score")
            if score<best:
                best,best_epoch,state=score,epoch,deepcopy(actor.state_dict())
            record=dict(epoch=epoch,phase_balanced_validation_normalized_mae=score)
            print(json.dumps(record),file=stream,flush=True)
            if epoch==0 or epoch%5==0 or epoch==epochs:
                print(json.dumps(dict(stage=stage,**record)),flush=True)
    actor.load_state_dict(state)
    actor.eval()
    output={}
    for name,g in groups.items():
        p=predictions(actor,torch.as_tensor(g["obs"],device=device)).cpu().numpy()
        target=g["actions"]*limits
        clipped=np.abs(g["raw_delta_rad"])>limits+1e-6
        if "nominal_rad" in g:
            np.testing.assert_allclose(local.decode_action(g["nominal_rad"],g["actions"]),g["issued_rad"],atol=2e-6,rtol=0)
            measured_error=np.abs(local.decode_action(g["nominal_rad"],p)-g["issued_rad"])
        else:
            measured_error=np.abs(p*limits-target)
        phase_report={}
        for phase in np.unique(g["phase"]):
            m=g["phase"]==phase
            error=measured_error[m]
            phase_report[int(phase)]=dict(ticks=int(m.sum()),trajectories=len(np.unique(g["seed"][m])),
                actor_mae_rad=float(error.mean()),zero_prediction_mae_rad=float(np.abs(target[m]).mean()),
                nonzero_target_ticks=int((np.abs(target[m]).max(axis=1)>1e-5).sum()),
                raw_target_outside_correction_bounds_fraction=float(clipped[m].mean()),
                by_joint_mae_rad=dict(zip(JOINT_NAMES,error.mean(axis=0).tolist(),strict=True)))
        output[name]=dict(ticks=len(target),trajectories=len(np.unique(g["seed"])),by_phase=phase_report)
    return dict(best_epoch=best_epoch,epochs=epochs,fit_seconds=monotonic()-start,
                selection="mean normalized MAE equally weighted over validation phases",scores=output)


def save_features(path,groups,meta):
    payload={f"{part}_{key}":v for part,g in groups.items() for key,v in g.items()}
    payload.update(metadata=np.array(json.dumps(meta)),format=local.FORMAT,action_contract=local.FORMAT,
                   task=meta["task"],vision_sha256=meta["vision_sha256"],camera_stride=meta["camera_stride"])
    with NamedTemporaryFile("wb",dir=path.parent,suffix=".npz",delete=False) as stream:
        pending=Path(stream.name)
        try:
            np.savez_compressed(stream,**payload)
        except BaseException:
            stream.close()
            pending.unlink(missing_ok=True)
            raise
    try:
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def run(args):
    if min(args.train_layouts,args.validation_layouts,args.workers,args.camera_stride,args.batch_size,
           args.aux_epochs,args.epochs)<1 or args.lr<=0 or args.noise<0:
        raise ValueError("Expected positive fitting/collection sizes and nonnegative motor noise")
    root=args.root.resolve()
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(torch.get_num_threads(),4))
    cv2.setNumThreads(1)
    device=select_device(args.device)
    vision,vision_ref=source_location(root,args.vision)
    options=dict(task=args.task,vision=vision_ref,vision_sha256=digest(vision),camera_stride=args.camera_stride,
                 planner_sha256=digest(root/f"configs/policies/{args.task}.json"))
    spans={s:list(range(start,start+n)) for s,start,n in
           (("train",args.train_seed,args.train_layouts),("validation",args.validation_seed,args.validation_layouts))}
    if set(spans["train"]) & set(spans["validation"]):
        raise ValueError("Train and validation simulation layouts overlap")
    meta=dict(format=local.FORMAT,action_contract=local.FORMAT,**options,action_limits_rad=local.LIMITS_RAD.tolist(),
              teacher_method=ALIGNMENT_METHOD,training_seeds=spans["train"],validation_seeds=spans["validation"],
              action_noise_std_rad=args.noise,skill_phases=list(PHASES[args.task]),seed=args.seed,
              label="actual issued target minus same-tick, unchanged nominal, normalized and bounded",
              pick_qualification="two-finger witnessed lift and verified held handoff; Lift also requires full task success",
              place_qualification="verified pickup and full Stack success")
    write_json(out/"protocol.json",meta)
    total=monotonic()
    started=monotonic()
    groups,real_data=real_source(root,args,device,vision)
    real_data["read_seconds"]=monotonic()-started
    auxiliary=local.LocalActor().to(device)
    real_fit=fit_stage(auxiliary,groups,AUXILIARY_LIMITS,args.aux_epochs,args.batch_size,args.lr,args.seed,device,"auxiliary",out)
    actor=local.LocalActor().to(device)
    actor.fusion.load_state_dict(auxiliary.fusion.state_dict())
    actor.memory.load_state_dict(auxiliary.memory.state_dict())
    del groups,auxiliary
    prior=out/"real_encoder.pt"
    local.save_actor(prior,actor,stage="eai_encoder_zero_residual",**options)
    write_json(out/"real_prior.json",dict(data=real_data,fit=real_fit,sha256=digest(prior)))
    started=monotonic()
    sim,_,stats=collect_physics(root,out,args,vision_ref)
    collection_seconds=monotonic()-started
    cache=out/"local_features.npz"
    save_features(cache,sim,meta)
    if not np.any(np.abs(sim["train"]["actions"])>1e-5):
        raise ValueError("The qualified training labels are all zero; see the physical teacher trace")
    physical=fit_stage(actor,sim,local.LIMITS_RAD,args.epochs,args.batch_size,args.lr,args.seed,device,"physical",out)
    path=out/"bc.pt"
    local.save_actor(path,actor,stage="local_physical_bc",parent_sha256=digest(prior),**options)
    write_json(out/"fit.json",dict(action_contract=local.FORMAT,task=args.task,source="verified physical simulation",
        receipt_sha256=digest(out/"protocol.json"),parent_sha256=digest(prior),actor_sha256=digest(path),
        cache_sha256=digest(cache),auxiliary=real_fit,physical=physical,teacher=stats,
        cold_start_sources=dict(
            real_prior=dict(dataset=real_data["dataset"],calibration=real_data["calibration"],
                            episode_splits="real_prior.json",encoder="real_encoder.pt"),
            physical=dict(file=cache.name,checkpoint=path.name,
                          train={"observations":"train_obs","actions":"train_actions","layouts":"train_seed"},
                          validation={"observations":"validation_obs","actions":"validation_actions","layouts":"validation_seed"})),
        timing_seconds=dict(real_feature_extraction=real_data["read_seconds"],real_auxiliary_fit=real_fit["fit_seconds"],
            physical_collection=collection_seconds,physical_fit=physical["fit_seconds"],total=monotonic()-total)))
    return path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task",choices=tuple(PHASES),default="lift")
    parser.add_argument("--root",type=Path,default=PROJECT_ROOT)
    parser.add_argument("--vision",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--dataset",type=Path)
    parser.add_argument("--calibration",type=Path)
    parser.add_argument("--device",choices=("cpu","cuda","auto"),default="auto")
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--camera-stride",type=int,default=2)
    parser.add_argument("--train-layouts",type=int,default=64)
    parser.add_argument("--validation-layouts",type=int,default=16)
    parser.add_argument("--train-seed",type=int,default=160200)
    parser.add_argument("--validation-seed",type=int,default=963200)
    parser.add_argument("--seed",type=int,default=419)
    parser.add_argument("--aux-epochs",type=int,default=12)
    parser.add_argument("--epochs",type=int,default=20)
    parser.add_argument("--batch-size",type=int,default=256)
    parser.add_argument("--lr",type=float,default=.0003)
    parser.add_argument("--noise",type=float,default=.003)
    print(run(parser.parse_args()),flush=True)


if __name__=="__main__":
    main()
