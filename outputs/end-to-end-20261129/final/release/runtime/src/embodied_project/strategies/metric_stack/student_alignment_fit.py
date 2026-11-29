"""Adapt the original Stack alignment head on live BC inputs and package the frozen actor."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.grasp_vision.train import distance_summary,visibility_summary
from embodied_project.strategies.metric_contact.stack_alignment_fit import Cache,epoch_fit
from embodied_project.strategies.metric_contact.stack_alignment_vision import AlignmentHead,Inputs,READY_XY_M,READY_GAP_M
from embodied_project.strategies.neural_contact.sac import _atomic_torch_save,actor_hash
from embodied_project.workspace import PROJECT_ROOT,write_json
from . import policy
from .student_alignment_collect import FORMAT,SHAPES


def read(path):
    return json.loads(path.read_bytes())


def split_training(seeds,rng):
    tuning=[]
    for strength in (0,1,2):
        group=[s for s in seeds if s%3==strength]
        if len(group)>=3:
            tuning.extend(map(int,rng.choice(group,max(1,len(group)//5),replace=False)))
    if not tuning and len(seeds)>=3:
        tuning=[seeds[-1]]
    return sorted(set(seeds)-set(tuning)),sorted(tuning)


def load_scenes(directory,split,seeds,meta):
    values=[[] for _ in Inputs._fields]
    columns={k:[] for k in ("target","ready","phase","tick","seed","strength","old_xyz","old_ready_probability")}
    empty=[]
    for seed in seeds:
        row=read(directory/"receipts"/f"{seed}.json")
        path=directory/f"{split}/scene-{seed:010d}.npz"
        if row["seed"]!=seed or row["split"]!=split or row["sha256"]!=digest(path):
            raise ValueError(f"Unverified alignment shard {path}")
        with np.load(path,allow_pickle=False) as f:
            embedded=json.loads(str(f["receipt"].item()))
            if (str(f["format"].item())!=FORMAT or str(f["split"].item())!=split
                    or str(f["bc_sha256"].item())!=meta["bc_sha256"]
                    or str(f["alignment_sha256"].item())!=meta["sources"]["alignment"]
                    or any(embedded[k]!=row[k] for k in ("seed","condition_sha256","exposures","steps","success","phases"))):
                raise ValueError(f"Mismatched frozen BC input source {path}")
            n=len(f["step"])
            phase=f["phase"]
            if n!=row["exposures"] or np.any(np.diff(f["step"])<=0):
                raise ValueError(f"Duplicate or stale alignment exposures {path}")
            if not n:
                empty.append(seed)
                continue
            for name,blocks in zip(Inputs._fields,values,strict=True):
                key="head_"+name
                val=f[key]
                if val.shape!=(n,*SHAPES[key][1]) or val.dtype!=SHAPES[key][0] or not np.isfinite(val).all():
                    raise ValueError(f"Invalid captured alignment tensor {key} at {path}")
                blocks.append(val)
            for key in ("target","ready","tick","old_xyz","old_ready_probability"):
                columns[key].append(f[key])
            columns["phase"].append(phase)
            columns["seed"].append(np.full(n,seed,np.int64))
            columns["strength"].append(np.full(n,row["strength"],np.float32))
    if not values[0]:
        raise ValueError(f"No actual camera observations in {split} layouts")
    return Cache(values,columns),empty


def mass_by_scene(seeds,groups):
    weights=np.zeros(len(seeds),np.float64)
    for mass,mask in groups:
        indices=np.flatnonzero(mask)
        if not len(indices):
            continue
        unique,inverse,count=np.unique(seeds[indices],return_inverse=True,return_counts=True)
        weights[indices]+=mass/(len(unique)*count[inverse])
    if weights.sum()<=0:
        raise ValueError("Training strata contain no inputs")
    return weights/weights.sum()


def sampling(meta):
    phase=meta["phase"]
    stage=[(.53,phase==6),(.35,phase==7),(.07,phase==5),(.03,phase==8),(.02,phase<5)]
    natural=mass_by_scene(meta["seed"],stage)
    ready=meta["ready"].astype(bool)
    near=(np.linalg.norm(meta["target"][:,:2],axis=1)<.03)&(abs(meta["target"][:,2])<.02)
    special=[(.5,(phase==6)&ready),(.5,(phase==7)&ready),(.5,np.isin(phase,[6,7])&near&~ready)]
    draw=.75*natural+.25*mass_by_scene(meta["seed"],special) if any(mask.any() for _,mask in special) else natural
    return natural,draw


def geometry_metrics(meta,xyz,prob):
    target=meta["target"]
    ready=meta["ready"].astype(bool)
    physical=(np.linalg.norm(target[:,:2],axis=1)<=READY_XY_M)&(abs(target[:,2])<=READY_GAP_M)
    if np.any((physical!=ready) & ~np.isclose(np.linalg.norm(target[:,:2],axis=1),READY_XY_M,atol=2e-8)
              & ~np.isclose(abs(target[:,2]),READY_GAP_M,atol=2e-8)):
        raise ValueError("Physical readiness and signed geometric labels disagree")
    xy=1000*np.linalg.norm(xyz[:,:2]-target[:,:2],axis=1)
    gap=1000*abs(xyz[:,2]-target[:,2])
    near=(np.linalg.norm(target[:,:2],axis=1)<=.03)&(abs(target[:,2])<=.02)
    seed,phase=meta["seed"],meta["phase"]
    groups={}
    for name,mask in (("coarse",phase<5),("approach",phase==5),("precision",phase==6),
                      ("precision_near",(phase==6)&near),("opening",phase==7),("preopen",(phase==7)&(meta["tick"]==0)),
                      ("post_place",phase==8),("strong_precision",(phase==6)&(meta["strength"]==1.)),
                      ("strong_opening",(phase==7)&(meta["strength"]==1.)),
                      ("normal_precision",(phase==6)&(meta["strength"]==0.)),
                      ("normal_opening",(phase==7)&(meta["strength"]==0.))):
        brier=float(np.mean([(np.square(prob[mask&(seed==s)]-ready[mask&(seed==s)])).mean() for s in np.unique(seed[mask])])) if mask.any() else None
        predicted_geom=(np.linalg.norm(xyz[:,:2],axis=1)<=READY_XY_M)&(abs(xyz[:,2])<=READY_GAP_M)
        groups[name]=dict(xy_mm=distance_summary(xy,seed,mask),gap_mm=distance_summary(gap,seed,mask),
                          ready=visibility_summary(prob,ready,seed,mask),scene_balanced_brier=brier,
                          geometric_false_ready=int(np.sum(mask&predicted_geom&~ready)),
                          geometrically_ready_predictions=int(np.sum(mask&predicted_geom)))
    scores=[]
    for weight,name in ((.6,"precision_near"),(.4,"opening")):
        group=groups[name]
        if group["xy_mm"]["scenes"]:
            q=lambda key:.5*(group[key]["seed_balanced_median_mm"]+group[key]["seed_balanced_p90_mm"])
            scores.append((weight,.55*q("xy_mm")/6+.30*q("gap_mm")/3+.15*group["scene_balanced_brier"]/.25))
    score=sum(w*s for w,s in scores)/sum(w for w,_ in scores) if scores else None
    return dict(score=score,groups=groups)


@torch.inference_mode()
def predictions(model,data,size,device):
    model.eval()
    xs,ps=[],[]
    for first in range(0,data.n,size):
        xyz,logit=model(data.batch(slice(first,first+size),device))
        xs.append(xyz.cpu().numpy())
        ps.append(logit.sigmoid().cpu().numpy())
    return np.concatenate(xs),np.concatenate(ps)


def replay_source(model,data,size,device):
    x,p=predictions(model,data,size,device)
    dx=float(np.abs(x-data.meta["old_xyz"]).max())
    dp=float(np.abs(p-data.meta["old_ready_probability"]).max())
    # Different accelerator batch sizes can change rounding. Tolerances are 0.05 mm and 0.002 confidence.
    if (dx>5e-5 or dp>.002) and size!=1:
        return replay_source(model,data,1,device)
    if dx>5e-5 or dp>.002:
        raise ValueError(f"Stored live tensor inputs failed frozen-head replay: {dx} m, {dp} probability")
    return dict(max_abs_xyz_m=dx,max_abs_ready_probability=dp)


def package(root,out,bc,meta,source_head,model,training,tuning,validation,selected,manifest):
    deployed={k:sorted(set(source_head["split_seeds"][k])|set(v)) for k,v in
              (("training",training),("validation",[*tuning,*validation]))}
    head_path=out/"alignment.pt"
    payload=dict(source_head,network={k:v.detach().cpu() for k,v in model.state_dict().items()},split_seeds=deployed,
                 epoch=selected["epoch"],validation_score=selected["score"],source_alignment_sha256=meta["alignment_sha256"],
                 selection="Training-domain scene holdout, 60% precision and 40% opening; external validation evaluated once",
                 adaptation_data_sha256=manifest)
    _atomic_torch_save(payload,head_path)
    source_protocol=bc.parent/"protocol.json"
    parent=read(source_protocol)
    ref=policy.source_reference(root,head_path)
    head_sha=digest(head_path)
    receipt=dict(parent,alignment=ref,alignment_sha256=head_sha,method="frozen_stack_actor_with_student_alignment",
                 source_bc_sha256=digest(bc),source_alignment_sha256=meta["alignment_sha256"],
                 source_bc_protocol_sha256=digest(source_protocol),adaptation_data_sha256=manifest,
                 training_seeds=sorted(set(parent["training_seeds"])|set(training)),
                 validation_seeds=sorted(set(parent["validation_seeds"])|set(tuning)|set(validation)))
    write_json(out/"protocol.json",receipt)
    raw=torch.load(bc,map_location="cpu",weights_only=True)
    raw.update(alignment=ref,alignment_sha256=head_sha,parent_sha256=digest(bc),supervision_protocol_sha256=digest(out/"protocol.json"))
    _atomic_torch_save(raw,out/"bc.pt")
    packed,saved=policy.load_actor(out/"bc.pt",task="stack")
    original,_=policy.load_actor(bc,task="stack")
    if actor_hash(packed)!=actor_hash(original) or policy.source_path(root,saved,"alignment")!=head_path:
        raise RuntimeError("Packaged candidate did not preserve actor or bind its adapted sensor")
    return dict(actor_sha256=digest(out/"bc.pt"),actor_weights_sha256=actor_hash(packed),alignment_sha256=head_sha,
                source_bc_sha256=digest(bc),protocol_sha256=digest(out/"protocol.json"))


def run(a):
    if min(a.epochs,a.steps_per_epoch,a.batch_size)<1 or a.learning_rate<=0:
        raise ValueError("Invalid optimization schedule")
    root=a.root.resolve()
    bc,data,out=(root/a.bc).resolve(),(root/a.data).resolve(),(root/a.output).resolve()
    out.mkdir(parents=True,exist_ok=True)
    if any((out/n).exists() for n in ("metrics.jsonl","bc.pt","alignment.pt")):
        raise FileExistsError(f"Choose a fresh fit output: {out}")
    torch.set_num_threads(min(4,torch.get_num_threads()))
    torch.manual_seed(a.seed)
    rng=np.random.default_rng(a.seed)
    _,meta=policy.load_actor(bc,task="stack")
    source=torch.load(policy.source_path(root,meta,"alignment"),map_location="cpu",weights_only=True)
    manifest=data/"protocol.json"
    info=read(manifest)
    if (info["format"]!=FORMAT or info["bc_sha256"]!=digest(bc) or
            any(info["sources"][k]!=meta[k+"_sha256"] for k in ("prefix","vision","alignment"))):
        raise ValueError("Alignment data and deployment BC have different sources")
    complete=read(data/"summary.json")
    seeds=info["seeds"]
    old={s for ss in source["split_seeds"].values() for s in ss}
    if set(seeds["training"])&set(seeds["validation"]) or (set(seeds["training"])|set(seeds["validation"]))&old:
        raise ValueError("New training and validation layouts overlap each other or the original head")
    if any(complete[k]["layouts"]!=len(seeds[k]) or len(set(seeds[k]))!=len(seeds[k]) for k in ("training","validation")):
        raise ValueError("Collection is incomplete or has repeated layout IDs")
    train_ids,tune_ids=split_training(seeds["training"],rng)
    train,empty_train=load_scenes(data,"training",train_ids,info)
    tune,empty_tune=load_scenes(data,"training",tune_ids,info) if tune_ids else (None,[])
    model=AlignmentHead().to(a.device)
    model.load_state_dict(source["network"])
    frozen=deepcopy(model).eval()
    replay=dict(training=replay_source(frozen,train,a.batch_size,a.device))
    natural,draw=sampling(train.meta)
    visual=[*model.front.parameters(),*model.wrist.parameters()]
    opt=torch.optim.AdamW([{"params":visual,"lr":.25*a.learning_rate},
                           {"params":[*model.fusion.parameters(),*model.residual.parameters(),*model.readiness.parameters()]}],
                          lr=a.learning_rate,weight_decay=1e-4)
    best=None
    best_state=None
    started=monotonic()
    with (out/"metrics.jsonl").open("x",encoding="utf-8") as stream:
        for epoch in range(1,a.epochs+1):
            loss=epoch_fit(model,train,opt,rng,natural,draw,a.steps_per_epoch,a.batch_size,a.device)
            score=geometry_metrics(tune.meta,*predictions(model,tune,a.batch_size,a.device))["score"] if tune is not None else None
            row=dict(epoch=epoch,training_loss=loss,internal_tuning_score=score,elapsed=monotonic()-started)
            print(json.dumps(row,allow_nan=False),file=stream,flush=True)
            print(json.dumps(row),flush=True)
            if best is None or (score is not None and (best["score"] is None or score<best["score"])) or (score is None and best["score"] is None):
                best=dict(epoch=epoch,score=score)
                best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state)
    # Independent validation is first opened after the chosen weights are final.
    validation,empty_val=load_scenes(data,"validation",seeds["validation"],info)
    replay["validation"]=replay_source(frozen,validation,a.batch_size,a.device)
    original=geometry_metrics(validation.meta,validation.meta["old_xyz"],validation.meta["old_ready_probability"])
    new=geometry_metrics(validation.meta,*predictions(model,validation,a.batch_size,a.device))
    fit=package(root,out,bc,meta,source,model,train_ids,tune_ids,seeds["validation"],best,digest(manifest))
    write_json(out/"fit.json",dict(fit,best_epoch=best["epoch"],feedback=meta.get("feedback",{}),retry_monitor_sha256=meta.get("retry_monitor_sha256")))
    result=dict(selected=best,independent={"original":original,"adapted":new},source_replay=replay,artifacts=fit,
        conditions=info["conditions"],layout_split=dict(fit=train_ids,internal_selection=tune_ids,independent=seeds["validation"]),
        empty_layouts=dict(training=empty_train,selection=empty_tune,validation=empty_val),
        epochs=a.epochs,steps_per_epoch=a.steps_per_epoch,learning_rate=a.learning_rate,batch_size=a.batch_size,seed=a.seed,
        elapsed=monotonic()-started)
    write_json(out/"summary.json",result)
    print(json.dumps(dict(selected=best,validation_original=original["score"],validation_adapted=new["score"],**fit)),flush=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=PROJECT_ROOT)
    p.add_argument("--bc",type=Path,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--epochs",type=int,default=14)
    p.add_argument("--steps-per-epoch",type=int,default=45)
    p.add_argument("--batch-size",type=int,default=64)
    p.add_argument("--learning-rate",type=float,default=.00012)
    p.add_argument("--seed",type=int,default=43171)
    run(p.parse_args(argv))


if __name__=="__main__":
    main()
