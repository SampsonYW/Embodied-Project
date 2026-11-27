"""Train four-dimensional precision actions on physically successful Stack demonstrations."""

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control.recurrent import select_device
from embodied_project.strategies.metric_contact import feedback as stage_control
from embodied_project.workspace import PROJECT_ROOT, write_json
from . import policy


def read(source, feedback=None, retry_monitor_sha256=None):
    with np.load(source,allow_pickle=False) as src:
        meta = json.loads(str(src["metadata"].item()))
        if meta.get("action_contract")!=policy.FORMAT or meta.get("schema")!=policy.SCHEMA:
            raise ValueError("Incompatible metric Stack imitation cache")
        active = stage_control.settings("stack",meta.get("feedback"),precision=True)
        if feedback is not None and active != stage_control.settings("stack",feedback,precision=True):
            raise ValueError("Requested stage feedback differs from the physical rollouts in this cache")
        pin = stage_control.recorded_retry_fingerprint(meta)
        if active.get("verify_grasp") and pin is None:
            raise ValueError("Physical rollout cache did not record which grasp monitor generated the demonstrations")
        if retry_monitor_sha256 is not None and pin != stage_control.retry_fingerprint(active,retry_monitor_sha256):
            raise ValueError("Requested grasp monitor differs from the physical rollout cache")
        meta["feedback"] = active
        if pin:
            meta["retry_monitor_sha256"] = pin
        if set(meta["training_seeds"])&set(meta["validation_seeds"]):
            raise ValueError("Physical trajectory splits overlap")
        groups = {}
        for name,prefix,sk,tk,ek,permitted in (("training","","train_seed","train_tick","train_error_m","training_seeds"),
                ("validation","val_","validation_seed","validation_tick","validation_error_m","validation_seeds")):
            x,a,ids,t,error = (src[k] for k in (prefix+"windows",prefix+"actions",sk,tk,ek))
            n = len(ids)
            if (not n or x.shape!=(n,policy.HISTORY,policy.FRAME_SIZE) or a.shape!=(n,4) or
                    t.shape!=(n,) or error.shape!=(n,3) or not all(np.isfinite(v).all() for v in (x,a,error))
                    or not set(ids).issubset(meta[permitted]) or np.any(np.linalg.norm(a[:,:3],axis=1)>1.00001)
                    or np.any(abs(a[:,3])!=1)):
                raise ValueError(f"Invalid physical {name} examples")
            groups[name] = (x,a,ids,t,error)
    return meta,groups


def layout_weights(ids):
    counts = Counter(ids.tolist())
    strengths = Counter(s%3 for s in counts)
    weights = np.array([1./(counts[s]*strengths[s%3]) for s in ids],dtype=np.float64)
    return weights/weights.sum()


def metrics(pred, target, ids, tick):
    weights = layout_weights(ids)
    xyz = np.linalg.norm(pred[:,:3]-target[:,:3],axis=1)*policy.STEP_M*1000
    wanted,voted = target[:,3]>0,pred[:,3]>.5
    tp,fp,tn,fn = (int(c.sum()) for c in (wanted&voted,~wanted&voted,~wanted&~voted,wanted&~voted))
    rate = lambda a,m: float(np.average(a[m],weights=weights[m])) if m.any() else None
    recall,specificity = rate(voted,wanted),rate(~voted,~wanted)
    errors = [1.-v for v in (recall,specificity) if v is not None]
    selection = float(np.average(xyz,weights=weights)/2.+.25*np.mean(errors))
    direction = np.linalg.norm(target[:,:2],axis=1)>.25
    agrees = np.sum(pred[:,:2]*target[:,:2],axis=1)>0
    return dict(layouts=len(set(ids)),ticks=len(ids),vector_mean_error_mm=float(np.average(xyz,weights=weights)),
                vector_p90_error_mm=float(np.quantile(xyz,.9)),xy_direction_agreement=rate(agrees,direction),
                early_mean_mm=rate(xyz,tick<8),late_mean_mm=rate(xyz,tick>=20),
                release_vote=dict(tp=tp,fp=fp,tn=tn,fn=fn,layout_weighted_recall=recall,
                                  layout_weighted_specificity=specificity),selection_score=selection)


@torch.inference_mode()
def predict(actor, x, device):
    actor.eval()
    return torch.cat([actor(batch) for batch in torch.as_tensor(x,device=device).split(512)]).cpu().numpy()


def run(args):
    if min(args.epochs,args.batch_size)<1 or args.lr<=0 or not np.isfinite(args.lr):
        raise ValueError("Expected positive training epochs, batch size and learning rate")
    root = args.root.resolve()
    path,out = root/args.features,root/args.output
    out.mkdir(parents=True,exist_ok=True)
    meta,groups = read(path,getattr(args,"feedback",None),getattr(args,"retry_monitor_sha256",None))
    sources = {k:meta[k] for k in ("task","prefix","prefix_sha256","vision","vision_sha256","alignment","alignment_sha256")}
    sources["feedback"] = meta["feedback"]
    if meta.get("retry_monitor_sha256"):
        sources["retry_monitor_sha256"] = meta["retry_monitor_sha256"]
    for name in ("prefix","vision","alignment"):
        policy.source_path(root,sources,name)
    protocol = dict(meta,features=policy.source_reference(root,path),features_sha256=digest(path),seed=args.seed,
                    epochs=args.epochs,batch_size=args.batch_size,learning_rate=args.lr,
                    selection="minimum layout-balanced vector error / 2 mm plus 0.25 times balanced vote error",
                    labels="actual expert motion and readiness votes only from complete successful course episodes")
    if (out/"protocol.json").exists():
        prior = json.loads((out/"protocol.json").read_text(encoding="utf-8"))
        if prior.get("features_sha256")!=protocol["features_sha256"] or prior.get("feedback",{})!=meta["feedback"]:
            raise ValueError("BC output already contains a different physical cache or stage feedback")
    write_json(out/"protocol.json",protocol)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4,torch.get_num_threads()))
    rng = np.random.default_rng(args.seed)
    device = select_device(args.device)
    actor = policy.LocalActor().to(device)
    zero = policy.save_actor(out/"zero.pt",actor,stage="metric_stack_zero",**sources)
    x,labels,ids,ticks,_ = groups["training"]
    xv,yv,valid_ids,valid_ticks,_ = groups["validation"]
    weights = layout_weights(ids)
    ready = labels[:,3]>0
    positive = float(weights[ready].sum())
    if not 0.<positive<1.:
        raise ValueError("No variation in the physically qualified release votes; extend the collection")
    inputs = torch.as_tensor(x,device=device)
    targets = torch.as_tensor(labels,device=device)
    opt = torch.optim.AdamW(actor.parameters(),lr=args.lr,weight_decay=1e-4)
    threshold = float(np.arctanh(.5))
    best = float("inf")
    started = monotonic()
    with (out/"epochs.jsonl").open("w",encoding="utf-8") as log:
        for epoch in range(args.epochs+1):
            if epoch:
                actor.train()
                chosen = rng.choice(len(x),len(x),replace=True,p=weights)
                for start in range(0,len(chosen),args.batch_size):
                    index = torch.as_tensor(chosen[start:start+args.batch_size],device=device)
                    target = targets[index]
                    mu,_ = actor.distribution(inputs[index])
                    prediction,_ = policy.project_cube(mu.tanh())
                    motion = F.smooth_l1_loss(prediction[:,:3],target[:,:3],beta=.15)
                    vote = target[:,3]>0
                    gate_loss = F.binary_cross_entropy_with_logits(2*(mu[:,3]-threshold),vote.float(),reduction="none")
                    class_weight = torch.where(vote,.5/positive,.5/(1.-positive))
                    loss = motion+.25*(class_weight*gate_loss).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(actor.parameters(),2.,error_if_nonfinite=True)
                    opt.step()
            report = metrics(predict(actor,xv,device),yv,valid_ids,valid_ticks)
            score = report["selection_score"]
            if not np.isfinite(score):
                raise ValueError("Nonfinite held-out BC selection score")
            if score<best:
                best,best_epoch,best_state = score,epoch,deepcopy(actor.state_dict())
            print(json.dumps(dict(epoch=epoch,validation=report)),file=log,flush=True)
            if epoch%5==0 or epoch==args.epochs:
                print(json.dumps(dict(epoch=epoch,heldout_vector_mm=report["vector_mean_error_mm"],
                                      release=report["release_vote"],selection_score=score)),flush=True)
    actor.load_state_dict(best_state)
    bc = policy.save_actor(out/"bc.pt",actor,stage="metric_stack_physical_bc",parent_sha256=digest(zero),**sources)
    reports = {}
    for name,(x,a,ids,t,_) in groups.items():
        reports[name] = dict(actor=metrics(predict(actor,x,device),a,ids,t),zero=metrics(np.zeros_like(a),a,ids,t))
    write_json(out/"fit.json",dict(best_epoch=best_epoch,fit_seconds=monotonic()-started,
                                   zero_sha256=digest(zero),actor_sha256=digest(bc),comparison=reports,feedback=meta["feedback"],
                                   retry_monitor_sha256=meta.get("retry_monitor_sha256")))
    return bc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=PROJECT_ROOT)
    p.add_argument("--features",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--epochs",type=int,default=40)
    p.add_argument("--batch-size",type=int,default=128)
    p.add_argument("--lr",type=float,default=3e-4)
    p.add_argument("--seed",type=int,default=419)
    p.add_argument("--device",choices=("cpu","cuda","auto"),default="auto")
    stage_control.cli(p)
    print(run(p.parse_args()),flush=True)


if __name__=="__main__":
    main()
