"""Train four-dimensional precision actions on physically successful Stack demonstrations."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import torch

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control.recurrent import select_device
from embodied_project.strategies.metric_contact import feedback as stage_control
from embodied_project.workspace import PROJECT_ROOT, write_json
from . import policy
from .supervision import action_loss, layout_weights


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


def initial_actor(root, source, cache):
    from embodied_project.strategies.neural_contact.sac import actor_hash
    from . import sac
    from .sampler import prefix_feedback

    actor, meta = policy.load_actor(source, task="stack", device="cpu")
    protocol_path, fit_path = source.parent / "protocol.json", source.parent / "fit.json"
    parent, fit = sac.read(protocol_path), sac.read(fit_path)
    source_sha, protocol_sha, weights_sha = digest(source), digest(protocol_path), actor_hash(actor)
    if (meta["stage"] != "metric_stack_physical_bc" or cache.get("task") != "stack"
            or parent.get("task") != "stack" or parent.get("action_contract") != policy.FORMAT
            or parent.get("schema") != policy.SCHEMA):
        raise ValueError("Warm initialization requires a supervised Stack precision BC and its matching contract")
    if (fit.get("actor_sha256") != source_sha or fit.get("protocol_sha256", protocol_sha) != protocol_sha
            or meta.get("supervision_protocol_sha256", protocol_sha) != protocol_sha
            or any(fit[k] != weights_sha for k in ("actor_weights_sha256", "weights_sha256") if k in fit)):
        raise ValueError("Initial BC or supervision protocol differs from its fit receipt")
    for key in sac.FINGERPRINT_KEYS:
        if meta.get(key) != cache.get(key) or parent.get(key) != cache.get(key):
            raise ValueError(f"Initial BC and physical demonstration cache differ on {key}")
    grasp = prefix_feedback(meta.get("feedback"))
    if (not stage_control.same_recorded_controls(meta, cache) or not stage_control.same_recorded_controls(meta, parent)
            or ("feedback" in fit and not stage_control.same_recorded_controls(meta, fit))
            or any(m.get("original_prefix_feedback", grasp) != grasp for m in (cache, parent))):
        raise ValueError("Initial BC and physical demonstrations have different feedback or grasp rules")
    exposed, domains, receipts = sac.excluded_layouts(root, source, meta)
    if any(s in exposed or any(lo <= s < lo + count for lo,count in domains) for s in cache["validation_seeds"]):
        raise ValueError("A new validation layout was already exposed to the initial BC or its dependencies")
    # Keep the cache splits intact for demonstration replay. Downstream RL and course
    # evaluation also exclude these separately registered ancestor exposures.
    ancestry = dict(initialization="verified_physical_bc", parent_bc=policy.source_reference(root, source),
                    parent_bc_sha256=source_sha, parent_weights_sha256=weights_sha,
                    parent_protocol_sha256=protocol_sha, parent_fit_sha256=digest(fit_path),
                    parent_receipts={policy.source_reference(root, Path(k)):v for k,v in receipts.items()},
                    previously_exposed_layouts=sorted(exposed | set(cache.get("previously_exposed_layouts", []))),
                    training_seed_domains=sorted(domains | set(map(tuple, cache.get("training_seed_domains", [])))))
    return actor, ancestry


def run(args):
    if min(args.epochs,args.batch_size)<1 or args.lr<=0 or not np.isfinite(args.lr):
        raise ValueError("Expected positive training epochs, batch size and learning rate")
    root = args.root.resolve()
    path,out = root/args.features,(root/args.output).resolve()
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
    source = getattr(args, "initial_actor", None)
    if source is not None:
        if out.exists():
            raise FileExistsError(f"Choose a new output directory for the warm BC: {out}")
        initial, ancestry = initial_actor(root, (root/source).resolve(), meta)
        protocol.update(ancestry)
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out.parent) as temporary:
            staging = Path(temporary) / "placement"
            staging.mkdir()
            _fit(args, staging, meta, groups, sources, protocol, initial)
            staging.rename(out)
        return out / "bc.pt"
    out.mkdir(parents=True,exist_ok=True)
    if (out/"protocol.json").exists():
        prior = json.loads((out/"protocol.json").read_text(encoding="utf-8"))
        if prior.get("initialization") == "verified_physical_bc":
            raise ValueError("Cold fitting cannot replace a warm BC output")
        if prior.get("features_sha256")!=protocol["features_sha256"] or prior.get("feedback",{})!=meta["feedback"]:
            raise ValueError("BC output already contains a different physical cache or stage feedback")
    return _fit(args, out, meta, groups, sources, protocol, None)


def _fit(args, out, meta, groups, sources, protocol, initial):
    write_json(out/"protocol.json",protocol)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4,torch.get_num_threads()))
    rng = np.random.default_rng(args.seed)
    device = select_device(args.device)
    actor = policy.LocalActor().to(device)
    zero = policy.save_actor(out/"zero.pt",actor,stage="metric_stack_zero",**sources)
    if initial is not None:
        actor.load_state_dict(initial.state_dict())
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
                    loss = action_loss(actor, inputs[index], target, positive)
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
    parent_sha = protocol["parent_bc_sha256"] if initial is not None else digest(zero)
    bc = policy.save_actor(out/"bc.pt",actor,stage="metric_stack_physical_bc",parent_sha256=parent_sha,**sources)
    lineage = {}
    if initial is not None:
        from embodied_project.strategies.neural_contact.sac import _atomic_torch_save, actor_hash
        receipt_sha = digest(out/"protocol.json")
        payload = torch.load(bc, map_location="cpu", weights_only=True)
        payload["supervision_protocol_sha256"] = receipt_sha
        _atomic_torch_save(payload, bc)
        lineage = dict(initialization=protocol["initialization"], parent_sha256=parent_sha,
                       parent_protocol_sha256=protocol["parent_protocol_sha256"], parent_fit_sha256=protocol["parent_fit_sha256"],
                       parent_weights_sha256=protocol["parent_weights_sha256"], actor_weights_sha256=actor_hash(actor),
                       protocol_sha256=receipt_sha)
    reports = {}
    for name,(x,a,ids,t,_) in groups.items():
        reports[name] = dict(actor=metrics(predict(actor,x,device),a,ids,t),zero=metrics(np.zeros_like(a),a,ids,t))
    write_json(out/"fit.json",dict(best_epoch=best_epoch,fit_seconds=monotonic()-started,
                                   zero_sha256=digest(zero),actor_sha256=digest(bc),comparison=reports,feedback=meta["feedback"],
                                   retry_monitor_sha256=meta.get("retry_monitor_sha256"), **lineage))
    return bc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=PROJECT_ROOT)
    p.add_argument("--features",type=Path,required=True)
    p.add_argument("--initial-actor", type=Path, help="Initialize from a verified physical Stack BC using this cache's sensor and controls")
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
