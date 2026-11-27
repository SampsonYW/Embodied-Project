"""One isolated DAgger fit, preserving the original six-joint incremental actor and replay data."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.neural_contact.imitation import predict, simulation_arrays
from embodied_project.strategies.neural_contact.model import ACTION_LIMITS, load_actor, save_actor
from embodied_project.workspace import PROJECT_ROOT, write_json


SOURCE_WEIGHTS = {"real":.5, "original_sim":.25, "dagger":.25}


def read_sources(study, new):
    parent = study/"aligned-bc/bc.pt"
    receipt = json.loads((study/"aligned-bc/fit.json").read_bytes())
    paths = {"real":study/"real-bc/real_features.npz", "original_sim":study/"sim-features.npz", "dagger":new}
    hashes = {k:digest(v) for k,v in paths.items()}
    if (digest(parent)!=receipt["actor_sha256"] or hashes["real"]!=receipt["features_sha256"]
            or hashes["original_sim"]!=receipt["sim_features_sha256"]):
        raise ValueError("The frozen source data or initial aligned policy differs from the original receipt")
    with np.load(paths["real"],allow_pickle=False) as archive:
        real = {p:{"obs":archive[p+"_obs"],"actions":archive[p+"_actions"]} for p in ("train","validation")}
        meta = json.loads(str(archive["metadata"]))
    task, stride, vision = meta["task"], meta["camera_stride"], meta["vision_sha256"]
    sources={"real":real, **{k:simulation_arrays(paths[k],task,stride,vision) for k in ("original_sim","dagger")}}
    return parent, sources, hashes, meta


def train(actor, sources, device, epochs, seed):
    arrays={name:{split:(torch.as_tensor(g["obs"],device=device),torch.as_tensor(g["actions"],device=device))
                  for split,g in group.items()} for name,group in sources.items()}
    optimizer=torch.optim.AdamW(actor.parameters(),lr=.0003,weight_decay=1e-4)
    rng=np.random.default_rng(seed)
    n=len(arrays["real"]["train"][0])
    best_epoch,best_score,state=None,float("inf"),None
    history=[]
    count={name:0 for name in sources}
    for epoch in range(epochs+1):
        if epoch:
            actor.train()
            epoch_draws=0
            for idx in np.array_split(rng.permutation(n),(n+127)//128):
                # One complete real-data pass. Split its paired simulation draws evenly by source.
                original_count=(epoch_draws+len(idx))//2 - epoch_draws//2
                epoch_draws+=len(idx)
                sim_counts={"original_sim":original_count,"dagger":len(idx)-original_count}
                xb,yb=[],[]
                for name,data in arrays.items():
                    x,y=data["train"]
                    ii=idx if name=="real" else rng.integers(len(x),size=sim_counts[name])
                    ids=torch.as_tensor(ii,device=device)
                    xb.append(x[ids])
                    yb.append(y[ids])
                    count[name]+=len(ii)
                loss=F.smooth_l1_loss(actor(torch.cat(xb)),torch.cat(yb),beta=.1)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(),2.)
                optimizer.step()
        scores={}
        for name,group in arrays.items():
            if "validation" in group:
                x,y=group["validation"]
                scores[name]=float((predict(actor,x)-y).abs().mean())
        selection=sum(SOURCE_WEIGHTS[k]*v for k,v in scores.items())/sum(SOURCE_WEIGHTS[k] for k in scores)
        if selection<best_score:
            best_epoch,best_score,state=epoch,selection,deepcopy(actor.state_dict())
        record=dict(epoch=epoch,validation_normalized_mae=scores,weighted_validation=selection)
        history.append(record)
        if not epoch%5 or epoch==epochs:
            print(json.dumps(record),flush=True)
    actor.load_state_dict(state)
    actor.eval()
    errors={}
    for name,data in arrays.items():
        if "validation" in data:
            x,y=data["validation"]
            rad=(predict(actor,x)-y).abs().cpu().numpy()*ACTION_LIMITS
            errors[name]=dict(ticks=len(x),bounded_delta_mae_rad=float(rad.mean()),by_joint_mae_rad=rad.mean(axis=0).tolist())
    return dict(selected_epoch=best_epoch, sampled_training_ticks=count, validation=errors, epochs=history)


def run(root, study, new, out, device="cpu"):
    parent,sources,hashes,contract=read_sources(study,new)
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(min(4,torch.get_num_threads()))
    actor,meta=load_actor(parent,task=contract["task"],device=device,vision_sha256=contract["vision_sha256"])
    source=Path(meta["vision"])
    if not (root/source).is_file() and "/outputs/" in source.as_posix():
        source=Path("outputs")/source.as_posix().rsplit("/outputs/",1)[1]
    if digest(root/source)!=meta["vision_sha256"]:
        raise ValueError("Local detector differs from the original aligned actor")
    entries={k:{s:len(g["actions"]) for s,g in group.items()} for k,group in sources.items()}
    plan=dict(seed=419,epochs=20,batch_size=256,lr=.0003,initial_sha256=digest(parent),inputs_sha256=hashes,
        planned_source_weights=SOURCE_WEIGHTS,source_ticks=entries,
        selection="lowest prespecified source-weighted normalized MAE on available validations including epoch zero")
    write_json(out/"protocol.json",plan)
    started=monotonic()
    report=train(actor,sources,device,plan["epochs"],plan["seed"])
    fit_seconds=monotonic()-started
    path=out/"bc.pt"
    save_actor(path,actor,task=meta["task"],vision=source.as_posix(),vision_sha256=meta["vision_sha256"],
               camera_stride=meta["camera_stride"],planner_sha256=meta["planner_sha256"],stage="dagger_bc",
               parent_sha256=digest(parent))
    write_json(out/"fit.json",dict(**report,actor_sha256=digest(path),parent_sha256=digest(parent),fit_seconds=fit_seconds))
    return path


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=PROJECT_ROOT)
    parser.add_argument("--study",type=Path,required=True)
    parser.add_argument("--dagger",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--device",default="cpu",choices=("cpu","cuda"))
    a=parser.parse_args()
    print(run(a.root.resolve(),a.study.resolve(),a.dagger.resolve(),a.output.resolve(),a.device),flush=True)
