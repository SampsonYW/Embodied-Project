"""Isolated Stack ablation: the same GRU predicts an absolute target relative to skill entry."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from embodied_project.conventions import ARM_INDEX, JOINT_NAMES
from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control.contract import Contract
from embodied_project.strategies.neural_contact.imitation import predict
from embodied_project.strategies.neural_contact.model import ACTION_LIMITS, ContactActor, load_actor
from embodied_project.strategies.neural_contact.policy import build_policy as make_contact_policy
from embodied_project.workspace import PROJECT_ROOT, write_json


FORMAT = "entry_relative_joint_target_experiment_v1"
Q_REL = slice(28,34)
PREVIOUS = slice(34,40)


def inputs_and_goals(study):
    sources = {"real":{}, "simulation":{}}
    with np.load(study/"real-bc/real_features.npz", allow_pickle=False) as real, np.load(study/"sim-features.npz", allow_pickle=False) as sim:
        for split, prefix in (("train",""), ("validation","val_")):
            x, raw_delta = real[f"{split}_obs"], real[f"{split}_delta_rad"]
            goal = x[:,-1,Q_REL] + raw_delta
            x[:,:,PREVIOUS] = 0
            sources["real"][split] = x,goal
            windows, bounded = sim[prefix+"windows"], sim[prefix+"actions"]
            goals, relative = [],[]
            for file in sorted((study/"teacher").glob(split+"-*.npz")):
                with np.load(file, allow_pickle=False) as trace:
                    q, command = trace["measured"], trace["target"]
                relative.append(q-q[0])
                goals.append(command-q[0])
            rel, goal = np.concatenate(relative),np.concatenate(goals)
            np.testing.assert_allclose(windows[:,-1,Q_REL],rel,atol=2e-6)
            np.testing.assert_allclose(np.clip((goal-rel)/ACTION_LIMITS,-1,1), bounded, atol=2e-6)
            windows[:,:,PREVIOUS] = 0
            sources["simulation"][split] = windows,goal
    return sources


def train_stage(actor, groups, *, epochs, seed, batch_size, lr, device, scale):
    rng = np.random.default_rng(seed)
    tensors = {name:{part:(torch.as_tensor(x,device=device),
                            torch.as_tensor(np.clip(goal/scale,-1,1).astype(np.float32),device=device))
                     for part,(x,goal) in values.items()} for name,values in groups.items()}
    x,y=tensors["real"]["train"]
    mixed="simulation" in groups
    batch = batch_size//2 if mixed else batch_size
    optimizer=torch.optim.AdamW(actor.parameters(),lr=lr,weight_decay=1e-4)
    best_epoch,best_value,snapshot=None,float("inf"),None
    curve = []
    for epoch in range(epochs+1):
        if epoch:
            actor.train()
            for indices in np.array_split(rng.permutation(len(x)), (len(x)+batch-1)//batch):
                selected=torch.as_tensor(indices,device=device)
                xb,yb=x[selected],y[selected]
                if mixed:
                    sx,sy=tensors["simulation"]["train"]
                    i=torch.as_tensor(rng.integers(len(sx),size=len(indices)),device=device)
                    xb,yb=torch.cat((xb,sx[i])),torch.cat((yb,sy[i]))
                loss=F.smooth_l1_loss(actor(xb),yb,beta=.1)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(),2.)
                optimizer.step()
        scores={name:float((predict(actor,t["validation"][0])-t["validation"][1]).abs().mean()) for name,t in tensors.items()}
        score=float(np.mean(list(scores.values())))
        if score<best_value:
            best_epoch,best_value,snapshot=epoch,score,deepcopy(actor.state_dict())
        record=dict(epoch=epoch,validation_normalized_mae=scores)
        curve.append(record)
        if epoch%5==0 or epoch==epochs:
            print(json.dumps(dict(stage="mixed" if mixed else "real",**record)),flush=True)
    actor.load_state_dict(snapshot)
    return dict(selected_epoch=best_epoch,curve=curve)


class EntryTargetPolicy:
    def __init__(self, base, scale):
        self.base, self.scale = base, np.asarray(scale,np.float32)
        bounds = Contract.nominal(base.task)
        self.low, self.high = np.asarray(bounds.lower),np.asarray(bounds.upper)
        self.reset()

    def __getattr__(self, name):
        return getattr(self.base, name)

    def reset(self):
        self.base.reset()
        self.base.diagnostics.update(entry_target_actions=0, maximum_entry_urdf_clip_rad=0.)

    def __call__(self, observation):
        decision = self.base.prepare(observation)
        if decision is None:
            return self.base.act(observation)
        if np.any(decision.window[:,PREVIOUS]):
            raise ValueError("The entry-target controller requires an empty previous-action channel")
        with torch.inference_mode():
            device = next(self.base.actor.parameters()).device
            normalized = self.base.actor(torch.as_tensor(decision.window[None],device=device))[0].cpu().numpy()
        raw=self.base.origin+self.scale*normalized
        target=np.clip(raw,self.low,self.high)
        # Use the shared handoff/schedule advancement and keep next frame's previous-action input zero.
        command=self.base.act(observation, action=np.zeros(6,np.float32))
        command[ARM_INDEX[decision.arm]]=target
        self.base.planner.command=command.copy()
        self.base.diagnostics["entry_target_actions"]+=1
        self.base.diagnostics["maximum_entry_urdf_clip_rad"]=max(self.base.diagnostics["maximum_entry_urdf_clip_rad"],
                                                                  float(np.max(np.abs(target-raw))))
        return command


def build_policy(root, path, device="cpu"):
    root=Path(root)
    data=torch.load(path,map_location="cpu",weights_only=True)
    if data["format"]!=FORMAT or digest(root/data["vision"])!=data["vision_sha256"] or digest(root/f"configs/policies/{data['task']}.json")!=data["planner_sha256"]:
        raise ValueError("Incompatible entry target experiment or frozen sensor/planner mismatch")
    actor=ContactActor()
    actor.load_state_dict(data["actor"])
    base=make_contact_policy(root,data["task"],actor.eval(),data["vision"],device,data["camera_stride"])
    return EntryTargetPolicy(base,data["scale_rad"])


def run(study, output, device="cpu", *, seed=419, epochs=20, batch_size=256, lr=.0003):
    output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(min(4,torch.get_num_threads()))
    groups=inputs_and_goals(study)
    training_goals=np.vstack([g["train"][1] for g in groups.values()])
    scale=np.maximum(ACTION_LIMITS,1.05*np.max(np.abs(training_goals),axis=0))
    initial=study/"real-bc/initial.pt"
    actor, meta=load_actor(initial,task="stack",device=device)
    source=Path(meta["vision"])
    if not (PROJECT_ROOT/source).is_file() and "/outputs/" in source.as_posix():
        source=Path("outputs")/source.as_posix().rsplit("/outputs/",1)[1]
    if digest(PROJECT_ROOT/source)!=meta["vision_sha256"]:
        raise ValueError("Local detector differs from frozen original BC detector")
    meta["vision"]=source.as_posix()
    options=dict(epochs=epochs,seed=seed,batch_size=batch_size,lr=lr,device=device,scale=scale)
    plan=dict(original_initial_sha256=digest(initial),dataset_hashes={n:digest(study/p) for n,p in
        (("real","real-bc/real_features.npz"),("simulation","sim-features.npz"))},
        seed=seed, epochs_per_stage=epochs, batch_size=batch_size, learning_rate=lr,
        training_sources=[["real"],["real","simulation"]], scale_rad=dict(zip(JOINT_NAMES,scale.tolist())),
        source_ticks={name:{part:len(v[0]) for part,v in g.items()} for name,g in groups.items()},
        architecture_parameters=sum(p.numel() for p in actor.parameters()), previous_action_channels="always zero",
        output_command="URDF-clip(skill_entry_measured_q + scale * GRU_tanh_output)", sensor_stride=2)
    write_json(output/"protocol.json",plan)
    real=train_stage(actor,{"real":groups["real"]},**options)
    mixed=train_stage(actor,groups,**options)
    path=output/"actor.pt"
    torch.save(dict(format=FORMAT,actor=actor.state_dict(),scale_rad=scale.tolist(),
                    **{k:meta[k] for k in ("task","vision","vision_sha256","planner_sha256","camera_stride")}),path)
    validation={}
    for name,g in groups.items():
        x,goal=g["validation"]
        pred=predict(actor,torch.as_tensor(x,device=device)).cpu().numpy()*scale
        error=np.abs(pred-goal)
        validation[name]=dict(ticks=len(x),mae_rad=float(error.mean()),by_joint_mae_rad=dict(zip(JOINT_NAMES,error.mean(axis=0).tolist())),
                              out_of_scale_fraction=float((np.abs(goal)>scale).mean()))
    write_json(output/"fit.json",dict(initial_sha256=digest(initial),actor_sha256=digest(path),real_stage=real,
                                      mixed_stage=mixed,validation=validation))
    return path


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--device",default="cpu",choices=("cpu","cuda"))
    args=parser.parse_args()
    print(run(args.study.resolve(),args.output.resolve(),args.device),flush=True)
