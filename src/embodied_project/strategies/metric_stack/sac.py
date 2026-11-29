"""Train the four-action Stack placement GRU from its physical BC actor with fresh twin critics."""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
import math
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control.sac import TwinQ
from embodied_project.strategies.neural_contact import sac as common
from embodied_project.strategies.metric_contact import feedback as stage_control
from embodied_project.workspace import PROJECT_ROOT, write_json
from . import policy, sampler
from .supervision import action_loss, layout_weights


SOURCE_KEYS = ("prefix","prefix_sha256","vision","vision_sha256","alignment","alignment_sha256")
FINGERPRINT_KEYS = ("prefix_sha256","vision_sha256","alignment_sha256")
GAMMA = .997
DEMO_OBJECTIVE = "placement_imitation_motion_and_release_v1"


class Replay(common.Replay):
    def __init__(self, capacity):
        width = policy.HISTORY*policy.FRAME_SIZE
        self.widths = (width,policy.ACTION_DIM,1,width,1)
        self.values = np.empty((capacity,sum(self.widths)),dtype=np.float32)
        self.cursor = self.size = 0


class Learner:
    def __init__(self, actor, lr, tau, alpha, bc_weight):
        self.actor = actor.train().requires_grad_(True)
        device = next(actor.parameters()).device
        self.q = TwinQ(policy.HISTORY*policy.FRAME_SIZE,policy.ACTION_DIM).to(device)
        self.target_q = deepcopy(self.q).requires_grad_(False)
        self.actor_opt = torch.optim.Adam(actor.parameters(),lr=lr)
        self.q_opt = torch.optim.Adam(self.q.parameters(),lr=lr)
        self.log_alpha = torch.tensor(math.log(alpha),device=device,requires_grad=True)
        self.alpha_opt = torch.optim.Adam([self.log_alpha],lr=lr)
        self.tau, self.bc_weight = tau, bc_weight

    def update(self,batch,demo, *, demo_positive=None):
        window,action,reward,following,discount = batch
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            future,logp = self.actor.sample(following)
            target = common.soft_target(reward,discount,self.target_q(following.flatten(1),future),logp,alpha)
        q1,q2 = self.q(window.flatten(1),action)
        q_loss = F.mse_loss(q1,target)+F.mse_loss(q2,target)
        self.q_opt.zero_grad(set_to_none=True)
        q_loss.backward()
        q_grad = nn.utils.clip_grad_norm_(self.q.parameters(),10.,error_if_nonfinite=True)
        self.q_opt.step()
        self.q.requires_grad_(False)
        sampled,logp = self.actor.sample(window)
        q_value = torch.minimum(*self.q(window.flatten(1),sampled))
        actor_loss = (alpha*logp-q_value).mean()
        bc_loss = window.new_zeros(())
        if demo is not None:
            if demo_positive is None:
                # Continue checkpoints trained with the original four-coordinate regression.
                bc_loss = F.smooth_l1_loss(self.actor(demo[0]),demo[1])
            else:
                bc_loss = action_loss(self.actor, demo[0], demo[1], demo_positive)
        self.actor_opt.zero_grad(set_to_none=True)
        (actor_loss+self.bc_weight*bc_loss).backward()
        actor_grad = nn.utils.clip_grad_norm_(self.actor.parameters(),10.,error_if_nonfinite=True)
        self.actor_opt.step()
        self.q.requires_grad_(True)
        # logp includes the Jacobian of the three-dimensional ball action and the independent gate.
        alpha_loss = -(self.log_alpha*(logp.detach()-policy.ACTION_DIM)).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()
        with torch.no_grad():
            for dest,src in zip(self.target_q.parameters(),self.q.parameters(),strict=True):
                dest.lerp_(src,self.tau)
        return torch.stack((q_loss,actor_loss,bc_loss,alpha,-logp.mean(),q_value.mean(),
                            (q1-target).abs().mean(),actor_grad,q_grad)).detach()


def read(path):
    return json.loads(Path(path).read_bytes())


def dependencies(root,meta):
    return {name:policy.source_path(root,meta,name) for name in ("prefix","vision","alignment")}


def excluded_layouts(root, source, meta, extra=()):
    """Return the union of recorded BC, vision, prefix and earlier evaluation layouts."""
    from embodied_project.strategies.metric_contact.vision import MetricSensor

    receipt = source.parent/"protocol.json"
    bc_protocol = read(receipt)
    if meta.get("supervision_protocol_sha256") is not None and digest(receipt) != meta["supervision_protocol_sha256"]:
        raise ValueError("Placement BC differs from its pinned supervision protocol")
    if (any(bc_protocol.get(k) != meta.get(k) for k in FINGERPRINT_KEYS)
            or "training_seeds" not in bc_protocol or "validation_seeds" not in bc_protocol):
        raise ValueError("Placement BC protocol does not describe the frozen sources and layouts")
    if set(bc_protocol["training_seeds"]) & set(bc_protocol["validation_seeds"]):
        raise ValueError("Placement BC fitted and validated on a shared layout")
    fit = source.parent/"fit.json"
    if fit.is_file() and read(fit)["actor_sha256"] != digest(source):
        raise ValueError("Placement BC weights differ from their supervised-fit receipt")
    deps = dependencies(root,meta)
    explicit, domains, receipts = set(), set(), {}
    def record(data, label):
        receipts[str(label)] = digest(label)
        for field in ("training_seeds","validation_seeds","development","independent_strong","independent_course",
                      "previously_exposed_layouts","seeds"):
            explicit.update(map(int,data.get(field,[])))
        if "seed_start" in data and "seed_span" in data:
            domains.add((int(data["seed_start"]),int(data["seed_span"])))
        domains.update(tuple(map(int,p)) for p in data.get("training_seed_domains",[]))
    record(bc_protocol,receipt)
    prefix_folder = deps["prefix"].parent
    extra_paths = set(map(Path,extra))
    for path in [prefix_folder/"protocol.json",prefix_folder/"config.json",*extra_paths]:
        if path.is_file():
            record(read(path),path)
        elif path in extra_paths:
            raise FileNotFoundError(path)
    sensor = MetricSensor(root,deps["vision"],device="cpu")
    for split in ("training","validation"):
        explicit.update(map(int,sensor.split_seeds[split]))
    if deps["alignment"] is not None:
        payload = torch.load(deps["alignment"],map_location="cpu",weights_only=True)
        splits = payload.get("split_seeds")
        if not isinstance(splits,dict):
            raise ValueError("The learned alignment source requires a recorded training and validation split")
        for split in ("training","validation"):
            explicit.update(map(int,splits[split]))
    return explicit,domains,receipts


def demonstrations(path, meta, device, physical, *, match_imitation=False):
    if physical["features_sha256"] != digest(path):
        raise ValueError("The SAC demonstration anchor differs from the BC training cache")
    with np.load(path,allow_pickle=False) as data:
        receipt = json.loads(str(data["metadata"].item()))
        if (not stage_control.same_recorded_controls(meta,receipt) or ("retry_monitor_sha256" in data and
                str(data["retry_monitor_sha256"].item())!=stage_control.recorded_retry_fingerprint(receipt))):
            raise ValueError("Collect the Stack demonstration anchor under the selected stage controls and retry rule")
        if (any(receipt.get(k)!=meta.get(k) for k in FINGERPRINT_KEYS) or
                receipt.get("action_contract",receipt.get("format")) != policy.FORMAT or
                any(receipt[k] != physical[k] for k in ("training_seeds","validation_seeds"))):
            raise ValueError("Stack BC feature cache does not match the placement actor")
        x,y = data["windows"],data["actions"]
        ids, val = data["train_seed"],data["validation_seed"]
        if (not len(x) or x.shape!=(len(y),policy.HISTORY,policy.FRAME_SIZE) or y.shape!=(len(x),policy.ACTION_DIM)
                or len(ids)!=len(x) or set(ids.tolist()) & set(val.tolist())
                or not set(ids.tolist()) <= set(physical["training_seeds"])
                or not set(val.tolist()) <= set(physical["validation_seeds"])
                or not np.isfinite(x).all() or not np.isfinite(y).all() or np.max(np.abs(y))>1.00001
                or np.any(np.linalg.norm(y[:,:3],axis=1)>1.00001)):
            raise ValueError("Invalid or cross-split four-component Stack demonstrations")
        tensors = (torch.as_tensor(x,dtype=torch.float32,device=device),torch.as_tensor(y,dtype=torch.float32,device=device))
        if not match_imitation:
            return tensors
        weights = layout_weights(ids)
        positive = float(weights[y[:, 3] > 0].sum())
        if not 0 < positive < 1:
            raise ValueError("Placement demonstrations must contain both hold and release votes")
        return (*tensors, torch.as_tensor(weights, dtype=torch.float32, device=device), positive)


def train(args):
    if (args.seed<0 or args.seed_start<0 or args.seed_span<3*args.workers or args.workers<1 or args.batch_size<1
            or args.warmup<1 or args.replay_capacity<max(args.warmup,args.batch_size)
            or not all(np.isfinite(x) and x>0 for x in (args.learning_rate,args.initial_alpha,args.gamma,
                         args.tau,args.updates_per_decision,args.checkpoint_interval))
            or args.gamma>1 or args.tau>1 or any(not np.isfinite(x) or x<0 for x in (
                args.action_noise,args.shaping_weight,args.bc_weight)) or (args.bc_weight and not args.data)
            or (args.seconds is not None and (not np.isfinite(args.seconds) or args.seconds<=0))):
        raise ValueError("Invalid Stack SAC training schedule")
    root,bc,out = args.root.resolve(),args.bc.resolve(),args.output.resolve()
    if out.exists():
        raise FileExistsError(out)
    device = torch.device(args.device)
    stop = args.stop_file.resolve() if args.stop_file else out/"stop.request"
    if device.type=="cpu":
        torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    bc_hash = digest(bc)
    base,meta = policy.load_actor(bc,task="stack",device="cpu")
    if meta["stage"] != "metric_stack_physical_bc":
        raise ValueError("Start from the independently supervised Stack placement BC actor")
    excluded,domains,receipts = excluded_layouts(root,bc,meta,args.exclude_protocol)
    first,end = args.seed_start,args.seed_start+args.seed_span
    if any(first<=s<end for s in excluded) or any(first<lo+span and lo<end for lo,span in domains):
        raise ValueError("The online layout domain overlaps previously trained, validated or opened layouts")
    initial,actor = bc,base.to(device)
    if args.resume_training_state:
        path = args.resume_training_state.resolve()
        manifest = path if path.suffix==".json" else path.with_suffix(".json")
        receipt = read(manifest)
        initial = manifest.parent/receipt["actor_file"]
        actor,more = policy.load_actor(initial,task="stack",device=device)
        if (digest(initial)!=receipt["actor_artifact_sha256"] or receipt["contract"]["source_bc_sha256"]!=bc_hash
                or any(more.get(k)!=meta.get(k) for k in FINGERPRINT_KEYS)):
            raise ValueError("Resume state has a different BC or frozen-prefix lineage")
    source = {k:meta.get(k) for k in SOURCE_KEYS}
    requested = getattr(args, "feedback", None)
    previous=more if args.resume_training_state else meta
    controls=stage_control.control_fields("stack",previous,requested,precision=True,
                                         retry_monitor_sha256=getattr(args,"retry_monitor_sha256",None))
    active=controls["feedback"]
    meta.pop("feedback",None)
    meta.pop("retry_monitor_sha256",None)
    if active:
        source.update(controls)
    # Canonical references continue to resolve when the completed run is copied to another machine.
    for name,path in dependencies(root,meta).items():
        if path is not None:
            source[name] = path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)
    meta.update(source)
    requested_objective = getattr(args, "match_imitation", False)
    if args.resume_training_state:
        match_imitation = receipt["contract"].get("demo_objective") == DEMO_OBJECTIVE
        if requested_objective and not match_imitation:
            raise ValueError("Changing the demonstration objective requires a fresh trial from BC")
    else:
        match_imitation = requested_objective
    if match_imitation and not args.bc_weight:
        raise ValueError("The imitation objective requires a nonzero demonstration weight")
    demos = demonstrations(args.data,meta,device,read(bc.parent/"protocol.json"),
                           match_imitation=match_imitation) if args.bc_weight else None
    replay = Replay(args.replay_capacity)
    learner = Learner(actor,args.learning_rate,args.tau,args.initial_alpha,args.bc_weight)
    generators = {name:np.random.default_rng(s) for name,s in zip(
        ("replay","layouts","actions"),np.random.SeedSequence(args.seed).spawn(3),strict=True)}
    config = {key:getattr(args,key) for key in ("seed","seed_start","seed_span","workers","device","collector_device",
        "batch_size","warmup","updates_per_decision","replay_capacity","action_noise","learning_rate","gamma","tau",
        "initial_alpha","bc_weight","shaping_weight")}
    contract = dict(config,task="stack",action_contract=policy.FORMAT,source_bc_sha256=bc_hash,
        prefix_sha256=meta["prefix_sha256"],vision_sha256=meta["vision_sha256"],alignment_sha256=meta.get("alignment_sha256"),
        action_dim=policy.ACTION_DIM,history=policy.HISTORY,frame_size=policy.FRAME_SIZE,
        bc_protocol_sha256=digest(bc.parent/"protocol.json"),demo_cache_sha256=digest(args.data) if demos else None,
        reward="official_stack_success_plus_potential_difference_xy15mm_surfacegap10mm_v1",
        course_time_limit="absorbing; last placement action spans all scripted release/hold steps")
    if match_imitation:
        contract["demo_objective"] = DEMO_OBJECTIVE
    if active:
        contract.update(controls)
    prior = dict.fromkeys(common.COUNTERS,0)
    seen,completed,credit,recent,restored,changes = set(),set(),0.,[],None,{}
    if args.resume_training_state:
        prior,seen,completed,credit,recent,restored,changes = common._restore_training_state(
            args.resume_training_state,contract,digest(initial),learner,replay,generators,device,args.allow_schedule_change)
    start = monotonic()
    deadline = start+args.seconds if args.seconds else float("inf")
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/"config.json",dict(contract,action_contract=policy.FORMAT,stage="sac",
        initial_actor=str(initial),initial_actor_sha256=digest(initial),source_bc=str(bc),parent_sha256=digest(initial),
        checkpoint_interval_seconds=args.checkpoint_interval,resume_contract=contract,restored_state_sha256=restored,
        schedule_changes=changes,excluded_receipts=receipts,training_seed_domains=[[first,args.seed_span]],
        actor_parameters=sum(p.numel() for p in actor.parameters()),critic_action_width=policy.ACTION_DIM))
    recent = deque(recent,maxlen=50)
    local = dict.fromkeys(common.COUNTERS,0)
    snapshots = {}
    losses = latest_state = None
    layouts = common.OngoingLayouts(generators["layouts"],seen,first,args.seed_span,prior["scheduled_draws"])
    rng = generators["replay"]

    def total():
        return {k:prior[k]+local[k] for k in local}

    def snapshot(name,save_state):
        nonlocal latest_state
        path = out/f"actor-{name}.pt"
        policy.save_actor(path,actor,stage="sac",parent_sha256=digest(initial),**source)
        snapshots[name] = dict(file=path.name,artifact_sha256=digest(path),weights_sha256=common.actor_hash(actor),
            lifetime=total(),elapsed=monotonic()-start,optimizer_updates=local["optimizer_updates"])
        if save_state:
            latest_state = common._save_training_state(out,contract,snapshots[name],learner,replay,generators,
                                                       seen,completed,credit,total(),recent,device)
        return snapshots[name]

    def progress():
        return dict(local,elapsed=monotonic()-start,lifetime=total(),replay_size=replay.size,
            unique_scheduled_layouts=len(seen),unique_completed_layouts=len(completed),update_credit=credit,
            recent_collection_success=float(np.mean(recent)) if recent else None,
            **(dict(zip(common.LOSS_KEYS,losses.detach().cpu().tolist(),strict=True)) if losses is not None else {}))

    def updates():
        nonlocal credit,losses
        while credit>=1 and monotonic()<deadline and not stop.is_file():
            batch = replay.sample(rng,args.batch_size,device)
            demo = None
            if demos is not None:
                if match_imitation:
                    ids = torch.multinomial(demos[2], args.batch_size, replacement=True)
                else:
                    ids = torch.randint(len(demos[0]),(args.batch_size,),device=device)
                demo = demos[0][ids],demos[1][ids]
            losses = learner.update(batch,demo,demo_positive=demos[3] if match_imitation else None)
            local["optimizer_updates"] += 1
            credit -= 1

    snapshot("initial",False)
    setup = (root,meta,args.collector_device,args.gamma,args.action_noise,args.shaping_weight,stop)
    interval = 1
    with (
        ProcessPoolExecutor(args.workers,mp_context=get_context("spawn"),initializer=sampler.initialize,initargs=setup) as pool,
        (out/"episodes.jsonl").open("x",encoding="utf-8") as episodes,
        (out/"metrics.jsonl").open("x",encoding="utf-8") as metrics,
    ):
        print(json.dumps(progress()),file=metrics,flush=True)
        updates()
        while monotonic()<deadline and not stop.is_file():
            parameters = {k:v.detach().cpu().numpy() for k,v in actor.state_dict().items()}
            jobs = [(total()["optimizer_updates"],parameters,layouts.draw(),int(generators["actions"].integers(2**31)),deadline,True)
                    for _ in range(args.workers)]
            local["scheduled_draws"] += len(jobs)
            added = 0
            for rows,row in pool.map(sampler.collect,jobs):
                print(json.dumps(dict(row,round=local["round"]+1)),file=episodes,flush=True)
                local["environment_steps"] += row["steps"]
                local["actor_decisions"] += row["decisions"]
                if row["partial"]:
                    continue
                replay.add(rows)
                added += len(rows)
                completed.add(row["seed"])
                recent.append(row["success"])
                local["episodes"] += 1
                local["successes"] += int(row["success"])
            local["round"] += 1
            local["replay_transitions"] += added
            if replay.size >= max(args.warmup,args.batch_size):
                credit += added*args.updates_per_decision
                updates()
            checkpoint = {}
            elapsed = monotonic()-start
            if args.seconds and "middle" not in snapshots and elapsed>=args.seconds/2:
                snapshot("middle",False)
            if elapsed >= interval*args.checkpoint_interval:
                interval = max(interval,int(elapsed//args.checkpoint_interval))
                name = f"interval-{interval:04d}"
                checkpoint = dict(checkpoint=name,checkpoint_artifact=snapshot(name,True),training_state=latest_state)
                interval += 1
            print(json.dumps(dict(progress(),**checkpoint)),file=metrics,flush=True)
    snapshot("final",True)
    result = dict(progress(),checkpoints=snapshots,training_state=latest_state,stopped=stop.is_file(),
                  parameters_changed=snapshots["initial"]["weights_sha256"]!=snapshots["final"]["weights_sha256"])
    write_json(out/"summary.json",result)
    return out/"summary.json"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=PROJECT_ROOT)
    p.add_argument("--bc",type=Path,required=True)
    stage_control.cli(p)
    p.add_argument("--data",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seconds",type=float)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--collector-device",choices=("cuda","cpu"),default="cpu")
    p.add_argument("--seed",type=int,default=419)
    p.add_argument("--seed-start",type=int,default=45000000)
    p.add_argument("--seed-span",type=int,default=1000000)
    p.add_argument("--learning-rate",type=float,default=.0001)
    p.add_argument("--warmup",type=int,default=256)
    p.add_argument("--batch-size",type=int,default=128)
    p.add_argument("--replay-capacity",type=int,default=50000)
    p.add_argument("--updates-per-decision",type=float,default=.25)
    p.add_argument("--action-noise",type=float,default=.003)
    p.add_argument("--initial-alpha",type=float,default=.01)
    p.add_argument("--tau",type=float,default=.005)
    p.add_argument("--gamma",type=float,default=GAMMA)
    p.add_argument("--shaping-weight",type=float,default=.5)
    p.add_argument("--bc-weight",type=float,default=0.)
    p.add_argument("--match-imitation", action="store_true",
                   help="Use the experimental layout-balanced BC motion loss and hold/release classification")
    p.add_argument("--checkpoint-interval",type=float,default=300.)
    p.add_argument("--stop-file",type=Path)
    p.add_argument("--resume-training-state",type=Path)
    p.add_argument("--allow-schedule-change",action="store_true")
    p.add_argument("--exclude-protocol",type=Path,action="append",default=[])
    print(train(p.parse_args(argv)),flush=True)


if __name__=="__main__":
    main()
