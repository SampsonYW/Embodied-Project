"""Compare frozen metric BC and SAC under deterministic and stochastic control on the same layouts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from multiprocessing.util import Finalize
from pathlib import Path

import numpy as np
import torch

from embodied_project.conventions import ARM_INDEX, ARM_NAMES, JOINT_NAMES
from embodied_project.policy.artifacts import digest
from embodied_project.strategies.neural_contact.sac import actor_hash
from embodied_project.workspace import PROJECT_ROOT, write_json
from . import DEFAULT_GAMMA, policy
from .evaluate import AuditSampler, STRENGTHS, _snapshots, check_excluded, episode_counts
from .imitation import atomic_npz


MODES = ("bc_deterministic","bc_stochastic","sac_deterministic","sac_stochastic")
ANGLE_COLUMNS = ("issued", "bc_raw_mean", "bc_log_std", "sac_raw_mean", "sac_log_std")


def action_seed(master,layout,draw):
    return int(np.random.SeedSequence([master,layout,draw]).generate_state(1)[0]) % (2**31)


def decision_groups(windows):
    last = windows[:,-1]
    codes = last[:,38:42]
    if (not np.isin(codes,[0.,1.]).all() or not np.all(codes.sum(1)==1)
            or not np.isin(last[:,42],[0.,1.]).all() or not np.all(last[:,47]==1.)):
        raise ValueError("Unexpected arm, physical phase or missing nominal in an online metric window")
    return (np.where(last[:,42]==1.,ARM_INDEX["left"],ARM_INDEX["right"]).astype(np.int8),
            np.asarray(policy.PHASES,dtype=np.int8)[codes.argmax(1)])


class Probe:
    def __init__(self,root,meta,records,device,noise,draws,master):
        self.sampler = AuditSampler(root,meta,device,DEFAULT_GAMMA[meta["task"]],noise,.5,None)
        self.models,self.weights = [],[]
        self.device,self.draws,self.master = torch.device(device),draws,master
        for record in records:
            path = Path(record["path"])
            if digest(path)!=record["sha256"]:
                raise ValueError(f"Frozen input changed: {path}")
            network,_ = policy.load_actor(path,device=self.device,task=meta["task"],vision_sha256=meta["vision_sha256"])
            if actor_hash(network)!=record["weights_sha256"]:
                raise ValueError(f"Frozen weights changed: {path}")
            self.models.append(network.eval())
            self.weights.append({k:v.detach().cpu().numpy() for k,v in network.state_dict().items()})

    @torch.inference_mode()
    def actions(self,rows,seed,mode,draw,rng_seed):
        if not rows:
            return None
        windows = np.stack([r[0] for r in rows])
        acts = np.stack([r[1] for r in rows])
        n = len(rows)
        arm,phase = decision_groups(windows)
        sample = dict(layout=np.full(n,seed,dtype=np.int64),mode=np.full(n,mode,dtype=np.int8),
                      draw=np.full(n,draw,dtype=np.int32),action_seed=np.full(n,rng_seed,dtype=np.int64),
                      tick=np.arange(n,dtype=np.int32),arm=arm,phase=phase,issued=acts)
        x = torch.as_tensor(windows,device=self.device)
        for name,actor in zip(("bc","sac"),self.models,strict=True):
            # Match the online actor's batch size. CUDA GRU kernels for a time batch
            # can round differently from the single physical decision being audited.
            means, scales = [], []
            for window in x.split(1):
                raw, log_std = actor.distribution(window)
                means.append(raw)
                scales.append(log_std)
            sample[name+"_raw_mean"] = torch.cat(means).cpu().numpy()
            sample[name+"_log_std"] = torch.cat(scales).cpu().numpy()
        if (acts.shape!=(n,6) or not all(np.isfinite(sample[k]).all() for k in ANGLE_COLUMNS)
                or np.max(np.abs(acts))>1.00001):
            raise ValueError("Invalid observed action or frozen distribution")
        if mode in (0,2):
            key = "bc_raw_mean" if mode==0 else "sac_raw_mean"
            np.testing.assert_allclose(np.tanh(sample[key]),acts,atol=3e-5,rtol=2e-5)
        return sample

    def run(self,seed):
        episodes,arrays,condition = [],[],None
        for mode,name in enumerate(MODES):
            version,stochastic = mode//2,bool(mode%2)
            for draw in range(self.draws if stochastic else 1):
                rng_seed = action_seed(self.master,seed,draw)
                rows,event = self.sampler.collect((version,self.weights[version],seed,rng_seed,float("inf"),stochastic))
                if (event["partial"] or event["censored"] or event["stochastic"]!=stochastic
                        or event["decisions"]!=len(rows) or rows and rows[-1][4]!=0):
                    raise ValueError(f"Incomplete paired physical rollout on {seed}")
                now = self.sampler.condition
                if condition is None:
                    condition = now
                else:
                    if condition["sha256"]!=now["sha256"] or condition["actuator_seed"]!=now["actuator_seed"]:
                        raise ValueError(f"Actuator noise or physical randomization differs on {seed}")
                    for key in ("cubes","joints"):
                        np.testing.assert_allclose(condition[key],now[key],atol=1e-6,rtol=0)
                event.update(mode=name,draw=draw,strength=STRENGTHS[seed%3],condition_sha256=now["sha256"],
                             actuator_seed=now["actuator_seed"])
                episodes.append(event)
                sample = self.actions(rows,seed,mode,draw,rng_seed)
                if sample is not None:
                    arrays.append(sample)
        return episodes,arrays,condition


def initialize(*options):
    global _probe
    _probe = Probe(*options)
    Finalize(_probe,_probe.sampler.env.close,exitpriority=10)


def scene(seed):
    return _probe.run(seed)


def frozen(root,bc,checkpoint,run):
    first,meta = policy.load_actor(bc,device="cpu")
    learned,other = policy.load_actor(checkpoint,task=meta["task"],device="cpu",vision_sha256=meta["vision_sha256"])
    if (meta["stage"]!="metric_physical_bc" or other["stage"]!="sac" or
            any(meta[k]!=other[k] for k in ("format","schema","planner_sha256","camera_stride")) or
            digest(root/f"configs/policies/{meta['task']}.json")!=meta["planner_sha256"]):
        raise ValueError("Probe requires the original BC and a matching trained metric SAC actor")
    cfg_path = run/"config.json"
    cfg = json.loads(cfg_path.read_bytes())
    bc_sha,checkpoint_sha = digest(bc),digest(checkpoint)
    updates = [r["lifetime"]["optimizer_updates"] for r in _snapshots(run).values()
               if r["artifact_sha256"]==checkpoint_sha and r["weights_sha256"]==actor_hash(learned)]
    if (cfg["task"]!=meta["task"] or cfg["resume_contract"]["source_bc_sha256"]!=bc_sha or not updates or max(updates)<=0):
        raise ValueError("SAC run did not publish these trained weights from this BC")
    records = [dict(path=str(bc),sha256=bc_sha,weights_sha256=actor_hash(first),updates=0),
               dict(path=str(checkpoint),sha256=checkpoint_sha,weights_sha256=actor_hash(learned),updates=max(updates))]
    return meta,records,[(cfg["seed_start"],cfg["seed_span"])]


def exposure(path):
    p = json.loads(path.read_bytes())
    fields = ("development","independent_strong","independent_course","previously_exposed_layouts","seeds",
              "training_seeds","validation_seeds")
    seen = {int(s) for field in fields for s in p.get(field,[])}
    domains = [tuple(v) for v in p.get("training_seed_domains",[])]
    if "seed_start" in p and "seed_span" in p:
        domains.append((p["seed_start"],p["seed_span"]))
    return seen,domains


def axis_summary(a):
    return dict(mean=a.mean(0).tolist(),p10=np.quantile(a,.1,axis=0).tolist(),median=np.median(a,axis=0).tolist(),
                p90=np.quantile(a,.9,axis=0).tolist())


def stage_actions(data):
    report = {name:{} for name in MODES}
    if not data:
        return report
    for i,mode in enumerate(MODES):
        policy_name = "bc" if i<2 else "sac"
        for arm,stage in sorted(set(zip(data["arm"],data["phase"],strict=True))):
            use = (data["mode"]==i)&(data["arm"]==arm)&(data["phase"]==stage)
            if not np.any(use):
                continue
            issued = data["issued"][use]
            bc,rl = data["bc_raw_mean"][use],data["sac_raw_mean"][use]
            bstd,rstd = data["bc_log_std"][use],data["sac_log_std"][use]
            kl = (rstd-bstd+.5*(np.exp(2*bstd)+(bc-rl)**2)*np.exp(-2*rstd)-.5).sum(1)
            report[mode][f"{ARM_NAMES[arm]}:{stage}"] = dict(decisions=int(use.sum()),
                distinct_layouts=len(np.unique(data["layout"][use])),issued_normalized=axis_summary(issued),
                deterministic_mean_normalized=axis_summary(np.tanh(data[policy_name+"_raw_mean"][use])),
                pre_tanh_log_std=axis_summary(data[policy_name+"_log_std"][use]),
                mean_abs_sac_minus_bc_on_same_window=np.abs(np.tanh(rl)-np.tanh(bc)).mean(0).tolist(),
                mean_sac_minus_bc_pre_tanh_log_std_on_same_window=(rstd-bstd).mean(0).tolist(),
                same_window_kl_bc_to_sac=dict(mean=float(kl.mean()),p90=float(np.quantile(kl,.9))))
    return report


def contrast(rows,first,second):
    by_layout = {}
    for row in rows:
        if row["mode"] in (first,second):
            by_layout.setdefault(row["seed"],{}).setdefault(row["mode"],[]).append(float(row["success"]))
    delta = np.array([np.mean(m[second])-np.mean(m[first]) for m in by_layout.values()])
    rng = np.random.default_rng(419)
    ci = np.quantile([rng.choice(delta,len(delta)).mean() for _ in range(2000)],[.025,.975])
    return dict(first=first,second=second,paired_layouts=len(delta),delta_rate=float(delta.mean()),
                layout_bootstrap_95=ci.tolist(),gained_layouts=int((delta>0).sum()),lost_layouts=int((delta<0).sum()))


def run(args):
    root,bc,checkpoint,out = args.root.resolve(),args.bc.resolve(),args.checkpoint.resolve(),args.output.resolve()
    run_dir = args.run.resolve() if args.run else checkpoint.parent
    if min(args.first,args.seed)<0 or min(args.workers,args.draws,args.count)<1 or not np.isfinite(args.action_noise) or args.action_noise<0:
        raise ValueError("Invalid probe layout, action-noise or sampling arguments")
    torch.set_num_threads(1)
    meta,records,domains = frozen(root,bc,checkpoint,run_dir)
    task = meta["task"]
    if args.task and args.task!=task:
        raise ValueError("Requested task and BC actor differ")
    seeds = list(range(args.first,args.first+args.count))
    seen = set()
    exclusion_hashes = {}
    for path in args.exclude_protocol:
        previously,old_domains = exposure(path)
        seen.update(previously)
        domains.extend(old_domains)
        exclusion_hashes[str(path)] = digest(path)
    if seen & set(seeds):
        raise ValueError("Probe layouts were previously opened or fitted")
    bc_protocol = args.bc_protocol.resolve() if args.bc_protocol else bc.parent/"protocol.json"
    check_excluded(root,task,meta,bc_protocol,domains,seeds)
    fit_path = bc.parent/"fit.json"
    if fit_path.is_file():
        fit = json.loads(fit_path.read_bytes())
        if fit["actor_sha256"]!=records[0]["sha256"] or fit["protocol_sha256"]!=digest(bc_protocol):
            raise ValueError("BC actor or its layout receipt differs from its fit")
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/"protocol.json",dict(task=task,development=seeds,training_seed_domains=domains,
        previously_exposed_layouts=sorted(seen),extra_exclusions=exclusion_hashes,checkpoints=records,
        bc_protocol_sha256=digest(bc_protocol),run_config_sha256=digest(run_dir/"config.json"),
        action_noise_std_rad=args.action_noise,stochastic_draws=args.draws,master_action_seed=args.seed,
        action_order="common Gaussian draw sequence per actual actor decision; identical actuator process per physics tick",
        condition="randomization SHA and measured starting cube/joint poses compared for all four cells and draws",
        mode_index=list(MODES),arm_index=list(ARM_NAMES),joint_order=list(JOINT_NAMES),limits_rad=policy.LOCAL_LIMITS.tolist(),
        observations="each state's frozen BC and SAC pre-tanh mean and log standard deviation; issued action is normalized before actuator noise"))
    options = (root,meta,records,args.device,args.action_noise,args.draws,args.seed)
    all_rows,pieces = [],[]
    with (out/"episodes.jsonl").open("x",encoding="utf-8") as log, (out/"resets.jsonl").open("x",encoding="utf-8") as resets:
        def consume(results):
            for index,(rows,arrays,condition) in enumerate(results):
                if any(row["seed"]!=seeds[index] for row in rows) or len(rows)!=2*(1+args.draws):
                    raise ValueError("Incomplete action-mode layout pair")
                print(json.dumps(dict(layout=seeds[index],**condition)),file=resets,flush=True)
                for row in rows:
                    print(json.dumps(row,allow_nan=False),file=log)
                log.flush()
                all_rows.extend(rows)
                pieces.extend(arrays)
                print(json.dumps(dict(completed_layouts=index+1,planned=len(seeds))),flush=True)
        if args.workers==1:
            probe = Probe(*options)
            try:
                consume(map(probe.run,seeds))
            finally:
                probe.sampler.env.close()
        else:
            with ProcessPoolExecutor(args.workers,mp_context=get_context("spawn"),initializer=initialize,initargs=options) as pool:
                consume(pool.map(scene,seeds))
    data = {key:np.concatenate([piece[key] for piece in pieces]) for key in pieces[0]} if pieces else {}
    atomic_npz(out/"decisions.npz",data)
    physical = {}
    def totals(rows):
        result = episode_counts(rows,task)
        result["episodes"] = result.pop("layouts")
        result["distinct_layouts"] = len({r["seed"] for r in rows})
        for arm,metrics in result["arms"].items():
            metrics["at_least_one_pad_held_at_lift_handoff"] = sum(
                bool(r["handoff_held"].get(arm,False)) for r in rows)
            if task!="lift":
                events = [r["stage_events"].get(arm,{}) for r in rows]
                metrics["two_fingers_at_end_of_lower"] = sum(e.get("lower",{}).get("fingers")==2 for e in events)
                metrics["no_finger_contact_at_end_of_release"] = sum(e.get("release",{}).get("fingers")==0 for e in events)
        return result
    for mode in MODES:
        rows = [r for r in all_rows if r["mode"]==mode]
        physical[mode] = dict(all=totals(rows),by_strength={str(s):totals([r for r in rows if r["strength"]==s]) for s in STRENGTHS})
    pairs = [(0,1),(2,3),(0,2),(1,3)]
    write_json(out/"summary.json",dict(task=task,physical=physical,by_arm_phase=stage_actions(data),
        paired_success=[contrast(all_rows,MODES[a],MODES[b]) for a,b in pairs],
        episodes_sha256=digest(out/"episodes.jsonl"),resets_sha256=digest(out/"resets.jsonl"),
        decisions_sha256=digest(out/"decisions.npz")))
    return out/"summary.json"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=PROJECT_ROOT)
    p.add_argument("--task",choices=("lift","stack","sort"))
    p.add_argument("--bc",type=Path,required=True)
    p.add_argument("--checkpoint","--sac",type=Path,required=True)
    p.add_argument("--run",type=Path,help="Original publishing SAC run if the checkpoint was copied elsewhere")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--first",type=int,required=True)
    p.add_argument("--count",type=int,default=30)
    p.add_argument("--draws",type=int,default=2)
    p.add_argument("--seed",type=int,default=419)
    p.add_argument("--action-noise",type=float,default=.003)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--bc-protocol",type=Path)
    p.add_argument("--exclude-protocol",type=Path,action="append",default=[])
    print(run(p.parse_args(argv)),flush=True)


if __name__=="__main__":
    main()
