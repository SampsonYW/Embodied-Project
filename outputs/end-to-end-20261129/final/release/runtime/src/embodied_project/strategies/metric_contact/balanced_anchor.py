"""Reweight a physical BC demonstration cache for the existing uniform-sampling metric SAC anchor."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from embodied_project.conventions import ARM_INDEX, ARM_NAMES
from embodied_project.policy.artifacts import digest
from embodied_project.tasks import TASKS
from embodied_project.workspace import PROJECT_ROOT, write_json
from . import imitation, policy, teacher


def multiplicities(group,seed):
    """All arm/phase strata have exactly equal mass; no distinct recorded tick is dropped."""
    arms,phases,seeds = group["arm"],group["phase"],group["seed"]
    cells = np.stack([arms,phases,seeds],axis=1)
    unique, inverse, ticks = np.unique(cells,axis=0,return_inverse=True,return_counts=True)
    inverse = np.asarray(inverse).reshape(-1)
    if not len(unique):
        raise ValueError("Empty physical imitation training cache")
    combinations = np.unique(unique[:,:2],axis=0)
    by_group = [np.flatnonzero((unique[:,0]==arm)&(unique[:,1]==phase)) for arm,phase in combinations]
    # A cell quota must fit its longest layout at least once. This is the smallest common
    # group size under equal per-layout exposure (up to a single integer copy).
    group_size = max(len(ids)*int(ticks[ids].max()) for ids in by_group)
    repeats = np.zeros(len(arms),dtype=np.int64)
    rng = np.random.default_rng(seed)
    source_ids = np.argsort(inverse,kind="stable")
    buckets = np.split(source_ids,np.cumsum(ticks)[:-1])
    for ids in by_group:
        minimum,extra = divmod(group_size,len(ids))
        for j,cell in enumerate(rng.permutation(ids)):
            members = buckets[cell]
            base,remainder = divmod(minimum+int(j<extra),len(members))
            repeats[members] = base
            if remainder:
                repeats[rng.choice(members,size=remainder,replace=False)] += 1
    if repeats.min()<1 or repeats.sum()!=group_size*len(combinations):
        raise ValueError("Balanced integer sampling mass dropped a physical row or changed total cell mass")
    return repeats


def distribution(group,repeats):
    rows = {}
    n,expanded = len(repeats),int(repeats.sum())
    for arm,phase in np.unique(np.stack([group["arm"],group["phase"]],axis=1),axis=0):
        ids = np.flatnonzero((group["arm"]==arm)&(group["phase"]==phase))
        counts = Counter()
        for layout,copies in zip(group["seed"][ids],repeats[ids],strict=True):
            counts[int(layout)] += int(copies)
        rec = list(counts.values())
        by_strength = {}
        for level,name in enumerate(("0.0","0.55","1.0")):
            take = ids[group["seed"][ids]%3==level]
            by_strength[name] = dict(unique_ticks=len(take),anchor_rows=int(repeats[take].sum()),
                                     distinct_layouts=len(np.unique(group["seed"][take])))
        rows[f"{ARM_NAMES[arm]}:{phase}"] = dict(unique_ticks=len(ids),anchor_rows=int(repeats[ids].sum()),
            before_fraction=len(ids)/n,after_fraction=float(repeats[ids].sum()/expanded),distinct_layouts=len(counts),
            min_rows_per_layout=min(rec),max_rows_per_layout=max(rec),by_strength=by_strength)
    return rows


def run(args):
    root,bc,src,out = args.root.resolve(),args.bc.resolve(),args.source.resolve(),args.output.resolve()
    if args.seed<0 or out.exists():
        raise ValueError("Choose a fresh output directory and a nonnegative seed")
    _,meta = policy.load_actor(bc,device="cpu")
    if meta["stage"]!="metric_physical_bc":
        raise ValueError("This anchor transformation requires a metric physical BC actor")
    task = meta["task"]
    if args.task and args.task!=task:
        raise ValueError("The selected task and source BC checkpoint differ")
    fit_path = args.fit.resolve() if args.fit else bc.parent/"fit.json"
    fit = json.loads(fit_path.read_bytes())
    source_sha,bc_sha = digest(src),digest(bc)
    if fit["actor_sha256"]!=bc_sha or fit["cache_sha256"]!=source_sha:
        raise ValueError("Source demonstration or BC checkpoint differs from the recorded physical fit")
    receipt_path = args.protocol.resolve() if args.protocol else bc.parent/"protocol.json"
    if fit["protocol_sha256"]!=digest(receipt_path):
        raise ValueError("The BC layout receipt differs from its fit")
    receipt = json.loads(receipt_path.read_bytes())
    expected = {k:meta[k] for k in ("task","vision_sha256","planner_sha256","camera_stride")}
    expected.update(action_contract=policy.FORMAT,action_limits_rad=policy.LOCAL_LIMITS.tolist())
    if any(receipt.get(k)!=v for k,v in expected.items()) or digest(root/f"configs/policies/{task}.json")!=meta["planner_sha256"]:
        raise ValueError("Source BC protocol or coarse planner differs")
    groups,metadata = imitation.read_arrays(src,expected,physical=True)
    if ("paired_method" in metadata or "anchor_reweighting" in metadata or "rescue_share" in metadata):
        raise ValueError("Use the original ordinary physical BC cache. A paired-rescue cache already has its own branch weights")
    if (set(receipt["training_seeds"])&set(receipt["validation_seeds"]) or
            any(metadata[k]!=receipt[k] for k in ("training_seeds","validation_seeds"))):
        raise ValueError("Source supervision and attempted physical train/validation splits differ")
    for split,key in (("train","training_seeds"),("validation","validation_seeds")):
        if not set(groups[split]["seed"]).issubset(receipt[key]):
            raise ValueError(f"A {split} physical tick is outside this BC split")
    g = groups["train"]
    found = set(zip(g["arm"].tolist(),g["phase"].tolist(),strict=True))
    required = {(ARM_INDEX[a],p) for a in TASKS[task].arms for p in teacher.PHASES[task]}
    if found!=required:
        raise ValueError(f"Original training coverage differs from {task}'s expected arm/phase groups")
    wants = imitation.balanced_weights(g)
    repeats = multiplicities(g,args.seed)
    physical_size = len(repeats)
    index = np.repeat(np.arange(physical_size),repeats)
    # The existing SAC learner draws integer indices uniformly. Each realized cell mass
    # and each original row identity are recorded even if the NPZ is moved.
    after = repeats/repeats.sum()
    report = dict(format="metric_sac_phase_balanced_anchor_v1",task=task,algorithm="equal arm/phase; equal layout within group; equal ticks within layout",
        source_sha256=source_sha,source_bc_sha256=bc_sha,source_fit_sha256=digest(fit_path),
        source_protocol_sha256=digest(receipt_path),seed=args.seed,before_train_ticks=physical_size,
        after_train_rows=len(index),unique_physical_train_ticks=int(np.count_nonzero(repeats)),
        physical_validation_ticks=len(groups["validation"]["seed"]),arm_phase=distribution(g,repeats),
        ideal_sampling_function="metric_contact.imitation.balanced_weights",
        max_per_tick_abs_mass_error_from_bc_fit=float(np.max(np.abs(after-wants))),
        total_variation_from_bc_fit=float(.5*np.abs(after-wants).sum()),
        source_min_copies=int(repeats.min()),source_max_copies=int(repeats.max()),
        event_sampling="only rows accepted by the original physical BC fit; repeated rows are not new experience")
    out.mkdir(parents=True,exist_ok=False)
    dest = out/"metric_features.npz"
    with np.load(src,allow_pickle=False) as data:
        arrays = {}
        for key in data.files:
            values = data[key]
            if key in ("windows","actions") or key.startswith("train_"):
                if values.ndim==0 or len(values)!=physical_size:
                    raise ValueError(f"Unrecognized original per-tick training field: {key}")
                values = values[index]
            arrays[key] = values
        arrays.update(metadata=json.dumps(dict(metadata,anchor_reweighting=report)),
                      train_source_row=index,train_source_multiplicity=repeats[index])
        imitation.atomic_npz(dest,arrays)
    result = dict(report,source_path=str(src),bc_path=str(bc),anchor_sha256=digest(dest),
        validation_source="unmodified complete original validation arrays; never supplied to the SAC loss",
        resume="resume each arm with its own exact cache digest; the original positive-weight cache cannot be exchanged mid-run")
    write_json(out/"exposure.json",result)
    return dest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=PROJECT_ROOT)
    p.add_argument("--bc",type=Path,required=True)
    p.add_argument("--source","--data",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--task",choices=tuple(teacher.PHASES))
    p.add_argument("--seed",type=int,default=419)
    p.add_argument("--fit",type=Path,help="Relocated original BC fit.json")
    p.add_argument("--protocol",type=Path,help="Relocated original BC protocol.json")
    print(run(p.parse_args(argv)),flush=True)


if __name__=="__main__":
    main()
