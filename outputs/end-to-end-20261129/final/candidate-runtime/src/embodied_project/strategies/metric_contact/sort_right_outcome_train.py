"""Optimize the right Sort arm on terminal course success with the original left BC fixed."""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control import observation_conditions, outcome
from embodied_project.strategies.control.outcome_state import COUNTERS
from embodied_project.strategies.neural_contact.sac import actor_hash
from embodied_project.workspace import PROJECT_ROOT, write_json
from . import evaluate, outcome_gradient as gradient, outcome_train as six_axis, policy, sort_right_policy, sort_right_rollouts


MIX, GROUP_SIZE = (2, 0, 4), 4
STAGE = sort_right_policy.ROUTED_STAGE


def physical(rows):
    result = evaluate.episode_counts([dict(r, decisions=r["controller_decisions"]) for r in rows], "sort")
    result.update(right_decisions=sum(r["right_decisions"] for r in rows),
                  frozen_left_decisions=sum(r["frozen_left_decisions"] for r in rows),
                  no_right_decisions=sum(r["right_decisions"] == 0 for r in rows))
    return result


def train(args):
    if (min(args.workers, args.batches, args.checkpoint_every) < 1 or args.seed < 0
            or not all(np.isfinite(v) and v > 0 for v in (args.lr, args.max_kl))):
        raise ValueError("Invalid Sort right-arm training schedule")
    root = args.root.resolve()
    bc, out = (root/args.bc).resolve(), (root/args.output).resolve()
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    precision = gradient.configure_precision()
    torch.manual_seed(args.seed)
    layout_rng, stream_rng = np.random.SeedSequence(args.seed).spawn(2)
    count = args.batches * sum(MIX)
    layouts = outcome.layout_schedule(args.seed_start, args.seed_span, count, np.random.default_rng(layout_rng),
                                      batch_size=sum(MIX), strength_mix=MIX)
    streams = np.random.default_rng(stream_rng).choice(2**31, count * GROUP_SIZE, replace=False).reshape(count, GROUP_SIZE)
    right, meta = policy.load_actor(bc, task="sort", device=args.device)
    sources, receipts = six_axis.verified_sources(root, bc, meta, args.seed_start, args.seed_span, layouts, args.exclude_protocol)
    meta.update(sources)
    left = deepcopy(right).requires_grad_(False).eval()
    actor = sort_right_policy.SortRightActor(right, left)
    bc_hash, original = digest(bc), actor_hash(left)
    config = dict(sources, algorithm=STAGE, stage=STAGE, action_contract=policy.FORMAT,
        source_bc=str(bc), source_bc_sha256=bc_hash, initial_right_weights_sha256=original, frozen_left_weights_sha256=original,
        bc_protocol_sha256=digest(bc.parent/"protocol.json"), excluded_receipts=receipts, arm_routing=sort_right_policy.ROUTING,
        training_seed_domains=[[args.seed_start, args.seed_span]], seed_start=args.seed_start, seed_span=args.seed_span,
        training_seeds=layouts, seed=args.seed, batches=args.batches, layouts_per_batch=sum(MIX), group_size=GROUP_SIZE,
        strength_mix=MIX, strength_levels=[0., .55, 1.], physical_distribution="native_course_camera_only",
        action_noise_std_rad=0., observation_only=True, timestep_discount=1., workers=args.workers,
        device=args.device, collector_device=args.collector_device, lr=args.lr, max_kl=args.max_kl, precision=precision,
        checkpoint_every=args.checkpoint_every, optimizer="one synchronous Adam proposal per batch", grad_norm_clip=1.,
        reward="official whole-course Sort success 0/1: both cubes in target, stable and released",
        objective="sum scores of sampled right decisions per episode, mean over every complete episode",
        baseline="same-layout leave-one-out among independent right action streams with the left source BC fixed",
        behavior_logp_atol=.002, behavior_logp_rtol=.0001,
        source_files_sha256={Path(p).name:digest(p) for p in (__file__, sort_right_rollouts.__file__,
                            sort_right_policy.__file__, gradient.__file__, six_axis.__file__, policy.__file__,
                            observation_conditions.__file__)})
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/"config.json", config)
    right.train().requires_grad_(True)
    optimizer = torch.optim.Adam(right.parameters(), lr=args.lr)
    started, recent, snapshots = monotonic(), deque(maxlen=96), {}
    total = dict.fromkeys(COUNTERS, 0)
    total["frozen_left_decisions"] = 0

    def snapshot(name):
        path = policy.save_actor(out/f"actor-{name}.pt", actor, stage=STAGE, parent_sha256=bc_hash, **sources)
        snapshots[name] = dict(file=path.name, stage=STAGE, artifact_sha256=digest(path), weights_sha256=actor_hash(actor),
                               left_weights_sha256=original, right_weights_sha256=actor_hash(right),
                               lifetime=dict(total), optimizer_updates=total["optimizer_updates"], elapsed=monotonic()-started)
        return snapshots[name]

    snapshot("initial")
    write_json(out/"published.json", dict(checkpoints=snapshots))
    with (ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=sort_right_rollouts.initialize,
                              initargs=(root, meta, args.collector_device, bc, bc_hash)) as pool,
          (out/"episodes.jsonl").open("x", encoding="utf-8") as episodes,
          (out/"metrics.jsonl").open("x", encoding="utf-8") as metrics):
        for index in range(args.batches):
            batch, start = index + 1, index * sum(MIX)
            old, version = actor_hash(right), total["optimizer_updates"]
            behavior = actor_hash(actor)
            weights = {k:v.detach().cpu().numpy() for k,v in right.state_dict().items()}
            jobs = [(version, weights, layouts[i], streams[i].tolist()) for i in range(start, start + sum(MIX))]
            groups = [six_axis.verify_group(samples, job) for samples, job in zip(
                      pool.map(sort_right_rollouts.group, jobs), jobs, strict=True)]
            for group in groups:
                advantages = gradient.leave_one_out([s["row"]["success"] for s in group]).tolist()
                for i, (s, advantage) in enumerate(zip(group, advantages, strict=True)):
                    row = dict(s["row"], batch=batch, rollout_in_group=i, terminal_reward=int(s["row"]["success"]),
                               leave_one_out_advantage=advantage, behavior_weights_sha256=behavior,
                               behavior_right_weights_sha256=old, frozen_left_weights_sha256=original)
                    print(json.dumps(row, allow_nan=False), file=episodes)
            episodes.flush()
            result = six_axis.update(right, optimizer, groups, args.max_kl)
            new = actor_hash(right)
            if result["updated"] != (new != old) or actor_hash(left) != original:
                raise ValueError("Right-arm update or frozen left policy differs from its receipt")
            rows = [s["row"] for g in groups for s in g]
            stats = physical(rows)
            recent.extend(r["success"] for r in rows)
            total["environment_steps"] += sum(r["steps"] for r in rows)
            total["episodes"] += len(rows)
            total["successes"] += stats["successes"]
            total["actor_decisions"] += stats["right_decisions"]
            total["frozen_left_decisions"] += stats["frozen_left_decisions"]
            total["optimizer_updates"] += int(result["updated"])
            report = dict(total, **result, batch=batch, lifetime=dict(total), batch_episodes=len(rows),
                          batch_successes=stats["successes"], decisions=stats["right_decisions"],
                          layouts_by_strength=np.bincount([j[2]%3 for j in jobs], minlength=3).tolist(),
                          recent_collection_success=float(np.mean(recent)), physical=stats,
                          by_camera_condition={k:physical([r for r in rows if r["camera_condition"]==k])
                                               for k in ("normal","strong")}, elapsed=monotonic()-started,
                          behavior_weights_sha256=behavior, weights_sha256=actor_hash(actor), right_weights_sha256=new,
                          left_weights_sha256=original)
            names = []
            if batch == (args.batches+1)//2:
                names.append("middle")
            if batch % args.checkpoint_every == 0 and batch != args.batches:
                names.append(f"batch-{batch:04d}")
            if batch == args.batches:
                names.append("final")
            if names:
                published = {name:snapshot(name) for name in names}
                name = "final" if "final" in names else names[0]
                report.update(checkpoint=name, checkpoint_artifact=published[name], published=published)
                write_json(out/"published.json", dict(checkpoints=snapshots))
            print(json.dumps(report, allow_nan=False), file=metrics, flush=True)
            print(json.dumps(dict(batch=batch, wins=stats["successes"], mixed_groups=result["mixed_groups"],
                                  right_decisions=stats["right_decisions"], left_decisions=stats["frozen_left_decisions"],
                                  optimizer_updates=total["optimizer_updates"])), flush=True)
    write_json(out/"summary.json", dict(total, lifetime=total, checkpoints=snapshots,
               parameters_changed=actor_hash(right)!=original, left_weights_sha256=original,
               right_weights_sha256=actor_hash(right), execution_weights_sha256=actor_hash(actor),
               config_sha256=digest(out/"config.json"), metrics_sha256=digest(out/"metrics.jsonl"),
               episodes_sha256=digest(out/"episodes.jsonl")))
    return out/"summary.json"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=PROJECT_ROOT)
    p.add_argument("--bc", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed-start", type=int, default=735300000)
    p.add_argument("--seed-span", type=int, default=300000)
    p.add_argument("--seed", type=int, default=7361)
    p.add_argument("--batches", type=int, default=12)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--max-kl", type=float, default=.01)
    p.add_argument("--checkpoint-every", type=int, default=1)
    p.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    p.add_argument("--collector-device", choices=("cpu","cuda"), default="cpu")
    p.add_argument("--exclude-protocol", type=Path, action="append", default=[])
    print(train(p.parse_args(argv)), flush=True)


if __name__ == "__main__":
    main()
