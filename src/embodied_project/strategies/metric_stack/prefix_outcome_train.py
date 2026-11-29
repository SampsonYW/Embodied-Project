"""Train the six-axis Stack grasp prefix on whole-course success with frozen four-axis placement."""

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control import outcome, observation_conditions
from embodied_project.strategies.control.outcome_state import COUNTERS
from embodied_project.strategies.metric_contact import feedback, outcome_gradient as gradient
from embodied_project.strategies.metric_contact import outcome_train as six_axis
from embodied_project.strategies.metric_contact import policy as coarse
from embodied_project.strategies.neural_contact.sac import actor_hash
from embodied_project.workspace import PROJECT_ROOT, write_json
from . import policy, prefix_outcome_rollouts as rollouts, sac


STAGE = "stack_prefix_outcome_rloo"
PREFIX_STAGE = "stack_contact_prefix_outcome_rloo"
MIX = (2, 0, 4)
GROUP_SIZE = 4


def publish(root, out, name, prefix, frozen, *, coarse_sources, fine_sources, source_bc, source_prefix, lifetime, elapsed):
    prefix_file = coarse.save_actor(out / f"prefix-{name}.pt", prefix, stage=PREFIX_STAGE,
                                    parent_sha256=source_prefix, **coarse_sources)
    prefix_sha = digest(prefix_file)
    bound = dict(fine_sources, prefix=policy.source_reference(root, prefix_file), prefix_sha256=prefix_sha)
    full_file = policy.save_actor(out / f"actor-{name}.pt", frozen, stage=STAGE, parent_sha256=source_bc, **bound)
    prefix_weights, fine_weights = actor_hash(prefix), actor_hash(frozen)
    composite = sha256(bytes.fromhex(prefix_weights) + bytes.fromhex(fine_weights)).hexdigest()
    # weights_sha256 has the release evaluator's exact meaning: weights stored in the outer file.
    return dict(file=full_file.name, artifact_sha256=digest(full_file), weights_sha256=fine_weights, stage=STAGE,
                prefix_file=prefix_file.name, prefix_artifact_sha256=prefix_sha, prefix_weights_sha256=prefix_weights,
                precision_weights_sha256=fine_weights, composite_weights_sha256=composite,
                elapsed=elapsed, lifetime=dict(lifetime), optimizer_updates=lifetime["optimizer_updates"])


def physical_counts(rows):
    phases = Counter()
    for r in rows:
        phases.update(r["prefix_decisions_by_phase"])
    return dict(layouts=len({r["seed"] for r in rows}), episodes=len(rows), successes=sum(r["success"] for r in rows),
                prefix_decisions=sum(r["decisions"] for r in rows), prefix_decisions_by_phase=dict(phases),
                lift_verified=sum(bool((r["lift_handoff"] or {}).get("two_finger_held")) for r in rows),
                entered_placement=sum(r["placement_handoff"] is not None for r in rows),
                loaded_at_placement=sum(bool((r["placement_handoff"] or {}).get("verified_loaded")) for r in rows),
                no_placement_with_prefix_decisions=sum(r["decisions"] > 0 and r["precision_decisions"] == 0 for r in rows),
                precision_decisions=sum(r["precision_decisions"] for r in rows),
                final_supported=sum(bool(r["final_supported"]) for r in rows),
                mean_final_xy_m=float(np.mean([r["final_xy_m"] for r in rows])))


def train(args):
    if (args.workers < 1 or args.batches < 1 or args.checkpoint_every < 1 or args.seed < 0
            or not all(np.isfinite(v) and v > 0 for v in (args.lr, args.max_kl))):
        raise ValueError("Use positive batch, worker and checkpoint counts, learning rate and KL budget")
    root = args.root.resolve()
    bc, out = (root / args.bc).resolve(), (root / args.output).resolve()
    if out.exists() or not out.is_relative_to(root):
        raise ValueError("Publish into a new directory under the deployable project root")
    torch.set_num_threads(1)
    precision = gradient.configure_precision()
    torch.manual_seed(args.seed)
    group_rng, actor_rng = np.random.SeedSequence(args.seed).spawn(2)
    count = args.batches * sum(MIX)
    layouts = outcome.layout_schedule(args.seed_start, args.seed_span, count, np.random.default_rng(group_rng),
                                      batch_size=sum(MIX), strength_mix=MIX)
    streams = np.random.default_rng(actor_rng).choice(2**31, count * GROUP_SIZE, replace=False).reshape(count, GROUP_SIZE)
    frozen, meta = policy.load_actor(bc, task="stack")
    if meta["stage"] != "metric_stack_physical_bc":
        raise ValueError("Prefix outcome training requires the unchanged supervised four-axis Stack actor")
    frozen.requires_grad_(False).eval()
    deps = sac.dependencies(root, meta)
    prefix_file = deps["prefix"]
    actor, prefix_meta = coarse.load_actor(prefix_file, task="stack", device=args.device, vision_sha256=meta["vision_sha256"])
    extra = [(root / p).resolve() for p in args.exclude_protocol]
    excluded, domains, receipts = sac.excluded_layouts(root, bc, meta, extra)
    lo, hi = args.seed_start, args.seed_start + args.seed_span
    if any(lo <= s < hi for s in excluded) or any(first < hi and lo < first + span for first, span in domains):
        raise ValueError("Stack prefix training domain overlaps a fitted, opened or excluded layout")
    coarse_sources, coarse_receipts = six_axis.verified_sources(root, prefix_file, prefix_meta, lo, args.seed_span, layouts, extra)
    fine_sources = {k:meta[k] for k in sac.SOURCE_KEYS}
    for key, path in deps.items():
        if path is not None:
            fine_sources[key] = policy.source_reference(root, path)
    fine_sources.update(feedback.control_fields("stack", meta, precision=True))
    bc_sha, prefix_sha = digest(bc), digest(prefix_file)
    initial, fixed = actor_hash(actor), actor_hash(frozen)
    config = dict(algorithm=STAGE, stage=STAGE, task="stack", action_contract=coarse.FORMAT,
        deployed_action_contract=policy.FORMAT, prefix_stage=PREFIX_STAGE, source_bc=policy.source_reference(root, bc),
        source_bc_sha256=bc_sha, source_prefix_sha256=prefix_sha, initial_prefix_weights_sha256=initial,
        frozen_precision_weights_sha256=fixed, bc_protocol_sha256=digest(bc.parent / "protocol.json"),
        frozen_sources=fine_sources, coarse_sources=coarse_sources, excluded_receipts={**receipts, **coarse_receipts},
        seed=args.seed, seed_start=lo, seed_span=args.seed_span, training_seeds=layouts,
        training_seed_domains=sorted(domains | {(lo, args.seed_span)}), previously_exposed_layouts=sorted(excluded),
        strength_mix=MIX, strength_levels=[0., .55, 1.], physical_distribution="native_course_camera_only",
        observation_only=True, action_noise_std_rad=0., group_size=GROUP_SIZE, layouts_per_batch=sum(MIX),
        batches=args.batches, workers=args.workers, device=args.device, collector_device=args.collector_device,
        checkpoint_every=args.checkpoint_every, lr=args.lr, max_kl=args.max_kl, precision=precision,
        reward="official whole-episode Stack success 0/1", timestep_discount=1.,
        objective="sum six-axis prefix decision scores per episode, average over all complete episodes",
        baseline="leave-one-out among four independent action streams per native layout and camera condition",
        optimizer="one synchronous Adam proposal per batch", grad_norm_clip=1.,
        behavior_logp_atol=.002, behavior_logp_rtol=.0001,
        source_files_sha256={policy.source_reference(root, p):digest(p) for p in
                             (__file__, rollouts.__file__, gradient.__file__, six_axis.__file__,
                              observation_conditions.__file__, policy.__file__, coarse.__file__)})
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config.json", config)
    actor.train().requires_grad_(True)
    optimizer = torch.optim.Adam(actor.parameters(), lr=args.lr)
    started, recent, snapshots = monotonic(), deque(maxlen=96), {}
    total = dict.fromkeys(COUNTERS, 0)

    def snapshot(name):
        snapshots[name] = publish(root, out, name, actor, frozen, coarse_sources=coarse_sources, fine_sources=fine_sources,
                                  source_bc=bc_sha, source_prefix=prefix_sha, lifetime=total, elapsed=monotonic()-started)
        return snapshots[name]

    snapshot("initial")
    write_json(out / "published.json", dict(checkpoints=snapshots))
    with (ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=rollouts.initialize,
                              initargs=(root, bc, bc_sha, args.collector_device)) as pool,
          (out / "episodes.jsonl").open("x", encoding="utf-8") as episodes,
          (out / "metrics.jsonl").open("x", encoding="utf-8") as metrics):
        for index in range(args.batches):
            batch, start = index + 1, index * sum(MIX)
            version, old = total["optimizer_updates"], actor_hash(actor)
            weights = {k:v.detach().cpu().numpy() for k, v in actor.state_dict().items()}
            jobs = [(version, weights, layouts[i], streams[i].tolist()) for i in range(start, start + sum(MIX))]
            groups = [six_axis.verify_group(samples, job) for samples, job in
                      zip(pool.map(rollouts.group, jobs), jobs, strict=True)]
            for group in groups:
                advantages = gradient.leave_one_out([s["row"]["success"] for s in group]).tolist()
                for i, (s, advantage) in enumerate(zip(group, advantages, strict=True)):
                    row = dict(s["row"], batch=batch, rollout_in_group=i, terminal_reward=int(s["row"]["success"]),
                               leave_one_out_advantage=advantage, behavior_prefix_weights_sha256=old,
                               frozen_precision_weights_sha256=fixed)
                    print(json.dumps(row, allow_nan=False), file=episodes)
            episodes.flush()
            update = six_axis.update(actor, optimizer, groups, args.max_kl)
            new = actor_hash(actor)
            if (new != old) != update["updated"] or actor_hash(frozen) != fixed:
                raise ValueError("The Stack prefix optimizer or frozen placement weights disagree with their receipt")
            rows = [s["row"] for g in groups for s in g]
            stats = physical_counts(rows)
            recent.extend(r["success"] for r in rows)
            total["environment_steps"] += sum(r["steps"] for r in rows)
            total["episodes"] += len(rows)
            total["successes"] += stats["successes"]
            total["actor_decisions"] += stats["prefix_decisions"]
            total["optimizer_updates"] += int(update["updated"])
            report = dict(total, **update, batch=batch, lifetime=dict(total), batch_episodes=len(rows),
                          batch_successes=stats["successes"], decisions=stats["prefix_decisions"],
                          layouts_by_strength=np.bincount([j[2]%3 for j in jobs], minlength=3).tolist(),
                          recent_collection_success=float(np.mean(recent)), physical=stats,
                          by_camera_condition={key:physical_counts([r for r in rows if r["camera_condition"] == key])
                                               for key in ("normal", "strong")}, elapsed=monotonic()-started,
                          behavior_prefix_weights_sha256=old, prefix_weights_sha256=new, precision_weights_sha256=fixed)
            names = []
            if batch == (args.batches + 1)//2:
                names.append("middle")
            if batch % args.checkpoint_every == 0 and batch < args.batches:
                names.append(f"batch-{batch:04d}")
            if batch == args.batches:
                names.append("final")
            if names:
                published = {n:snapshot(n) for n in names}
                label = "final" if "final" in names else names[0]
                report.update(checkpoint=label, checkpoint_artifact=published[label], published=published)
                write_json(out / "published.json", dict(checkpoints=snapshots))
            print(json.dumps(report, allow_nan=False), file=metrics, flush=True)
            print(json.dumps(dict(batch=batch, wins=stats["successes"], mixed=update["mixed_groups"],
                                  verified_lift=stats["lift_verified"], entered_placement=stats["entered_placement"],
                                  optimizer_updates=total["optimizer_updates"])), flush=True)
    write_json(out / "summary.json", dict(total, lifetime=total, checkpoints=snapshots,
               parameters_changed=actor_hash(actor)!=initial, frozen_precision_weights_sha256=fixed,
               config_sha256=digest(out / "config.json"), metrics_sha256=digest(out / "metrics.jsonl"),
               episodes_sha256=digest(out / "episodes.jsonl")))
    return out / "summary.json"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=PROJECT_ROOT)
    p.add_argument("--bc", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed-start", type=int, default=732300000)
    p.add_argument("--seed-span", type=int, default=300000)
    p.add_argument("--seed", type=int, default=7351)
    p.add_argument("--batches", type=int, default=16)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--max-kl", type=float, default=.01)
    p.add_argument("--checkpoint-every", type=int, default=1)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--collector-device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--exclude-protocol", type=Path, action="append", default=[])
    print(train(p.parse_args(argv)), flush=True)


if __name__ == "__main__":
    main()
