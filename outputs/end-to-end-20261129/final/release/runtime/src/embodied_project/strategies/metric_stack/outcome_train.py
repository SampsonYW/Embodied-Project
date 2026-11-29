"""Train Stack placement from its frozen BC initialization using terminal course outcomes."""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control import outcome as shared
from embodied_project.strategies.control import outcome_state
from embodied_project.strategies.control.outcome import ALGORITHM, layout_schedule
from embodied_project.strategies.metric_contact import feedback as stage_control
from embodied_project.strategies.neural_contact.sac import actor_hash
from embodied_project.workspace import PROJECT_ROOT, write_json
from . import outcome_gradient as pg
from . import policy, sac


ADAM_FORMAT = "stack_outcome_adam_v1"
COUNTERS = outcome_state.COUNTERS


def _mean_kl(previous, current):
    """Exact conditional KL in nats, including gates with saturated float probabilities."""
    old_motion, old_gate = previous
    motion, gate = current
    log_ratio = old_motion.scale.double().log() - motion.scale.double().log()
    shift = (old_motion.loc.double() - motion.loc.double()) / motion.scale.double()
    xyz = .5 * (torch.expm1(2 * log_ratio) - 2 * log_ratio + shift.square()).sum(dim=-1)
    old, new = old_gate.logits.double(), gate.logits.double()
    binary = old.sigmoid() * (old - new) + F.softplus(new) - F.softplus(old)
    return (xyz + binary).mean()


def update(actor, optimizer, groups, max_kl):
    """Score this single behavior-policy batch and make at most one Adam proposal."""
    device = next(actor.parameters()).device
    flat = [sample for group in groups for sample in group]
    outcomes = [[sample["row"]["success"] for sample in group] for group in groups]
    advantages = pg.leave_one_out(outcomes)
    counts = torch.tensor([len(sample["votes"]) for sample in flat])
    repeated = advantages.flatten().repeat_interleave(counts).to(device)
    mixed = int((advantages.abs().sum(dim=-1) > 0).sum())
    result = dict(mixed_groups=mixed, groups=len(groups), gradient_norm=0., post_update_kl=0.,
                  step_fraction=0., score_loss=0., old_logp_max_error=0., updated=False)
    if not len(repeated):
        return result
    data = {key:torch.as_tensor(np.concatenate([sample[key] for sample in flat]), device=device, dtype=torch.float32)
            for key in ("windows", "latents", "votes", "old_logp")}
    obs, xyz, votes = data["windows"], data["latents"], data["votes"]
    with torch.no_grad():
        replayed = pg.log_probability(actor, obs, xyz, votes)
        if replayed.shape != data["old_logp"].shape:
            raise ValueError("Each sampled decision requires one behavior log probability")
        torch.testing.assert_close(replayed, data["old_logp"], atol=2e-3, rtol=1e-4)
        result["old_logp_max_error"] = float((replayed - data["old_logp"]).abs().max())
    if not repeated.count_nonzero():
        return result
    with torch.no_grad():
        previous = pg._distributions(actor, obs)
    optimizer.zero_grad(set_to_none=True)
    loss = pg.score_loss(actor, obs, xyz, votes, repeated, len(flat))
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite terminal policy-gradient loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(actor.parameters(), 1., error_if_nonfinite=True)
    result.update(score_loss=float(loss.detach()), gradient_norm=float(norm))
    if not norm:
        return result
    start_weights = [p.detach().clone() for p in actor.parameters()]
    optimizer.step()
    with torch.no_grad():
        for halve in range(13):
            kl = _mean_kl(previous, pg._distributions(actor, obs))
            if not torch.isfinite(kl):
                raise FloatingPointError("Nonfinite conditional policy KL after the proposed update")
            if kl <= max_kl:
                result.update(updated=True, post_update_kl=max(0., float(kl)), step_fraction=.5 ** halve)
                return result
            for param, original in zip(actor.parameters(), start_weights, strict=True):
                param.lerp_(original, .5)
        raise RuntimeError("Could not bound the proposed policy update on the sampled observations")


def _receive(samples, job):
    version, _, seed, action_seeds = job
    if len(samples) != len(action_seeds):
        raise ValueError("The collector returned an incomplete layout group")
    for sample, action_seed in zip(samples, action_seeds, strict=True):
        row = sample["row"]
        n = len(sample["votes"])
        if (row["seed"] != seed or row.get("action_seed", action_seed) != action_seed or
                row.get("actor_version", version) != version or row.get("partial") or row["steps"] < 1 or
                not isinstance(row["success"], (bool, np.bool_)) or row.get("decisions", n) != n or
                any(sample[k].shape != shape for k, shape in (("windows", (n, policy.HISTORY, policy.FRAME_SIZE)),
                    ("latents", (n, 3)), ("votes", (n,)), ("old_logp", (n,)))) or
                not all(np.isfinite(sample[k]).all() for k in ("windows", "latents", "votes", "old_logp"))):
            raise ValueError("Mismatched or incomplete on-policy Stack episode")
    return samples


def _previous_segment(folder, bc_sha, protocol_sha, reference, device):
    return outcome_state.previous_segment(folder, bc_sha, protocol_sha, reference, device,
        policy=policy, fingerprints=sac.FINGERPRINT_KEYS, adam_format=ADAM_FORMAT)

def train(args):
    from . import outcome_rollouts

    previous = getattr(args, "continue_from", None)
    if previous is not None:
        previous = (Path(args.root)/previous).resolve()
    if args.lr is None:
        args.lr = sac.read(previous/"config.json")["lr"] if previous is not None else 1e-5
    if (min(args.workers, args.batches, args.layouts_per_batch, args.checkpoint_every) < 1 or args.group_size < 2 or
            args.seed < 0 or not all(np.isfinite(x) and x > 0 for x in (args.lr, args.max_kl))):
        raise ValueError("Invalid synchronous training schedule")
    root, out = Path(args.root).resolve(), Path(args.output).resolve()
    bc = (root / args.bc).resolve()
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    actor, meta = policy.load_actor(bc, task="stack", device=args.device)
    if meta["stage"] != "metric_stack_physical_bc":
        raise ValueError("Initialize terminal-outcome training from the supervised Stack placement actor")
    excluded, domains, receipts = sac.excluded_layouts(root, bc, meta, args.exclude_protocol)
    bc_sha, protocol_sha = digest(bc), digest(bc.parent/"protocol.json")
    parent_sha, lineage, adam_state = bc_sha, None, None
    past_domains, prior = set(), dict.fromkeys(COUNTERS, 0)
    if previous is not None:
        actor, adam_state, past_domains, lineage = _previous_segment(previous, bc_sha, protocol_sha, meta, args.device)
        parent_sha, prior = lineage["final_actor_sha256"], lineage["lifetime"]
    first, end = args.seed_start, args.seed_start + args.seed_span
    if any(first <= s < end for s in excluded) or any(first < lo + span and lo < end for lo, span in domains | past_domains):
        raise ValueError("The requested layout domain overlaps a previously trained or opened partition")
    source = {k:meta.get(k) for k in sac.SOURCE_KEYS}
    for name, path in sac.dependencies(root, meta).items():
        if path is not None:
            source[name] = path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)
    source.update(stage_control.control_fields("stack", meta, None, precision=True))
    meta.update(source)
    count = args.batches * args.layouts_per_batch
    layout_seed, exploration_seed = np.random.SeedSequence(args.seed).spawn(2)
    strength_mix = shared.parse_strength_mix(getattr(args, "strength_mix", None))
    layouts = layout_schedule(first, args.seed_span, count, np.random.default_rng(layout_seed),
                              batch_size=args.layouts_per_batch, strength_mix=strength_mix)
    observation_only = getattr(args, "observation_only", False)
    if observation_only and any(seed % 3 == 1 for seed in layouts):
        raise ValueError("Camera-only training requires a --strength-mix with zero medium layouts")
    actions = np.random.default_rng(exploration_seed).choice(2**31, size=count * args.group_size, replace=False)
    actions = actions.reshape(count, args.group_size).tolist()
    initial_weights = actor_hash(actor)
    config = {k:getattr(args, k) for k in ("seed", "seed_start", "seed_span", "workers", "device", "collector_device",
              "batches", "layouts_per_batch", "group_size", "lr", "checkpoint_every", "max_kl")}
    if strength_mix is not None:
        config.update(strength_mix=strength_mix, strength_levels=[0., .55, 1.])
    config.update(source, algorithm=ALGORITHM, stage=ALGORITHM, task="stack", action_contract=policy.FORMAT,
                  source_bc=str(bc), source_bc_sha256=bc_sha, initial_weights_sha256=initial_weights,
                  bc_protocol_sha256=protocol_sha, excluded_receipts=receipts, initial_actor_sha256=parent_sha,
                  continuation=lineage, optimizer_state_format=ADAM_FORMAT,
                  optimizer_initialization=lineage["optimizer_initialization"] if lineage else "fresh_adam_from_bc",
                  training_seed_domains=sorted(past_domains | {(first, args.seed_span)}), training_seeds=layouts,
                  reward="official whole-episode Stack success 0/1", baseline="same-layout leave-one-out mean",
                  objective="sum decision scores per episode, mean over all complete episodes",
                  optimizer="one synchronous Adam proposal per batch", grad_norm_clip=1.,
                  action_noise_std_rad=0. if observation_only else .003, timestep_discount=1.,
                  physical_distribution="native_course_camera_only" if observation_only else "randomized_scene",
                  source_files_sha256={Path(p).name:digest(p) for p in (__file__, pg.__file__, shared.__file__,
                                      outcome_state.__file__, outcome_rollouts.__file__)},
                  kl_measure="mean conditional old-to-new Gaussian and Bernoulli KL on all sampled decisions")
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config.json", config)
    actor.train().requires_grad_(True)
    optimizer = torch.optim.Adam(actor.parameters(), lr=args.lr, weight_decay=0.)
    if adam_state is not None:
        optimizer.load_state_dict(adam_state)
        for group in optimizer.param_groups:
            group["lr"] = args.lr
    started = monotonic()
    total = dict.fromkeys(COUNTERS, 0)
    snapshots, recent = {}, deque(maxlen=96)

    def lifetime():
        return {k:prior[k]+total[k] for k in COUNTERS}

    def snapshot(name):
        path = policy.save_actor(out / f"actor-{name}.pt", actor, stage=ALGORITHM, parent_sha256=parent_sha, **source)
        snapshots[name] = dict(file=path.name, artifact_sha256=digest(path), weights_sha256=actor_hash(actor),
                               elapsed=monotonic()-started, optimizer_updates=total["optimizer_updates"], lifetime=lifetime())
        return snapshots[name]

    snapshot("initial")
    with (ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=outcome_rollouts.initialize,
                              initargs=(root, meta, args.collector_device, bc, observation_only)) as pool,
          (out / "episodes.jsonl").open("x", encoding="utf-8") as episodes,
          (out / "metrics.jsonl").open("x", encoding="utf-8") as metrics):
        for index in range(args.batches):
            batch = index + 1
            version, generating_sha = prior["optimizer_updates"]+total["optimizer_updates"], actor_hash(actor)
            weights = {k:v.detach().cpu().numpy() for k, v in actor.state_dict().items()}
            start = index * args.layouts_per_batch
            jobs = [(version, weights, layouts[i], actions[i]) for i in range(start, start + args.layouts_per_batch)]
            groups = [_receive(samples, job) for samples, job in zip(pool.map(outcome_rollouts.group, jobs), jobs, strict=True)]
            flat = [sample for group in groups for sample in group]
            rows = [sample["row"] for sample in flat]
            for group in groups:
                advantages = pg.leave_one_out([s["row"]["success"] for s in group]).tolist()
                for i, (sample, advantage) in enumerate(zip(group, advantages, strict=True)):
                    row = dict(sample["row"], batch=batch, weights_sha256=generating_sha, rollout_in_group=i,
                               terminal_reward=int(sample["row"]["success"]), leave_one_out_advantage=advantage,
                               release_votes=int(sample["votes"].sum()))
                    print(json.dumps(row, allow_nan=False), file=episodes)
            episodes.flush()
            progress = update(actor, optimizer, groups, args.max_kl)
            resulting_sha = actor_hash(actor)
            if progress["updated"] != (generating_sha != resulting_sha):
                raise ValueError("The optimizer update and actual parameter change disagree")
            wins = sum(int(r["success"]) for r in rows)
            decisions = sum(len(s["votes"]) for s in flat)
            recent.extend(r["success"] for r in rows)
            total["environment_steps"] += sum(r["steps"] for r in rows)
            total["actor_decisions"] += decisions
            total["episodes"] += len(rows)
            total["successes"] += wins
            total["optimizer_updates"] += int(progress["updated"])
            errors = [r["final_xy_m"] for r in rows if r.get("final_xy_m") is not None]
            loaded = sum(bool((r.get("placement_handoff") or {}).get("verified_loaded")) for r in rows)
            supported = sum(bool(r.get("final_supported")) for r in rows)
            report = dict(total, **progress, lifetime=lifetime(), batch=batch, decisions=decisions, batch_successes=wins,
                          batch_episodes=len(rows), recent_collection_success=float(np.mean(recent)),
                          gate_rate=sum(float(s["votes"].sum()) for s in flat)/decisions if decisions else None,
                          loaded_at_placement=loaded, loaded_at_placement_rate=loaded/len(rows),
                          final_supported=supported, final_supported_rate=supported/len(rows),
                          mean_final_xy_m=float(np.mean(errors)) if errors else None,
                          elapsed=monotonic()-started, behavior_weights_sha256=generating_sha, weights_sha256=resulting_sha)
            if strength_mix is not None:
                report["layouts_by_strength"] = np.bincount([job[2] % 3 for job in jobs], minlength=3).tolist()
            names = []
            if batch == (args.batches + 1) // 2:
                names.append("middle")
            if batch % args.checkpoint_every == 0 and batch != args.batches:
                names.append(f"batch-{batch:04d}")
            if batch == args.batches:
                names.append("final")
            if names:
                published = {name:snapshot(name) for name in names}
                primary = "final" if "final" in published else names[0]
                report.update(checkpoint=primary, checkpoint_artifact=published[primary], published=published)
            print(json.dumps(report, allow_nan=False), file=metrics)
            metrics.flush()
    final = snapshots["final"]
    config_sha = digest(out/"config.json")
    adam = outcome_state.save_optimizer(out, optimizer, ADAM_FORMAT, final, bc_sha, config_sha, lifetime())
    result = dict(total, algorithm=ALGORITHM, batches=args.batches, elapsed=monotonic()-started, checkpoints=snapshots,
                  lifetime=lifetime(), continuation=lineage, optimizer_initialization=config["optimizer_initialization"],
                  optimizer_state=adam,
                  parameters_changed=initial_weights != snapshots["final"]["weights_sha256"],
                  recent_collection_success=float(np.mean(recent)), episodes_sha256=digest(out / "episodes.jsonl"),
                  metrics_sha256=digest(out / "metrics.jsonl"), config_sha256=config_sha)
    write_json(out / "summary.json", result)
    return out / "summary.json"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--bc", type=Path, required=True)
    parser.add_argument("--continue-from", type=Path, help="Continue from a completed outcome run's verified final actor and available Adam state")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--collector-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed-start", type=int, default=82300000)
    parser.add_argument("--seed-span", type=int, default=1000000)
    parser.add_argument("--seed", type=int, default=419)
    parser.add_argument("--batches", type=int, default=12)
    parser.add_argument("--layouts-per-batch", type=int, default=6)
    parser.add_argument("--strength-mix", type=shared.parse_strength_mix, metavar="BASE,MEDIUM,STRONG",
                        help="Exact per-batch layout counts, e.g. 1,1,4 for six layouts; default cycles equally")
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--observation-only", action="store_true",
                   help="Use official course resets, native actuation and only RGB perturbations (normal/strong)")
    parser.add_argument("--lr", type=float, help="Defaults to the previous segment's rate, or 1e-5 for a fresh run")
    parser.add_argument("--max-kl", type=float, default=.02)
    parser.add_argument("--checkpoint-every", type=int, default=4)
    parser.add_argument("--exclude-protocol", type=Path, action="append", default=[])
    print(train(parser.parse_args(argv)), flush=True)


if __name__ == "__main__":
    main()
