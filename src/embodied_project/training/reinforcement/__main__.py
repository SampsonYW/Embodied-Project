"""On-policy terminal-reward training of the course Lift and Sort contact actors."""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from embodied_project.artifacts import digest
import embodied_project.training.reinforcement.objective as shared
from embodied_project.training.reinforcement.objective import ALGORITHM, layout_schedule
import embodied_project.training.reinforcement.checkpoints as outcome_state
from embodied_project.training.weights import actor_hash
from embodied_project.workspace import PROJECT_ROOT, write_json
import embodied_project.training.reinforcement.layouts as evaluate
import embodied_project.controllers.stage_feedback as feedback
import embodied_project.training.reinforcement.distribution as pg
import embodied_project.policy.contact.policy as policy


ADAM_FORMAT = "metric_contact_outcome_adam_v1"


@contextmanager
def _behavior_mode(actor):
    training = actor.training
    try:
        with torch.inference_mode():
            yield actor.eval()
    finally:
        actor.train(training)


def _rows(value, keep):
    return value if keep is None else value[keep]


def _verified_parts(actor, obs, latent, old_logp, report):
    """Verify the behavior law and retain the verified batch shape for scores and KL."""
    parts = []
    with _behavior_mode(actor):
        for i in range(0, len(obs), 512):
            batch = slice(i, i+512)
            params = actor.distribution(obs[batch])
            scores = pg.latent_logp(*params, latent[batch])
            expected = old_logp[batch]
            if not torch.isfinite(scores).all() or not torch.isfinite(expected).all():
                raise FloatingPointError("Nonfinite behavior likelihood during verification")
            errors = (scores-expected).abs()
            report["batched_logp_max_error"] = max(report["batched_logp_max_error"], float(errors.max()))
            matched = torch.isclose(scores, expected, atol=.002, rtol=.0001)
            if matched.all():
                parts.append((batch, None, params))
                report["old_logp_max_error"] = max(report["old_logp_max_error"], float(errors.max()))
                continue
            if matched.any():
                parts.append((batch, matched, tuple(p[matched] for p in params)))
                report["old_logp_max_error"] = max(report["old_logp_max_error"], float(errors[matched].max()))
            # cuDNN can choose different GRU kernels for one and many windows.
            # Repeat the original collector invocation for each discrepant row.
            for j in (~matched).nonzero(as_tuple=True)[0].tolist():
                single = slice(i+j, i+j+1)
                original = actor.distribution(obs[single])
                score = pg.latent_logp(*original, latent[single])
                torch.testing.assert_close(score, old_logp[single], atol=.002, rtol=.0001)
                error = float((score-old_logp[single]).abs().max())
                report["single_logp_rechecks"] += 1
                report["single_logp_max_error"] = max(report["single_logp_max_error"], error)
                report["old_logp_max_error"] = max(report["old_logp_max_error"], error)
                parts.append((single, None, original))
    return parts


def update(actor, optimizer, groups, max_kl):
    """One synchronous score update. Accumulation bounds memory for long Sort episodes."""
    flat = [row for group in groups for row in group]
    outcomes = [[s["row"]["success"] for s in group] for group in groups]
    advantages = shared.leave_one_out(outcomes)
    lengths = torch.tensor([len(s["latents"]) for s in flat])
    device = next(actor.parameters()).device
    repeated = advantages.flatten().repeat_interleave(lengths).to(device)
    report = dict(groups=len(groups), mixed_groups=int((advantages.abs().sum(-1) > 0).sum()),
                  updated=False, score_loss=0., gradient_norm=0., post_update_kl=0., step_fraction=0.,
                  old_logp_max_error=0., batched_logp_max_error=0., single_logp_rechecks=0, single_logp_max_error=0.)
    if not len(repeated):
        return report
    obs, latent, old_logp = [torch.as_tensor(np.concatenate([s[k] for s in flat]), dtype=torch.float32, device=device)
                             for k in ("windows", "latents", "old_logp")]
    parts = _verified_parts(actor, obs, latent, old_logp, report)
    if not repeated.count_nonzero():
        return report
    optimizer.zero_grad(set_to_none=True)
    for part, keep, _ in parts:
        scores = pg.log_probability(actor, obs[part], latent[part])
        if keep is not None:
            # The verification mask was created under inference_mode.
            keep = keep.clone()
        loss = shared.trajectory_score_loss(_rows(scores, keep), _rows(repeated[part], keep), len(flat))
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite terminal policy gradient")
        loss.backward()
        report["score_loss"] += float(loss.detach())
    norm = torch.nn.utils.clip_grad_norm_(actor.parameters(), 1., error_if_nonfinite=True)
    report["gradient_norm"] = float(norm)
    if not norm:
        return report
    start = [p.detach().clone() for p in actor.parameters()]
    optimizer.step()
    with _behavior_mode(actor):
        for halve in range(13):
            kl = sum(pg.mean_kl_sum(old, tuple(_rows(p, keep) for p in actor.distribution(obs[part])))
                     for part, keep, old in parts) / len(obs)
            if not torch.isfinite(kl):
                raise FloatingPointError("Nonfinite conditional policy KL after the proposed update")
            if kl <= max_kl:
                report.update(updated=True, post_update_kl=max(0., float(kl)), step_fraction=.5**halve)
                return report
            for param, original in zip(actor.parameters(), start, strict=True):
                param.lerp_(original, .5)
    raise RuntimeError("Could not bound the proposed six-axis policy update")


def verified_sources(root, bc, meta, first, span, layouts, extra):
    task = meta["task"]
    protocol = bc.parent / "protocol.json"
    if meta["stage"] != "metric_physical_bc":
        raise ValueError("Training starts from the selected task's supervised BC actor")
    sources = {k:meta[k] for k in ("task", "vision", "vision_sha256", "planner_sha256", "camera_stride")}
    vision = policy.detector_path(root, meta).resolve()
    if digest(root / f"configs/policies/{task}.json") != meta["planner_sha256"]:
        raise ValueError("The task's nominal controller differs from its BC checkpoint")
    sources["vision"] = vision.relative_to(root).as_posix() if vision.is_relative_to(root) else str(vision)
    sources.update(feedback.control_fields(task, meta))
    receipts = {str(protocol):digest(protocol)}
    fit = bc.parent / "fit.json"
    if fit.exists():
        evidence = json.loads(fit.read_bytes())
        if evidence["actor_sha256"] != digest(bc) or evidence["protocol_sha256"] != digest(protocol):
            raise ValueError("The supervised fit receipt does not match the BC weights and protocol")
        receipts[str(fit)] = digest(fit)
    domains, opened = [], set()
    for path in extra:
        path = (root / path).resolve()
        receipt = json.loads(path.read_bytes())
        receipts[str(path)] = digest(path)
        for key in ("training_seeds", "validation_seeds", "development", "independent_strong", "independent_course",
                    "previously_exposed_layouts", "seeds"):
            opened.update(receipt.get(key, ()))
        domains.extend(receipt.get("training_seed_domains", ()))
        if "seed_start" in receipt and "seed_span" in receipt:
            domains.append((receipt["seed_start"], receipt["seed_span"]))
    if any(first <= s < first + span for s in opened) or any(first < lo + size and lo < first + span for lo, size in domains):
        raise ValueError("Training domain overlaps previously opened layouts")
    evaluate.check_excluded(root, task, meta, protocol, domains, layouts)
    return sources, receipts


def verify_group(samples, job):
    version, _, layout, action_seeds = job
    if len(samples) != len(action_seeds):
        raise ValueError("Incomplete on-policy layout group")
    for sample, action_seed in zip(samples, action_seeds, strict=True):
        r = sample["row"]
        n = r["decisions"]
        shapes = {"windows":(n, policy.HISTORY, policy.FRAME_SIZE), "latents":(n, 6), "old_logp":(n,)}
        if (r["seed"] != layout or r["actor_version"] != version or r["action_seed"] != action_seed or r["partial"] or
                r["steps"] < 1 or type(r["success"]) is not bool or any(sample[k].shape != shape or
                not np.isfinite(sample[k]).all() for k, shape in shapes.items())):
            raise ValueError("Incomplete trajectory or mismatched behavior policy, action stream or layout")
    return samples


def train(args, *, stop_requested=None):
    import embodied_project.training.reinforcement.rollouts as outcome_rollouts

    root, out = Path(args.root).resolve(), Path(args.output).resolve()
    previous = getattr(args, "continue_from", None)
    if previous is not None:
        previous = (root/previous).resolve()
    if args.lr is None:
        args.lr = json.loads((previous/"config.json").read_bytes())["lr"] if previous is not None else 5e-5
    if (args.task not in ("lift", "sort") or min(args.workers, args.batches, args.layouts_per_batch,
            args.checkpoint_every) < 1 or args.group_size < 2 or args.seed < 0 or
            not all(np.isfinite(x) and x > 0 for x in (args.lr, args.max_kl))):
        raise ValueError("Invalid six-axis outcome training schedule")
    bc = (root / args.bc).resolve()
    if out.exists():
        raise FileExistsError(out)
    precision = pg.configure_precision()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    count = args.batches * args.layouts_per_batch
    layout_seed, exploration_seed = np.random.SeedSequence(args.seed).spawn(2)
    strength_mix = shared.parse_strength_mix(getattr(args, "strength_mix", None))
    layouts = layout_schedule(args.seed_start, args.seed_span, count, np.random.default_rng(layout_seed),
                              batch_size=args.layouts_per_batch, strength_mix=strength_mix)
    observation_only = getattr(args, "observation_only", False)
    if observation_only and any(seed % 3 == 1 for seed in layouts):
        raise ValueError("Camera-only training requires a --strength-mix with zero medium layouts")
    actions = np.random.default_rng(exploration_seed).choice(2**31, size=count * args.group_size, replace=False)
    actions = actions.reshape(count, args.group_size).tolist()
    actor, meta = policy.load_actor(bc, task=args.task, device=args.device)
    sources, receipts = verified_sources(root, bc, meta, args.seed_start, args.seed_span, layouts, args.exclude_protocol)
    meta.update(sources)
    bc_sha, protocol_sha = digest(bc), digest(bc.parent/"protocol.json")
    parent_sha, lineage, adam_state = bc_sha, None, None
    past = set()
    prior = dict.fromkeys(outcome_state.COUNTERS, 0)
    if previous is not None:
        actor, adam_state, past, lineage = outcome_state.previous_segment(previous, bc_sha, protocol_sha, meta, args.device,
            policy=policy, fingerprints=("vision_sha256", "planner_sha256", "camera_stride"), adam_format=ADAM_FORMAT)
        parent_sha, prior = lineage["final_actor_sha256"], lineage["lifetime"]
    if any(args.seed_start < lo + n and lo < args.seed_start + args.seed_span for lo, n in past):
        raise ValueError("Training layout domain overlaps an ancestor segment")
    initial_hash = actor_hash(actor)
    config = {k:getattr(args,k) for k in ("seed", "seed_start", "seed_span", "workers", "device", "collector_device", "batches",
              "layouts_per_batch", "group_size", "lr", "max_kl", "checkpoint_every")}
    if strength_mix is not None:
        config.update(strength_mix=strength_mix, strength_levels=[0., .55, 1.])
    config.update(sources, algorithm=ALGORITHM, stage=ALGORITHM, action_contract=policy.FORMAT, source_bc=str(bc),
                  precision=precision, behavior_logp_atol=.002, behavior_logp_rtol=.0001,
                  source_bc_sha256=bc_sha, initial_weights_sha256=initial_hash, excluded_receipts=receipts,
                  bc_protocol_sha256=protocol_sha, resume_contract={"source_bc_sha256":bc_sha}, initial_actor_sha256=parent_sha,
                  continuation=lineage, optimizer_state_format=ADAM_FORMAT,
                  optimizer_initialization=lineage["optimizer_initialization"] if lineage else "fresh_adam_from_bc",
                  reward="binary course success at whole-episode termination", baseline="same-layout leave-one-out mean",
                  objective="sum decision scores per trajectory, mean over all completed trajectories", grad_norm_clip=1.,
                  action_transform="the BC actor's six independent tanh-Gaussian normalized joint residuals",
                  action_noise_std_rad=0. if observation_only else .003, timestep_discount=1., training_seeds=layouts,
                  physical_distribution="native_course_camera_only" if observation_only else "randomized_scene",
                  training_seed_domains=sorted(past | {(args.seed_start, args.seed_span)}), optimizer="one synchronous Adam proposal per batch",
                  kl_measure="exact six-axis conditional old-to-new Gaussian KL averaged over all sampled decisions",
                  source_files_sha256={Path(p).name:digest(p) for p in (__file__, pg.__file__, shared.__file__,
                                      outcome_state.__file__, outcome_rollouts.__file__)})
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config.json", config)
    actor.train().requires_grad_(True)
    optimizer = torch.optim.Adam(actor.parameters(), lr=args.lr, weight_decay=0.)
    if adam_state is not None:
        optimizer.load_state_dict(adam_state)
        for group in optimizer.param_groups:
            group["lr"] = args.lr
    started, recent = monotonic(), deque(maxlen=96)
    total = dict.fromkeys(outcome_state.COUNTERS, 0)
    snapshots = {}

    def lifetime():
        return {key:prior[key]+total[key] for key in total}

    def snapshot(name):
        path = policy.save_actor(out / f"actor-{name}.pt", actor, stage=ALGORITHM, parent_sha256=parent_sha, **sources)
        snapshots[name] = dict(file=path.name, artifact_sha256=digest(path), weights_sha256=actor_hash(actor),
                               elapsed=monotonic()-started, optimizer_updates=total["optimizer_updates"], lifetime=lifetime())
        return snapshots[name]

    snapshot("initial")
    with (ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=outcome_rollouts.initialize,
                              initargs=(root, meta, args.collector_device, bc, observation_only)) as pool,
          (out / "metrics.jsonl").open("x", encoding="utf-8") as metrics,
          (out / "episodes.jsonl").open("x", encoding="utf-8") as episodes):
        for index in range(args.batches):
            if stop_requested and stop_requested():
                return out
            batch, version, generating = index + 1, prior["optimizer_updates"]+total["optimizer_updates"], actor_hash(actor)
            weights = {k:v.detach().cpu().numpy() for k, v in actor.state_dict().items()}
            start = index * args.layouts_per_batch
            jobs = [(version, weights, layouts[i], actions[i]) for i in range(start, start + args.layouts_per_batch)]
            groups = [verify_group(samples, job) for samples, job in zip(pool.map(outcome_rollouts.group, jobs), jobs, strict=True)]
            rows = [s["row"] for g in groups for s in g]
            for group in groups:
                advantages = shared.leave_one_out([s["row"]["success"] for s in group]).tolist()
                for i, (sample, advantage) in enumerate(zip(group, advantages, strict=True)):
                    row = dict(sample["row"], batch=batch, weights_sha256=generating, rollout_in_group=i,
                               terminal_reward=int(sample["row"]["success"]), leave_one_out_advantage=advantage)
                    print(json.dumps(row, allow_nan=False), file=episodes)
            episodes.flush()
            step = update(actor, optimizer, groups, args.max_kl)
            trained = actor_hash(actor)
            if step["updated"] != (trained != generating):
                raise ValueError("The optimizer update and actual parameter change disagree")
            physical = evaluate.episode_counts(rows, args.task)
            wins, decisions = physical["successes"], sum(r["decisions"] for r in rows)
            recent.extend(r["success"] for r in rows)
            total["environment_steps"] += sum(r["steps"] for r in rows)
            total["actor_decisions"] += decisions
            total["episodes"] += len(rows)
            total["successes"] += wins
            total["optimizer_updates"] += int(step["updated"])
            report = dict(total, **step, lifetime=lifetime(), batch=batch, decisions=decisions, batch_episodes=len(rows), batch_successes=wins,
                          recent_collection_success=float(np.mean(recent)), physical=physical, elapsed=monotonic()-started,
                          behavior_weights_sha256=generating, weights_sha256=trained)
            if strength_mix is not None:
                report["layouts_by_strength"] = np.bincount([job[2] % 3 for job in jobs], minlength=3).tolist()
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
            print(json.dumps(report, allow_nan=False), file=metrics, flush=True)
    config_sha = digest(out/"config.json")
    adam = outcome_state.save_optimizer(out, optimizer, ADAM_FORMAT, snapshots["final"], bc_sha, config_sha, lifetime())
    result = dict(total, algorithm=ALGORITHM, task=args.task, batches=args.batches, checkpoints=snapshots,
                  lifetime=lifetime(), optimizer_state=adam, continuation=lineage, optimizer_initialization=config["optimizer_initialization"],
                  elapsed=monotonic()-started, parameters_changed=initial_hash != snapshots["final"]["weights_sha256"],
                  recent_collection_success=float(np.mean(recent)), episodes_sha256=digest(out / "episodes.jsonl"),
                  metrics_sha256=digest(out / "metrics.jsonl"), config_sha256=config_sha)
    write_json(out / "summary.json", result)
    return out / "summary.json"


def main(argv=None, *, stop_requested=None):
    recipe = json.loads((PROJECT_ROOT / "configs/training/sort-rl.json").read_bytes())
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=("sort",), default="sort")
    p.add_argument("--root", type=Path, default=PROJECT_ROOT)
    p.add_argument("--bc", type=Path, default=Path("models/initial/sort-bc/bc.pt"))
    p.add_argument("--continue-from", type=Path, help="Completed outcome run whose final actor and available Adam state seed this segment")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--collector-device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--seed-start", type=int, default=170300000)
    p.add_argument("--seed-span", type=int, default=1000000)
    p.add_argument("--seed", type=int, default=419)
    p.add_argument("--batches", type=int, default=24)
    p.add_argument("--layouts-per-batch", type=int, default=6)
    p.add_argument("--strength-mix", type=shared.parse_strength_mix, metavar="BASE,MEDIUM,STRONG",
                   help="Exact per-batch layout counts, e.g. 1,1,4 for six layouts; default cycles equally")
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--observation-only", action="store_true",
                   help="Use official course resets, native actuation and only RGB perturbations (normal/strong)")
    p.add_argument("--lr", type=float, help="Defaults to the previous segment's learning rate, or 5e-5 for a fresh run")
    p.add_argument("--max-kl", type=float, default=.02)
    p.add_argument("--checkpoint-every", type=int, default=4)
    p.add_argument("--exclude-protocol", type=Path, action="append", default=[])
    p.set_defaults(**{k: recipe[k] for k in ("seed", "seed_start", "seed_span", "batches", "layouts_per_batch",
                                            "group_size", "lr", "max_kl", "checkpoint_every", "strength_mix")})
    print(train(p.parse_args(argv), stop_requested=stop_requested), flush=True)


if __name__ == "__main__":
    main()
