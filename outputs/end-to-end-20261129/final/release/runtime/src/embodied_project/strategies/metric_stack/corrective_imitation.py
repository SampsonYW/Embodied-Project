"""Fit Stack precision from matched student failures rescued by a physical teacher."""

import argparse
from math import atanh
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control.recurrent import select_device
from embodied_project.strategies.metric_contact import feedback
from embodied_project.strategies.neural_contact.sac import _atomic_torch_save, actor_hash
from embodied_project.workspace import PROJECT_ROOT, write_json
from . import corrective_data as data
from . import imitation, policy, sac
from .supervision import layout_weights


METHOD = "matched_successful_stack_teacher_suffix_v1"


def predictions(actor, windows):
    mean, _ = actor.distribution(windows)
    bounded, _ = policy.project_cube(mean.tanh())
    logits = 2 * (mean[:, 3] - atanh(policy.SCHEMA["release_threshold"]))
    return bounded, logits


@torch.no_grad()
def prepare(blocks, original, device, soft):
    if not blocks:
        return None
    x = torch.as_tensor(np.concatenate([b[1] for b in blocks]), dtype=torch.float32, device=device)
    ids = np.concatenate([np.full(len(w), seed, dtype=np.int64) for seed, w, _ in blocks])
    weights = torch.as_tensor(layout_weights(ids), dtype=torch.float32, device=device)
    if soft:
        # The last BC command is a continuous score with a deployment threshold of .5.
        # Recompute its calibrated Bernoulli probability before changing any weights.
        old = [predictions(original, batch) for batch in x.split(256)]
        bounded = torch.cat([b for b, _ in old])
        offset = 0
        for _, windows, recorded in blocks:
            if recorded is not None and not np.allclose(bounded[offset:offset + len(windows)].cpu().numpy(),
                                                        recorded, atol=1e-3, rtol=0):
                raise ValueError("Preserved student commands differ from the pinned BC on their RGB/q windows")
            offset += len(windows)
        logits = torch.cat([l for _, l in old])
        target = torch.cat((bounded[:, :3], logits.sigmoid()[:, None]), dim=1)
    else:
        target = torch.as_tensor(np.concatenate([b[2] for b in blocks]), dtype=torch.float32, device=device)
        target = torch.cat((target[:, :3], (target[:, 3:] > 0).float()), dim=1)
    return x, target, weights


def action_error(actor, windows, targets, hard_balance=None):
    bounded, logits = predictions(actor, windows)
    motion = F.smooth_l1_loss(bounded[:, :3], targets[:, :3], beta=.15, reduction="none").mean(dim=1)
    vote = F.binary_cross_entropy_with_logits(logits, targets[:, 3], reduction="none")
    if hard_balance is not None:
        hold_weight, release_weight = hard_balance
        vote = vote * torch.where(targets[:, 3] > .5, release_weight, hold_weight)
    return motion + .25 * vote


def hard_vote_weights(prepared):
    _, targets, weights = prepared
    ready = targets[:, 3] > .5
    if not ready.any() or ready.all():
        return (1., 1.)
    fraction = weights[ready].double().sum() / weights.double().sum()
    return float(.5 / (1 - fraction)), float(.5 / fraction)


@torch.no_grad()
def diagnostics(actor, prepared):
    if prepared is None:
        return None
    x, target, weights = prepared
    outputs = [predictions(actor, batch) for batch in x.split(256)]
    bounded = torch.cat([b for b, _ in outputs])
    probabilities = torch.cat([l for _, l in outputs]).sigmoid()
    dist_mm = torch.linalg.vector_norm(bounded[:, :3] - target[:, :3], dim=1) * (1000 * policy.STEP_M)
    flip = (bounded[:, 3] > policy.SCHEMA["release_threshold"]) != (target[:, 3] > .5)
    return dict(decisions=len(x), motion_error_mm=float(weights @ dist_mm),
                vote_disagreement=float(weights @ flip.float()),
                release_probability_mae=float(weights @ (probabilities - target[:, 3]).abs()))


def replay_parent(root, protocol, meta, training):
    path = root / protocol["features"]
    if digest(path) != protocol["features_sha256"]:
        raise ValueError("Original feature replay differs from the parent BC supervision receipt")
    receipt, groups = imitation.read(path, meta.get("feedback", {}), meta.get("retry_monitor_sha256"))
    if (not feedback.same_recorded_controls(meta, receipt)
            or any(receipt.get(k) != meta.get(k) for k in sac.FINGERPRINT_KEYS)
            or any(receipt[k] != protocol[k] for k in ("training_seeds", "validation_seeds"))):
        raise ValueError("Original feature replay differs from its registered splits or source artifacts")
    x, _, seeds, _, _ = groups["training"]
    for seed in np.unique(seeds):
        training.soft.append((int(seed), x[seeds == seed], None))
    return dict(path=policy.source_reference(root, path), sha256=digest(path),
                layouts=len(np.unique(seeds)), decisions=len(x))


def run(args):
    if (not np.isfinite(args.lr) or args.lr <= 0 or args.updates < 1
            or args.batch_size < 2 or args.batch_size % 2 or args.seed < 0):
        raise ValueError("Use a positive learning rate, updates, an even batch size and a nonnegative seed")
    root = args.root.resolve()
    bc, out = (root / args.bc).resolve(), (root / args.output).resolve()
    if out.exists():
        raise FileExistsError(f"Choose a new corrective BC output directory: {out}")
    device = select_device(args.device)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(args.seed)
    actor, meta = policy.load_actor(bc, task="stack", device=device)
    if meta["stage"] != "metric_stack_physical_bc":
        raise ValueError("Corrective imitation must inherit a published physical Stack BC")
    signature, initial_weights = digest(bc), actor_hash(actor)
    parent_protocol = sac.read(bc.parent / "protocol.json")
    parent_fit = sac.read(bc.parent / "fit.json")
    if (parent_fit["actor_sha256"] != signature
            or not feedback.same_recorded_controls(meta, parent_protocol)
            or (meta.get("supervision_protocol_sha256") is not None
                and meta["supervision_protocol_sha256"] != digest(bc.parent / "protocol.json"))):
        raise ValueError("Parent BC has a different supervised fit or physical controls")
    zero = bc.parent / "zero.pt"
    zero_hash = digest(zero)
    if parent_fit["zero_sha256"] != zero_hash:
        raise ValueError("Original zero actor differs from its fit receipt")
    _, zero_meta = policy.load_actor(zero, task="stack")
    if (zero_meta["stage"] != "metric_stack_zero" or not feedback.same_recorded_controls(meta, zero_meta)
            or any(zero_meta.get(k) != meta.get(k) for k in sac.FINGERPRINT_KEYS)):
        raise ValueError("Zero actor differs from the parent's frozen sources or stage controls")
    excluded, domains, prior_receipts = sac.excluded_layouts(
        root, bc, meta, [root / p for p in args.exclude_protocol])
    corpora = {name: data.Examples() for name in ("training", "validation")}
    seen, probes, scenes = set(), [], []
    condition = None
    for directory in args.probe:
        directory = (root / directory).resolve()
        seeds, handoffs, probe_hash, recipe = data.read_probe(directory, signature, meta, parent_protocol)
        if condition is not None and recipe != condition:
            raise ValueError("Corrective probe directories have different collection conditions or teacher/policy sources")
        condition = recipe
        if (seen.intersection(seeds) or excluded.intersection(seeds)
                or any(first <= s < first + size for first, size in domains for s in seeds)):
            raise ValueError("A corrective probe layout overlaps an ancestor, another probe or an excluded protocol")
        seen.update(seeds)
        probes.append(dict(path=policy.source_reference(root, directory), protocol_sha256=probe_hash))
        for seed in seeds:
            scenes.append(data.add_scene(directory, seed, handoffs, signature, corpora[data.split(seed)],
                                         observation_only=recipe["observation_only"]))
    replay = replay_parent(root, parent_protocol, meta, corpora["training"]) if args.replay_parent_features else None
    if not corpora["training"].hard:
        raise ValueError("No failed training layout was rescued by a matched teacher intervention")
    if not corpora["training"].soft:
        raise ValueError("No successful training windows for BC retention; use the original feature replay or extend the probe")
    examples = {name: dict(hard=prepare(group.hard, actor, device, False),
                           soft=prepare(group.soft, actor, device, True)) for name, group in corpora.items()}
    sources = {k: meta[k] for k in ("task", "prefix", "prefix_sha256", "vision", "vision_sha256",
                                      "alignment", "alignment_sha256")}
    sources.update(feedback.control_fields("stack", meta, precision=True))
    hard, soft = examples["training"]["hard"], examples["training"]["soft"]
    balance = hard_vote_weights(hard)
    def report():
        return {name: {role: diagnostics(actor, values) for role, values in group.items()}
                for name, group in examples.items()}
    before = report()
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "corpus.json", dict(probes=probes, scenes=scenes, collection_conditions=condition,
                                         parent_training_replay=replay))
    protocol = dict(sources, format=policy.FORMAT, action_contract=policy.FORMAT, schema=policy.SCHEMA, method=METHOD,
                    parent_bc=policy.source_reference(root, bc), parent_bc_sha256=signature, parent_weights_sha256=initial_weights,
                    parent_protocol_sha256=digest(bc.parent / "protocol.json"), parent_fit_sha256=digest(bc.parent / "fit.json"),
                    corpus_sha256=digest(out / "corpus.json"), optimizer="Adam", updates=args.updates, lr=args.lr,
                    seed=args.seed, device=str(device), batch_size=args.batch_size, hard_vote_weights=list(balance),
                    student="frozen-parent initialization; deployable RGB/q 4x48 windows only; original log_std head frozen",
                    labels="latest successful matched teacher suffix on a failed BC layout; one suffix per layout",
                    preservation="soft original projected XYZ and calibrated release probability on successful BC windows",
                    split="validation whenever (layout_seed // 3) % 4 == 0; fixed update count",
                    sampling="half corrected, half preserved; balance strengths then layouts then windows in each role",
                    training_seeds=sorted(set(parent_protocol["training_seeds"]) | {s for s in seen if data.split(s) == "training"}),
                    validation_seeds=sorted(set(parent_protocol["validation_seeds"]) | {s for s in seen if data.split(s) == "validation"}),
                    previously_exposed_layouts=sorted(excluded), training_seed_domains=sorted(domains),
                    excluded_protocols=prior_receipts, fitter_sha256=digest(__file__), data_reader_sha256=digest(data.__file__))
    if meta.get("feedback", {}).get("clear_release_v1"):
        for key in ("release_controller_sha256", "release_contract"):
            protocol[key] = parent_protocol[key]
    write_json(out / "protocol.json", protocol)
    protocol_hash = digest(out / "protocol.json")
    actor.train().requires_grad_(True)
    actor.log_std.requires_grad_(False)
    params = [p for p in actor.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=args.lr)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    for _ in range(args.updates):
        losses = []
        for (x, y, weights), values in ((hard, balance), (soft, None)):
            indices = torch.multinomial(weights, args.batch_size // 2, replacement=True, generator=generator)
            losses.append(action_error(actor, x[indices], y[indices], values).mean())
        loss = torch.stack(losses).mean()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite corrective objective")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 2., error_if_nonfinite=True)
        optimizer.step()
    actor.eval()
    if actor_hash(actor) == initial_weights or not all(torch.isfinite(p).all().item() for p in params):
        raise RuntimeError("Corrective fit must produce finite changed student weights")
    after = report()
    copyfile(zero, out / "zero.pt")
    if digest(out / "zero.pt") != zero_hash:
        raise RuntimeError("Copy of parent zero actor lost its fingerprint")
    path = out / "bc.pt"
    with TemporaryDirectory(dir=out) as staging:
        validated = policy.save_actor(Path(staging) / "bc.pt", actor, stage="metric_stack_physical_bc",
                                      parent_sha256=signature, **sources)
        payload = torch.load(validated, map_location="cpu", weights_only=True)
        payload["supervision_protocol_sha256"] = protocol_hash
        _atomic_torch_save(payload, path)
    write_json(out / "fit.json", dict(method=METHOD, actor_sha256=digest(path), weights_sha256=actor_hash(actor),
               zero_sha256=zero_hash, parent_sha256=signature, parent_weights_sha256=initial_weights,
               protocol_sha256=protocol_hash, optimizer_updates=args.updates, before=before, after=after))
    return path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=PROJECT_ROOT)
    p.add_argument("--bc", type=Path, required=True)
    p.add_argument("--probe", type=Path, nargs="+", required=True, help="Completed training-domain teacher handoff directories")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--exclude-protocol", type=Path, action="append", default=[])
    p.add_argument("--replay-parent-features", action="store_true", help="Also preserve parent outputs on its registered training cache")
    p.add_argument("--updates", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--seed", type=int, default=419)
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    print(run(p.parse_args(argv)), flush=True)


if __name__ == "__main__":
    main()
