"""Verified terminal-RL checkpoint and optimizer handoff between fresh layout segments."""

import json
from pathlib import Path

import torch

from embodied_project.artifacts import digest
from embodied_project.controllers.stage_feedback import same_recorded_controls
from embodied_project.training.weights import _atomic_torch_save, actor_hash
from embodied_project.training.reinforcement.objective import ALGORITHM


COUNTERS = ("environment_steps", "episodes", "successes", "optimizer_updates", "actor_decisions")


def training_domains(config):
    own = (config["seed_start"], config["seed_span"])
    domains = {tuple(pair) for pair in config["training_seed_domains"]}
    if own not in domains or any(len(d) != 2 or any(type(x) is not int for x in d) or d[0] < 0 or d[1] < 1 for d in domains):
        raise ValueError("Invalid or missing training seed domain in previous run")
    ordered = sorted(domains)
    if any(a + span > b for (a, span), (b, _) in zip(ordered, ordered[1:])):
        raise ValueError("Previous segment's recorded training domains overlap")
    ancestor = config.get("continuation") or {}
    if not set(map(tuple, ancestor.get("training_seed_domains", []))).issubset(domains - {own}):
        raise ValueError("Previous run omitted an ancestor training seed domain")
    return domains


def previous_segment(folder, bc_sha, protocol_sha, reference, device, *, policy, fingerprints, adam_format):
    """Open only a completed run and validate its actor, original BC and training state."""
    folder = Path(folder)
    config_path, summary_path = folder/"config.json", folder/"summary.json"
    cfg, summary = (json.loads(p.read_bytes()) for p in (config_path, summary_path))
    config_sha = digest(config_path)
    task = reference["task"]
    if (summary["config_sha256"] != config_sha or summary["algorithm"] != ALGORITHM or
            summary.get("task", task) != task or cfg["algorithm"] != ALGORITHM or cfg["stage"] != ALGORITHM or
            cfg["task"] != task or cfg["action_contract"] != policy.FORMAT or cfg["source_bc_sha256"] != bc_sha or
            cfg["bc_protocol_sha256"] != protocol_sha):
        raise ValueError("Previous final summary, task policy contract or source BC disagrees")
    final = summary["checkpoints"]["final"]
    path = folder/final["file"]
    if digest(path) != final["artifact_sha256"]:
        raise ValueError("Previous final actor differs from its published checksum")
    actor, saved = policy.load_actor(path, task=task, device=device)
    parent = cfg.get("initial_actor_sha256", bc_sha)
    ancestor = cfg.get("continuation") or {}
    if (parent != ancestor.get("final_actor_sha256", bc_sha) or saved.get("parent_sha256") != parent or
            saved["stage"] != ALGORITHM or actor_hash(actor) != final["weights_sha256"] or
            any(source.get(k) != reference.get(k) for source in (cfg, saved) for k in fingerprints) or
            any(not same_recorded_controls(reference, source) for source in (cfg, saved))):
        raise ValueError("Previous final actor weights, frozen sources, stage controls or parent differ")
    lifetime = final["lifetime"]
    if (any(lifetime[k] != summary.get("lifetime", summary)[k] or type(lifetime[k]) is not int or lifetime[k] < 0
            for k in COUNTERS) or lifetime["successes"] > lifetime["episodes"]):
        raise ValueError("Previous final counters disagree with its published summary")
    adam = summary.get("optimizer_state")
    if cfg.get("optimizer_state_format") is not None and (cfg["optimizer_state_format"] != adam_format or not adam):
        raise ValueError("Previous run requires its published final Adam state")
    state = None
    if adam is not None:
        adam_path = folder/adam["file"]
        if adam["format"] != adam_format or digest(adam_path) != adam["sha256"]:
            raise ValueError("Previous Adam state differs from its published checksum")
        payload = torch.load(adam_path, map_location="cpu", weights_only=True)
        if (payload["format"] != adam_format or payload["actor_artifact_sha256"] != final["artifact_sha256"] or
                payload["actor_weights_sha256"] != final["weights_sha256"] or payload["config_sha256"] != config_sha or
                payload["source_bc_sha256"] != bc_sha or payload["lifetime"] != lifetime):
            raise ValueError("Previous Adam state belongs to a different actor or training segment")
        state = payload["optimizer"]
    domains = training_domains(cfg)
    lineage = dict(directory=str(folder), summary_sha256=digest(summary_path), config_sha256=config_sha,
                   final_actor=str(path), final_actor_sha256=final["artifact_sha256"], final_weights_sha256=final["weights_sha256"],
                   optimizer_initialization="restored_adam" if adam else "fresh_adam_from_legacy_final",
                   optimizer_state_sha256=adam["sha256"] if adam else None, lifetime=lifetime,
                   training_seed_domains=sorted(domains))
    return actor, state, domains, lineage


def save_optimizer(folder, optimizer, adam_format, final, bc_sha, config_sha, lifetime):
    path = folder/"optimizer-final.pt"
    _atomic_torch_save(dict(format=adam_format, config_sha256=config_sha, actor_artifact_sha256=final["artifact_sha256"],
                            actor_weights_sha256=final["weights_sha256"], source_bc_sha256=bc_sha,
                            lifetime=lifetime, optimizer=optimizer.state_dict()), path)
    return dict(file=path.name, sha256=digest(path), format=adam_format)
