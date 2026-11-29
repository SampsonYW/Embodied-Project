"""Fit a task controller on causally aligned demonstrations with a frozen detector."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import json

import numpy as np
import torch
from torch.nn import functional as F

from embodied_project.data.adapters import JointCalibration
from embodied_project.data.eai import split_episodes
from embodied_project.policy.artifacts import digest
from embodied_project.workspace import write_json
from ..control.contract import Contract
from ..control.demonstrations import read_episode
from ..control.recurrent import select_device
from .actor import ObjectActor
from .artifacts import save_actor
from .vision import load_detector


def cache_split(dataset, ids, contract, calibration, detector, options, stopped):
    if stopped():
        return None
    features, proprio, actions, starts = [], [], [], []
    offset = 0
    readers = min(len(ids), options["prefetch_episodes"])
    remaining = iter(ids)
    with ThreadPoolExecutor(max_workers=readers) as pool:
        def submit(ident):
            return pool.submit(read_episode, dataset, ident, contract, calibration,
                               max_frames=options["frames_per_episode"] or None)
        pending = deque(submit(i) for i in islice(remaining, readers))
        while pending:
            if stopped():
                return None
            clip = pending.popleft().result()
            ident = next(remaining, None)
            if ident is not None:
                pending.append(submit(ident))
            features.append(detector.measure(clip.images, batch_size=options["vision_batch_size"]))
            proprio.append(clip.proprio)
            actions.append(clip.actions)
            starts.append(np.full(len(clip.actions), offset))
            offset += len(clip.actions)
    return tuple(np.concatenate(parts) for parts in (features, proprio, actions, starts))


def batch_loss(actor, cache, ids, device):
    features, proprio, actions, starts = cache
    steps = np.maximum(starts[ids, None], ids[:, None] + np.arange(1-actor.contract.history, 1))
    objects, angles, target = (torch.as_tensor(a, device=device) for a in
                               (features[steps], proprio[steps], actions[ids]))
    return F.smooth_l1_loss(actor(objects, angles), target)


def train(context, options):
    torch.manual_seed(context.seed)
    rng = np.random.default_rng(context.seed)
    device = select_device(options["device"])
    dataset = context.open_dataset()
    contract = Contract.nominal(context.task, history=options["history"], max_delta_rad=options["max_delta_rad"])
    split = split_episodes(dataset.episodes, context.seed)
    count = options["episodes_per_split"] or None
    used = {key: list(split[key][:count]) for key in ("train", "validation")}
    write_json(context.directory / "split.json", {**split, "used": used})
    artifacts = {"split": "split.json"}
    calibration, calibration_info = None, {}
    if options.get("calibration"):
        path = context.root / options["calibration"]
        calibration = JointCalibration.from_file(path, contract.layout)
        calibration_info = {"file": options["calibration"], "sha256": digest(path),
                            "status": json.loads(path.read_bytes()).get("calibration_status", "user supplied")}
    vision_path = context.root / options["vision"]
    vision_hash = digest(vision_path)
    detector = load_detector(vision_path, device)
    context.record_metadata(contract=contract.manifest(), device=str(device), vision_sha256=vision_hash,
                            calibration=calibration_info)
    train_data = cache_split(dataset, used["train"], contract, calibration, detector, options, context.stop_requested)
    if train_data is None or context.stop_requested():
        return artifacts
    validation = cache_split(dataset, used["validation"], contract, calibration, detector, options, context.stop_requested)
    if validation is None:
        return artifacts
    del detector
    context.record_metadata(train_frames=len(train_data[2]), validation_frames=len(validation[2]))
    actor = ObjectActor(contract).to(device)
    optimizer = torch.optim.AdamW(actor.parameters(), lr=options["learning_rate"])
    updates, best, size = 0, float("inf"), options["batch_size"]
    for epoch in range(1, options["epochs"]+1):
        actor.train()
        order = rng.permutation(len(train_data[2]))
        total = 0.
        for start in range(0, len(order), size):
            if context.stop_requested():
                return artifacts
            ids = order[start:start+size]
            loss = batch_loss(actor, train_data, ids, device)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.)
            optimizer.step()
            total += loss.item() * len(ids)
            updates += 1
        actor.eval()
        with torch.no_grad():
            ids = np.arange(len(validation[2]))
            losses = [batch_loss(actor, validation, ids[start:start+size], device).item() * len(ids[start:start+size])
                      for start in range(0, len(ids), size)]
            score = sum(losses) / len(ids)
        if score < best:
            best = score
            save_actor(actor, context.directory / "actor.pt", vision_sha256=vision_hash, stage="imitation")
            artifacts["actor"] = "actor.pt"
        context.report(updates, epoch=epoch, train_loss=total/len(order), validation_loss=score)
    return artifacts
