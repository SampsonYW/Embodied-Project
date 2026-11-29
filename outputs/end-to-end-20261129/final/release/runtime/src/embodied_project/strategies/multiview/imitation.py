"""Fit joint commands on demonstrations and select the actor on held-out episodes."""
import numpy as np
import torch
from torch.nn import functional as F

from embodied_project.data.adapters import JointCalibration
from embodied_project.workspace import write_json
from .contract import Contract
from .demonstrations import read_episode
from .model import Actor, save_actor, select_device


def action_loss(actor, batch, device):
    images, proprio, targets = (torch.as_tensor(array, device=device) for array in batch)
    return F.smooth_l1_loss(actor(images, proprio), targets)


@torch.no_grad()
def validation_loss(actor, dataset, ids, calibration, batch_size, device, stopped):
    actor.eval()
    total, count = 0., 0
    for episode_id in ids:
        if stopped():
            return None
        episode = read_episode(dataset, episode_id, actor.contract, calibration)
        ends = np.linspace(0, len(episode.actions) - 1, min(32, len(episode.actions)), dtype=int)
        for start in range(0, len(ends), batch_size):
            selected = ends[start:start + batch_size]
            batch = episode.windows(selected, actor.contract.history)
            total += len(selected) * action_loss(actor, batch, device).item()
            count += len(selected)
    return total / count


def train(context, options):
    from embodied_project.data.eai import split_episodes
    torch.manual_seed(context.seed)
    rng = np.random.default_rng(context.seed)
    device = select_device(options["device"])
    dataset = context.open_dataset()
    contract = Contract.nominal(context.task, history=options["history"], max_delta_rad=options["max_delta_rad"])
    split = split_episodes(dataset.episodes, context.seed)
    calibration = (JointCalibration.from_file(context.root / options["calibration"], contract.layout)
                   if options.get("calibration") else None)
    # Fail on absent real-device calibration or RGB before fetching pretrained parameters.
    first_id = split["train"][0]
    first_episode = read_episode(dataset, first_id, contract, calibration)
    actor = Actor(contract, imagenet=options["backbone"] == "imagenet").to(device)
    optimizer = torch.optim.AdamW(actor.parameters(), lr=options["learning_rate"])
    write_json(context.directory / "split.json", split)
    context.record_metadata(contract=contract.manifest(), device=str(device), backbone=options["backbone"])
    size = options["batch_size"]
    steps, best = 0, float("inf")
    artifacts = {"split": "split.json"}
    for epoch in range(1, options["epochs"] + 1):
        actor.train()
        total, count = 0., 0
        for i in rng.permutation(len(split["train"])):
            if context.stop_requested():
                return artifacts
            episode_id = split["train"][i]
            episode = (first_episode if episode_id == first_id and first_episode is not None
                       else read_episode(dataset, episode_id, contract, calibration))
            if episode_id == first_id:
                first_episode = None
            order = rng.permutation(len(episode.actions))
            for start in range(0, len(order), size):
                if context.stop_requested():
                    return artifacts
                ends = order[start:start + size]
                loss = action_loss(actor, episode.windows(ends, contract.history), device)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.)
                optimizer.step()
                total += loss.item() * len(ends)
                count += len(ends)
                steps += 1
        validation = validation_loss(actor, dataset, split["validation"], calibration, size, device, context.stop_requested)
        if validation is None:
            return artifacts
        if validation < best:
            best = validation
            save_actor(actor, context.directory / "actor.pt")
            artifacts["actor"] = "actor.pt"
        context.report(steps, epoch=epoch, train_loss=total / count, validation_loss=validation)
    return artifacts
