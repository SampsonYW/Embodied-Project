"""Train the shared front camera network directly from labelled RGB, with scene-disjoint selection."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from embodied_project.artifacts import digest
from embodied_project.rig import CUBE_HALF_SIZE_M
from embodied_project.policy.recurrent import select_device
from embodied_project.perception.detector.features import OBJECTS
from embodied_project.workspace import write_json
from embodied_project.training.vision.front_labels import audited_paths, evaluate, read_data
from embodied_project.perception.supervised_front import FORMAT, THRESHOLD, SupervisedFront, load_front


POSITION_HUBER_M = 0.005
POSITION_LOSS_UNIT_M = 2 * CUBE_HALF_SIZE_M


def objective(out, masks, xy, valid, clear, pixel_weight, visible_weight):
    target = masks.float()/4
    known = valid[:, :, None, None]
    pixel_bce = F.binary_cross_entropy_with_logits(out.masks, target, pos_weight=pixel_weight, reduction="none")
    pixel_bce = (pixel_bce*known).sum()/(valid.sum()*target.shape[-2]*target.shape[-1])
    estimated = out.masks.sigmoid()*known
    intersection = (estimated*target).sum((0, 2, 3))
    total = (estimated+target).sum((0, 2, 3))
    dice = (1-(2*intersection+1)/(total+1))[valid.any(0)].mean()
    visibility = F.binary_cross_entropy_with_logits(out.visibility, clear.float(), reduction="none")
    weights = torch.where(clear, visible_weight[1], visible_weight[0])*valid
    visibility = (visibility*weights).sum()/weights.sum()
    # XY is measured in world metres. A given physical error has the same cost on either axis.
    position = F.smooth_l1_loss(out.xy, xy, beta=POSITION_HUBER_M, reduction="none") / POSITION_LOSS_UNIT_M
    position = (position*clear[:, :, None]).sum()/(2*clear.sum()).clamp_min(1)
    return pixel_bce+dice+visibility+position


def checkpoint(path, payload):
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as tmp:
        stage = Path(tmp.name)
    try:
        torch.save(payload, stage)
        stage.replace(path)
    finally:
        stage.unlink(missing_ok=True)


def initialize_model(source, splits, device, *, transfer):
    """Keep the parent's coordinate decoder and check roles of any reused trajectories."""
    parent_splits = json.loads((source.parent/"split_seeds.json").read_bytes())
    if transfer:
        if (set(parent_splits["training"]) & set(splits["validation"])
                or set(parent_splits["validation"]) & set(splits["training"])):
            raise ValueError("Transfer would put a layout on both sides of the training/validation boundary")
    elif parent_splits != splits:
        raise ValueError("Warm-start checkpoint must use the same training and validation layouts")
    return load_front(source, device)


def run(args):
    if args.epochs < 1 or args.batch_size < 1 or args.threads < 1 or args.lr <= 0:
        raise ValueError("Epochs, batch size and threads must be positive")
    destination = args.output
    destination.mkdir(exist_ok=True, parents=True)
    if (destination/"history.jsonl").exists():
        raise ValueError(f"Choose a new training output directory: {destination}")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = select_device(args.device)
    rng = np.random.default_rng(args.seed)
    train, val = (read_data(audited_paths(args.audit, split), split) for split in ("training", "validation"))
    fit_ids, val_ids = (np.unique(d.seed).tolist() for d in (train, val))
    if set(fit_ids) & set(val_ids):
        raise ValueError("A layout crosses the training/validation boundary")
    start_epoch = 0
    transfer = getattr(args, "initialize_from", None)
    source = args.warm_start or transfer
    splits = dict(training=fit_ids, validation=val_ids)
    model = initialize_model(source, splits, device, transfer=bool(transfer)) if source else SupervisedFront()
    if args.warm_start:
        start_epoch = torch.load(args.warm_start, map_location="cpu", weights_only=True)["epoch"]
    model = model.to(device, memory_format=torch.channels_last)
    if not source:
        locations = train.xy[train.clear]
        model.xy_center.copy_(torch.as_tensor(locations.mean(0), device=device))
        model.xy_scale.copy_(torch.as_tensor(locations.std(0).clip(1e-4), device=device))
    model.supported_colors = tuple(c for c, annotated in zip(OBJECTS, train.valid.any(0), strict=True) if annotated)
    fit_tasks = np.unique(train.task).tolist()
    positives = int(train.clear.sum())
    negatives = int(train.valid.sum())-positives
    if not positives or not negatives:
        raise ValueError("Visibility requires positive and negative annotations")
    pos_pixels = train.masks.sum(dtype=np.float64)/4
    pixels = int(train.valid.sum())*np.prod(train.masks.shape[-2:])
    pixel_weight = torch.tensor(float(np.sqrt((pixels-pos_pixels)/pos_pixels)), device=device)
    visible_weight = torch.tensor([(positives+negatives)/(2*negatives),
                                   (positives+negatives)/(2*positives)], device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr/12)
    initialization = "pretrained supervised weights" if transfer else "prior supervised weights" if args.warm_start else "random"
    config = dict(format=FORMAT, seed=args.seed, initialization=initialization,
                  initial_checkpoint_sha256=digest(source) if source else None,
                  initial_epoch=start_epoch, device=str(device), epochs=args.epochs,
                  learning_rate=args.lr, batch_size=args.batch_size, input="single front RGB; no task ID or robot state",
                  trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  shared_threshold=THRESHOLD, fit_tasks=fit_tasks, supported_colors=list(model.supported_colors),
                  audits=[str(p) for p in args.audit],
                  selection="mean across task/colors of returned within 10mm among clear and withheld among fully hidden",
                  training_layouts=len(fit_ids), validation_layouts=len(val_ids),
                  training_frames=len(train.rgb), validation_frames=len(val.rgb),
                  loss="foreground BCE and Dice, class-balanced visibility BCE, clear-only XY Huber in metres",
                  position_huber_m=POSITION_HUBER_M, position_loss_unit_m=POSITION_LOSS_UNIT_M)
    write_json(destination/"config.json", config)
    write_json(destination/"split_seeds.json", splits)
    print(json.dumps(config), flush=True)
    best = -1.
    best_epoch = start_epoch

    def save_best(row):
        checkpoint(destination/"best.pt", dict(format=FORMAT, colors=list(OBJECTS), threshold=THRESHOLD,
                   supported_colors=list(model.supported_colors), fit_tasks=fit_tasks, network=model.state_dict(),
                   epoch=row["epoch"], selection=row["validation"]["selection"]))
        write_json(destination/"best_validation.json", row)

    if args.warm_start:
        parent_best = json.loads((args.warm_start.parent/"best_validation.json").read_bytes())
        if parent_best["epoch"] != start_epoch:
            raise ValueError("The warm-start selection receipt and checkpoint disagree")
        best = parent_best["validation"]["selection"]
        save_best(parent_best)
    elif transfer:
        initial = dict(epoch=0, validation=evaluate(model, val, args.batch_size, device))
        best = initial["validation"]["selection"]
        save_best(initial)
        write_json(destination/"initial_validation.json", initial)
    for epoch in range(start_epoch+1, start_epoch+args.epochs+1):
        model.train()
        start = monotonic()
        order = rng.permutation(len(train.rgb))
        losses = []
        for j in range(0, len(order), args.batch_size):
            rgb, masks, xy, valid, clear = train.batch(order[j:j+args.batch_size], device)
            pred = model(rgb.contiguous(memory_format=torch.channels_last))
            loss = objective(pred, masks, xy, valid, clear, pixel_weight, visible_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        val_metrics = evaluate(model, val, args.batch_size, device)
        row = dict(epoch=epoch, training_loss=float(torch.stack(losses).mean()), seconds=round(monotonic()-start, 2),
                   lr=optimizer.param_groups[0]["lr"], validation=val_metrics)
        if not np.isfinite(row["training_loss"]):
            raise ValueError("Nonfinite training loss")
        with (destination/"history.jsonl").open("a", encoding="utf8") as log:
            log.write(json.dumps(row)+"\n")
        if val_metrics["selection"] > best:
            best, best_epoch = val_metrics["selection"], epoch
            save_best(row)
        print(json.dumps(dict(epoch=epoch, seconds=row["seconds"], loss=row["training_loss"],
                              validation=val_metrics["selection"], best_epoch=best_epoch)), flush=True)
        schedule.step()
    write_json(destination/"summary.json", dict(completed_epochs=args.epochs, last_epoch=epoch, best_epoch=best_epoch,
                                               best_validation=best, weights="best.pt"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--lr", type=float, default=.0015)
    parser.add_argument("--seed", type=int, default=1141)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--warm-start", type=Path, help="Continue a selected checkpoint on the same training and validation layouts")
    initialization.add_argument("--initialize-from", type=Path, help="Transfer supervised weights and evaluate them on this validation split before fine-tuning")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
