"""Fit the shared multi-camera detector using renderer masks and held-out scenes."""
from contextlib import closing
import json

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from embodied_project.data import open_dataset
from embodied_project.workspace import write_json
from ..control import COURSE_TASKS
from ..control.contract import rgb_views
from ..control.recurrent import select_device
from .geometry import OBJECTS
from .vision import CubeDetector, load_detector, save_detector
from .vision_data import collect


def segmentation_loss(logits, labels, weights):
    ce = F.cross_entropy(logits, labels, weight=weights)
    target = F.one_hot(labels, len(OBJECTS) + 1).permute(0, 3, 1, 2)[:, 1:]
    probs = logits.softmax(1)[:, 1:]
    dims = (0, 2, 3)
    dice = (2 * (target * probs).sum(dims) + 1) / ((target + probs).sum(dims) + 1)
    return ce + 1 - dice.mean()


@torch.inference_mode()
def validate(model, data, size, device):
    images, labels, views = data
    counts = {camera: np.zeros((3, len(OBJECTS))) for camera in np.unique(views)}
    model.eval()
    for start in range(0, len(images), size):
        prob, predicted = model(torch.as_tensor(images[start:start+size], device=device)).softmax(1).max(1)
        predicted = predicted.masked_fill(prob < 0.5, 0).cpu().numpy()
        for camera, values in counts.items():
            selected = views[start:start+size] == camera
            for i in range(len(OBJECTS)):
                truth, found = labels[start:start+size][selected] == i+1, predicted[selected] == i+1
                values[0, i] += (truth & found).sum()
                values[1, i] += (truth | found).sum()
                values[2, i] += truth.any(axis=(1, 2)).sum()
    def mean_iou(values):
        intersection, union = values[:2]
        valid = union > 0
        return float(np.mean(intersection[valid] / union[valid])) if valid.any() else 0.
    return {"validation_iou": mean_iou(sum(counts.values())),
            **{f"{cam}_visible_objects": int(values[2].sum()) for cam, values in counts.items()},
            **{f"{cam}_iou": mean_iou(values) for cam, values in counts.items() if values[1].any()}}


def real_centers(model, root, datasets, annotation_path, tasks):
    annotations = json.loads(annotation_path.read_text(encoding="utf-8"))
    rows = []
    for task in tasks:
        data = open_dataset(root / datasets / task, task=task)
        for ident, points in annotations["episodes"][task].items():
            with closing(data.video_frames(int(ident), "front", start_frame=annotations["frame"])) as frames:
                image = next(frames)
            prediction = model.measure(rgb_views(("front",), {"front": image}))[0]
            for name, xy in points.items():
                slot = prediction[OBJECTS.index(name)]
                center = (slot[:2] + 1) * (np.array(image.shape[1::-1]) - 1) / 2
                rows.append({"task": task, "episode": int(ident), "object": name,
                             "error_px": float(np.linalg.norm(center - xy)) if slot[-1] > 0 else None})
    return rows


def train(context, options):
    torch.manual_seed(context.seed)
    rng = np.random.default_rng(context.seed)
    cv2.setNumThreads(1)
    device = select_device(options["device"])
    tasks = COURSE_TASKS if options["scope"] == "all" else (context.task,)
    count = options["scenes_per_task"]
    seeds = rng.choice(2**30, count + options["validation_scenes"], replace=False)
    split = {"train": seeds[:count].tolist(), "validation": seeds[count:].tolist(), "tasks": list(tasks)}
    write_json(context.directory / "scenes.json", split)
    artifacts = {"scenes": "scenes.json"}
    path = context.root / options["backbone_weights"] if options.get("backbone_weights") else None
    imagenet = options["backbone"] == "imagenet"
    if imagenet and path is None:
        cached = context.root / "outputs/pretrained/resnet18-f37072fd.pth"
        path = cached if cached.is_file() else None
    detector = CubeDetector(path, imagenet=imagenet).to(device)
    train_data = collect(tasks, split["train"], options, context.stop_requested)
    valid_data = collect(tasks, split["validation"], options, context.stop_requested)
    if train_data is None or valid_data is None:
        return artifacts
    images, labels, _ = train_data
    counts = np.bincount(labels.ravel(), minlength=len(OBJECTS)+1)
    weights = np.sqrt(counts.max() / np.maximum(counts, 1)).clip(1, 30)
    weights = torch.as_tensor(weights, device=device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(detector.parameters(), lr=options["learning_rate"])
    context.record_metadata(tasks=list(tasks), train_views=len(images), validation_views=len(valid_data[0]),
                            label_source="synchronized SAPIEN entity masks", device=str(device))
    updates, best, size = 0, -1., options["batch_size"]
    for epoch in range(1, options["epochs"]+1):
        detector.train()
        order = rng.permutation(len(images))
        total = 0.
        for start in range(0, len(images), size):
            if context.stop_requested():
                return artifacts
            ids = order[start:start+size]
            logits = detector(torch.as_tensor(images[ids], device=device))
            loss = segmentation_loss(logits, torch.as_tensor(labels[ids], device=device, dtype=torch.long), weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(ids)
            updates += 1
        metrics = validate(detector, valid_data, size, device)
        if metrics["validation_iou"] > best:
            best = metrics["validation_iou"]
            save_detector(detector, context.directory / "vision.pt")
            artifacts["vision"] = "vision.pt"
        context.report(updates, epoch=epoch, loss=total/len(images), **metrics)
    if options.get("real_centers") and not context.stop_requested():
        best_model = load_detector(context.directory / "vision.pt", device)
        rows = real_centers(best_model, context.root, options["real_datasets"], context.root / options["real_centers"], tasks)
        write_json(context.directory / "real-centers.json", rows)
        artifacts["real_centers"] = "real-centers.json"
        context.report(updates, real_points=len(rows), real_within_10px=float(np.mean([
            row["error_px"] is not None and row["error_px"] <= 10 for row in rows])))
    return artifacts
