"""Read audited same-exposure front RGB labels and score per-frame predictions."""
from dataclasses import dataclass
import json
from pathlib import Path, PureWindowsPath

import numpy as np
import torch

from embodied_project.strategies.control.contract import IMAGE_HW
from embodied_project.policy.artifacts import digest
from embodied_project.strategies.metric_contact.front_visibility import evidence
from embodied_project.strategies.structured.geometry import OBJECTS


@dataclass
class FrontData:
    rgb: np.ndarray
    masks: np.ndarray
    xy: np.ndarray
    valid: np.ndarray
    clear: np.ndarray
    hidden: np.ndarray
    seed: np.ndarray
    task: np.ndarray
    source: np.ndarray
    strength: np.ndarray

    def batch(self, ids, device):
        return tuple(torch.from_numpy(x[ids]).to(device) for x in (
            self.rgb, self.masks, self.xy, self.valid, self.clear))


def read_data(paths, split):
    scenes = set()
    collected = []
    for path in paths:
        with np.load(path, allow_pickle=False) as shard:
            if str(shard["split"].item()) != split:
                raise ValueError(f"Split mismatch in {path}")
            seeds = shard["seed"]
            if not len(seeds) or not (seeds == seeds[0]).all() or int(seeds[0]) in scenes:
                raise ValueError(f"Repeated or inconsistent scene in {path}")
            scenes.add(int(seeds[0]))
            task = str(shard["task"].item())
            colors = tuple(shard["colors"].tolist())
            if colors != (("red",) if task == "lift" else tuple(OBJECTS)):
                raise ValueError(f"Wrong task/color labels in {path}")
            rgb = shard["front"]
            n, c = len(rgb), len(colors)
            h, w = IMAGE_HW
            if rgb.dtype != np.uint8 or rgb.shape != (n, 3, h, w):
                raise ValueError(f"Invalid RGB shape or dtype in {path}")
            mask = np.unpackbits(shard["front_mask_bits"], axis=-1, count=w)
            visible = shard["front_visible"]
            if not np.array_equal(mask.any(axis=(-1, -2)), visible):
                raise ValueError(f"Mask and visibility disagree in {path}")
            hidden, _, clear = evidence(visible, shard["front_area_px"])
            xy = shard["front_xy"]
            if xy.shape != (n, c, 2) or not np.isfinite(xy).all():
                raise ValueError(f"Invalid tabletop XY in {path}")
            # A half-resolution label retains the fraction of covered pixels in each 2x2 cell.
            mask = mask.reshape(n, c, h//2, 2, w//2, 2).sum(axis=(3, 5), dtype=np.uint8)
            def pad_colors(array):
                shape = (n, len(OBJECTS), *array.shape[2:])
                padded = np.zeros(shape, dtype=array.dtype)
                padded[:, :c] = array
                return padded
            if "occlusion_source" in shard:
                source = shard["occlusion_source"].astype("U24")
            else:
                source = np.full(n, shard["roll_in"].item(), dtype="U24")
            collected.append((rgb, pad_colors(mask), pad_colors(xy), pad_colors(np.ones((n, c), bool)),
                              pad_colors(clear), pad_colors(hidden), seeds, np.full(n, task, dtype="U8"),
                              source, shard["strength"]))
    if not collected:
        raise ValueError(f"Empty {split} split")
    return FrontData(*(np.concatenate(column) for column in zip(*collected, strict=True)))


def audited_paths(receipts, split):
    paths = []
    for receipt in receipts:
        receipt = Path(receipt)
        report = json.loads(receipt.read_bytes())
        if not report["complete"] or report["issues"]:
            raise ValueError(f"Label audit failed in {receipt}")
        for row in report["shards"]:
            if row["split"] != split:
                continue
            path = Path(row["path"])
            if not path.is_file():
                # A copied task folder still has data-source/split/scene.npz beside its audit directory.
                relative = PureWindowsPath(row["path"]).parts[-3:]
                path = receipt.parent.parent.joinpath(*relative)
            if not path.is_file() or digest(path) != row["sha256"]:
                raise ValueError(f"Missing or changed audited scene {row['path']} in {receipt}")
            paths.append(path)
    return paths


def measurements(data, scores, xy, intersection, union, selector):
    groups = []
    for task in np.unique(data.task[selector]):
        for i, color in enumerate(OBJECTS):
            group = selector & (data.task == task) & data.valid[:, i]
            if not group.any():
                continue
            clear = group & data.clear[:, i]
            hidden = group & data.hidden[:, i]
            partial = group & ~clear & ~hidden
            returned = scores[:, i] >= 0.5
            error = np.linalg.norm(xy[:, i]-data.xy[:, i], axis=1)*1000
            good = clear & returned
            total_union = union[group, i].sum()
            groups.append(dict(task=str(task), color=color, scenes=int(len(np.unique(data.seed[group]))),
                clear=int(clear.sum()), clear_returned=int(good.sum()), within10=int((good & (error <= 10)).sum()),
                hidden=int(hidden.sum()), hidden_returned=int((hidden & returned).sum()),
                partial=int(partial.sum()), partial_returned=int((partial & returned).sum()),
                returned_p90_mm=float(np.percentile(error[good], 90)) if good.any() else None,
                all_clear_p90_mm=float(np.percentile(error[clear], 90)) if clear.any() else None,
                mask_iou=float(intersection[group, i].sum()/total_union) if total_union else None))
    return groups


@torch.inference_mode()
def predictions(model, data, batch_size, device):
    """Keep per-exposure predictions available for paired model comparisons."""
    model.eval()
    scores, xy, intersections, unions = [], [], [], []
    for start in range(0, len(data.rgb), batch_size):
        sl = slice(start, start+batch_size)
        out = model(torch.from_numpy(data.rgb[sl]).to(device))
        scores.append(out.visibility.sigmoid().cpu().numpy())
        xy.append(out.xy.cpu().numpy())
        masks = out.masks.cpu().numpy() >= 0
        truth = data.masks[sl] >= 2
        intersections.append((truth & masks).sum(axis=(-1, -2)))
        unions.append((truth | masks).sum(axis=(-1, -2)))
    return tuple(np.concatenate(a) for a in (scores, xy, intersections, unions))


def evaluate(model, data, batch_size, device, detail=False):
    values = predictions(model, data, batch_size, device)
    select = np.ones(len(data.rgb), bool)
    groups = measurements(data, *values, select)
    metrics = []
    for row in groups:
        if row["clear"]:
            metrics.append(row["within10"]/row["clear"])
        if row["hidden"]:
            metrics.append(1-row["hidden_returned"]/row["hidden"])
    report = dict(frames=len(select), scenes=int(len(np.unique(data.seed))), groups=groups,
                  selection=float(np.mean(metrics)))
    if detail:
        source = np.where(np.char.startswith(data.source, "prop_"), "prop", data.source)
        report["by_source"] = {str(s): measurements(data, *values, source == s) for s in np.unique(source)}
        report["by_strength"] = {str(round(float(s), 2)): measurements(data, *values, data.strength == s)
                                 for s in np.unique(data.strength)}
    return report
