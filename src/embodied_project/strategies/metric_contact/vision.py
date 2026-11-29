"""RGB-only metric sensing, with a self-verifying visual bundle for each task."""
import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control.contract import IMAGE_HW, rgb_batch
from embodied_project.strategies.control.recurrent import select_device
from embodied_project.strategies.grasp_vision import model as lift_vision
from embodied_project.strategies.grasp_vision.model import GRID_HW, SpatialReadout, ViewFeatures
from embodied_project.strategies.structured.geometry import OBJECTS
from embodied_project.strategies.structured.vision import CubeDetector
from embodied_project.workspace import PROJECT_ROOT, write_json


FORMAT = "metric_contact_task_vision_v1"
BUNDLE_FORMAT = "metric_contact_vision_bundle_v1"
CONTROL_FORMAT = "metric_contact_selected_front_wrist_v1"
ARM_COLORS = {"lift": {"right": ("red",)}, "stack": {"right": ("red", "green")},
              "sort": {"left": ("green",), "right": ("red",)}}
SCHEMA = {"front": "RGB uint8 HWC to cube center XY in world/table metres",
          "wrist": "active wrist RGB uint8 HWC and six measured joint radians",
          "relative": "cube center minus midpoint of two finger pads, in fixed gripper_link axes, metres",
          "visible": "probability that the object is visible in this wrist view",
          "image_hw": list(IMAGE_HW), "head_colors": "native detector classes on unmodified input RGB"}


def task_colors(task):
    if task not in ARM_COLORS:
        raise ValueError(f"Unknown metric vision task: {task}")
    return ("red",) if task == "lift" else OBJECTS


class EncodedView(NamedTuple):
    context: torch.Tensor
    masks: torch.Tensor
    moments: torch.Tensor

    def channel(self, index):
        return ViewFeatures(torch.cat((self.context, self.masks[:, index:index + 1]), 1), self.moments[:, index])


class MetricReadout(nn.Module):
    def __init__(self, wrist=False):
        super().__init__()
        self.network = SpatialReadout(6 if wrist else 0, 4 if wrist else 2)
        dims = 3 if wrist else 2
        self.register_buffer("center", torch.zeros(dims))
        self.register_buffer("scale", torch.full((dims,), .05))

    def forward(self, view, q=None):
        raw = self.network(view, None if q is None else q / torch.pi)
        position = self.center + self.scale * raw[:, :len(self.center)]
        return position if q is None else (position, raw[:, 3])


class TaskVision(nn.Module):
    """One canonical semantic encoder per view, independent metric heads per object and arm."""
    def __init__(self, task, detector=None):
        super().__init__()
        self.task = task
        self.colors = task_colors(task)
        self.detector = CubeDetector() if detector is None else detector
        self.detector.requires_grad_(False).eval()
        self.front_heads = nn.ModuleDict({color: MetricReadout() for color in self.colors})
        self.wrist_heads = nn.ModuleDict({arm: nn.ModuleDict({color: MetricReadout(True) for color in colors})
                                          for arm, colors in ARM_COLORS[task].items()})
        h, w = IMAGE_HW
        y, x = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
        self.register_buffer("pixel_xy", torch.stack((x, y)), persistent=False)

    def train(self, mode=True):
        super().train(mode)
        self.detector.eval()
        return self

    @torch.no_grad()
    def encode_rgb(self, rgb):
        if rgb.ndim != 4 or tuple(rgb.shape[1:]) != (3, *IMAGE_HW) or rgb.dtype != torch.uint8:
            raise ValueError("Expected matching RGB uint8 [B,3,96,128]")
        d = self.detector
        normalized = (rgb.to(self.pixel_xy.device).float().div(255) - d.mean) / d.std
        early = d.stem(normalized)
        fine = d.fine(early)
        coarse = d.coarse(fine)
        def resize(value, size):
            return F.interpolate(value, size=size, mode="bilinear", align_corners=False)
        whole = torch.cat((early, resize(fine, early.shape[-2:]), resize(coarse, early.shape[-2:])), 1)
        probability = resize(d.head(whole), IMAGE_HW).float().softmax(1)
        masks = probability[:, [OBJECTS.index(c) + 1 for c in self.colors]]
        grid = torch.cat([F.adaptive_avg_pool2d(value, GRID_HW) for value in (fine, coarse, normalized)], 1)
        weight = masks.pow(4)
        weight = weight / weight.sum((-2, -1), keepdim=True).clamp_min(1e-12)
        xy = (weight[:, :, None] * self.pixel_xy).sum((-2, -1))
        centered = self.pixel_xy - xy[:, :, :, None, None]
        spread = (weight[:, :, None] * centered.square()).sum((-2, -1)).clamp_min(0).sqrt()
        covariance = (weight * centered[:, :, 0] * centered[:, :, 1]).sum((-2, -1))
        area = masks.square().mean((-2, -1)).sqrt()
        peak = masks.amax((-2, -1))
        stats = torch.cat((xy, spread, covariance[:, :, None], area[:, :, None], peak[:, :, None]), 2)
        return EncodedView(grid.half(), F.adaptive_avg_pool2d(masks, GRID_HW).half(), stats)

    def front(self, features, colors):
        return {c: self.front_heads[c](features.channel(self.colors.index(c))) for c in colors}

    def wrist(self, features, q, arm):
        return {c: self.wrist_heads[arm][c](features.channel(self.colors.index(c)), q)
                for c in ARM_COLORS[self.task][arm]}


def save_checkpoint(path, model, *, detector_sha256, split_seeds, epoch, validation):
    path = Path(path)
    payload = dict(format=FORMAT, task=model.task, schema=SCHEMA, network=model.state_dict(),
                   detector_sha256=detector_sha256, split_seeds=split_seeds, epoch=epoch, validation=validation)
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as stream:
        pending = Path(stream.name)
    try:
        torch.save(payload, pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def _record_kind(record):
    if record.get("format") == lift_vision.FORMAT and record.get("schema") == lift_vision.SCHEMA:
        return "lift", lift_vision.FORMAT
    if record.get("format") == FORMAT and record.get("schema") == SCHEMA and record.get("task") in ARM_COLORS:
        return record["task"], FORMAT
    raise ValueError("Incompatible visual checkpoint geometry")


def write_bundle(root, checkpoint, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    checkpoint = (root / checkpoint).resolve()
    record = torch.load(checkpoint, map_location="cpu", weights_only=True)
    task, fmt = _record_kind(record)
    if checkpoint.is_relative_to(output.parent):
        anchor, target = "bundle", checkpoint.relative_to(output.parent)
    elif checkpoint.is_relative_to(root):
        anchor, target = "repo", checkpoint.relative_to(root)
    else:
        anchor, target = "bundle", Path(os.path.relpath(checkpoint, output.parent))
    bundle = dict(format=BUNDLE_FORMAT, task=task, schema=SCHEMA,
                  checkpoint=dict(format=fmt, relative_to=anchor, path=target.as_posix(), sha256=digest(checkpoint)),
                  outline_detector=dict(source="embedded_in_model", sha256=record["detector_sha256"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, bundle)
    return bundle


def _images(values):
    return torch.from_numpy(rgb_batch(values))


class MetricSensor:
    def __init__(self, root, bundle, device="cpu"):
        root = Path(root).resolve()
        self.root = root
        self.path = (root / bundle).resolve()
        self.bundle_sha256 = digest(self.path)
        spec = json.loads(self.path.read_text(encoding="utf-8"))
        if spec.get("format") != CONTROL_FORMAT and not (
                spec.get("format") == BUNDLE_FORMAT and spec.get("schema") == SCHEMA):
            raise ValueError("Incompatible metric sensor bundle")
        self.task = spec["task"]
        self.colors, self.arms = task_colors(self.task), tuple(ARM_COLORS[self.task])
        source = spec["checkpoint"]
        anchor = {"repo": root, "bundle": self.path.parent}.get(source["relative_to"])
        if anchor is None or Path(source["path"]).is_absolute():
            raise ValueError("A metric sensor dependency must be relative to its repo or bundle")
        path = (anchor / source["path"]).resolve()
        self.checkpoint_sha256 = digest(path)
        if self.checkpoint_sha256 != source["sha256"]:
            raise ValueError("Metric visual checkpoint SHA256 mismatch")
        record = torch.load(path, map_location="cpu", weights_only=True)
        task, kind = _record_kind(record)
        if (task, kind) != (self.task, source["format"]):
            raise ValueError("Visual checkpoint task or model format differs from bundle")
        self.outline_sha256 = record["detector_sha256"]
        if spec.get("outline_detector") != {"source": "embedded_in_model", "sha256": self.outline_sha256}:
            raise ValueError("Outline segmenter SHA256 differs from bundle")
        self.split_seeds = record["split_seeds"]
        self.legacy_lift = kind == lift_vision.FORMAT
        self.device = select_device(str(device))
        self.model = lift_vision.GraspVision() if self.legacy_lift else TaskVision(self.task)
        self.model.load_state_dict(record["network"])
        self.model.requires_grad_(False).to(self.device).eval()
        self.outline_detector = self.model.detector
        self.selected_front = None
        if spec["format"] == CONTROL_FORMAT:
            from embodied_project.perception.front_localizer import load_task_front

            front = spec["front"]
            manifest = root / front["path"]
            if digest(manifest) != front["sha256"]:
                raise ValueError("Selected front manifest SHA256 mismatch")
            self.selected_front = load_task_front(manifest, self.task, self.device, project_root=root)
            if self.selected_front.supported_colors != self.colors:
                raise ValueError(f"Front and wrist bundles disagree on {self.task} colors")
            split_path = self.path.parent / front["layout_ranges"]
            if digest(split_path) != front["layout_ranges_sha256"]:
                raise ValueError("Selected front layout receipt SHA256 mismatch")
            ranges = json.loads(split_path.read_bytes())
            for split in ("training", "validation"):
                used = set(self.split_seeds[split])
                for first, last in ranges[split]:
                    used.update(range(first, last + 1))
                if self.selected_front.calibrated is not None:
                    used.update(self.selected_front.calibrated.split_seeds[split])
                self.split_seeds[split] = sorted(used)

    @torch.inference_mode()
    def encode_views(self, images_HWC):
        return self.model.encode_rgb(_images(images_HWC).to(self.device))

    @torch.inference_mode()
    def front_encoded(self, features, colors):
        """Native XY of the frozen base, including inputs expected by its auxiliary heads."""
        colors = tuple(colors)
        if not set(colors).issubset(self.colors):
            raise ValueError(f"Unavailable colors {colors} in the {self.task} front view")
        if self.legacy_lift:
            return {"red": self.model.front_from_features(features)} if colors else {}
        return self.model.front(features, colors)

    @torch.inference_mode()
    def wrist_encoded(self, features, q_rad6, arm):
        if arm not in self.arms:
            raise ValueError(f"Unavailable {arm} wrist in {self.task}")
        q = torch.as_tensor(q_rad6, dtype=torch.float32, device=self.device)
        if q.shape != (len(features[0]), 6) or not torch.isfinite(q).all():
            raise ValueError("Expected finite [B,6] measured joints")
        if self.legacy_lift:
            result = {"red": self.model.wrist_from_features(features, q)}
        else:
            result = self.model.wrist(features, q, arm)
        return {c: (position, logit.sigmoid()) for c, (position, logit) in result.items()}

    @torch.inference_mode()
    def front_xy_batch(self, images, colors, *, encoded=None):
        """Control XY in metres. Two NaNs mark an abstention, independently for each exposure/color."""
        if self.selected_front is None:
            features = self.encode_views(images) if encoded is None else encoded
            return {c: v.cpu().numpy() for c, v in self.front_encoded(features, colors).items()}
        calibrated = self.selected_front.calibrated
        if encoded is not None and calibrated is not None and calibrated.base.checkpoint_sha256 == self.checkpoint_sha256:
            readings = calibrated.predict_encoded(encoded, colors)
        else:
            readings = self.selected_front.predict_batch(images, colors)
        output = {}
        for color, (xy, probability, accepted) in readings.items():
            if not np.isfinite(probability).all() or not np.isfinite(xy[accepted]).all():
                raise ValueError(f"Nonfinite selected front prediction for {color}")
            output[color] = np.where(accepted[:, None], xy, np.nan)
        return output

    def estimate_xy(self, rgb_HWC, colors):
        return {c: xy[0] for c, xy in self.front_xy_batch(np.asarray(rgb_HWC)[None], colors).items()}

    @torch.inference_mode()
    def measure_batch(self, fronts, wrists, q_rad6, arm):
        if arm not in self.arms:
            raise ValueError(f"Unavailable {arm} wrist in {self.task}")
        if len(fronts) != len(wrists):
            raise ValueError("Expected paired front/wrist images")
        front_xy = self.front_xy_batch(fronts, ARM_COLORS[self.task][arm])
        wrist = self.wrist_encoded(self.encode_views(wrists), q_rad6, arm)
        return {c: (front_xy[c], relative.cpu().numpy(), probability.cpu().numpy())
                for c, (relative, probability) in wrist.items()}

    def measure(self, front_rgb_HWC, wrist_rgb_HWC, q_rad6, arm):
        batch = self.measure_batch(np.asarray(front_rgb_HWC)[None], np.asarray(wrist_rgb_HWC)[None],
                                   np.asarray(q_rad6)[None], arm)
        return {c: (xy[0], rel[0], float(confidence[0])) for c, (xy, rel, confidence) in batch.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("bundle", "lift-bundle"))
    p.add_argument("--root", type=Path, default=PROJECT_ROOT)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(write_bundle(args.root, args.checkpoint, args.root / args.output)), flush=True)


if __name__ == "__main__":
    main()
