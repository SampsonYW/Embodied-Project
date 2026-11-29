"""Selective front-camera positioning on top of a frozen task-specific metric sensor."""
from copy import deepcopy
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from embodied_project.strategies.control.contract import IMAGE_HW
from embodied_project.strategies.control.recurrent import select_device
from embodied_project.strategies.grasp_vision.model import GRID_HW, RED_FEATURES


FORMAT = "metric_front_evidence_v1"
CLEAR_AREA_PX = 8.
LABEL_RULE = {"hidden": "front_area_px == 0", "clear": "front_visible and front_area_px >= 8",
              "partial": "all remaining frames", "xy_supervision": "clear only", "area_grid_hw": list(IMAGE_HW)}
THRESHOLD_RULE = {"split": "validation", "hidden_accepts": 0, "max_scene_balanced_partial_accept_rate": .05,
                  "minimum_probability": .5, "comparison": ">=", "missing_clear_or_hidden": "abstain"}
POSITION_FEATURES = 64 + RED_FEATURES
FEATURES = POSITION_FEATURES + GRID_HW[0]*GRID_HW[1] + 1


class FrontReading(NamedTuple):
    xy: np.ndarray | None
    probability: float


def evidence(visible, area):
    """Return disjoint hidden, partial and sufficiently visible ground-truth masks."""
    visible, area = np.asarray(visible), np.asarray(area)
    if visible.shape != area.shape or not np.isin(visible, (0, 1)).all():
        raise ValueError("Invalid front evidence labels")
    if not np.isfinite(area).all() or (area < 0).any():
        raise ValueError("Invalid rendered front pixel area")
    hidden = area == 0.
    clear = (visible == 1) & (area >= CLEAR_AREA_PX)
    return hidden, ~(hidden | clear), clear


def _source(sensor, color):
    if sensor.legacy_lift:
        return sensor.model.front_head, sensor.model.front_center, sensor.model.front_scale
    head = sensor.model.front_heads[color]
    return head.network, head.center, head.scale


@torch.no_grad()
def front_features(sensor, encoded, colors):
    """Run the published frozen frontend once. Its original XY input is the first 71 floats."""
    values = []
    for color in colors:
        view = encoded if sensor.legacy_lift else encoded.channel(sensor.colors.index(color))
        source = _source(sensor, color)[0]
        spatial = source.context(view.context.to(source.context[0].weight.dtype))
        mask = view.context[:, -1].float().flatten(1)
        area = (view.red[:, 5:6].square() * (IMAGE_HW[0]*IMAGE_HW[1])).log1p()
        values.append(torch.cat((spatial, view.red, mask, area), 1))
    return torch.stack(values, 1)


class FrontHead(nn.Module):
    def __init__(self, source, center, scale):
        super().__init__()
        self.position = deepcopy(source.readout).requires_grad_(True)
        self.register_buffer("center", center.detach().clone())
        self.register_buffer("scale", scale.detach().clone())
        self.visibility = nn.Sequential(nn.Linear(FEATURES, 64), nn.LayerNorm(64), nn.SiLU(),
                                        nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, features):
        xy = self.center + self.scale * self.position(features[:, :POSITION_FEATURES])
        return xy, self.visibility(features).squeeze(-1)


class FrontHeads(nn.Module):
    def __init__(self, sensor):
        super().__init__()
        self.heads = nn.ModuleDict({c: FrontHead(*_source(sensor, c)) for c in sensor.colors})


def save_artifact(path, heads, base, *, thresholds, split_seeds, direct_split_seeds, epoch, selection,
                  position_selection=None, checkpoint_role=None, publication=None):
    path = Path(path)
    record = dict(format=FORMAT, task=base.task, colors=list(base.colors), base_bundle_sha256=base.bundle_sha256,
                  base_checkpoint_sha256=base.checkpoint_sha256, detector_sha256=base.outline_sha256,
                  label_rule=LABEL_RULE, threshold_rule=THRESHOLD_RULE, thresholds=thresholds, split_seeds=split_seeds,
                  direct_split_seeds=direct_split_seeds, epoch=int(epoch), selection=selection, heads=heads.state_dict())
    if position_selection is not None:
        record["position_selection"] = position_selection
    if checkpoint_role is not None:
        if checkpoint_role not in ("diagnostic", "release") or publication is None:
            raise ValueError("A labeled front checkpoint needs its validated publication result")
        if checkpoint_role == "release" and not publication["eligible"]:
            raise ValueError("Cannot publish an ineligible front checkpoint")
        record.update(checkpoint_role=checkpoint_role, publication=publication)
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as stream:
        pending = Path(stream.name)
    try:
        torch.save(record, pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


class FrontSensor:
    def __init__(self, base_sensor, artifact, device=None, *, allow_diagnostic=False):
        self.base = base_sensor
        self.device = base_sensor.device if device is None else select_device(str(device))
        payload = torch.load(artifact, map_location="cpu", weights_only=True)
        expected = dict(format=FORMAT, task=base_sensor.task, colors=list(base_sensor.colors),
                        base_bundle_sha256=base_sensor.bundle_sha256, base_checkpoint_sha256=base_sensor.checkpoint_sha256,
                        detector_sha256=base_sensor.outline_sha256, label_rule=LABEL_RULE, threshold_rule=THRESHOLD_RULE)
        for key, value in expected.items():
            if payload.get(key) != value:
                raise ValueError(f"Incompatible selective front artifact: {key}")
        self.task, self.colors = base_sensor.task, tuple(base_sensor.colors)
        self.thresholds = dict(payload["thresholds"])
        if (set(self.thresholds) != set(self.colors) or any(not np.isfinite(v) or not .5 <= v <= 1.000001
                                                           for v in self.thresholds.values())):
            raise ValueError("Invalid calibrated front acceptance probabilities")
        self.split_seeds = payload["split_seeds"]
        self.position_selection = payload.get("position_selection")
        self.publication = payload.get("publication")
        if not allow_diagnostic:
            if payload.get("checkpoint_role") == "diagnostic" or (
                    self.publication is not None and not self.publication["eligible"]):
                raise ValueError("Diagnostic-only front checkpoint; see its publication issues or the fit summary")
            old_reports = (self.position_selection or {}).get("colors", {})
            for color, threshold in self.thresholds.items():
                accepted = old_reports.get(color, {}).get("chosen_metrics", {}).get("accepted_clear", {})
                if threshold > 1. or accepted.get("frames") == 0:
                    raise ValueError(f"Diagnostic-only front checkpoint: {color} has no usable clear acceptance")
        self.model = FrontHeads(base_sensor)
        self.model.load_state_dict(payload["heads"], strict=True)
        self.model.requires_grad_(False).to(self.device).eval()

    @torch.inference_mode()
    def predict_encoded(self, encoded, colors=None):
        """Apply the selective heads to a batch already encoded by this sensor's base."""
        colors = self.colors if colors is None else tuple(colors)
        if len(set(colors)) != len(colors) or not set(colors).issubset(self.colors):
            raise ValueError(f"Unknown or duplicate front colors {colors}")
        if not colors:
            return {}
        features = front_features(self.base, encoded, colors).to(self.device)
        result = {}
        for i, color in enumerate(colors):
            xy, logits = self.model.heads[color](features[:, i])
            p = logits.sigmoid().cpu().numpy()
            result[color] = xy.cpu().numpy(), p, p >= self.thresholds[color]
        return result

    @torch.inference_mode()
    def predict_batch(self, fronts, colors=None):
        """Return each color's XY [N,2] (metres), probability [N] and accepted flag [N]."""
        if colors is not None:
            colors = tuple(colors)
            if not colors:
                return {}
        return self.predict_encoded(self.base.encode_views(fronts), colors)

    def predict(self, front, colors=None):
        return {color: FrontReading(xy[0].copy() if accepted[0] else None, float(p[0]))
                for color, (xy, p, accepted) in self.predict_batch(np.asarray(front)[None], colors).items()}
