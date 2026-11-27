"""Estimate metric cube location from RGB and measured right-arm joints."""
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from ..control.contract import IMAGE_HW
from ..structured.geometry import OBJECTS
from ..structured.vision import CubeDetector, load_detector


FORMAT = "grasp_vision_rgb_metric_lift_v1"
SCHEMA = {
    "image": "RGB uint8 NCHW",
    "image_hw": list(IMAGE_HW),
    "joints": "measured right arm, radians, course six-joint order",
    "front_xy": "red cube centre, world/table XY, metres",
    "wrist_rel": "cube centre minus midpoint of finger pads, in fixed gripper link axes, metres",
    "visible": "wrist camera red cube visibility probability",
}
GRID_HW = (6, 8)
CONTEXT_CHANNELS = 64 + 128 + 3 + 1
RED_FEATURES = 7


class ViewFeatures(NamedTuple):
    context: torch.Tensor
    red: torch.Tensor


class Prediction(NamedTuple):
    front_xy: torch.Tensor
    wrist_rel: torch.Tensor
    visibility_logit: torch.Tensor


class SpatialReadout(nn.Module):
    def __init__(self, extra_inputs, outputs):
        super().__init__()
        self.context = nn.Sequential(
            nn.Conv2d(CONTEXT_CHANNELS, 32, 1),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, 16, 3, padding=1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(16 * GRID_HW[0] * GRID_HW[1], 64),
            nn.LayerNorm(64),
            nn.SiLU(),
        )
        self.readout = nn.Sequential(
            nn.Linear(64 + RED_FEATURES + extra_inputs, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.SiLU(),
            nn.Linear(64, outputs),
        )

    def forward(self, view, extra=None):
        parts = [self.context(view.context.to(self.context[0].weight.dtype)), view.red]
        if extra is not None:
            parts.append(extra)
        return self.readout(torch.cat(parts, dim=1))


class GraspVision(nn.Module):
    def __init__(self, detector=None):
        super().__init__()
        self.detector = CubeDetector() if detector is None else detector
        self.detector.requires_grad_(False).eval()
        self.front_head = SpatialReadout(0, 2)
        self.wrist_head = SpatialReadout(6, 4)
        self.register_buffer("front_center", torch.zeros(2))
        self.register_buffer("front_scale", torch.full((2,), 0.05))
        self.register_buffer("wrist_center", torch.zeros(3))
        self.register_buffer("wrist_scale", torch.full((3,), 0.05))
        height, width = IMAGE_HW
        y, x = torch.meshgrid(torch.linspace(-1, 1, height),
                              torch.linspace(-1, 1, width), indexing="ij")
        self.register_buffer("pixel_xy", torch.stack((x, y)), persistent=False)

    @classmethod
    def from_detector(cls, path):
        return cls(load_detector(path, "cpu"))

    def train(self, mode=True):
        super().train(mode)
        self.detector.eval()
        return self

    @torch.no_grad()
    def encode_rgb(self, rgb):
        """Keep whole-view spatial references as well as fine red-mask geometry."""
        if rgb.dtype != torch.uint8 or rgb.ndim != 4 or tuple(rgb.shape[1:]) != (3, *IMAGE_HW):
            raise ValueError(f"Expected uint8 RGB [N,3,{IMAGE_HW[0]},{IMAGE_HW[1]}]")
        rgb = rgb.to(self.pixel_xy.device)
        encoder = self.detector
        norm_rgb = (rgb.float().div(255) - encoder.mean) / encoder.std
        early = encoder.stem(norm_rgb)
        fine = encoder.fine(early)
        coarse = encoder.coarse(fine)
        combined = torch.cat((early,
                              F.interpolate(fine, size=early.shape[-2:], mode="bilinear", align_corners=False),
                              F.interpolate(coarse, size=early.shape[-2:], mode="bilinear", align_corners=False)), 1)
        logits = F.interpolate(encoder.head(combined), size=IMAGE_HW, mode="bilinear", align_corners=False)
        red_channel = OBJECTS.index("red") + 1
        red = logits.float().softmax(1)[:, red_channel:red_channel + 1]
        grids = [F.adaptive_avg_pool2d(x, GRID_HW) for x in (fine, coarse, norm_rgb, red)]
        context = torch.cat(grids, 1)
        # Soft moments retain subpixel location and size. Fourth powers suppress
        # the weak background scores around a very small distant cube.
        weight = red.pow(4)
        weight = weight / weight.sum((-2, -1), keepdim=True).clamp_min(1e-12)
        xy = (weight * self.pixel_xy).sum((-2, -1))
        centered = self.pixel_xy - xy[:, :, None, None]
        spread = (weight * centered.square()).sum((-2, -1)).clamp_min(0).sqrt()
        covariance = (weight[:, 0] * centered[:, 0] * centered[:, 1]).sum((-2, -1))
        area = red.square().mean((-2, -1)).sqrt()
        peak = red.amax((-2, -1))
        return ViewFeatures(context.half(), torch.cat((xy, spread, covariance[:, None], area, peak), 1))

    def front_from_features(self, front):
        return self.front_center + self.front_scale * self.front_head(front)

    def wrist_from_features(self, wrist, q):
        if q.ndim != 2 or tuple(q.shape) != (wrist.red.shape[0], 6):
            raise ValueError("Expected matching measured right-arm angles [N,6]")
        q = q.to(device=wrist.red.device, dtype=wrist.red.dtype)
        output = self.wrist_head(wrist, q / torch.pi)
        return self.wrist_center + self.wrist_scale * output[:, :3], output[:, 3]

    def forward(self, front, wrist, q):
        if front.shape[0] != wrist.shape[0]:
            raise ValueError("Expected one front and one wrist image per observation")
        # Encode separately so single-front deployment has exactly the same path.
        front_xy = self.front_from_features(self.encode_rgb(front))
        wrist_rel, logit = self.wrist_from_features(self.encode_rgb(wrist), q)
        return Prediction(front_xy, wrist_rel, logit)

    @torch.inference_mode()
    def predict_front(self, front):
        return self.front_from_features(self.encode_rgb(front))

    @torch.inference_mode()
    def predict(self, front, wrist, q):
        front_xy, wrist_rel, logit = self(front, wrist, q)
        return front_xy, wrist_rel, logit.sigmoid()


def save_model(model, path, *, split_seeds, detector_sha256, epoch, selection_score_mm):
    path = Path(path)
    payload = {"format": FORMAT, "schema": SCHEMA, "network": model.state_dict(),
               "split_seeds": split_seeds, "detector_sha256": detector_sha256,
               "epoch": epoch, "selection_score_mm": selection_score_mm}
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as stream:
        pending = Path(stream.name)
    try:
        torch.save(payload, pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def load_model(path, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != FORMAT or payload.get("schema") != SCHEMA:
        raise ValueError("Incompatible metric grasp vision artifact")
    model = GraspVision()
    model.load_state_dict(payload["network"])
    return model.to(device).eval()
