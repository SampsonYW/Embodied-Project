"""Front-camera RGB to instance silhouettes, visibility and tabletop coordinates."""
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from embodied_project.strategies.control.contract import IMAGE_HW, rgb_batch
from embodied_project.strategies.structured.geometry import OBJECTS


FORMAT = "supervised_rgb_front_v1"
THRESHOLD = 0.5


class FrontOutput(NamedTuple):
    masks: torch.Tensor
    visibility: torch.Tensor
    xy: torch.Tensor


def conv(in_channels, out_channels, kernel=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, stride, padding=0 if kernel == stride else kernel//2, bias=False),
        nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
    )


class SupervisedFront(nn.Module):
    """One RGB model for both colors and all tasks. All convolutional weights are trainable."""

    def __init__(self):
        super().__init__()
        self.supported_colors = tuple(OBJECTS)
        self.fit_tasks = ()
        self.fine = nn.Sequential(conv(3, 24, kernel=4, stride=4), conv(24, 24))
        self.context = nn.Sequential(conv(24, 32, stride=2), conv(32, 32), conv(32, 32))
        self.decode = conv(24+32, 24)
        self.segment = nn.Sequential(nn.Conv2d(24, 4*len(OBJECTS), 1), nn.PixelShuffle(2))
        self.scene = nn.Sequential(nn.AdaptiveAvgPool2d((3, 4)), nn.Flatten(),
                                   nn.Linear(32*3*4, 32), nn.ReLU())
        self.readout = nn.Sequential(nn.Linear(24+32+2+1, 96), nn.ReLU(),
                                     nn.Linear(96, 64), nn.ReLU(), nn.Linear(64, 3))
        h, w = (k//2 for k in IMAGE_HW)
        y, x = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
        self.register_buffer("grid", torch.stack((x.flatten(), y.flatten()), 1), persistent=False)
        self.register_buffer("xy_center", torch.zeros(2))
        self.register_buffer("xy_scale", torch.ones(2))

    def forward(self, rgb):
        if rgb.dtype != torch.uint8 or tuple(rgb.shape[1:]) != (3, *IMAGE_HW):
            raise ValueError(f"Expected uint8 RGB [N,3,{IMAGE_HW[0]},{IMAGE_HW[1]}]")
        fine = self.fine(rgb.float().div(127.5).sub(1))
        context = self.context(fine)
        upsampled = F.interpolate(context, size=fine.shape[-2:], mode="bilinear", align_corners=False)
        features = self.decode(torch.cat((fine, upsampled), dim=1))
        masks = self.segment(features)
        logits = masks.flatten(2)
        # Spatial attention lets a shared coordinate head read each color at its predicted silhouette.
        attention = logits.softmax(dim=2)
        xy_image = attention @ self.grid
        coarse_attention = F.avg_pool2d(attention.reshape_as(masks), 2).flatten(2)*4
        local = coarse_attention @ features.flatten(2).transpose(1, 2)
        scene = self.scene(context).unsqueeze(1).expand(-1, len(OBJECTS), -1)
        output = self.readout(torch.cat((local, scene, xy_image, logits.amax(2, keepdim=True)), dim=2))
        return FrontOutput(masks, output[:, :, 2], self.xy_center+self.xy_scale*output[:, :, :2])

    @torch.inference_mode()
    def predict(self, rgb, colors=None):
        """One raw HWC RGB exposure. A withheld tabletop XY is represented by None."""
        colors = self.supported_colors if colors is None else tuple(colors)
        if len(set(colors)) != len(colors) or not set(colors).issubset(self.supported_colors):
            raise ValueError(f"Unsupported or duplicate color {colors}. Trained colors: {self.supported_colors}")
        return predict_supervised((self,), rgb, colors)


@torch.inference_mode()
def predict_supervised_batch(networks, images, colors):
    frame = torch.from_numpy(rgb_batch(images)).to(networks[0].xy_center.device)
    outputs = [network(frame) for network in networks]
    scores = torch.stack([out.visibility.sigmoid() for out in outputs]).mean(0).cpu().numpy()
    positions = torch.stack([out.xy for out in outputs]).mean(0).cpu().numpy()
    return {color: (positions[:, i], scores[:, i], scores[:, i] >= THRESHOLD)
            for i, color in enumerate(OBJECTS) if color in colors}


def single_readings(batch):
    return {color: {"xy": xy[0].copy() if accepted[0] else None, "probability": float(probability[0])}
            for color, (xy, probability, accepted) in batch.items()}


def predict_supervised(networks, rgb, colors):
    return single_readings(predict_supervised_batch(networks, np.asarray(rgb)[None], colors))


def load_front(path, device="cpu"):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != FORMAT or data["colors"] != list(OBJECTS) or data["threshold"] != THRESHOLD:
        raise ValueError("Incompatible front-camera model")
    model = SupervisedFront()
    colors = tuple(data.get("supported_colors", OBJECTS))
    if not colors or colors != tuple(c for c in OBJECTS if c in colors):
        raise ValueError("Invalid set of supervised front-camera colors")
    model.supported_colors = colors
    model.fit_tasks = tuple(data.get("fit_tasks", ()))
    model.load_state_dict(data["network"], strict=True)
    return model.to(device).eval()
