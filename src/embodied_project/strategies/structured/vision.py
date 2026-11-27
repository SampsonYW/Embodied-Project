"""Shared RGB-only cube segmenter and its portable perception artifact."""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18

from ..control.contract import IMAGE_HW
from .geometry import OBJECTS, SCHEMA, describe


class CubeDetector(nn.Module):
    def __init__(self, backbone_weights=None, *, imagenet=False):
        super().__init__()
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if imagenet and not backbone_weights else None)
        if backbone_weights:
            net.load_state_dict(torch.load(backbone_weights, map_location="cpu", weights_only=True))
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)
        self.fine = nn.Sequential(net.maxpool, net.layer1)
        self.coarse = net.layer2
        self.head = nn.Sequential(nn.Conv2d(64 + 64 + 128, 32, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(32, len(OBJECTS) + 1, 1))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, rgb):
        early = self.stem((rgb.float()/255 - self.mean) / self.std)
        fine = self.fine(early)
        coarse = self.coarse(fine)
        def resize(x, size):
            return F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        combined = torch.cat((early, resize(fine, early.shape[-2:]), resize(coarse, early.shape[-2:])), dim=1)
        return resize(self.head(combined), rgb.shape[-2:])

    @torch.inference_mode()
    def measure(self, rgb, *, batch_size=32):
        """uint8 [...,3,H,W] -> float32 [...,object,field], including missing objects."""
        rgb = torch.as_tensor(rgb)
        if rgb.dtype != torch.uint8 or tuple(rgb.shape[-3:]) != (3, *IMAGE_HW):
            raise ValueError("Expected uint8 RGB in the policy image layout")
        device = self.mean.device
        output = []
        for images in rgb.reshape(-1, *rgb.shape[-3:]).split(batch_size):
            score, labels = self(images.to(device)).softmax(1).max(1)
            labels = labels.masked_fill(score < 0.5, 0).to(torch.uint8).cpu().numpy()
            output.extend(describe(mask, prob) for mask, prob in zip(labels, score.cpu().numpy(), strict=True))
        return np.stack(output).reshape(*rgb.shape[:-3], len(OBJECTS), -1)


def save_detector(detector, path):
    path = Path(path)
    pending = path.with_suffix(".part")
    torch.save({"format": "cube_detector_v1", "geometry": SCHEMA, "image_hw": list(IMAGE_HW),
                "network": detector.state_dict()}, pending)
    pending.replace(path)


def load_detector(path, device):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if (data.get("format") != "cube_detector_v1" or data.get("geometry") != SCHEMA
            or data.get("image_hw") != list(IMAGE_HW)):
        raise ValueError("Incompatible cube detector geometry or image layout")
    model = CubeDetector()
    model.load_state_dict(data["network"])
    return model.to(device).eval()
