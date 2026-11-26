"""Actor network and portable, inference-only weights."""
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18

from .contract import Contract


class Actor(nn.Module):
    def __init__(self, contract, *, imagenet=False):
        super().__init__()
        self.contract = contract
        resnet = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if imagenet else None)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2], nn.AdaptiveAvgPool2d((2, 3)))
        self.register_buffer("rgb_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.view_projection = nn.Sequential(nn.Linear(512 * 2 * 3, 128), nn.LayerNorm(128), nn.SiLU())
        width = 128 * len(contract.layout.cameras) + contract.proprio_size
        self.fusion = nn.Sequential(nn.Linear(width, 256), nn.LayerNorm(256), nn.SiLU())
        self.memory = nn.GRU(256, 256, batch_first=True)
        self.mean = nn.Linear(256, contract.actions)
        self.log_std = nn.Linear(256, contract.actions)
        nn.init.constant_(self.log_std.bias, -2)

    def train(self, mode=True):
        super().train(mode)
        # Short, correlated clips make batch statistics a poor replacement for calibrated running stats.
        for layer in self.backbone.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eval()
        return self

    def encode(self, images):
        """Accept [..., views, 3, height, width], preserving view order and a 2×3 grid."""
        frames = images.reshape(-1, *images.shape[-3:]).float() / 255.
        features = self.backbone((frames - self.rgb_mean) / self.rgb_std)
        return features.reshape(*images.shape[:-3], -1)

    def distribution(self, features, proprio):
        """One action distribution at the last time in a [batch, history, ...] window."""
        views = self.view_projection(features.float()).flatten(2)
        inputs = self.fusion(torch.cat((views, proprio), dim=-1))
        _, hidden = self.memory(inputs)
        h = hidden[-1]
        return self.mean(h), self.log_std(h).clamp(-5, 1)

    def forward(self, images, proprio):
        mean, _ = self.distribution(self.encode(images), proprio)
        return mean.tanh()

    def sample(self, features, proprio):
        mean, log_std = self.distribution(features, proprio)
        normal = torch.distributions.Normal(mean, log_std.exp())
        raw = normal.rsample()
        log_jacobian = 2 * (math.log(2) - raw - F.softplus(-2 * raw))
        return raw.tanh(), (normal.log_prob(raw) - log_jacobian).sum(dim=-1)


def select_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name not in ("cpu", "cuda") or (name == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"Requested PyTorch device is unavailable: {name}")
    return torch.device(name)


def save_actor(actor, path):
    path = Path(path)
    payload = {"format": "multiview_gru_v1", "contract": actor.contract.manifest(),
               "actor": {k: v.detach().cpu() for k, v in actor.state_dict().items()}}
    pending = path.with_suffix(".part")
    torch.save(payload, pending)
    pending.replace(path)


def load_actor(path, task, device):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != "multiview_gru_v1" or payload["contract"]["task"] != task:
        raise ValueError(f"Expected multiview weights for task {task}")
    data = payload["contract"]
    contract = Contract(task, tuple(data["lower"]), tuple(data["upper"]), data["history"], data["max_delta_rad"])
    if contract.manifest() != data:
        raise ValueError("Checkpoint observation or action layout differs from this runtime")
    actor = Actor(contract)
    actor.load_state_dict(payload["actor"])
    return actor.to(device).eval()
