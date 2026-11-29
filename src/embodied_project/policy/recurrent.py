"""Batch causal control windows and sample bounded continuous commands."""
import math

import torch
from torch.nn import functional as F


def sample_action(mean, log_std):
    # The policy supplies bounded log standard deviations. Sampling directly also avoids
    # distribution constructor checks that synchronize CUDA for each batch of commands.
    noise = torch.randn_like(mean)
    raw = mean + log_std.exp() * noise
    log_probability = -0.5 * (noise.square() + math.log(2 * math.pi)) - log_std
    log_jacobian = 2 * (math.log(2) - raw - F.softplus(-2 * raw))
    return raw.tanh(), (log_probability - log_jacobian).sum(dim=-1)


def select_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name not in ("cpu", "cuda") or (name == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"Requested PyTorch device is unavailable: {name}")
    return torch.device(name)
