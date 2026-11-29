"""The demonstrated precision motion and release vote used by BC and online fine-tuning."""
from collections import Counter
from math import atanh

import numpy as np
import torch
from torch.nn import functional as F

import embodied_project.policy.stack.policy as policy


def layout_weights(ids):
    counts = Counter(ids.tolist())
    strengths = Counter(seed % 3 for seed in counts)
    weights = np.array([1. / (counts[seed] * strengths[seed % 3]) for seed in ids], dtype=np.float64)
    return weights / weights.sum()


def action_loss(actor, windows, target, positive_fraction):
    mu, _ = actor.distribution(windows)
    prediction, _ = policy.project_cube(mu.tanh())
    motion = F.smooth_l1_loss(prediction[:, :3], target[:, :3], beta=.15)
    vote = target[:, 3] > 0
    threshold = atanh(policy.SCHEMA["release_threshold"])
    logits = 2 * (mu[:, 3] - threshold)
    gate = F.binary_cross_entropy_with_logits(logits, vote.float(), reduction="none")
    weights = torch.where(vote, .5 / positive_fraction, .5 / (1 - positive_fraction))
    return motion + .25 * (weights * gate).mean()
