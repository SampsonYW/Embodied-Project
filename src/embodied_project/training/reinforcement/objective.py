"""Action-independent utilities for whole-episode, same-layout policy gradients."""

from numbers import Integral

import numpy as np
import torch


ALGORITHM = "outcome_rloo"


def recorded(value, like=None):
    """Keep rollout samples fixed, including samples collected under inference_mode."""
    tensor = (torch.as_tensor(value) if like is None else
              torch.as_tensor(value, device=like.device, dtype=like.dtype)).detach()
    return tensor.clone() if tensor.is_inference() and torch.is_grad_enabled() else tensor


def leave_one_out(rewards):
    """Subtract the other complete rollouts' mean result for the same layout.

    A single layout has shape [group_size]. For a batch, the final dimension
    contains independent exploration streams from the same physical layout.
    """
    rewards = recorded(rewards)
    if rewards.ndim == 0 or rewards.shape[-1] < 2:
        raise ValueError("Each layout needs at least two independent rollouts")
    if not ((rewards == 0) | (rewards == 1)).all():
        raise ValueError("Expected binary course outcomes")
    if not rewards.is_floating_point():
        rewards = rewards.float()
    others = (rewards.sum(dim=-1, keepdim=True) - rewards) / (rewards.shape[-1] - 1)
    return rewards - others


def trajectory_score_loss(logp, advantages, episode_count):
    """Sum decision scores weighted by their own episode's advantage. Count all episodes."""
    if isinstance(episode_count, bool) or not isinstance(episode_count, Integral) or episode_count < 1:
        raise ValueError("episode_count must count at least one complete trajectory")
    advantages = recorded(advantages, logp)
    if logp.ndim != 1 or advantages.shape != logp.shape or not torch.isfinite(advantages).all():
        raise ValueError("Expected one finite trajectory advantage per decision")
    return -(advantages * logp).sum() / episode_count


def parse_strength_mix(value):
    """Read exact per-batch counts in the physical strength order 0, .55, 1."""
    if value is None:
        return None
    try:
        counts = (tuple(int(item.strip(), 10) for item in value.split(",")) if isinstance(value, str) else tuple(value))
    except (TypeError, ValueError) as error:
        raise ValueError("Expected three comma-separated nonnegative integer layout counts") from error
    if (len(counts) != 3 or any(isinstance(x, bool) or not isinstance(x, Integral) or x < 0 for x in counts)
            or not any(counts)):
        raise ValueError("Expected three nonnegative integer layout counts with a positive total")
    return tuple(map(int, counts))


def layout_schedule(first, span, count, rng, *, batch_size=None, strength_mix=None):
    """Draw fresh layouts without replacement. An explicit mix fixes counts in every batch."""
    if first < 0 or count < 1 or span < count:
        raise ValueError("The seed domain must cover all scheduled layouts without replacement")
    mix = parse_strength_mix(strength_mix)
    strengths = None
    if mix is not None:
        width = sum(mix)
        if (batch_size is not None and width != batch_size) or count % width:
            raise ValueError("Strength counts must sum to layouts_per_batch and cover complete batches")
        order = [(first + offset) % 3 for offset in range(3)]
        one_batch = [s for repeat in range(max(mix)) for s in order if repeat < mix[s]]
        strengths = np.tile(one_batch, count // width)
    seeds = np.empty(count, dtype=np.int64)
    for offset in range(3):
        start = first + offset
        slots = slice(offset, None, 3) if strengths is None else strengths == start % 3
        needed = len(seeds[slots])
        if needed:
            population = len(range(start, first + span, 3))
            if needed > population:
                raise ValueError(f"Strength {start % 3} needs {needed} different layouts but its seed range has {population}")
            seeds[slots] = start + 3 * rng.choice(population, size=needed, replace=False)
    return seeds.tolist()
