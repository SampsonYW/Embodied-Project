"""Matched rollout design and bounded, multi-direction residual policy updates."""
import numpy as np


def layout_batches(rng, directions, layouts, iteration, anchors):
    """Share one rotating training layout and draw different cases for each direction."""
    anchor = anchors[(iteration - 1) % len(anchors)]
    used = set(anchors)
    batches = []
    for direction in range(directions):
        seeds = [anchor]
        for index in range(layouts - 1):
            # trial() maps seed % 3 to nominal, moderate and full randomization.
            level = (index + direction + iteration) % 3
            while True:
                seed = int(rng.integers(34_000, 299_999)) * 3 + level
                if seed not in used:
                    break
            seeds.append(seed)
            used.add(seed)
        batches.append(seeds)
    return batches


def propose(weights, directions, returns, step_size, max_update_norm):
    """Use all antithetic directions. One reward unit floors the normalization scale."""
    samples = np.asarray(returns, dtype=np.float64)
    if samples.ndim != 3 or samples.shape[:2] != (len(directions), 2):
        raise ValueError("Expected paired returns per direction and layout")
    differences = (samples[:, 0] - samples[:, 1]).mean(axis=1)
    scale = max(1., float(samples.std()))
    update = np.tensordot(differences, directions, axes=1) * (step_size / (len(directions) * scale))
    norm = float(np.linalg.norm(update))
    if norm > max_update_norm:
        update *= max_update_norm / norm
    candidate = np.clip(weights + update, -2., 2.).astype(np.float32)
    return candidate, float(np.linalg.norm(candidate - weights))


def improves(previous, candidate):
    """Compare frozen policies on identical development cases, prioritizing task success."""
    if [r["seed"] for r in previous] != [r["seed"] for r in candidate]:
        raise ValueError("Unmatched development layouts")
    old = {r["seed"] for r in previous if r["success"]}
    new = {r["seed"] for r in candidate if r["success"]}
    if len(new) != len(old):
        return len(new) > len(old)
    gain = np.mean([b["return"] - a["return"] for a, b in zip(previous, candidate, strict=True)])
    return old == new and gain > .01
