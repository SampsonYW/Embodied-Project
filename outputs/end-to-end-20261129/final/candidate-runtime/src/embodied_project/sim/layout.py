"""Sample task layouts within normalized course workspace cells."""

import numpy as np


def sample_region(rng, low, high, region, *, legal_bounds=None):
    """Sample XY within a normalized rectangle of a task's legal spawn area."""
    bounds = np.asarray(region, dtype=float)
    if bounds.shape != (2, 2) or not np.all((0 <= bounds) & (bounds <= 1)):
        raise ValueError("spawn_region must contain two normalized XY corners")
    if np.any(bounds[0] > bounds[1]):
        raise ValueError("spawn_region corners are reversed")
    a, b = np.asarray(low) + bounds * (np.asarray(high) - low)
    xy = rng.uniform(a, b)
    if legal_bounds is not None:
        safe_low = np.maximum(a, legal_bounds[0])
        safe_high = np.minimum(b, legal_bounds[1])
        if np.any(safe_low > safe_high):
            raise ValueError("Spawn region cannot contain the rotated cube footprint")
        if np.any(xy < safe_low) or np.any(xy > safe_high):
            xy = rng.uniform(safe_low, safe_high)
    return xy
