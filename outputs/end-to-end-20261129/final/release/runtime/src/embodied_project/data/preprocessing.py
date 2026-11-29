"""Validate active joint vectors without choosing a policy representation."""
import numpy as np


def joints(values, size):
    vector = np.asarray(values, dtype=np.float32)
    if vector.shape != (size,) or not np.isfinite(vector).all():
        raise ValueError(f"Expected {size} finite joint values, got {vector.shape}")
    return vector
