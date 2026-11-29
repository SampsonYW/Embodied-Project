"""Apply small independent joint-command errors in both learning and evaluation."""
import numpy as np

from embodied_project.conventions import ARM_INDEX, JOINT_NAMES


class JointActuator:
    """Sample zero-mean Gaussian noise per control step and per active joint, in radians."""

    def __init__(self, arms, seed, std_rad, fixed=None):
        if type(std_rad) not in (int, float) or not np.isfinite(std_rad) or std_rad < 0:
            raise ValueError("Joint noise standard deviation must be a finite nonnegative number")
        self.rows = [ARM_INDEX[arm] for arm in arms]
        self.offset = np.zeros((len(arms), len(JOINT_NAMES)), dtype=np.float32)
        for i, arm in enumerate(arms):
            if fixed and arm in fixed:
                self.offset[i] = fixed[arm]
        self.rng = np.random.default_rng(seed)
        self.seed = int(seed)
        self.std_rad = float(std_rad)

    def __call__(self, command):
        applied = np.array(command, dtype=np.float32, copy=True)
        error = self.offset
        if self.std_rad:
            error = error + self.rng.normal(0., self.std_rad, size=error.shape)
        applied[self.rows] += error
        return applied
