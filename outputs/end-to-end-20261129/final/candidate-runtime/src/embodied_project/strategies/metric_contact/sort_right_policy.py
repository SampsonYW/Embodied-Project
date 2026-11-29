"""Embedded Sort heads with a trainable right policy and a deterministic frozen left policy."""

import torch

from .policy import FRAME_SIZE, HISTORY, LocalActor


ROUTED_STAGE = "sort_right_outcome_rloo"
LEFT_FLAG = 42
ROUTING = "last frame, feature 42: 0=right, 1=left; left always executes the BC mean"


def left_rows(windows):
    if windows.ndim != 3 or windows.shape[1:] != (HISTORY, FRAME_SIZE):
        raise ValueError("Arm routing requires ordinary [batch,4,48] metric windows")
    flag = windows[:, -1, LEFT_FLAG]
    if not ((flag == 0) | (flag == 1)).all():
        raise ValueError("Invalid deployed left-arm feature")
    return flag == 1


class SortRightActor(LocalActor):
    def __init__(self, right=None, left=None):
        # Register just the two actual actors, without an unused third recurrent network.
        torch.nn.Module.__init__(self)
        self.right = LocalActor() if right is None else right
        self.left = (LocalActor() if left is None else left).requires_grad_(False).eval()

    def routing_receipt(self, original_sha):
        from embodied_project.strategies.neural_contact.sac import actor_hash
        return dict(arm_routing=ROUTING, left_source_bc_sha256=original_sha, left_weights_sha256=actor_hash(self.left),
                    right_weights_sha256=actor_hash(self.right), execution_weights_sha256=actor_hash(self))

    def _route(self, windows, right_function, left_function):
        left = left_rows(windows)
        if not left.any():
            return right_function(windows)
        if left.all():
            return left_function(windows)
        right_parts, left_parts = right_function(windows[~left]), left_function(windows[left])
        results = []
        for a, b in zip(right_parts, left_parts, strict=True):
            joined = a.new_empty((len(windows), *a.shape[1:]))
            joined[~left], joined[left] = a, b
            results.append(joined)
        return tuple(results)

    def forward(self, windows):
        return self._route(windows, lambda x:(self.right(x),), lambda x:(self.left(x),))[0]

    def distribution(self, windows):
        """Return each embedded head's Gaussian parameters. The left execution law is a point mass."""
        return self._route(windows, self.right.distribution, self.left.distribution)

    def sample(self, windows):
        def fixed(x):
            return self.left(x), x.new_zeros(len(x))
        return self._route(windows, self.right.sample, fixed)
