"""On-policy trajectory groups sharing a physical layout and frozen grasp prefix."""
from contextlib import closing

import numpy as np
import torch

from embodied_project.strategies.metric_contact.stack_place_probe import compare_prefix
from . import policy
from .outcome_gradient import draw_action
from .sampler import StackSampler


def initialize(root, meta, device, bc_path, observation_only=False):
    global _settings
    _settings = (root, meta, device, observation_only)
    torch.set_num_threads(1)


def group(job):
    version, weights, seed, action_seeds = job
    if len(action_seeds) < 2 or len(set(action_seeds)) != len(action_seeds):
        raise ValueError("A layout needs at least two independent action streams")
    root, meta, device, observation_only = _settings
    records = []
    reference = initial = None
    for action_seed in action_seeds:
        sampler = StackSampler(root, meta, device, 1., 0. if observation_only else .003, 0., None,
                               observation_only=observation_only)
        generator = torch.Generator(device=device).manual_seed(int(action_seed))
        samples = []

        def draw(actor, windows):
            action, latent, vote, logp = draw_action(actor, windows, generator)
            samples.append(torch.cat((latent, vote[:, None], logp[:, None]), dim=1))
            return action

        with closing(sampler.env):
            transitions, row = sampler.collect((version, weights, int(seed), int(action_seed), float("inf"), True),
                                               audit=True, action_sampler=draw)
        physical = row.pop("condition")
        prefix = row.pop("prefix")
        if initial is None:
            initial, reference = physical, prefix
        else:
            if physical["sha256"] != initial["sha256"]:
                raise ValueError(f"Different environment within layout group {seed}")
            for key in ("joints", "cubes"):
                np.testing.assert_allclose(physical[key], initial[key], rtol=0, atol=1e-6)
            matched = compare_prefix(reference, prefix)
            if not matched["matched"]:
                raise ValueError(f"Frozen grasp did not reproduce on {seed}: {matched}")
        if row["partial"] or len(transitions) != len(samples) or len(samples) != row["decisions"]:
            raise ValueError("Incomplete on-policy trajectory")
        if transitions:
            if sum(tr[2] for tr in transitions) != float(row["success"]):
                raise ValueError("Local decisions did not receive exactly the terminal course result")
            windows = np.stack([tr[0] for tr in transitions])
            draws = torch.cat(samples).cpu().numpy()
        else:
            windows = np.empty((0, policy.HISTORY, policy.FRAME_SIZE), dtype=np.float32)
            draws = np.empty((0, 5), dtype=np.float32)
        row["condition_sha256"] = physical["sha256"]
        records.append(dict(windows=windows, latents=draws[:, :3], votes=draws[:, 3], old_logp=draws[:, 4], row=row))
    return records
