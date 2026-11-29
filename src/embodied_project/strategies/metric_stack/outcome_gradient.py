"""On-policy scores for Stack placement using one binary course result per episode."""

from math import atanh

import torch
from torch.distributions import Bernoulli, Normal

from embodied_project.strategies.control.outcome import leave_one_out, recorded as _recorded, trajectory_score_loss
from .policy import SCHEMA, project_cube


def _distributions(actor, windows):
    mean, log_std = actor.distribution(_recorded(windows))
    motion = Normal(mean[:, :3], log_std[:, :3].exp(), validate_args=False)
    logits = 2 * (mean[:, 3] - atanh(SCHEMA["release_threshold"]))
    return motion, Bernoulli(logits=logits, validate_args=False)


def _joint_logp(motion, release, latent_xyz, vote):
    return motion.log_prob(latent_xyz).sum(dim=-1) + release.log_prob(vote)


def draw_action(actor, windows, generator=None):
    """Draw bounded XYZ and a release vote. Return the command, latent XYZ, bit and score.

    The command uses the executor's -1/+1 convention for holding/releasing. The
    recorded bit is float 0/1. Only the returned log probability carries gradients.
    Supply a torch.Generator on the actor's device for a separate trajectory stream.
    """
    motion, release = _distributions(actor, windows)
    with torch.no_grad():
        noise = torch.randn(motion.loc.shape, device=motion.loc.device, dtype=motion.loc.dtype,
                            generator=generator)
        latent_xyz = motion.loc + motion.scale * noise
        vote = torch.bernoulli(release.probs, generator=generator)
        xyz, _ = project_cube(latent_xyz.tanh())
        executed = torch.cat((xyz, (2 * vote - 1).unsqueeze(-1)), dim=-1)
    return executed, latent_xyz, vote, _joint_logp(motion, release, latent_xyz, vote)


def log_probability(actor, windows, latent_xyz, vote):
    """Joint log density/mass of the stored pre-tanh Gaussian draw and Bernoulli bit.

    For a fixed draw, tanh and project_cube have a parameter-independent Jacobian.
    Its log determinant cancels in policy likelihood ratios and has zero score
    gradient. Storing the latent also avoids inverting numerically saturated XYZ.
    """
    motion, release = _distributions(actor, windows)
    latent_xyz = _recorded(latent_xyz, motion.loc)
    vote = _recorded(vote, release.logits)
    if latent_xyz.shape != motion.loc.shape or vote.shape != release.logits.shape:
        raise ValueError("Expected a [batch,3] motion latent and one release bit per decision")
    if not torch.isfinite(latent_xyz).all() or not ((vote == 0) | (vote == 1)).all():
        raise ValueError("Expected finite motion latents and binary release votes")
    return _joint_logp(motion, release, latent_xyz, vote)


def score_loss(actor, windows, latent_xyz, votes, advantages, episode_count):
    """Negative on-policy score estimate for one synchronous batch.

    Pass one window, latent, vote and its own trajectory's repeated advantage per
    decision. Summing over these rows sums the log scores within each trajectory.
    The denominator counts all complete sampled episodes, including zero-decision
    episodes. Keep the generating actor fixed until this batch's score has been
    accumulated.
    """
    logp = log_probability(actor, windows, latent_xyz, votes)
    return trajectory_score_loss(logp, advantages, episode_count)
