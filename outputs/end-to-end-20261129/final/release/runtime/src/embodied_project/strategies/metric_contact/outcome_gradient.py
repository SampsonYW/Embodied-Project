"""Score the six continuous bounded joint corrections of a metric contact BC actor."""

from math import log, pi

import torch

from embodied_project.strategies.control.outcome import recorded, leave_one_out


def configure_precision():
    """Use IEEE float32 for both the one-window collector and batched learner."""
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return dict(float32_matmul_precision=torch.get_float32_matmul_precision(),
                cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                cudnn_allow_tf32=torch.backends.cudnn.allow_tf32)


def latent_logp(mean, log_std, latent):
    """Fixed-latent score. The policy-independent tanh Jacobian cancels in ratios.

    The environment can clip the resulting absolute joint target at a joint limit.
    Keeping the original draw gives the score of the sampled control decision even
    when several commands would yield the same physical target after clipping.
    """
    latent = recorded(latent, mean)
    if latent.shape != mean.shape or mean.ndim != 2 or mean.shape[1] != 6:
        raise ValueError("Expected one six-axis Gaussian latent per contact decision")
    noise = (latent - mean) * (-log_std).exp()
    return (-.5 * (noise.square() + log(2 * pi)) - log_std).sum(dim=-1)


def draw_action(actor, windows, generator=None):
    """Sample the actor's original tanh-Gaussian law with a trajectory-local RNG."""
    mean, log_std = actor.distribution(recorded(windows))
    with torch.no_grad():
        noise = torch.randn(mean.shape, dtype=mean.dtype, device=mean.device, generator=generator)
        latent = mean + log_std.exp() * noise
        command = latent.tanh()
    return command, latent, latent_logp(mean, log_std, latent)


def log_probability(actor, windows, latent):
    return latent_logp(*actor.distribution(recorded(windows)), latent)


def mean_kl_sum(previous, current):
    """Sum conditional KL(old || new) over decisions and all six coordinates."""
    old_mean, old_log_std = previous
    mean, log_std = current
    log_ratio = old_log_std.double() - log_std.double()
    shift = (old_mean.double() - mean.double()) * (-log_std.double()).exp()
    return .5 * (torch.expm1(2 * log_ratio) - 2 * log_ratio + shift.square()).sum()
