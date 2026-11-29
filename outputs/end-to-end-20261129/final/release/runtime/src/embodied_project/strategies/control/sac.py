"""Asymmetric Soft Actor-Critic. Only the two Q networks receive simulator state."""
from copy import deepcopy
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .recurrent import batch_windows


@dataclass
class Transition:
    window: tuple
    next_window: tuple
    state: np.ndarray
    next_state: np.ndarray
    action: np.ndarray
    reward: float
    terminal: bool


class ReplayBuffer:
    """Windows share immutable single-frame embeddings across adjacent transitions."""
    def __init__(self, capacity):
        self.capacity = capacity
        self.rows = []
        self.cursor = 0

    def add(self, item):
        if len(self.rows) < self.capacity:
            self.rows.append(item)
        else:
            self.rows[self.cursor] = item
        self.cursor = (self.cursor + 1) % self.capacity

    def sample(self, rng, count, device):
        rows = [self.rows[i] for i in rng.integers(len(self.rows), size=count)]
        def tensor(field):
            return torch.as_tensor(np.stack([getattr(row, field) for row in rows]), device=device, dtype=torch.float32)
        return (batch_windows([row.window for row in rows], device),
                batch_windows([row.next_window for row in rows], device),
                tensor("state"), tensor("next_state"), tensor("action"), tensor("reward"), tensor("terminal"))


class TwinQ(nn.Module):
    def __init__(self, state_size, action_size):
        super().__init__()
        def head():
            return nn.Sequential(nn.Linear(state_size + action_size, 256), nn.SiLU(),
                                 nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 1))
        self.q1, self.q2 = head(), head()

    def forward(self, state, action):
        values = torch.cat((state, action), dim=-1)
        return self.q1(values).squeeze(-1), self.q2(values).squeeze(-1)


def bellman_target(reward, terminal, gamma, next_q, alpha, next_logp):
    return reward + gamma * (1 - terminal) * (torch.minimum(*next_q) - alpha * next_logp)


def critic_loss(actor, critic, target, batch, gamma, alpha):
    _, following, state, next_state, action, reward, terminal = batch
    with torch.no_grad():
        next_action, logp = actor.sample(*following)
        y = bellman_target(reward, terminal, gamma, target(next_state, next_action), alpha, logp)
    first, second = critic(state, action)
    return F.mse_loss(first, y) + F.mse_loss(second, y)


def actor_loss(actor, critic, batch, alpha):
    window, _, state, *_ = batch
    action, logp = actor.sample(*window)
    value = torch.minimum(*critic(state, action))
    return (alpha * logp - value).mean(), logp


class Learner:
    def __init__(self, actor, state_size, options, *, fixed_encoder=None, capturable=False):
        self.actor = actor
        self.device = next(actor.parameters()).device
        self.critic = TwinQ(state_size, actor.contract.actions).to(self.device)
        self.target = deepcopy(self.critic).requires_grad_(False)
        rate = options["learning_rate"]
        # cuDNN needs a training-mode GRU forward to retain intermediates for backward.
        actor.train()
        # Replay holds backbone features. Keep that extractor fixed throughout online updates.
        if fixed_encoder is not None:
            fixed_encoder.requires_grad_(False).eval()
        adam_options = {"fused": True, "capturable": capturable} if self.device.type == "cuda" else {}
        self.policy_opt = torch.optim.Adam((p for p in actor.parameters() if p.requires_grad), lr=rate, **adam_options)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=rate, **adam_options)
        self.log_alpha = torch.tensor(math.log(0.05), device=self.device, requires_grad=True)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=rate, **adam_options)
        self.gamma, self.tau = options["gamma"], options["tau"]

    def step(self, batch):
        alpha = self.log_alpha.exp().detach()
        q_loss = critic_loss(self.actor, self.critic, self.target, batch, self.gamma, alpha)
        self.critic_opt.zero_grad(set_to_none=True)
        q_loss.backward()
        self.critic_opt.step()
        self.critic.requires_grad_(False)
        loss, logp = actor_loss(self.actor, self.critic, batch, alpha)
        self.policy_opt.zero_grad(set_to_none=True)
        loss.backward()
        self.policy_opt.step()
        self.critic.requires_grad_(True)
        temperature_loss = -(self.log_alpha * (logp.detach() - self.actor.contract.actions)).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        temperature_loss.backward()
        self.alpha_opt.step()
        with torch.no_grad():
            for target, online in zip(self.target.parameters(), self.critic.parameters(), strict=True):
                target.lerp_(online, self.tau)
        return q_loss.detach(), loss.detach(), self.log_alpha.detach().exp()

    @staticmethod
    def metrics(losses):
        return dict(zip(("critic_loss", "actor_loss", "alpha"), torch.stack(losses).tolist(), strict=True))

    def update(self, batch, *, report=True):
        losses = self.step(batch)
        return self.metrics(losses) if report else {}
