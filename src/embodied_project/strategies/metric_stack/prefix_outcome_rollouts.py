"""Sample the six-axis Stack prefix inside its deployed, frozen placement policy."""

from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np
import torch

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.metric_contact import policy as contact
from embodied_project.strategies.metric_contact.outcome_gradient import configure_precision, draw_action
from embodied_project.strategies.metric_contact.outcome_rollouts import ContactPrefix, compare
from embodied_project.strategies.neural_contact.local_policy import decode_action
from . import policy
from .sampler import RIGHT, StackSampler


class PrefixDecisions:
    """Record only samples consumed by the original actor executor and applied to its arm."""

    def __init__(self, coarse, audit, generator):
        self.coarse, self.audit, self.generator = coarse, audit, generator
        self.windows, self.samples = [], []
        self.phases = Counter()
        self.pending = self.last_step = None
        self.steps = 0

    def draw(self, decision):
        if self.pending is not None or decision.arm != "right" or decision.phase not in (1, 2, 5):
            raise ValueError("Unexpected or unconsumed six-axis action in the Stack grasp prefix")
        device = next(self.coarse.actor.parameters()).device
        window = torch.as_tensor(decision.window, dtype=torch.float32, device=device)[None]
        self.audit.before_draw(window)
        action, latent, logp = draw_action(self.coarse.actor, window, self.generator)
        raw = action[0].detach().cpu().numpy()
        self.pending = (decision, raw, decode_action(decision.nominal, raw),
                        torch.cat((latent, logp[:, None]), dim=1)[0].detach().cpu().numpy())
        return raw

    def observe(self, state, info):
        self.steps += 1
        self.audit.observe(state, info)
        if self.pending is None:
            return
        decision, raw, joint, sample = self.pending
        if self.coarse.last_decision is not decision or self.coarse.last_action is None:
            raise ValueError("Stack prefix sampled an action which the deployed executor did not consume")
        for actual, expected in ((self.coarse.last_action, raw), (info["commanded_action"][RIGHT], joint),
                                 (info["executed_target_joint_position"][RIGHT], joint)):
            np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=0,
                                       err_msg="Issued or applied Stack prefix command differs from its on-policy sample")
        self.windows.append(decision.window.copy())
        self.samples.append(sample)
        self.phases[decision.phase] += 1
        self.last_step, self.pending = self.steps, None

    def record(self, row):
        if (self.pending is not None or self.steps != row["steps"] or row["partial"]
                or row["shaped_return"] != float(row["success"]) or type(row["success"]) is not bool):
            raise ValueError("Incomplete Stack episode or reward other than official whole-episode success")
        n = len(self.windows)
        windows = np.asarray(self.windows, dtype=np.float32).reshape(n, contact.HISTORY, contact.FRAME_SIZE)
        samples = np.asarray(self.samples, dtype=np.float32).reshape(n, 7)
        # The wrapped Stack sampler also reports the downstream deterministic placement clock.
        row["precision_decisions"] = row["decisions"]
        row["precision_last_decision_step"] = row.pop("last_decision_step")
        for key in ("final_transition_steps", "final_transition_reward", "final_bootstrap",
                    "course_reward_credit_to_last_action"):
            row["precision_" + key] = row.pop(key)
        row.update(decisions=n, prefix_decisions_by_phase=dict(self.phases), last_decision_step=self.last_step,
                   final_transition_steps=None if not n else self.steps - self.last_step + 1,
                   final_transition_reward=float(row["success"]) if n else None, final_bootstrap=0. if n else None,
                   course_reward_credit_to_last_action=float(row["success"]) if n else None,
                   stochastic=True, precision_stochastic=False,
                   camera_condition="normal" if row["seed"] % 3 == 0 else "strong")
        return dict(windows=windows, latents=samples[:, :6], old_logp=samples[:, 6], row=row)


class PrefixSampler(StackSampler):
    def reset(self, seed):
        case, physics, state, metrics = super().reset(seed)
        audit = ContactPrefix(physics, state, [body for body, *_ in self.physics])
        coarse = self.policy.prefix
        self.decision_trace = PrefixDecisions(coarse, audit, self.generator)
        # LocalPolicy.act calls override only on a prepared deployable local decision.
        coarse.override = self.decision_trace.draw
        physics.observe_transition = self.decision_trace.observe
        return case, physics, state, metrics


def initialize(root, bc, signature, device):
    global _settings
    configure_precision()
    torch.set_num_threads(1)
    root, bc = Path(root), Path(bc)
    if digest(bc) != signature:
        raise ValueError("Frozen Stack placement BC changed before collection")
    fine, meta = policy.load_actor(bc, task="stack")
    if meta["stage"] != "metric_stack_physical_bc":
        raise ValueError("The downstream placement policy must be the deterministic four-axis BC")
    fixed_weights = {k: v.detach().cpu().numpy() for k, v in fine.state_dict().items()}
    _settings = root, meta, device, fixed_weights


def group(job):
    version, weights, seed, streams = job
    if seed % 3 == 1 or len(streams) < 2 or len(set(streams)) != len(streams):
        raise ValueError("Prefix groups require native normal/strong observations and independent action streams")
    root, meta, device, fine_weights = _settings
    records = []
    for stream in streams:
        sampler = PrefixSampler(root, meta, device, 1., 0., 0., None, observation_only=True)
        with closing(sampler.env):
            sampler.policy.prefix.actor.load_state_dict({k: torch.as_tensor(v) for k, v in weights.items()})
            sampler.generator = torch.Generator(device=device).manual_seed(int(stream))
            _, row = sampler.collect((version, fine_weights, seed, stream, float("inf"), False))
            record = sampler.decision_trace.record(row)
            condition, trace = sampler.condition, sampler.decision_trace.audit.finish()
            if not records:
                initial, reference = condition, trace
            row.update(prefix_audit=compare(initial, condition, reference, trace, noise_enabled=False),
                       condition_sha256=condition["sha256"], action_noise_std_rad=0.)
        records.append(record)
    return records
