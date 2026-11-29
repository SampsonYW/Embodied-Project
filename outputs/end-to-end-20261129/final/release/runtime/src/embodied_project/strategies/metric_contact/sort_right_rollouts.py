"""Native Sort trajectories with sampled right actions and the source BC on every left action."""

from contextlib import closing
from pathlib import Path

import numpy as np
import torch

from embodied_project.conventions import ARM_INDEX
from embodied_project.policy.artifacts import digest
from . import outcome_rollouts as ordinary, policy
from .outcome_gradient import configure_precision, draw_action
from .sort_right_policy import left_rows


class ArmDecisions:
    def __init__(self, active, frozen, audit, generator):
        self.active, self.frozen, self.audit, self.generator = active, frozen, audit, generator
        self.right_windows, self.right_samples = [], []
        self.steps = self.left_count = 0
        self.pending = self.last_right_step = None

    def draw(self, right, windows):
        if self.pending is not None or len(windows) != 1:
            raise ValueError("A paired Sort decision was left unconsumed")
        left = bool(left_rows(windows)[0])
        if left:
            action, sample = self.frozen(windows), None
        else:
            self.audit.before_draw(windows)
            action, latent, logp = draw_action(right, windows, self.generator)
            sample = torch.cat((latent, logp[:, None]), dim=1)[0].detach().cpu().numpy()
        self.pending = (left, windows[0].detach().cpu().numpy().copy(), action[0].detach().cpu().numpy().copy(), sample)
        return action

    def observe(self, state, info):
        self.steps += 1
        self.audit.observe(state, info)
        if self.pending is None:
            return
        left, window, raw, sample = self.pending
        arm = "left" if left else "right"
        d = self.active.last_decision
        if d is None or d.arm != arm or not np.array_equal(d.window, window):
            raise ValueError("Deployed Sort arm or observations differ from their sampled/frozen branch")
        joint = policy.decode_action(d.nominal, raw)
        for actual, expected in ((self.active.last_action, raw), (info["commanded_action"][ARM_INDEX[arm]], joint),
                                 (info["executed_target_joint_position"][ARM_INDEX[arm]], joint)):
            np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-6,
                                       err_msg=f"Applied {arm} Sort command differs from its recorded source")
        if left:
            self.left_count += 1
        else:
            self.right_windows.append(window)
            self.right_samples.append(sample)
            self.last_right_step = self.steps
        self.pending = None

    def record(self, transitions, row):
        n, m = len(self.right_samples), self.left_count
        if (self.pending is not None or row["partial"] or row["censored"] or not row["stochastic"]
                or len(transitions) != n + m or row["decisions"] != n + m or self.steps != row["steps"]
                or type(row["success"]) is not bool or row["shaped_return"] != float(row["success"])):
            raise ValueError("Incomplete Sort arm trajectory or invalid whole-course reward")
        if row["success"] and not (row["final_red_in_target"] and row["final_green_in_target"]
                                   and row["final_stable"] and not row["final_robot_contact"]):
            raise ValueError("Sort success requires both cubes stably placed and released")
        if transitions and (any(t[2] != 0. for t in transitions[:-1]) or transitions[-1][2] != float(row["success"])
                            or transitions[-1][4] != 0.):
            raise ValueError("Sort reward must be the single official terminal outcome")
        for arm, count in (("right", n), ("left", m)):
            if count != sum(row["decisions_by_arm_skill"].get(f"{arm}:{s}", 0) for s in ("pick", "place")):
                raise ValueError("Per-arm transition counts differ from the executing controller")
        windows = np.asarray(self.right_windows, dtype=np.float32).reshape(n, policy.HISTORY, policy.FRAME_SIZE)
        samples = np.asarray(self.right_samples, dtype=np.float32).reshape(n, 7)
        row.update(controller_decisions=n+m, decisions=n, right_decisions=n, frozen_left_decisions=m,
                   last_right_decision_step=self.last_right_step,
                   right_decision_to_end_steps=None if not n else row["steps"]-self.last_right_step+1,
                   reward_for_right_trajectory=float(row["success"]),
                   camera_condition="strong" if row["seed"] % 3 == 2 else "normal")
        return dict(windows=windows, latents=samples[:, :6], old_logp=samples[:, 6], row=row)


class ArmSampler(ordinary.GroupSampler):
    def reset(self, seed):
        case, physics, state, metrics = super().reset(seed)
        self.routed_draws = ArmDecisions(self.policy, self.frozen, self.prefix_audit, self.generator)
        physics.observe_transition = self.routed_draws.observe
        return case, physics, state, metrics


def initialize(root, meta, device, bc, signature):
    global _settings
    root, bc = Path(root), Path(bc)
    configure_precision()
    torch.set_num_threads(1)
    frozen, saved = policy.load_actor(bc, task="sort", device=device)
    if (digest(bc) != signature or saved["stage"] != "metric_physical_bc" or meta["task"] != "sort"
            or any(meta.get(k) != saved.get(k) for k in
                   ("format", "vision_sha256", "planner_sha256", "camera_stride", "feedback", "retry_monitor_sha256"))
            or digest(root/"configs/policies/sort.json") != saved["planner_sha256"]):
        raise ValueError("Right/left roles must start from the same registered Sort BC and controller")
    _settings = root, meta, device, frozen.eval().requires_grad_(False)


def group(job):
    version, weights, seed, streams = job
    if seed % 3 == 1 or len(streams) < 2 or len(set(streams)) != len(streams):
        raise ValueError("Expected a native normal/strong layout and distinct actor RNG streams")
    root, meta, device, left = _settings
    records = []
    for stream in streams:
        sampler = ArmSampler(root, meta, device, 1., 0., 0., None, observation_only=True)
        with closing(sampler.env):
            sampler.frozen, sampler.generator = left, torch.Generator(device=device).manual_seed(int(stream))
            transitions, row = sampler.collect((version, weights, seed, stream, float("inf"), True),
                                              action_sampler=lambda a, w: sampler.routed_draws.draw(a, w))
            record = sampler.routed_draws.record(transitions, row)
            condition, prefix = sampler.condition, sampler.prefix_audit.finish()
            if not records:
                reference, initial = prefix, condition
            row.update(task="sort", strength=float(seed % 3 == 2), condition_sha256=condition["sha256"],
                       actuator_seed=condition["actuator_seed"], action_noise_std_rad=0.,
                       prefix_audit=ordinary.compare(initial, condition, reference, prefix, noise_enabled=False))
        records.append(record)
    return records
