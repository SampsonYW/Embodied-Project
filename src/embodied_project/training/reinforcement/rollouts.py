"""Fresh paired Lift and Sort worlds for on-policy groups scored by official completion."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from embodied_project.conventions import DEFAULT_ACTION_NOISE_STD_RAD
from embodied_project.artifacts import digest
import embodied_project.controllers.stage_feedback as feedback
import embodied_project.policy.contact.policy as policy
from embodied_project.training.reinforcement.layouts import AuditSampler
from embodied_project.training.reinforcement.distribution import configure_precision, draw_action
from embodied_project.training.reinforcement.noise_trace import Prefix as NoiseTrace


# SAPIEN replay tolerances in the physical units of the inspected state.
TOLERANCES = dict(joints=2e-4, joint_velocity=.02, cube_position=.0001, cube_rotation=.002,
                  linear_velocity=.002, angular_velocity=.02, command=2e-5, drive_target=2e-5)


class ContactPrefix:
    def __init__(self, physics, state, bodies):
        self.robots, self.cubes, self.bodies = physics.robots, physics.cubes, bodies
        self.data = {k: [] for k in TOLERANCES}
        self.window = None
        self.noise = NoiseTrace()
        physics.actuate = self.noise.actuator(physics.actuate)
        physics.observe_transition = self.observe
        self._physical_state(state)

    def _physical_state(self, state):
        poses = np.stack([cube.get_pose().to_transformation_matrix() for cube in self.cubes])
        self.data["joints"].append(np.array(state["joint_position"], copy=True))
        self.data["joint_velocity"].append(np.stack([r.get_qvel() for r in self.robots]))
        self.data["cube_position"].append(poses[:, :3, 3].copy())
        self.data["cube_rotation"].append(poses[:, :3, :3].copy())
        self.data["linear_velocity"].append(np.stack([b.linear_velocity for b in self.bodies]))
        self.data["angular_velocity"].append(np.stack([b.angular_velocity for b in self.bodies]))

    def observe(self, state, info):
        if self.window is None:
            self.data["command"].append(np.array(info["commanded_action"], copy=True))
            self.data["drive_target"].append(np.array(info["executed_target_joint_position"], copy=True))
            self._physical_state(state)

    def before_draw(self, windows):
        if self.window is None:
            self.window = windows[0].detach().cpu().numpy().copy()

    def finish(self):
        return dict(series={k: np.asarray(rows) for k, rows in self.data.items()},
                    first_window=self.window, noise=self.noise.noise_draws)


class GroupSampler(AuditSampler):
    def reset(self, seed):
        case, physics, state, metrics = super().reset(seed)
        self.prefix_audit = ContactPrefix(physics, state, [body for body, *_ in self.physics])
        return case, physics, state, metrics


def compare(initial, condition, first, other, *, noise_enabled=True):
    if initial["sha256"] != condition["sha256"] or initial["actuator_seed"] != condition["actuator_seed"]:
        raise ValueError("Layout group received different camera, physics or actuator conditions")
    for field in ("joints", "cubes"):
        np.testing.assert_allclose(initial[field], condition[field], atol=1e-6, rtol=0)
    left, right = first["first_window"], other["first_window"]
    if (left is None) != (right is None):
        raise ValueError("Only one trajectory in the layout group reached a contact decision")
    if left is not None:
        np.testing.assert_allclose(left, right, atol=2e-4, rtol=0, err_msg="Different first actor observation")
    errors = {}
    for field, tol in TOLERANCES.items():
        a, b = first["series"][field], other["series"][field]
        if a.shape != b.shape:
            raise ValueError(f"Frozen pre-contact prefix length changed for {field}")
        error = float(np.max(np.abs(a-b), initial=0.))
        if not np.isfinite(error) or error > tol:
            raise ValueError(f"Frozen pre-contact {field} mismatch: {error} exceeds {tol}")
        errors[field] = error
    common = min(len(first["noise"]), len(other["noise"]))
    if noise_enabled and (not common or first["noise"][:common] != other["noise"][:common]):
        raise ValueError("Different actuator-noise samples at a common physical step")
    if not noise_enabled and (first["noise"] or other["noise"]):
        raise ValueError("A camera-only trajectory drew unrequested actuator noise")
    return dict(prefix_steps=len(other["series"]["command"]), reached=left is not None, max_errors=errors,
                common_noise_steps=common, common_noise_sha256=sha256(b"".join(other["noise"][:common])).hexdigest())


def initialize(root, meta, device, bc_path, observation_only=False):
    global _settings
    configure_precision()
    root = Path(root).resolve()
    if meta["task"] not in ("lift", "sort"):
        raise ValueError("Six-axis outcome groups support Lift and Sort")
    _, saved = policy.load_actor(root / bc_path, task=meta["task"])
    keys = ("format", "vision_sha256", "planner_sha256", "camera_stride")
    if (saved["stage"] != "metric_physical_bc" or any(meta.get(k) != saved[k] for k in keys)
            or feedback.control_fields(meta["task"], meta) != feedback.control_fields(meta["task"], saved)
            or digest(root / f"configs/policies/{meta['task']}.json") != saved["planner_sha256"]):
        raise ValueError("Collector and physical BC disagree on the fixed planner, vision or contact controls")
    _settings = root, meta, device, observation_only
    torch.set_num_threads(1)


def record_episode(transitions, draws, row):
    if (row["partial"] or row["censored"] or not row["stochastic"] or not isinstance(row["success"], bool)
            or len(transitions) != len(draws) or len(draws) != row["decisions"]):
        raise ValueError("Incomplete contact trajectory")
    if row["shaped_return"] != float(row["success"]):
        raise ValueError("Outcome trajectory received a reward other than official course success")
    if row.get("task") == "sort" and row["success"] and not (
            row["final_red_in_target"] and row["final_green_in_target"] and row["final_stable"] and not row["final_robot_contact"]):
        raise ValueError("A successful Sort trajectory must end with both placed, stable and released cubes")
    if transitions:
        if (transitions[-1][4] != 0 or any(t[2] != 0 for t in transitions[:-1])
                or transitions[-1][2] != float(row["success"])):
            raise ValueError("Course result was not assigned exactly to the final contact decision")
        windows = np.stack([t[0] for t in transitions])
        actions = np.stack([t[1] for t in transitions])
        samples = torch.cat(draws).cpu().numpy()
        sampled, latents, old_logp = samples[:, :6], samples[:, 6:12], samples[:, 12]
        if not np.isfinite(samples).all():
            raise ValueError("Nonfinite six-axis exploration sample or likelihood")
        np.testing.assert_allclose(np.tanh(latents), sampled, atol=2e-6, rtol=0)
        np.testing.assert_allclose(actions, sampled, atol=2e-6, rtol=0,
                                   err_msg="Deployed normalized decision differs from the recorded action draw")
    else:
        windows = np.empty((0, policy.HISTORY, policy.FRAME_SIZE), dtype=np.float32)
        latents = np.empty((0, 6), dtype=np.float32)
        old_logp = np.empty((0,), dtype=np.float32)
    return dict(windows=windows, latents=latents, old_logp=old_logp, row=row)


def group(job):
    version, weights, seed, action_seeds = job
    if len(action_seeds) < 2 or len(set(action_seeds)) != len(action_seeds):
        raise ValueError("A layout group needs two or more distinct actor RNG seeds")
    root, meta, device, observation_only = _settings
    records = []
    for action_seed in action_seeds:
        sampler = GroupSampler(root, meta, device, 1., 0. if observation_only else DEFAULT_ACTION_NOISE_STD_RAD,
                               0., None, observation_only=observation_only)
        generator = torch.Generator(device=device).manual_seed(int(action_seed))
        draws = []
        def draw(actor, windows):
            sampler.prefix_audit.before_draw(windows)
            command, latent, logp = draw_action(actor, windows, generator)
            draws.append(torch.cat((command, latent, logp[:, None]), dim=1))
            return command
        with closing(sampler.env):
            transitions, row = sampler.collect((version, weights, int(seed), int(action_seed), float("inf"), True),
                                               action_sampler=draw)
            condition, prefix = sampler.condition, sampler.prefix_audit.finish()
        if len(prefix["noise"]) != (0 if observation_only else row["steps"]):
            raise ValueError("Actuator noise draws differ from the training protocol")
        if not records:
            reference, initial = prefix, condition
        row.update(task=meta["task"], condition_sha256=condition["sha256"], actuator_seed=condition["actuator_seed"],
                   prefix_audit=compare(initial, condition, reference, prefix, noise_enabled=not observation_only),
                   strength=(0., .55, 1.)[seed % 3])
        records.append(record_episode(transitions, draws, row))
    return records
