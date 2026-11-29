"""Paired on-policy parameter search. Privileged metrics are used only to score rollouts."""
from dataclasses import dataclass
from hashlib import sha256
import json

import cv2
import numpy as np

from .geometry import cell_center
from .policy import make_policy
from .residual import Residual
from .settings import DEFAULT_ESTIMATOR
from embodied_project.policy.observations import camera_observation
from embodied_project.perception.estimators import estimator_spec
from embodied_project.rig import LEFT_CELL, LIFT_CELL
from embodied_project.sim.actuation import JointActuator
from embodied_project.tasks import TASKS


@dataclass(frozen=True)
class Trial:
    seed: int
    shift: tuple
    gain: tuple
    noise_seed: int

    @classmethod
    def sample(cls, rng, seed, randomized):
        shift = tuple(rng.uniform(-5., 5., 2))
        gain = tuple(rng.uniform(0.77, 1.19, 3))
        noise_seed = int(rng.integers(2**32))
        return cls(int(seed), shift if randomized else (0., 0.), gain if randomized else (1., 1., 1.), noise_seed)

    def image(self, rgb):
        if self.shift == (0., 0.):
            return rgb
        warp = np.float32([[1, 0, self.shift[0]], [0, 1, self.shift[1]]])
        rgb = cv2.warpAffine(rgb, warp, (rgb.shape[1], rgb.shape[0]), borderMode=cv2.BORDER_REPLICATE)
        return np.clip(rgb.astype(np.float32) * np.array(self.gain, dtype=np.float32), 0, 255).astype(np.uint8)


def shaped_return(task, success, metrics, peak):
    score = 4.0 * success
    if task == "lift":
        return score + min(1., peak / 0.06) + 0.1 * metrics["max_simultaneous_contacting_fingers"]
    if task == "stack":
        closeness = np.exp(-metrics["center_offset_m"] / 0.025)
        return score + min(1., peak / 0.07) * 0.5 + closeness + 0.4 * metrics["stack_supported"]
    for name, cell in (("red", LIFT_CELL), ("green", LEFT_CELL)):
        distance = np.linalg.norm(metrics[name + "_position_m"][:2] - cell_center(cell))
        score += metrics[name + "_in_target"] + 0.3 * np.exp(-distance / 0.08)
    return score


def rollout(env, task, weights, trial, stopped, noise_std, build_estimator):
    # Candidates share the scene; each distinct policy draws its own joint noise.
    model_seed = int.from_bytes(sha256(np.asarray(weights, dtype="<f8").tobytes()).digest()[:4], "little")
    actuator_seed = int(np.random.SeedSequence([trial.noise_seed, model_seed]).generate_state(1)[0])
    actuator = JointActuator(TASKS[task].arms, actuator_seed, noise_std)
    policy = make_policy(task, Residual(weights), build_estimator())
    obs, _ = env.reset(seed=trial.seed)
    peak = 0.
    for step in range(env.unwrapped.max_episode_steps):
        if step % 16 == 0 and stopped():
            return None
        cameras = policy.required_cameras
        images = env.unwrapped.capture_images(cameras)
        obs = camera_observation(obs, {name: trial.image(image) for name, image in images.items()})
        action = policy(obs)
        obs, reward, end, limit, info = env.step(actuator(action))
        m = info["task_metrics"]
        if task == "lift":
            peak = max(peak, m["cube_bottom_height_m"])
        elif task == "stack":
            peak = max(peak, m["red_position_m"][2] - 0.015)
        if end or limit:
            return float(shaped_return(task, bool(reward), m, peak)), int(m["success"]), step + 1
    raise RuntimeError("The environment failed to terminate at its declared horizon")


def train(context, options):
    estimator = options.get("estimator", DEFAULT_ESTIMATOR)
    build_estimator = estimator_spec(estimator, context.root).build
    rng = np.random.default_rng(context.seed)
    validation_rng = np.random.default_rng(827)
    validation = [Trial.sample(validation_rng, 500 + i, bool(i % 2)) for i in range(16)]
    selection_rng = np.random.default_rng(2718)
    selection = [Trial.sample(selection_rng, 650 + i, bool(i % 2)) for i in range(32)]
    weights = np.zeros(Residual.shape)
    chosen = weights.copy()
    best = (-1., -1.)
    count = steps = 0
    path = context.directory / "residual.json"
    trace = context.directory / "selection.jsonl"
    context.record_metadata(device="cpu", algorithm="antithetic random search",
                            actuation={"distribution": "independent zero-mean Gaussian", "std_rad": options["action_noise_std_rad"]},
                            validation_seeds=[t.seed for t in validation],
                            selection_seeds=[t.seed for t in selection], training_seed_range=[0, 199], estimator=estimator, cameras=list(build_estimator().cameras), units="metres")
    cv2.setNumThreads(1)
    with context.environment(cameras=True, on_demand=True) as env:
        def evaluate(candidate, trials):
            nonlocal count, steps
            rows = []
            for trial in trials:
                result = rollout(env, context.task, candidate, trial, context.stop_requested, options["action_noise_std_rad"], build_estimator)
                if result is None:
                    return None
                total, success, length = result
                rows.append((total, success))
                count += 1
                steps += length
            return np.array(rows)

        for iteration in range(options["iterations"] + 1):
            if context.stop_requested():
                break
            if iteration:
                trials = [Trial.sample(rng, rng.integers(200), bool((i + iteration) % 2))
                          for i in range(options["layouts"])]
                directions = rng.normal(size=(options["directions"], *Residual.shape))
                if context.task == "lift":
                    directions[:, 1] = 0  # Lift has no placement phase.
                rewards = []
                for direction in directions:
                    pair = []
                    for sign in (1, -1):
                        samples = evaluate(weights + sign * options["noise"] * direction, trials)
                        if samples is None:
                            return {"weights": path, "selection": trace} if trace.exists() else {}
                        pair.append(float(samples[:, 0].mean()))
                    rewards.append(pair)
                returns = np.asarray(rewards)
                elite = np.argsort(returns.max(axis=1))[-max(1, len(directions)//2):]
                scale = returns[elite].std()
                if scale > 1e-6:
                    delta = (returns[elite, 0] - returns[elite, 1]) @ directions[elite].reshape(len(elite), -1)
                    weights = np.clip(weights + options["step_size"] * delta.reshape(Residual.shape) / (len(elite)*scale), -2.5, 2.5)
            evaluation = evaluate(weights, validation)
            if evaluation is None:
                break
            mean_return, rate = evaluation.mean(axis=0)
            selected = (rate, mean_return) > best
            if selected:
                best, chosen = (rate, mean_return), weights.copy()
                Residual(chosen, estimator=estimator).save(path, context.task)
            with trace.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"iteration": iteration, "selected": bool(selected),
                                         "validation": evaluation.tolist(), "weights": weights.tolist()}) + "\n")
            context.report(iteration, validation_success=float(rate), validation_return=float(mean_return),
                           selected_success=float(best[0]), episodes=count, control_steps=steps)
        if not context.stop_requested():
            nominal = evaluate(np.zeros(Residual.shape), selection)
            fitted = evaluate(chosen, selection) if nominal is not None else None
            if fitted is not None:
                initial_rate = float(nominal[:, 1].mean())
                fitted_rate = float(fitted[:, 1].mean())
                use_residual = fitted_rate > initial_rate
                Residual(chosen if use_residual else None, estimator=estimator).save(path, context.task)
                # Preserve the fitted candidate as well as the selected deployment parameters.
                Residual(chosen, estimator=estimator).save(context.directory / "candidate.json", context.task)
                context.record_metadata(selection_result={
                    "metric": "成功率", "format": "percent", "selected": "候选残差" if use_residual else "纯几何控制",
                    "candidates": [{"label": "纯几何控制", "value": initial_rate}, {"label": "候选残差", "value": fitted_rate}]})
                with trace.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"fold": "selection", "nominal": nominal.tolist(), "fitted": fitted.tolist(),
                                             "use_residual": use_residual}) + "\n")
                context.report(options["iterations"] + 1, selection_nominal=initial_rate, selection_fitted=fitted_rate,
                               use_residual=float(use_residual), episodes=count, control_steps=steps)
    result = {"weights": path, "selection": trace} if trace.exists() else {}
    if (context.directory / "candidate.json").is_file():
        result["candidate"] = context.directory / "candidate.json"
    return result
