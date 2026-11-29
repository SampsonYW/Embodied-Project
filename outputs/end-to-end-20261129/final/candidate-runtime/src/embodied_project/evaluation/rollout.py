"""Single-episode Gymnasium loop shared by suites and seeded policy checks."""
from dataclasses import dataclass


@dataclass(frozen=True)
class EpisodeResult:
    seed: int
    success: bool
    num_steps: int
    termination_reason: str


def play_episode(env, policy, seed, *, options=None, transform=None, observe=None, stop_requested=None, actuate=None,
                 policy_input=None):
    kwargs = {"options": options} if options is not None else {}
    obs, info = env.reset(seed=seed, **kwargs)
    if hasattr(policy, "reset"):
        policy.reset()
    step, terminated, truncated = 0, False, False
    control_failure = None
    transition = {}
    while True:
        stopping = not (terminated or truncated) and stop_requested is not None and stop_requested()
        if transform is not None:
            obs = transform(obs)
        if observe is not None:
            observe(step, obs, {**info, **transition, "episode_end": terminated or truncated or stopping})
        if stopping:
            return EpisodeResult(seed, False, step, "user_stop")
        if terminated or truncated:
            break
        action = policy(policy_input(obs) if policy_input else obs)
        obs, reward, terminated, truncated, info = env.step(actuate(action) if actuate is not None else action)
        control_failure = getattr(policy, "diagnostics", {}).get("control_failure")
        terminated = terminated or bool(control_failure)
        transition = {"commanded_action": action, "reward": reward,
                      "terminated": terminated, "truncated": truncated}
        if control_failure:
            transition["control_failure"] = control_failure
        step += 1
    success = bool(info["task_metrics"]["success"])
    reason = "success" if success else control_failure or ("time_limit" if truncated else "terminated")
    return EpisodeResult(seed, success, step, reason)


def evaluate_policy(env, policy, seeds):
    return [play_episode(env, policy, seed) for seed in seeds]
