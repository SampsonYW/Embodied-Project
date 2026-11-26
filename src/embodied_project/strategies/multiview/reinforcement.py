"""Collect randomized simulator transitions and fit a recurrent policy with SAC."""
from collections import deque

import numpy as np
import torch

from .contract import Contract
from .feedback import Feedback
from .model import Actor, load_actor, save_actor, select_device
from .sac import Learner, ReplayBuffer, Transition
from .simulation import CAMERA_RANGES, SimEpisode, sample_case, shaped_reward


def transitions(sim, feedback, choose, gamma, shaping):
    feedback.reset()
    observation, metrics = sim.reset()
    window = feedback.observe(observation)
    state, potential = sim.critic_input(observation, feedback.previous, metrics)
    while True:
        action = choose(window)
        target = feedback.command(observation["joint_position"], action)
        observation, reward, terminal, truncated, metrics = sim.step(target)
        next_window = feedback.observe(observation)
        next_state, next_potential = sim.critic_input(observation, feedback.previous, metrics)
        value = shaped_reward(reward, potential, next_potential, gamma, terminal, shaping)
        yield (Transition(window, next_window, state, next_state, action, value, terminal),
               terminal or truncated, bool(metrics["success"]))
        if terminal or truncated:
            return
        window, state, potential = next_window, next_state, next_potential


def train(context, options):
    size, capacity = options["batch_size"], options["replay_capacity"]
    warmup, budget = options["warmup_steps"], options["steps"]
    if capacity < size or budget < max(warmup, size):
        raise ValueError("回放容量必须容纳一个批次，控制步预算必须覆盖预热和首个批次。")
    torch.manual_seed(context.seed)
    # Keep layout draws independent of replay sampling and exploration draws.
    rng_case, rng_action, rng_replay = (np.random.default_rng(s) for s in np.random.SeedSequence(context.seed).spawn(3))
    device = select_device(options["device"])
    initial = options.get("initial_actor")
    actor = (load_actor(context.root / initial, context.task, device) if initial else
             Actor(Contract.nominal(context.task), imagenet=True).to(device))
    actor.eval()
    feedback = Feedback(actor)
    replay = ReplayBuffer(capacity)
    context.record_metadata(contract=actor.contract.manifest(), device=str(device),
                            backbone="fixed_during_sac", initial_actor=initial or "ImageNet ResNet-18",
                            randomization_at_unit_strength=CAMERA_RANGES)
    step, updates, episodes = 0, 0, 0
    recent_success = deque(maxlen=100)
    learner, losses = None, {}

    def choose(window):
        if not initial and step < warmup:
            return rng_action.uniform(-1, 1, actor.contract.actions).astype(np.float32)
        return feedback.choose(window, explore=True)

    while step < budget and not context.stop_requested():
        case = sample_case(context.task, rng_case, options["randomization_strength"])
        with context.environment(cameras=True, on_demand=True, scene=case.scene) as env:
            sim = SimEpisode(env, actor.contract, case, options["action_noise_std_rad"])
            samples = transitions(sim, feedback, choose, options["gamma"], options["shaping_weight"])
            for row, ended, success in samples:
                replay.add(row)
                step += 1
                if ended:
                    recent_success.append(success)
                    episodes += 1
                if step >= warmup and len(replay.rows) >= size:
                    if learner is None:
                        learner = Learner(actor, len(row.state), options)
                    for _ in range(options["updates_per_step"]):
                        losses = learner.update(replay.sample(rng_replay, size, device))
                        updates += 1
                if step % options["report_interval"] == 0 or step == budget:
                    metrics = dict(episodes=episodes, updates=updates, **losses)
                    if recent_success:
                        metrics["collection_success"] = float(np.mean(recent_success))
                    context.report(step, **metrics)
                if updates and step % options["save_interval"] == 0:
                    save_actor(actor, context.directory / "actor.pt")
                if step >= budget or context.stop_requested():
                    break
    if updates:
        save_actor(actor, context.directory / "actor.pt")
        return {"actor": "actor.pt"}
    return {}
