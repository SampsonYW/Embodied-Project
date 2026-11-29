"""Initialize from imitation, batch actor inference, and optimize on randomized physics."""
from collections import deque
from time import monotonic

import numpy as np
import torch

from embodied_project.policy.artifacts import digest
from ..control.recurrent import select_device
from .artifacts import load_actor, save_actor
from .replay import ReplayBuffer
from .rollouts import Workers
from .updates import Learner


def frame(reading):
    return np.concatenate((reading.objects.ravel(), reading.proprio))


def train(context, options):
    budget, capacity = options["steps"], options["replay_capacity"]
    size, warmup = options["batch_size"], options["warmup_steps"]
    if budget < max(warmup, size) or capacity < size or options["num_envs"] > budget:
        raise ValueError("Simulator budget, worker count and replay capacity must allow a learner update")
    torch.manual_seed(context.seed)
    rng = np.random.default_rng(context.seed)
    device = select_device(options["device"])
    path = context.root / options["initial_actor"]
    parent = digest(path)
    actor, vision_hash = load_actor(path, context.task, device, stage="imitation")
    contract = actor.contract
    context.record_metadata(initial_actor_sha256=parent, vision_sha256=vision_hash, contract=contract.manifest(),
                            device=str(device), sensor="projected silhouettes with error", renderer=False,
                            num_envs=options["num_envs"], workers=min(options["num_envs"], options["physics_workers"]))
    recent = deque(maxlen=100)
    steps, updates, episodes = 0, 0, 0
    losses, artifacts = {}, {}
    start = monotonic()
    with Workers(contract, options, context.seed) as workers:
        readings = workers.reset()
        windows = np.repeat(np.stack([frame(r) for r in readings])[:, None], contract.history, axis=1)
        states = np.stack([r.critic for r in readings])
        replay = ReplayBuffer(min(budget, capacity), contract.history, readings[0].objects.shape,
                              contract.proprio_size, states.shape[1], contract.actions)
        learner = Learner(actor, states.shape[1], options, replay)
        while steps < budget and not context.stop_requested():
            before = steps
            count = min(len(windows), budget - steps)
            with torch.no_grad():
                actions, _ = actor.sample(*replay.inputs(torch.as_tensor(windows[:count], device=device)))
                actions = actions.cpu().numpy()
            following, rewards, terminals, resets, successes = zip(*workers.step(actions))
            next_frames = np.stack([frame(r) for r in following])
            next_states = np.stack([r.critic for r in following])
            replay.add(windows[:count], next_frames, states[:count], next_states, actions,
                       np.asarray(rewards, np.float32), np.asarray(terminals, np.float32))
            windows[:count, :-1] = windows[:count, 1:]
            windows[:count, -1] = next_frames
            states[:count] = next_states
            for i, reset in enumerate(resets):
                if reset is not None:
                    windows[i] = frame(reset)
                    states[i] = reset.critic
                    episodes += 1
                    recent.append(successes[i])
            steps += count
            reporting = steps == budget or steps // options["report_interval"] > before // options["report_interval"]
            if steps >= warmup and replay.size >= size:
                for update in range(options["updates_per_batch"]):
                    losses = learner.update(replay.sample(rng, size, device),
                                            report=reporting and update == options["updates_per_batch"]-1)
                    updates += 1
            if reporting:
                metrics = dict(episodes=episodes, updates=updates, steps_per_second=steps/(monotonic()-start), **losses)
                if recent:
                    metrics["collection_success"] = float(np.mean(recent))
                context.report(steps, **metrics)
            if updates and (steps == budget or steps // options["save_interval"] > before // options["save_interval"]):
                save_actor(actor, context.directory / "actor.pt", stage="sac", parent_sha256=parent, vision_sha256=vision_hash)
                artifacts["actor"] = "actor.pt"
    return artifacts
