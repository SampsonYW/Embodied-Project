"""Forward-only pipeline check. All serialization is confined to a temporary directory."""
import argparse
from contextlib import closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from embodied_project.policy import PolicyContext, policies
from embodied_project.workspace import PROJECT_ROOT
from . import COURSE_TASKS
from .contract import Contract, rgb_views
from .feedback import Feedback
from .imitation import action_loss
from .model import Actor, save_actor, select_device
from .sac import ReplayBuffer, Transition, TwinQ, actor_loss, critic_loss
from .simulation import SimEpisode, sample_case, shaped_reward


def check_course(contract, actor, device, calibration):
    from embodied_project.data import open_dataset
    from embodied_project.data.adapters import JointCalibration
    from .demonstrations import read_episode
    dataset = open_dataset(PROJECT_ROOT / "datasets/eai" / contract.task, task=contract.task)
    episode_id = min(dataset.episodes)
    trace = dataset.read_episode(episode_id)
    with closing(dataset.synchronized_frames(episode_id, contract.layout.cameras)) as stream:
        index, images = next(stream)
    views = rgb_views(contract.layout.cameras, images)
    if index != 0 or views.shape[0] != len(contract.layout.cameras) or not np.isfinite(trace.states[0]).all():
        raise ValueError("Invalid course demonstration")
    result = {"episode": int(episode_id), "unit": trace.metadata["unit"], "source_frames": len(trace.times),
              "cameras": list(images), "calibrated": calibration is not None}
    if calibration:
        mapping = JointCalibration.from_file(calibration, contract.layout)
        episode = read_episode(dataset, episode_id, contract, mapping)
        loss = action_loss(actor, episode.windows([0], contract.history), device)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite demonstration loss")
        result["aligned_control_steps"] = len(episode.actions)
    return result


@torch.inference_mode()
def check(task, device, *, course_data=False, calibration=None):
    from embodied_project.sim.scenarios import make_environment
    rng = np.random.default_rng(11)
    contract = Contract.nominal(task)
    actor = Actor(contract).to(device).eval()
    feedback = Feedback(actor)
    case = sample_case(task, rng, 1.)
    with make_environment(task, cameras=True, on_demand=True, scene=case.scene) as env:
        sim = SimEpisode(env, contract, case, noise=0.003)
        obs, metrics = sim.reset()
        window = feedback.observe(obs)
        state, potential = sim.critic_input(obs, feedback.previous, metrics)
        action = feedback.choose(window)
        command = feedback.command(obs["joint_position"], action)
        after, reward, terminal, _, metrics = sim.step(command)
        following = feedback.observe(after)
        next_state, next_potential = sim.critic_input(after, feedback.previous, metrics)
        if not env.action_space.contains(command):
            raise ValueError("Policy command exceeds simulator joint bounds")
        row = Transition(window, following, state, next_state, action,
                         shaped_reward(reward, potential, next_potential, 0.99, terminal, 0.5), terminal)
    replay = ReplayBuffer(1)
    replay.add(row)
    batch = replay.sample(rng, 1, device)
    critic = TwinQ(len(state), contract.actions).to(device).eval()
    q_loss = critic_loss(actor, critic, critic, batch, 0.99, 0.05)
    policy_loss, _ = actor_loss(actor, critic, batch, 0.05)
    views = rgb_views(contract.layout.cameras, obs["images"])
    clip = np.repeat(views[None, None], contract.history, axis=1)
    proprio = np.stack([f.proprio.numpy() for f in window])[None]
    label = contract.label(contract.active(obs["joint_position"]), contract.active(command))
    demo_loss = action_loss(actor, (clip, proprio, label[None]), device)
    if not torch.isfinite(torch.stack([q_loss, policy_loss, demo_loss])).all():
        raise ValueError("Nonfinite forward loss")
    with TemporaryDirectory() as folder:
        path = Path(folder) / "actor.pt"
        save_actor(actor, path)
        spec = policies()["multiview_gru"]
        options = spec.configure(task, {"artifact": str(path), "device": str(device)})
        restored = spec.build(PolicyContext(task), options)
        np.testing.assert_allclose(restored(obs), command, rtol=1e-5, atol=1e-6)
        restored.reset()
        np.testing.assert_allclose(restored(obs), command, rtol=1e-5, atol=1e-6)
    result = {"task": task, "cameras": list(contract.layout.cameras), "action_dim": contract.actions,
              "history": contract.history, "parameters": sum(p.numel() for p in actor.parameters()),
              "device": str(device), "sim_steps": 1, "optimizer_steps": 0, "checkpoint_roundtrip": True}
    if course_data:
        result["course_data"] = check_course(contract, actor, device, calibration)
    return result


def main():
    parser = argparse.ArgumentParser(description="仅检查多视角管线的前向计算与权重读写")
    parser.add_argument("--task", choices=COURSE_TASKS, help="默认依次检查三项课程任务")
    parser.add_argument("--device", default="cpu", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--course-data", action="store_true", help="同时读取本地课程实拍示教")
    parser.add_argument("--calibration", type=Path, help="配合 --task 和 --course-data 检查标定后的示教样本")
    args = parser.parse_args()
    if args.calibration and not (args.task and args.course_data):
        parser.error("--calibration requires --task and --course-data")
    device = select_device(args.device)
    torch.manual_seed(11)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    for task in ((args.task,) if args.task else COURSE_TASKS):
        print(json.dumps(check(task, device, course_data=args.course_data, calibration=args.calibration)), flush=True)


if __name__ == "__main__":
    main()
