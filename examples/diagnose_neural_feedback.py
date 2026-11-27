"""Freeze measured joint/RGB trajectories and intervene only on a BC actor's action history."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from embodied_project.controllers.demonstrations import DEMOS
from embodied_project.conventions import JOINT_NAMES
from embodied_project.data.adapters import JointCalibration
from embodied_project.data.eai import EaiDataset
from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control.demonstrations import control_frames
from embodied_project.strategies.hybrid.demonstrations import contact_segments
from embodied_project.strategies.neural_contact.model import ACTION_LIMITS, HISTORY, SKILLS, TICK_SCALE, decode_action, load_actor
from embodied_project.tasks import TASKS
from embodied_project.workspace import PROJECT_ROOT, write_json


PREVIOUS = slice(34, 40)
PHASES = {"pick":(1,2,3), "place":(5,6)}
PHASE_NAMES = {1:"descend", 2:"close", 3:"lift", 5:"lower", 6:"release"}


def sequence_contract(x, y):
    last = x[:,-1]
    tick = np.rint(last[:,-1]*TICK_SCALE).astype(int)
    starts = np.flatnonzero(tick == 0)
    if not len(starts) or starts[0] != 0:
        raise ValueError("Missing initial observation for validation trajectory")
    onset = np.maximum.accumulate(np.where(tick == 0, np.arange(len(x)), 0))
    if not np.array_equal(tick, np.arange(len(x))-onset):
        raise ValueError("Unordered or incomplete skill trajectory")
    history = np.maximum(np.arange(len(x))[:,None] + np.arange(1-HISTORY,1), onset[:,None])
    np.testing.assert_allclose(x, last[history], rtol=0, atol=1e-6)
    lag = np.zeros_like(y)
    moving = tick > 0
    lag[moving] = y[np.flatnonzero(moving)-1]
    np.testing.assert_allclose(last[:,PREVIOUS], lag, rtol=0, atol=2e-6)
    skill = last[:,45:47].argmax(axis=-1)
    if not np.array_equal(skill, skill[onset]):
        raise ValueError("A history window crosses a skill boundary")
    lengths = np.diff(np.r_[starts,len(x)])
    return dict(tick=tick, history=history, onset=onset, starts=starts,
                length=np.repeat(lengths,lengths), skill=skill, lag=lag)


@torch.inference_mode()
def feedback_actions(actor, x, sequence, device):
    static = torch.as_tensor(x, device=device)
    forced = torch.cat([actor(batch) for batch in static.split(512)]).cpu().numpy()
    own = np.zeros_like(forced)
    for t in range(sequence["tick"].max()+1):
        at = np.flatnonzero(sequence["tick"] == t)
        states = x[at].copy()
        frame_ids = sequence["history"][at]
        onset = sequence["onset"][at,None]
        states[:,:,PREVIOUS] = np.where((frame_ids > onset)[:,:,None], own[np.maximum(frame_ids-1,0)], 0.)
        own[at] = actor(torch.as_tensor(states, device=device)).cpu().numpy()
    np.testing.assert_allclose(own[sequence["starts"]], forced[sequence["starts"]], rtol=2e-5, atol=2e-6)
    return dict(teacher_forced=forced, self_history=own, copy_previous_demo=sequence["lag"], hold=np.zeros_like(own))


def real_phases(root, task, meta, ids, arms, sequence):
    dataset = EaiDataset(root/f"datasets/eai/{task}", task=task)
    path = root/f"configs/calibration/{'sort' if task=='sort' else 'lift'}-sim-nominal.json"
    if meta["calibration_sha256"] != digest(path):
        raise ValueError("Raw EAI calibration and cache disagree")
    scale = np.asarray(JointCalibration.from_file(path, TASKS[task]).scale)
    result = np.zeros(len(ids), int)
    for ep in np.unique(ids):
        ts, _, targets = dataset.read_joints(int(ep))
        raw = targets[control_frames(ts,len(targets))]/scale
        for arm in np.unique(arms[ids==ep]):
            sections = contact_segments(raw[:,6*arm+5], task)
            for name, phases in PHASES.items():
                selected = (ids==ep) & (arms==arm) & (sequence["skill"]==SKILLS.index(name))
                ticks = sorted({t for p in phases if p in sections for t in range(sections[p][0], sections[p][1]+1)})
                # The shared phase endpoint belongs to the phase that just reached it.
                labels = [next(p for p in phases if p in sections and sections[p][0] <= t <= sections[p][1]) for t in ticks]
                if len(labels) != selected.sum():
                    raise ValueError(f"Real subphase annotation mismatches episode {ep}")
                result[selected] = labels
    return result


def load_domains(root, study):
    with np.load(study/"real-bc/real_features.npz", allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        task = meta["task"]
        x, y = data["validation_obs"], data["validation_actions"]
        seq = sequence_contract(x,y)
        phases = real_phases(root, task, meta, data["validation_episode"], data["validation_arm"], seq)
        real = dict(x=x, y=y, rad=data["validation_delta_rad"], sequence=seq, phase=phases,
                    episode=data["validation_episode"], measured=None)
    with np.load(study/"sim-features.npz", allow_pickle=False) as data:
        if data["task"].item() != task or data["vision_sha256"].item() != meta["vision_sha256"]:
            raise ValueError("Simulation and real validation contracts disagree")
        x, y = data["val_windows"], data["val_actions"]
        sequence = sequence_contract(x,y)
    if task != "stack":
        raise ValueError("Simulation subphase annotations currently verify Stack's planner schedule")
    qs, raw, episodes, phases = [], [], [], []
    paths = sorted((study/"teacher").glob("validation-*.npz"))
    for file in paths:
        _,seed,arm,skill = file.stem.split("-")
        with np.load(file, allow_pickle=False) as data:
            q, u = data["measured"], data["target"]
        labels = [p for p in PHASES[skill] for _ in range(DEMOS[task].phases[p][-1])]
        if len(q) > len(labels):
            raise ValueError(f"Unknown Stack teacher scheduling at {file}")
        qs.extend(q)
        raw.extend(u-q)
        episodes.extend([int(seed)]*len(q))
        phases.extend(labels[:len(q)])
    target = np.asarray(raw, np.float32)
    np.testing.assert_allclose(np.clip(target/ACTION_LIMITS,-1,1), y, rtol=0, atol=2e-6)
    sim = dict(x=x, y=y, rad=target, sequence=sequence, phase=np.array(phases), episode=np.array(episodes), measured=np.array(qs))
    return task,meta["vision_sha256"],{"real":real,"simulation":sim}


def evaluate(actor, domain, device):
    seq = domain["sequence"]
    actions = feedback_actions(actor, domain["x"], seq, device)
    predictions = {name:v*ACTION_LIMITS for name,v in actions.items()}
    target = domain["rad"]
    def scores(mask):
        out = {}
        for name,pred in predictions.items():
            difference = pred[mask]-target[mask]
            mean = np.abs(difference).mean(axis=0, dtype=np.float64)
            out[name] = dict(mae_rad=float(mean.mean()), by_joint_mae_rad=dict(zip(JOINT_NAMES,mean.tolist())),
                             by_joint_bias_rad=dict(zip(JOINT_NAMES,difference.mean(axis=0).tolist())))
        return dict(ticks=int(mask.sum()), episodes=len(set(domain["episode"][mask].tolist())), models=out)
    positions = dict(first_five=seq["tick"]<5, last_five=seq["length"]-seq["tick"]<=5)
    groups = {"all":scores(np.ones(len(target),bool))}
    for group,idx in (("skill",seq["skill"]), ("phase",domain["phase"])):
        for i in np.unique(idx):
            name = SKILLS[i] if group == "skill" else PHASE_NAMES[i]
            groups[name] = scores(idx == i)
            if group == "skill":
                for period, pos in positions.items():
                    groups[name+"_"+period] = scores((idx==i)&pos)
    # Changes larger than 0.02 rad show whether copying dominates on quiet joint/ticks.
    changes = np.abs(target-predictions["copy_previous_demo"]) > .02
    changed = {name:float(np.abs(pred-target)[changes].mean()) for name,pred in predictions.items()}
    result = dict(groups=groups, phase_ticks={PHASE_NAMES[i]:int((domain["phase"]==i).sum()) for i in np.unique(domain["phase"])},
        skill_trajectory_lengths={name:seq["length"][s].tolist() for i,name in enumerate(SKILLS)
            if len(s := seq["starts"][seq["skill"][seq["starts"]] == i])},
        change_threshold_rad=.02, changed_joint_ticks=int(changes.sum()), changed_joint_ticks_mae_rad=changed,
        mean_abs_teacher_prediction_minus_previous_rad=float(np.abs(predictions["teacher_forced"]-predictions["copy_previous_demo"]).mean()),
        expected_history_max_error=float(np.max(np.abs(domain["x"][:,-1,PREVIOUS]-seq["lag"]))))
    if domain["measured"] is not None:
        q = domain["measured"]
        result["joint_limit_clipping_fraction_on_teacher_states"] = {name:float((np.abs(a*ACTION_LIMITS -
            (decode_action(q,a)-q)) > 1e-5).mean()) for name,a in actions.items() if name in ("teacher_forced","self_history")}
    return result


def diagnose(root, study, device):
    torch.set_num_threads(min(4,torch.get_num_threads()))
    task, vision, domains = load_domains(root,study)
    output = {}
    for name in ("real-bc","aligned-bc"):
        path = study/name/"bc.pt"
        actor,_ = load_actor(path, task=task, device=device, vision_sha256=vision)
        output[name] = {source:evaluate(actor, domain, device) for source,domain in domains.items()}
        output[name]["sha256"] = digest(path)
    receipt = study/"bc_feedback_diagnosis.json"
    write_json(receipt, dict(task=task, results=output, description="Held-out recorded joint and visual trajectories remain fixed. Self-history recursively feeds all four past action entries. The previous-demonstration baseline has access to the last expert action."))
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--device", default="cpu", choices=("cpu","cuda"))
    args = parser.parse_args()
    print(diagnose(args.root.resolve(), args.study.resolve(), args.device))
