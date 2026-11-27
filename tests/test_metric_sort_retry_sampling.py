from types import SimpleNamespace

import numpy as np
import pytest
import torch

from embodied_project.conventions import ARM_INDEX
from embodied_project.strategies.metric_contact import FORMAT, paired_imitation, policy, teacher
from embodied_project.strategies.neural_contact import sampler


class ScriptedPolicy:
    task = "sort"
    required_cameras = ()

    def __init__(self, phases, restarts):
        self.phases, self.restarts = phases, restarts
        self.planner = SimpleNamespace(motion_phase=("right", 4, 0, 20), finished=False)
        self.diagnostics = {"sort_grasp": {a: {"retries": 0} for a in ARM_INDEX}, "neural_rgb_updates": 0}
        self.last_action = np.zeros(6, np.float32)
        self.last_nominal = np.zeros((2, 6), np.float32)

    def prepare(self, t):
        self.last_motion_phase = self.phases[t]
        if t in self.restarts:
            self.diagnostics["sort_grasp"][self.restarts[t]]["retries"] += 1
        arm, phase, tick, _ = self.last_motion_phase
        if phase not in (1, 2):
            return None
        return SimpleNamespace(arm=arm, phase=phase, tick=tick, window=np.full((4, 48), t, np.float32),
                               nominal=self.last_nominal[ARM_INDEX[arm]], measured=np.zeros(6), skill="pick")

    def act(self, t, action=None):
        command = self.last_nominal.copy()
        if action is not None:
            self.last_action = np.array(action)
            row = ARM_INDEX[self.last_motion_phase[0]]
            command[row] = policy.decode_action(command[row], self.last_action)
        return command


@pytest.mark.parametrize("branch", ["expert", "nominal"])
def test_each_bc_arm_keeps_its_own_latest_rows_and_physical_evidence(branch, monkeypatch):
    phases = [(arm, stage, 0, 4) for arm, stage in
              [("right", 1), ("right", 0), ("right", 1), ("right", 2),
               ("left", 1), ("left", 0), ("left", 1), ("left", 2)]]
    student = ScriptedPolicy(phases, {1: "right", 5: "left"})
    monkeypatch.setattr(teacher.PhysicalExpert, "__call__", lambda self, obs: self.actor(obs))
    rollout = teacher.Rollout(student) if branch == "expert" else paired_imitation.NominalRollout(student, 19)
    evidence = rollout.expert if branch == "expert" else rollout

    def certify(arm):
        evidence.certified.add(arm)
        if branch == "expert":
            evidence.picked.add(arm)
            evidence.held_offset[arm] = np.ones(3)
            evidence.pick_shift[arm] = np.ones(3)
            evidence.last_place_command[arm] = np.ones(6)
            evidence.two_pad_streak[arm] = 3
        else:
            evidence.streak[arm] = 3

    for t, phase in enumerate(phases):
        rollout(t)
        assert rollout.last_motion_phase == phase
        if branch == "expert":
            assert rollout.source.phase == phase
        if t in (0, 3, 4):
            certify(phase[0])
        if t == 1:
            assert not evidence.certified
        if t == 5:
            assert evidence.certified == {"right"}
            if branch == "expert":
                assert evidence.picked == {"right"}
                for retained in (evidence.held_offset, evidence.pick_shift, evidence.last_place_command,
                                 evidence.two_pad_streak):
                    assert set(retained) == {"right"}
            else:
                assert evidence.streak == {"right": 3}
    markers = [int(row[2 if branch == "expert" else 0][0, 0]) for row in rollout.rows]
    assert markers == [2, 3, 6, 7]
    assert rollout.discarded_by_arm == {"right": 1, "left": 1}


def test_sac_keeps_failed_attempt_reward_time_and_the_other_arms_handoff(monkeypatch):
    phases = [("right", 2, 0, 1), *(("right", 3, t, 3) for t in range(3)),
              ("left", 2, 0, 1), *(("left", 3, t, 3) for t in range(3)),
              ("left", 0, 0, 1), ("left", 1, 0, 1), ("left", 3, 0, 5), ("left", 3, 1, 5)]
    student = ScriptedPolicy(phases, {8: "left"})
    transform = np.eye(4)
    transform[2, 3] = .08
    cube = SimpleNamespace(get_pose=lambda: SimpleNamespace(p=transform[:3, 3],
                                                            to_transformation_matrix=lambda: transform))
    sim = SimpleNamespace(red_cube=cube, green_cube=cube, task_config=SimpleNamespace(cube_half_size_m=.015))
    class RecordedRewards:
        cubes = [cube, cube]
        tick = 0

        def step(self, command):
            self.tick += 1
            return self.tick, float(self.tick), False, self.tick == len(phases), {"success": False}

    recorded = RecordedRewards()
    env = sampler.EpisodeSampler.__new__(sampler.EpisodeSampler)
    env.env = SimpleNamespace(unwrapped=sim)
    env.task, env.format, env.gamma, env.shaping_weight, env.residual = "sort", FORMAT, .5, 0., True
    env.stop_file, env.version, env.device, env.policy = None, 0, "cpu", student
    env.pads = dict.fromkeys(ARM_INDEX, ())
    env.actor = lambda batch: torch.zeros((len(batch), 6))
    env.action_limits = policy.LOCAL_LIMITS
    env.reset = lambda seed: (None, recorded, 0, {})
    env.observation = lambda state, case: state
    monkeypatch.setattr(sampler, "geometric_potential", lambda physics: 0.)
    monkeypatch.setattr(sampler, "contacting_pads", lambda *_: 2)
    rows, info = env.collect((0, {}, 31, 71, float("inf"), False))

    assert info["steps"] == 12 and info["shaped_return"] == sum(range(1, 13))
    assert info["decisions"] == len(rows) == 3
    assert info["physical_steps_by_phase"] == {"0": 1, "1": 1, "2": 2, "3": 8}
    for i, (first, end) in enumerate(((0, 4), (4, 9), (9, 12))):
        assert rows[i][0][0, 0] == first
        assert rows[i][2] == pytest.approx(sum(.5**t * (first+t+1) for t in range(end-first)))
        assert rows[i][4:] == ((.5**(end-first) if i < 2 else 0.), end-first)
        if i < 2:
            assert rows[i][3][0, 0] == end
    assert info["retries_by_arm"] == {"left": 1}
    assert info["handoff_held"] == {"right": True, "left": False}
    assert info["stage_events"]["right"]["lift"]["two_finger_held"]
    assert not info["stage_events"]["left"]["lift"]["two_finger_held"]
    assert "close" not in info["stage_events"]["left"]
    abandoned, = info["superseded_grasps"]
    assert abandoned["arm"] == "left" and abandoned["restart_step"] == 9
    assert abandoned["handoff_held"] and abandoned["stage_events"]["close"]["step"] == 5
