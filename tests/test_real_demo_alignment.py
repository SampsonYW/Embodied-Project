import numpy as np
import pytest

from embodied_project.strategies.metric_contact import imitation
from embodied_project.strategies.metric_contact import real_alignment as audit


def test_normally_timed_and_same_event_candidates_keep_the_physical_clock():
    close = np.arange(60, 64)
    assert audit.replay_starts("lift", {("right", 2): close}) == {"recorded_start": 0, "close_anchor": 14}
    starts = audit.replay_starts("sort", {("right", 2): np.arange(30, 35), ("left", 2): close+80})
    assert starts == {"recorded_start": 0, "close_anchor": 0, "isolated_left_pick": 94}
    assert audit.replay_starts("stack", {}) == {"recorded_start": 0}


def test_different_time_and_saturated_actions_do_not_become_same_frame_labels():
    targets = np.zeros((8, 6), np.float32)
    targets[:, 5] = .25
    targets[4:, 0] = .8
    visited = [(tick, targets[7-tick].copy()) for tick in range(8)]
    result = audit.compare_phase(np.arange(8), targets, visited)
    assert result["any_timing"] == result["overlap"] == 8
    assert result["exact"] == result["within_one_degree"] == 0
    assert result["outside_by_joint"] == [8, 0, 0, 0, 0, 0]
    assert not result["four_consecutive"]
    matching = audit.compare_phase(np.arange(1, 6), targets, [(i, targets[i]) for i in range(7)])
    assert matching["exact"] == 5 and matching["four_consecutive"]


def test_jaw_limit_and_other_joints_have_to_fit_together():
    base = np.zeros((2, 6))
    target = np.zeros((2, 6))
    target[0, 0] = .04
    target[1, 5] = .23
    np.testing.assert_equal(audit.fits(base, target).all(axis=1), [False, False])
    assert audit.fits(base, target)[0, 5] and audit.fits(base, target)[1, 0]
    base[0, 5] = 1.7
    target[0] = base[0]
    target[0, 5] += .05
    assert not audit.fits(base, target)[0, 5]


def test_sampled_real_cache_keeps_split_assignment_and_validates_action_labels(tmp_path):
    path = tmp_path/"real_aux.npz"
    group = dict(obs=np.zeros((1, 4, 48), np.float32), actions=np.zeros((1, 6)),
                 raw_delta_rad=np.zeros((1, 6)), arm=np.ones(1, int), phase=np.ones(1, int))
    groups = {"train": dict(group, seed=np.array([4])), "validation": dict(group, seed=np.array([1]))}
    meta = dict(action_contract="eai_auxiliary_measured_delta_v1", task="lift", vision_sha256="abc",
                camera_stride=2, episodes={"train":[2, 4], "validation":[1], "test":[7]},
                sampled_episodes={"train":[4], "validation":[1]})
    imitation.data_arrays(path, groups, meta)
    _, saved = imitation.read_arrays(path, meta, physical=False)
    assert saved["sampled_episodes"]["train"] == [4]
    groups["train"]["seed"][:] = 7
    imitation.data_arrays(path, groups, meta)
    with pytest.raises(ValueError, match="outside"):
        imitation.read_arrays(path, meta, physical=False)
