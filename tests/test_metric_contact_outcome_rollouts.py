from copy import deepcopy

import numpy as np
import pytest
import torch

from embodied_project.strategies.metric_contact import outcome_rollouts as rollouts


def record(success, decisions):
    return dict(task="sort", partial=False, censored=0, stochastic=True, decisions=decisions, success=success,
                shaped_return=float(success), final_red_in_target=True, final_green_in_target=success,
                final_stable=True, final_robot_contact=False)


def test_no_decision_sort_failure_keeps_empty_six_axis_arrays_and_one_color_diagnostic():
    sample = rollouts.record_episode([], [], record(False, 0))
    assert sample["windows"].shape == (0, 4, 48) and sample["latents"].shape == (0, 6)
    assert sample["old_logp"].shape == (0,)
    assert sample["row"]["final_red_in_target"] and not sample["row"]["success"]


def test_terminal_only_reward_and_executed_actions_checked():
    window = np.zeros((4, 48), np.float32)
    latent = torch.tensor([[.2, -.1, .4, .3, .1, -1.]])
    action = latent.tanh()
    draw = torch.cat((action, latent, torch.tensor([[1.4]])), dim=1)
    def transition(reward, discount):
        return window, action[0].numpy(), reward, window, discount, 5
    initial, last = transition(0., 1.), transition(1., 0.)
    result = rollouts.record_episode([initial, last], [draw, draw], record(True, 2))
    np.testing.assert_allclose(result["latents"][0], latent[0].numpy())
    np.testing.assert_allclose(result["old_logp"], [1.4, 1.4])
    with pytest.raises(ValueError, match="final contact decision"):
        rollouts.record_episode([transition(1., 1.), transition(0., 0.)], [draw, draw], record(True, 2))
    with pytest.raises(AssertionError, match="differs"):
        rollouts.record_episode([(window, np.ones(6), 1., window, 0., 2)], [draw], record(True, 1))
    with pytest.raises(ValueError, match="both placed"):
        rollouts.record_episode([last], [draw], dict(record(True, 1), final_green_in_target=False))


def test_common_prefix_checks_nonentry_motion_first_decision_and_shared_noise():
    case = dict(sha256="layout", actuator_seed=13, joints=[[0]], cubes=[[0]])
    prefix = dict(series={field: np.array([[0.]]) for field in rollouts.TOLERANCES},
                  first_window=None, noise=[b"one", b"two"])
    clean = dict(prefix, noise=[])
    assert rollouts.compare(case, case, clean, clean, noise_enabled=False)["common_noise_steps"] == 0
    with pytest.raises(ValueError, match="unrequested actuator noise"):
        rollouts.compare(case, case, clean, prefix, noise_enabled=False)
    with pytest.raises(ValueError, match="actuator-noise"):
        rollouts.compare(case, case, clean, clean)
    audit = rollouts.compare(case, case, prefix, deepcopy(prefix))
    assert audit["common_noise_steps"] == 2 and not audit["reached"]
    alternate = deepcopy(prefix)
    alternate["series"]["drive_target"] += .1
    with pytest.raises(ValueError, match="drive_target"):
        rollouts.compare(case, case, prefix, alternate)
    with pytest.raises(ValueError, match="Only one"):
        rollouts.compare(case, case, prefix, dict(prefix, first_window=np.zeros((4, 48))))
    with pytest.raises(ValueError, match="Different actuator"):
        rollouts.compare(case, case, prefix, dict(prefix, noise=[b"different"]))
