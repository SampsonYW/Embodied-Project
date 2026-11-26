import json

import numpy as np
import pytest

from embodied_project.conventions import ARM_INDEX
from embodied_project.data.adapters import JointCalibration
from embodied_project.policy import policies, PolicyContext
from embodied_project.sim.scenarios import make_environment
from embodied_project.strategies.tabletop.deployment import course_policy
from embodied_project.tasks import TASKS
from embodied_project.workspace import PROJECT_ROOT


@pytest.mark.parametrize("task", ["lift", "stack", "sort"])
def test_course_and_gym_policies_issue_the_same_calibrated_action(tmp_path, task):
    layout = TASKS[task]
    width = len(layout.joint_fields)
    calibration = JointCalibration(tuple([42., -37., 51., -55., 61., 31.] * len(layout.arms)),
                                   tuple(range(width)))
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({"joint_fields": layout.joint_fields, "scale": calibration.scale, "offset": calibration.offset}))
    weights = PROJECT_ROOT / f"configs/policies/{task}.json"
    device = course_policy(task, weights=weights, calibration=path)
    spec = policies()["tabletop_residual"]
    options = spec.configure(task, {})
    policy = spec.build(PolicyContext(task), options)
    with make_environment(task, cameras=True) as env:
        obs, _ = env.reset(seed=13)
        indices = [ARM_INDEX[arm] for arm in layout.arms]
        angles = obs["joint_position"][indices].reshape(-1)
        state = calibration.from_radians(angles).reshape(-1, 6)
        raw = {"state": {arm + "_arm": q for arm, q in zip(layout.arms, state)},
               "images": {layout.course_camera(k): obs["images"][k] for k in layout.cameras}, "prompt": obs["prompt"]}
        expected = calibration.from_radians(policy(obs)[indices].reshape(-1))
        for _ in range(2):
            device.reset()
            actual = device.get_action(raw)
            assert actual.shape == (1, width)
            np.testing.assert_allclose(actual[0], expected, atol=1e-4)
    with pytest.raises(ValueError, match="digest"):
        spec.configure(task, {**options, "sha256": "0" * 64})


def test_policy_action_and_actuator_bias_are_separate_in_recording(tmp_path):
    from embodied_project.data import open_dataset
    from embodied_project.evaluation.runner import run_suite
    import yaml
    cfg = {"jobs": [{"task": "lift", "controller": "hold", "seeds": [1], "recording": "trajectory",
                     "max_steps": 1, "cases": [{"name": "baseline"}, {"name": "biased", "robot": {
                         "action_noise_std_rad": 0, "action_bias_rad": {"right": [0.01, 0, 0, 0, 0, 0]}}}]}]}
    file = tmp_path / "bias.yaml"
    file.write_text(yaml.safe_dump(cfg))
    result = run_suite(file, output_dir=tmp_path / "run", cases=["lift=biased"])
    data = open_dataset(result, task="lift")
    trace = data.read_episode(next(iter(data.episodes)))
    assert trace.executed[0, 0] - trace.actions[0, 0] == pytest.approx(0.01)
    np.testing.assert_allclose(trace.executed[0, 1:], trace.actions[0, 1:], atol=1e-6)


def test_board_alignment_corrects_camera_mount_and_rejects_an_empty_frame():
    from embodied_project.sim.camera_effects import apply_mounts
    from embodied_project.perception.board import align_front
    from embodied_project.perception.cube import cube_pose
    from embodied_project.rig import CUBE_HALF_SIZE_M

    with make_environment("stack", cameras=True, on_demand=True) as env:
        apply_mounts(env, {"front": {"translation_mm": [0, 5, 0], "rotation_deg": [0, 1, 0]}})
        _, info = env.reset(seed=77)
        raw = env.render()
        truth = info["task_metrics"]["red_position_m"][:2]
        corrected, confidence = align_front(raw)
        raw_error = np.linalg.norm(cube_pose(raw, CUBE_HALF_SIZE_M)[0] - truth)
        corrected_error = np.linalg.norm(cube_pose(corrected, CUBE_HALF_SIZE_M)[0] - truth)
        assert confidence > 0.65
        assert corrected_error < 0.003 < raw_error

    blank = np.full_like(raw, 255)
    recovered, confidence = align_front(blank)
    assert confidence is None
    np.testing.assert_array_equal(recovered, blank)
