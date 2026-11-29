import numpy as np
import pytest

from embodied_project.evaluation.config import configure_suite, plan_suite, read_suite
from embodied_project.sim.actuation import JointActuator
from embodied_project.sim.scenarios import make_environment
from embodied_project.workspace import PROJECT_ROOT


def test_joint_noise_is_independent_centered_and_reproducible():
    command = np.zeros((2, 6), dtype=np.float32)
    actuator = JointActuator(("right",), 151, 0.003)
    samples = np.stack([actuator(command) for _ in range(12000)])
    np.testing.assert_array_equal(samples[:, 0], 0)
    np.testing.assert_array_equal(command, 0)
    values = samples[:, 1]
    np.testing.assert_allclose(values.mean(axis=0), 0., atol=0.0001)
    np.testing.assert_allclose(values.std(axis=0), 0.003, atol=0.0001)
    assert abs(np.corrcoef(values[1:, 0], values[:-1, 0])[0, 1]) < 0.04
    assert abs(np.corrcoef(values[:, 0], values[:, 1])[0, 1]) < 0.04
    np.testing.assert_array_equal(JointActuator(("right",), 151, 0.003)(command), samples[0])
    assert not np.array_equal(JointActuator(("right",), 152, 0.003)(command), samples[0])
    with pytest.raises(ValueError):
        JointActuator(("right",), 1, -0.001)


def test_combined_scenarios_are_paired_and_filtering_preserves_the_draw():
    case = dict(name="combined_random", randomization={"cube_yaw_deg": [-45, 45], "radial_k1": [-.08, .08]})
    suite = configure_suite({"jobs": [dict(task=t, controller="hold", seeds=list(range(100)), cases=[case])
                                      for t in ("lift", "stack", "sort")]})
    plans = plan_suite(suite)
    assert len(plans) == 3 and all(len(rows) == 100 for _, rows in plans)
    for job, rows in plans:
        generated = [row["perturbation"] for row in rows]
        yaws = [v["scene"]["cube_initial_yaw_deg"] for v in generated]
        assert len(set(yaws)) == 100 and -45 <= min(yaws) < 0 < max(yaws) <= 45
        assert len({v["images"]["front"]["radial_k1"] for v in generated}) == 100
        row = rows[75]
        _, selected = plan_suite(suite, episode_id=row["episode_id"])[0]
        assert selected == [row]
        job["controller"], job["parameters"] = "scripted", {}
    other = plan_suite(configure_suite(suite))
    for (_, first), (_, second) in zip(plans, other):
        assert [r["perturbation"] for r in first] == [r["perturbation"] for r in second]


@pytest.mark.parametrize("task", ["stack", "sort"])
def test_two_rotated_cubes_start_in_bounds_without_collision(task):
    scene = {"cube_initial_yaw_deg": 37., "green_initial_yaw_deg": -21.}
    with make_environment(task, scene=scene, reserve_rotation=True) as env:
        xmin, xmax, ymin, ymax = env.unwrapped.start_cell
        for seed in range(4):
            env.reset(seed=seed)
            positions, extents = [], []
            for color, target in (("red", 37.), ("green", -21.)):
                pose = getattr(env.unwrapped, color + "_cube").get_pose().to_transformation_matrix()
                yaw = np.rad2deg(np.arctan2(pose[1, 0], pose[0, 0]))
                assert yaw == pytest.approx(target, abs=0.01)
                extent = 0.015 * np.abs(pose[:2, :3]).sum(axis=1)
                center = pose[:2, 3]
                assert np.all(center - extent >= [xmin, ymin])
                assert np.all(center + extent <= [xmax, ymax])
                positions.append(center)
                extents.append(extent)
            assert (np.abs(positions[0] - positions[1]) > extents[0] + extents[1]).any()
