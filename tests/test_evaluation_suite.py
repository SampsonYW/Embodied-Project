import gymnasium as gym
import numpy as np
import pytest

from embodied_project.sim.camera_effects import image_observation
from embodied_project.evaluation.report import summarize
from embodied_project.sim.envs import SCENES
from embodied_project.tasks import TASKS


def test_images_transform_selected_view_and_preserve_raw_rgb():
    h, w = 48, 64
    front = np.tile(np.arange(w, dtype=np.uint8), (h, 1, 3)).reshape(h, w, 3)
    obs = {"images": {"front": front.copy(), "right_wrist": front.copy()}, "state": object()}
    out = image_observation(obs, {"front": {"exposure_ev": 1, "radial_k1": 0.02, "blur_sigma": 0.5}})
    assert out["state"] is obs["state"]
    assert out["images"]["right_wrist"] is obs["images"]["right_wrist"]
    assert not np.array_equal(out["images"]["front"], front)
    np.testing.assert_array_equal(obs["images"]["front"], front)


@pytest.mark.parametrize("task", list(SCENES))
def test_region_layout_is_paired_and_legal(task):
    with gym.make(TASKS[task].gym_id) as env:
        options = {"spawn_region": [[0.7, 0.5], [1.0, 1.0]]}
        _, first = env.reset(seed=13, options=options)
        _, second = env.reset(seed=13, options=options)
        m = first["task_metrics"]
        key = "cube_position_world_m" if task == "lift" else "red_position_m"
        np.testing.assert_allclose(m[key], second["task_metrics"][key], atol=1e-6)
        assert m[key][0] >= 0.144 + 0.015 + 0.7 * (0.308 - 0.144 - 0.03)
        if "green_position_m" in m:
            separation = np.abs(m[key][:2] - m["green_position_m"][:2])
            assert max(separation) > 0.032


def paired_lift_job():
    from embodied_project.evaluation.config import configure_suite
    cases = [dict(name="baseline"), dict(name="cube_yaw_30", scene={"cube_initial_yaw_deg": 30})]
    return configure_suite({"jobs": [dict(task="lift", controller="hold", grid=[2, 2], seeds=[0], cases=cases)]})["jobs"][0]


def test_recipe_pairs_cases_and_rejects_inactive_view(tmp_path):
    yaml = pytest.importorskip("yaml")
    from embodied_project.evaluation.config import episodes, read_suite
    from embodied_project.workspace import PROJECT_ROOT
    job = paired_lift_job()
    rows = list(episodes(job))
    baseline = {r["layout_id"]: r["region"] for r in rows if r["case"] == "baseline"}
    assert len(baseline) == 4
    assert len(rows) == 8
    assert len(rows) == len(baseline) * len(job["cases"])
    assert all(r["region"] == baseline[r["layout_id"]] for r in rows)
    job["cases"].append({"name": "wrong_view", "mounts": {"left_wrist": {"translation_mm": [1, 0, 0]}}})
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump({"jobs": [job]}))
    with pytest.raises(ValueError, match="left_wrist"):
        read_suite(p)


def test_lift_yaw_case_changes_only_cube_heading():
    from embodied_project.evaluation.config import read_suite, episodes
    from embodied_project.sim.envs.lift import LiftTaskConfig
    from embodied_project.rig import LIFT_CELL
    from embodied_project.workspace import PROJECT_ROOT

    job = paired_lift_job()
    cases = [ep for ep in episodes(job) if ep["case"] == "cube_yaw_30"]
    assert len(cases) == 4
    xmin, xmax, ymin, ymax = LIFT_CELL
    for ep in cases:
        scene = ep["perturbation"]["scene"]
        assert ep["perturbation"] == {"name": "cube_yaw_30", "scene": {"cube_initial_yaw_deg": 30},
                                      "robot": {"action_noise_std_rad": 0.003}}
        nominal = LiftTaskConfig(reserve_rotated_footprint=True)
        rotated = LiftTaskConfig(**scene, reserve_rotated_footprint=True)
        with gym.make("SO101Lift-v0", task_config=rotated) as env:
            for seed in (ep["seed"], 34):
                _, info = env.reset(seed=seed, options={"spawn_region": ep["region"]})
                rotation = env.unwrapped.red_cube.get_pose().to_transformation_matrix()[:3, :3]
                heading = np.rad2deg(np.arctan2(rotation[1, 0], rotation[0, 0]))
                assert heading == pytest.approx(30, abs=0.01)
                assert rotation[2, 2] == pytest.approx(1, abs=1e-5)
                xy = nominal.sample_cube_xy(np.random.default_rng(seed), ep["region"])
                np.testing.assert_allclose(info["task_metrics"]["cube_position_world_m"][:2], xy, atol=1e-5)
                extent = rotated.cube_half_size_m * np.abs(rotation[:2, :]).sum(axis=1)
                assert np.all(xy - extent >= [xmin, ymin]) and np.all(xy + extent <= [xmax, ymax])


def test_report_pairs_valid_episodes_and_exposes_errors():
    rows = [dict(task="lift", layout_id=layout, cell=[0, 0], case=case, status=status, metrics={})
            for case, layout, status in [("baseline", "a", "success"), ("baseline", "b", "error"),
                                         ("dim", "a", "failure"), ("dim", "b", "failure")]]
    result = summarize(rows, 4)
    assert (result["completed"], result["errors"]) == (3, 1)
    assert result["by_case"][1]["baseline_success_to_failure"] == 1
    assert result["by_case"][1]["paired"] == 1
    assert result["by_region"][0]["errors"] == 1
