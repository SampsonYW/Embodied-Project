import numpy as np
import pytest

from embodied_project.data.trajectory import Trajectory
from embodied_project.evaluation.rollout import play_episode
from embodied_project.policy.course import CoursePolicy
from embodied_project.sim.recording import SimulationRecorder
from embodied_project.sim.scenarios import make_environment
from embodied_project.tasks import TASKS


@pytest.mark.parametrize("task,dims", [("lift",6),("sort",12)])
def test_command_execution_and_termination_survive_capture(tmp_path, task, dims):
    episode = {"task": task, "controller": "test", "episode_id": "demo", "seed": 2}
    writer = SimulationRecorder(tmp_path,"trajectory")
    with make_environment(task, max_steps=2) as env:
        def policy(obs):
            assert "images" not in obs and not obs["camera_mask"].any()
            return np.full((2,6),50,dtype=np.float32)
        result = play_episode(env, policy, 2, observe=lambda step, obs, info: writer(episode, env, step, obs, info))
    assert result.termination_reason == "time_limit"
    assert writer.finalize("demo") is None
    t = Trajectory.load(tmp_path / writer.trace)
    assert t.states.shape == (3,dims) and t.actions.shape == (2,dims)
    assert not np.array_equal(t.actions, t.executed)
    assert t.transition(1)["truncated"] and not t.transition(1)["terminated"]
    assert not t.transition(1)["reward"]
    np.testing.assert_allclose(t.times, [0,0.05,0.1])
    assert all(track.shape == (3,3) for track in t.paths.values())
    assert set(t.orientations) == ({"red"} if task == "lift" else {"red", "green"})
    for color, rotations in t.orientations.items():
        assert rotations.shape == (3, 4)
        np.testing.assert_allclose(np.linalg.norm(rotations, axis=1), 1, atol=1e-5)
    assert t.metadata["pose_replay"]["origin"] == "recorded"


def test_course_inference_preserves_prompt_original_camera_and_arm_order():
    layout = TASKS["sort"]
    rgb = np.zeros((48,64,3),np.uint8)
    seen = {}
    def predictor(observation):
        seen.update(observation)
        return observation["state"][None,:]
    bridge = CoursePolicy(layout, predictor)
    obs = {"prompt":"sort the cubes","images":dict.fromkeys(layout.cameras,rgb),
           "state":{"left_arm":np.arange(6),"right_arm":np.arange(6,12)}}
    np.testing.assert_equal(bridge.get_action(obs), np.arange(12).reshape(1,12))
    assert seen["prompt"] == obs["prompt"] and seen["images"]["front"] is rgb
    with pytest.raises(ValueError):
        bridge.get_actions(dict(obs,state={"arm":np.zeros(6)}))

def test_manual_capture_counts_attempts_and_can_be_loaded_by_a_trainer(tmp_path):
    from embodied_project.data import open_dataset
    from embodied_project.extensions.collection import RecordDemonstrations
    from embodied_project.experiments.runs import read_run

    directory = tmp_path / "outputs/evaluation/manual"
    with RecordDemonstrations(make_environment("lift", max_steps=2), output_dir=directory) as env:
        env.reset(seed=0)  # idle reset
        obs, _ = env.reset(seed=1)
        env.step(obs["joint_position"])
        obs, _ = env.reset(seed=2)  # one abandoned attempt
        env.step(obs["joint_position"])
        env.step(obs["joint_position"])  # time limit
        obs, _ = env.reset(seed=3)
        env.step(obs["joint_position"])  # closes mid-episode
    report = read_run(tmp_path, "e~manual")
    assert report["kind"] == "capture" and not report["rerunnable"]
    assert report["summary"]["completed"] == 2 and report["summary"]["interrupted"] == 1
    assert [ep["termination_reason"] for ep in report["episodes"]] == ["operator_reset","time_limit","user_stop"]
    data = open_dataset(directory, task="lift")
    assert len(data.episodes) == 3
    assert data.read_episode(report["episodes"][1]["episode_id"]).transition(1)["truncated"]


def test_offline_modules_do_not_import_simulation_or_training_framework():
    import subprocess
    import sys
    script = ("import sys; import embodied_project.data, embodied_project.replay, embodied_project.workbench.server, "
              "embodied_project.controllers.pose_lift, embodied_project.strategies.tabletop.deployment; "
              "assert not {'sapien','gymnasium','tkinter','torch'} & sys.modules.keys()")
    subprocess.run([sys.executable, "-B", "-c", script], check=True)
