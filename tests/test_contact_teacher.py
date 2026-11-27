from types import SimpleNamespace

import numpy as np
import pytest

from embodied_project.controllers.placement_waypoints import STACK
from embodied_project.strategies.hybrid import sim_demonstrations
from embodied_project.strategies.hybrid.policy import LIMITS_RAD
from embodied_project.strategies.hybrid.sim_teacher import CartesianTeacher, translated_command
from embodied_project.strategies.tabletop.geometry import kinematics
from embodied_project.strategies.tabletop.prior import PAD


def wrist_point(q, local):
    pose = kinematics("right").gripper(q)
    return pose[:3, 3] + pose[:3, :3] @ local


def test_joint_correction_moves_a_physical_wrist_point_in_the_requested_direction():
    nominal = np.array(STACK[5][2])
    shift = np.array([.006, -.003, 0.])
    corrected = translated_command("right", nominal, PAD, shift)
    actual = wrist_point(corrected, PAD) - wrist_point(nominal, PAD)
    assert np.linalg.norm(actual - shift) < .4 * np.linalg.norm(shift)
    assert np.all(abs(corrected - nominal) <= LIMITS_RAD + 1e-7)
    assert corrected[-1] == nominal[-1]
    np.testing.assert_array_equal(translated_command("right", nominal, PAD, np.zeros(3)), nominal)


def test_teacher_labels_absolute_deployment_residual_and_keeps_student_observations():
    nominal = np.array(STACK[5][2])
    goal = wrist_point(nominal, PAD) + np.array([.003, -.002, 0.])

    class Cube:
        def __init__(self, p):
            self.p = p

        def get_pose(self):
            transform = np.eye(4)
            transform[:3, 3] = self.p
            return SimpleNamespace(p=self.p, to_transformation_matrix=lambda: transform)

    class Actor:
        planner = SimpleNamespace()
        contract = SimpleNamespace(lower=kinematics("right").limits[0], upper=kinematics("right").limits[1])

        def __call__(self, obs):
            assert set(obs) == {"joint_position", "images"}
            command = np.stack([nominal, nominal + .01])
            self.observe_action("right", 5, np.ones((6, 13)), nominal.copy(), command[1])
            return command

    teacher = CartesianTeacher(Actor(), "stack", teach_pick=False, teach_place=True)
    teacher.picked.add("right")
    teacher.touching = lambda arm, cube: 2
    teacher.sim = SimpleNamespace(red_cube=Cube(wrist_point(nominal, PAD)), green_cube=Cube(goal),
                                  task_config=SimpleNamespace(cube_half_size_m=.015))
    obs = {"joint_position": np.stack([nominal, nominal]), "images": {}}
    first = teacher(obs)
    # The actual wrist and rigidly held cube reach the first corrected command.
    # The required absolute command is still the same on the next step.
    obs["joint_position"][1] = first[1]
    teacher.sim.red_cube.p = wrist_point(first[1], PAD)
    second = teacher(obs)
    np.testing.assert_allclose(second, first, atol=1e-7)
    np.testing.assert_array_equal(second[0], nominal)
    np.testing.assert_allclose(teacher.records[-1][3], second[1] - nominal)
    assert np.linalg.norm(second[1] - nominal) > .001

    # With a loaded wrist deflected away from its command, the actual cube lies
    # farther in x than both the goal and the cube predicted by nominal FK.
    loaded = CartesianTeacher(Actor(), "stack", teach_pick=False, teach_place=True)
    loaded.picked.add("right")
    loaded.touching = teacher.touching
    measured = nominal.copy()
    measured[3] += .15
    actual = wrist_point(measured, PAD)
    nominal_point = wrist_point(nominal, PAD)
    goal = (actual + nominal_point) / 2
    loaded.sim = SimpleNamespace(red_cube=Cube(actual), green_cube=Cube(goal),
                                 task_config=SimpleNamespace(cube_half_size_m=.015))
    obs["joint_position"][1] = measured
    corrected = loaded(obs)
    motion = wrist_point(corrected[1], PAD)[:2] - nominal_point[:2]
    assert motion @ (goal[:2] - actual[:2]) > 0

    dropped = CartesianTeacher(Actor(), "stack", teach_pick=False, teach_place=True)
    dropped.sim = loaded.sim
    dropped.picked.add("right")
    dropped.held_offset["right"] = PAD.copy()
    dropped.touching = lambda arm, cube: 0
    np.testing.assert_array_equal(dropped(obs), np.stack([nominal, nominal + .01]))
    assert not dropped.records


@pytest.mark.parametrize("success,expected", [(False, {("right", 1)}),
                                              (True, {("right", 1), ("right", 5)})])
def test_collection_qualifies_only_verified_arms_and_settled_placements(tmp_path, monkeypatch, success, expected):
    records = [(arm, phase, None, np.ones(6)) for arm in ("right","left") for phase in (1,5)]
    teacher = SimpleNamespace(bind=lambda sim: None, picked={"right","left"}, records=records)
    monkeypatch.setattr(sim_demonstrations, "policy_for", lambda *args: object())
    monkeypatch.setattr(sim_demonstrations, "CartesianTeacher", lambda *args, **kw: teacher)
    def trial(task, policy, seed, noise, stopped, *, on_reset):
        assert on_reset is teacher.bind
        return {"success": success, "handoff_held": {"right": True, "left": False}}
    monkeypatch.setattr(sim_demonstrations, "trial", trial)
    _, groups = sim_demonstrations.collect((tmp_path, {"task":"sort","weights":[]}, "cpu", 1,
                                            .003, "cartesian", tmp_path/"stop"))
    assert set(groups) == expected
