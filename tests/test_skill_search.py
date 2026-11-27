import json

import numpy as np
import pytest

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.hybrid.movement import PHASES, SHAPE, load_movement, model_data
from embodied_project.strategies.hybrid.skill_search import AXES, physical_axes, select_probe
from embodied_project.strategies.hybrid.skill_training import _carry_candidates, fit_online, paired_scores
from embodied_project.workspace import write_json


@pytest.mark.parametrize("task,skill", [
    ("lift", "pick"), ("stack", "pick"), ("stack", "place"), ("sort", "pick"), ("sort", "place")
])
def test_contact_axes_move_the_reference_tip_along_the_named_axis(task, skill):
    axes = physical_axes(task, skill)
    for axis, name in enumerate(AXES[:3]):
        for signs in axes.calibration[name].values():
            for sign in (-1, 1):
                shift = np.array(signs[str(sign)]["tip_rtz_mm"])
                assert 1.5 < sign*shift[axis] < 4.1
                assert np.max(np.abs(np.delete(shift, axis))) < .6
    inactive = [i for i, p in enumerate(PHASES) if (p > 3) == (skill == "pick")]
    assert not np.any(axes.deltas[:, inactive])
    assert not np.any(axes.deltas[:, :, :, 3:])
    assert not np.any(axes.deltas[3, :, :-1])


def test_poll_uses_arm_layout_evidence_and_requires_a_signed_contrast():
    # One lucky carry with a difference of 1 loses to four consistent differences of .4.
    choice, stats = select_probe([[(1., 0.)], [(0., .4)]*4, []], possible_pairs=4)
    assert choice == (1, -1)
    assert [s["matched"] for s in stats] == [1, 4, 0]
    assert stats[0]["paired_gain"] == pytest.approx(.25)
    assert select_probe([[(2., 2.)], []], 4)[0] is None
    assert select_probe([[], []], 4)[0] is None
    row = dict(seed=3, handoff_m={"right": .1}, handoff_held={"right": False}, supported=True,
               center_offset_m=.003, success=False)
    assert paired_scores("stack", row, row, "place") == []


@pytest.mark.parametrize("flat", [False, True])
def test_normal_training_entry_improves_known_objective_and_leaves_flat_policy_untouched(tmp_path, flat):
    basis = physical_axes("lift", "pick").deltas.reshape(4, -1)
    initial_weights = np.zeros(SHAPE, dtype=np.float32)
    initial_weights[:, :, -1] = .23
    initial = tmp_path/"aligned.json"
    write_json(initial, model_data("lift", {}, initial_weights, 4, "sim_imitation"))
    target = np.array([2., 1., 0., 0.])

    class KnownObjective:
        stop_file = tmp_path/"stop"

        def run(self, entries, deadline=None):
            rows = []
            for model, seed in entries:
                displacement = np.asarray(model["weights"])-initial_weights
                coordinates = np.linalg.lstsq(basis.T, displacement.ravel(), rcond=None)[0].round(5)
                distance = float(np.sum((target-coordinates)**2))
                height = .04 if flat else .049*np.exp(-distance/4.)
                success = not flat and distance < 1e-7
                rows.append(dict(seed=seed, steps=3, success=success, handoff_m={"right": height},
                                 handoff_held={"right": success}, **{"return": float(height)}))
            return rows

    runner = KnownObjective()
    start = load_movement(initial, "lift")
    dev = runner.run([(start, s) for s in [910000, 910001]])
    dest = tmp_path/"rl"
    best = fit_online(runner, initial, dev, dest, dict(layouts=4, directions=4, iterations=4, search_seconds=60), 419)
    rows = [json.loads(l) for l in (dest/"metrics.jsonl").read_text().splitlines()]
    assert all(r["completed"] for r in rows)
    assert all(digest(dest/f"retained-{i:03}.json") == r["retained_sha256"] for i, r in enumerate(rows))
    assert rows[-1]["training_env_steps"] == 4*2*4*4*3
    assert digest(best) == rows[-1]["retained_sha256"]
    end = np.array(load_movement(best, "lift")["weights"])
    if flat:
        assert all(r["accepted_updates"] == 0 for r in rows)
        assert rows[-1]["validation_env_steps"] == 0
        np.testing.assert_array_equal(end, initial_weights)
    else:
        assert [r["accepted_updates"] for r in rows] == [0, 1, 2, 3, 3]
        assert rows[-1]["retained"]["successes"] == 2
        np.testing.assert_allclose((end-initial_weights).ravel(), target @ basis, atol=1e-6)


def test_only_training_resets_are_loaded_as_unverified_carry_hints(tmp_path):
    write_json(tmp_path/"alignment.json", dict(training_seeds=[7, 8, 9]))
    records = [
        dict(seed=7, handoff_m={"right": .06}),
        dict(seed=8, handoff_m={"right": .09}, handoff_held={"right": False}),
        dict(seed=9, handoff_held={"right": True}),
        dict(seed=99, handoff_held={"right": True}),
    ]
    (tmp_path/"trajectories.jsonl").write_text("\n".join(map(json.dumps, records)))
    assert _carry_candidates("stack", tmp_path/"aligned.json", [9]) == {7}


@pytest.mark.parametrize("task,missing", [("lift", "handoff_held"), ("stack", "handoff_held"),
                                         ("stack", "placement_sample"), ("sort", "placement_sample")])
def test_old_development_rows_are_replayed_once_on_the_same_ordered_layouts(tmp_path, task, missing):
    initial = tmp_path/"aligned.json"
    write_json(initial, model_data(task, {}, np.zeros(SHAPE), 4, "sim_imitation"))
    panel = [dict(seed=s, steps=7, success=False, handoff_m={}, handoff_held={}, placement_sample={},
                  **{"return": 0.}) for s in (916003, 916001)]
    old = [dict(row, success=True) for row in panel]
    del old[1][missing]

    class Recorder:
        stop_file = tmp_path/"stop"
        calls = 0

        def run(self, entries):
            self.calls += 1
            assert [s for _, s in entries] == [row["seed"] for row in panel]
            assert all(m == load_movement(initial, task) for m, _ in entries)
            return panel

    runner = Recorder()
    opts = dict(layouts=1, directions=1, iterations=0, search_seconds=60)
    for name, baseline in (("legacy", old), ("current", panel)):
        out = tmp_path/name
        fit_online(runner, initial, baseline, out, opts, 419)
        log = json.loads((out/"metrics.jsonl").read_bytes())
        assert log["retained"]["successes"] == 0
        assert log["validation_env_steps"] == (14 if name == "legacy" else 0)
        assert log["training_env_steps"] == 0
        assert runner.calls == 1
