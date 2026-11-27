import importlib.util
import json
from pathlib import Path

import numpy as np

from embodied_project.strategies.hybrid.movement import SHAPE, model_data
from embodied_project.workspace import write_json


script = Path(__file__).resolve().parents[1] / "examples/diagnose_contact_search.py"
spec = importlib.util.spec_from_file_location("diagnose_contact_search", script)
diagnosis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnosis)


def probe(seed, height, passed=False):
    return dict(seed=seed, steps=100, success=passed, handoff_m={"right": height}, handoff_held={"right": False},
                probe_action_count=10, probe_action_rms_rad=.002, probe_action_max_rad=.008)


def test_recorded_and_center_search_diagnosis(tmp_path, monkeypatch):
    write_json(tmp_path / "protocol.json", dict(task="stack", optimization_seeds=[419], action_noise_std_rad=.003))
    folder = tmp_path / "revised-419"
    folder.mkdir()
    model = model_data("stack", {}, np.zeros(SHAPE), 4, "reinforcement")
    write_json(folder / "retained-000.json", model)
    dev = dict(successes=1, episodes=12)
    initial = dict(attempt=0, retained=dev, search_method="physical_poll",
                   retained_sha256=diagnosis.digest(folder / "retained-000.json"))
    metric = dict(attempt=1, skill="pick", completed=True, reason="development_rejected", search_method="physical_poll",
                  retained=dev, proposed=dict(successes=0, episodes=12), accepted=False, layouts=[10, 11],
                  selected_direction=0, selected_sign=1,
                  directions=[dict(axes=[1, 0, 0, 0], radius=.25, paired_gain=.2),
                              dict(axes=[0, 1, 0, 0], radius=.25, paired_gain=.1)])
    (folder / "metrics.jsonl").write_text("\n".join(map(json.dumps, [initial, metric])) + "\n")
    heights = {0: {1: [.020, .010], -1: [0., .010]}, 1: {1: [.045, .045], -1: [.040, .040]}}
    rows = [dict(probe(s, h, passed=(i == 1 and p == 1)), attempt=1, skill="pick", direction=i, sign=p)
            for i in range(2) for p in (1, -1) for s,h in zip([10, 11], heights[i][p])]
    (folder / "episodes.jsonl").write_text("\n".join(map(json.dumps, reversed(rows))) + "\n")
    seen = []

    class Runner:
        def __init__(self, root, device, workers, noise, stop):
            assert noise == .003

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def run(self, entries):
            seen.extend(entries)
            return [probe(s, .025) for _,s in entries]

    monkeypatch.setattr(diagnosis, "Rollouts", Runner)
    first = json.loads(diagnosis.diagnose(tmp_path, tmp_path).read_bytes())
    assert not seen and first["replayed_center_episodes"] == 0
    second = json.loads(diagnosis.diagnose(tmp_path, tmp_path, replay=True).read_bytes())
    assert len(seen) == second["replayed_center_episodes"] == 2
    row = second["runs"]["419"]["attempts"][0]
    assert row["unique_complete_layouts"] == 2 and row["complete_signed_rollouts"] == 8
    assert row["development"]["decision"] == "rejected" and row["measured_action"]["measured_ticks"] == 80
    assert row["selection"]["omissions_preserving_winner"] == 1
    assert row["selection"]["max_layout_share_of_absolute_skill_gain"] == 1.
    assert row["selection"]["versus_replayed_center"]["paired_skill_gain_per_matched_arm_layout"] < 0
    comparisons = row["center_comparisons"]
    assert len(comparisons["all_signed_probes"]) == 4
    counter = next(c for c in comparisons["selected_counterexamples"] if (c["direction"], c["sign"]) == (1, 1))
    assert counter["matched_arm_layouts"] == 2 and counter["omissions_preserving_counterexample"] == 2
    assert counter["alternative_vs_center_all_layouts"]["first_only_layouts"] == [10, 11]
    assert not counter["selected_vs_center_all_layouts"]["first_only_layouts"]
    assert second["runs"]["419"]["by_skill"]["pick"]["attempts_at_radius_floor"] == [1]
    again = diagnosis.diagnose(tmp_path, tmp_path, reuse_centers=tmp_path / "search_diagnosis.json")
    assert json.loads(again.read_bytes())["runs"] == second["runs"] and len(seen) == 2


def test_place_support_and_geometry_are_independent_of_outcome_component():
    def placed(seed, success, held=True, dist=.006):
        return dict(seed=seed, handoff_m={"right": .06}, handoff_held={"right": held}, success=success,
                    supported=False, center_offset_m=.04, placement_sample={"right": dict(offset_m=dist, height_gap_m=0.)})
    a, b = placed(3, True, dist=.04), placed(3, False)
    pair = diagnosis.matched("stack", "place", a, b)
    assert diagnosis.agreement([pair])["decisive_aligned"] == 1
    assert diagnosis.agreement([pair], early=True)["decisive_opposed"] == 1
    indexed = {(0,3,1):a, (0,3,-1):b, (1,3,1):placed(3, False, held=False), (1,3,-1):b}
    pre = diagnosis.place_handoffs("stack", indexed, [3])[3]["right"]
    assert pre["held_disagrees"] and pre["held_true"] == 3 and pre["height_spread_m"] == 0.
    results = diagnosis.compare_with_centers("stack", "place", indexed, {3:b}, (0, -1), 2, [3], 1)
    missing = next(r for r in results["all_signed_probes"] if (r["direction"], r["sign"]) == (1, 1))
    assert missing["common_support_with_selected"]["counterexample"] is None
    assert not missing["common_support_with_selected"]["matched_arm_layouts"]


def test_unique_layout_winners_report_only_unambiguous_opposite_signs():
    rows = {(0,10,1):probe(10, .04), (0,10,-1):probe(10, .01), (0,11,1):probe(11, .01),
            (0,11,-1):probe(11, .04), (0,12,1):probe(12, .02), (0,12,-1):probe(12, .02)}
    result = diagnosis.layout_winners("stack", "pick", rows, [10, 11, 12], [dict(axes=[1, 0, 0, 0])], None)
    assert result["layout_pairs_with_two_unique_winners"] == 1
    assert result["opposite_sign_same_direction_pairs"][0]["layouts"] == [10, 11]


def test_counterexample_requires_a_truly_nonpositive_selected_gain():
    rows = {(0,10,1):probe(10, .02 + 1e-11), (0,10,-1):probe(10, .01),
            (1,10,1):probe(10, .03), (1,10,-1):probe(10, .02)}
    result = diagnosis.compare_with_centers("stack", "pick", rows, {10: probe(10, .02)}, (0, 1), 2, [10], 1)
    assert not result["selected_counterexamples"]
