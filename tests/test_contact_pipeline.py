import json

import numpy as np
import pytest

from embodied_project.strategies.hybrid.demonstrations import contact_segments
from embodied_project.strategies.hybrid.movement import PHASE_NAMES
from embodied_project.strategies.hybrid.rollouts import carried_arms, skill_scores
from embodied_project.strategies.hybrid.workflow import check_splits, course_report, readiness


def test_imitation_phase_targets_do_not_depend_on_encoder_zero():
    jaw = np.r_[np.ones(33), np.linspace(1, 0, 7), np.zeros(65),
                np.linspace(0, 1, 6), np.ones(12)]
    sections = contact_segments(jaw, "stack")
    assert sorted(sections) == [1, 2, 3, 5, 6]
    assert sections == contact_segments(jaw+21., "stack")
    assert all(sections[a][1] <= sections[b][0] for a,b in ((1,2), (2,3), (3,5), (5,6)))
    assert contact_segments(np.ones(100), "stack") == {}


def test_held_height_alone_cannot_qualify_a_place_and_proximity_precedes_support():
    def row(offset, held, supported=False):
        return dict(seed=12, success=False, handoff_m={"right":.06}, handoff_held={"right":held},
                    supported=supported, center_offset_m=offset,
                    placement_sample={"right": dict(offset_m=offset,height_gap_m=0.)})
    assert carried_arms("stack",row(.008,False)) == []
    assert skill_scores("stack",row(.008,False),"place") == {}
    before_support = [skill_scores("stack",row(d,True),"place")["right"] for d in (.008,.015,.030)]
    assert before_support[0] > before_support[1] > before_support[2] > 0
    assert skill_scores("stack",row(.008,True,True),"place")["right"] > before_support[0]


def test_readiness_allows_a_weak_student_with_real_skill_feedback():
    fit = {"training": {p:{"samples":100} for p in PHASE_NAMES}}
    weak = [dict(success=False,handoff_held={"right":False}) for _ in range(11)]
    # One success can train even if an independent planner succeeds on two or more.
    assert readiness("stack",fit,{},weak+[dict(success=True)])["ready_for_rl"]
    assert readiness("stack",fit,{},weak+[dict(success=False,handoff_held={"right":True})])["ready_for_rl"]
    assert readiness("stack",fit,{"teacher_outcomes":{"teacher":{"pinched_lifts":1}}},weak)["ready_for_rl"]
    assert not readiness("stack",fit,{},weak)["ready_for_rl"]


def test_selection_uses_course_cases_and_never_reuses_evaluation_layouts(tmp_path, monkeypatch):
    cases = [dict(name="baseline"),dict(name="combined_random",robot={"action_noise_std_rad":.003})]
    recipe = {k:dict(seed=x,layouts=2) for k,x in
              (("alignment",120600),("development",915600),("selection",936600),("evaluation",68400))}
    recipe["evaluation"]["cases"] = cases
    check_splits(recipe)
    with pytest.raises(ValueError,match="overlap"):
        check_splits(dict(recipe,selection={"seed":100003,"layouts":2}))
    seen = []
    def stub(config, *, output_dir, workers, root):
        seen.append(config["jobs"][0])
        output_dir.mkdir()
        (output_dir/"summary.json").write_text(json.dumps(dict(planned=4,completed=4,errors=0)))
        return output_dir
    monkeypatch.setattr("embodied_project.evaluation.runner.run_suite",stub)
    for section in ("selection","evaluation"):
        start=recipe[section]["seed"]
        course_report(tmp_path,tmp_path/section,{"stack":tmp_path/"aligned.json"},recipe,list(range(start,start+2)),"cpu",1)
    assert seen[0]["cases"] == seen[1]["cases"] == cases
    assert seen[0]["actuation_group"] == seen[1]["actuation_group"]
    assert set(seen[0]["seeds"]).isdisjoint(seen[1]["seeds"])
