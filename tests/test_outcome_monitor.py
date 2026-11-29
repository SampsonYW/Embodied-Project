import json

import pytest

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control import outcome_monitor as monitor


@pytest.mark.parametrize("task", ["lift","sort","stack"])
def test_single_checkpoint_reuses_bc_pairs_and_rejects_stale_or_corrupt_scores(tmp_path, monkeypatch, task):
    bc,actor = tmp_path/"bc.pt",tmp_path/"candidate.pt"
    bc.write_bytes(b"bc")
    actor.write_bytes(b"checkpoint")
    baseline,score = tmp_path/"baseline.json",tmp_path/"score.json"
    state = {"calls":[], "condition_shift":0}
    def prepare(root, task, source, checkpoint, seeds):
        sha = digest(checkpoint)
        stage = monitor.BC_STAGE[task] if checkpoint == source else "outcome_rloo"
        record = dict(stage=stage,sha256=sha,weights_sha256=sha)
        contract = dict(format=monitor.FORMAT,task=task,seeds=seeds,source_bc_sha256=digest(source),
                        source_bc_weights_sha256=digest(source),deterministic=True,strength=1.)
        return {},record,contract
    def sample(seed):
        item = state["record"]
        is_bc = item["stage"] == monitor.BC_STAGE[task]
        state["calls"].append((seed,is_bc))
        win = seed == (2 if is_bc else 5)
        handoff = {"two_finger_held":True}
        return dict(seed=seed,strength=1.,steps=3,success=win,decisions=1,partial=False,stochastic=False,
            stage=item["stage"],weights_sha256=item["weights_sha256"],peak_red_m=.05,final_xy_m=.002,final_gap_m=.001,
            condition=dict(sha256=str(seed+state["condition_shift"]),joints=[0],cubes=[seed],actuator_seed=seed),
            prefix=dict(commands=[[0.,1.]],snapshot=None),lift_handoff=handoff,first_refinement=None,
            final_supported=win,final_stable=True,final_robot_contact=False,release_by_vote=False,forced_release=False,
            close_to_lift=dict(fingers_now=2),stage_events={},final_red_in_target=win,final_green_in_target=True,
            planner_rejection=None)
    monkeypatch.setattr(monitor,"prepare",prepare)
    monkeypatch.setattr(monitor,"_initialize",lambda root,task,meta,record,device:state.update(record=record))
    monkeypatch.setattr(monitor,"_one",sample)
    common = ["--root",str(tmp_path),"--task",task,"--bc",str(bc),"--first","1","--count","2","--device","cpu"]
    base_args = common+["--actor",str(bc),"--output",str(baseline)]
    args = common+["--actor",str(actor),"--output",str(score),"--reference",str(baseline)]
    monitor.main(base_args)
    monitor.main(base_args)
    assert state["calls"] == [(2,True),(5,True)]
    state["condition_shift"] = 1
    with pytest.raises(ValueError,match="conditions"):
        monitor.main(args)
    assert not score.exists()
    state["condition_shift"] = 0
    monitor.main(args)
    result = json.loads(score.read_bytes())
    assert result["successes"] == 1 and result["rate"] == .5 and result["delta_over_bc"] == 0.
    assert result["gained_over_bc"] == [5] and result["lost_from_bc"] == [2]
    assert len(state["calls"]) == 5
    monitor.main(args)
    assert len(state["calls"]) == 5
    if task == "stack":
        rows = [json.loads(l) for l in score.with_suffix(".jsonl").read_bytes().splitlines()]
        assert all(r["matched_prefix_vs_bc"]["matched"] for r in rows)
    result["gained_over_bc"] = []
    score.write_text(json.dumps(result))
    with pytest.raises(ValueError,match="scores"):
        monitor.main(args)
    baseline.with_suffix(".jsonl").write_bytes(b"bad rows")
    with pytest.raises(ValueError,match="Incompatible"):
        monitor.main(base_args)


def test_cached_stack_reference_rejects_a_different_prefix_even_when_initial_conditions_match():
    condition = dict(sha256="case",actuator_seed=10,cubes=[0.],joints=[0.])
    base = dict(seed=2,condition=condition,prefix=dict(commands=[[0.]],snapshot=None))
    other = dict(base,prefix=dict(commands=[[.001]],snapshot=None))
    with pytest.raises(ValueError,match="grasp prefix"):
        monitor.compare_condition(base,other,"stack")
