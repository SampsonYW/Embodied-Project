import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.metric_contact import FORMAT, evaluate, policy
from embodied_project.strategies.neural_contact.sac import actor_hash
from embodied_project.workspace import write_json


@pytest.fixture(params=("lift", "sort"))
def source(tmp_path, request):
    task = request.param
    model = policy.LocalActor()
    controls = dict(guarded_stages=True, **({"verify_grasp":True} if task=="lift" else {"verify_sort_grasp":True}))
    settings = dict(task=task, vision="vision.json", vision_sha256="vision", planner_sha256="planner",
                    camera_stride=2, feedback=controls)

    def save(path, stage, bias, updates=0, parent=None):
        with torch.no_grad():
            model.mean.bias[0] = bias
        policy.save_actor(path, model, stage=stage, parent_sha256=parent, **settings)
        return dict(file=path.name, artifact_sha256=digest(path), weights_sha256=actor_hash(model),
                    lifetime=dict(optimizer_updates=updates, environment_steps=100*updates))

    bc, nominal, run = tmp_path/"bc.pt", tmp_path/"nominal.pt", tmp_path/"train"
    run.mkdir()
    save(nominal, "metric_nominal", 0.)
    save(bc, "metric_physical_bc", .1)
    _, meta = policy.load_actor(bc)
    write_json(tmp_path/"protocol.json", {})
    config = dict(algorithm="outcome_rloo", action_contract=FORMAT, source_bc_sha256=digest(bc), task=task,
                  planner_sha256="planner", vision_sha256="vision", camera_stride=2, feedback=controls,
                  retry_monitor_sha256=meta.get("retry_monitor_sha256"), seed_start=5000, seed_span=90)
    write_json(run/"config.json", config)
    shots = {n:save(run/(n+".pt"),"outcome_rloo",bias,updates,digest(bc)) for n,bias,updates in (
        ("initial",.1,0),("unchanged",.1,2),("middle",.3,4),("final",.6,8))}
    write_json(run/"summary.json", {"checkpoints":shots})
    return task, bc, nominal, run, meta


def test_task_lineage_and_explicit_binary_reward_stage(source):
    task,bc,nominal,run,meta = source
    def read():
        return evaluate.candidates(bc,nominal,[run],task,meta)[0]
    records = read()
    assert [r["label"] for r in records] == ["bc","nominal","outcome_rloo-1-middle","outcome_rloo-1-final"]
    assert records[-1]["stage"] == "outcome_rloo" and records[-1]["environment_steps"] == 800
    assert records[-1]["source_bc_sha256"] == digest(bc)
    cfg = json.loads((run/"config.json").read_bytes())
    write_json(run/"config.json", dict(cfg,planner_sha256="unrelated"))
    with pytest.raises(ValueError, match="planner"):
        read()
    write_json(run/"config.json", dict(cfg,source_bc_sha256="other"))
    with pytest.raises(ValueError, match="lineage"):
        read()
    write_json(run/"config.json", dict(cfg,feedback={}))
    with pytest.raises(ValueError, match="stage controls"):
        read()


def test_cli_fresh_paired_development_then_frozen_strong(source, monkeypatch):
    task,bc,nominal,run,meta = source
    root = bc.parent
    starts, closed, published = [], [], []

    class World:
        def __init__(self,*_):
            self.env = SimpleNamespace(close=lambda:closed.append(self))
            self.called = False

        def collect_audit(self, job, candidate, recording):
            assert not self.called
            self.called = True
            _,_,seed,action_seed,_,stochastic = job
            assert seed == action_seed and not stochastic
            self.condition = {"sha256":str(seed),"cubes":[seed],"joints":[0],"actuator_seed":seed}
            starts.append((seed, candidate["label"]))
            win = candidate["stage"] == "outcome_rloo" and candidate["optimizer_updates"] == 8
            lift = {"two_finger_held":True}
            row = dict(seed=seed,partial=False,stochastic=False,censored=0,decisions=1,success=win,
                planner_rejection=None,final_stable=True,final_robot_contact=False,close_to_lift={"fingers_now":2},
                lift_handoff=lift,stage_events={"right":{"lift":lift},"left":{"lift":lift}},
                final_red_in_target=True,final_green_in_target=win)
            return [(None,None,None,None,0.)], row

    @contextmanager
    def publish(*_, **kwargs):
        yield lambda r:published.append(r) if r["stage"] == "outcome_rloo" else None, root/"stop"

    monkeypatch.setattr(evaluate, "AuditSampler", World)
    monkeypatch.setattr(evaluate, "check_excluded", lambda *_: None)
    monkeypatch.setattr(evaluate, "strong_report", publish)
    common = ["--root",str(root),"--task",task,"--bc",str(bc),"--workers","1","--device","cpu","--course-count","0"]
    dev, strong = root/"dev", root/"strong"
    evaluate.main(common + ["--run",str(run),"--checkpoint","middle,final","--dev-first","240","--dev-count","3",
                            "--dev-strong-only","--development-only","--output",str(dev)])
    protocol = json.loads((dev/"protocol.json").read_bytes())
    assert protocol["dev_strong_only"] and protocol["development"] == [242,245,248]
    selection = json.loads((dev/"selection.json").read_bytes())
    assert selection["best_rl"]["label"] == "outcome_rloo-1-final"
    assert selection["feedback"] == meta["feedback"]
    assert selection["retry_monitor_sha256"] == meta.get("retry_monitor_sha256")
    assert len(starts) == 12 and len(closed) == len(starts)
    with pytest.raises(ValueError, match="overlap"):
        evaluate.main(common + ["--final-from",str(dev),"--test-first","245","--test-count","2",
                                "--output",str(root/"reused")])
    evaluate.main(common + ["--final-from",str(dev),"--test-first","71","--test-count","2","--output",str(strong)])
    data = json.loads((strong/"final-strong.json").read_bytes())
    assert data["fresh_scene_per_candidate"] and data["seeds"] == [71,74]
    assert json.loads((strong/"protocol.json").read_bytes())["dev_strong_only"]
    assert len(starts) == 18 and len(closed) == len(starts)
    assert [r["seed"] for r in published] == [71,74]
    result = data["policies"]["best_rl"]
    assert result["stage"] == "outcome_rloo" and result["overall"]["successes"] == 2
    assert result["overall"]["arms"]["right"]["verified_lift_rate_per_layout"] == 1.
    if task == "sort":
        before = data["policies"]["bc"]["overall"]
        assert before["red_in_target_rate_per_layout"] == 1. and before["green_in_target_rate_per_layout"] == 0.


@pytest.mark.parametrize("start", [30,31,32])
def test_full_strength_development_counts_and_actual_overlap(start):
    dev, strong, _ = evaluate.split_seeds(start,36,300,48,0,0,dev_strong_only=True)
    assert dev == list(range(32,138,3)) and strong == list(range(302,444,3))
    assert evaluate.split_seeds(start,36,300,48,0,0)[0] == list(range(start,start+36))
    with pytest.raises(ValueError,match="disjoint"):
        evaluate.split_seeds(start,36,135,3,0,0,dev_strong_only=True)
    with pytest.raises(ValueError,match="inconsistent"):
        evaluate.recorded_dev_strong_only({"dev_strong_only":True,"development":[32,35,41]})
