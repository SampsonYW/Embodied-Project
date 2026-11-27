import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.metric_contact import feedback as controls
from embodied_project.strategies.metric_retry.policy import RetryPolicy
from embodied_project.strategies.metric_stack import collect, evaluate, imitation, policy, sampler
from embodied_project.strategies.neural_contact.sac import actor_hash
from embodied_project.workspace import write_json


ACTIVE = dict(adaptive_hover=True,verify_grasp=True,verify_release=True)


def test_original_coarse_arm_receives_its_own_grasp_monitor_and_only_supported_controls(tmp_path):
    class Coarse:
        sensor = SimpleNamespace(task="stack")
        planner = SimpleNamespace()

        def reset(self):
            self.diagnostics = {}

    original = Coarse()
    wrapped = sampler.original_policy(SimpleNamespace(prefix=original),tmp_path,ACTIVE)
    assert isinstance(wrapped,RetryPolicy) and wrapped.base is original and wrapped.enabled
    assert not wrapped.precision and original.planner.adapt_hover
    assert sampler.prefix_feedback(ACTIVE)=={"adaptive_hover":True,"verify_grasp":True}
    assert sampler.original_policy(SimpleNamespace(prefix=original),tmp_path,{"verify_release":True}) is original


def test_original_stack_baseline_drops_every_precision_only_control(monkeypatch):
    fine = dict(ACTIVE,recenter_stack=True)
    monkeypatch.setattr(controls,"settings",lambda task,requested,precision:dict(requested))
    assert evaluate.deployed_feedback({"stage":"original_prefix"},fine)=={"adaptive_hover":True,"verify_grasp":True}
    assert evaluate.deployed_feedback({"stage":"metric_stack_physical_bc"},fine)==fine


def test_expert_comparison_calls_monitored_original_before_every_command(monkeypatch):
    events = []
    class Original:
        planner = SimpleNamespace(motion_phase=None)
        required_cameras = ("right_wrist",)
        diagnostics = {"retry_issued":True}

        def reset(self): events.append("reset")
        def __call__(self,obs):
            assert tuple(obs["images"])==self.required_cameras
            events.append("checked_and_actuated")
            return np.zeros((2,6))

    terminal = dict(success=False,center_offset_m=.01,stack_supported=False,stable=True,robot_contact=False,success_streak=0)
    physics = SimpleNamespace(step=lambda cmd:(None,0,False,True,terminal))
    mock = SimpleNamespace(reset=lambda seed:(None,physics,None,terminal),env=SimpleNamespace(unwrapped=SimpleNamespace(max_episode_steps=1)))
    monkeypatch.setattr(collect,"_args",SimpleNamespace(alignment_data=None,feedback=ACTIVE))
    monkeypatch.setattr(collect,"_sampler",mock)
    monkeypatch.setattr(collect,"_original",Original())
    monkeypatch.setattr(collect,"_student",object())  # direct access to its raw prefix must fail
    monkeypatch.setattr(collect,"observation",lambda sampler,state,case,cams:{"images":dict.fromkeys(cams)})
    info,_,_ = collect.episode(77,"original_bc","validation")
    assert events==["reset","checked_and_actuated"] and info["stage_feedback"]["retry_issued"]


def cache(path, active, *, bind=True):
    meta = dict(action_contract=policy.FORMAT,schema=policy.SCHEMA,training_seeds=[1],validation_seeds=[2])
    if active is not None:
        meta["feedback"] = active
        if bind and active.get("verify_grasp"):
            meta["retry_monitor_sha256"] = controls.retry_fingerprint(active)
    x,y,t,e = np.zeros((1,4,48)), np.array([[0.,0.,0.,1.]]), np.array([0]), np.zeros((1,3))
    np.savez(path,metadata=json.dumps(meta),windows=x,actions=y,train_seed=[1],train_tick=t,train_error_m=e,
             val_windows=x,val_actions=y,validation_seed=[2],validation_tick=t,validation_error_m=e)


def test_feedback_supervision_cannot_be_relabelled_and_legacy_cache_remains_usable(tmp_path):
    path = tmp_path/"features.npz"
    cache(path,None)
    assert imitation.read(path,[])[0]["feedback"]=={}
    with pytest.raises(ValueError,match="physical rollouts"):
        imitation.read(path,ACTIVE)
    cache(path,ACTIVE)
    assert imitation.read(path)[0]["feedback"]==ACTIVE
    with pytest.raises(ValueError,match="physical rollouts"):
        imitation.read(path,["verify_grasp"])
    cache(path,ACTIVE,bind=False)
    with pytest.raises(ValueError,match="did not record"):
        imitation.read(path,ACTIVE)


def test_strong_physical_sampler_tracks_the_original_monitored_policy_without_using_raw_prefix(monkeypatch):
    events=[]
    class Original:
        planner=SimpleNamespace(motion_phase=None)
        required_cameras=("front","right_wrist")
        diagnostics={"retry_issued":True,"neural_actions":2}
        def reset(self): events.append("reset")
        def __call__(self,obs):
            assert tuple(obs)==self.required_cameras
            events.append("validate_and_control")
            return np.zeros((2,6))
    p=object.__new__(sampler.StackSampler)
    p._original,p.feedback,p.stop_file,p.gamma,p.shaping_weight=Original(),ACTIVE,None,.997,0.
    p.policy=SimpleNamespace(forced_release=False,opened_by_vote=False)
    p.env=SimpleNamespace(unwrapped=SimpleNamespace(max_episode_steps=1))
    p.condition={"sha256":"case"}
    metrics=dict(success=False,stack_supported=False,robot_contact=False,stable=True)
    phys=SimpleNamespace(step=lambda cmd:(None,0.,False,True,metrics))
    p.reset=lambda seed:(SimpleNamespace(actuator_seed=1),phys,None,metrics)
    monkeypatch.setattr(sampler,"camera_reading",lambda _s,_state,_case,cams:cams)
    monkeypatch.setattr(sampler,"placement_geometry",lambda sim:(.04,0.,.01))
    transitions,record=p.collect((0,None,17,10,float("inf"),False),audit=True,original=True)
    assert events==["reset","validate_and_control"] and not transitions
    assert record["stage_feedback"]=={"retry_issued":True} and record["original_neural_actions"]==2


def test_freeze_preserves_original_weights_and_pins_explicit_evaluation_controls(tmp_path):
    original = tmp_path/"actor.pt"
    model = policy.LocalActor()
    policy.save_actor(original,model,prefix="prefix.pt",prefix_sha256="a",vision="vision.json",vision_sha256="z",stage="sac")
    source_sha = digest(original)
    record = dict(path=str(original),sha256=source_sha,weights_sha256=actor_hash(model),stage="sac",artifact_feedback={})
    deployed = evaluate.freeze_actor(record,tmp_path/"selected.pt",ACTIVE)
    restored,meta = policy.load_actor(deployed["path"])
    assert digest(original)==source_sha and source_sha!=deployed["sha256"]
    assert meta["feedback"]==ACTIVE and actor_hash(restored)==record["weights_sha256"]
    same = evaluate.freeze_actor(deployed,tmp_path/"same.pt",ACTIVE)
    assert same["sha256"]==deployed["sha256"]


def test_old_development_result_cannot_be_reused_for_a_different_execution_recipe(tmp_path):
    file = tmp_path/"development.jsonl"
    file.write_text("{}\n")
    candidate = dict(sha256="a",weights_sha256="w",label="bc",stage="metric_stack_physical_bc")
    write_json(tmp_path/"protocol.json",dict(candidates=[candidate],format=policy.FORMAT,development=[2],
        independent_strong=[],independent_course=[],previously_exposed_layouts=[]))
    write_json(tmp_path/"development.json",dict(episodes_sha256=digest(file),seeds=[2],policies={"bc":{"weights_sha256":"w"}}))
    assert evaluate.read_screen(tmp_path,[candidate],{})[-1]=={2}
    with pytest.raises(ValueError,match="different sources"):
        evaluate.read_screen(tmp_path,[candidate],{"feedback":ACTIVE})


def test_official_course_passes_the_same_flags_as_the_physical_sampler(tmp_path,monkeypatch):
    plans = []
    def run(suite,*,archive,**kwargs):
        plans.append(suite["jobs"][0]); archive.mkdir()
        write_json(archive/"summary.json",{"errors":0,"completed":2})
        return archive
    monkeypatch.setattr(evaluate,"run_course_report",run)
    monkeypatch.setattr(evaluate,"compare_course",lambda p,fs:write_json(p,{"labels":list(fs)}))
    records = [dict(label="bc",weights_sha256="fine",stage="metric_stack_physical_bc",path="fine.pt"),
               dict(label="original_prefix",weights_sha256="coarse",stage="original_prefix",path="prefix.pt")]
    evaluate.official(Path(tmp_path),tmp_path,records,[17],"cpu",1,.003,ACTIVE)
    assert [p["parameters"]["feedback"] for p in plans]==[ACTIVE,sampler.prefix_feedback(ACTIVE)]
    assert all(p["parameters"]["retry_monitor_sha256"]==controls.retry_fingerprint(ACTIVE) for p in plans)
    assert all(p["seeds"]==[17] and p["actuation_group"]=="metric-stack-final-v1" for p in plans)
    assert json.loads((tmp_path/"final-course.json").read_text())["feedback"]==ACTIVE
