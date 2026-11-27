from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.metric_contact import evaluate, feedback, policy
from embodied_project.strategies.metric_contact.frozen_actor import freeze_actor, shared_retry_pin, verify_publication
from embodied_project.strategies.metric_retry import visual_lift
from embodied_project.strategies.neural_contact.sac import actor_hash
from embodied_project.workspace import write_json


def save(path,stage,task="lift",controls=None,pin=None):
    actor=policy.LocalActor()
    policy.save_actor(path,actor,task=task,stage=stage,vision="metric.json",vision_sha256="vision",planner_sha256="plan",
                      feedback=controls,retry_monitor_sha256=pin)
    return dict(label=stage,path=str(path),sha256=digest(path),weights_sha256=actor_hash(actor),stage=stage)


def test_coarse_unchanged_recipe_is_byte_identical_and_repackaging_pins_the_exact_legacy_rule(tmp_path):
    root=save(tmp_path/"base.pt","sac")
    same=freeze_actor(root,tmp_path/"original.pt",{})
    assert same["sha256"]==root["sha256"]
    active={"verify_grasp":True}
    pin=visual_lift.fingerprint(legacy=True)
    frozen=freeze_actor(root,tmp_path/"selected.pt",active,pin)
    actor,meta=policy.load_actor(frozen["path"])
    assert meta["retry_monitor_sha256"]==pin and meta["feedback"]==active
    assert actor_hash(actor)==root["weights_sha256"] and digest(root["path"])==root["sha256"]
    receipt=dict(published={"selected":frozen},feedback=active,retry_monitor_sha256=pin)
    assert verify_publication(frozen,root,receipt,"selected",active,pin)==frozen
    altered=deepcopy(receipt); altered["published"]["selected"]["retry_monitor_sha256"]=visual_lift.fingerprint()
    with pytest.raises(ValueError,match="receipt"):
        verify_publication(frozen,root,altered,"selected",active,pin)
    assert verify_publication(same,root,{},"selected",{},None)==same
    with pytest.raises(ValueError,match="original development checksum"):
        verify_publication(frozen,root,{},"selected",active,pin)
    disabled=freeze_actor(frozen,tmp_path/"without_retry.pt",{})
    assert "retry_monitor_sha256" not in policy.load_actor(disabled["path"])[1]


def test_verify_grasp_requires_a_single_monitor_for_the_whole_comparison():
    active={"verify_grasp":True}
    old,new=visual_lift.fingerprint(legacy=True),visual_lift.fingerprint()
    records=[dict(feedback=active,retry_monitor_sha256=s) for s in (old,new)]
    assert shared_retry_pin(active,{},records[:1])==old
    with pytest.raises(ValueError,match="common"):
        shared_retry_pin(active,{},records)
    assert shared_retry_pin(active,{},records,new)==new
    with pytest.raises(ValueError,match="unversioned"):
        shared_retry_pin(active,{"feedback":active},[])
    assert shared_retry_pin(active,{"feedback":active},[],explicit_feedback=True)==new


def test_final_from_checks_published_files_and_reuses_the_frozen_feedback_without_physics(tmp_path,monkeypatch):
    bcpath,nompath=tmp_path/"bc.pt",tmp_path/"nominal.pt"
    bc=save(bcpath,"metric_physical_bc"); save(nompath,"metric_nominal")
    run_dir=tmp_path/"sac"; run_dir.mkdir()
    trained=save(run_dir/"actor.pt","sac")
    write_json(tmp_path/"protocol.json",{})
    write_json(run_dir/"config.json",dict(task="lift",resume_contract={"source_bc_sha256":bc["sha256"]},seed_start=100,seed_span=10))
    write_json(run_dir/"summary.json",dict(checkpoints={"middle":dict(file="actor.pt",elapsed=1.,
            lifetime={"optimizer_updates":3},artifact_sha256=trained["sha256"],weights_sha256=trained["weights_sha256"])}))
    active={"verify_grasp":True}; pin=visual_lift.fingerprint(legacy=True)
    opened=[]
    def fake_split(root,path,meta,records,seeds,device,workers,**kwargs):
        opened.append((list(seeds),meta["retry_monitor_sha256"]))
        log=path.with_suffix(".jsonl"); log.write_text("{}\n")
        scores={r["label"]:{"mean_strength_success":float(r["stage"]=="sac"),"by_strength":{"1.0":{"rate":1.}},
                            "weights_sha256":r["weights_sha256"]} for r in records}
        write_json(path,dict(policies=scores,seeds=seeds,episodes_sha256=digest(log),feedback=active,retry_monitor_sha256=pin))
        return scores
    @contextmanager
    def report(*args,**kwargs):
        assert args[4]["retry_monitor_sha256"]==pin
        yield None,tmp_path/"stop"
    monkeypatch.setattr(evaluate,"physical_split",fake_split)
    monkeypatch.setattr(evaluate,"check_excluded",lambda *args:None)
    monkeypatch.setattr(evaluate,"strong_report",report)
    args=SimpleNamespace(task="lift",root=tmp_path,bc=bcpath,nominal=nompath,output=tmp_path/"rank",workers=1,
        shortlist_top=1,dev_count=3,dev_first=3,shortlist=[],run=[run_dir],checkpoint=[],test_first=250,test_count=1,
        course_first=None,course_count=0,bc_protocol=None,device="cpu",development_only=True,final_from=None,
        feedback=list(active),retry_monitor_sha256=pin)
    evaluate.run(args)
    selection=json.loads((args.output/"selection.json").read_bytes())
    assert selection["selected"]["sha256"]==trained["sha256"]
    assert selection["published"]["selected"]["sha256"]==digest(args.output/"selected.pt")!=trained["sha256"]
    for name in ("selected.pt","best-rl.pt"):
        assert policy.load_actor(args.output/name,task="lift")[1]["retry_monitor_sha256"]==pin
    args.final_from,args.output=args.output,tmp_path/"final"
    args.run,args.development_only,args.feedback,args.retry_monitor_sha256=[],False,None,None
    evaluate.run(args)
    assert opened==[([3,4,5],pin),([251],pin)]
    assert digest(args.output/"selected.pt")==digest(args.final_from/"selected.pt")
    # Same tensors, but a valid checkpoint with the wrong embedded execution rule must fail admission.
    (args.final_from/"best-rl.pt").write_bytes(Path(trained["path"]).read_bytes())
    args.output=tmp_path/"invalid"
    with pytest.raises(ValueError,match="receipt"):
        evaluate.run(args)
    assert not args.output.exists()
