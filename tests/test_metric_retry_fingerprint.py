import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.metric_contact import feedback, policy as coarse
from embodied_project.strategies.metric_retry import visual_lift
from embodied_project.strategies.metric_stack import policy as fine, sac as stack_sac
from embodied_project.strategies.neural_contact import sac


ON={"verify_grasp":True}


@pytest.mark.parametrize("module,task",[(coarse,"lift"),(fine,"stack")])
def test_actor_records_current_and_historical_rules_without_changing_neural_weights(tmp_path,module,task):
    actor=module.LocalActor()
    source=dict(task=task,vision="vision.json",vision_sha256="sensor",stage="bc")
    if module is fine:
        source.update(prefix="prefix.pt",prefix_sha256="prefix")
    for name,controls,expected in (("old",{},None),("current",{"feedback":ON},visual_lift.fingerprint()),
                                  ("v1",{"feedback":ON,"retry_monitor_sha256":visual_lift.fingerprint(legacy=True)},
                                   visual_lift.fingerprint(legacy=True))):
        path=module.save_actor(tmp_path/(name+".pt"),actor,**source,**controls)
        restored,meta=module.load_actor(path)
        assert sac.actor_hash(actor)==sac.actor_hash(restored)
        assert ("retry_monitor_sha256" in meta)==(expected is not None)
        assert meta.get("retry_monitor_sha256")==expected
        assert feedback.control_fields(task,meta,precision=module is fine).get("retry_monitor_sha256")==expected
    row=torch.load(tmp_path/"v1.pt",weights_only=True)
    row["retry_monitor_sha256"]="0"*64
    torch.save(row,tmp_path/"corrupt.pt")
    with pytest.raises(ValueError,match="fingerprint"):
        module.load_actor(tmp_path/"corrupt.pt")


def test_historical_actor_can_be_explicitly_reconfigured_but_unattributed_replay_is_not_relabelled():
    legacy=visual_lift.fingerprint(legacy=True)
    current=visual_lift.fingerprint()
    unknown={"feedback":ON}
    assert feedback.recorded_retry_fingerprint(unknown) is None
    assert not feedback.same_recorded_controls(unknown,unknown)
    assert feedback.same_recorded_controls({},{"feedback":{}})
    assert feedback.control_fields("lift",unknown,[])=={"feedback":{}}
    assert feedback.control_fields("lift",unknown,["verify_grasp"])["retry_monitor_sha256"]==current
    assert feedback.control_fields("lift",dict(unknown,visual_rule=visual_lift.contract(legacy=True)))["retry_monitor_sha256"]==legacy
    with pytest.raises(ValueError,match="Unversioned"):
        feedback.control_fields("lift",unknown)
    with pytest.raises(ValueError,match="requires verify_grasp"):
        feedback.control_fields("lift",{},[],retry_monitor_sha256=current)


@pytest.mark.parametrize("module", [coarse,fine])
def test_demonstration_anchor_requires_identical_provable_grasp_rule(tmp_path,module):
    legacy,current=visual_lift.fingerprint(legacy=True),visual_lift.fingerprint()
    path=tmp_path/"features.npz"
    meta=dict(format=module.FORMAT,action_contract=module.FORMAT,feedback=ON,retry_monitor_sha256=legacy,
              task="lift" if module is coarse else "stack",vision_sha256="vision",planner_sha256="planner",camera_stride=2)
    extras=dict(train_seed=[10],validation_seed=[20])
    if module is coarse:
        meta["action_limits_rad"]=coarse.LOCAL_LIMITS.tolist()
        dims=6
    else:
        meta.update(prefix_sha256="prefix",alignment_sha256=None,training_seeds=[10],validation_seeds=[20])
        dims=4
    def load(pin):
        rec=dict(meta)
        if pin is None:
            rec.pop("retry_monitor_sha256")
        else:
            rec["retry_monitor_sha256"]=pin
        np.savez(path,metadata=json.dumps(rec),windows=np.zeros((1,4,48)),actions=np.zeros((1,dims)),**extras)
        if module is coarse:
            return sac.training_demos(path,"cpu",policy_meta=meta)
        return stack_sac.demonstrations(path,meta,"cpu",dict(rec,features_sha256=digest(path)))
    assert load(legacy)[0].shape==(1,4,48)
    for different in (current,None):
        with pytest.raises(ValueError,match="retry rule"):
            load(different)


def test_resume_will_not_mix_replay_from_another_rule_even_with_schedule_change(tmp_path):
    learner=SimpleNamespace(actor=torch.nn.Linear(1,1))
    payload=tmp_path/"training-state-0.pt"
    payload.write_bytes(b"previous replay")
    prev=dict(bc_weight=0.,feedback=ON,retry_monitor_sha256=visual_lift.fingerprint(legacy=True))
    manifest=tmp_path/"training-state.json"
    manifest.write_text(json.dumps(dict(format=sac.STATE_FORMAT,file=payload.name,sha256=digest(payload),
        actor_weights_sha256=sac.actor_hash(learner.actor),actor_artifact_sha256="actor",contract=prev)))
    with pytest.raises(ValueError,match="retry_monitor_sha256"):
        sac._restore_training_state(manifest,dict(prev,retry_monitor_sha256=visual_lift.fingerprint()),
                                    "actor",learner,None,None,"cpu",allow_schedule_change=True)
