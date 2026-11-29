import json
from types import SimpleNamespace

import numpy as np
import pytest

from embodied_project.strategies.metric_contact import feedback
from embodied_project.strategies.metric_stack import policy
from embodied_project.strategies.metric_stack.release_clearance import ClearanceRelease,FEATURE,FIXED,package
from embodied_project.policy.artifacts import digest
from embodied_project.strategies.neural_contact.sac import actor_hash


def fixture():
    q=np.array([.49,-.67,.73,1.50,.35,.26])
    loaded=q.copy()
    loaded[3]+=.10
    loaded[5]=.16
    active=SimpleNamespace(release_step=1,open_start=np.stack([loaded,loaded]),endpoint=np.r_[q[:5],.65],
                           verify_placement=False,diagnostics={})
    return q,active


def test_stalled_jaw_never_authorizes_retreat_and_first_command_unloads_clamp():
    q,active=fixture()
    c=ClearanceRelease()
    for tick in range(1,31):
        active.release_step=tick
        cmd=c.command(active,q)
        assert cmd[5]>q[5]
        np.testing.assert_array_equal(cmd[:5],active.open_start[policy.RIGHT,:5])
    assert c.report["withdrawal_start_tick"] is None
    assert c.report["commanded_rise_m"]==0


def test_sustained_encoder_clearance_precedes_vertical_bounded_retreat():
    q,active=fixture()
    c=ClearanceRelease()
    origin=policy.point(q,FIXED)
    for tick in range(1,31):
        active.release_step=tick
        measured=q.copy()
        # One early opening observation alone cannot start the retreat.
        measured[5]+=.21 if tick==2 or tick>=4 else 0
        command=c.command(active,measured)
        assert command[5]>=measured[5]-1e-12
        if tick<=4:
            assert c.report["withdrawal_start_tick"] is None
    assert c.report["withdrawal_start_tick"]==5
    delta=policy.point(command,FIXED)-origin
    assert np.linalg.norm(delta[:2])<.0003 and .0197<delta[2]<.0203


def test_control_is_only_legal_on_stack_precision_and_round_trips(tmp_path):
    actor=policy.LocalActor()
    args=dict(stage="outcome_rloo",prefix="prefix.pt",prefix_sha256="a"*64,vision="camera.pt",vision_sha256="b"*64)
    with pytest.raises(ValueError,match="Unsupported"):
        feedback.settings("stack",{FEATURE:True},precision=False)
    with pytest.raises(ValueError,match="Unsupported"):
        feedback.settings("sort",{FEATURE:True})
    active=feedback.control_fields("stack",{"feedback":{FEATURE:True}},None,precision=True)
    path=policy.save_actor(tmp_path/"actor-final.pt",actor,**args,**active)
    _,meta=policy.load_actor(path,task="stack")
    assert feedback.same_recorded_controls(meta,active)
    plain=SimpleNamespace(planner=SimpleNamespace())
    feedback.apply(plain,"stack",tmp_path,active["feedback"],precision=True)
    assert isinstance(plain.clear_release,ClearanceRelease)


def test_pair_package_preserves_separate_bc_and_zero_weights_splits_and_unifies_controls(tmp_path):
    source = tmp_path / "parent"
    source.mkdir()
    deps = {}
    for key in ("prefix", "vision"):
        path = tmp_path / f"{key}.pt"
        path.write_bytes(key.encode())
        deps.update({key:path.name, key+"_sha256":digest(path)})
    original_feedback = {"verify_release":True}
    actors = [policy.LocalActor(),policy.LocalActor()]
    bc = policy.save_actor(source/"bc.pt", actors[0], stage="metric_stack_physical_bc", feedback=original_feedback, **deps)
    zero = policy.save_actor(source/"zero.pt", actors[1], stage="metric_stack_zero", feedback={}, **deps)
    registration = dict(**deps, feedback=original_feedback, training_seeds=[2,5], validation_seeds=[8])
    (source/"protocol.json").write_text(json.dumps(registration))
    (source/"fit.json").write_text(json.dumps(dict(actor_sha256=digest(bc),zero_sha256=digest(zero))))
    result = package(tmp_path, "parent/bc.pt", "candidate")
    out = tmp_path / "candidate"
    assert result == package(tmp_path, "parent/bc.pt", "candidate")
    receipt = json.loads((out/"protocol.json").read_bytes())
    assert receipt["training_seeds"] == [2,5] and receipt["validation_seeds"] == [8]
    for source_actor, name, key in zip(actors, ("bc","zero"), ("actor_sha256","zero_sha256"), strict=True):
        candidate, meta = policy.load_actor(out/f"{name}.pt", task="stack")
        assert actor_hash(candidate) == actor_hash(source_actor)
        assert digest(out/f"{name}.pt") == result[key]
        assert meta["feedback"] == {"verify_release":True,FEATURE:True}
        assert meta["supervision_protocol_sha256"] == result["protocol_sha256"] == digest(out/"protocol.json")
    with (source/"zero.pt").open("ab") as changed:
        changed.write(b"corrupted after source fit")
    with pytest.raises(ValueError, match="fit receipt"):
        package(tmp_path, "parent/bc.pt", "tampered")
    assert not (tmp_path/"tampered").exists()
