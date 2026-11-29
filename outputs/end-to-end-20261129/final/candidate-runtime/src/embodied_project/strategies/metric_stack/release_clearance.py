"""Open a loaded Stack jaw from its measured angle, then withdraw vertically after measured clearance."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.hybrid.sim_teacher import translated_command
from embodied_project.strategies.metric_contact import feedback
from embodied_project.strategies.metric_contact.gripper_geometry import PAD_POINTS
from embodied_project.strategies.neural_contact.sac import actor_hash
from embodied_project.strategies.tabletop.geometry import kinematics
from embodied_project.workspace import PROJECT_ROOT
from . import policy


FEATURE="clear_release_v1"
OPEN_TICKS=4
CLEAR_RAD=.18
CLEAR_FRAMES=2
RISE_STEP_M=.002
RISE_M=.020
FIXED=np.array(PAD_POINTS["gripper_link"][:3])
CONTRACT=dict(feature=FEATURE,opening_ramp_ticks=OPEN_TICKS,measured_clearance_rad=CLEAR_RAD,
              consecutive_clear= CLEAR_FRAMES,retreat_step_m=RISE_STEP_M,retreat_m=RISE_M,
              duration=policy.OPEN_TICKS,retreat_axis="world +Z",observations=["right joint encoders"])


class ClearanceRelease:
    def command(self,active,measured):
        tick=active.release_step
        q=np.asarray(measured,dtype=float)
        low,high=kinematics("right").limits
        if tick==1:
            self.entry=q.copy()
            self.loaded=active.open_start[policy.RIGHT].copy()
            self.goal_jaw=min(high[5],max(float(active.endpoint[5]),q[5]+CLEAR_RAD+.04))
            self.clear_count=0
            self.retreat=None
            self.rise_ticks=0
            self.report=dict(entry_jaw_rad=float(q[5]),loaded_drive_jaw_rad=float(self.loaded[5]),goal_jaw_rad=float(self.goal_jaw),
                             first_measured_clear_tick=None,withdrawal_start_tick=None,commanded_rise_m=0.)
            active.diagnostics["release_clearance"]=self.report
        # From the first command the jaw target moves outward from the actual, loaded gap.
        jaw=max(q[5],self.entry[5]+min(1.,tick/OPEN_TICKS)*(self.goal_jaw-self.entry[5]))
        opening=q[5]-self.entry[5]
        load_released=float(np.clip(opening/CLEAR_RAD,0.,1.))
        if self.retreat is None:
            # Remove the closing posture's servo deflection as measured jaw opening unloads the wrist.
            command=(1.-load_released)*self.loaded+load_released*self.entry
            self.clear_count=self.clear_count+1 if opening>=CLEAR_RAD else 0
            if self.clear_count and self.report["first_measured_clear_tick"] is None:
                self.report["first_measured_clear_tick"]=tick
            if self.clear_count>=CLEAR_FRAMES:
                self.retreat=command.copy()
                self.rise_origin=policy.point(self.retreat,FIXED)
                self.report["withdrawal_start_tick"]=tick
        if self.retreat is not None:
            self.rise_ticks+=1
            target=self.rise_origin+np.array([0.,0.,min(RISE_M,RISE_STEP_M*self.rise_ticks)])
            step=target-policy.point(self.retreat,FIXED)
            step*=min(1.,RISE_STEP_M/max(1e-12,np.linalg.norm(step)))
            self.retreat=translated_command("right",self.retreat,FIXED,step)
            command=self.retreat.copy()
            delta=policy.point(command,FIXED)-self.rise_origin
            self.report.update(commanded_rise_m=float(delta[2]),commanded_retreat_xy_m=delta[:2].tolist())
        command[5]=jaw
        if active.verify_placement:
            # The old visual slip detector still observes inside release. Its proposed lateral action is diagnostic.
            verifier=active.release_verification.report
            if verifier.get("triggered"):
                self.report["legacy_visual_slip_detected"]=True
                verifier["triggered"]=False
        return np.clip(command,low,high)


def _write_receipt(path, data):
    path.write_bytes((json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def _repack_actor(source, destination, controls, protocol_sha):
    original, _ = policy.load_actor(source, task="stack")
    payload = torch.load(source, map_location="cpu", weights_only=True)
    payload.pop("retry_monitor_sha256", None)
    payload.update(controls, parent_sha256=digest(source), supervision_protocol_sha256=protocol_sha)
    with destination.open("xb") as stream:
        torch.save(payload, stream)
    frozen, meta = policy.load_actor(destination, task="stack")
    weights = actor_hash(original)
    if actor_hash(frozen) != weights or not feedback.same_recorded_controls(meta, controls):
        raise RuntimeError(f"Packaged {source.name} weights or controls differ")
    return weights


def package(root, bc, out):
    root = Path(root).resolve()
    bc, out = (root / bc).resolve(), (root / out).resolve()
    zero = bc.parent / "zero.pt"
    parent, parent_fit = bc.parent / "protocol.json", bc.parent / "fit.json"
    receipt = json.loads(parent.read_bytes())
    fit = json.loads(parent_fit.read_bytes())
    bc_sha, zero_sha = digest(bc), digest(zero)
    _, meta = policy.load_actor(bc, task="stack")
    _, zero_meta = policy.load_actor(zero, task="stack")
    if (meta["stage"] != "metric_stack_physical_bc" or meta.get("feedback", {}).get(FEATURE)
            or zero_meta["stage"] != "metric_stack_zero"):
        raise ValueError("Choose an original supervised Stack BC and its zero actor")
    if fit.get("actor_sha256") != bc_sha or fit.get("zero_sha256") != zero_sha:
        raise ValueError("Source BC or zero actor differs from its fit receipt")
    protocol_sha = digest(parent)
    if meta.get("supervision_protocol_sha256", protocol_sha) != protocol_sha:
        raise ValueError("Source BC differs from its supervision protocol")
    if not feedback.same_recorded_controls(meta, receipt):
        raise ValueError("Source policy and protocol have different stage feedback")
    if set(receipt["training_seeds"]) & set(receipt["validation_seeds"]):
        raise ValueError("Source training and validation layouts overlap")
    dependencies = {}
    for name in ("prefix", "vision", "alignment"):
        policy.source_path(root, meta, name)
        signature = meta.get(name + "_sha256")
        if signature != receipt.get(name + "_sha256") or signature != zero_meta.get(name + "_sha256"):
            raise ValueError(f"BC, zero and source protocol disagree on {name}")
        dependencies[name] = signature
    controls = feedback.control_fields("stack", meta, {**meta.get("feedback", {}), FEATURE:True}, precision=True)
    provenance = dict(source_bc_sha256=bc_sha, source_zero_sha256=zero_sha,
                      source_bc_protocol_sha256=protocol_sha, source_fit_sha256=digest(parent_fit),
                      release_controller_sha256=digest(Path(__file__)), release_contract=CONTRACT)
    if out.exists():
        if all((out / name).is_file() for name in ("bc.pt", "zero.pt", "protocol.json", "fit.json")):
            saved = json.loads((out / "fit.json").read_bytes())
            expected = dict(**provenance, **controls, actor_sha256=digest(out / "bc.pt"),
                            zero_sha256=digest(out / "zero.pt"), protocol_sha256=digest(out / "protocol.json"))
            if all(saved.get(k) == v for k, v in expected.items()):
                return saved
        raise FileExistsError(f"Incompatible or incomplete release package at {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        staged = Path(temp) / "release"
        staged.mkdir()
        source_feedback = meta.get("feedback", {})
        receipt.update(controls, **provenance, method="frozen_stack_actor_with_clear_release_v1",
                       source_feedback=source_feedback, source_zero_feedback=zero_meta.get("feedback", {}))
        _write_receipt(staged / "protocol.json", receipt)
        signature = digest(staged / "protocol.json")
        bc_weights = _repack_actor(bc, staged / "bc.pt", controls, signature)
        zero_weights = _repack_actor(zero, staged / "zero.pt", controls, signature)
        info = dict(**provenance, **controls, actor_sha256=digest(staged / "bc.pt"),
                    zero_sha256=digest(staged / "zero.pt"), actor_weights_sha256=bc_weights,
                    original_actor_weights_sha256=bc_weights, zero_weights_sha256=zero_weights,
                    source_feedback=source_feedback, source_zero_feedback=zero_meta.get("feedback", {}),
                    dependencies=dependencies, protocol_sha256=signature,
                    training_seeds=receipt["training_seeds"], validation_seeds=receipt["validation_seeds"])
        _write_receipt(staged / "fit.json", info)
        staged.rename(out)
    return info


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=PROJECT_ROOT)
    p.add_argument("--bc",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args(argv)
    info = package(a.root, a.bc, a.output)
    print(json.dumps({k:info[k] for k in ("actor_sha256", "zero_sha256", "protocol_sha256", "feedback")}), flush=True)


if __name__=="__main__":
    main()
