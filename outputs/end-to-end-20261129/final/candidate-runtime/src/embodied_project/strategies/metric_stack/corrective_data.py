"""Audited interventions and preserved student trajectories for Stack imitation."""

from dataclasses import dataclass, field
import json

import numpy as np

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.metric_contact.feedback import same_recorded_controls
from . import policy, teacher_handoff_probe as probe


@dataclass
class Examples:
    # Each block belongs to one layout. A soft block can be replay from the original BC.
    hard: list = field(default_factory=list)
    soft: list = field(default_factory=list)


def split(seed):
    """Preserve one in four whole layouts for diagnostics, stable under collection extension."""
    return "validation" if (seed // 3) % 4 == 0 else "training"


def read_probe(directory, signature, meta, parent_protocol):
    receipt = directory / "protocol.json"
    data = json.loads(receipt.read_bytes())
    if (data.get("format") != "stack_training_teacher_handoff_v1" or data.get("purpose") != "training"
            or not data.get("record_windows") or data.get("bc_sha256") != signature
            or data.get("source_sha256") != {k: meta.get(k + "_sha256") for k in ("prefix", "vision", "alignment")}
            or not same_recorded_controls(meta, data)):
        raise ValueError(f"Probe was not recorded with this BC, its frozen sources and controls: {directory}")
    native = data.get("observation_only", False)
    noise = data.get("noise_rad", .003)
    if (type(native) is not bool or (native and any(data.get(k) != v for k,v in probe.native_protocol().items()))
            or (not native and (noise != .003 or "camera_profile" in data))):
        raise ValueError("Unknown or inconsistent teacher probe reset, camera profile or execution noise")
    if native and (data.get("policy_sha256") != digest(policy.__file__)
                   or data.get("teacher_sha256") != digest(probe.teacher.__file__)):
        raise ValueError("Native teacher or placement policy source differs from the recorded probe")
    controller = data.get("release_controller_sha256")
    if meta.get("feedback", {}).get("clear_release_v1"):
        from . import release_clearance
        if (controller != digest(release_clearance.__file__) or controller != parent_protocol.get("release_controller_sha256")
                or parent_protocol.get("release_contract") != release_clearance.CONTRACT):
            raise ValueError("Teacher probe and parent BC have different release controller receipts")
    elif controller is not None:
        raise ValueError("Teacher probe contains a release controller absent from the parent BC")
    recipe = dict(observation_only=native, noise_rad=noise, camera_profile=data.get("camera_profile"),
                  teacher_sha256=data.get("teacher_sha256"), policy_sha256=data.get("policy_sha256"),
                  release_controller_sha256=controller)
    seeds = data["seeds"]
    handoffs = data["handoffs"]
    if (not seeds or data["first"] % 3 != 2 or data["stride"] != 3
            or seeds != [data["first"] + 3 * i for i in range(len(seeds))]
            or not handoffs or len(set(handoffs)) != len(handoffs)
            or any(type(t) is not int or not 0 <= t < policy.MAX_TICKS for t in handoffs)):
        raise ValueError("Probe requires distinct, registered strong layouts and precision handoffs")
    return seeds, sorted(handoffs, reverse=True), digest(receipt), recipe


def _read_branch(directory, label, row, seed, signature, condition, takeover, native):
    expected = f"windows/{label}/scene-{seed:010d}.npz"
    path = directory / expected
    if (row["window_file"] != expected or row["condition_sha256"] != condition
            or row["window_sha256"] != digest(path)):
        raise ValueError(f"Physical condition or window fingerprint differs for {seed}/{label}")
    with np.load(path, allow_pickle=False) as src:
        if (src["seed"].item() != seed or src["branch"].item() != label
                or src["bc_sha256"].item() != signature or src["condition_sha256"].item() != condition
                or src["success"].item() != row["success"]):
            raise ValueError(f"Window receipt does not match its physical episode for {seed}/{label}")
        x, bc, teacher, command, ticks, controlled = (
            src[k] for k in ("windows", "bc_actions", "expert_actions", "executed_actions", "tick", "teacher_control"))
        if not native and ("camera_profile" in src or "decision_phase" in src):
            raise ValueError(f"Native camera-only windows were supplied under the full-randomization recipe for {seed}/{label}")
        if native:
            phases = src.get("decision_phase")
            if ("action_contract" not in src or src["action_contract"].item() != policy.FORMAT
                    or "camera_profile" not in src or src["camera_profile"].item() != probe.CAMERA_PROFILE
                    or phases is None or phases.shape != (len(x),) or not np.all(phases == "align")):
                raise ValueError(f"Invalid native camera profile or learned decision phase for {seed}/{label}")
    n = row["decisions"]
    if (x.shape != (n, policy.HISTORY, policy.FRAME_SIZE)
            or any(a.shape != (n, 4) for a in (bc, teacher, command))
            or not all(np.isfinite(a).all() for a in (x, bc, teacher, command))
            or not np.array_equal(ticks, np.arange(n))
            or not np.array_equal(controlled, ticks >= (takeover if takeover is not None else n))
            or int(controlled.sum()) != row["takeover_decisions"]
            or (takeover is not None and bool(row["handoff"]) != bool(controlled.any()))
            or not np.all(np.abs(teacher[:, 3]) == 1)
            or not np.all(np.abs(bc[:, 3]) <= 1.000001)
            or any(np.any(np.linalg.norm(a[:, :3], axis=1) > 1.00001) for a in (teacher, bc))
            or not np.allclose(command, np.where(controlled[:, None], teacher, bc), atol=2e-6, rtol=0)):
        raise ValueError(f"Invalid executed decisions or hard teacher labels for {seed}/{label}")
    return x, bc, teacher


def add_scene(directory, seed, handoffs, signature, examples, *, observation_only=False):
    """Use one matched successful intervention suffix per failed layout, latest first."""
    scene_path = directory / "scenes" / f"{seed}.json"
    scene = json.loads(scene_path.read_bytes())
    if scene["seed"] != seed or scene["strength"] != 1.:
        raise ValueError(f"Wrong physical layout in {scene_path}")
    branches, condition = scene["branches"], scene["initial"]["sha256"]
    if ("camera_profile" in scene["initial"]) != observation_only:
        raise ValueError(f"Scene camera profile disagrees with the probe protocol on {seed}")
    if observation_only:
        if any(scene["initial"].get(k) != v for k, v in probe.native_evidence(seed).items()):
            raise ValueError(f"Native camera case differs from its registered training seed {seed}")
        for name, branch in branches.items():
            audit = branch["audit"]
            if audit["matched"] and (not audit.get("condition_matched") or not audit.get("common_noise_matched")
                    or audit.get("common_noise_steps") != 0 or not branch.get("entry_audit", {}).get("matched")):
                raise ValueError(f"Missing or inconsistent native physical prefix audit on {seed}/{name}")
    baseline = branches["bc"]
    if not baseline["audit"]["matched"]:
        raise ValueError(f"Baseline failed its own condition audit on layout {seed}")
    bx, ba, _ = _read_branch(directory, "bc", baseline, seed, signature, condition, None, observation_only)
    selected = None
    unmatched = []
    results = {}
    for handoff in handoffs:
        name = f"teacher_{handoff}"
        row = branches[name]
        if not row["audit"]["matched"]:
            unmatched.append(name)
            continue
        x, _, teacher = _read_branch(directory, name, row, seed, signature, condition, handoff, observation_only)
        results[name] = row["success"]
        if not row["takeover_decisions"] and row["success"] != baseline["success"]:
            raise ValueError(f"Outcome changed without an executed intervention on {seed}/{name}")
        if baseline["success"] or not row["success"] or not row["takeover_decisions"] or selected is not None:
            continue
        # The first labeled state came from the learner. Remaining labels were actually
        # executed by this same successful teacher. Preserve all earlier learner decisions.
        if len(bx) <= handoff or not np.allclose(bx[:handoff + 1], x[:handoff + 1], rtol=0, atol=1e-4):
            raise ValueError(f"Successful intervention did not start on the student's RGB/q history for {seed}/{name}")
        selected = name
        examples.hard.append((seed, x[handoff:], teacher[handoff:]))
    if baseline["success"] and len(bx):
        examples.soft.append((seed, bx, ba))
    return dict(seed=seed, split=split(seed), scene_sha256=digest(scene_path), matched_outcomes=results,
                bc_success=baseline["success"], preserved_ticks=len(bx) if baseline["success"] else 0,
                selected=selected, corrective_ticks=len(examples.hard[-1][1]) if selected else 0,
                unmatched=unmatched)
