"""Check policy/data identities, reject overlapping layout seeds and record rollout conditions."""
from hashlib import sha256
import json

import numpy as np

from embodied_project.artifacts import digest
from embodied_project.training.rollout import EpisodeSampler
import embodied_project.policy.contact.policy as policy


def check_excluded(root, task, meta, bc_protocol, domains, seeds):
    from embodied_project.perception.wrist.sensor import MetricSensor
    receipt = json.loads(bc_protocol.read_bytes())
    if (receipt["action_contract"] != meta["format"] or any(receipt[k] != meta[k] for k in
            ("task", "vision_sha256", "planner_sha256", "camera_stride"))):
        raise ValueError("BC layout receipt does not describe this frozen actor")
    if digest(root/f"configs/policies/{task}.json") != meta["planner_sha256"]:
        raise ValueError("The current coarse planner differs from the frozen BC")
    fitted = set(receipt["training_seeds"]) | set(receipt["validation_seeds"])
    sensor = MetricSensor(root, policy.detector_path(root, meta), device="cpu")
    if sensor.task != task:
        raise ValueError("Evaluation sensor task mismatch")
    for split in ("training", "validation"):
        fitted.update(sensor.split_seeds[split])
    if fitted.intersection(seeds) or any(lo <= s < lo+size for s in seeds for lo,size in domains):
        raise ValueError("Evaluation overlaps BC/vision fitting, validation or the online training domain")


class AuditSampler(EpisodeSampler):
    """Audit physical conditions after reset without passing state labels to either network."""
    record_transport_contacts = True

    def collect_audit(self, job, candidate, recording, **kwargs):
        self.recording = recording if recording and recording.weights_sha256 == candidate["weights_sha256"] else None
        self.finish_trace = None
        try:
            transitions, row = self.collect(job, **kwargs)
            if self.finish_trace and not row["partial"]:
                row["trajectory"] = self.finish_trace(row["steps"])
            return transitions, row
        finally:
            self.recording = self.finish_trace = None

    def reset(self, seed):
        case, physics, state, metrics = super().reset(seed)
        bodies = []
        for body, *_ in self.physics:
            surface = body.collision_shapes[0].physical_material
            bodies.append([float(body.mass), float(surface.static_friction), float(surface.dynamic_friction)])
        inputs = dict(seed=case.layout_seed, actuator_seed=case.actuator_seed, scene=case.scene, mounts=case.mounts,
                      optics=case.optics, bodies=bodies)
        signed = json.dumps(inputs, sort_keys=True, default=lambda x:np.asarray(x).tolist()).encode()
        self.condition = dict(sha256=sha256(signed).hexdigest(), actuator_seed=case.actuator_seed,
            cubes=[c.get_pose().to_transformation_matrix().tolist() for c in physics.cubes],
            joints=state["joint_position"].tolist())
        if getattr(self, "recording", None):
            self.finish_trace = self.recording.begin(self.task, case, physics, state)
        return case, physics, state, metrics


def episode_counts(rows, task):
    success = sum(row["success"] for row in rows)
    arms = {}
    for arm in (("right","left") if task=="sort" else ("right",)):
        if task == "lift":
            close = [r["close_to_lift"]["fingers_now"] for r in rows if r["close_to_lift"]]
            held = sum(bool(r["lift_handoff"] and r["lift_handoff"]["two_finger_held"]) for r in rows)
            arms[arm] = dict(reached_close=len(close), two_fingers_at_close=close.count(2), verified_lift=held)
        else:
            events = [r["stage_events"].get(arm,{}) for r in rows]
            close = [e["close"]["fingers"] for e in events if "close" in e]
            lowers = [e["lower"]["offset_m"] for e in events if "lower" in e]
            arms[arm] = dict(reached_close=len(close), two_fingers_at_close=close.count(2),
                verified_lift=sum(e.get("lift",{}).get("two_finger_held",False) for e in events),
                reached_lower=len(lowers), median_lower_xy_error_mm=float(1000*np.median(lowers)) if lowers else None,
                reached_release=sum("release" in e for e in events))
        first_held = 0
        transport = []
        for row in rows:
            earlier = [a for a in row.get("superseded_grasps", []) if a["arm"] == arm]
            attempts = [a.get("stage_events", {}) for a in earlier] + [row.get("stage_events", {}).get(arm, {})]
            first_lift = ((earlier[0] if earlier else row).get("lift_handoff") if task == "lift"
                          else attempts[0].get("lift"))
            first_held += bool(first_lift and first_lift["two_finger_held"])
            transport.extend(a["transport_entry"]["fingers"] for a in attempts if "transport_entry" in a)
        arms[arm].update(first_verified_lifts=first_held,
                         verified_lift_rate_per_layout=arms[arm]["verified_lift"]/len(rows) if rows else None,
                         first_verified_lift_rate_per_layout=first_held/len(rows) if rows else None)
        if task != "lift":
            arms[arm].update(transport_entries=len(transport), empty_transport_entries=transport.count(0),
                             empty_transport_rate=transport.count(0)/len(transport) if transport else None)
    result = dict(layouts=len(rows), successes=success, rate=success/len(rows) if rows else None,
        rejected=sum(r["planner_rejection"] is not None for r in rows), no_neural_action=sum(not r["decisions"] for r in rows),
        final_supported=sum(r["supported"] for r in rows) if task=="stack" else None,
        final_stable_and_released=sum(bool(r["final_stable"]) and not r["final_robot_contact"] for r in rows)
            if task!="lift" else None,
        red_in_target=sum(r["final_red_in_target"] for r in rows) if task=="sort" else None,
        green_in_target=sum(r["final_green_in_target"] for r in rows) if task=="sort" else None, arms=arms)
    if task == "sort":
        for color in ("red", "green"):
            result[color+"_in_target_rate_per_layout"] = result[color+"_in_target"]/len(rows) if rows else None
    return result
