"""Compare frozen metric contact policies on paired layouts and select on development results."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from functools import partial
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from embodied_project.evaluation.publication import run_course_report
from embodied_project.policy.artifacts import digest
from embodied_project.strategies.neural_contact.evaluate import compare as compare_course
from embodied_project.strategies.neural_contact.sac import actor_hash
from embodied_project.strategies.neural_contact.sampler import EpisodeSampler
from embodied_project.workspace import PROJECT_ROOT, write_json
from . import DEFAULT_GAMMA, policy
from . import feedback as stage_control
from .audit_report import AuditRecording, strong_report
from .frozen_actor import freeze_actor, shared_retry_pin, verify_publication


STRENGTHS = (0., .55, 1.)
TRAINED_STAGES = ("sac", "outcome_rloo")
COURSE_CASES = [
    {"name": "baseline", "robot": {"action_noise_std_rad": .003}},
    {"name": "combined_random", "randomization": {"cube_yaw_deg": [-45,45], "front_translation_mm": [-7,7],
        "front_rotation_deg": [-1.5,1.5], "radial_k1": [-.08,.08], "exposure_ev": [-.35,.35]},
     "robot": {"action_noise_std_rad": .003}},
]


def _record(label, path, task, reference, *, stage=None, updates=None, source_bc_sha256=None, environment_steps=None,
            parent_actor_sha256=None):
    path = path.resolve()
    actor, meta = policy.load_actor(path, task=task, device="cpu")
    if any(meta[k] != reference[k] for k in ("schema", "vision_sha256", "planner_sha256", "camera_stride")):
        raise ValueError(f"Unmatched planner, metric vision or neural observation {path}")
    if stage is not None and meta["stage"] != stage:
        raise ValueError(f"Unexpected training stage for {path}")
    expected_parent = parent_actor_sha256 or source_bc_sha256
    if expected_parent is not None and meta.get("parent_sha256") != expected_parent:
        raise ValueError(f"Checkpoint has a different source BC or training parent at {path}")
    if label == "nominal" and any(torch.count_nonzero(p).item() for p in actor.mean.parameters()):
        raise ValueError("Nominal control must issue exactly zero deterministic residual")
    record = dict(label=label, path=str(path), sha256=digest(path), weights_sha256=actor_hash(actor),
                  stage=meta["stage"], optimizer_updates=updates, artifact_feedback=stage_control.settings(task,meta.get("feedback")),
                  retry_monitor_sha256=stage_control.recorded_retry_fingerprint(meta))
    if source_bc_sha256 is not None:
        record.update(source_bc_sha256=source_bc_sha256, environment_steps=environment_steps)
        if parent_actor_sha256 is not None:
            record["parent_actor_sha256"] = parent_actor_sha256
    return record


def _snapshots(folder):
    summary = folder / "summary.json"
    if summary.exists():
        return json.loads(summary.read_bytes())["checkpoints"]
    # A live development check only sees snapshots the learner has finished publishing.
    records = {}
    log = folder / "metrics.jsonl"
    if log.is_file():
        for line in log.read_bytes().splitlines(keepends=True):
            if line.endswith(b"\n"):
                row = json.loads(line)
                if "checkpoint_artifact" in row:
                    records[row["checkpoint"]] = row["checkpoint_artifact"]
    return records


def run_contract(config):
    stage = config.get("algorithm", "sac")
    if stage not in TRAINED_STAGES:
        raise ValueError(f"Unknown contact training algorithm {stage!r}")
    return (stage, config) if stage == "outcome_rloo" else (stage, config["resume_contract"])


def candidates(bc, nominal, runs, task, meta, names=(), short_hashes=()):
    initial = _record("bc", bc, task, meta, stage="metric_physical_bc")
    records = [initial, _record("nominal", nominal, task, meta, stage="metric_nominal")]
    domains = []
    unseen_names, unseen_hashes = set(names), set(short_hashes)
    for index, folder in enumerate(runs, 1):
        config = json.loads((folder / "config.json").read_bytes())
        stage, contract = run_contract(config)
        if config["task"] != task or contract.get("source_bc_sha256") != initial["sha256"]:
            raise ValueError(f"Incorrect BC lineage in {folder}")
        outcome = stage == "outcome_rloo"
        if outcome and (contract.get("action_contract") != meta["format"] or
                any(contract.get(k) != meta[k] for k in ("vision_sha256", "planner_sha256", "camera_stride"))):
            raise ValueError(f"Outcome training used a different contact action, vision, or planner in {folder}")
        own_domain = (config["seed_start"], config["seed_span"])
        inherited = [tuple(d) for d in config.get("training_seed_domains", [])] if outcome else []
        domains.extend(d for d in (own_domain, *inherited) if d not in domains)
        previous = config.get("continuation") if outcome else None
        parent = previous["final_actor_sha256"] if previous else None
        if outcome and config.get("initial_actor_sha256", initial["sha256"]) != (parent or initial["sha256"]):
            raise ValueError(f"Outcome training parent receipt differs in {folder}")
        shots = _snapshots(folder)
        ordered = sorted(shots.items(),key=lambda pair:pair[1]["lifetime"]["environment_steps"] if outcome else pair[1]["elapsed"])
        for name, row in ordered:
            path = folder / row["file"]
            label = f"outcome_rloo-{index}-{name}" if outcome else f"run-{index}-{name}"
            matches = set(names).intersection((name, row["file"], label, f"{index}:{name}", str(path)))
            if (names or short_hashes) and not matches and row["artifact_sha256"] not in short_hashes:
                continue
            unseen_names -= matches
            unseen_hashes.discard(row["artifact_sha256"])
            total_updates = row["lifetime"]["optimizer_updates"]
            if outcome and (total_updates <= 0 or row.get("optimizer_updates", total_updates) <= 0):
                continue
            frozen = _record(label, path, task, meta, stage=stage, updates=total_updates,
                             source_bc_sha256=initial["sha256"] if outcome else None,
                             parent_actor_sha256=parent,
                             environment_steps=row["lifetime"].get("environment_steps"))
            if frozen["sha256"] != row["artifact_sha256"] or frozen["weights_sha256"] != row["weights_sha256"]:
                raise ValueError(f"Published checkpoint fingerprints disagree for {path}")
            if outcome:
                if (frozen["artifact_feedback"] != stage_control.settings(task, contract.get("feedback")) or
                        frozen["retry_monitor_sha256"] != stage_control.recorded_retry_fingerprint(contract)):
                    raise ValueError(f"Outcome checkpoint stage controls differ from the training receipt in {folder}")
                if frozen["weights_sha256"] in (initial["weights_sha256"], contract.get("initial_weights_sha256")):
                    continue
            records.append(frozen)
    if unseen_names or unseen_hashes:
        raise ValueError(f"Requested checkpoints absent from the published training runs: {sorted(unseen_names | unseen_hashes)}")
    return records, domains


def distinct(records):
    unique = {}
    for row in records:
        unique.setdefault(row["weights_sha256"], row)
    return list(unique.values())


def layout_seeds(first, count, *, strong_only=False):
    if strong_only:
        first += (2-first)%3
        return list(range(first, first+3*count, 3))
    return list(range(first, first+count))


def recorded_dev_strong_only(protocol):
    enabled = protocol.get("dev_strong_only", False)
    seeds = protocol["development"]
    if enabled and seeds and seeds != layout_seeds(seeds[0], len(seeds), strong_only=True):
        raise ValueError("Strong-only development receipt has inconsistent layout seeds")
    return enabled


def split_seeds(dev_first, dev_count, test_first, test_count, course_first, course_count, *, dev_strong_only=False):
    if min(dev_first, test_first, course_first, course_count, dev_count) < 0 or test_count < 1:
        raise ValueError("Expected nonnegative layout starts and positive development and strong counts")
    dev = layout_seeds(dev_first, dev_count, strong_only=dev_strong_only)
    strong = layout_seeds(test_first, test_count, strong_only=True)
    course = list(range(course_first, course_first+course_count))
    if len(set(dev+strong+course)) != len(dev)+len(strong)+len(course):
        raise ValueError("Development, independent full-strength and course layout seeds must be disjoint")
    return dev, strong, course


def check_excluded(root, task, meta, bc_protocol, domains, seeds):
    from .vision import MetricSensor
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


class FrozenPair:
    def __init__(self, root, meta, records, device, stop_file=None, recording=None):
        torch.set_num_threads(1)
        self.records = records
        self.recording = recording
        self.weights = []
        for item in records:
            if digest(item["path"]) != item["sha256"]:
                raise ValueError(f"Frozen input changed: {item['path']}")
            actor, _ = policy.load_actor(item["path"], task=meta["task"], device="cpu")
            self.weights.append({k:v.detach().cpu().numpy() for k,v in actor.state_dict().items()})
        self.new_sampler = partial(AuditSampler, root, meta, device, DEFAULT_GAMMA[meta["task"]], .003, .5, stop_file)

    def run(self, seed):
        episodes = []
        for version, (item, weights) in enumerate(zip(self.records, self.weights, strict=True)):
            sampler = self.new_sampler()
            with closing(sampler.env):
                transitions, row = sampler.collect_audit((version, weights, seed, seed, float("inf"), False),
                                                         item, self.recording)
                condition = sampler.condition
            if row["partial"] or row["stochastic"] or row["censored"] or len(transitions) != row["decisions"]:
                raise ValueError(f"Incomplete or stochastic evaluation on {seed}")
            if transitions and transitions[-1][4] != 0:
                raise ValueError(f"Final action on course layout {seed} incorrectly bootstraps")
            if episodes:
                previous = episodes[0]["condition"]
                if previous["sha256"] != condition["sha256"]:
                    raise ValueError(f"Unmatched physical randomization on {seed}")
                for field in ("cubes", "joints"):
                    np.testing.assert_allclose(previous[field], condition[field], atol=1e-6, rtol=0)
            episodes.append(dict(row, condition=condition, stage=item["stage"], weights_sha256=item["weights_sha256"],
                                 checkpoint=item["label"], strength=STRENGTHS[seed%3]))
        return episodes

def _initialize(*args):
    global _pair
    _pair = FrozenPair(*args)


def _collect(seed):
    return _pair.run(seed)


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


def physical_split(root, output, meta, records, seeds, device, workers, *, report=None, stop_file=None, recording=None):
    unique = distinct(records)
    options = (root, meta, unique, device, stop_file, recording)
    groups = {item["weights_sha256"]: [] for item in unique}
    log = output.with_suffix(".jsonl")
    with log.open("x", encoding="utf-8") as stream:
        def consume(pairs):
            for results in pairs:
                for row in results:
                    print(json.dumps(row, allow_nan=False), file=stream)
                    groups[row["weights_sha256"]].append(row)
                    if report is not None:
                        report(row)
                stream.flush()
        if workers == 1:
            runner = FrozenPair(*options)
            consume(map(runner.run, seeds))
        else:
            with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_initialize, initargs=options) as pool:
                consume(pool.map(_collect, seeds))
    reference = {r["seed"]: r["success"] for r in groups[records[0]["weights_sha256"]]}
    stats = {}
    for item in records:
        rows = groups[item["weights_sha256"]]
        if [r["seed"] for r in rows] != seeds:
            raise ValueError("Incomplete ordered layout pairs")
        levels = {str(s):episode_counts([r for r in rows if r["strength"]==s], meta["task"]) for s in STRENGTHS}
        levels_observed = [c["rate"] for c in levels.values() if c["layouts"]]
        gained = [r["seed"] for r in rows if r["success"] and not reference[r["seed"]]]
        lost = [r["seed"] for r in rows if not r["success"] and reference[r["seed"]]]
        stats[item["label"]] = dict(overall=episode_counts(rows, meta["task"]), by_strength=levels,
            mean_strength_success=float(np.mean(levels_observed)), gained_over_bc=gained, lost_from_bc=lost,
            stage=item["stage"], weights_sha256=item["weights_sha256"])
    write_json(output, dict(seeds=seeds, reference="bc", deterministic=True, fresh_scene_per_candidate=True,
                            episodes_sha256=digest(log), policies=stats,
                            feedback=meta.get("feedback",{}),retry_monitor_sha256=meta.get("retry_monitor_sha256")))
    return stats


def rank(item, scores):
    result = scores[item["label"]]
    full = result["by_strength"]["1.0"]["rate"]
    return (result["mean_strength_success"], full if full is not None else 0.)


def select(records, scores):
    rl = [item for item in records if item["stage"] in TRAINED_STAGES and item["optimizer_updates"]>0]
    # Python max is stable. The frozen BC then nominal precede updates, and earlier updates win exact ties.
    return max(records, key=lambda r: rank(r,scores)), max(rl, key=lambda r: rank(r,scores)) if rl else None


def development_source(source, bc, nominal, meta):
    source = source.resolve()
    if source.is_dir():
        folder = source
    elif source.is_file() and source.name in ("protocol.json", "development.json", "selection.json"):
        folder = source.parent
    else:
        raise FileNotFoundError(f"Expected an existing development run or its evaluation receipt: {source}")
    protocol = json.loads((folder/"protocol.json").read_bytes())
    recorded_dev_strong_only(protocol)
    data = json.loads((folder/"development.json").read_bytes())
    selection = json.loads((folder/"selection.json").read_bytes())
    records = protocol["candidates"]
    if (protocol["task"] != meta["task"] or protocol["bundle_sha256"] != meta["vision_sha256"]
            or protocol.get("feedback", {}) != meta.get("feedback", {})
            or stage_control.recorded_retry_fingerprint(protocol) != meta.get("retry_monitor_sha256")
            or ("feedback" in data and (data["feedback"]!=meta.get("feedback",{}) or
                stage_control.recorded_retry_fingerprint(data)!=meta.get("retry_monitor_sha256")))
            or [r["sha256"] for r in records[:2]] != [digest(bc), digest(nominal)]
            or data["seeds"] != protocol["development"] or data["episodes_sha256"] != digest(folder/"development.jsonl")):
        raise ValueError(f"Development evidence, task or reference control mismatch at {folder}")
    scores = data["policies"]
    for row in records:
        outcome = scores[row["label"]]
        if outcome["weights_sha256"] != row["weights_sha256"] or outcome.get("stage",row["stage"]) != row["stage"]:
            raise ValueError(f"Development scores have a different actor fingerprint at {folder}")
    best, best_rl = select(records, scores)
    if selection["selected"] != best or selection["best_rl"] != best_rl:
        raise ValueError(f"Frozen selection differs from development ranking at {folder}")
    seen = set(protocol["development"]) | set(protocol.get("previously_exposed_layouts", []))
    if not protocol["development_only"]:
        seen.update(protocol["independent_strong"])
        seen.update(protocol["independent_course"])
    return folder, protocol, scores, seen, best, best_rl


def shortlist(records, scores, count):
    by_run = {}
    for item in records:
        if item["stage"] in TRAINED_STAGES and item["optimizer_updates"] > 0:
            run = item["label"].split("-",2)[1]
            by_run.setdefault(run, []).append(item)
    chosen = []
    for group in by_run.values():
        ordered = sorted(group, key=lambda r:rank(r,scores), reverse=True)
        chosen.extend(distinct(ordered)[:count])
    if not chosen:
        raise ValueError("Screening requires a development-tested checkpoint with optimizer updates")
    return chosen


def frozen_copy(folder, name, row, task, meta, selection):
    if row is None:
        return None
    copy = _record(row["label"], folder/name, task, meta, stage=row["stage"], updates=row["optimizer_updates"],
                   source_bc_sha256=row.get("source_bc_sha256"), environment_steps=row.get("environment_steps"),
                   parent_actor_sha256=row.get("parent_actor_sha256"))
    key = "selected" if name=="selected.pt" else "best_rl"
    return verify_publication(copy,row,selection,key,meta["feedback"],meta.get("retry_monitor_sha256"))


def course_comparison(root, output, records, seeds, device, workers, task, *, feedback=None,retry_monitor_sha256=None):
    folders = {}
    for record in distinct(records):
        params = {"artifact": record["path"], "device": device}
        if feedback is not None:
            params["feedback"] = feedback
        if retry_monitor_sha256:
            params["retry_monitor_sha256"] = retry_monitor_sha256
        plan = dict(task=task, controller="metric_contact", parameters=params,
            seeds=seeds, cases=COURSE_CASES, recording="trajectory", actuation_group="metric-contact-final-v1")
        folder = run_course_report({"jobs":[plan]}, archive=output/("course-"+record["label"]),
            title=f"{task.title()} · 课程评测 · {record['label']}", workers=workers, root=root)
        summary = json.loads((folder/"summary.json").read_bytes())
        if summary["errors"] or summary["completed"] != len(seeds)*len(COURSE_CASES):
            raise ValueError(f"Incomplete course results in {folder}")
        folders[record["weights_sha256"]] = folder
    compare_course(output/"final-course.json", {item["label"]:folders[item["weights_sha256"]] for item in records})


def shared_controls(task, reference, runs, prior_sources, requested, pinned=None):
    profiles = []
    for run in runs:
        config = json.loads((run / "config.json").read_bytes())
        profiles.append(run_contract(config)[1])
    for source in prior_sources:
        folder = source if source.is_dir() else source.parent
        profiles.append(json.loads((folder / "protocol.json").read_bytes()))
    choices = [stage_control.settings(task, profile.get("feedback")) for profile in profiles]
    if requested is None and choices and any(item != choices[0] for item in choices[1:]):
        raise ValueError("Candidates use different stage controls. Choose shared evaluation controls with --feedback.")
    active = stage_control.settings(task,requested) if requested is not None else (choices[0] if choices else stage_control.settings(task,reference.get("feedback")))
    return dict(feedback=active,retry_monitor_sha256=shared_retry_pin(active,reference,profiles,pinned,explicit_feedback=requested is not None))


def run(args):
    torch.set_num_threads(1)
    root, bc, output = args.root.resolve(), args.bc.resolve(), args.output.resolve()
    if min(args.workers, args.shortlist_top) < 1 or (not args.final_from and args.dev_count < 1):
        raise ValueError("Expected positive workers, shortlist size and development layout count")
    if args.final_from and (args.run or args.shortlist or args.checkpoint or args.development_only):
        raise ValueError("--final-from evaluates the frozen ranking directly; omit --run, --checkpoint, --shortlist and --development-only")
    _, meta = policy.load_actor(bc, task=args.task, device="cpu")
    prior_sources = [*args.shortlist, *([args.final_from] if args.final_from else [])]
    meta.update(shared_controls(args.task,meta,args.run,prior_sources,getattr(args,"feedback",None),getattr(args,"retry_monitor_sha256",None)))
    nominal = args.nominal.resolve() if args.nominal else bc.parent/"nominal.pt"
    sources, previously_seen, inherited_domains, short = [], set(), set(), []
    screening_seeds = None
    for source in args.shortlist:
        folder, prior, scores, seen, _, _ = development_source(source, bc, nominal, meta)
        if screening_seeds is not None and prior["development"] != screening_seeds:
            raise ValueError("Shortlist sources must share the same screening layouts")
        screening_seeds = prior["development"]
        chosen = shortlist(prior["candidates"], scores, args.shortlist_top)
        short.extend(chosen)
        sources.append(dict(directory=str(folder), development_sha256=digest(folder/"development.json"),
                            candidates=[r["sha256"] for r in chosen]))
        previously_seen.update(seen)
        inherited_domains.update(map(tuple, prior["training_seed_domains"]))
    names = {name for entry in args.checkpoint for name in entry.split(",")}
    runs = [path.resolve() for path in args.run]
    if short and not runs:
        runs = list(dict.fromkeys(Path(r["path"]).parent for r in short))
    records, domains = candidates(bc, nominal, runs, args.task, meta, names, {r["sha256"] for r in short})
    winner = best_rl = None
    if args.final_from:
        folder, prior, frozen_scores, seen, best, rl = development_source(args.final_from, bc, nominal, meta)
        if rl is None:
            raise ValueError("The ranking has no development-tested RL weights with optimizer updates")
        selected_receipt = json.loads((folder/"selection.json").read_bytes())
        winner = frozen_copy(folder, "selected.pt", best, args.task, meta, selected_receipt)
        best_rl = frozen_copy(folder, "best-rl.pt", rl, args.task, meta, selected_receipt)
        previously_seen.update(seen)
        inherited_domains.update(map(tuple, prior["training_seed_domains"]))
        sources.append(dict(directory=str(folder), development_sha256=digest(folder/"development.json"),
                            selection_sha256=digest(folder/"selection.json")))
    domains = sorted(set(domains) | inherited_domains)
    course_first = args.course_first if args.course_first is not None else args.test_first+3*args.test_count+100000
    dev_strong_only = recorded_dev_strong_only(prior) if args.final_from else getattr(args,"dev_strong_only",False)
    dev, strong, course = split_seeds(args.dev_first,0 if args.final_from else args.dev_count,
                                      args.test_first,args.test_count,course_first,args.course_count,dev_strong_only=dev_strong_only)
    exposures = dev if args.development_only else dev+strong+course
    if previously_seen.intersection(exposures):
        raise ValueError("Independent ranking or final layouts overlap previously opened screening or evaluation layouts")
    receipt = args.bc_protocol.resolve() if args.bc_protocol else bc.parent/"protocol.json"
    fit = bc.parent/"fit.json"
    if fit.is_file():
        evidence = json.loads(fit.read_bytes())
        if (evidence["actor_sha256"] != digest(bc) or evidence["protocol_sha256"] != digest(receipt)
                or evidence["nominal_sha256"] != digest(nominal)):
            raise ValueError("BC, nominal or its layout receipt differs from the published fit")
    check_excluded(root, args.task, meta, receipt, domains, exposures)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/"protocol.json", dict(task=args.task, bundle_sha256=meta["vision_sha256"], bc_protocol_sha256=digest(receipt),
        training_seed_domains=domains, candidates=records, development=dev, dev_strong_only=dev_strong_only,
        independent_strong=strong, independent_course=course,
        feedback=meta["feedback"],retry_monitor_sha256=meta.get("retry_monitor_sha256"),
        sources=sources, previously_exposed_layouts=sorted(previously_seen), final_from_frozen_ranking=bool(args.final_from),
        frozen_selected=winner, frozen_best_rl=best_rl,
        development_only=args.development_only, evaluation_action_noise_rad=.003, diagnostic_shaping_gamma=DEFAULT_GAMMA[args.task],
        fresh_scene_per_candidate=True,
        verified_lift="At handoff the designated cube bottom is at least 50 mm above the table, with both designated pads in contact for 3 or more consecutive control ticks",
        scoring="Equal weight per observed perturbation strength, tie by full-strength success, then BC, nominal and earlier checkpoints"))
    if args.final_from:
        selected_score = frozen_scores[winner["label"]]
    else:
        score = physical_split(root, output/"development.json", meta, records, dev, args.device, args.workers)
        winner, best_rl = select(records, score)
        selected_score = score[winner["label"]]
    pin = meta.get("retry_monitor_sha256")
    published = {key:freeze_actor(record,output/name,meta["feedback"],pin) for key,record,name in
                 (("selected",winner,"selected.pt"),("best_rl",best_rl,"best-rl.pt")) if record is not None}
    write_json(output/"selection.json",dict(selected=winner,best_rl=best_rl,development=selected_score,published=published,
                                           feedback=meta["feedback"],retry_monitor_sha256=pin))
    if not args.development_only:
        final = records[:2]+([dict(best_rl, label="best_rl")] if best_rl else [])
        with strong_report(root, output, args.task, "metric_contact", published["selected"], strong, .003,
                           args.device, args.workers, recording_required=True, feedback=meta["feedback"]) as (publish, stop_file):
            physical_split(root, output/"final-strong.json", meta, final, strong, args.device, args.workers,
                           report=publish, stop_file=stop_file,
                           recording=AuditRecording(stop_file.parent, "metric_contact", winner["weights_sha256"]))
        if course:
            course_comparison(root, output, final, course, args.device, args.workers, args.task, feedback=meta["feedback"],retry_monitor_sha256=pin)
    return output


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    stage_control.cli(p)
    p.add_argument("--task", choices=("lift","stack","sort"), required=True)
    p.add_argument("--bc", type=Path, required=True)
    p.add_argument("--nominal", type=Path, help="Defaults to nominal.pt beside the BC checkpoint")
    p.add_argument("--bc-protocol", type=Path, help="Defaults to protocol.json beside the BC checkpoint")
    p.add_argument("--run", type=Path, action="append", default=[], help="SAC or outcome RLOO training directory, repeat for more runs")
    p.add_argument("--checkpoint", action="append", default=[],
                   help="Published checkpoint name or RUN_INDEX:name, e.g. 1:interval-0004. Repeat or comma-separate")
    p.add_argument("--shortlist", type=Path, action="append", default=[],
                   help="An earlier, completed screening directory on the common small development set; repeat for branches")
    p.add_argument("--shortlist-top", type=int, default=3, help="Distinct trained snapshots kept per screened run")
    p.add_argument("--final-from", type=Path, help="Use a completed ranking's frozen selected.pt and best-rl.pt directly")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--root", type=Path, default=PROJECT_ROOT)
    p.add_argument("--dev-first", type=int, default=18000000)
    p.add_argument("--dev-count", type=int, default=24)
    p.add_argument("--dev-strong-only", action="store_true", help="Use only full-strength layouts for development selection")
    p.add_argument("--test-first", type=int, default=19000000)
    p.add_argument("--test-count", type=int, default=32)
    p.add_argument("--course-first", type=int)
    p.add_argument("--course-count", type=int, default=12)
    p.add_argument("--development-only", action="store_true")
    p.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    p.add_argument("--workers", type=int, default=3)
    print(run(p.parse_args(argv)), flush=True)


if __name__=="__main__":
    main()
