"""Preregister, compare, freeze and replay the final three-task course policies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from hashlib import sha256
from importlib.metadata import version
import json
from multiprocessing import get_context
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from filelock import FileLock
import numpy as np
import torch

from embodied_project.evaluation.config import episodes
from embodied_project.evaluation.control import RunControl
from embodied_project.evaluation.report import summarize as workbench_summary
from embodied_project.evaluation.runner import _run_episode
from embodied_project.evaluation.sampling import world_signature
from embodied_project.experiments.manifest import create_manifest
from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control import outcome_monitor as monitor
from embodied_project.policy import PolicyContext
from embodied_project.sim.camera_effects import apply_mounts
from embodied_project.sim.recording import SimulationRecorder
from embodied_project.sim.scenarios import make_environment
from embodied_project.strategies.control.simulation import CAMERA_RANGES
from .observation_conditions import scene_record
from embodied_project.strategies.metric_contact import plugin as contact_plugin
from embodied_project.strategies.metric_contact.stack_place_probe import branch_snapshot, compare_prefix
from embodied_project.strategies.metric_stack import plugin as stack_plugin
from embodied_project.workspace import PROJECT_ROOT, write_json
from .release_assets import common_files, copy_manifest, freeze_candidate, portable, read, require, verify_files


TASKS = ("lift", "stack", "sort")
SCREEN = {"stack": 255300000, "sort": 257100000}
BLIND = {"lift": 261900000, "stack": 264300000, "sort": 267600000}
MILESTONES = (10, 25, 50)
CONDITIONS = ("normal", "strong")
BC = dict(lift="219f89a62367d89552e817b9c5c36ec46c61f5843589f05b7569c2c3a78ea2c0",
          stack="fc7586378664588a27f5a5e25a7b52ef00487a81e4964d4d74098d96afe1917e",
          sort="702b9b0e155844ce82a4948e2614d48b43400f99bb8a9d63daf290bfd4e9f583")
FORMAT = "three_task_course_release_v1"
RUNNER = "embodied_project.strategies.control.course_release"
ENTRY = '''"""Standalone deployment. Use get_policy for calibrated course observations, or run a simulator example."""
import os
from pathlib import Path
import sys

directory = Path(__file__).resolve().parent
runtime = directory / "runtime"
os.environ["EMBODIED_PROJECT_ROOT"] = str(runtime)
sys.path.insert(0, str(runtime / "src"))
from embodied_project.strategies.control.release_assets import deployed_policy

def get_policy(task, calibration, device="cpu"):
    return deployed_policy(directory, task, calibration, device)

if __name__ == "__main__":
    from embodied_project.strategies.control.course_release import main
    main(["run", "--root", str(runtime), "--output", str(directory.parent), *sys.argv[1:]])
'''


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def strong(first, count):
    return monitor.contact.layout_seeds(first, count, strong_only=True)


def locked(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        require(read(path) == value, f"Existing immutable receipt differs at {path}")
    else:
        write_json(path, value)


def outputs(root, task):
    family = "placement" if task == "stack" else "contact"
    return f"outputs/bc-20261129-0024/{task}/{family}/bc.pt"


def check_exposure(data, blocked, description):
    fields = ("training_seeds", "validation_seeds", "development", "independent_strong", "independent_course",
              "previously_exposed_layouts", "seeds", "blind", "blind_layouts")
    for name in fields:
        values = data.get(name)
        if isinstance(values, list):
            require(not any(type(v) is int and v in blocked for v in values), f"New panel overlaps {description} ({name})")
    domains = list(data.get("training_seed_domains") or [])
    if "seed_start" in data and "seed_span" in data:
        domains.append([data["seed_start"], data["seed_span"]])
    for lo, span in domains:
        require(not any(lo <= s < lo + span for s in blocked), f"New panel overlaps the training domain in {description}")
    if data.get("format") == FORMAT and "panels" in data:
        for groups in data["panels"].values():
            for seeds in groups.values():
                require(blocked.isdisjoint(seeds), f"Panel already reserved by {description}")


def published_actor(data, sha):
    if isinstance(data, dict):
        if any(data.get(k) == sha for k in ("actor_sha256","artifact_sha256","sha256","source_sha256")):
            return True
        return any(published_actor(v,sha) for v in data.values() if isinstance(v,(dict,list)))
    return any(published_actor(v,sha) for v in data if isinstance(v,(dict,list)))


def prepare(root, out, plan):
    require(out.is_relative_to(root / "outputs"), "Register the release below this project's outputs directory")
    require(plan.keys() <= {"stack", "sort", "screen_counts"}, "Plan accepts stack, sort and optional screen_counts")
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / "outputs/.course-release-registration.lock")):
        protocol_path = out / "protocol.json"
        if protocol_path.is_file():
            require(read(protocol_path)["plan"] == plan, "This panel already has a different preregistered candidate list")
            return protocol_path
        counts = dict.fromkeys(SCREEN, 48) | plan.get("screen_counts", {})
        require(counts.keys() == SCREEN.keys() and all(type(n) is int and 1 <= n <= 48 for n in counts.values()),
                "Screen counts must be preregistered between one and 48 per comparison task")
        panels = dict(screen={t: strong(s, counts[t]) for t, s in SCREEN.items()},
                      blind={t: strong(s, 50) for t, s in BLIND.items()})
        # Reserve the full screening panels even when the protocol chooses a smaller prefix.
        all_seeds = [s for t in SCREEN for s in strong(SCREEN[t], 48)] + [s for ss in panels["blind"].values() for s in ss]
        blocked = set(all_seeds)
        require(len(blocked) == len(all_seeds), "Fresh release panels overlap each other")
        index_root = root / "outputs"
        for name in ("protocol.json", "config.json", "selection.json", "opened.json", "bc.json"):
            for path in index_root.rglob(name):
                if out in path.parents or "candidate-runtime" in path.parts or "runtime" in path.parts:
                    continue
                data = read(path)
                if isinstance(data, dict):
                    check_exposure(data, blocked, path)
        common = common_files(root)
        require(bool(common), "Release runtime source and simulator assets are missing")
        with TemporaryDirectory(dir=out) as scratch:
            runtime = Path(scratch) / "candidate-runtime"
            copy_manifest(root, runtime, common)
            items = {}
            for task in TASKS:
                items[task] = []
                specs = [dict(id="original_bc", actor=outputs(root, task), sha256=BC[task]), *plan.get(task, [])]
                names = [s["id"] for s in specs]
                require(len(set(names)) == len(names) and all(re.fullmatch(r"[a-z][a-z0-9_-]{0,47}", s) for s in names),
                        f"Invalid or duplicate candidate ID for {task}")
                for spec in specs:
                    require(spec.keys() <= {"id", "actor", "sha256", "receipts", "feedback", "retry_monitor_sha256"},
                            f"Unknown candidate parameter for {spec['id']}")
                    actor = root / spec["actor"]
                    listed = [root / f for f in spec.get("receipts", [])]
                    listed += [actor.parent / f for f in ("config.json", "summary.json", "fit.json", "protocol.json")
                               if (actor.parent / f).is_file()]
                    require(bool(listed), f"Supply the original training or selection receipts for {actor}")
                    records, releases = {}, []
                    for p in listed:
                        evidence = read(p)
                        check_exposure(evidence, blocked, p)
                        if any(k in evidence for k in ("checkpoints","published","actor_sha256")):
                            releases.append(evidence)
                        records[portable(root, p)] = digest(p)
                    item = freeze_candidate(root, runtime, task, spec["id"], spec, blocked)
                    require(not releases or any(published_actor(r,item["source_sha256"]) for r in releases),
                            f"No supplied training or publication receipt authenticates {actor}")
                    item["source_receipts"] = records
                    items[task].append(item)
            if (out / "candidate-runtime").exists():
                # A crash between directory publication and the protocol is recoverable by exact file comparison.
                files = {portable(runtime, p): digest(p) for p in runtime.rglob("*") if p.is_file()}
                verify_files(out / "candidate-runtime", files)
            else:
                runtime.replace(out / "candidate-runtime")
        protocol = dict(format=FORMAT, plan=plan, panels=panels, candidates=items, common=common,
                        score="Whole-course binary success on every assigned layout, including zero-action and controller failure.",
                        rule="Maximize normal plus strong whole-course successes, then strong successes, then declared order. Original BC is first. Lift is fixed.",
                        blind_milestones=list(MILESTONES), noise_std_rad=0.,
                        conditions=dict(normal="Native course reset and camera observations", strong=dict(
                            layout="Same native reset, mass, friction and joints with zero actuator noise",
                            cameras="All task cameras, sampled independently by sample_case at strength 1",
                            ranges=CAMERA_RANGES)),
                        environment={d: version(d) for d in ("torch", "numpy", "sapien", "gymnasium")})
        locked(protocol_path, protocol)
        return protocol_path


def jsonable(value):
    return json.loads(json.dumps(value, allow_nan=False, default=lambda a: np.asarray(a).tolist()))




def job_spec(item, runtime, seeds, condition, device, *, release=None):
    name = "baseline" if condition == "normal" else "strong_observation"
    label = "正常课程" if condition == "normal" else "全强观测扰动"
    profile = "native_course_rgb_nominal_v1" if condition=="normal" else "native_course_rgb_full_v1"
    return dict(task=item["task"], controller=item["controller"], seeds=seeds, grid=[1,1], recording="trajectory",
                parameters=dict(artifact=item["actor"] if release else str(runtime/item["actor"]), sha256=item["sha256"],
                                device=device, **item["controls"]),
                cases=[dict(name=name, label=label, camera_profile=profile, robot=dict(action_noise_std_rad=0.))],
                **({"frozen_release":release} if release else {}))


def setup_worker(runtime, task, items, device, traces, condition):
    global _items, _runtime, _device, _task, _traces, _condition
    import cv2
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    _runtime, _task, _items, _device, _traces, _condition = runtime, task, items, device, traces, condition


def run_case(seed):
    results = []
    def stopped():
        return _traces is not None and (_traces/"stop.request").exists()
    for item in _items:
        if stopped():
            raise InterruptedError("Workbench stop requested")
        plugin = stack_plugin if item["controller"] == "metric_stack" else contact_plugin
        options = dict(artifact=item["actor"], sha256=item["sha256"], device=_device, **item["controls"])
        policy = plugin.build(PolicyContext(_task, seed=seed, root=_runtime), options)
        episode = next(episodes(job_spec(item, _runtime, [seed], _condition, _device)))
        effects = episode["perturbation"]
        recording = SimulationRecorder(_traces, "trajectory") if _traces else None
        observed, prefix = {}, {"commands":[], "snapshot":None}
        check_prefix = item["prefix_identity"] is not None and len(_items)>1
        last_prefix_state = None
        with make_environment(_task, cameras=True, on_demand=True) as env:
            apply_mounts(env, effects["mounts"])
            def observe(ep, world, step, state, info):
                nonlocal last_prefix_state
                if not step:
                    observed["world"] = world_signature(world, state, seed)
                    observed["camera_mounts"] = {k: c.local_pose.to_transformation_matrix().tolist()
                                                 for k,c in world.unwrapped.cameras.items()}
                if check_prefix:
                    if not step or policy.mode == "prefix":
                        if step:
                            prefix["commands"].append(np.asarray(info["commanded_action"]).tolist())
                        last_prefix_state = branch_snapshot(world.unwrapped,state)
                    elif prefix["snapshot"] is None and policy.last_decision is not None:
                        prefix["snapshot"] = last_prefix_state
                if recording:
                    recording(ep, world, step, state, info)
            row = _run_episode(episode, env, policy, observe, stopped, observation_mode="camera",
                               on_demand=True, actuation_key="release-native-no-noise")
        if row["status"] == "interrupted":
            raise InterruptedError("Workbench stop requested")
        require(row["status"] in ("failure", "success") and "world" in observed, f"Course runtime failed on {seed}: {row}")
        if recording:
            recording.finalize(episode["episode_id"])
        row.update(observed, candidate=item["id"], actor_sha256=item["sha256"], weights_sha256=item["weights_sha256"],
                   course_success=row["metrics"]["success"], observation_source="camera", replay=None,
                   trajectory=recording.trace if recording else None,
                   prefix_evidence=prefix if check_prefix else None)
        results.append(jsonable(row))
    return results


def validate_case(result, items, iden, seed, traces, condition):
    require(result["protocol_sha256"] == iden and result["actors"] == [i["sha256"] for i in items], "Stale episode receipt")
    rows = result["rows"]
    require(len(rows) == len(items), "Missing paired policy")
    prefixes, basis = {}, rows[0]
    expected = scene_record(items[0]["task"], seed, condition)
    for row, item in zip(rows, items, strict=True):
        world = row["world"]
        require(row["seed"] == seed and row["steps"] > 0 and row["status"] in ("success","failure") and
                type(row["metrics"]["success"]) is bool and row["metrics"]["success"] == (row["status"] == "success") and
                row["candidate"] == item["id"] and row["actor_sha256"] == item["sha256"] and
                row["weights_sha256"] == item["weights_sha256"] and row["perturbation"] == expected and
                world["sha256"] == fingerprint(world["state"]) == basis["world"]["sha256"] and
                row["camera_mounts"] == basis["camera_mounts"] and not row.get("actuation"),
                f"Changed physical conditions, scoring or frozen policy on {seed}")
        if item["prefix_identity"] is not None and len(items)>1:
            p = fingerprint(item["prefix_identity"])
            if p in prefixes:
                require(compare_prefix(prefixes[p],row["prefix_evidence"])["matched"],
                        f"Identical declared Stack prefix diverged before learned placement on {seed}")
            prefixes[p] = row["prefix_evidence"]
        if traces:
            target = f"trajectories/{row['episode_id']}.npz"
            require(row["trajectory"] == target and digest(traces/target) == result["trajectory_sha256"][item["id"]],
                    f"Missing or changed trajectory on {seed}")
    return rows


def collect(runtime, directory, iden, task, items, seeds, device, workers, condition, traces=None, progress=None):
    receipts = directory/"episodes"
    receipts.mkdir(parents=True, exist_ok=True)
    pending, known = [], {}
    for seed in seeds:
        path = receipts/f"{seed}.json"
        if path.is_file():
            known[seed] = validate_case(read(path), items, iden, seed, traces, condition)
            if progress:
                progress(known[seed][0])
        else:
            pending.append(seed)
    if pending:
        args = (runtime, task, items, device, traces, condition)
        pool = ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=setup_worker,
                                   initargs=args) if workers > 1 else nullcontext()
        with pool as executor:
            if executor is None:
                setup_worker(*args)
            iterator = executor.map(run_case, pending, chunksize=1) if executor else map(run_case, pending)
            for seed, rows in zip(pending, iterator, strict=True):
                hashes = {i["id"]: digest(traces/r["trajectory"]) for i,r in zip(items,rows,strict=True)} if traces else {}
                result = dict(protocol_sha256=iden, actors=[i["sha256"] for i in items], rows=rows, trajectory_sha256=hashes)
                known[seed] = validate_case(result, items, iden, seed, traces, condition)
                locked(receipts/f"{seed}.json", result)
                if progress:
                    progress(known[seed][0])
    return [known[seed] for seed in seeds]


def tallies(rows, items):
    result = {}
    base = [r[0]["status"] == "success" for r in rows]
    for i, item in enumerate(items):
        gains, losses, failures = [], [], {}
        wins = 0
        for old, group in zip(base, rows, strict=True):
            row = group[i]
            win = row["status"] == "success"
            wins += win
            if win != old:
                (gains if win else losses).append(row["seed"])
            if not win:
                reason = row["termination_reason"]
                failures[reason] = failures.get(reason, 0)+1
        result[item["id"]] = dict(layouts=len(rows), successes=wins, rate=wins/len(rows), gained_over_bc=gains,
                                  lost_from_bc=losses, failures=failures)
    return result


def select_task(task, candidates, scores):
    if task == "lift":
        return candidates[0]
    return max(candidates, key=lambda i: (scores[i["id"]]["total_successes"], scores[i["id"]]["strong"]["successes"]))


def paired_screen(groups, items):
    by_condition = {c:tallies(groups[c],items) for c in CONDITIONS}
    for ordinary, perturbed in zip(groups["normal"],groups["strong"],strict=True):
        for a,b in zip(ordinary,perturbed,strict=True):
            compare_conditions(a,b)
    return {i["id"]:dict(normal=by_condition["normal"][i["id"]], strong=by_condition["strong"][i["id"]],
                         total_successes=sum(by_condition[c][i["id"]]["successes"] for c in CONDITIONS)) for i in items}


def freeze(out):
    with FileLock(str(out / "freeze.lock")):
        p = read(out / "protocol.json")
        source = out / "candidate-runtime"
        selected, original, scores = {}, {}, {}
        for task in TASKS:
            items = p["candidates"][task]
            original[task] = items[0]
            if task in SCREEN:
                summary = read(out / "screen" / task / "summary.json")
                cases = p["panels"]["screen"][task]
                # Freeze can only read fully published screening episodes. It never runs extra layouts.
                directory = out / "screen" / task
                groups = {c:[validate_case(read(directory/c/"episodes"/f"{s}.json"),items,digest(out/"protocol.json"),
                                           s,None,c) for s in cases] for c in CONDITIONS}
                expected = paired_screen(groups,items)
                signed = {c:{str(s):digest(directory/c/"episodes"/f"{s}.json") for s in cases} for c in CONDITIONS}
                require(summary["scores"] == expected and summary["seeds"] == cases and summary["episodes_sha256"] == signed,
                        f"Screening receipt changed for {task}")
                identity = [{k:i[k] for k in ("id","stage","source","source_sha256","sha256","weights_sha256",
                                                "controls","assets","source_receipts")} for i in items]
                scores[task] = dict(scores=expected, candidates=identity, summary_sha256=digest(directory / "summary.json"))
            selected[task] = select_task(task, items, scores.get(task, {}).get("scores", {}))
        deployment = dict(format=FORMAT, protocol_sha256=digest(out / "protocol.json"), selected=selected,
                          original_bc=original, screening=scores, panels=p["panels"], common=p["common"],
                          environment=p["environment"], blind_milestones=p["blind_milestones"], conditions=p["conditions"],
                          standalone_entry_sha256=sha256(ENTRY.encode()).hexdigest())
        final = out / "release"
        if final.exists():
            require(read(final / "deployment.json") == deployment, "Release selection is already locked")
        else:
            with TemporaryDirectory(dir=out) as temp:
                staging = Path(temp) / "release"
                final_runtime = staging / "runtime"
                copy_manifest(source, final_runtime, p["common"])
                for record in [*selected.values(), *original.values()]:
                    copy_manifest(source, final_runtime, {record["actor"]: record["sha256"], **record["assets"]})
                write_json(staging / "deployment.json", deployment)
                (staging / "course_policy.py").write_bytes(ENTRY.encode())
                staging.replace(final)
        return final / "deployment.json"


def verify(runtime, common, items):
    verify_files(runtime, common)
    for item in items:
        verify_files(runtime, {item["actor"]: item["sha256"], **item["assets"]})


def load_deployment(out):
    path = out/"release/deployment.json"
    data = read(path)
    require(data["format"] == FORMAT and digest(path.parent/"course_policy.py") == data["standalone_entry_sha256"],
            "The frozen deployment or its standalone entry point changed")
    return data, digest(path)


def screen(out, task, device, workers):
    protocol = read(out/"protocol.json")
    iden = digest(out/"protocol.json")
    runtime, items = out/"candidate-runtime", protocol["candidates"][task]
    verify(runtime, protocol["common"], items)
    seeds = protocol["panels"]["screen"][task]
    directory = out/"screen"/task
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory/"screen.lock")):
        locked(directory/"protocol.json", dict(format="paired_observation_screen", release_protocol_sha256=iden,
                                              seeds=seeds, conditions=list(CONDITIONS), actors=[i["sha256"] for i in items],
                                              device=device, host=platform.node()))
        groups = {c:collect(runtime,directory/c,iden,task,items,seeds,device,workers,c) for c in CONDITIONS}
        result = dict(protocol_sha256=iden, task=task, conditions=list(CONDITIONS), seeds=seeds, scores=paired_screen(groups,items),
                      episodes_sha256={c:{str(s):digest(directory/c/"episodes"/f"{s}.json") for s in seeds} for c in CONDITIONS})
        locked(directory/"summary.json", result)
    return directory/"summary.json"


def compare_conditions(normal, strong_row):
    require(normal["seed"] == strong_row["seed"] and normal["actor_sha256"] == strong_row["actor_sha256"] and
            normal["world"] == strong_row["world"] and normal["case"] == "baseline" and strong_row["case"] == "strong_observation"
            and not normal["perturbation"]["images"] and not normal["perturbation"]["mounts"] and
            set(strong_row["perturbation"]["images"]) == set(strong_row["perturbation"]["mounts"]) == set(normal["camera_mounts"])
            and set(normal["camera_mounts"]) == set(strong_row["camera_mounts"]) and
            all(normal["camera_mounts"][k] != strong_row["camera_mounts"][k] for k in normal["camera_mounts"]),
            f"Nominal physics, deployed actor or camera-only intervention differs on paired seed {normal['seed']}")


def public_directory(root, identifier, task, condition):
    return root/"outputs/evaluation"/f"course-release-{identifier[:16]}-{task}-{condition}"


def verify_blind_report(directory, native, iden, seeds, item, condition):
    result = read(directory/"summary.json")
    pins = {str(s):digest(directory/"episodes"/f"{s}.json") for s in seeds}
    require(result["seeds"] == seeds and result["deployment_sha256"] == iden and result["actor_sha256"] == item["sha256"]
            and result["episodes_sha256"] == pins and result["workbench_episodes_sha256"] == digest(native/"episodes.jsonl"),
            f"Final episode receipts changed at {directory}")
    for s in seeds:
        validate_case(read(directory/"episodes"/f"{s}.json"), [item], iden, s, native, condition)


def blind(root, out, task, condition, through, device, workers):
    deployment, iden = load_deployment(out)
    runtime = out/"release/runtime"
    item = deployment["selected"][task]
    verify(runtime, deployment["common"], [item])
    seeds = deployment["panels"]["blind"][task]
    require(len(seeds) == 50 and through in deployment["blind_milestones"], "Invalid blind panel or milestone")
    phase = out/"blind"/task
    directory = phase/condition
    directory.mkdir(parents=True, exist_ok=True)
    env = dict(packages={d:version(d) for d in deployment["environment"]}, host=platform.node(), system=platform.system())
    with FileLock(str(phase/"opening.lock")):
        locked(phase/"opened.json", dict(deployment_sha256=iden, task=task, actor_sha256=item["sha256"],
                                         seeds=seeds, device=device, environment=env, conditions=list(CONDITIONS)))
    native = public_directory(root, iden, task, condition)
    native.mkdir(parents=True, exist_ok=True)
    title = f"{task.title()} · {'正常课程' if condition=='normal' else '全强观测扰动'} · 冻结终评"
    with FileLock(str(directory/"run.lock")):
        ref = dict(manifest=portable(root,out/"release/deployment.json"), sha256=iden)
        job = job_spec(item, runtime, seeds, condition, device, release=ref)
        evidence = dict(deployment_sha256=iden, task=task, condition=condition, actor_sha256=item["sha256"], measured_on=env,
                        source_id="e~"+native.name,
                        per_episode_camera_recipe=deployment["conditions"][condition], frozen_release=ref)
        if not (native/"run.json").is_file():
            create_manifest(native, "evaluation", {"jobs":[job]}, title=title, workers=workers, provenance=evidence, planned=len(seeds))
        saved = read(native/"run.json")
        require(saved.get("provenance")==evidence and saved["selection"]=={} and saved["config"]=={"jobs":[job]},
                "A workbench run belongs to another release or evaluation recipe")
        locked(directory/"workbench.json", dict(run_id="e~"+native.name, source_id="e~"+native.name, directory=portable(root,native)))
        if (directory/"summary.json").is_file() and (native/"run-state.json").is_file() and read(native/"run-state.json")["state"]=="completed":
            verify_blind_report(directory,native,iden,seeds,item,condition)
            return directory/"summary.json"
        entries, trajectory_hashes = [], {}
        state = RunControl(native, len(seeds), phase/"opened.json", workers, {task:[job["cases"][0]["name"]]})
        if (native/"stop.request").is_file():
            (native/"stop.request").unlink()
        error = None
        try:
            with (native/"episodes.jsonl").open("w", encoding="utf-8") as stream:
                def publish(row):
                    if state.stop_requested():
                        raise InterruptedError("Workbench stop requested")
                    public = {k:v for k,v in row.items() if k not in ("prefix_evidence","world")}
                    public["source_id"] = f"sim~{native.name}~{row['episode_id']}"
                    public["execution_state"] = "completed"
                    public["physical_reset_sha256"] = row["world"]["sha256"]
                    stream.write(json.dumps(public, ensure_ascii=False, allow_nan=False)+"\n")
                    stream.flush()
                    entries.append(public)
                    state.record(public)
                # Never shorten a previously completed run when asked for an earlier milestone.
                existing = [s for s in seeds if (directory/"episodes"/f"{s}.json").exists()]
                already = 1+max((seeds.index(s) for s in existing),default=-1)
                n = next(k for k in MILESTONES if k >= max(through, already))
                rows = collect(runtime, directory, iden, task, [item], seeds[:n], device, workers, condition, native, publish)
            opposite = "strong" if condition == "normal" else "normal"
            other_public = public_directory(root,iden,task,opposite)
            for seed, group in zip(seeds[:n], rows, strict=True):
                saved = read(directory/"episodes"/f"{seed}.json")
                trajectory_hashes[str(seed)] = saved["trajectory_sha256"][item["id"]]
                other = phase/opposite/"episodes"/f"{seed}.json"
                if other.exists():
                    paired = validate_case(read(other), [item], iden, seed, other_public, opposite)[0]
                    compare_conditions(group[0],paired) if condition=="normal" else compare_conditions(paired,group[0])
            report = dict(task=task, condition=condition, deployment_sha256=iden, actor_sha256=item["sha256"],
                          layouts=n, planned=len(seeds), successes=sum(r["status"]=="success" for r in entries),
                          seeds=seeds[:n], trajectories=trajectory_hashes, workbench=portable(root,native),
                          episodes_sha256={str(s):digest(directory/"episodes"/f"{s}.json") for s in seeds[:n]},
                          workbench_episodes_sha256=digest(native/"episodes.jsonl"))
            locked(directory/("summary.json" if n==len(seeds) else f"partial-{n:03d}.json"), report)
        except BaseException as exc:
            error = exc
            raise
        finally:
            write_json(native/"summary.json", workbench_summary(entries,len(seeds)))
            state.finish("error" if error and not isinstance(error,InterruptedError) else
                         "completed" if len(entries)==len(seeds) and not error else "interrupted", str(error) if error else None)
    return directory/("summary.json" if n==len(seeds) else f"partial-{n:03d}.json")


def summary(root, out):
    deployment, iden = load_deployment(out)
    results, counts = {}, {}
    for task, item in deployment["selected"].items():
        groups = {}
        for condition in CONDITIONS:
            directory = out/"blind"/task/condition
            native = public_directory(root,iden,task,condition)
            rows = []
            for seed in deployment["panels"]["blind"][task]:
                path = directory/"episodes"/f"{seed}.json"
                if not path.is_file():
                    break
                rows.extend(validate_case(read(path),[item],iden,seed,native,condition))
            groups[condition] = rows
            counts[f"{task}/{condition}"] = len(rows)
        n = max((k for k in MILESTONES if all(len(rows)>=k for rows in groups.values())),default=0)
        if n:
            normal, changed = groups["normal"][:n], groups["strong"][:n]
            for a,b in zip(normal,changed,strict=True):
                compare_conditions(a,b)
            consistent = [dict(seed=a["seed"],normal=a["course_success"],strong=b["course_success"],
                               reset_sha256=a["world"]["sha256"]) for a,b in zip(normal,changed,strict=True)]
            reports = {k:portable(root,public_directory(root,iden,task,k)) for k in CONDITIONS}
            results[task] = dict(candidate=item["id"],paired_layouts=n,normal_successes=sum(r["normal"] for r in consistent),
                                 strong_successes=sum(r["strong"] for r in consistent),
                                 strong_gained_vs_normal=[r["seed"] for r in consistent if r["strong"] and not r["normal"]],
                                 strong_lost_vs_normal=[r["seed"] for r in consistent if r["normal"] and not r["strong"]],
                                 paired=consistent,workbench=reports)
    full = all(v==50 for v in counts.values())
    path = out/("summary.json" if full else "status.json")
    value = dict(deployment_sha256=iden, planned_per_task_per_condition=50, completed=counts, tasks=results, complete=full)
    if full:
        for t in TASKS:
            for c in CONDITIONS:
                directory = out/"blind"/t/c
                require((directory/"summary.json").is_file(), "A completed Workbench evaluation is still publishing")
                verify_blind_report(directory,public_directory(root,iden,t,c),iden,deployment["panels"]["blind"][t],deployment["selected"][t],c)
        locked(path,value)
    else:
        write_json(path,value)
    return path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="command", required=True)
    for op in ("prepare", "screen", "freeze", "blind", "summary", "verify", "run"):
        sub = cmd.add_parser(op)
        sub.add_argument("--root", type=Path, default=PROJECT_ROOT)
        sub.add_argument("--output", type=Path, required=True, help="Project release directory, e.g. outputs/final-three")
        if op == "prepare":
            sub.add_argument("--plan", type=Path, required=True)
        if op in ("screen","blind","run"):
            sub.add_argument("--task", choices=tuple(SCREEN) if op=="screen" else TASKS, required=True)
            sub.add_argument("--device",choices=("cpu","cuda"),default="cuda" if torch.cuda.is_available() else "cpu")
        if op in ("screen","blind"):
            sub.add_argument("--workers",type=int,default=1)
        if op in ("blind","run"):
            sub.add_argument("--condition",choices=CONDITIONS,required=True)
        if op == "blind":
            sub.add_argument("--through",type=int,choices=MILESTONES,default=50)
        if op == "run":
            sub.add_argument("--seed",type=int,required=True)
    original = sys.argv[1:] if argv is None else argv
    args = p.parse_args(original)
    root, out = args.root.resolve(), (args.root/args.output).resolve()
    require(getattr(args,"workers",1)>0, "Worker count must be positive")
    if args.command not in ("prepare","freeze"):
        runtime = out/("candidate-runtime" if args.command=="screen" else "release/runtime")
        if Path(__file__).resolve() != (runtime/"src/embodied_project/strategies/control/course_release.py").resolve():
            # Imported simulation and IK modules take their asset root at process startup.
            env = dict(os.environ, EMBODIED_PROJECT_ROOT=str(runtime), PYTHONPATH=str(runtime/"src"))
            require((runtime/"src/embodied_project/strategies/control/course_release.py").is_file(), f"Missing frozen runtime {runtime}")
            subprocess.run([sys.executable,"-m",RUNNER,*original,"--root",str(root),"--output",str(out)],
                           cwd=runtime,env=env,check=True)
            return
    if args.command == "prepare":
        result = prepare(root,out,read(root/args.plan))
    elif args.command == "screen":
        result = screen(out,args.task,args.device,args.workers)
    elif args.command == "freeze":
        result = freeze(out)
    elif args.command == "blind":
        result = blind(root,out,args.task,args.condition,args.through,args.device,args.workers)
    elif args.command == "summary":
        result = summary(root,out)
    elif args.command == "verify":
        data,_ = load_deployment(out)
        verify(runtime,data["common"],[*data["selected"].values(),*data["original_bc"].values()])
        result = out/"release/deployment.json"
    else:
        data,_ = load_deployment(out)
        protected={s for split in data["panels"].values() for ss in split.values() for s in ss}
        require(args.seed>=0 and args.seed not in protected,"Use a nonreserved seed for a deployment example")
        item=data["selected"][args.task]
        verify(runtime,data["common"],[item])
        setup_worker(runtime,args.task,[item],args.device,None,args.condition)
        row=run_case(args.seed)[0]
        result=json.dumps({k:row[k] for k in ("seed","task","status","termination_reason","steps","metrics")},ensure_ascii=False)
    print(result,flush=True)


if __name__ == "__main__":
    main()
