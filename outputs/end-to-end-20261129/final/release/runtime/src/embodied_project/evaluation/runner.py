"""Execute paired layouts against each case and persist replayable results."""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import partial
from itertools import islice
import json
import multiprocessing
from pathlib import Path

import numpy as np
import yaml

from embodied_project.experiments.manifest import create_manifest, manifest
from embodied_project.policy import PolicyContext, policies
from embodied_project.policy.observations import camera_observation, state_observation
from embodied_project.sim.actuation import JointActuator
from embodied_project.tasks import TASKS
from embodied_project.sim.scenarios import make_environment, red_cube_xy_yaw, task_metadata
from embodied_project.plugins import describe, provider_metadata
from embodied_project.workspace import PROJECT_ROOT, new_run_path, write_json
from .config import configure_suite, plan_suite, policy_asset_root, read_suite
from .control import RunControl
from embodied_project.sim.camera_effects import apply_mounts, image_observation
from .sampling import scenario_seed, world_signature
from .report import summarize
from .rollout import play_episode


def _run_episode(ep, env, policy, frame_sink, stop_requested, *, observation_mode, on_demand, actuation_key):
    metrics = {}
    row = dict(ep, metrics=metrics, steps=0, status="error")
    robot = ep["perturbation"].get("robot", {})
    actuator = None
    if robot.get("action_noise_std_rad") or robot.get("action_bias_rad"):
        seed = scenario_seed(actuation_key or ep["controller"], ep["seed"], ep["cell"], 2)
        actuator = JointActuator(TASKS[ep["task"]].arms, seed, robot.get("action_noise_std_rad", 0.),
                                 robot.get("action_bias_rad"))
        row["actuation"] = {"seed": seed, "std_rad": actuator.std_rad}

    def observe(step, obs, info):
        row["steps"] = step
        task_metrics = info["task_metrics"]
        if step == 0:
            row["initial_cube_yaw_deg"] = info.get("initial_cube_yaw_deg", {})
            row["initial_joint_position_rad"] = np.asarray(obs["joint_position"]).tolist()
            row["initial_positions_m"] = {k: np.asarray(v).tolist() for k, v in task_metrics.items()
                                          if k.endswith("position_m") or k == "cube_position_world_m"}
        for name, value in task_metrics.items():
            if np.isscalar(value):
                metrics[name] = value.item() if isinstance(value, np.generic) else value
        if "cube_bottom_height_m" in metrics:
            height = metrics["cube_bottom_height_m"]
            metrics["max_cube_bottom_height_m"] = max(metrics.get("max_cube_bottom_height_m", height), height)
        if frame_sink is not None:
            context = ep
            if step == 0:
                context = ep | {key: row[key] for key in ("initial_positions_m", "initial_cube_yaw_deg",
                                                          "initial_joint_position_rad", "actuation") if key in row}
            frame_sink(context, env, step, obs, info)

    def observation(obs):
        if on_demand:
            images = env.unwrapped.capture_images(policy.required_cameras)
            obs = camera_observation(obs, images)
        return image_observation(obs, ep["perturbation"].get("images", {}))

    def policy_input(obs):
        if observation_mode != "camera":
            return state_observation(obs)
        requested = getattr(policy, "required_cameras", None)
        if requested is None or on_demand:
            return obs
        return camera_observation(obs, {name: obs["images"][name] for name in requested})

    try:
        options = {} if ep["region"] == [[0, 0], [1, 1]] else {"spawn_region": ep["region"]}
        result = play_episode(env, policy, ep["seed"], options=options,
                              transform=observation, policy_input=policy_input,
                              observe=observe, stop_requested=stop_requested,
                              actuate=actuator)
        status = "success" if result.success else "failure"
        if result.termination_reason == "user_stop":
            status = "interrupted"
        row.update(status=status, termination_reason=result.termination_reason)
        if hasattr(policy, "diagnostics"):
            row["diagnostics"] = dict(policy.diagnostics)
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


class EpisodeWorker:
    """Construct one isolated environment, policy and recorder for each scheduled episode."""

    def __init__(self, output, writer_factory, root):
        self.output = output
        self.writer_factory = writer_factory
        self.root = root
        self.registry = policies(root)
        self.pinned = {}
        self.stop_requested = (output / "stop.request").exists

    def __call__(self, item):
        job, ep = item
        if self.stop_requested():
            return None
        row = dict(ep, status="error", metrics={}, steps=0)
        writer = None
        mode = job["recording"]
        policy_root, registry = self.root, self.registry
        if "frozen_release" in job:
            key = (job["frozen_release"]["sha256"],job["task"])
            if key not in self.pinned:
                import cv2
                import torch
                cv2.setNumThreads(1)
                torch.set_num_threads(1)
                policy_root = policy_asset_root(job,self.root)
                self.pinned[key] = (policy_root,policies(policy_root))
            policy_root, registry = self.pinned[key]
        policy_spec = registry[job["controller"]]
        observation_mode = policy_spec.input_mode(job["parameters"])
        effects = ep["perturbation"]
        try:
            if self.writer_factory:
                writer = self.writer_factory(self.output)
            else:
                from embodied_project.sim.recording import SimulationRecorder
                writer = SimulationRecorder(self.output, mode)
            cameras = mode == "full" or observation_mode == "camera"
            on_demand = policy_spec.on_demand and mode != "full" and not self.writer_factory
            rotated = any(case.get("scene") or "cube_yaw_deg" in case.get("randomization", {}) for case in job["cases"])
            with make_environment(job["task"], cameras=cameras, on_demand=on_demand, max_steps=job.get("max_steps"),
                                  scene=effects.get("scene"), robot=effects.get("robot"), reserve_rotation=rotated) as env:
                if cameras:
                    apply_mounts(env, effects.get("mounts", {}))
                context = PolicyContext(job["task"], seed=ep["seed"], root=policy_root,
                                        cube_pose=partial(red_cube_xy_yaw, env) if observation_mode == "sim_truth" else None)
                policy = policy_spec.build(context, job["parameters"])
                parameters = job["parameters"]
                fingerprint = parameters.get("sha256") or (json.dumps(parameters, sort_keys=True) if parameters else "")
                key = "|".join((job["task"], job["controller"], fingerprint))
                if job.get("actuation_group"):
                    key = "|".join((job["task"], "paired", job["actuation_group"]))
                evidence = {}
                sink = writer
                if any(case["name"]==ep["case"] and "camera_profile" in case for case in job["cases"]):
                    def capture(episode, world, step, state, info):
                        if not step:
                            evidence["physical_reset_sha256"] = world_signature(world,state,ep["seed"])["sha256"]
                            evidence["camera_mounts"] = {n:c.local_pose.to_transformation_matrix().tolist()
                                                         for n,c in world.unwrapped.cameras.items()}
                        writer(episode,world,step,state,info)
                    sink = capture
                row = _run_episode(ep, env, policy, sink, self.stop_requested, observation_mode=observation_mode,
                                   on_demand=on_demand, actuation_key=key)
                row.update(evidence)
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        row.update(replay=None, trajectory=None, observation_source=observation_mode)
        if writer is not None:
            try:
                row["replay"] = writer.finalize(ep["episode_id"])
                row["trajectory"] = getattr(writer, "trace", None)
                if mode == "full" and row["status"] != "error":
                    replay = row["replay"]
                    if not replay or replay["frames"] != row["steps"] + 1:
                        raise ValueError("Replay must cover reset and every completed control step")
                    folder = (self.output / replay["path"]).resolve()
                    if not folder.is_relative_to(self.output.resolve()) or not folder.exists():
                        raise ValueError("Missing replay artifact")
            except Exception as exc:
                previous = row.get("error", "")
                row.update(status="error", error=f"{previous} Recording: {exc}".strip())
        return row


def _init_worker(output, writer_factory, root):
    global _worker
    import cv2
    cv2.setNumThreads(1)
    _worker = EpisodeWorker(output, writer_factory, root)


def _process_episode(item):
    return _worker(item)


def _run_batch(batches, output, workers, writer_factory, control, root):
    items = ((job, ep) for job, plan in batches for ep in plan)
    if control.stop_requested():
        return
    if workers == 1:
        worker = EpisodeWorker(output, writer_factory, root)
        for item in items:
            if control.stop_requested():
                break
            row = worker(item)
            if row is not None:
                yield row
        return
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=ctx, initializer=_init_worker,
                             initargs=(output, writer_factory, root)) as pool:
        pending = {pool.submit(_process_episode, item) for item in islice(items, workers)}
        while pending:
            done, pending = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
            for future in done:
                if not future.cancelled():
                    row = future.result()
                    if row is not None:
                        yield row
            if control.stop_requested():
                pending = {future for future in pending if not future.cancel()}
            else:
                pending.update(pool.submit(_process_episode, item)
                               for item in islice(items, workers - len(pending)))


def run_suite(config_path, *, output_dir=None, workers=1, writer_factory=None,
              episode_id=None, cases=None, episode_ids=None, root=PROJECT_ROOT, title=""):
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    from_manifest = isinstance(config_path, dict)
    cfg = configure_suite(config_path, root=root) if from_manifest else read_suite(config_path, root=root)
    batches = plan_suite(cfg, episode_id=episode_id, cases=cases, episode_ids=episode_ids)
    planned = sum(len(plan) for _, plan in batches)
    output = Path(output_dir) if output_dir is not None else new_run_path(root / "outputs/evaluation")
    output.mkdir(parents=True, exist_ok=True)
    reserved = ("resolved.yaml", "episodes.jsonl", "summary.json", "run-state.json", "environment.json", "replays", "trajectories")
    if manifest(output) is None:
        reserved += ("stop.request",)
    if any((output / name).exists() for name in reserved):
        raise FileExistsError(f"Evaluation already exists at {output}")
    with (output / "resolved.yaml").open("x", encoding="utf-8") as stream:
        yaml.safe_dump(cfg, stream, sort_keys=False)

    if manifest(output) is None:
        selection = {"cases": cases} if cases else {"episode_ids": episode_ids or [episode_id]} if episode_ids or episode_id else {}
        create_manifest(output, "evaluation", cfg, title=title, workers=workers, planned=planned, selection=selection)

    from embodied_project.workspace import provenance
    registry = policies(root)
    environment = provenance(root)
    environment["tasks"] = {job["task"]: task_metadata(job["task"]) for job, _ in batches}
    environment["policies"] = {}
    for job, _ in batches:
        policy_root = policy_asset_root(job,root,verify_assets=False)
        spec = (policies(policy_root) if "frozen_release" in job else registry)[job["controller"]]
        if spec.id not in environment["policies"]:
            environment["policies"][spec.id] = describe(spec) | provider_metadata(spec.id, spec.build)
        if spec.components:
            by_task = environment["policies"][spec.id].setdefault("components", {})
            by_task[job["task"]] = spec.components(job["task"], job["parameters"], policy_root)
    write_json(output / "environment.json", environment)
    records = []
    workers = min(workers, planned)
    cases_by_task = {job["task"]: list(dict.fromkeys(ep["case"] for ep in plan)) for job, plan in batches}
    source = output / "run.json" if from_manifest else config_path
    control = RunControl(output, planned, source, workers, cases_by_task)
    try:
        with (output / "episodes.jsonl").open("x", encoding="utf-8") as stream:
            for row in _run_batch(batches, output, workers, writer_factory, control, root):
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                records.append(row)
                control.record(row)
                print(f"{len(records)}/{planned} {row['episode_id']} {row['status']} {row.get('error', '')}", flush=True)
        summary = summarize(records, planned)
        write_json(output / "summary.json", summary)
        if summary["interrupted"] or summary["pending"]:
            terminal = "interrupted"
        else:
            terminal = "error" if summary["errors"] else "completed"
        control.finish(terminal)
    except BaseException as exc:
        try:
            write_json(output / "summary.json", summarize(records, planned))
        finally:
            control.finish("error", f"{type(exc).__name__}: {exc}")
        raise
    return output
