"""Paired episodic policy search using real rendered observations throughout."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

from embodied_project.policy.observations import camera_observation
from embodied_project.sim.actuation import JointActuator
from embodied_project.sim.camera_effects import apply_mounts, image_observation
from embodied_project.sim.scenarios import make_environment
from embodied_project.tasks import TASKS
from embodied_project.workspace import write_json
from ..control.simulation import sample_case
from ..tabletop.training import shaped_return
from .artifacts import factory, pin_sources, save_model
from .policy import WEIGHT_SHAPE
from .search import improves, layout_batches, propose


HANDOFF_M = .05
HANDOFF_FRAMES = 3
PAD_LINKS = {"gripper_link", "moving_jaw_so101_v1_link"}


def contacting_pads(sim, cube, pads):
    touched = set()
    for contact in sim.scene.get_contacts():
        a, b = (body.entity for body in contact.bodies)
        other = b if a == cube else a if b == cube else None
        if other in pads and any(np.linalg.norm(point.impulse) > 1e-8 for point in contact.points):
            touched.add(other)
    return len(touched)


def grasp_contact(sim, cube, fingers):
    return contacting_pads(sim, cube, fingers) > 0


def trial(task, policy, seed, noise, stopped=lambda: False, *, record_partial=False, on_reset=None, handoff_pads=1):
    import sapien
    rng = np.random.default_rng(seed)
    strength = (0., .55, 1.)[seed % 3]
    case = sample_case(task, rng, strength)
    actuator = JointActuator(TASKS[task].arms, case.actuator_seed, noise)
    with make_environment(task, cameras=True, on_demand=True, scene=case.scene) as env:
        sim = env.unwrapped
        cubes = [sim.red_cube] if task == "lift" else [sim.red_cube, sim.green_cube]
        for cube in cubes:
            body = cube.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
            scale = rng.uniform(1-.2*strength, 1+.2*strength)
            body.mass, body.inertia = body.mass*scale, body.inertia*scale
            material = body.collision_shapes[0].physical_material
            friction = rng.uniform(1-.25*strength, 1+.25*strength)
            material.static_friction, material.dynamic_friction = friction, .85*friction
        obs, _ = env.reset(seed=seed)
        apply_mounts(env, case.mounts)
        if on_reset is not None:
            on_reset(sim)
        green_start = np.array(sim.green_cube.get_pose().p[:2], copy=True) if task == "stack" else None
        peak = 0.
        handoff = {}
        held = {}
        streak = dict.fromkeys(TASKS[task].arms, 0)
        pads = {arm: {link.entity for link in robot.articulation.links if link.name in PAD_LINKS}
                for arm, robot in sim.robots.items()}
        placement = {}
        for step in range(1, sim.max_episode_steps+1):
            if step % 16 == 1 and stopped():
                return {"seed": int(seed), "steps": step-1, "partial": True} if record_partial else None
            cameras = policy.required_cameras
            images = sim.capture_images(cameras) if cameras else {}
            reading = image_observation(camera_observation(obs, images), case.optics)
            phase = getattr(getattr(policy, "planner", None), "motion_phase", None)
            obs, _, done, limit, info = env.step(actuator(policy(reading)))
            phase = getattr(policy, "last_motion_phase", phase)
            for arm in getattr(policy, "last_restarted_arms", ()):
                streak[arm] = 0
                handoff.pop(arm, None)
                held.pop(arm, None)
                placement.pop(arm, None)
            m = info["task_metrics"]
            if task == "lift":
                peak = max(peak, m["cube_bottom_height_m"])
            elif task == "stack":
                peak = max(peak, m["red_position_m"][2] - sim.task_config.cube_half_size_m)
            if phase and phase[1] == 3:
                arm = phase[0]
                cube = sim.red_cube if arm == "right" else sim.green_cube
                transform = cube.get_pose().to_transformation_matrix()
                height = float(transform[2, 3] - sim.task_config.cube_half_size_m * abs(transform[2, :3]).sum())
                touching = height >= HANDOFF_M and contacting_pads(sim, cube, pads[arm]) >= handoff_pads
                streak[arm] = streak[arm]+1 if touching else 0
                if phase[2] == phase[3]-1 or done or limit:
                    handoff[arm] = height
                    held[arm] = streak[arm] >= HANDOFF_FRAMES
            if phase and phase[1]==5 and phase[2]==phase[3]-1:
                arm = phase[0]
                if task=="stack":
                    vertical_gap = m["red_position_m"][2]-m["green_position_m"][2]-2*sim.task_config.cube_half_size_m
                    placement[arm] = dict(offset_m=float(m["center_offset_m"]),height_gap_m=float(vertical_gap),
                                          supported=bool(m["stack_supported"]),before_release=True)
                if task=="sort":
                    color = "red" if arm=="right" else "green"
                    xy = m[color+"_position_m"][:2]
                    bounds = np.asarray(getattr(sim.task_config,color+"_target")).reshape(2,2)
                    # Distance to the valid target rectangle, in metres.
                    outside = np.maximum(np.maximum(bounds[:,0]-xy,xy-bounds[:,1]),0.)
                    placement[arm] = dict(offset_m=float(np.linalg.norm(xy-bounds.mean(axis=1))),
                                          outside_target_m=float(np.linalg.norm(outside)),before_release=True)
            if done or limit or policy.diagnostics.get("control_failure"):
                success = bool(m["success"])
                physical = {"peak_m": float(peak)} if task in ("lift", "stack") else {}
                if task == "stack":
                    physical.update(supported=bool(m["stack_supported"]), center_offset_m=float(m["center_offset_m"]))
                    red, green = np.asarray(m["red_position_m"]), np.asarray(m["green_position_m"])
                    physical["stack_terminal"] = dict(
                        xy_error_m=(red[:2]-green[:2]).tolist(),
                        height_gap_m=float(red[2]-green[2]-2*sim.task_config.cube_half_size_m),
                        green_drift_m=float(np.linalg.norm(green[:2]-green_start)),
                        stable=bool(m["stable"]), released=not m["robot_contact"], hold_steps=int(m["success_streak"]))
                if task == "sort":
                    physical.update(red_in_target=bool(m["red_in_target"]), green_in_target=bool(m["green_in_target"]))
                return {"seed":int(seed), "steps":step, "success":success, "handoff_m":handoff,
                        "handoff_held":held, "placement_sample":placement,
                        "return":float(shaped_return(task, success, m, peak)), **physical, **policy.diagnostics}
    raise RuntimeError("Simulator exceeded its task horizon")


def run_case(job):
    task, root, sources, device, stride, noise, stop_file, deadline, weights, seed = job
    def stopped():
        return monotonic() >= deadline or stop_file.is_file()
    if stopped():
        return {"seed": int(seed), "steps": 0, "partial": True}
    cv2.setNumThreads(1)
    create = factory(task, root, sources, device, stride)
    return trial(task, create(weights, "learned"), seed, noise, stopped, record_partial=True)


def fit(context, options):
    task = context.task
    sources = pin_sources(task, context.root, options["vision"], options["imitation"])
    stride = options["camera_stride"]
    common = (task, context.root, sources, options["device"], stride, options["action_noise_std_rad"],
              context.directory / "stop.request")
    weights = np.zeros(WEIGHT_SHAPE, np.float32)
    weights[:, :6, 5] = .12
    if task == "lift":
        weights[1] = 0
    path = context.directory / "candidate.json"
    snapshots = context.directory / "checkpoints"
    snapshots.mkdir(exist_ok=True)
    save_model(path, task, sources, weights, "learned", stride)
    save_model(snapshots / "initial.json", task, sources, weights, "learned", stride)
    rng = np.random.default_rng(context.seed)
    anchors = [100_002 + i for i in range(6)]
    dev_seeds = list(range(904_200, 904_200 + options["validation_layouts"]))
    context.record_metadata(sources=sources, algorithm="bounded multi-direction antithetic policy search",
        sensor="learned segmentation of rendered RGB", common_actuator_noise=True, training_anchors=anchors,
        initialization="frozen EAI imitation features with fresh contact weights",
        training_seed_range=[100_000, 900_000], validation_seeds=dev_seeds)
    steps = episodes = wins = accepted = completed = dev_steps = 0
    search_seconds = validation_seconds = 0.
    budget = options["search_seconds"] or float("inf")
    count = options["directions"]
    workers = options["rollout_workers"]
    pool = ProcessPoolExecutor(workers, mp_context=get_context("spawn")) if workers > 1 else nullcontext()
    with pool as executor:
        def batch(entries, iteration, validation=False):
            nonlocal steps, episodes, wins, dev_steps, search_seconds, validation_seconds
            start = monotonic()
            deadline = float("inf") if validation else start + budget - search_seconds
            jobs = [(*common, deadline, w, seed) for w, seed, _, _ in entries]
            rows = executor.map(run_case, jobs) if executor else map(run_case, jobs)
            filename = "validation.jsonl" if validation else "search.jsonl"
            records = []
            with (context.directory / filename).open("a", encoding="utf-8") as stream:
                for (_, _, direction, sign), row in zip(entries, rows, strict=True):
                    if validation:
                        dev_steps += row["steps"]
                    else:
                        steps += row["steps"]
                        episodes += int(not row.get("partial"))
                        wins += int(row.get("success", False))
                    stream.write(json.dumps(dict(row, iteration=iteration, direction=direction, sign=sign)) + "\n")
                    stream.flush()
                    records.append(row)
            if validation:
                validation_seconds += monotonic() - start
            else:
                search_seconds += monotonic() - start
            return records

        def validate(w, iteration):
            return batch([(w, seed, -1, 0) for seed in dev_seeds], iteration, validation=True)

        def report(iteration, candidate, delta, took_step, batch_return):
            context.report(steps, iteration=iteration, accepted_updates=accepted, episodes=episodes,
                successes=wins, sample_success=wins/max(1, episodes), mean_return=batch_return,
                validation_layouts=len(dev_seeds), validation_successes=sum(r["success"] for r in candidate),
                retained_successes=sum(r["success"] for r in retained),
                retained_return=float(np.mean([r["return"] for r in retained])), update_norm=delta,
                update_accepted=int(took_step), validation_steps=dev_steps, search_seconds=search_seconds,
                validation_seconds=validation_seconds)

        retained = validate(weights, 0)
        if not any(r.get("partial") for r in retained):
            report(0, retained, 0., False, float(np.mean([r["return"] for r in retained])))
            for iteration in range(1, options["iterations"] + 1):
                if context.stop_requested() or search_seconds >= budget:
                    break
                layouts = layout_batches(rng, count, options["layouts"], iteration, anchors)
                directions = rng.standard_normal((count, *WEIGHT_SHAPE)).astype(np.float32)
                directions[:, 1, 6] = 0
                if task == "lift":
                    directions[:, 1] = 0
                entries = []
                for i, direction in enumerate(directions):
                    for sign in (1, -1):
                        w = np.clip(weights + sign * options["noise"] * direction, -2., 2.)
                        entries.extend((w, seed, i, sign) for seed in layouts[i])
                rows = batch(entries, iteration)
                if any(r.get("partial") for r in rows):
                    break
                returns = np.array([r["return"] for r in rows]).reshape(count, 2, options["layouts"])
                proposal, delta = propose(weights, directions, returns, options["step_size"], options["max_update_norm"])
                candidate = validate(proposal, iteration)
                if any(r.get("partial") for r in candidate):
                    break
                save_model(snapshots / f"proposal-{iteration:03}.json", task, sources, proposal, "learned", stride)
                took_step = improves(retained, candidate)
                if took_step:
                    accepted += 1
                    weights, retained = proposal, candidate
                    save_model(path, task, sources, weights, "learned", stride)
                completed = iteration
                report(iteration, candidate, delta, took_step, float(returns.mean()))
    context.record_metadata(episodes=episodes, env_steps=steps, successes=wins, accepted_updates=accepted,
        completed_iterations=completed, validation_steps=dev_steps, search_seconds=round(search_seconds, 2),
        validation_seconds=round(validation_seconds, 2))
    return {"candidate": path}


def select(task, root, directory, model, seeds, noise, device):
    """Decide on independent layouts with common physics, camera perturbations and motor-noise draws."""
    from .artifacts import read_model
    data = read_model(model, task)
    create = factory(task, root, data["sources"], device, data["camera_stride"])
    zero = np.zeros(WEIGHT_SHAPE, np.float32)
    candidates = [("incumbent","outline",zero), ("learned_vision","learned",zero),
                  ("trained_local","learned",np.asarray(data["weights"]))]
    directory.mkdir(parents=True, exist_ok=False)
    results = {}
    for name, front, weights in candidates:
        rows = [trial(task, create(weights, front), s, noise) for s in seeds]
        results[name] = {"successes":sum(r["success"] for r in rows), "episodes":rows}
        write_json(directory / "selection.json", results)
    winner = max(candidates, key=lambda x: results[x[0]]["successes"])
    # Prefer the incumbent on tied success counts.
    results["selected"] = winner[0]
    write_json(directory / "selection.json", results)
    save_model(directory / "selected.json", task, data["sources"], winner[2], winner[1], data["camera_stride"])
    return results
