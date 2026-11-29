"""Full RGB physics episodes and semi-Markov transitions at actual neural decisions."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from multiprocessing.util import Finalize
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import torch

from embodied_project.policy.observations import camera_observation
from embodied_project.conventions import ARM_INDEX
from embodied_project.sim.camera_effects import apply_mounts, image_observation
from embodied_project.sim.scenarios import make_environment
from embodied_project.strategies.control.contract import Contract
from embodied_project.strategies.control.simulation import Case, PhysicsEpisode, sample_case, shaped_reward
from embodied_project.strategies.hybrid.training import HANDOFF_FRAMES, HANDOFF_M, PAD_LINKS, contacting_pads, grasp_contact
from embodied_project.strategies.metric_contact import FORMAT as METRIC_FORMAT
from . import model as direct_model


class MotionClock:
    """Attribute a prepared command to its physical phase and committed grasp attempt."""

    def __init__(self, task):
        self.task = task
        self.phase = None
        self.retries = {}
        self.restarted = ()

    def prepare(self, policy, observation):
        advertised = policy.planner.motion_phase
        decision = policy.prepare(observation)
        self.phase = getattr(policy, "last_motion_phase", advertised)
        if self.task == "sort" or (self.task == "stack" and "stack_grasp" in policy.diagnostics):
            by_arm = policy.diagnostics.get(self.task + "_grasp", {})
            counts = {arm: by_arm[arm]["retries"] for arm in ARM_INDEX
                      if arm in by_arm and "retries" in by_arm[arm]}
        else:
            counts = {"right": int(getattr(policy, "retried", False))}
        restarted = []
        for arm, count in counts.items():
            previous = self.retries.get(arm, 0)
            if count < previous:
                raise ValueError(f"Grasp retry count fell within one episode for {arm}")
            if count > previous:
                self.retries[arm] = int(count)
                restarted.append(arm)
        self.restarted = tuple(restarted)
        return decision


class Decisions:
    """Accumulate all physical rewards between two policy decisions on the same trajectory."""

    def __init__(self, gamma):
        self.gamma = gamma
        self.pending = None
        self.rows = []
        self.censored = 0

    def start(self, window, action):
        self.close(window, bootstrap=True)
        self.pending = (np.array(window, dtype=np.float32, copy=True), np.array(action, dtype=np.float32, copy=True))
        self.reward, self.duration = 0., 0

    def step(self, reward):
        if self.pending is not None:
            self.reward += self.gamma**self.duration * reward
            self.duration += 1

    def close(self, next_window, *, bootstrap):
        if self.pending is None:
            return
        if self.duration < 1:
            raise ValueError("Consecutive neural actions must be separated by a physics step")
        window, action = self.pending
        if bootstrap and next_window is None:
            # The time limit interrupted a planner segment before the next policy input
            # existed. Neither a reset state nor a fabricated neural decision is a target.
            self.censored += 1
        else:
            following = np.zeros_like(window) if next_window is None else np.array(next_window, copy=True)
            self.rows.append((window, action, self.reward, following,
                              self.gamma**self.duration if bootstrap else 0., self.duration))
        self.pending = None


def finished(planner):
    if getattr(planner, "finished", False) or getattr(planner, "rejected", False):
        return True
    return hasattr(planner, "demo") and planner.index >= len(planner.demo.phases)


def controller_contract(fmt):
    """The feature shape is shared. Check the artifact's action semantics explicitly."""
    if fmt == direct_model.FORMAT:
        from . import policy
        return direct_model, policy, direct_model.ContactActor
    from . import local_policy
    if fmt == local_policy.FORMAT:
        return local_policy, local_policy, local_policy.LocalActor
    if fmt == METRIC_FORMAT:
        from embodied_project.strategies.metric_contact import policy
        return policy, policy, policy.LocalActor
    raise ValueError(f"Unsupported neural contact action contract {fmt!r}")


def no_following_decision(planner, task, residual):
    if finished(planner):
        return True
    if not residual:
        return False
    phase = planner.motion_phase
    # After the final jaw adjustment, Lift can only execute scripted lift/hold.
    # Keep stepping to collect the physical result, then assign it to that adjustment.
    if phase is None:
        return False  # Sort can be between the right and left legs.
    arm, stage = phase[:2]
    return ((task == "lift" and stage >= 3) or (task == "stack" and stage > 6)
            or (task == "sort" and arm == "left" and stage > 6))


def geometric_potential(physics):
    # Reuse the task's reward definition. No privileged observation enters actor or critic.
    tips = [np.asarray(link.entity_pose.p) for link in physics.tips]
    cubes = [cube.get_pose().p for cube in physics.cubes]
    return physics._potential(tips, cubes)


class LiftEvents:
    """Read physical state after each step. The course tests clearance, not grip contact."""

    def __init__(self):
        self.single_clear = self.double_clear = self.double_contact = 0
        self.close = self.handoff = self.end = None

    def observe(self, step, phase, metrics, fingers, terminal, truncated, control_failure=None):
        height = float(metrics["cube_bottom_height_m"])
        clear = height >= float(metrics["required_clearance_m"])
        self.single_clear = self.single_clear+1 if clear and fingers >= 1 else 0
        self.double_clear = self.double_clear+1 if clear and fingers == 2 else 0
        self.double_contact = self.double_contact+1 if fingers == 2 else 0
        index = phase[1] if phase is not None else None
        last = phase is not None and phase[2]+1 == phase[3]
        data = dict(step=step, phase=index, phase_tick=phase[2] if phase is not None else None,
                    bottom_m=height, fingers_now=fingers, contact_clear_streak=self.single_clear,
                    two_finger_clear_streak=self.double_clear, two_finger_contact_streak=self.double_contact,
                    held=self.single_clear>=HANDOFF_FRAMES, two_finger_held=self.double_clear>=HANDOFF_FRAMES,
                    course_success=bool(metrics["success"]), course_clear_streak=int(metrics["success_streak"]))
        if index == 2 and last:
            self.close = data
        if index == 3 and last:
            self.handoff = dict(data, observed_at="scheduled_lift_end")
        if terminal or truncated or control_failure:
            self.end = dict(data, reason="course_success" if terminal and metrics["success"] else control_failure or "time_limit")
            if self.handoff is None and (terminal or index == 3):
                self.handoff = dict(data, observed_at="early_course_success" if terminal else "interrupted_lift")


class EpisodeSampler:
    record_transport_contacts = False

    def __init__(self, root, meta, device, gamma, noise, shaping_weight, stop_file, *, observation_only=False):
        import sapien

        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        self.task, self.device = meta["task"], torch.device(device)
        self.format = meta.get("format", direct_model.FORMAT)
        self.feedback = meta.get("feedback") if self.format == METRIC_FORMAT else None
        actor_model, policy_module, actor_class = controller_contract(self.format)
        self.residual = self.format != direct_model.FORMAT
        self.action_limits = actor_model.LOCAL_LIMITS if self.residual else direct_model.ACTION_LIMITS
        self.actor = actor_class().to(self.device).eval()
        vision = policy_module.detector_path(root, meta) if "vision_sha256" in meta else meta["vision"]
        feedback = {}
        if self.format == METRIC_FORMAT and meta.get("feedback"):
            from embodied_project.strategies.metric_contact.feedback import control_fields
            feedback=control_fields(self.task,meta)
        self.policy = policy_module.build_policy(root, self.task, self.actor, vision, device=device,
                                                 camera_stride=meta["camera_stride"], **feedback)
        self.contract = Contract.nominal(self.task)
        self.observation_only = observation_only
        self.env = make_environment(self.task, cameras=True, on_demand=True, reserve_rotation=not observation_only)
        sim = self.env.unwrapped
        self.mounts = {name: cam.local_pose for name, cam in sim.cameras.items()}
        cubes = [sim.red_cube] if self.task == "lift" else [sim.red_cube, sim.green_cube]
        bodies = [cube.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent) for cube in cubes]
        self.physics = [(b, b.mass, b.inertia.copy()) for b in bodies]
        self.pads = {arm: {link.entity for link in robot.articulation.links if link.name in PAD_LINKS}
                     for arm, robot in sim.robots.items()}
        self.gamma, self.noise, self.shaping_weight = gamma, noise, shaping_weight
        self.stop_file = Path(stop_file) if stop_file is not None else None
        self.version = None

    def _randomized_scene(self, seed):
        rng = np.random.default_rng(seed)
        strength = (0., .55, 1.)[seed % 3]
        case = replace(sample_case(self.task, rng, strength), layout_seed=seed)
        sim = self.env.unwrapped
        sim.task_config = replace(sim.task_config, **case.scene)
        for body, mass, inertia in self.physics:
            scale = rng.uniform(1-.2*strength, 1+.2*strength)
            body.mass, body.inertia = mass*scale, inertia*scale
            material = body.collision_shapes[0].physical_material
            friction = rng.uniform(1-.25*strength, 1+.25*strength)
            material.static_friction, material.dynamic_friction = friction, .85*friction
        return case

    def reset(self, seed):
        sim = self.env.unwrapped
        if self.observation_only:
            from embodied_project.strategies.control.observation_conditions import scene_record
            if self.noise != 0 or seed % 3 == 1:
                raise ValueError("Camera-only rollouts require native actuation and normal or strong camera conditions")
            settings = scene_record(self.task, seed, "strong" if seed % 3 == 2 else "normal")
            case = Case({}, settings["mounts"], settings["images"], seed, seed)
        else:
            case = self._randomized_scene(seed)
        physics = PhysicsEpisode(self.env, self.contract, case, self.noise)
        state, metrics = physics.reset()
        for name, pose in self.mounts.items():
            sim.cameras[name].local_pose = pose
        apply_mounts(self.env, case.mounts)
        self.policy.reset()
        return case, physics, state, metrics

    def observation(self, state, case):
        cameras = self.policy.required_cameras
        images = self.env.unwrapped.capture_images(cameras) if cameras else {}
        return image_observation(camera_observation(state, images), case.optics)

    @torch.inference_mode()
    def collect(self, job, *, action_sampler=None):
        version, parameters, seed, action_seed, deadline, stochastic = job
        if action_sampler is not None and not stochastic:
            raise ValueError("An explicit action sampler requires a stochastic trajectory")
        if monotonic() >= deadline or (self.stop_file and self.stop_file.is_file()):
            return [], dict(seed=seed, steps=0, decisions=0, partial=True)
        if self.version != version:
            self.actor.load_state_dict({k: torch.from_numpy(v) for k, v in parameters.items()})
            self.version = version
        torch.manual_seed(action_seed)
        case, physics, state, metrics = self.reset(seed)
        decisions = Decisions(self.gamma)
        clock = MotionClock(self.task)
        potential = geometric_potential(physics) if self.shaping_weight else 0.
        steps, peak, total = 0, 0., 0.
        skills, arm_skills, decision_phases, physical_phases = Counter(), Counter(), Counter(), Counter()
        last_decision_step = last_decision_phase = None
        clipped_axes = 0
        handoff, held, streak, before_release = {}, {}, Counter(), {}
        stage_events = {}
        superseded = []
        metric = self.format == METRIC_FORMAT
        lift = LiftEvents() if self.task == "lift" else None
        sim = self.env.unwrapped
        while True:
            if steps % 4 == 0 and (monotonic() >= deadline or (self.stop_file and self.stop_file.is_file())):
                return [], dict(seed=seed, steps=steps, decisions=sum(skills.values()), partial=True)
            obs = self.observation(state, case)
            decision = clock.prepare(self.policy, obs)
            phase = clock.phase
            physical_phases[str(phase[1]) if phase else "idle"] += 1
            for arm in clock.restarted:
                previous = dict(arm=arm, restart_step=steps+1, retries=clock.retries[arm],
                                stage_events=stage_events.pop(arm, {}),
                                handoff_m=handoff.pop(arm, None), handoff_held=held.pop(arm, None))
                streak.pop(arm, None)
                streak.pop((arm, "both"), None)
                if lift is not None:
                    previous.update(close_to_lift=lift.close, lift_handoff=lift.handoff)
                    lift = LiftEvents()
                if self.task == "stack":
                    before_release = {}
                superseded.append(previous)
            if self.record_transport_contacts and metric and self.task != "lift" and phase and phase[1:3] == (4, 0):
                arm = phase[0]
                cube = sim.red_cube if arm == "right" else sim.green_cube
                stage_events.setdefault(arm, {})["transport_entry"] = dict(
                    step=steps+1, fingers=contacting_pads(sim, cube, self.pads[arm]))
            if decision is None:
                command = self.policy.act(obs)
            else:
                tensor = torch.as_tensor(decision.window, device=self.device, dtype=torch.float32).unsqueeze(0)
                if action_sampler is None:
                    chosen = self.actor.sample(tensor)[0] if stochastic else self.actor(tensor)
                else:
                    chosen = action_sampler(self.actor, tensor)
                command = self.policy.act(obs, action=chosen[0].cpu().numpy())
                decisions.start(decision.window, self.policy.last_action)
                skills[str(decision.skill)] += 1
                arm_skills[f"{decision.arm}:{decision.skill}"] += 1
                decision_phases[str(decision.phase)] += 1
                last_decision_step, last_decision_phase = steps+1, decision.phase
                origin = decision.nominal if self.residual else decision.measured
                requested = origin + self.action_limits*self.policy.last_action
                clipped_axes += int(np.count_nonzero(np.abs(requested-command[ARM_INDEX[decision.arm]]) > 1e-6))
            state, reward, terminal, truncated, metrics = physics.step(command)
            failure = self.policy.diagnostics.get("control_failure")
            exhausted = bool(failure) or (truncated and no_following_decision(self.policy.planner, self.task, self.residual))
            # The metric controller is optimized for success inside the course horizon.
            # A wall-time interruption exits above and discards its partial episode.
            absorbing = terminal or exhausted or (metric and truncated)
            shaped = float(reward)
            if self.shaping_weight:
                following = geometric_potential(physics)
                shaped = shaped_reward(reward, potential, following, self.gamma, absorbing, self.shaping_weight)
                potential = following
            decisions.step(shaped)
            total += shaped
            steps += 1
            cube = physics.cubes[0]
            if lift is not None:
                peak = max(peak, float(metrics["cube_bottom_height_m"]))
                lift.observe(steps, phase, metrics, contacting_pads(sim, cube, self.pads["right"]), terminal, truncated, failure)
                if lift.handoff is not None:
                    handoff["right"], held["right"] = lift.handoff["bottom_m"], lift.handoff["held"]
            else:
                peak = max(peak, float(cube.get_pose().p[2])-sim.task_config.cube_half_size_m)
            if lift is None and phase and phase[1] == 3:
                arm = phase[0]
                carried = sim.red_cube if arm == "right" else sim.green_cube
                pose = carried.get_pose().to_transformation_matrix()
                height = float(pose[2, 3] - sim.task_config.cube_half_size_m * np.abs(pose[2, :3]).sum())
                if metric:
                    fingers = contacting_pads(sim, carried, self.pads[arm])
                    touching = height>=HANDOFF_M and fingers>=1
                    double_key = (arm, "both")
                    streak[double_key] = streak[double_key]+1 if height>=HANDOFF_M and fingers==2 else 0
                else:
                    touching = height>=HANDOFF_M and grasp_contact(sim, carried, self.pads[arm])
                streak[arm] = streak[arm]+1 if touching else 0
                if phase[2] == phase[3]-1 or terminal or truncated:
                    handoff[arm], held[arm] = height, streak[arm] >= HANDOFF_FRAMES
                    if metric:
                        stage_events.setdefault(arm, {})["lift"] = dict(bottom_m=height, fingers=fingers,
                            two_finger_held=streak[double_key]>=HANDOFF_FRAMES)
            if metric and lift is None and phase and phase[1] in (2,5,6) and (phase[2]==phase[3]-1 or terminal or truncated):
                arm, stage = phase[:2]
                carried = sim.red_cube if arm=="right" else sim.green_cube
                name = {2:"close", 5:"lower", 6:"release"}[stage]
                event = dict(step=steps, fingers=contacting_pads(sim, carried, self.pads[arm]))
                if stage >= 5:
                    if self.task == "stack":
                        event.update(offset_m=float(metrics["center_offset_m"]), supported=bool(metrics["stack_supported"]))
                    else:
                        color = "red" if arm=="right" else "green"
                        bounds = getattr(sim.task_config, color+"_target")
                        goal = np.asarray(bounds).reshape(2, 2).mean(1)
                        event.update(offset_m=float(np.linalg.norm(carried.get_pose().p[:2]-goal)),
                                     in_target=bool(metrics[color+"_in_target"]))
                stage_events.setdefault(arm, {})[name] = event
            if self.task == "stack" and phase and phase[1] == 5 and phase[2] == phase[3]-1:
                before_release = dict(offset_m=float(metrics["center_offset_m"]), supported=bool(metrics["stack_supported"]))
            if terminal or truncated or failure:
                next_decision = None
                if truncated and not absorbing and decisions.pending is not None:
                    next_decision = self.policy.prepare(self.observation(state, case))
                decisions.close(None if next_decision is None else next_decision.window,
                                bootstrap=not absorbing)
                feedback_row = {}
                if getattr(self, "feedback", None):
                    from embodied_project.strategies.metric_contact.feedback import diagnostics
                    feedback_row["stage_feedback"] = diagnostics(self.policy)
                return decisions.rows, dict(seed=seed, action_seed=action_seed, steps=steps, partial=False,
                    **feedback_row,
                    decisions=sum(skills.values()), decisions_by_skill=dict(skills), decisions_by_arm_skill=dict(arm_skills),
                    decisions_by_phase=dict(decision_phases), physical_steps_by_phase=dict(physical_phases),
                    last_decision_step=last_decision_step, last_decision_phase=last_decision_phase,
                    last_decision_to_end_steps=steps-last_decision_step+1 if last_decision_step is not None else None,
                    action_contract=self.format,
                    clipped_joint_commands=clipped_axes, planner_rejection=self.policy.diagnostics.get("rejection"),
                    neural_rgb_updates=self.policy.diagnostics["neural_rgb_updates"], transitions=len(decisions.rows),
                    censored=decisions.censored, success=bool(metrics["success"]), terminated=bool(terminal or failure),
                    truncated=bool(truncated), control_exhausted=bool(exhausted), peak_red_m=peak,
                    supported=bool(metrics.get("stack_supported", False)), center_offset_m=metrics.get("center_offset_m"),
                    handoff_m=handoff, handoff_held=held, before_release=before_release,
                    shaped_return=total, stochastic=stochastic, actor_version=version,
                    **(dict(retries_by_arm=dict(clock.retries), superseded_grasps=superseded) if superseded else {}),
                    **(dict(stage_events=stage_events, final_transition_steps=decisions.rows[-1][-1] if decisions.rows else None,
                            final_bootstrap_discount=decisions.rows[-1][-2] if decisions.rows else None,
                            final_red_in_target=bool(metrics.get("red_in_target", False)),
                            final_green_in_target=bool(metrics.get("green_in_target", False)),
                            final_stable=metrics.get("stable"), final_robot_contact=metrics.get("robot_contact"),
                            course_limit_absorbed=bool(truncated)) if metric else {}),
                    **(dict(close_to_lift=lift.close, lift_handoff=lift.handoff, lift_end=lift.end)
                       if lift is not None else {}))


def _initialize(*args):
    global _worker
    _worker = EpisodeSampler(*args)
    Finalize(_worker, _worker.env.close, exitpriority=10)


def _episode(job):
    return _worker.collect(job)


class Collectors:
    def __init__(self, workers, root, meta, device, gamma, noise, shaping_weight, stop_file):
        self.pool = ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_initialize,
            initargs=(root, meta, device, gamma, noise, shaping_weight, stop_file))

    def collect(self, *jobs):
        return list(self.pool.map(_episode, jobs))

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
