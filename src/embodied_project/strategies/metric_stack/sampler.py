"""Full Stack physics episodes. Only learned four-axis placement decisions enter replay."""

from multiprocessing.util import Finalize
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import torch

from embodied_project.conventions import ARM_INDEX
from embodied_project.sim.scenarios import make_environment
from embodied_project.strategies.control.contract import Contract
from embodied_project.strategies.control.simulation import shaped_reward
from embodied_project.strategies.hybrid.training import HANDOFF_FRAMES, HANDOFF_M, PAD_LINKS
from embodied_project.strategies.metric_contact import feedback as stage_control
from embodied_project.strategies.metric_contact.evaluate import AuditSampler
from embodied_project.strategies.metric_contact.stack_place_probe import branch_snapshot, observation as camera_reading
from embodied_project.strategies.neural_contact.sampler import Decisions, contacting_pads
from . import policy


RIGHT = ARM_INDEX["right"]


def prefix_feedback(feedback):
    active = stage_control.settings("stack",feedback,precision=True)
    return {k:v for k,v in active.items() if k in ("adaptive_hover","guarded_stages","verify_grasp")}


def original_policy(fine, root, feedback, retry_monitor_sha256=None):
    # The fine wrapper owns its grasp monitor. Its raw prefix has the same weights but no monitor.
    active = prefix_feedback(feedback)
    pin = retry_monitor_sha256 or (getattr(fine,"monitor_sha256",None) if active.get("verify_grasp") else None)
    return stage_control.apply(fine.prefix,"stack",root,active,retry_monitor_sha256=pin)


def placement_geometry(sim):
    r, g = [cube.get_pose().to_transformation_matrix() for cube in (sim.red_cube, sim.green_cube)]
    half = sim.task_config.cube_half_size_m
    xy = float(np.linalg.norm(r[:2,3]-g[:2,3]))
    red_bottom = float(r[2,3]-half*np.abs(r[2,:3]).sum())
    gap = float(red_bottom-g[2,3]-half*np.abs(g[2,:3]).sum())
    return xy, gap, red_bottom


def alignment_potential(xy, gap):
    return float(np.exp(-np.hypot(xy/.015, gap/.010)))


class StackSampler(AuditSampler):
    """Reuse the original metric sampler's paired resets, camera processing and actuator process."""

    def __init__(self, root, meta, device, gamma, noise, shaping_weight, stop_file, *, observation_only=False):
        import sapien

        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        self.task, self.device = "stack", torch.device(device)
        self.actor = policy.LocalActor().to(self.device).eval()
        self.root, self.feedback = root, stage_control.settings("stack",meta.get("feedback"),precision=True)
        self.retry_monitor_sha256 = stage_control.recorded_retry_fingerprint(meta)
        self._original = None
        self.policy = policy.build_policy(root, self.actor, meta, device=device)
        self.contract = Contract.nominal(self.task)
        self.observation_only = observation_only
        self.env = make_environment(self.task,cameras=True,on_demand=True,reserve_rotation=not observation_only)
        sim = self.env.unwrapped
        self.mounts = {name:cam.local_pose for name,cam in sim.cameras.items()}
        self.physics = []
        for cube in (sim.red_cube,sim.green_cube):
            body = cube.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
            self.physics.append((body,body.mass,body.inertia.copy()))
        self.pads = {arm:{link.entity for link in robot.articulation.links if link.name in PAD_LINKS}
                     for arm,robot in sim.robots.items()}
        self.gamma, self.noise, self.shaping_weight = gamma, noise, shaping_weight
        self.stop_file = Path(stop_file) if stop_file else None
        self.version = None

    @torch.inference_mode()
    def collect(self, job, *, audit=False, original=False, action_sampler=None):
        version, weights, seed, action_seed, deadline, stochastic = job
        def interrupted():
            return monotonic() >= deadline or (self.stop_file is not None and self.stop_file.is_file())
        def partial(steps, count):
            return [], dict(seed=seed,steps=steps,decisions=count,partial=True)
        if interrupted():
            return partial(0,0)
        if original and (stochastic or not audit):
            raise ValueError("Original complete prefix control is a deterministic evaluation baseline")
        if action_sampler is not None and not stochastic:
            raise ValueError("A custom action sampler requires a stochastic rollout")
        if not original and self.version != version:
            self.actor.load_state_dict({k:torch.from_numpy(v) for k,v in weights.items()})
            self.version = version
        torch.manual_seed(action_seed)
        case, physics, state, metrics = self.reset(seed)
        active = self.policy
        if original:
            if self._original is None:
                self._original = original_policy(self.policy,self.root,self.feedback,self.retry_monitor_sha256)
            active = self._original
            active.reset()
        sim = self.env.unwrapped
        dec = Decisions(self.gamma)
        xy,gap,_ = placement_geometry(sim)
        potential = alignment_potential(xy,gap)
        steps = decisions = streak = 0
        lift_handoff = placement_handoff = last_action = first_support = None
        peak_two_pad_streak = 0
        total_reward = 0.
        prefix = dict(commands=[],snapshot=None) if audit else None
        while steps < sim.max_episode_steps:
            if steps % 8 == 0 and interrupted():
                return partial(steps,decisions)
            phase = active.planner.motion_phase if original or self.policy.mode == "prefix" else None
            previous_retries = getattr(active.planner, "grasp_retries", 0)
            if original:
                obs = camera_reading(self,state,case,active.required_cameras)
                decision = None
            else:
                obs = self.observation(state,case)
                decision = self.policy.prepare(obs)
            entering = decision is not None or (original and phase and phase[1:3]==(6,0))
            if placement_handoff is None and entering:
                fingers = contacting_pads(sim,sim.red_cube,self.pads["right"])
                placement_handoff = dict(step=steps+1, fingers=fingers, xy_m=xy, surface_gap_m=gap,
                    verified_loaded=bool(lift_handoff and lift_handoff["two_finger_held"] and fingers==2))
                if audit:
                    prefix["snapshot"] = branch_snapshot(sim,state)
            if decision is not None:
                if self.policy.control_exhausted:
                    raise ValueError("Placement returned a neural decision after entering scripted release")
                window = torch.as_tensor(decision.window,device=self.device,dtype=torch.float32).unsqueeze(0)
                if action_sampler is not None:
                    selected = action_sampler(self.actor, window)
                else:
                    selected = self.actor.sample(window)[0] if stochastic else self.actor(window)
                action = selected[0].cpu().numpy()
                command = self.policy.act(obs,action=action)
                executed = np.asarray(self.policy.last_action,dtype=np.float32)
                if (executed.shape!=(policy.ACTION_DIM,) or not np.isfinite(executed).all()
                        or not np.allclose(action,executed,atol=2e-6,rtol=0)):
                    raise ValueError("Actor's sampling distribution differs from the executed normalized placement action")
                dec.start(decision.window,executed)
                decisions += 1
                last_action = steps+1
            else:
                command = active(obs) if original else self.policy.act(obs)
                if audit and placement_handoff is None:
                    prefix["commands"].append(np.array(command[RIGHT],copy=True))
            if getattr(active.planner, "grasp_retries", 0) != previous_retries:
                phase = None
                lift_handoff, streak = None, 0
            state, reward, done, limit, metrics = physics.step(command)
            steps += 1
            xy,gap,bottom = placement_geometry(sim)
            following = alignment_potential(xy,gap)
            failure = active.diagnostics.get("control_failure")
            end = bool(done or limit or failure)
            step_reward = shaped_reward(reward,potential,following,self.gamma,end,self.shaping_weight)
            dec.step(step_reward)
            total_reward += step_reward
            potential = following
            if phase and phase[1] == 3:
                if phase[2]==0:
                    streak = 0
                fingers = contacting_pads(sim,sim.red_cube,self.pads["right"])
                streak = streak+1 if fingers == 2 and bottom >= HANDOFF_M else 0
                peak_two_pad_streak = max(peak_two_pad_streak,streak)
                if phase[2]+1 == phase[3] or end:
                    lift_handoff = dict(step=steps,fingers=fingers,bottom_m=bottom,two_finger_held=streak>=HANDOFF_FRAMES)
            if metrics["stack_supported"] and first_support is None:
                first_support = steps
            if end:
                dec.close(None,bootstrap=False)
                if len(dec.rows)!=decisions or dec.censored:
                    raise ValueError("A completed placement action lost its physical successor or return")
                final = dec.rows[-1] if dec.rows else None
                if final is not None and (final[-2] != 0 or final[-1] != steps-last_action+1):
                    raise ValueError("The final local decision did not span the complete scripted tail")
                row = dict(seed=seed,strength=(0.,.55,1.)[seed%3],actuator_seed=case.actuator_seed,action_seed=action_seed,
                    actor_version=version,stochastic=stochastic,steps=steps,decisions=decisions,partial=False,
                    success=bool(metrics["success"]),terminated=bool(done or failure),course_timeout=bool(limit),lift_handoff=lift_handoff,
                    peak_two_pad_lift_streak=peak_two_pad_streak,placement_handoff=placement_handoff,
                    first_refinement=None if original else placement_handoff,last_decision_step=last_action,
                    original_phase6=original,original_neural_actions=active.diagnostics.get("neural_actions") if original else None,
                    release_started=placement_handoff is not None if original else bool(self.policy.release_started),
                    forced_release=bool(self.policy.forced_release),
                    release_by_vote=bool(self.policy.opened_by_vote),first_support_step=first_support,
                    final_supported=bool(metrics["stack_supported"]),final_robot_contact=bool(metrics["robot_contact"]),
                    final_stable=bool(metrics["stable"]),final_xy_m=xy,final_gap_m=gap,shaped_return=total_reward,
                    final_transition_steps=final[-1] if final else None,final_transition_reward=final[2] if final else None,
                    final_bootstrap=final[-2] if final else None,
                    course_reward_credit_to_last_action=float(self.gamma**(final[-1]-1)*reward) if final else None,
                    rejection=active.diagnostics.get("rejection"))
                feedback = getattr(self, "feedback", None)
                enabled = prefix_feedback(feedback) if original else feedback
                if enabled:
                    row["stage_feedback"] = stage_control.diagnostics(active)
                if audit:
                    row.update(condition=self.condition, prefix=prefix)
                return dec.rows,row
        raise RuntimeError("Stack passed its course horizon without a terminal result")


def initialize(*args):
    global _sampler
    _sampler = StackSampler(*args)
    Finalize(_sampler, _sampler.env.close, exitpriority=10)


def collect(job):
    return _sampler.collect(job)
