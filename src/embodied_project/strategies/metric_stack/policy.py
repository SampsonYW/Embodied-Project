"""Deployable RGB/q-only Stack precision policy and its bounded motion executor."""

from collections import deque
from dataclasses import dataclass
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import nn

from embodied_project.conventions import ARM_INDEX
from embodied_project.policy.artifacts import digest
from embodied_project.policy.observations import camera_observation
from embodied_project.strategies.control.contract import history_window
from embodied_project.strategies.control.recurrent import sample_action, select_device
from embodied_project.strategies.hybrid.sim_teacher import translated_command
from embodied_project.strategies.metric_contact import policy as coarse
from embodied_project.strategies.metric_contact import feedback as stage_control
from embodied_project.strategies.metric_contact.gripper_geometry import attachment_in_gripper
from embodied_project.strategies.metric_contact.stack_alignment_vision import READY_GAP_M, READY_XY_M
from embodied_project.strategies.tabletop.acquisition import SETTLE_TICKS
from embodied_project.strategies.tabletop.geometry import kinematics
from embodied_project.strategies.tabletop.prior import PAD
from . import FORMAT
from .post_place import PostPlacement


HISTORY, FRAME_SIZE, ACTION_DIM = 4, 48, 4
STEP_M, RADIUS_M = .002, .035
MIN_TICKS, MAX_TICKS, VOTES, OPEN_TICKS = 8, 40, 3, 30
RIGHT = ARM_INDEX["right"]
CAMERAS = ("front", "right_wrist")
CHECK_TICKS = 4
RECENTER_TICKS = int(np.ceil(RADIUS_M / STEP_M)) + CHECK_TICKS
SCHEMA = dict(history=HISTORY, frame_size=FRAME_SIZE, action_dim=ACTION_DIM, step_m=STEP_M,
              radius_m=RADIUS_M, align_ticks=[MIN_TICKS, MAX_TICKS], consecutive_ready=VOTES,
              release_threshold=.5, open_ticks=OPEN_TICKS, raw_observation_xy="red minus green in world metres",
              actions="world XYZ metres per control step, then release vote; first three axes in unit ball",
              roll_in="frozen metric_contact Stack through last phase 5 action", observation_clock="every align tick",
              features=["estimated red-green world XY/.02, red-bottom/green-top gap/.02, ready probability",
                        "wrist visibility red/green, remembered rigid-link red attachment versus nominal/.03, valid, age/50",
                        "front red-green XY/.025, wrist red-green XYZ/.03", "q/pi, (q-entry)/.5, (command-q)/joint limits",
                        "commanded point travel/.035, change in estimated separation/.005, measured point travel/.035",
                        "align tick/40, consecutive vote fraction, measured point velocity/.002"])


def project_cube(x):
    """Smooth almost everywhere bijection from an open cube to an open XYZ unit ball."""
    xyz = x[..., :3]
    norm = torch.linalg.vector_norm(xyz, dim=-1, keepdim=True)
    scale = torch.where(norm > 1e-12, xyz.abs().amax(dim=-1,keepdim=True)/norm.clamp_min(1e-12), torch.ones_like(norm))
    return torch.cat((xyz*scale,x[...,3:]),dim=-1), 3*scale.squeeze(-1).log()


class LocalActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.fusion = nn.Sequential(nn.Linear(FRAME_SIZE,128),nn.LayerNorm(128),nn.SiLU())
        self.memory = nn.GRU(128,128,batch_first=True)
        self.mean = nn.Linear(128,ACTION_DIM)
        self.log_std = nn.Linear(128,ACTION_DIM)
        nn.init.zeros_(self.mean.weight)
        nn.init.zeros_(self.mean.bias)
        nn.init.zeros_(self.log_std.weight)
        nn.init.constant_(self.log_std.bias,-2.)

    def distribution(self, windows):
        if windows.ndim != 3 or windows.shape[1:] != (HISTORY,FRAME_SIZE):
            raise ValueError("Expected [batch,4,48] precision observations")
        _, hidden = self.memory(self.fusion(windows.float()))
        return self.mean(hidden[-1]), self.log_std(hidden[-1]).clamp(-5.,1.)

    def forward(self, windows):
        return project_cube(self.distribution(windows)[0].tanh())[0]

    def sample(self, windows):
        cube, logp = sample_action(*self.distribution(windows))
        action, logdet = project_cube(cube)
        return action, logp-logdet


class OutcomeActor(LocalActor):
    """Precision actor whose fourth action is a binary request to release."""

    def forward(self, windows):
        action = super().forward(windows)
        release = (action[:, 3:] > SCHEMA["release_threshold"]).to(action.dtype)
        return torch.cat((action[:, :3], 2 * release - 1), dim=1)

    def sample(self, windows):
        from .outcome_gradient import draw_action
        from torch.nn import functional as F
        from math import log

        action, latent, _, score = draw_action(self, windows)
        cube = latent.tanh()
        _, ball_logdet = project_cube(cube)
        tanh_logdet = (2 * (log(2) - latent - F.softplus(-2 * latent))).sum(dim=-1)
        return action, score - tanh_logdet - ball_logdet


def bound_action(raw):
    raw = np.asarray(raw,dtype=np.float32)
    if raw.shape != (ACTION_DIM,) or not np.isfinite(raw).all():
        raise ValueError("Expected one finite precision XYZ and release vote")
    action = np.clip(raw,-1.,1.)
    action[:3] /= max(1.,float(np.linalg.norm(action[:3])))
    return action


def point(command, attachment):
    pose = kinematics("right").gripper(command)
    return pose[:3,3]+pose[:3,:3]@attachment


def apply_increment(current, base, local, action):
    displacement = point(current,local)-point(base,local)
    desired = displacement + STEP_M*action[:3]
    endpoint = desired*min(1.,RADIUS_M/max(np.linalg.norm(desired),1e-12))
    move = endpoint-displacement
    move *= min(1.,STEP_M/max(np.linalg.norm(move),1e-12))
    return translated_command("right",current,local,move)


def alignment_action(red_minus_green_xy, gap, pending=None):
    """A bounded XYZ correction from a signed metric error, with optional motion lead."""
    xy = -np.asarray(red_minus_green_xy, dtype=float)
    desired_gap = .003 if np.linalg.norm(xy) > .01 else .0005
    step = .35 * np.r_[xy, desired_gap - gap]
    if pending is not None:
        step -= .25 * pending
    step /= max(STEP_M, np.linalg.norm(step))
    ready = np.linalg.norm(xy) <= READY_XY_M and abs(gap) <= READY_GAP_M
    return np.r_[step, 1. if ready else -1.].astype(np.float32)


def frame(sense, q, entry, previous_q, current, base, previous_signal, tick, votes):
    q = np.asarray(q,dtype=np.float32)
    rel = np.r_[sense.delta_xy_m,sense.gap_m]
    local = np.asarray(sense.attachment_local_m if sense.attachment_valid else PAD)
    raw = sense.metrics
    red, green = raw["red"], raw["green"]
    array = np.zeros(FRAME_SIZE,dtype=np.float32)
    array[:3] = rel/.02
    array[3:6] = (sense.ready_prob,sense.red_visible_prob,sense.green_visible_prob)
    array[6:9] = (local-PAD)/.03
    array[9:11] = (sense.attachment_valid,1. if sense.attachment_age < 0 else min(1.,sense.attachment_age/50.))
    front_delta = np.asarray(red[0])-green[0]
    front_available = np.isfinite(front_delta).all()
    if front_available:
        array[11:13] = front_delta/.025
    array[13:16] = (np.asarray(red[1])-green[1])/.03
    array[16:22] = q/np.pi
    array[22:28] = (q-entry)/.5
    array[28:34] = (current-q)/coarse.LOCAL_LIMITS
    array[34:37] = (point(current,local)-point(base,local))/RADIUS_M
    if previous_signal is not None:
        array[37:40] = (rel-previous_signal)/.005
    array[40:43] = (point(q,local)-point(entry,local))/RADIUS_M
    array[43:45] = (tick/MAX_TICKS,votes/VOTES)
    if previous_q is not None:
        array[45:48] = (point(q,local)-point(previous_q,local))/STEP_M
    if not np.isfinite(array).all():
        raise ValueError("Non-finite RGB alignment observation")
    array = np.clip(array,-6.,6.)
    if not front_available:
        # Outside the feature's clipped range. A true aligned pair must still encode (0, 0).
        array[11:13] = 7.
    return array,rel.copy(),local.copy()


@dataclass(frozen=True)
class Decision:
    window: np.ndarray
    measured: np.ndarray
    nominal: np.ndarray
    tick: int
    arm: str = "right"
    phase: int = 6
    skill: str = "place"


class ReleaseVerification:
    """Release a centered cube before moving the wrist and check the first opening frames for slip."""

    # Keep the original opening clock. A correction is at most one normal alignment step.
    LAST_CORRECTION_TICK = 5
    LAST_OBSERVATION_TICK = 7
    ENTRY_XY_M = .006
    MIN_OUTWARD_M = .0012
    MIN_VISIBLE = .75

    def __init__(self):
        self.anchor = self.last = self.local_point = self.shift = None
        self.rising = 0
        self.release_posture = None
        self.report = dict(eligible=False, triggered=False, intent=None, before_open=None,
                           trigger=None, next_observation=None, last_observation=None,
                           requested_xy_m=[0.,0.], applied_xy_m=[0.,0.], observed_ticks=0)

    @staticmethod
    def reading(sense, q, requested_jaw):
        xy = np.asarray(sense.delta_xy_m,dtype=float)
        raw = np.asarray(sense.base_delta_xy_m,dtype=float)
        local = attachment_in_gripper(sense.metrics["red"][1],q[5])
        distance = float(np.linalg.norm(local-sense.attachment_local_m)) if sense.attachment_valid else None
        near_held = (distance is not None and distance <= .008 and q[5]-requested_jaw >= .006)
        credible = bool(sense.learned and sense.source=="two_wrists" and
                        min(sense.red_visible_prob,sense.green_visible_prob)>=ReleaseVerification.MIN_VISIBLE)
        return dict(xy_m=xy.tolist(), xy_norm_m=float(np.linalg.norm(xy)), raw_xy_m=raw.tolist(),
                    gap_m=float(sense.gap_m), raw_gap_m=getattr(sense, "base_gap_m", None),
                    red_visible=float(sense.red_visible_prob),
                    green_visible=float(sense.green_visible_prob), ready_probability=float(sense.ready_prob),
                    source=sense.source, jaw_loading_rad=float(q[5]-requested_jaw),
                    attachment_error_m=distance, credible=credible, held_evidence=bool(near_held)),local

    def note_intent(self, sense, q, previous_jaw):
        self.report["intent"], _ = self.reading(sense,q,previous_jaw)

    def wants_frame(self, tick):
        return tick == 0 or (self.report["eligible"] and tick <= self.LAST_OBSERVATION_TICK)

    def observe(self, tick, sense, q, previous_jaw):
        # tick counts already-executed opening actions. Tick zero is after the final neural
        # alignment movement, before the first physical opening action.
        row,local = self.reading(sense,q,previous_jaw)
        row["completed_open_ticks"] = tick
        self.report["observed_ticks"] += 1
        self.report["last_observation"] = row
        if tick == 0:
            self.anchor = self.last = row
            self.local_point = local.copy()
            self.report["before_open"] = row
            intent = self.report["intent"]
            # Both intent and the following pre-opening view must say the cubes are nearly aligned.
            self.report["eligible"] = bool(intent and all(s["credible"] and s["held_evidence"] and
                s["xy_norm_m"] <= self.ENTRY_XY_M and np.linalg.norm(s["raw_xy_m"]) <= self.ENTRY_XY_M
                and abs(s["gap_m"]) <= .008 for s in (intent,row)))
            if self.report["eligible"]:
                self.release_posture = np.asarray(q[:5], dtype=float).copy()
                self.report["held_wrist_ticks"] = self.LAST_OBSERVATION_TICK
            return
        if self.shift is not None:
            if self.report["next_observation"] is None:
                self.report["next_observation"] = row
            return
        if not self.report["eligible"] or tick>self.LAST_CORRECTION_TICK:
            return
        reliable = (row["credible"] and row["held_evidence"] and abs(row["gap_m"]) <= .005
                    and np.linalg.norm(local-self.local_point) <= .004)
        if not reliable:
            # A gap in visibility cannot serve as evidence of two consecutive outward moves.
            self.last = None
            self.rising = 0
            return
        radial = row["xy_norm_m"]
        self.rising = self.rising+1 if self.last and radial-self.last["xy_norm_m"] >= .0002 else 0
        self.last = row
        drift = radial-self.anchor["xy_norm_m"]
        if self.rising<2 or drift<self.MIN_OUTWARD_M or radial<.0035:
            return
        outward = np.asarray(row["xy_m"])/radial
        raw_motion = np.asarray(row["raw_xy_m"])-self.anchor["raw_xy_m"]
        # Require change in the unfused two-wrist estimate to agree with the learned head.
        # Never move the full estimated miss: undo only the outward part actually observed.
        if np.dot(raw_motion,outward) < max(.0007,.5*np.linalg.norm(raw_motion)):
            return
        self.shift = np.r_[-outward*min(STEP_M,.8*drift),0.]
        self.report.update(triggered=True, trigger=row, requested_xy_m=self.shift[:2].tolist())

    def wrist_target(self, tick, original, endpoint):
        if self.release_posture is None:
            return original
        # Open at the measured release pose. Blend to the original retreat endpoint only
        # after the first opening frames, without extending the course clock.
        blend = max(0., (tick - self.LAST_OBSERVATION_TICK) / (OPEN_TICKS - self.LAST_OBSERVATION_TICK))
        return self.release_posture + blend * (endpoint - self.release_posture)

    def correct(self, baseline):
        if self.shift is None:
            return baseline
        # Apply the one fixed offset to every original release target without accumulating it.
        changed = translated_command("right",baseline,self.local_point,self.shift)
        if self.report["trigger"]["completed_open_ticks"]+1 == self.report["observed_ticks"]:
            self.report["applied_xy_m"] = (point(changed,self.local_point)-point(baseline,self.local_point))[:2].tolist()
        return changed


class StackPolicy:
    def __init__(self, prefix, observer, actor):
        self.prefix, self.planner, self.observer, self.actor = prefix,prefix.planner,observer,actor
        self.override = None
        self.verify_placement = False
        self.recenter_after_release = False
        self.reset()

    def reset(self):
        self.prefix.reset()
        self.observer.reset()
        self.mode = "prefix"
        self.clock = self.local_steps = self.votes = self.release_step = 0
        self.release_started = self.forced_release = self.opened_by_vote = False
        self.current = self.base = self.entry = self.endpoint = self.open_start = None
        self.previous_q = self.previous_signal = self.sensed = self.attachment = None
        self.entry_wait = self.check_ticks = self.support_views = self.settle_ticks = self.recenter_ticks = 0
        self.release_verification = ReleaseVerification()
        self.post_placement = PostPlacement()
        self.frames = deque(maxlen=HISTORY)
        self._observation = self._decision = self.last_action = self.last_decision = None
        self.diagnostics = dict(neural_actions=0,prefix_actions=0,neural_rgb_updates=0)

    @property
    def control_exhausted(self):
        return self.mode in ("recenter","release","post_place","hold","aborted") or (self.mode=="prefix" and self.planner.rejected)

    def sampling_phase(self):
        if self.mode == "post_place":
            return 8,self.post_placement.tick
        if self.mode in ("align", "release_check", "recenter"):
            return 6,self.local_steps
        if self.mode == "release" and self.verify_placement:
            return 7,self.release_step
        p = self.planner.motion_phase if self.mode == "prefix" else None
        return (p[1],p[2]) if p else (7,0)

    def _wants_sensor(self):
        if self.mode == "post_place":
            return self.post_placement.wants_frame
        if self.mode == "release" and self.verify_placement:
            return self.release_verification.wants_frame(self.release_step)
        phase,tick = self.sampling_phase()
        return phase==6 or (phase in (2,3,4,5) and tick%2==0)

    def _held_at_entry(self, q):
        sense = self.sensed
        relative = sense.metrics["red"][1]
        attachment = attachment_in_gripper(relative, q[5])
        return (sense.attachment_valid and sense.red_visible_prob >= .75 and
                np.linalg.norm(relative) <= .030 and np.linalg.norm(attachment - sense.attachment_local_m) <= .019)

    def _observed_alignment(self):
        sense = self.sensed
        return (sense.source == "two_wrists" and min(sense.red_visible_prob, sense.green_visible_prob) >= .75
                and np.linalg.norm(sense.delta_xy_m) <= READY_XY_M and abs(sense.gap_m) <= READY_GAP_M
                and np.linalg.norm(sense.base_delta_xy_m) <= .012 and abs(sense.base_gap_m) <= .010)

    def _can_recenter(self, q):
        sense = self.sensed
        return (self._held_at_entry(q) and sense.source == "two_wrists" and sense.green_visible_prob >= .75
                and np.linalg.norm(sense.delta_xy_m) <= RADIUS_M and abs(sense.gap_m) <= RADIUS_M
                and np.linalg.norm(sense.delta_xy_m - sense.base_delta_xy_m) <= .012
                and abs(sense.gap_m - sense.base_gap_m) <= .010)

    def _abort(self, reason):
        self.mode = "aborted"
        self.diagnostics["control_failure"] = reason

    def _begin_release(self, voted, q, jaw, *, confirmation=None):
        self.opened_by_vote = voted
        self.forced_release = not voted and confirmation is None
        self.mode, self.release_started, self.open_start = "release", True, self.current.copy()
        self.diagnostics.update(opened_by_vote=voted, forced_release=self.forced_release)
        if confirmation is not None:
            self.diagnostics["placement_guard"].update(release_reason=confirmation, aligned_views=self.support_views)
        if self.verify_placement:
            self.release_verification.note_intent(self.sensed, q, jaw)
            self.diagnostics["release_verification"] = self.release_verification.report

    @property
    def required_cameras(self):
        names = self.prefix.required_cameras if self.mode=="prefix" else ()
        return tuple(dict.fromkeys((*names,*CAMERAS))) if self._wants_sensor() else names

    def prepare(self, obs):
        if obs is self._observation:
            return self._decision
        if self._observation is not None:
            raise ValueError("Consume the current placement decision before advancing")
        self._observation = obs
        self._decision = None
        phase,tick = self.sampling_phase()
        q = np.asarray(obs["joint_position"][RIGHT],dtype=np.float32).copy()
        if self._wants_sensor():
            images = obs["images"]
            self.sensed = self.observer.observe(images["front"],images["right_wrist"],q,phase,tick,step=self.clock)
            self.diagnostics["neural_rgb_updates"] += 1
            if self.mode == "release" and self.verify_placement:
                self.release_verification.observe(self.release_step,self.sensed,q,self.current[RIGHT,5])
            elif self.mode == "post_place":
                self.post_placement.observe(self.sensed, q)
        if self.mode == "prefix":
            needed = self.prefix.required_cameras
            restricted = camera_observation(obs,{c:obs["images"][c] for c in needed})
            if phase!=6 or tick!=0:
                retries = getattr(self.planner, "grasp_retries", 0)
                self.current = np.array(self.prefix(restricted),copy=True)
                if retries != getattr(self.planner, "grasp_retries", 0):
                    self.observer.reset()
                    self.sensed = None
                self.diagnostics.update({k:v for k,v in self.prefix.diagnostics.items() if k not in ("neural_actions","neural_rgb_updates")})
                self.diagnostics["prefix_actions"] = int(self.prefix.diagnostics["neural_actions"])
                return None
            if getattr(self.planner, "guarded_stages", False) and not self._held_at_entry(q):
                self.entry_wait += 1
                self.diagnostics.setdefault("placement_guard", {})["entry_wait_ticks"] = self.entry_wait
                if self.entry_wait >= CHECK_TICKS:
                    self._abort("carry_lost_before_placement")
                return None
            nominal_first = self.planner(restricted)
            if self.planner.rejected or self.current is None:
                self.current = np.array(nominal_first,copy=True)
                self.diagnostics.update(self.planner.diagnostics)
                return None
            self.mode = "align"
            self.base, self.entry = self.current.copy(), q.copy()
            self.endpoint = np.asarray(self.planner.target).copy()
        if self.mode == "align":
            vector,self.previous_signal,self.attachment = frame(self.sensed,q,self.entry,self.previous_q,
                self.current[RIGHT],self.base[RIGHT],self.previous_signal,self.local_steps,self.votes)
            self.previous_q = q.copy()
            self.frames.append(vector)
            obs_window = np.stack(history_window(self.frames,HISTORY))
            self._decision = Decision(obs_window,q,self.current[RIGHT].copy(),self.local_steps)
        return self._decision

    def act(self, obs, action=None):
        decision = self.prepare(obs)
        self.last_action = None
        if decision:
            if action is None:
                if self.override is not None:
                    action = self.override(decision)
                else:
                    with torch.inference_mode():
                        inp = torch.as_tensor(decision.window[None],device=next(self.actor.parameters()).device)
                        action = self.actor(inp)[0].cpu().numpy()
            self.last_action = bound_action(action)
            self.current[RIGHT] = apply_increment(self.current[RIGHT],self.base[RIGHT],self.attachment,self.last_action)
            self.votes = self.votes+1 if self.last_action[3]>.5 else 0
            self.local_steps += 1
            self.diagnostics["neural_actions"] = self.local_steps
            voted = self.local_steps >= MIN_TICKS and self.votes >= VOTES
            if self.local_steps >= MAX_TICKS or voted:
                if not getattr(self.planner, "guarded_stages", False):
                    self._begin_release(voted, decision.measured, decision.nominal[5])
                else:
                    self.mode = "release_check"
                    self.check_ticks = self.support_views = 0
        elif action is not None:
            raise ValueError("Placement action submitted outside the precision phase")
        elif self.mode == "release_check":
            self.check_ticks += 1
            self.support_views = self.support_views + 1 if self._observed_alignment() else 0
            report = self.diagnostics.setdefault("placement_guard", {})
            report.update(check_ticks=self.check_ticks, aligned_views=self.support_views)
            if self.support_views >= 2:
                voted = self.votes >= VOTES
                self._begin_release(voted, obs["joint_position"][RIGHT], self.current[RIGHT, 5],
                                    confirmation="confirmed_vote" if voted else "observed_alignment_at_deadline")
            elif self.check_ticks >= CHECK_TICKS:
                if self._can_recenter(obs["joint_position"][RIGHT]):
                    self.mode = "recenter"
                elif self.local_steps >= MAX_TICKS:
                    self._abort("alignment_unconfirmed")
                else:
                    self.mode, self.votes = "align", 0
        elif self.mode == "recenter":
            q = obs["joint_position"][RIGHT]
            self.recenter_ticks += 1
            report = self.diagnostics["placement_guard"]
            report["recenter_ticks"] = self.recenter_ticks
            aligned = self._observed_alignment()
            self.support_views = self.support_views + 1 if aligned else 0
            if self.support_views >= 2:
                self._begin_release(False, q, self.current[RIGHT, 5], confirmation="observed_after_correction")
            elif self.recenter_ticks >= RECENTER_TICKS or not self._can_recenter(q):
                self._abort("alignment_unconfirmed")
            elif not aligned:
                sense = self.sensed
                # Increment the loaded drive target using the observed error. Resetting it to
                # measured joints would remove the servo deflection that supports the cube.
                correction = alignment_action(sense.delta_xy_m, sense.gap_m)
                self.current[RIGHT] = apply_increment(self.current[RIGHT], self.base[RIGHT], self.attachment, correction)
        elif self.mode == "release":
            self.release_step += 1
            clearance = getattr(self,"clear_release",None)
            if clearance is not None:
                self.current[RIGHT] = clearance.command(self,obs["joint_position"][RIGHT])
            else:
                f = min(self.release_step/OPEN_TICKS,1.)
                travel = self.endpoint[:5]-self.base[RIGHT,:5]
                wrist = self.open_start[RIGHT,:5] + f*travel
                if self.verify_placement:
                    wrist = self.release_verification.wrist_target(self.release_step,wrist,self.open_start[RIGHT,:5]+travel)
                self.current[RIGHT,:5] = wrist
                self.current[RIGHT,5] = self.open_start[RIGHT,5]+f*(self.endpoint[5]-self.open_start[RIGHT,5])
                self.current[RIGHT] = np.clip(self.current[RIGHT],*kinematics("right").limits)
                if self.verify_placement:
                    self.current[RIGHT] = self.release_verification.correct(self.current[RIGHT])
            if self.release_step==OPEN_TICKS:
                self.mode = "post_place" if self.recenter_after_release else "hold"
                if self.recenter_after_release:
                    self.diagnostics["post_placement"] = self.post_placement.report
        elif self.mode == "post_place":
            self.current[RIGHT] = self.post_placement.act(self.current[RIGHT], np.asarray(obs["joint_position"])[RIGHT], self.clock)
            if self.post_placement.phase == "done":
                self.mode = "hold"
        elif self.mode == "hold" and getattr(self.planner, "guarded_stages", False):
            self.settle_ticks += 1
            if self.settle_ticks >= SETTLE_TICKS:
                self._abort("motion_complete_without_success")
        self.clock += 1
        self.last_decision = decision
        self._observation = self._decision = None
        return self.current.copy()

    __call__ = act


def source_reference(root, path):
    root = Path(root).resolve()
    entry = Path(os.path.abspath(root/path))
    return entry.relative_to(root).as_posix() if entry.is_relative_to(root) else str(entry)


def source_path(root, meta, name):
    if name not in ("prefix","vision","alignment"):
        raise ValueError(f"Unknown precision policy dependency {name!r}")
    path, signature = meta.get(name),meta.get(name+"_sha256")
    if path is None and signature is None and name=="alignment":
        return None
    if not path or not signature:
        raise ValueError(f"Incomplete pinned precision dependency: {name}")
    full = Path(root)/path
    if not full.is_file() or digest(full)!=signature:
        raise ValueError(f"Precision dependency {name} is unavailable or changed: {full}")
    return full


def sources(root,prefix,alignment=None):
    root = Path(root).resolve()
    _, original = coarse.load_actor(root/prefix,task="stack")
    bundle = coarse.detector_path(root,original)
    return dict(task="stack", prefix=source_reference(root,prefix),prefix_sha256=digest(root/prefix),
                vision=source_reference(root,original["vision"] if (root/original["vision"]).is_file() else bundle),
                vision_sha256=original["vision_sha256"], alignment=source_reference(root,alignment) if alignment else None,
                alignment_sha256=digest(root/alignment) if alignment else None)


def save_actor(path,actor,*,prefix,prefix_sha256,vision,vision_sha256,stage,alignment=None,alignment_sha256=None,
               task="stack",parent_sha256=None,feedback=None,retry_monitor_sha256=None):
    if not isinstance(actor,LocalActor) or task!="stack" or not stage or bool(alignment)!=bool(alignment_sha256):
        raise ValueError("Invalid Stack precision checkpoint metadata")
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    data = dict(format=FORMAT,action_contract=FORMAT,schema=SCHEMA,task=task,stage=stage,prefix=str(prefix),
                prefix_sha256=prefix_sha256,vision=str(vision),vision_sha256=vision_sha256,
                alignment=None if alignment is None else str(alignment),alignment_sha256=alignment_sha256,
                parent_sha256=parent_sha256,actor=actor.state_dict())
    controls=stage_control.control_fields(task,{},feedback,precision=True,retry_monitor_sha256=retry_monitor_sha256)
    if controls["feedback"]:
        data.update(controls)
    with NamedTemporaryFile(dir=path.parent,suffix=".part",delete=False) as stream:
        pending = Path(stream.name)
    try:
        torch.save(data,pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    return path


def load_actor(path,*,task=None,device="cpu"):
    meta = torch.load(path,map_location="cpu",weights_only=True)
    if (meta.get("format")!=FORMAT or meta.get("action_contract")!=FORMAT or meta.get("schema")!=SCHEMA or
            meta.get("task")!="stack" or task not in (None,"stack") or not meta.get("prefix_sha256") or
            not meta.get("vision_sha256") or bool(meta.get("alignment"))!=bool(meta.get("alignment_sha256"))):
        raise ValueError("Incompatible Stack precision checkpoint")
    stage_control.recorded_retry_fingerprint(meta)
    actor = OutcomeActor() if meta["stage"] == "outcome_rloo" else LocalActor()
    actor.load_state_dict(meta.pop("actor"))
    if any(not torch.isfinite(p).all().item() for p in actor.parameters()):
        raise ValueError("Nonfinite precision actor parameters")
    return actor.to(select_device(str(device))).eval(),meta


def wrap_prefix(prefix, actor, alignment=None):
    from embodied_project.strategies.metric_contact.stack_alignment_vision import StackAlignmentObserver
    prefix.actor.requires_grad_(False).eval()
    return StackPolicy(prefix,StackAlignmentObserver(prefix.sensor,alignment),actor)


def build_policy(root,actor,meta,device="cpu",*,feedback=None,retry_monitor_sha256=None):
    root = Path(root)
    prefix = source_path(root,meta,"prefix")
    bundle = source_path(root,meta,"vision")
    alignment = source_path(root,meta,"alignment")
    student = coarse.load_policy(root,prefix,task="stack",vision=bundle,device=device,feedback={})
    policy = wrap_prefix(student,actor.to(select_device(str(device))).eval(),alignment)
    controls=stage_control.control_fields("stack",meta,feedback,precision=True,retry_monitor_sha256=retry_monitor_sha256)
    return stage_control.apply(policy,"stack",root,precision=True,**controls)


def load_policy(root,path,*,device="cpu",task="stack",feedback=None,retry_monitor_sha256=None):
    actor,meta = load_actor(Path(root)/path,task=task,device=device)
    return build_policy(root,actor,meta,device,feedback=feedback,retry_monitor_sha256=retry_monitor_sha256)
