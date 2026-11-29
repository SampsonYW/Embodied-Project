"""Metric RGB observations and bounded local corrections to the tabletop planner."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import feedback as stage_control

import numpy as np
import torch

from embodied_project.conventions import ARM_INDEX, ARM_NAMES, JOINT_NAMES
from embodied_project.perception.board import align_front
from embodied_project.perception.cube import cube_pose
from embodied_project.perception.estimators import PlanarPose, PoseUnavailable
from embodied_project.policy.artifacts import digest
from embodied_project.rig import CUBE_HALF_SIZE_M
from embodied_project.strategies.control.recurrent import select_device
from embodied_project.strategies.hybrid.policy import LearnedMasks
from embodied_project.strategies.neural_contact import local_policy as rgb_local
from embodied_project.strategies.neural_contact.model import FRAME_SIZE, HISTORY, TASKS, _joint, _load_typed_actor, window
from embodied_project.strategies.neural_contact.policy import detector_path as _bundle_path
from embodied_project.strategies.tabletop.policy import make_policy
from embodied_project.strategies.tabletop.residual import Residual
from embodied_project.workspace import PROJECT_ROOT
from . import FORMAT


PHASES = rgb_local.PHASES
PHASE_NAMES = rgb_local.PHASE_NAMES
LOCAL_LIMITS = LIMITS_RAD = rgb_local.LOCAL_LIMITS
encode_action = rgb_local.encode_action
decode_action = rgb_local.decode_action
Decision = rgb_local.Decision
COLORS = ("red", "green")


class LocalActor(rgb_local.LocalActor):
    """A fresh deterministic head issues zero residual for every metric input."""


ContactActor = LocalActor


def frame(objects, measured, nominal, waypoint, entry, task, arm, phase, tick):
    """Encode available measurements only. None planner features mark unpaired real demonstrations."""
    if task not in TASKS or arm not in ARM_NAMES or phase not in PHASES or tick < 0:
        raise ValueError("Unknown metric contact phase, task, arm, or clock")
    if (nominal is None) != (waypoint is None):
        raise ValueError("Expected both nominal and waypoint, or neither")
    q, origin = _joint(measured), _joint(entry)
    if q.shape != (6,) or origin.shape != (6,):
        raise ValueError("Expected one measured arm and its phase-entry posture")
    result = np.zeros(FRAME_SIZE, dtype=np.float32)
    for i, color in enumerate(COLORS):
        if color not in objects:
            continue
        xy, relative, prob = objects[color]
        xy, relative = np.asarray(xy), np.asarray(relative)
        available = np.isfinite(xy).all()
        if (xy.shape != (2,) or relative.shape != (3,) or not (available or np.isnan(xy).all())
                or not np.isfinite(relative).all() or not 0 <= prob <= 1):
            raise ValueError(f"Invalid metric camera output for {color}")
        offset = 6*i
        if available:
            result[offset:offset+2] = xy / .25
            result[12+i] = 1.
        result[offset+2:offset+5] = np.clip(relative / .10, -4., 4.) * prob
        result[offset+5] = prob
    result[14:20] = q / np.pi
    if nominal is not None:
        result[20:26] = np.clip((_joint(nominal) - q) / LOCAL_LIMITS, -4., 4.)
        result[26:32] = np.clip((_joint(waypoint) - _joint(nominal)) / .5, -4., 4.)
        result[47] = 1.
    result[32:38] = np.clip((q - origin) / .5, -4., 4.)
    result[38+PHASES.index(phase)] = 1.
    result[42] = float(arm == "left")
    result[43+TASKS.index(task)] = 1.
    result[46] = tick / 50.
    return result


class MetricPoseEstimator:
    """Use metric XY and take yaw from each sufficiently complete learned silhouette."""
    cameras = ("front",)

    def __init__(self, sensor):
        self.sensor = sensor
        self.masks = LearnedMasks(sensor.outline_detector)

    def estimate(self, observation, objects, diagnostics):
        image = observation["images"]["front"]
        positions = self.sensor.estimate_xy(image, objects)
        for color in objects:
            if np.asarray(positions[color]).shape == (2,) and np.isnan(positions[color]).all():
                diagnostics["front_withheld"] = color
                raise PoseUnavailable(f"Front camera could not localize {color}")
        aligned, correlation = align_front(image)
        masks = self.masks(aligned)
        diagnostics.update(board_aligned=correlation is not None, board_correlation=correlation)
        result = {}
        for color in objects:
            xy = np.asarray(positions[color], dtype=float)
            if xy.shape != (2,) or not np.isfinite(xy).all():
                raise ValueError(f"Invalid metric front prediction for {color}")
            try:
                _, proposed, score = cube_pose(aligned, CUBE_HALF_SIZE_M, color=color,
                                              segment=lambda _, name: masks[name])
            except ValueError:
                proposed, score = 0., 0.
            has_heading = bool(score >= .48 and np.isfinite(proposed))
            heading = float(proposed) if has_heading else 0.
            diagnostics.update({color+"_xy_m": xy.tolist(), color+"_heading_deg": heading,
                                color+"_outline_iou": float(score), color+"_heading_fallback": not has_heading})
            result[color] = PlanarPose(xy, np.deg2rad(heading))
        return result


class MetricPolicy(rgb_local.LocalPolicy):
    def __init__(self, planner, sensor, actor, task, camera_stride=2):
        self.sensor = sensor
        self.pickup_guard = None
        super().__init__(planner, sensor, actor, task, camera_stride=camera_stride)

    def reset(self):
        super().reset()
        self.last_issued = None
        if self.pickup_guard is not None:
            self.pickup_guard.reset()
            self.last_motion_phase = None

    @property
    def required_cameras(self):
        names = super().required_cameras
        if self.pickup_guard is None:
            return names
        return tuple(dict.fromkeys((*names, *self.pickup_guard.cameras(self.planner.motion_phase))))

    def prepare(self, obs):
        if obs is self._observation:
            return self._decision
        if self._observation is not None:
            raise ValueError("Consume the prepared metric decision before advancing")
        if self.pickup_guard is not None:
            hold = self.pickup_guard.advance(self.planner, self.sensor, obs)
            self.last_motion_phase = self.planner.motion_phase
            self.diagnostics[self.task + "_grasp"] = self.pickup_guard.report
            if hold:
                self._observation, self._decision = obs, None
                self.last_nominal = self.last_issued.copy()
                return None
        phase = self.planner.motion_phase
        self.last_nominal = np.array(self.planner(obs), copy=True)
        if (self.pickup_guard is not None and phase and phase[1] in PHASES
                and getattr(self.planner, "sort_recovery_command", False)):
            actual = self.planner.motion_phase
            self.last_motion_phase = (actual[0],actual[1],max(actual[2]-1,0),actual[3]) if actual else None
            phase = None
        self.diagnostics.update(self.planner.diagnostics)
        self._decision = None
        if phase and phase[1] in PHASES and "rejection" not in self.planner.diagnostics:
            arm, stage, tick, _ = phase
            q = np.asarray(obs["joint_position"][ARM_INDEX[arm]], dtype=np.float32).copy()
            nominal = self.last_nominal[ARM_INDEX[arm]].copy()
            waypoint = np.array(self.planner.target, copy=True)
            first = self.active != (arm, stage)
            if first:
                self.active = (arm, stage)
                self.frames.clear()
                self.entry = q.copy()
            if first or tick % self.camera_stride == 0:
                self._objects = self.sensor.measure(obs["images"]["front"], obs["images"][arm+"_wrist"], q, arm)
                self.diagnostics["neural_rgb_updates"] += 1
            self.frames.append(frame(self._objects, q, nominal, waypoint, self.entry, self.task, arm, stage, tick))
            self._decision = Decision(window(self.frames), q, nominal, waypoint, arm, stage,
                                      "pick" if stage <= 2 else "place", tick)
        else:
            self.active = None
            self.frames.clear()
        self._observation = obs
        return self._decision

    def act(self, obs, action=None):
        command = super().act(obs, action)
        decision = self.last_decision
        if decision and decision.phase == 2 and getattr(self.planner, "guarded_stages", False):
            self.planner.close_jaw = float(command[ARM_INDEX[decision.arm], 5])
        if self.pickup_guard is not None:
            self.last_issued = command.copy()
        return command


def _schema():
    return dict(action_contract=FORMAT, history=HISTORY, frame_size=FRAME_SIZE, fusion=128, gru=256,
                colors=list(COLORS), phases=list(PHASES), tasks=list(TASKS), joint_order=list(JOINT_NAMES),
                limits_rad=LOCAL_LIMITS.tolist(), action="nominal + bounded joint residual in radians",
                reset_history="on arm or phase change", camera_clock="from the start of each local phase",
                features=["per color: world XY/.25m, clipped wrist relative XYZ/.10m times visibility, visibility",
                          "two color-presence flags", "measured q/pi", "(nominal-q)/limits", "(waypoint-nominal)/.5rad",
                          "(q-phase_entry)/.5rad", "phase one-hot", "left arm flag", "task one-hot", "tick/50",
                          "planner available"], front_pose="metric XY, learned silhouette yaw or zero radians")


def save_actor(path, actor, *, task, vision, vision_sha256, stage, parent_sha256=None,
               planner_sha256=None, camera_stride=2, feedback=None, retry_monitor_sha256=None):
    from .sort_right_policy import ROUTED_STAGE, SortRightActor
    if not isinstance(actor, LocalActor) or task not in TASKS or not stage or camera_stride < 1:
        raise ValueError("Invalid metric actor or checkpoint metadata")
    data = dict(format=FORMAT, action_contract=FORMAT, schema=_schema(), task=task, stage=stage,
                vision=str(vision), vision_sha256=vision_sha256, bundle=str(vision), bundle_sha256=vision_sha256,
                parent_sha256=parent_sha256, planner_sha256=planner_sha256, camera_stride=camera_stride,
                actor=actor.state_dict())
    if isinstance(actor, SortRightActor) or stage == ROUTED_STAGE:
        if task != "sort" or stage != ROUTED_STAGE or not isinstance(actor, SortRightActor) or not parent_sha256:
            raise ValueError("Sort right-arm publication requires both embedded actors and their source BC")
        data.update(actor.routing_receipt(parent_sha256))
    controls=stage_control.control_fields(task,{},feedback,retry_monitor_sha256=retry_monitor_sha256)
    if controls["feedback"]:
        data.update(controls)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as stream:
        pending = Path(stream.name)
    try:
        torch.save(data, pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    return path


def load_actor(path, *, task=None, device="cpu", vision_sha256=None):
    from .sort_right_policy import ROUTED_STAGE, SortRightActor
    actor, meta = _load_typed_actor(path, LocalActor, FORMAT, _schema(), task=task, device=device,
                                    vision_sha256=vision_sha256,
                                    actor_selector=lambda d: SortRightActor if d.get("stage") == ROUTED_STAGE else LocalActor)
    if isinstance(actor, SortRightActor) and (meta["task"] != "sort" or not meta.get("parent_sha256")
            or any(meta.get(k) != v for k,v in actor.routing_receipt(meta["parent_sha256"]).items())):
        raise ValueError("Embedded Sort arm weights or routing receipt changed")
    if meta["vision"] != meta.get("bundle") or meta["vision_sha256"] != meta.get("bundle_sha256"):
        raise ValueError("Metric actor has inconsistent sensor bundle metadata")
    stage_control.recorded_retry_fingerprint(meta)
    return actor, meta


def detector_path(root, meta, override=None):
    return _bundle_path(root, meta, override)


def build_policy(root, task, actor, vision, device="cpu", camera_stride=2, *, feedback=None, retry_monitor_sha256=None):
    from .vision import MetricSensor
    if not isinstance(actor, LocalActor):
        raise ValueError("Metric contact deployment requires its typed residual actor")
    root = Path(root)
    sensor = MetricSensor(root, vision, device=str(select_device(str(device))))
    if sensor.task != task:
        raise ValueError("Metric sensor bundle belongs to a different task")
    residual = Residual.load(root / f"configs/policies/{task}.json", task)
    planner = make_policy(task, residual, MetricPoseEstimator(sensor))
    policy = MetricPolicy(planner, sensor, actor.to(select_device(str(device))).eval(), task, camera_stride)
    return stage_control.apply(policy, task, root, feedback, retry_monitor_sha256=retry_monitor_sha256)


def load_policy(root, path, *, device="cpu", task=None, vision=None, feedback=None, retry_monitor_sha256=None):
    root = Path(root)
    actor, meta = load_actor(root / path, task=task, device=device)
    planner = root / f"configs/policies/{meta['task']}.json"
    if digest(planner) != meta["planner_sha256"]:
        raise ValueError("Metric actor's coarse planner fingerprint has changed")
    controls=stage_control.control_fields(meta["task"],meta,feedback,retry_monitor_sha256=retry_monitor_sha256)
    return build_policy(root, meta["task"], actor, detector_path(root, meta, vision), device, meta["camera_stride"],**controls)


def main():
    from .vision import MetricSensor
    from embodied_project.strategies.neural_contact.local_imitation import source_location
    parser = argparse.ArgumentParser(description="Write the deterministic zero-residual metric nominal policy")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--bundle", "--vision", dest="bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--camera-stride", type=int, default=2)
    parser.add_argument("--seed", type=int, default=419)
    args = parser.parse_args()
    root = args.root.resolve()
    path, reference = source_location(root, args.bundle)
    sensor = MetricSensor(root, path, device="cpu")
    if sensor.task != args.task:
        raise ValueError("The sensor bundle does not match the requested task")
    torch.manual_seed(args.seed)
    out = root / args.output
    save_actor(out, LocalActor(), task=args.task, stage="metric_nominal", vision=reference,
               vision_sha256=sensor.bundle_sha256, planner_sha256=digest(root/f"configs/policies/{args.task}.json"),
               camera_stride=args.camera_stride)
    print(f"{out}  {digest(out)}", flush=True)


if __name__ == "__main__":
    main()
