"""Paired Stack release interventions. Only the explicitly named oracle reads simulated poses for control."""

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from embodied_project.conventions import ARM_INDEX, DEFAULT_ACTION_NOISE_STD_RAD
from embodied_project.perception.estimators import PlanarPose
from embodied_project.policy.artifacts import digest
from embodied_project.policy.observations import camera_observation
from embodied_project.sim.camera_effects import image_observation
from embodied_project.strategies.hybrid.sim_teacher import translated_command
from embodied_project.strategies.neural_contact import local_policy
from embodied_project.strategies.neural_contact.checkpoint import policy_module
from embodied_project.strategies.neural_contact.sampler import EpisodeSampler
from embodied_project.strategies.tabletop.geometry import kinematics
from embodied_project.strategies.tabletop.prior import PAD
from embodied_project.workspace import PROJECT_ROOT, write_json


DEFAULT_VISION = "outputs/structured-20m-20261127-RbVWpX/vision/vision.pt"
METHODS = ("reference", "slow", "slow_retract", "timing", "timing_retract", "oracle", "oracle_retract")
RIGHT = ARM_INDEX["right"]
CAMERAS = ("front", "right_wrist")


class IdealInitialXY:
    """Diagnostics-only initial XY override; preserve original outline rejection and yaw."""
    def __init__(self, original, sim):
        self.original, self.sim, self.cameras = original, sim, original.cameras

    def estimate(self, obs, objects, diagnostics):
        poses = self.original.estimate(obs, objects, diagnostics)
        for c in objects:
            xy = getattr(self.sim,c+"_cube").get_pose().p[:2].copy()
            poses[c] = PlanarPose(xy, poses[c].yaw_rad)
            diagnostics[c+"_xy_m"] = xy.tolist()
        return poses


def observation(sampler, state, case, cameras):
    images = sampler.env.unwrapped.capture_images(cameras) if cameras else {}
    return image_observation(camera_observation(state, images), case.optics)


def readings(sim, metrics, clock, tag, parts):
    poses = [cube.get_pose().to_transformation_matrix() for cube in (sim.red_cube, sim.green_cube)]
    red, green = poses
    xy = red[:2,3] - green[:2,3]
    half = sim.task_config.cube_half_size_m
    gap = (red[2,3]-half*np.abs(red[2,:3]).sum()) - (green[2,3]+half*np.abs(green[2,:3]).sum())
    touches = {"red": set(), "green": set()}
    scene_contacts = set()
    pairs = set()
    for contact in sim.scene.get_contacts():
        if not any(np.linalg.norm(p.impulse) > 1e-8 for p in contact.points):
            continue
        a, b = (body.entity for body in contact.bodies)
        for source, other in ((a,b),(b,a)):
            if source in parts:
                name = parts[source]
                other_name = parts.get(other,other.name)
                scene_contacts.add(tuple(sorted((name,other_name))))
                if other == sim.red_cube or other == sim.green_cube:
                    touches["red" if other == sim.red_cube else "green"].add(name)
        pairs.add(frozenset((a,b)))
    support = frozenset((sim.red_cube,sim.green_cube)) in pairs
    ground = frozenset((sim.green_cube,sim.tabletop.ground)) in pairs
    pads = len(touches["red"] & {"right/gripper_link","right/moving_jaw_so101_v1_link"})
    velocity = {c: dict(linear_m_s=np.asarray(body.linear_velocity).tolist(), angular_rad_s=np.asarray(body.angular_velocity).tolist())
                for c, body in (("red",sim.red_body),("green",sim.green_body))}
    center_gap = (red[2,3]-green[2,3])-2*half
    return dict(step=clock, stage=tag, red_xy_m=red[:2,3].tolist(), green_xy_m=green[:2,3].tolist(),
                xy_error_mm=(1000*xy).tolist(), xy_mm=float(np.linalg.norm(xy)*1000),
                center_height_error_mm=float(center_gap*1000), surface_gap_mm=float(gap*1000),
                red_green_contact=support, green_ground_contact=ground, stack_supported=bool(metrics["stack_supported"]),
                red_pad_count=pads, robot_object_contacts={k:sorted(v) for k,v in touches.items()},
                robot_scene_contacts=sorted(scene_contacts), robot_contact=bool(metrics["robot_contact"]),
                velocities=velocity, stable=bool(metrics["stable"]), official_streak=int(metrics["success_streak"]),
                official_success=bool(metrics["success"]))


class MetricReadout:
    """An RGB/q-only placement readout, also usable outside simulation."""
    cameras = CAMERAS

    def __init__(self, sensor):
        self.sensor = sensor
        self.attachment = None

    def read(self, obs):
        from .gripper_geometry import attachment_in_gripper
        q = obs["joint_position"][RIGHT]
        img = obs["images"]
        values = self.sensor.measure(img["front"],img["right_wrist"],q,"right")
        red_xy, red_rel, rp = values["red"]
        green_xy, green_rel, gp = values["green"]
        if rp >= .5:
            self.attachment = attachment_in_gripper(red_rel, q[5])
        # Subtracting two cube-to-pad displacements cancels their common pad midpoint.
        if min(rp,gp) >= .5:
            delta = kinematics("right").gripper(q)[:3,:3] @ (green_rel-red_rel)
            xy, gap, source = delta[:2], -float(delta[2])-.03, "two_wrists"
        else:
            xy, gap, source = green_xy-red_xy, None, "front_only"
        return xy, gap, PAD if self.attachment is None else self.attachment, source


class OracleReadout:
    """Diagnostic upper-bound input through the same servo interface."""
    cameras = ()

    def __init__(self, sim):
        self.sim = sim

    def read(self, obs):
        red, green = (c.get_pose().to_transformation_matrix() for c in (self.sim.red_cube,self.sim.green_cube))
        half = self.sim.task_config.cube_half_size_m
        gap = red[2,3]-half*np.abs(red[2,:3]).sum() - green[2,3]-half*np.abs(green[2,:3]).sum()
        tf = kinematics("right").gripper(obs["joint_position"][RIGHT])
        return green[:2,3]-red[:2,3], float(gap), tf[:3,:3].T@(red[:3,3]-tf[:3,3]), "oracle"


class Release:
    """Hold loaded posture, align, open slowly, and optionally retreat. No simulated state enters here."""
    def __init__(self, start, endpoint, provider, cfg, retreat):
        self.base, self.endpoint = start.copy(), np.asarray(endpoint).copy()
        self.current, self.provider, self.cfg, self.retreat = start.copy(), provider, cfg, retreat
        self.mode, self.tick, self.ready = "align", 0, 0
        self.local = PAD.copy()
        self.evidence = []

    @property
    def cameras(self):
        return self.provider.cameras if self.mode == "align" and self.provider is not None else ()

    def step(self, obs):
        self.tick += 1
        q = obs["joint_position"][RIGHT]
        tag = self.mode
        if self.mode == "align":
            if self.provider is not None:
                xy, gap, self.local, source = self.provider.read(obs)
                aligned = np.linalg.norm(xy) <= .0055 and gap is not None and abs(gap) <= .003
                self.ready = self.ready+1 if aligned else 0
                tf = kinematics("right")
                initial = tf.gripper(self.base[RIGHT])
                planned = tf.gripper(self.current[RIGHT])
                measured = tf.gripper(q)
                point = lambda pose: pose[:3,3] + pose[:3,:3]@self.local
                pending = point(planned)-point(measured)
                # Keep a clearance while traversing sideways; centre before lowering into contact.
                desired_gap = .003 if np.linalg.norm(xy)>.01 else .0005
                error = np.r_[xy, desired_gap-gap if gap is not None else 0.]
                step = .35*error - .25*pending
                if gap is None:
                    step[2] = 0.
                step *= min(1.,.002/max(np.linalg.norm(step),1e-12))
                displacement = point(planned)-point(initial)
                endpoint = displacement+step
                endpoint *= min(1.,self.cfg.max_shift_m/max(np.linalg.norm(endpoint),1e-12))
                self.current[RIGHT] = translated_command("right",self.current[RIGHT],self.local,endpoint-displacement)
                self.evidence.append(dict(tick=self.tick, sensor=source, estimated_xy_mm=(np.asarray(xy)*1000).tolist(),
                                          estimated_gap_mm=None if gap is None else 1000*gap, ready_frames=self.ready))
            if self.tick>=self.cfg.hold_steps or (self.tick>=self.cfg.min_hold_steps and self.ready>=3):
                self.mode, self.tick = "release", 0
                self.release_start = self.current.copy()
            return self.current.copy(), tag
        if self.mode == "release":
            fraction = min(self.tick/self.cfg.release_steps,1.)
            self.current[RIGHT,:5] = self.release_start[RIGHT,:5] + fraction*(self.endpoint[:5]-self.base[RIGHT,:5])
            self.current[RIGHT,5] = self.release_start[RIGHT,5] + fraction*(self.endpoint[5]-self.release_start[RIGHT,5])
            self.current[RIGHT] = np.clip(self.current[RIGHT],*kinematics("right").limits)
            if self.tick>=self.cfg.release_steps:
                self.mode, self.tick = ("retreat" if self.retreat else "hold"), 0
            return self.current.copy(), tag
        if self.mode == "retreat":
            dz = self.cfg.retract_m/self.cfg.retract_steps
            self.current[RIGHT] = translated_command("right", self.current[RIGHT], self.local, [0.,0.,dz])
            if self.tick>=self.cfg.retract_steps:
                self.mode, self.tick = "hold", 0
        return self.current.copy(), tag


def branch_snapshot(sim, state):
    return dict(q=np.array(state["joint_position"][RIGHT]).tolist(),
                poses=[cube.get_pose().to_transformation_matrix().tolist() for cube in (sim.red_cube,sim.green_cube)],
                velocities=[np.r_[b.linear_velocity,b.angular_velocity].tolist() for b in (sim.red_body,sim.green_body)])


def compare_prefix(reference, candidate):
    ref, other = reference["commands"], candidate["commands"]
    if len(ref)!=len(other) or (reference["snapshot"] is None)!=(candidate["snapshot"] is None):
        return {"matched":False,"reason":"different command count or only one reached phase 6"}
    cmds = float(np.max(np.abs(np.asarray(ref)-np.asarray(other)))) if len(ref) else 0.
    answer = dict(command_max_rad=cmds, matched=cmds<=2e-5)
    if reference["snapshot"] is not None:
        a,b = reference["snapshot"],candidate["snapshot"]
        qerr = float(np.max(np.abs(np.asarray(a["q"])-b["q"])))
        poses = np.asarray(a["poses"])-b["poses"]
        pos = float(np.max(np.linalg.norm(poses[:,:3,3],axis=1))*1000)
        rot = float(np.abs(poses[:,:3,:3]).max())
        vd = np.abs(np.asarray(a["velocities"])-b["velocities"])
        answer.update(q_max_rad=qerr, cube_position_max_mm=pos, rotation_matrix_max=rot,
                      linear_velocity_max_m_s=float(vd[:,:3].max()), angular_velocity_max_rad_s=float(vd[:,3:].max()),
                      matched=bool(answer["matched"] and qerr<=2e-4 and pos<=.1 and rot<=.002 and
                                   vd[:,:3].max()<=.002 and vd[:,3:].max()<=.02))
    return answer


_sampler = _original = _sensor = _cfg = None


def initialize(cfg):
    global _sampler, _original, _sensor, _cfg
    _cfg = cfg
    root = cfg.root
    if cfg.actor:
        source = root/cfg.actor
        actor, meta = policy_module(source).load_actor(source,task="stack",device="cpu")
    else:
        segmenter = root/cfg.segmentation
        meta = dict(task="stack",format=local_policy.FORMAT,vision=str(segmenter),vision_sha256=digest(segmenter),camera_stride=2)
        actor = None
    _sampler = EpisodeSampler(root,meta,cfg.device,.99,cfg.noise,0,None)
    if actor is not None:
        _sampler.actor.load_state_dict(actor.state_dict())
    _original = _sampler.policy.planner.estimator
    _sensor = None
    if any(m in ("slow","slow_retract") for m in cfg.methods):
        from .vision import MetricSensor
        _sensor = MetricSensor(root,cfg.bundle,device=cfg.device)
        if _sensor.task != "stack":
            raise ValueError("The metric readout requires a two-color Stack bundle")


@torch.inference_mode()
def run_episode(seed, method):
    sampler, cfg = _sampler, _cfg
    case, physics, state, metrics = sampler.reset(seed)
    sim = sampler.env.unwrapped
    planner = sampler.policy.planner
    planner.estimator = IdealInitialXY(_original,sim) if cfg.initial_xy == "oracle" else _original
    prefix_control = sampler.policy if cfg.actor else planner
    parts = {link.entity: arm+"/"+link.name for arm,robot in sim.robots.items() for link in robot.articulation.links}
    tail = deque(maxlen=16)
    prefix = dict(commands=[],snapshot=None)
    events = dict(before_release=None, first_two_pad_loss=None, first_contact_loss_after_lift=None, first_contact_loss_during_placement=None,
                  first_support=None, first_retreat=None, last_release=None)
    closed = carried = False
    three_pads = False
    streak = previous_pads = max_streak = 0
    previous_command = None
    macro = None
    branched = False
    for clock in range(1,sim.max_episode_steps+1):
        phase = planner.motion_phase if macro is None else None
        stage = phase[1] if phase else None
        if stage == 6 and phase[2] == 0 and not branched:
            branched = True
            prefix["snapshot"] = branch_snapshot(sim,state)
            if method != "reference":
                # Resolve the original release endpoint with the existing Stack prior. The physical
                # state and all actuator noise draws through the last lowering tick are unchanged.
                original_step = planner(observation(sampler,state,case,planner.required_cameras))
                if not planner.rejected:
                    provider = (MetricReadout(_sensor) if method.startswith("slow") else
                                OracleReadout(sim) if method.startswith("oracle") else None)
                    macro = Release(previous_command,planner.target,provider,cfg,method.endswith("_retract"))
        if macro is not None:
            obs = observation(sampler,state,case,macro.cameras)
            command,tag = macro.step(obs)
        elif method != "reference" and branched and stage == 6 and phase[2] == 0 and planner.rejected:
            command,tag = original_step,"release_rejected"
        else:
            obs = observation(sampler,state,case,prefix_control.required_cameras)
            command = prefix_control(obs)
            tag = f"phase_{stage}" if stage is not None else "planner_hold"
        if not branched:
            prefix["commands"].append(np.array(command[RIGHT],copy=True))
        previous_command = np.array(command,copy=True)
        state,_,done,limit,metrics = physics.step(command)
        record = readings(sim,metrics,clock,tag,parts)
        record.update(command_jaw_rad=float(command[RIGHT,5]), measured_jaw_rad=float(state["joint_position"][RIGHT,5]))
        tail.append(record)
        pads = record["red_pad_count"]
        if stage == 3:
            bottom = sim.red_cube.get_pose().p[2] - sim.task_config.cube_half_size_m*np.abs(sim.red_cube.get_pose().to_transformation_matrix()[2,:3]).sum()
            streak = streak+1 if pads==2 and bottom>=.05 else 0
            three_pads = three_pads or streak>=3
        if previous_pads==2 and pads<2:
            if events["first_two_pad_loss"] is None:
                events["first_two_pad_loss"] = record
            if stage in (3,4,5,6) or branched:
                if events["first_contact_loss_after_lift"] is None:
                    events["first_contact_loss_after_lift"] = record
                if (stage in (5,6) or branched) and events["first_contact_loss_during_placement"] is None:
                    events["first_contact_loss_during_placement"] = record
        previous_pads = pads
        if phase and phase[2]+1==phase[3]:
            if stage == 2:
                closed = pads == 2
            if stage == 3:
                carried = bool(pads>=1 and sim.red_cube.get_pose().p[2]>.045)
            if stage == 5:
                events["before_release"] = record
        if branched:
            if events["first_support"] is None and record["stack_supported"]:
                events["first_support"] = record
            if tag=="retreat" and events["first_retreat"] is None:
                events["first_retreat"] = record
            if tag in ("release","phase_6"):
                events["last_release"] = record
        max_streak = max(max_streak,record["official_streak"])
        if done or limit:
            break
    final = tail[-1]
    result = dict(seed=seed,method=method,success=bool(metrics["success"]),steps=clock,
                  initial_xy=cfg.initial_xy,closed_two_pads=closed,held_like_prior_probe=carried,
                  strict_two_pad_lift=three_pads,branched=branched, rejection=planner.diagnostics.get("rejection"),
                  maximum_official_streak=max_streak, events=events, last16=list(tail),
                  alignment_readings=macro.evidence if macro is not None else [], final=final)
    return result,prefix


def run_seed(seed):
    comparisons = []
    reference = None
    for method in _cfg.methods:
        record, prefix = run_episode(seed,method)
        if reference is None:
            reference = prefix
        record["prefix_comparison"] = compare_prefix(reference,prefix)
        comparisons.append(record)
    return seed, comparisons


def summary(rows, methods):
    baseline = {r["seed"]:r for r in rows if r["method"]=="reference"}
    metrics = {}
    for method in methods:
        group = [r for r in rows if r["method"]==method]
        paired = [r for r in group if r["prefix_comparison"]["matched"]]
        failures = [r["final"] for r in paired if not r["success"] and r["final"]["stack_supported"]]
        supported_fail = Counter(("xy_gt_6mm" if f["xy_mm"]>6 else "xy_within_6mm")+"/"+
                                 ("robot_touch" if f["robot_contact"] else "released") for f in failures)
        gains = [r["seed"] for r in paired if r["success"] and not baseline[r["seed"]]["success"]]
        losses = [r["seed"] for r in paired if not r["success"] and baseline[r["seed"]]["success"]]
        metrics[method] = dict(attempted=len(group),prefix_matched=len(paired),
            matched_handoffs=sum(r["held_like_prior_probe"] for r in paired),
            successes=sum(r["success"] for r in paired),final_supported=sum(r["final"]["stack_supported"] for r in paired),
            prefix_mismatches=[r["seed"] for r in group if not r["prefix_comparison"]["matched"]],
            supported_failures_xy_by_robot_contact=dict(supported_fail),
            supported_released_xy_ok_height_out_of_spec=sum(f["xy_mm"]<=6 and not f["robot_contact"] and abs(f["center_height_error_mm"])>=3 for f in failures),
            supported_released_xy_height_ok_unstable=sum(f["xy_mm"]<=6 and not f["robot_contact"] and abs(f["center_height_error_mm"])<3 and not f["stable"] for f in failures),
            gained=gains,lost=losses)
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=PROJECT_ROOT)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--actor",type=Path,help="Optional actual Stack actor for the common prefix; default is the original nominal planner")
    p.add_argument("--segmentation",default=DEFAULT_VISION,type=Path,help="Original segmentation for the nominal planner")
    p.add_argument("--bundle",type=Path,help="Metric Stack RGB sensor for slow, slow_retract")
    p.add_argument("--methods",nargs="+",choices=METHODS,default=["reference","slow","slow_retract"])
    p.add_argument("--initial-xy",choices=("deployed","oracle"),default="deployed")
    p.add_argument("--first",type=int,default=72_010_001)
    p.add_argument("--count",type=int,default=36)
    p.add_argument("--seed-stride",type=int,default=3)
    p.add_argument("--min-hold-steps",type=int,default=8)
    p.add_argument("--hold-steps",type=int,default=40)
    p.add_argument("--release-steps",type=int,default=30)
    p.add_argument("--retract-steps",type=int,default=20)
    p.add_argument("--retract-m",type=float,default=.025)
    p.add_argument("--max-shift-m",type=float,default=.035)
    p.add_argument("--noise",type=float,default=DEFAULT_ACTION_NOISE_STD_RAD)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args = p.parse_args()
    if (min(args.count,args.seed_stride,args.workers,args.min_hold_steps,args.release_steps,args.retract_steps)<1
            or args.min_hold_steps>args.hold_steps or min(args.retract_m,args.max_shift_m)<=0 or args.noise<0):
        p.error("Invalid simulation or phase schedule")
    args.methods = list(dict.fromkeys(["reference",*args.methods]))
    if not args.bundle and any(m.startswith("slow") for m in args.methods):
        p.error("slow and slow_retract require a Stack --bundle; timing and oracle can run without it")
    args.root = args.root.resolve()
    output = args.root/args.output
    output.mkdir(parents=True,exist_ok=True)
    fingerprints = {k:digest(args.root/v) for k,v in {"actor":args.actor,"bundle":args.bundle,
                    "original_segmenter":None if args.actor else args.segmentation,
                    "planner":Path("configs/policies/stack.json")}.items() if v is not None}
    protocol = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k not in ("root","output","workers")}
    protocol.update(format="stack_paired_release_probe_v1",fingerprints=fingerprints,source_sha256=digest(__file__))
    manifest = output/"protocol.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8"))!=protocol:
        p.error("Different probe protocol already exists at this output")
    write_json(manifest,protocol)
    seeds = [args.first+i*args.seed_stride for i in range(args.count)]
    paths = {s:output/f"scene-{s}.json" for s in seeds}
    pending = [s for s in seeds if not paths[s].exists()]
    pool = None
    started = monotonic()
    try:
        if pending and args.workers>1:
            pool = ProcessPoolExecutor(args.workers,mp_context=get_context("spawn"),initializer=initialize,initargs=(args,))
            results = pool.map(run_seed,pending)
        elif pending:
            initialize(args)
            results = map(run_seed,pending)
        else:
            results = ()
        for k,(seed,group) in enumerate(results,1):
            write_json(paths[seed],group)
            print(json.dumps(dict(seed=seed,progress=[k,len(pending)],elapsed_s=round(monotonic()-started,2),
                            results={r["method"]:[r["success"],r["prefix_comparison"]["matched"]] for r in group})),flush=True)
    finally:
        if pool is not None:
            pool.shutdown(wait=True,cancel_futures=True)
    rows = [r for path in paths.values() for r in json.loads(path.read_text(encoding="utf-8"))]
    report = summary(rows,args.methods)
    write_json(output/"summary.json",report)
    print(json.dumps(report),flush=True)


if __name__ == "__main__":
    main()
