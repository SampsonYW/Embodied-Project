"""Measure full-suffix Stack teacher control on fresh, paired training layouts."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control import observation_conditions, simulation
from embodied_project.strategies.metric_contact import feedback
from embodied_project.strategies.metric_contact.imitation import atomic_npz
from embodied_project.strategies.metric_contact.sort_wrist_probe import Prefix as ActuatorTrace
from embodied_project.strategies.metric_contact.stack_place_probe import branch_snapshot
from embodied_project.strategies.neural_contact.sampler import contacting_pads
from embodied_project.workspace import PROJECT_ROOT, write_json
from . import policy
from . import collect as teacher
from .collect import expert_action
from .outcome_probe import audit_pair, physical_error, visual_error
from .sampler import RIGHT, StackSampler


CAMERA_PROFILE = "native_course_rgb_full_v1"
# The original probe and the policy immediately before/after its optional release controller.
# With clear_release_v1 disabled, both policy revisions execute the same release commands.
LEGACY_PROBE = "79b126b4e599343e02ba4d5e859f913bfbb3488de1ed47876cce889998a16efb"
PRE_CLEAR_POLICY = "64c2a2c449aaaa8399ef898df59f0c9df0fe9595469bbf679b05a4d42bbc5271"
OPT_IN_CLEAR_POLICY = "9ed3bed972231e7312f42e3a6096cf77425a3536af6322e807931f67c7aa9feb"


def native_protocol():
    return dict(observation_only=True, reset="native_course", camera_profile=CAMERA_PROFILE, camera_strength=1.,
                noise_rad=0., action_contract=policy.FORMAT, decision_phase="align",
                camera_sources_sha256={"scene_record": digest(observation_conditions.__file__),
                                       "sample_case": digest(simulation.__file__)})


def native_evidence(seed, case=None):
    if seed % 3 != 2:
        raise ValueError("Camera-only handoffs require a full-strength training layout")
    expected = observation_conditions.scene_record("stack", seed, "strong")
    if case is not None and (case.scene != {} or case.layout_seed != seed or case.actuator_seed != seed
                             or case.mounts != expected["mounts"] or case.optics != expected["images"]):
        raise ValueError("Probe reset or camera draws differ from the native full-strength scene")
    signed = json.dumps(expected, sort_keys=True, separators=(",", ":")).encode()
    return dict(camera_profile=CAMERA_PROFILE, camera_case_sha256=sha256(signed).hexdigest(), action_noise_std_rad=0.)


def resumed_protocol(prior, requested, seeds):
    old = dict(prior)
    old_seeds = old.pop("seeds")
    comparable = dict(requested)
    if old.get("probe_sha256") == LEGACY_PROBE and not requested.get("observation_only"):
        comparable["probe_sha256"] = LEGACY_PROBE
        if (old.get("policy_sha256") == PRE_CLEAR_POLICY and requested["policy_sha256"] == OPT_IN_CLEAR_POLICY
                and not requested["feedback"].get("clear_release_v1")):
            comparable["policy_sha256"] = PRE_CLEAR_POLICY
    if comparable != old or old_seeds != seeds[:len(old_seeds)]:
        raise ValueError("Output contains a different experiment")
    current = {k: requested[k] for k in ("probe_sha256", "policy_sha256") if old[k] != requested[k]}
    return dict(old, seeds=seeds), current


def branch_specs(handoffs, visual=False):
    return [("bc", None), *((f"teacher_{tick}", tick) for tick in handoffs), *([("visual_0", 0)] if visual else [])]


def selected_action(label, handoff, tick, bc, expert, sensed):
    if handoff is None or tick < handoff:
        return bc
    if label == "visual_0":
        return policy.alignment_action(sensed[:2], sensed[2])
    return expert


def observation_metrics(sim, active, measured, step, pads, metrics, sensed=None):
    true = physical_error(sim)
    row = dict(step=step, mode=active.mode, true_error_m=true.tolist(),
               fingers=contacting_pads(sim,sim.red_cube,pads), jaw_rad=float(measured[5]),
               supported=bool(metrics["stack_supported"]),stable=bool(metrics["stable"]),
               robot_contact=bool(metrics["robot_contact"]),course_streak=int(metrics["success_streak"]))
    if sensed is not None:
        row.update(visual_error_m=sensed.tolist(), visual_minus_truth_m=(sensed-true).tolist(),
                   source=active.sensed.source, ready_probability=float(active.sensed.ready_prob),
                   visibility=[float(active.sensed.red_visible_prob),float(active.sensed.green_visible_prob)])
    return row


def write_windows(directory, seed, label, records, signature, condition, success, *, observation_only=False):
    directory.mkdir(parents=True,exist_ok=True)
    path = directory/f"scene-{seed:010d}.npz"
    shapes = {"windows":(policy.HISTORY,policy.FRAME_SIZE), "expert_actions":(4,), "bc_actions":(4,),
              "executed_actions":(4,), "truth_error_m":(3,), "tick":(), "teacher_control":()}
    arrays = {}
    for field,shape in shapes.items():
        dtype = bool if field == "teacher_control" else np.int32 if field == "tick" else np.float32
        arrays[field] = np.asarray([r[field] for r in records], dtype=dtype).reshape(-1,*shape)
    arrays.update(seed=np.int64(seed),branch=label,success=np.bool_(success),bc_sha256=signature,
                  condition_sha256=condition)
    if observation_only:
        arrays.update(camera_profile=CAMERA_PROFILE, action_contract=policy.FORMAT,
                      decision_phase=np.asarray([r["decision_phase"] for r in records], dtype="U16"))
    atomic_npz(path,arrays)
    return path


@torch.inference_mode()
def episode(sampler, seed, label, handoff, cutoffs):
    case,physics,state,metrics = sampler.reset(seed)
    if sampler.observation_only:
        if sampler.noise != 0 or physics.actuate.std_rad != 0:
            raise ValueError("Native camera-only episodes require zero execution noise")
        sampler.condition.update(native_evidence(seed, case))
    active,sim = sampler.policy,sampler.env.unwrapped
    pads = sampler.pads["right"]
    trace = ActuatorTrace()
    physics.actuate = trace.actuator(physics.actuate)
    issued,applied,states = [],[],{}
    physics.observe_transition = lambda _,info: applied.append(np.array(info["executed_target_joint_position"][RIGHT],copy=True))
    records, probes = [], []
    entry = switched = before_open = first_clear = last_decision = first_support = None
    max_streak = delegated = 0
    for step in range(1,sim.max_episode_steps+1):
        obs = sampler.observation(state,case)
        previous_rgb = active.diagnostics["neural_rgb_updates"]
        decision = active.prepare(obs)
        q = state["joint_position"][RIGHT]
        if before_open is None and active.mode == "release" and active.release_step == 0:
            fresh = active.diagnostics["neural_rgb_updates"] > previous_rgb
            sense = np.r_[active.sensed.delta_xy_m,active.sensed.gap_m] if fresh else None
            before_open = observation_metrics(sim,active,q,step,pads,metrics,sense)
        if decision is None:
            command = active.act(obs)
        else:
            tick = len(records)
            if active.mode != "align":
                raise RuntimeError("A placement action was requested outside the learned alignment phase")
            if decision.tick != tick:
                raise RuntimeError("Precision decision clock restarted within a physical episode")
            if tick in cutoffs:
                states[tick] = (len(issued),branch_snapshot(sim,state),sim.robots["right"].get_qvel().copy())
            sensed = visual_error(decision.window)
            evidence = observation_metrics(sim,active,q,step,pads,metrics,sensed)
            evidence["tick"] = tick
            if entry is None:
                entry = evidence
            if tick == handoff:
                switched = evidence
            true = np.array(evidence["true_error_m"])
            expert = expert_action(true[:2],true[2])
            bc = sampler.actor(torch.as_tensor(decision.window[None],device=sampler.device))[0].cpu().numpy()
            command_action = selected_action(label,handoff,tick,bc,expert,sensed)
            command = active.act(obs,action=command_action)
            if not np.allclose(active.last_action,command_action,rtol=0,atol=2e-6):
                raise RuntimeError("Executor changed the selected normalized placement action")
            override = handoff is not None and tick >= handoff
            delegated += int(override)
            records.append(dict(windows=decision.window.copy(),expert_actions=expert,bc_actions=bc.copy(),
                                executed_actions=active.last_action.copy(),truth_error_m=true,tick=tick,
                                teacher_control=override and label.startswith("teacher_"),decision_phase=evidence["mode"]))
            evidence.update(bc_vote=bool(bc[3]>.5),expert_vote=bool(expert[3]>.5),
                            actual_vote=bool(active.last_action[3]>.5))
            probes.append(evidence)
            last_decision = evidence
        issued.append(command[RIGHT].copy())
        state,_,done,limit,metrics = physics.step(command)
        if step != len(applied):
            raise RuntimeError("Missing applied joint target")
        max_streak = max(max_streak,int(metrics["success_streak"]))
        if metrics["stack_supported"] and first_support is None:
            first_support = step
        if before_open is not None and first_clear is None and not metrics["robot_contact"]:
            first_clear = observation_metrics(sim,active,state["joint_position"][RIGHT],step,pads,metrics)
        failure = active.diagnostics.get("control_failure")
        if done or limit or failure:
            break
    else:
        raise RuntimeError("No course result before horizon")
    terminal = branch_snapshot(sim,state)
    prefixes = {}
    for cutoff in cutoffs:
        boundary,snapshot,qvel = states.get(cutoff,(len(issued),None,None))
        prefixes[cutoff] = dict(commands=issued[:boundary],applied=applied[:boundary],snapshot=snapshot,qvel=qvel,
                                terminal=terminal,noise=trace.noise_draws)
    final = observation_metrics(sim,active,state["joint_position"][RIGHT],step,pads,metrics)
    row = dict(success=bool(metrics["success"]),steps=step,decisions=len(records),takeover_decisions=delegated,
               entry=entry,handoff=switched,last_decision=last_decision,decision_metrics=probes,
               before_open=before_open,first_clear=first_clear,first_support_step=first_support,final=final,
               release_started=bool(active.release_started),release_by_vote=bool(active.opened_by_vote),
               forced_release=bool(active.forced_release),final_supported=bool(metrics["stack_supported"]),
               final_stable=bool(metrics["stable"]),final_robot_contact=bool(metrics["robot_contact"]),
               final_xy_m=float(metrics["center_offset_m"]),final_streak=int(metrics["success_streak"]),
               max_streak=max_streak,course_timeout=bool(limit),control_failure=failure,
               stage_feedback=feedback.diagnostics(active))
    return row,sampler.condition,prefixes,records


class Worker:
    def __init__(self,root,bc,output,signature,device,specs,record,observation_only=False):
        if digest(bc) != signature:
            raise ValueError("Frozen BC artifact changed")
        self.actor,self.meta = policy.load_actor(bc,task="stack")
        self.root,self.output,self.signature = root,output,signature
        self.device,self.specs,self.record = device,specs,record
        self.observation_only = observation_only

    def run(self,seed):
        branches = {}
        cutoffs = {0,*[i for _,i in self.specs if i is not None]}
        for label,switch in self.specs:
            sampler = StackSampler(self.root,self.meta,self.device,1.,0. if self.observation_only else .003,
                                   0.,None,observation_only=self.observation_only)
            with closing(sampler.env):
                sampler.actor.load_state_dict(self.actor.state_dict())
                row,condition,trace,records = episode(sampler,seed,label,switch,cutoffs if label == "bc" else {0,switch})
            if label == "bc":
                initial,reference = condition,trace
            boundary = 0 if switch is None else switch
            row["audit"] = audit_pair(initial,condition,reference[boundary],trace[boundary])
            row["audit"]["handoff_tick"] = boundary
            row["entry_audit"] = audit_pair(initial,condition,reference[0],trace[0]) if boundary else row["audit"]
            if not row["entry_audit"]["matched"]:
                row["audit"]["matched"] = False
            row["condition_sha256"] = condition["sha256"]
            if self.record:
                path = write_windows(self.output/"windows"/label,seed,label,records,self.signature,condition["sha256"],
                                     row["success"],observation_only=self.observation_only)
                row.update(window_file=path.relative_to(self.output).as_posix(),window_sha256=digest(path))
            branches[label] = row
        return dict(seed=seed,strength=1.,initial=initial,branches=branches)


def geometry_report(rows):
    result = {}
    for field in ("entry","handoff","last_decision","before_open","first_clear","final"):
        points = [r[field] for r in rows if r.get(field)]
        if not points:
            continue
        true_xy = np.array([np.linalg.norm(p["true_error_m"][:2]) for p in points])
        data = dict(n=len(points),median_true_xy_mm=float(1000*np.median(true_xy)),
                    within_6mm=int(sum(true_xy<=.006)),supported=sum(p["supported"] for p in points))
        observed=[p for p in points if p.get("visual_error_m") is not None]
        if observed:
            truth=np.array([p["true_error_m"] for p in observed])
            visual=np.array([p["visual_error_m"] for p in observed])
            diff=(visual-truth)*1000
            data.update(visual_n=len(observed),median_xy_measurement_error_mm=float(np.median(np.linalg.norm(diff[:,:2],axis=1))),
                        median_abs_gap_measurement_error_mm=float(np.median(abs(diff[:,2]))),
                        median_visual_minus_truth_mm=np.median(diff,axis=0).tolist(),
                        visually_within_6mm_but_physically_outside=int(np.sum(
                            (np.linalg.norm(visual[:,:2],axis=1)<=.006)&(np.linalg.norm(truth[:,:2],axis=1)>.006))))
        result[field] = data
    return result


def summarize(layouts,specs):
    result = {}
    for label,_ in specs:
        pairs = [(l["seed"],l["branches"]["bc"],l["branches"][label]) for l in layouts]
        matched = [(s,a,b) for s,a,b in pairs if b["audit"]["matched"]]
        rescued = [s for s,a,b in matched if b["success"] and not a["success"]]
        regressions = [s for s,a,b in matched if not b["success"] and a["success"]]
        result[label] = dict(layouts=len(pairs),successes=sum(b["success"] for _,_,b in pairs),
            matched_layouts=len(matched),unmatched=[s for s,_,b in pairs if not b["audit"]["matched"]],
            gains=rescued,losses=regressions,net=len(rescued)-len(regressions),
            entered=sum(bool(b["entry"]) for _,_,b in pairs),actual_takeovers=sum(bool(b["takeover_decisions"]) for _,_,b in pairs),
            supported_uncentered_failures=sum(not b["success"] and b["final_supported"] and b["final_xy_m"]>.006 for _,_,b in pairs),
            released=sum(b["release_started"] for _,_,b in pairs),voted=sum(b["release_by_vote"] for _,_,b in pairs),
            geometry=geometry_report([b for _,_,b in pairs]),
            post_release_failure_geometry=geometry_report([b for _,_,b in pairs if b["release_started"] and not b["success"]]))
    return result


def initialize(*args):
    global _worker
    _worker = Worker(*args)


def run_seed(seed):
    return _worker.run(seed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=PROJECT_ROOT)
    parser.add_argument("--bc",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--first",type=int,required=True,help="First training layout seed, congruent to 2 modulo 3")
    parser.add_argument("--count",type=int,required=True)
    parser.add_argument("--handoffs",nargs="+",type=int,default=[0,8,16])
    parser.add_argument("--visual",action="store_true",help="Add the fully deployed RGB geometry servo and its release vote")
    parser.add_argument("--record-windows",action="store_true")
    parser.add_argument("--observation-only",action="store_true",
                        help="Use the native course reset and dynamics, full per-camera RGB/mount perturbations and zero execution noise")
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args = parser.parse_args(argv)
    if (args.first < 0 or args.first%3 != 2 or min(args.count,args.workers) < 1 or len(set(args.handoffs))!=len(args.handoffs)
            or min(args.handoffs)<0 or max(args.handoffs)>=policy.MAX_TICKS):
        parser.error("Use strong training layouts and unique decision handoffs in [0,40)")
    root = args.root.resolve()
    bc,out = (root/args.bc).resolve(),(root/args.output).resolve()
    signature = digest(bc)
    _,meta = policy.load_actor(bc,task="stack")
    if meta["stage"] != "metric_stack_physical_bc":
        parser.error("Expected a frozen, supervised Stack placement BC")
    specs = branch_specs(args.handoffs,args.visual)
    seeds = [args.first + 3*i for i in range(args.count)]
    protocol = dict(format="stack_training_teacher_handoff_v1",purpose="training",bc_sha256=signature,
        source_sha256={k:meta[k+"_sha256"] for k in ("prefix","vision","alignment")},feedback=meta.get("feedback",{}),
        retry_monitor_sha256=meta.get("retry_monitor_sha256"),teacher_sha256=digest(Path(teacher.__file__)),
        policy_sha256=digest(Path(policy.__file__)),probe_sha256=digest(Path(__file__)),
        first=args.first,stride=3,noise_rad=.003,device=args.device,handoffs=args.handoffs,visual=args.visual,
        branches=[name for name,_ in specs],record_windows=args.record_windows)
    if args.observation_only:
        protocol.update(native_protocol())
    if meta.get("feedback", {}).get("clear_release_v1"):
        from . import release_clearance
        source = bc.parent/"protocol.json"
        parent = json.loads(source.read_bytes())
        controller = digest(release_clearance.__file__)
        if (meta.get("supervision_protocol_sha256") != digest(source)
                or parent.get("release_controller_sha256") != controller
                or parent.get("release_contract") != release_clearance.CONTRACT):
            raise ValueError("Release controller differs from the published Stack BC")
        protocol["release_controller_sha256"] = controller
    scenes = out/"scenes"
    scenes.mkdir(parents=True,exist_ok=True)
    manifest = out/"protocol.json"
    registration, continued_sources = dict(protocol, seeds=seeds), {}
    if manifest.exists():
        prior = json.loads(manifest.read_bytes())
        registration, continued_sources = resumed_protocol(prior, protocol, seeds)
    write_json(manifest,registration)
    rows,pending = [],[]
    for seed in seeds:
        path = scenes/f"{seed}.json"
        if path.is_file():
            row=json.loads(path.read_bytes())
            if row["seed"]!=seed or set(row["branches"])!=set(protocol["branches"]):
                raise ValueError(f"Wrong layout or branches recorded at {path}")
            if args.observation_only and any(row["initial"].get(k) != v for k,v in native_evidence(seed).items()):
                raise ValueError(f"Recorded native camera/reset evidence differs at {path}")
            if args.record_windows and any(not (out/b["window_file"]).is_file() or digest(out/b["window_file"])!=b["window_sha256"]
                                           for b in row["branches"].values()):
                raise ValueError(f"Recorded DAgger windows disagree with {path}")
            rows.append(row)
        else:
            pending.append(seed)
    pool=None
    setup=(root,bc,out,signature,args.device,specs,args.record_windows,args.observation_only)
    try:
        if pending and args.workers>1:
            pool=ProcessPoolExecutor(args.workers,mp_context=get_context("spawn"),initializer=initialize,initargs=setup)
            futures=[pool.submit(run_seed,seed) for seed in pending]
            results=(f.result() for f in as_completed(futures))
        elif pending:
            initialize(*setup)
            results=map(run_seed,pending)
        else:
            results=()
        with (out/"layouts.jsonl").open("w",encoding="utf-8") as stream:
            for row in rows:
                print(json.dumps(row,allow_nan=False),file=stream)
            stream.flush()
            for row in results:
                if continued_sources:
                    row["continued_with_sources"] = continued_sources
                write_json(scenes/f"{row['seed']}.json",row)
                print(json.dumps(row,allow_nan=False),file=stream,flush=True)
                rows.append(row)
                print(json.dumps(dict(seed=row["seed"],completed=len(rows),total=len(seeds),
                    successes={k:b["success"] for k,b in row["branches"].items()},
                    matched=all(b["audit"]["matched"] for b in row["branches"].values()))),flush=True)
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)
    scores=summarize(sorted(rows,key=lambda r:r["seed"]),specs)
    write_json(out/"summary.json",scores)
    print(json.dumps(scores),flush=True)


if __name__ == "__main__":
    main()
