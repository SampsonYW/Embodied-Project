"""Paired, full-course Stack evaluation of frozen zero, BC and SAC refinement policies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from multiprocessing.util import Finalize
from pathlib import Path
import json

import numpy as np
import torch

from embodied_project.evaluation.publication import run_course_report
from embodied_project.policy.artifacts import digest
from embodied_project.strategies.metric_contact import policy as coarse
from embodied_project.strategies.metric_contact import feedback as stage_control
from embodied_project.strategies.metric_contact.frozen_actor import freeze_actor, shared_retry_pin, verify_publication
from embodied_project.strategies.metric_contact.audit_report import AuditRecording, strong_report
from embodied_project.strategies.metric_contact.evaluate import COURSE_CASES, STRENGTHS, _snapshots
from embodied_project.strategies.metric_contact.stack_place_probe import compare_prefix
from embodied_project.strategies.neural_contact.evaluate import compare as compare_course
from embodied_project.strategies.neural_contact.sac import actor_hash
from embodied_project.workspace import PROJECT_ROOT, write_json
from . import policy
from .sac import FINGERPRINT_KEYS, GAMMA, excluded_layouts, read
from .sampler import StackSampler, prefix_feedback


def artifact(name,path,ref,stage,updates=0):
    path = Path(path).resolve()
    actor,meta = policy.load_actor(path,task="stack",device="cpu")
    if meta["stage"]!=stage or any(meta.get(k)!=ref.get(k) for k in FINGERPRINT_KEYS):
        raise ValueError(f"Frozen prefix, sensor or training stage differs in {path}")
    if stage=="metric_stack_zero" and any(torch.count_nonzero(p) for p in actor.mean.parameters()):
        raise ValueError("The no-refinement comparison requires an exactly zero deterministic readout")
    return dict(label=name,path=str(path),sha256=digest(path),weights_sha256=actor_hash(actor),stage=stage,updates=updates,
                artifact_feedback=stage_control.settings("stack",meta.get("feedback"),precision=True),
                retry_monitor_sha256=stage_control.recorded_retry_fingerprint(meta))


def frozen_run(folder,bc,meta,names,index):
    cfg = read(folder/"config.json")
    if (cfg["source_bc_sha256"]!=digest(bc) or cfg["action_contract"]!=policy.FORMAT
            or any(cfg.get(k)!=meta.get(k) for k in FINGERPRINT_KEYS)):
        raise ValueError(f"SAC lineage differs in {folder}")
    checkpoints = _snapshots(folder)
    if names and not names<=set(checkpoints):
        raise ValueError(f"Unknown or unpublished SAC checkpoint in {folder}: {sorted(names-set(checkpoints))}")
    rows = []
    for key,rec in checkpoints.items():
        if names and key not in names:
            continue
        updates = rec["lifetime"]["optimizer_updates"]
        if not updates:
            continue
        item = artifact(f"rl{index}-{key}",folder/rec["file"],meta,"sac",updates)
        if (item["sha256"]!=rec["artifact_sha256"] or item["weights_sha256"]!=rec["weights_sha256"] or
                item["artifact_feedback"] != stage_control.settings("stack",cfg.get("feedback"),precision=True) or
                item["retry_monitor_sha256"] != stage_control.recorded_retry_fingerprint(cfg)):
            raise ValueError(f"Checkpoint differs from the SAC publisher's receipt at {folder}/{key}")
        rows.append(item)
    return rows,(int(cfg["seed_start"]),int(cfg["seed_span"]))


def original_artifact(root,meta):
    path = policy.source_path(root,meta,"prefix").resolve()
    actor,saved = coarse.load_actor(path,task="stack",vision_sha256=meta["vision_sha256"])
    return dict(label="original_prefix",path=str(path),sha256=digest(path),weights_sha256=actor_hash(actor),
                stage="original_prefix",updates=0,artifact_feedback=stage_control.settings("stack",saved.get("feedback")),
                retry_monitor_sha256=stage_control.recorded_retry_fingerprint(saved))


def deployed_feedback(record, active):
    return prefix_feedback(active) if record["stage"]=="original_prefix" else active


class Paired:
    def __init__(self,root,meta,records,device,noise,stop_file=None,recording=None):
        self.recording = recording
        self.sampler = StackSampler(root,meta,device,GAMMA,noise,.5,stop_file)
        self.items = []
        for r in records:
            if digest(r["path"]) != r["sha256"]:
                raise ValueError("A frozen comparison checkpoint changed during evaluation")
            original = r["stage"]=="original_prefix"
            module = coarse if original else policy
            model,_ = module.load_actor(r["path"],task="stack",device="cpu")
            if actor_hash(model)!=r["weights_sha256"]:
                raise ValueError("Frozen placement actor weights differ")
            self.items.append((r,None if original else {k:v.detach().cpu().numpy() for k,v in model.state_dict().items()}))

    def run(self,seed):
        result,reference,initial = [],None,None
        for version,(item,parameters) in enumerate(self.items):
            transitions,row = self.sampler.collect_audit((version,parameters,seed,seed,float("inf"),False),item,self.recording,audit=True,
                                                   original=item["stage"]=="original_prefix")
            if row["partial"] or row["stochastic"] or len(transitions)!=row["decisions"]:
                raise ValueError("Incomplete or stochastic paired Stack evaluation")
            condition = row.pop("condition")
            prefix = row.pop("prefix")
            if initial is None:
                initial,reference = condition,prefix
            else:
                if condition["sha256"]!=initial["sha256"]:
                    raise ValueError(f"Two candidates received different physical conditions for layout {seed}")
                for key in ("cubes","joints"):
                    np.testing.assert_allclose(condition[key],initial[key],atol=1e-6,rtol=0)
            equivalent = compare_prefix(reference,prefix)
            if not equivalent["matched"]:
                raise ValueError(f"Frozen prefix did not reproduce the same handoff on {seed}: {equivalent}")
            result.append(dict(row,policy=item["label"],weights_sha256=item["weights_sha256"],
                               condition_sha256=condition["sha256"],matched_prefix=equivalent,
                               feedback=deployed_feedback(item,self.sampler.feedback),retry_monitor_sha256=self.sampler.retry_monitor_sha256))
        return result


def initialize(*args):
    global _pair
    _pair = Paired(*args)
    Finalize(_pair,_pair.sampler.env.close,exitpriority=10)


def scene(seed):
    return _pair.run(seed)


def rates(rows):
    def count(condition):
        return sum(bool(condition(r)) for r in rows)
    wins = count(lambda r:r["success"])
    held = count(lambda r:r["lift_handoff"] and r["lift_handoff"]["two_finger_held"])
    def handoff(row):
        return row.get("placement_handoff",row["first_refinement"])
    loaded = count(lambda r:handoff(r) and handoff(r)["verified_loaded"])
    converted = count(lambda r:r["success"] and handoff(r) and handoff(r)["verified_loaded"])
    result = dict(layouts=len(rows),successes=wins,rate=wins/len(rows) if rows else None,
        verified_lift_handoff=held,reached_phase6=count(lambda r:handoff(r) is not None),
        reached_refinement=count(lambda r:r["first_refinement"] is not None),
        still_loaded_at_refinement=loaded,wins_from_loaded=converted,success_given_loaded=converted/loaded if loaded else None,
        final_supported=count(lambda r:r["final_supported"]),final_stable_released=count(lambda r:r["final_stable"] and not r["final_robot_contact"]),
        voted_release=count(lambda r:r["release_by_vote"]),forced_release=count(lambda r:r["forced_release"]),
        no_placement_decision=count(lambda r:not r["decisions"]))
    if any("stage_feedback" in r for r in rows):
        diagnostics = [r.get("stage_feedback",{}) for r in rows]
        release = [item["release_verification"] for item in diagnostics if "release_verification" in item]
        post = [item["post_placement"] for item in diagnostics if "post_placement" in item]
        result["stage_feedback"] = dict(grasp_retries=sum(bool(r.get("retry_issued")) for r in diagnostics),
            release_intents=len(release),release_eligible=sum(bool(r["eligible"]) for r in release),
            release_corrections=sum(bool(r["triggered"]) for r in release),
            post_placement_checks=len(post), post_placement_attempts=sum(r["attempted"] for r in post),
            successes_after_new_pickup=sum(r["success"] and r.get("stage_feedback",{}).get("post_placement",{}).get("attempted",False) for r in rows))
    return result


def paired_difference(ref,rows):
    pairs = [(r["seed"],int(r["success"])-int(ref[r["seed"]])) for r in rows]
    if not pairs:
        return None
    delta = np.asarray([d for _,d in pairs],dtype=float)
    rng = np.random.default_rng(419)
    bootstrap = np.asarray([rng.choice(delta,size=len(delta),replace=True).mean() for _ in range(2000)])
    return dict(delta=float(delta.mean()),layout_bootstrap_95=np.quantile(bootstrap,[.025,.975]).tolist(),
                gains=[s for s,d in pairs if d>0],losses=[s for s,d in pairs if d<0])


def physical(root,path,meta,records,seeds,device,workers,noise,*,report=None,stop_file=None,recording=None):
    unique = list({r["weights_sha256"]:r for r in reversed(records)}.values())[::-1]
    results = {r["weights_sha256"]:[] for r in unique}
    setup = (root,meta,unique,device,noise,stop_file,recording)
    log = path.with_suffix(".jsonl")
    with log.open("x",encoding="utf-8") as stream:
        def consume(iterator):
            for batch in iterator:
                for row in batch:
                    print(json.dumps(row,allow_nan=False),file=stream)
                    results[row["weights_sha256"]].append(row)
                    if report is not None:
                        report(row)
                stream.flush()
        if workers==1:
            pair = Paired(*setup)
            try:
                consume(map(pair.run,seeds))
            finally:
                pair.sampler.env.close()
        else:
            with ProcessPoolExecutor(workers,mp_context=get_context("spawn"),initializer=initialize,initargs=setup) as pool:
                consume(pool.map(scene,seeds))
    outcomes = {}
    refs = {item["label"]:{r["seed"]:r["success"] for r in results[item["weights_sha256"]]}
            for item in records if item["label"] in ("bc","zero","original_prefix")}
    for item in records:
        rows = results[item["weights_sha256"]]
        if [r["seed"] for r in rows]!=seeds:
            raise ValueError("Stack comparison lost a paired course layout")
        levels = {str(s):rates([r for r in rows if r["strength"]==s]) for s in STRENGTHS}
        outcomes[item["label"]] = dict(overall=rates(rows),by_strength=levels,
            mean_strength_success=float(np.mean([v["rate"] for v in levels.values() if v["layouts"]])),
            **{"vs_"+name:paired_difference(ref,rows) for name,ref in refs.items()},
            weights_sha256=item["weights_sha256"],feedback=deployed_feedback(item,meta.get("feedback",{})))
    write_json(path,dict(seeds=seeds,policies=outcomes,full_course=True,deterministic=True,
                         feedback=meta.get("feedback",{}),retry_monitor_sha256=meta.get("retry_monitor_sha256"),episodes_sha256=digest(log)))
    return outcomes


def rank(item,scores):
    r = scores[item["label"]]
    strong = r["by_strength"]["1.0"]["rate"]
    return (r["mean_strength_success"],strong if strong is not None else -1.)


def official(root,out,records,seeds,device,workers,noise,feedback=None,retry_monitor_sha256=None):
    active = stage_control.settings("stack",feedback,precision=True)
    pin = stage_control.retry_fingerprint(active,retry_monitor_sha256)
    folders = {}
    for r in records:
        sha = r["weights_sha256"]
        if sha not in folders:
            controller = "metric_contact" if r["stage"]=="original_prefix" else "metric_stack"
            cases = [dict(case,robot=dict(case["robot"],action_noise_std_rad=noise)) for case in COURSE_CASES]
            plan = dict(task="stack",controller=controller,parameters={"artifact":r["path"],"device":device,
                        "feedback":deployed_feedback(r,active),**({"retry_monitor_sha256":pin} if pin else {})},seeds=seeds,
                        cases=cases,recording="trajectory",actuation_group="metric-stack-final-v1")
            folder = run_course_report({"jobs":[plan]},archive=out/("course-"+r["label"]),
                title=f"Stack · 课程评测 · {r['label']}",workers=workers,root=root)
            receipt = read(folder/"summary.json")
            if receipt["errors"] or receipt["completed"]!=len(seeds)*len(COURSE_CASES):
                raise ValueError(f"Incomplete official suite at {folder}")
            folders[sha] = folder
    result = out/"final-course.json"
    compare_course(result,{r["label"]:folders[r["weights_sha256"]] for r in records})
    write_json(result,dict(read(result),feedback=active,retry_monitor_sha256=pin))


def read_screen(path,base,meta):
    folder = path if path.is_dir() else path.parent
    protocol,scores = read(folder/"protocol.json"),read(folder/"development.json")
    if ([r["sha256"] for r in protocol["candidates"][:len(base)]]!=[r["sha256"] for r in base] or
            protocol["format"]!=policy.FORMAT or scores["episodes_sha256"]!=digest(folder/"development.jsonl")
            or scores["seeds"]!=protocol["development"] or
            protocol.get("feedback",{})!=meta.get("feedback",{}) or scores.get("feedback",{})!=meta.get("feedback",{}) or
            any(stage_control.recorded_retry_fingerprint(r)!=meta.get("retry_monitor_sha256") for r in (protocol,scores))):
        raise ValueError("Earlier Stack screening used different sources or outcomes")
    for r in protocol["candidates"]:
        score = scores["policies"][r["label"]]
        if (score["weights_sha256"]!=r["weights_sha256"] or
                score.get("feedback",{})!=deployed_feedback(r,meta.get("feedback",{}))):
            raise ValueError("Development results and candidate fingerprint disagree")
    previously = set(protocol["development"]+protocol["independent_strong"]+protocol["independent_course"]+
                     protocol["previously_exposed_layouts"])
    return folder,protocol,scores["policies"],previously


def evaluate(args):
    root,bc,out = args.root.resolve(),args.bc.resolve(),args.output.resolve()
    torch.set_num_threads(1)
    if (args.workers<1 or args.shortlist_top<1 or min(args.strong_count,args.course_count)<0
            or not args.final_from and args.dev_count<1 or args.action_noise<0 or not np.isfinite(args.action_noise)
            or min(args.dev_first,args.strong_first,args.course_first)<0):
        raise ValueError("Invalid paired Stack evaluation protocol")
    if args.final_from and (args.run or args.shortlist or args.checkpoint or args.development_only):
        raise ValueError("A final-from evaluation takes the two frozen development selections as-is")
    _,meta = policy.load_actor(bc,task="stack",device="cpu")
    requested = getattr(args,"feedback",None)
    inherited = meta.get("feedback")
    if requested is None and args.final_from:
        folder = args.final_from if args.final_from.is_dir() else args.final_from.parent
        inherited = read(folder/"protocol.json").get("feedback")
    active = stage_control.settings("stack",inherited if requested is None else requested,precision=True)
    prior_sources = list(args.shortlist)+([args.final_from] if args.final_from else [])
    profiles = [read((s if s.is_dir() else s.parent)/"protocol.json") for s in prior_sources]
    profiles.extend(read(f/"config.json") for f in args.run)
    pin = shared_retry_pin(active,meta,profiles,getattr(args,"retry_monitor_sha256",None),explicit_feedback=requested is not None)
    meta.update(feedback=active,retry_monitor_sha256=pin)
    zero = args.zero.resolve() if args.zero else bc.parent/"zero.pt"
    fit = bc.parent/"fit.json"
    if fit.is_file() and read(fit)["zero_sha256"] != digest(zero):
        raise ValueError("Zero-refinement baseline differs from the BC fit receipt")
    base = [artifact("bc",bc,meta,"metric_stack_physical_bc"),artifact("zero",zero,meta,"metric_stack_zero")]
    if args.original_prefix:
        base.append(original_artifact(root,meta))
    candidates = base.copy()
    excludes,domains,excluded_receipts = excluded_layouts(root,bc,meta,args.exclude_protocol)
    opened = set()
    sources = []
    names = {s for entry in args.checkpoint for s in entry.split(",")}
    for i,folder in enumerate(args.run,1):
        found,domain = frozen_run(folder.resolve(),bc,meta,names,i)
        if requested is None and any(r["artifact_feedback"]!=meta["feedback"] for r in found):
            raise ValueError("SAC and BC stage controls differ; set --feedback to specify the common evaluation recipe")
        candidates.extend(found)
        domains.add(domain)
    seen_screen = None
    for i,path in enumerate(args.shortlist,1):
        folder,old,scores,previous = read_screen(path.resolve(),base,meta)
        if seen_screen is not None and old["development"]!=seen_screen:
            raise ValueError("Shortlist source runs were not screened on common layouts")
        seen_screen = old["development"]
        opened.update(previous)
        domains.update(map(tuple,old["training_seed_domains"]))
        ranked = sorted((r for r in old["candidates"] if r["stage"]=="sac"),key=lambda item:rank(item,scores),reverse=True)
        seen = set()
        for item in ranked:
            if len(seen)>=args.shortlist_top:
                break
            if item["weights_sha256"] in seen:
                continue
            r = artifact(f"short{i}-{item['label']}",item["path"],meta,"sac",item["updates"])
            if r["sha256"]!=item["sha256"] or r["weights_sha256"]!=item["weights_sha256"] or r["updates"]<1:
                raise ValueError("A shortlisted Stack actor was replaced or has no optimization steps")
            candidates.append(r)
            seen.add(r["weights_sha256"])
        sources.append(dict(screen=str(folder),receipt_sha256=digest(folder/"development.json")))
    winner,rl = None,None
    if args.final_from:
        folder,old,scores,previous = read_screen(args.final_from.resolve(),base,meta)
        opened.update(previous)
        domains.update(map(tuple,old["training_seed_domains"]))
        chosen = read(folder/"selection.json")
        expected = choose(old["candidates"],scores)
        for name,target,key in (("selected","selected.pt",0),("best_rl","best-rl.pt",1)):
            value = chosen[name]
            if value != expected[key] or value is None:
                raise ValueError("Final Stack evaluation requires a complete frozen development ranking with RL updates")
            r = artifact(value["label"],folder/target,meta,value["stage"],value["updates"])
            verify_publication(r,value,chosen,name,meta["feedback"],meta.get("retry_monitor_sha256"))
            if name=="selected":
                winner = r
            else:
                rl = r
        sources.append(dict(ranking=str(folder),selection_sha256=digest(folder/"selection.json")))
    dev = [] if args.final_from else list(range(args.dev_first,args.dev_first+args.dev_count))
    s0 = args.strong_first+(2-args.strong_first)%3
    strong = [] if args.development_only else list(range(s0,s0+3*args.strong_count,3))
    course = [] if args.development_only else list(range(args.course_first,args.course_first+args.course_count))
    exposure = dev+strong+course
    if (not exposure or len(set(exposure))!=len(exposure) or set(exposure)&(excludes|opened)
            or any(lo<=s<lo+span for s in exposure for lo,span in domains)):
        raise ValueError("Evaluation layouts overlap each other, previous exposures, or a training domain")
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/"protocol.json",dict(format=policy.FORMAT,candidates=candidates,development=dev,independent_strong=strong,
        independent_course=course,previously_exposed_layouts=sorted(opened),training_seed_domains=sorted(domains),
        action_noise_rad=args.action_noise,source_receipts=excluded_receipts,sources=sources,
        feedback=meta["feedback"],original_prefix_feedback=prefix_feedback(meta["feedback"]),retry_monitor_sha256=pin,
        selection="full-task success equal-weighted by present strength; tie by strong success then stable input order",
        contact="three consecutive >=50mm two-pad ticks at pickup handoff; still loaded requires two pads on entering refinement"))
    if not args.final_from:
        score = physical(root,out/"development.json",meta,candidates,dev,args.device,args.workers,args.action_noise)
        winner,rl = choose(candidates,score)
    published = {key:freeze_actor(item,out/file,meta["feedback"],pin) for key,item,file in
                 (("selected",winner,"selected.pt"),("best_rl",rl,"best-rl.pt")) if item is not None}
    write_json(out/"selection.json",dict(selected=winner,best_rl=rl,published=published,feedback=meta["feedback"],retry_monitor_sha256=pin))
    if strong or course:
        final = base+([dict(rl,label="best_rl")] if rl else [])
        if strong:
            with strong_report(root,out,"stack","metric_stack",published["selected"],strong,args.action_noise,
                               args.device,args.workers,recording_required=True,feedback=meta["feedback"]) as (publish,stop_file):
                physical(root,out/"final-strong.json",meta,final,strong,args.device,args.workers,args.action_noise,
                         report=publish,stop_file=stop_file,
                         recording=AuditRecording(stop_file.parent,"metric_stack",winner["weights_sha256"]))
        if course:
            official(root,out,final,course,args.device,args.workers,args.action_noise,meta["feedback"],pin)
    return out


def choose(candidates,scores):
    trained = [r for r in candidates if r["stage"]=="sac" and r["updates"]>0]
    return (max((r for r in candidates if r["stage"]!="original_prefix"),key=lambda r:rank(r,scores)),
            max(trained,key=lambda r:rank(r,scores)) if trained else None)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=PROJECT_ROOT)
    p.add_argument("--bc",type=Path,required=True)
    p.add_argument("--zero",type=Path)
    p.add_argument("--original-prefix",action=argparse.BooleanOptionalAction,default=True,
                   help="Also run the original frozen metric_contact controller through its original release")
    p.add_argument("--run",type=Path,action="append",default=[])
    p.add_argument("--checkpoint",action="append",default=[])
    p.add_argument("--shortlist",type=Path,action="append",default=[])
    p.add_argument("--shortlist-top",type=int,default=3)
    p.add_argument("--final-from",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--dev-first",type=int,default=60000000)
    p.add_argument("--dev-count",type=int,default=36)
    p.add_argument("--strong-first","--test-first",type=int,default=86000000)
    p.add_argument("--strong-count","--test-count",type=int,default=36)
    p.add_argument("--course-first",type=int,default=87000000)
    p.add_argument("--course-count",type=int,default=0)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--action-noise",type=float,default=.003)
    p.add_argument("--exclude-protocol",type=Path,action="append",default=[])
    p.add_argument("--development-only",action="store_true")
    stage_control.cli(p)
    print(evaluate(p.parse_args(argv)),flush=True)


if __name__=="__main__":
    main()
