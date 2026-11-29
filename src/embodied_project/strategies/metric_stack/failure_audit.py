"""Summarize a fixed strong Stack BC panel and an optional earlier alignment probe."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def rows_at(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def median_mm(values):
    return float(np.median(values)*1000) if values else None


def stage(row,key):
    return row["stage_feedback"].get(key) or {}


def summarize(rows):
    failures = [r for r in rows if not r["success"]]
    reached = [r for r in rows if r["decisions"] > 0]
    opened = [r for r in reached if r["release_started"]]
    after = [r for r in opened if not r["success"]]
    groups = {}
    for outcome in (True,False):
        group = [r for r in opened if r["success"] == outcome]
        sensed = [stage(r,"release_verification")["before_open"] for r in group]
        groups["success" if outcome else "failed"] = dict(n=len(group),
            visual_xy_within_6mm_before_open=sum(v["xy_norm_m"]<=.006 for v in sensed),
            median_preopen_visual_xy_mm=median_mm([v["xy_norm_m"] for v in sensed]),
            median_preopen_visual_abs_gap_mm=median_mm([abs(v["gap_m"]) for v in sensed]),
            median_terminal_true_xy_mm=median_mm([r["final_xy_m"] for r in group]))
    return dict(layouts=len(rows),successes=sum(r["success"] for r in rows),failed=len(failures),
        no_precision=len(rows)-len(reached),entered=len(reached),
        two_pads_at_entry=sum(r["placement_handoff"]["fingers"]==2 for r in reached),
        positive_continuous_lift_verification=sum(bool((r["lift_handoff"] or {}).get("two_finger_held")) for r in rows),
        entered_without_continuous_lift_verification=sum(not (r["lift_handoff"] or {}).get("two_finger_held",False) for r in reached),
        stopped_inside_precision=sum(not r["release_started"] and not r["success"] for r in reached),
        opened=len(opened),post_open_failures=len(after),
        failure_reasons=dict(Counter((r["stage_feedback"].get("control_failure") or r["rejection"] or "course_timeout") for r in failures)),
        after_open=dict(terminal_over_6mm=sum(r["final_xy_m"]>.006 for r in after),
            supported=sum(r["final_supported"] for r in after),unsupported=sum(not r["final_supported"] for r in after),
            supported_stable_clear_outside_6mm=sum(r["final_supported"] and r["final_stable"] and
                not r["final_robot_contact"] and r["final_xy_m"]>.006 for r in after),
            robot_still_touching=sum(r["final_robot_contact"] for r in after),
            post_place_results=dict(Counter(stage(r,"post_placement").get("result","unfinished") for r in after))),
        release=dict(voted=sum(r["release_by_vote"] for r in opened),forced=sum(r["forced_release"] for r in opened),
            eligible=sum(bool(stage(r,"release_verification").get("eligible")) for r in opened),
            early_corrections=sum(bool(stage(r,"release_verification").get("triggered")) for r in opened),
            scripted_preopen_recenter=sum(bool(stage(r,"placement_guard").get("recenter_ticks")) for r in reached),
            post_place_checks=sum(bool(stage(r,"post_placement")) for r in opened),
            post_place_attempts=sum(bool(stage(r,"post_placement").get("attempted")) for r in opened),
            wins_after_post_place_attempt=sum(r["success"] and bool(stage(r,"post_placement").get("attempted")) for r in opened),
            post_place_insufficient_time=sum(stage(r,"post_placement").get("result")=="insufficient_time" for r in opened),
            timeout=sum(r["course_timeout"] for r in rows),max_steps=max(r["steps"] for r in rows)),
        release_conditions=groups)


def prior_geometry(layouts):
    result={}
    for name,strong_only in (("all",False),("strong",True)):
        baseline=[x["branches"]["bc"] for x in layouts if x["branches"]["bc"]["entered"] and (not strong_only or x["strength"]==1.)]
        fields={}
        for event,pairs in (("entry",[(r["entry"]["true_error_m"],r["entry"]["visual_error_m"]) for r in baseline]),
                            ("early_actions",[(a["true_before_m"],a["visual_before_m"]) for r in baseline for a in r["early_actions"]])):
            if not pairs:
                continue
            errors=np.array([np.array(v)-t for t,v in pairs])*1000
            fields[event]=dict(samples=len(pairs),independent_layouts=len(baseline),
                median_xy_measurement_error_mm=float(np.median(np.linalg.norm(errors[:,:2],axis=1))),
                median_abs_gap_measurement_error_mm=float(np.median(abs(errors[:,2]))),
                median_visual_minus_truth_mm=np.median(errors,axis=0).tolist())
        result[name]=fields
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--monitor",type=Path,required=True,help="Completed fixed strong development-panel bc.json")
    p.add_argument("--prior-probe",type=Path,help="Optional older training probe layouts.jsonl with time-matched geometry")
    p.add_argument("--output",type=Path)
    args=p.parse_args(argv)
    monitor=json.loads(args.monitor.read_bytes())
    path=args.monitor.with_suffix(".jsonl")
    rows=rows_at(path)
    if (monitor["task"]!="stack" or monitor["stage"]!="metric_stack_physical_bc" or monitor["layouts"]!=len(rows)
            or not all(r["strength"]==1. and not r["partial"] for r in rows)
            or [r["seed"] for r in rows]!=monitor["seeds"] or len({r["seed"] for r in rows})!=len(rows)
            or sum(r["success"] for r in rows)!=monitor["successes"]
            or sha256(path.read_bytes()).hexdigest()!=monitor["episodes_sha256"]):
        raise ValueError("The fixed Stack BC monitoring receipt and physics rows disagree")
    result=dict(episodes_sha256=monitor["episodes_sha256"],panel=summarize(rows))
    if args.prior_probe:
        result["prior_probe_sha256"]=sha256(args.prior_probe.read_bytes()).hexdigest()
        result["prior_geometry"]=prior_geometry(rows_at(args.prior_probe))
    rendered=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(rendered+"\n",encoding="utf-8")
    else:
        print(rendered)


if __name__=="__main__":
    main()
