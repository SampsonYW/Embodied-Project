"""Diagnose paired contact search from recorded probes, optionally replaying each pre-update policy."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.hybrid.movement import load_movement
from embodied_project.strategies.hybrid.rollouts import Rollouts, carried_arms, skill_scores
from embodied_project.strategies.hybrid.skill_search import select_probe
from embodied_project.workspace import PROJECT_ROOT, write_json


EPS = 1e-8  # Same zero-gain tolerance as select_probe.


def records(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def action_size(rows):
    measured = [r for r in rows if r.get("probe_action_count", 0) > 0]
    n = sum(r["probe_action_count"] for r in measured)
    return dict(measured_ticks=n,
                rms_rad=float(np.sqrt(sum(r["probe_action_count"] * r["probe_action_rms_rad"]**2
                                          for r in measured) / n)) if n else None,
                max_rad=max((r["probe_action_max_rad"] for r in measured), default=None))


def preterminal(task, row, skill):
    if skill == "pick":
        # A height at the end of lift precedes the subsequent task outcome in Stack/Sort.
        return row.get("handoff_m", {})
    result = {}
    for arm in carried_arms(task, row):
        point = row.get("placement_sample", {}).get(arm)
        if point is not None:
            distance = np.hypot(point["offset_m"], point["height_gap_m"]) if task == "stack" else point["outside_target_m"]
            result[arm] = -float(distance)
    return result


def matched(task, skill, first, second):
    a = skill_scores(task, first, skill)
    b = skill_scores(task, second, skill)
    arms = sorted(a.keys() & b.keys())
    early_a, early_b = preterminal(task, first, skill), preterminal(task, second, skill)
    early_arms = sorted(early_a.keys() & early_b.keys())
    return dict(seed=first["seed"], score_pairs={arm: [a[arm], b[arm]] for arm in arms},
                preterminal_delta_m=float(np.mean([early_a[k] - early_b[k] for k in early_arms])) if early_arms else None,
                first_success=first["success"], second_success=second["success"])


def paired_gain(row):
    pairs = row["score_pairs"].values()
    return sum(a-b for a,b in pairs) if pairs else None


def sign(value):
    if value is None:
        return "unobserved"
    return "first" if value > EPS else "second" if value < -EPS else "tie"


def agreement(pairs, *, early=False):
    table = {stage: {outcome: 0 for outcome in ("first_only", "second_only", "both_success", "both_failure")}
             for stage in ("first", "second", "tie", "unobserved")}
    for row in pairs:
        stage = sign(row["preterminal_delta_m"] if early else paired_gain(row))
        a, b = row["first_success"], row["second_success"]
        outcome = ("both_success" if a else "both_failure") if a == b else ("first_only" if a else "second_only")
        table[stage][outcome] += 1
    correct = table["first"]["first_only"] + table["second"]["second_only"]
    wrong = table["first"]["second_only"] + table["second"]["first_only"]
    return dict(counts=table, decisive_aligned=correct, decisive_opposed=wrong,
                aligned_fraction=correct/(correct+wrong) if correct+wrong else None)


def terminal_outcomes(pairs):
    first_only = [r["seed"] for r in pairs if r["first_success"] and not r["second_success"]]
    second_only = [r["seed"] for r in pairs if r["second_success"] and not r["first_success"]]
    return dict(layouts=len(pairs), first_successes=sum(r["first_success"] for r in pairs),
                second_successes=sum(r["second_success"] for r in pairs),
                first_only_layouts=first_only, second_only_layouts=second_only,
                terminal_net_successes=len(first_only)-len(second_only))


def comparison(pairs, possible_arms):
    skill_diffs = [a-b for r in pairs for a,b in r["score_pairs"].values()]
    return dict(**terminal_outcomes(pairs), matched_arm_layouts=len(skill_diffs),
                equal_score_arm_layouts=sum(abs(d) <= EPS for d in skill_diffs),
                paired_skill_gain_per_scheduled_arm_layout=sum(skill_diffs)/(possible_arms*len(pairs)) if pairs else None,
                paired_skill_gain_per_matched_arm_layout=float(np.mean(skill_diffs)) if skill_diffs else None,
                original_score_vs_terminal=agreement(pairs), preterminal_geometry_vs_terminal=agreement(pairs, early=True))


def place_handoffs(task, indexed, layouts):
    result = {}
    for seed in layouts:
        probes = [r for (direction, layout, polarity), r in indexed.items() if layout == seed]
        arms = {}
        for arm in (("right", "left") if task == "sort" else ("right",)):
            held = [bool(r["handoff_held"].get(arm, False)) for r in probes if "handoff_held" in r]
            heights = [r["handoff_m"][arm] for r in probes if arm in r.get("handoff_m", {})]
            arms[arm] = dict(signed_rollouts=len(probes), held_true=sum(held), held_false=len(held)-sum(held),
                             held_unknown=len(probes)-len(held), held_disagrees=bool(held and any(held) != all(held)),
                             measured_heights=len(heights), min_height_m=min(heights, default=None),
                             max_height_m=max(heights, default=None),
                             height_spread_m=max(heights)-min(heights) if heights else None)
        result[seed] = arms
    return result


def layout_winners(task, skill, finished, layouts, directions, centers):
    winners = {}
    for s in layouts:
        scores = {(i, p):skill_scores(task, finished[i,s,p], skill)
                  for i in range(len(directions)) for p in (1, -1)}
        support = set.intersection(*(set(v) for v in scores.values()))
        if centers is not None:
            support.intersection_update(skill_scores(task, centers[s], skill))
        choices = []
        if support:
            values = {k:sum(v[a] for a in support)/len(support) for k,v in scores.items()}
            best = max(values.values())
            choices = [key for key,value in values.items() if best - value <= EPS]
        winners[s] = dict(common_arms=sorted(support), maximizing_probes=choices)
    unique = [(s, r["maximizing_probes"][0]) for s,r in winners.items() if len(r["maximizing_probes"]) == 1]
    opposed = [dict(layouts=[a,b], direction=i, first_sign=p, second_sign=q, axes=directions[i]["axes"])
               for (a, (i,p)), (b, (j,q)) in combinations(unique, 2) if i == j and p == -q]
    return dict(by_layout=winners, layouts_with_unique_best=len(unique),
                layout_pairs_with_two_unique_winners=len(unique)*(len(unique)-1)//2,
                opposite_sign_same_direction_pairs=opposed)


def compare_with_centers(task, skill, finished, centers, logged, n_directions, layouts, arms):
    pairs, alternatives = {}, []
    for i in range(n_directions):
        for polarity in (1, -1):
            rows = [matched(task, skill, finished[i,s,polarity], centers[s]) for s in layouts]
            pairs[i, polarity] = rows
            alternatives.append(dict(direction=i, sign=polarity, versus_center=comparison(rows, arms), paired_layouts=rows))
    counterexamples = []
    if logged is None:
        return dict(all_signed_probes=alternatives, selected_counterexamples=[], no_selected_probe=True)
    selected = pairs[logged]
    for entry in alternatives:
        idx = entry["direction"], entry["sign"]
        if idx == logged:
            continue
        alt = pairs[idx]
        # Compare both candidates to the same center, on exactly the same arm/layout support.
        common = {}
        diffs = {}
        for a, b in zip(selected, alt, strict=True):
            keys = sorted(a["score_pairs"].keys() & b["score_pairs"].keys())
            common[a["seed"]] = keys
            diffs[a["seed"]] = [(a["score_pairs"][k][0] - a["score_pairs"][k][1],
                                 b["score_pairs"][k][0] - b["score_pairs"][k][1]) for k in keys]
        def contrast(keep):
            deltas = [x for s in keep for x in diffs[s]]
            if not deltas:
                return dict(matched_arm_layouts=0, selected_gain=None, alternative_gain=None, counterexample=None)
            sel, other = np.sum(deltas, axis=0) / (arms*len(keep))
            return dict(matched_arm_layouts=len(deltas), selected_gain=float(sel), alternative_gain=float(other),
                        counterexample=bool(sel <= 0. and other > EPS))
        audit = contrast(layouts)
        entry["common_support_with_selected"] = dict(**audit, eligible_arms_by_layout=common)
        if not audit["counterexample"]:
            continue
        terminal_selected = [r for r in selected if common[r["seed"]]]
        terminal_alt = [r for r in alt if common[r["seed"]]]
        omitted = {s:contrast([other for other in layouts if other != s]) for s in layouts}
        counterexamples.append(dict(direction=idx[0], sign=idx[1], **audit, eligible_arms_by_layout=common,
            selected_vs_center_common_layouts=terminal_outcomes(terminal_selected),
            alternative_vs_center_common_layouts=terminal_outcomes(terminal_alt),
            selected_vs_center_all_layouts=terminal_outcomes(selected),
            alternative_vs_center_all_layouts=terminal_outcomes(alt),
            leave_one_layout_out=omitted, omissions_preserving_counterexample=sum(d["counterexample"] is True for d in omitted.values())))
    return dict(all_signed_probes=alternatives, selected_counterexamples=counterexamples, no_selected_probe=False)


def analyze_attempt(task, metric, rows, prior, already_seen, centers=None):
    skill = metric["skill"]
    attempt = metric["attempt"]
    indexed = {}
    for r in rows:
        if r["attempt"] != attempt or r["skill"] != skill or r["sign"] not in (-1, 1):
            raise ValueError(f"Inconsistent episode labels in attempt {attempt}")
        key = r["direction"], r["seed"], r["sign"]
        if key in indexed:
            raise ValueError(f"Duplicate signed probe in attempt {attempt}: {key}")
        indexed[key] = r
    started = sorted({r["seed"] for r in rows if r["steps"] > 0})
    finished = {k:r for k,r in indexed.items() if not r.get("partial")}
    layouts = sorted({r["seed"] for r in finished.values()})
    proposal = metric.get("proposed")
    result = dict(attempt=attempt, skill=skill, completed=metric["completed"], reason=metric["reason"],
                  scheduled_or_logged_seeds=sorted({r["seed"] for r in rows}), unique_started_layouts=len(started),
                  unique_complete_layouts=len(layouts), completed_layout_ids=layouts,
                  new_completed_layout_ids=sorted(set(layouts)-already_seen), complete_signed_rollouts=len(finished),
                  partial_signed_rollouts=len(rows)-len(finished), measured_action=action_size(finished.values()),
                  development=dict(decision=("accepted" if metric["accepted"] else "rejected") if proposal else "not_evaluated",
                      prior_successes=prior["retained"]["successes"], proposed_successes=proposal["successes"] if proposal else None,
                      retained_successes=metric["retained"]["successes"], layouts=metric["retained"]["episodes"]))
    if not metric["completed"]:
        return result
    arms = 2 if task == "sort" else 1
    directions = metric["directions"]
    if sorted(metric["layouts"]) != layouts or len(finished) != 2*len(directions)*len(layouts):
        raise ValueError(f"Incomplete or mismatched scheduled layout panel at attempt {attempt}")
    all_pairs, by_direction = [], []
    for i, entry in enumerate(directions):
        pairs = [matched(task, skill, finished[i,s,1], finished[i,s,-1]) for s in layouts]
        report = comparison(pairs, arms)
        if not np.isclose(entry["paired_gain"], report["paired_skill_gain_per_scheduled_arm_layout"], atol=1e-8, rtol=1e-6):
            raise ValueError(f"Recorded and reconstructed original skill gains disagree at attempt {attempt}, direction {i}")
        report.update(direction=i, radius=entry["radius"], axes=entry["axes"], plus_minus_pairs=pairs,
                      plus_actions=action_size(finished[i,s,1] for s in layouts),
                      minus_actions=action_size(finished[i,s,-1] for s in layouts))
        all_pairs.extend(pairs)
        by_direction.append(report)
    def choose(omit=None):
        scored = [[v for p in r["plus_minus_pairs"] if p["seed"] != omit for v in p["score_pairs"].values()]
                  for r in by_direction]
        denominator = arms*(len(layouts) - int(omit is not None))
        return select_probe(scored, denominator)[0] if denominator else None
    logged = (metric["selected_direction"], metric["selected_sign"]) if "selected_direction" in metric else None
    if choose() != logged:
        raise ValueError(f"Logged signed direction disagrees with reconstructed ranking at attempt {attempt}")
    result.update(directions=by_direction, original_score_vs_terminal=agreement(all_pairs),
                  preterminal_geometry_vs_terminal=agreement(all_pairs, early=True),
                  common_support_layout_winners=layout_winners(task, skill, finished, layouts, directions, centers),
                  radius=directions[0]["radius"], at_configured_radius_floor=directions[0]["radius"] <= .25+EPS)
    if skill == "place":
        result["upstream_handoffs_by_layout"] = place_handoffs(task, finished, layouts)
    if centers is not None:
        result["replayed_center_successes"] = sum(r["success"] for r in centers.values())
        result["center_comparisons"] = compare_with_centers(task, skill, finished, centers, logged, len(directions), layouts, arms)
    if logged is not None:
        i, polarity = logged
        selected = [finished[i,s,polarity] for s in layouts]
        vs_opposite = [matched(task, skill, r, finished[i,r["seed"],-polarity]) for r in selected]
        effects = {r["seed"]: abs(paired_gain(r) or 0.) for r in vs_opposite}
        mass = sum(effects.values())
        omitted = {s:choose(s) for s in layouts}
        result["selection"] = dict(direction=i, sign=polarity, action=action_size(selected),
            versus_opposite=comparison(vs_opposite, arms),
            max_layout_share_of_absolute_skill_gain=max(effects.values())/mass if mass else None,
            max_contributing_layouts=[s for s in layouts if effects[s] == max(effects.values())] if mass else [],
            leave_one_layout_out_winners=omitted, omissions_preserving_winner=sum(v == logged for v in omitted.values()))
        if centers is not None:
            vs_center = [matched(task, skill, r, centers[r["seed"]]) for r in selected]
            result["selection"]["versus_replayed_center"] = dict(**comparison(vs_center, arms), paired_layouts=vs_center)
    return result


def load_runs(study, protocol):
    runs = {}
    for opt_seed in protocol["optimization_seeds"]:
        folder = study / f"revised-{opt_seed}"
        metrics = records(folder / "metrics.jsonl")
        if [r["attempt"] for r in metrics] != list(range(len(metrics))) or not metrics:
            raise ValueError(f"{folder}: missing or out-of-order metrics")
        if any(r["search_method"] != "physical_poll" for r in metrics):
            raise ValueError(f"{folder}: expected signed physical probes")
        episodes = defaultdict(list)
        for row in records(folder / "episodes.jsonl"):
            episodes[row["attempt"]].append(row)
        runs[opt_seed] = (folder, metrics, episodes)
    return runs


def replay_centers(root, study, protocol, runs, device, workers, reuse=None):
    models, panels = {}, {}
    needed = {}
    for seed, (folder, metrics, _) in runs.items():
        for old, new in zip(metrics, metrics[1:]):
            if not new["completed"]:
                continue
            source = folder / f"retained-{old['attempt']:03}.json"
            key = digest(source)
            if key != old["retained_sha256"]:
                raise ValueError(f"{source}: pre-update checkpoint checksum mismatch")
            if key not in models:
                models[key] = load_movement(source, protocol["task"])
            panels[seed, new["attempt"]] = key, new["layouts"]
            needed.update({(key, s): None for s in new["layouts"]})
    ids = list(needed)
    if reuse is None:
        with Rollouts(root, device, workers, protocol.get("action_noise_std_rad", .003), study / "stop.request") as runner:
            rows = runner.run([(models[key], s) for key, s in ids])
    else:
        saved = json.loads(reuse.read_bytes())
        if saved["protocol_sha256"] != digest(study / "protocol.json") or saved["task"] != protocol["task"]:
            raise ValueError("The saved center evaluation used a different protocol")
        cached = {}
        for item in saved["replayed_centers"]:
            row = dict(item)
            key = row.pop("pre_update_sha256"), row["seed"]
            if key in cached:
                raise ValueError(f"Duplicate saved center replay for {key}")
            cached[key] = row
        missing = set(ids) - cached.keys()
        if missing:
            raise ValueError(f"The saved evaluation lacks {len(missing)} requested center/layout pairs")
        rows = [cached[key] for key in ids]
    for (key, s), row in zip(ids, rows, strict=True):
        if row.get("partial") or row["seed"] != s:
            raise ValueError("Interrupted or mismatched center replay")
        needed[key, s] = row
    lookup = {where: {s:needed[key,s] for s in seeds} for where, (key, seeds) in panels.items()}
    raw = [dict(pre_update_sha256=key, **needed[key,s]) for key,s in ids]
    return lookup, raw


def diagnose(root, study, *, replay=False, reuse_centers=None, device="cpu", workers=2):
    if workers < 1:
        raise ValueError("Expected positive rollout worker count")
    path = study / "protocol.json"
    protocol = json.loads(path.read_bytes())
    task = protocol["task"]
    runs = load_runs(study, protocol)
    has_centers = replay or reuse_centers is not None
    centers, replayed = replay_centers(root, study, protocol, runs, device, workers, reuse_centers) if has_centers else ({}, [])
    results, all_layouts = {}, set()
    for seed, (folder, metrics, episodes) in runs.items():
        attempts, seen = [], set()
        for previous, metric in zip(metrics, metrics[1:]):
            attempt = metric["attempt"]
            report = analyze_attempt(task, metric, episodes[attempt], previous, seen, centers.get((seed, attempt)))
            seen.update(report["completed_layout_ids"])
            attempts.append(report)
        all_layouts.update(seen)
        by_skill = {}
        for skill in ("pick", "place"):
            completed = [r for r in attempts if r["skill"] == skill and r["completed"]]
            if not completed:
                continue
            pairs = [p for r in completed for direction in r["directions"] for p in direction["plus_minus_pairs"]]
            floor = [r for r in completed if r["at_configured_radius_floor"]]
            by_skill[skill] = dict(completed_attempts=len(completed), unique_physical_layouts=len({r["seed"] for r in pairs}),
                signed_direction_layout_pairs=len(pairs), original_score_vs_terminal=agreement(pairs),
                preterminal_geometry_vs_terminal=agreement(pairs, early=True),
                observed_minimum_radius=min(r["radius"] for r in completed), attempts_at_radius_floor=[r["attempt"] for r in floor],
                measured_actions_at_floor=action_size(
                    a for r in floor for a in episodes[r["attempt"]] if not a.get("partial")),
                development_decisions=dict(Counter(r["development"]["decision"] for r in completed)))
            by_skill[skill]["layout_pairs_with_two_unique_winners"] = sum(
                r["common_support_layout_winners"]["layout_pairs_with_two_unique_winners"] for r in completed)
            by_skill[skill]["opposite_sign_same_direction_layout_pairs"] = sum(
                len(r["common_support_layout_winners"]["opposite_sign_same_direction_pairs"]) for r in completed)
            if has_centers:
                by_skill[skill]["counterexample_attempts"] = [r["attempt"] for r in completed
                    if r["center_comparisons"]["selected_counterexamples"]]
        results[seed] = dict(attempts=attempts, unique_completed_layouts=len(seen), completed_layout_ids=sorted(seen),
                             by_skill=by_skill, pending_log_attempts=sorted(set(episodes)-set(range(len(metrics)))),
                             log_sha256={name: digest(folder / name) for name in ("metrics.jsonl", "episodes.jsonl")})
    output = study / "search_diagnosis.json"
    write_json(output, dict(task=task, protocol_sha256=digest(path), unique_completed_layouts=len(all_layouts),
        runs=results, replayed_center_episodes=len(replayed), replayed_centers=replayed,
        interpretation=dict(training_comparator="Each signed direction was compared with its opposite on shared resets. The retained center was not rolled out in the original training screen.",
            replay="Each optional center replay uses the pre-attempt weights, the original training layout and the original actuator noise.",
            outcome="Terminal net successes are wins minus losses within a pair. Direction/layout observations and training attempts reuse physical layouts.",
            original_score="The placement score contains the terminal success flag; its agreement with task success is descriptive and partly mechanical.",
            preterminal="Pick uses end-of-lift height and place uses negative pre-release geometric error in meters, on commonly observed arms. Geometry ties and missing values are explicit.",
            actions="RMS and maximum are issued joint-command differences versus the center action on the probe's own observations, after clipping, across the changed phases.")))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--replay-centers", action="store_true")
    source.add_argument("--reuse-centers", type=Path, help="Read center trajectories from a previous diagnosis for this protocol")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="cpu")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    print(diagnose(args.root.resolve(), args.study.resolve(), replay=args.replay_centers, reuse_centers=args.reuse_centers,
                   device=args.device, workers=args.workers), flush=True)


if __name__ == "__main__":
    main()
