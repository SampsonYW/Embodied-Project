"""Physically calibrated, matched contact-skill search initialized from demonstrations."""
import json
from time import monotonic

import numpy as np

from embodied_project.policy.artifacts import digest
from embodied_project.workspace import write_json
from .movement import load_movement
from .rollouts import HANDOFF_M, carried_arms, skill_scores, summarize
from .search import layout_batches, propose
from .skill_search import AXES, physical_axes, poll_directions, select_probe


def paired_scores(task, first, second, skill):
    if first["seed"] != second["seed"]:
        raise ValueError("Skill rollouts must use matching physical resets")
    a, b = skill_scores(task, first, skill), skill_scores(task, second, skill)
    return [(a[arm], b[arm]) for arm in sorted(a.keys() & b.keys())]


def advances(task, old, new, skill):
    if [r["seed"] for r in old] != [r["seed"] for r in new]:
        raise ValueError("Unmatched validation layouts")
    before = {r["seed"] for r in old if r["success"]}
    after = {r["seed"] for r in new if r["success"]}
    if len(before) != len(after):
        return len(after) > len(before)
    pairs = [pair for a, b in zip(old, new, strict=True) for pair in paired_scores(task, a, b, skill)]
    return before == after and bool(pairs) and np.mean([b-a for a, b in pairs]) > .01


def _carry_candidates(task, initial, dev_seeds):
    """Alignment seeds only. Historical heights propose resets and never label new trials."""
    manifest, trace = initial.parent/"alignment.json", initial.parent/"trajectories.jsonl"
    if not manifest.is_file() or not trace.is_file():
        return set()
    allowed = set(json.loads(manifest.read_bytes())["training_seeds"]) - set(dev_seeds)
    candidates = set()
    with trace.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["seed"] not in allowed or row.get("partial"):
                continue
            hint = (carried_arms(task, row) if "handoff_held" in row else
                    any(h >= HANDOFF_M for h in row.get("handoff_m", {}).values()))
            if hint:
                candidates.add(row["seed"])
    return candidates


def _layouts(rng, count, attempt, historical, verified):
    anchors = list(range(100002, 100008))
    seeds = layout_batches(rng, 1, count, attempt, anchors)[0]
    # Preserve the rotating anchor and at least half fresh resets. Previous successes
    # are only reset IDs: both policies must execute the pick again from the beginning.
    for i in range((count+1)//2, count):
        for bank in (verified, historical):
            available = sorted(set(bank)-set(seeds))
            if available:
                matching = [s for s in available if s%3 == seeds[i]%3]
                seeds[i] = int(rng.choice(matching or available))
                break
    return seeds


def _action_metrics(rows):
    measured = [r for r in rows if r.get("probe_action_count", 0) > 0]
    n = sum(r["probe_action_count"] for r in measured)
    if not n:
        return dict(probe_action_count=0, probe_action_rms_rad=None, probe_action_max_rad=None)
    squared = sum(r["probe_action_count"] * r["probe_action_rms_rad"]**2 for r in measured)
    return dict(probe_action_count=n, probe_action_rms_rad=float(np.sqrt(squared/n)),
                probe_action_max_rad=max(r["probe_action_max_rad"] for r in measured))


def _development_panel(runner, task, initial_model, rows):
    seeds = [row["seed"] for row in rows]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Contact RL requires nonempty, unique paired development layouts")
    required = ("handoff_m", "handoff_held") if task == "lift" else ("handoff_m", "handoff_held", "placement_sample")

    def complete(row):
        return (not row.get("partial") and "success" in row and "return" in row
                and all(isinstance(row.get(k), dict) for k in required))

    if all(complete(row) for row in rows):
        return rows, 0
    fresh = runner.run([(initial_model, s) for s in seeds])
    if any(row.get("partial") for row in fresh):
        raise InterruptedError("Development baseline remeasurement interrupted")
    if ([row.get("seed") for row in fresh] != seeds or not all(complete(row) for row in fresh)):
        raise ValueError("Remeasured development baseline is incomplete or has unmatched layouts")
    return fresh, sum(row["steps"] for row in fresh)


def fit_online(runner, initial, dev_rows, directory, options, seed):
    directory.mkdir(parents=True, exist_ok=False)
    task = json.loads(initial.read_bytes())["task"]
    base = load_movement(initial, task)
    if base["stage"] not in ("imitation", "sim_imitation"):
        raise ValueError("Contact RL requires a fitted movement checkpoint")
    parent = digest(initial)
    weights = np.asarray(base["weights"], dtype=np.float32)

    def model(w):
        return dict(base, weights=w.tolist(), stage="reinforcement", parent_sha256=parent)

    method = options.get("search_method", "physical_poll")
    if method not in ("physical_poll", "gaussian_control"):
        raise ValueError(f"Unknown skill search method {method!r}")
    width, count = options["layouts"], options["directions"]
    if min(width, count) < 1:
        raise ValueError("Skill search requires positive layout and direction counts")
    basis = {}
    if method == "physical_poll":
        for skill in (("pick",) if task == "lift" else ("pick", "place")):
            basis[skill] = physical_axes(task, skill, options.get("cartesian_step_m", .003),
                                         options.get("jaw_step_rad", .045))
        write_json(directory/"physical-axes.json", dict(axis_order=AXES,
            frame="radial/tangential/up; finite FK at the demonstrated peak-phase pose",
            cartesian_step_m=options.get("cartesian_step_m", .003), jaw_step_rad=options.get("jaw_step_rad", .045),
            by_skill={skill:v.calibration for skill, v in basis.items()}))

    best = directory/"candidate.json"
    write_json(directory/"initial.json", model(weights))
    write_json(best, model(weights))
    rng = np.random.default_rng(seed)
    dev_rows, validation_steps = _development_panel(runner, task, base, dev_rows)
    dev_seeds = [r["seed"] for r in dev_rows]
    historical = _carry_candidates(task, initial, dev_seeds)
    verified = set()
    radius = {"pick": 1., "place": 1.}
    spent = 0.
    budget = options["search_seconds"] or float("inf")
    steps = accepts = 0
    possible = width * (2 if task == "sort" else 1)
    with (directory/"metrics.jsonl").open("x", encoding="utf-8") as metrics, \
            (directory/"episodes.jsonl").open("x", encoding="utf-8") as episodes:
        def report(attempt, skill, *, reason, completed=True, accepted=False, norm=0., proposal=None, **extra):
            retained = directory/f"retained-{attempt:03}.json"
            if completed:
                write_json(retained, model(weights))
            record = dict(attempt=attempt, skill=skill, search_method=method, reason=reason,
                completed=completed, partial=not completed, training_env_steps=steps, validation_env_steps=validation_steps,
                search_seconds=spent, training_carry_layouts=len(verified), historical_carry_candidates=len(historical),
                matched_skill_pairs=0, update_norm=norm, accepted=bool(accepted), accepted_updates=accepts,
                retained_sha256=digest(retained) if completed else None, retained=summarize(task, dev_rows),
                proposed=summarize(task, proposal) if proposal else None)
            record.update(extra)
            print(json.dumps(record), file=metrics, flush=True)

        report(0, "initial", reason="initial")
        for attempt in range(1, options["iterations"]+1):
            if runner.stop_file.exists() or spent >= budget:
                break
            skill = "pick" if task == "lift" or attempt%2 == 1 else "place"
            block = slice(0, 3) if skill == "pick" else slice(3, 5)
            layouts = _layouts(rng, width, attempt, historical if skill == "place" else (),
                               verified if skill == "place" else ())
            if set(layouts) & set(dev_seeds):
                raise ValueError("Training and development layouts must be disjoint")
            if method == "physical_poll":
                vectors, deltas = poll_directions(basis[skill], count, rng)
                deltas *= radius[skill]
                labels = [dict(axes=v.tolist(), radius=radius[skill]) for v in vectors]
            else:
                directions = rng.standard_normal((count, *weights[block].shape)).astype(np.float32)
                deltas = np.zeros((count, *weights.shape), dtype=np.float32)
                deltas[:, block] = options["noise"] * directions
                labels = [dict(gaussian_direction=i, noise=options["noise"]) for i in range(count)]
            entries = []
            reference = weights.tolist()
            for delta in deltas:
                for sign in (1, -1):
                    probe = dict(model(weights + sign*delta), _probe_reference_weights=reference)
                    entries.extend((probe, s) for s in layouts)
            start = monotonic()
            rows = runner.run(entries, deadline=start+budget-spent)
            spent += monotonic()-start
            steps += sum(r["steps"] for r in rows)
            for i, row in enumerate(rows):
                direction = i//(2*width)
                print(json.dumps(dict(row, attempt=attempt, skill=skill, direction=direction,
                    sign=1 if i//width%2 == 0 else -1)), file=episodes)
                if not row.get("partial") and carried_arms(task, row):
                    verified.add(row["seed"])
            episodes.flush()
            if len(rows) != len(entries) or any(r.get("partial") for r in rows):
                report(attempt, skill, completed=False, reason="search_interrupted")
                break
            paired = []
            for i in range(count):
                group = rows[2*i*width:2*(i+1)*width]
                pairs = [pair for a, b in zip(group[:width], group[width:], strict=True)
                         for pair in paired_scores(task, a, b, skill)]
                paired.append(pairs)
                labels[i].update(_action_metrics(group))
            chosen, stats = select_probe(paired, possible)
            details = dict(matched_skill_pairs=sum(len(p) for p in paired), layouts=layouts,
                           directions=[dict(**label, **stat) for label, stat in zip(labels, stats, strict=True)])
            if chosen is None:
                reason = "flat_paired_returns" if details["matched_skill_pairs"] else "no_matched_handoff"
                report(attempt, skill, reason=reason, **details)
                continue
            if method == "physical_poll":
                index, sign = chosen
                # Re-evaluate precisely the signed policy actually sampled in training.
                candidate_weights = weights + sign*deltas[index]
                details.update(selected_direction=index, selected_sign=sign)
            else:
                valid = [i for i, p in enumerate(paired) if p]
                if len(valid) < 2:
                    report(attempt, skill, reason="insufficient_directions", **details)
                    continue
                returns = np.array([np.mean(paired[i], axis=0) for i in valid])[:, :, None]
                candidate_weights = weights.copy()
                change, _ = propose(np.zeros_like(weights[block]), directions[valid], returns,
                                    options["step_size"], options["max_update_norm"])
                candidate_weights[block] += change
            candidate = model(candidate_weights)
            proposal = runner.run([(candidate, s) for s in dev_seeds])
            validation_steps += sum(r["steps"] for r in proposal)
            if len(proposal) != len(dev_seeds) or any(r.get("partial") for r in proposal):
                report(attempt, skill, completed=False, reason="validation_interrupted", **details)
                break
            accepted = advances(task, dev_rows, proposal, skill)
            norm = float(np.linalg.norm(candidate_weights-weights))
            write_json(directory/f"proposal-{attempt:03}.json", candidate)
            if accepted:
                weights, dev_rows = candidate_weights, proposal
                accepts += 1
                write_json(best, candidate)
            elif method == "physical_poll":
                radius[skill] = max(.25, .5*radius[skill])
            report(attempt, skill, reason="accepted" if accepted else "development_rejected",
                   accepted=accepted, norm=norm, proposal=proposal, **details)
    return best
