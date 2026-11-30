"""Course cards are a projection of the normal-condition reports in the published index."""
from embodied_project.experiments.runs import read_json, read_run
from embodied_project.tasks import TASKS


def example(row):
    return {"id": row["trajectory_id"], "frame": row["steps"]} if row else None


def course_results(root):
    """Only the normal reports named in the published evaluation index belong to the course page."""
    index = read_json(root / "outputs/evaluation/index.json", {})
    tasks = {task: None for task, layout in TASKS.items() if layout.course_benchmark}
    for task in tasks:
        entry = index.get(task, {}).get("normal")
        if not entry:
            continue
        key = "e~" + entry["directory"]
        try:
            run = read_run(root, key)
        except FileNotFoundError:
            continue  # An archived report is absent until restored.
        source = run["request"].get("provenance", {})
        jobs = run["config"].get("jobs", [])
        if (run["kind"] != "evaluation" or run["state"] != "completed" or len(jobs) != 1
                or jobs[0]["task"] != task or source.get("source_id") != key or source.get("task") != task
                or source.get("condition") != "normal" or not source.get("deployment_sha256")
                or source.get("frozen_release", {}).get("sha256") != source["deployment_sha256"]):
            continue
        job = jobs[0]
        sha = source.get("actor_sha256")
        if (not sha or sha != job.get("parameters", {}).get("sha256")
                or job.get("frozen_release") != source["frozen_release"]
                or [case.get("camera_profile") for case in job.get("cases", [])] != ["native_course_rgb_nominal_v1"]):
            continue
        rows = run["episodes"]
        seeds = job["seeds"]
        if (not rows or len(rows) != run["request"]["planned"] or len(set(seeds)) != len(rows)
                or {row["seed"] for row in rows} != set(seeds)
                or any(row["task"] != task or row["case"] != "baseline" or row.get("actor_sha256") != sha
                       or row["status"] not in ("success", "failure") for row in rows)):
            continue
        wins = [r for r in rows if r["status"] == "success"]
        if len(wins) != entry["successes"]:
            continue
        traces = root / "outputs/evaluation" / entry["directory"] / "trajectories"
        available = [r for r in rows if r["trajectory_id"] and (traces / (r["episode_id"] + ".npz")).is_file()]
        successes = sorted((r for r in available if r["status"] == "success"), key=lambda r: r["steps"])
        failure = next((r for r in available if r["status"] == "failure"), None)

        tasks[task] = {"id": key, "completed": len(rows), "successes": len(wins),
                       "success": example(successes[len(successes) // 2]) if successes else None,
                       "failure": example(failure), "ended": run["control"].get("ended_at") or run["started_at"]}
    return {"tasks": tasks, "evaluated_at": max((r["ended"] for r in tasks.values() if r), default=None)}
