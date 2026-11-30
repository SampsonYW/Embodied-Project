"""Resolve report and trajectory labels from their recorded jobs, observations and actor identities."""
from embodied_project.experiments.manifest import manifest
from embodied_project.experiments.runs import directories, read_json, summary_row


def actor_provenance(root):
    return read_json(root / "models/policies/provenance.json", {})


def job_policy(job, recorded, actors, actor_sha=None):
    controller = job["controller"]
    sha = actor_sha or job.get("parameters", {}).get("sha256")
    policy = {"label": controller, **recorded.get(controller, {}), "id": controller}
    if sha:
        policy["sha256"] = sha
    entry = actors.get(sha, {})
    if entry.get("task") == job["task"] and entry.get("controller") == controller:
        policy.update({k: entry[k] for k in ("label", "model", "training")})
    return policy


def report_policies(config, environment, actors):
    recorded = environment.get("policies", {})
    return {job["task"]: job_policy(job, recorded, actors) for job in config.get("jobs", [])}


def episode_context(job, row, policies, actors):
    controller = row.get("controller")
    policy = policies.get(controller, {})
    if job and job["controller"] == controller:
        policy = job_policy(job, policies, actors, row.get("actor_sha256"))
    case = next((c for c in job.get("cases", []) if c["name"] == row.get("case")), None)
    return {"configured_case": case, "policy": {"id": controller, "label": policy.get("label", controller),
            "description": policy.get("training") or policy.get("description", "")}}


def report_directory(root):
    actors = actor_provenance(root)
    rows = []
    for key, path in directories(root, ("e",)):
        spec = manifest(path)
        environment = read_json(path / "environment.json", {})
        info = summary_row(key, path, spec, environment)
        info["report_policies"] = report_policies(spec["config"], environment, actors)
        rows.append(info)
    return sorted(rows, key=lambda row: row["started_at"], reverse=True)
