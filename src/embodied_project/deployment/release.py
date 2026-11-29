"""Resolve the published actors and the immutable asset references carried inside them."""
from pathlib import Path

from embodied_project.artifacts import asset_path, digest, manifest, verify_files
from embodied_project.workspace import PROJECT_ROOT


def verify_job(job, root, *, verify_assets=True):
    data = manifest(root)
    ref = job["frozen_release"]
    item = data["tasks"][job["task"]]
    options = job.get("parameters", {})
    references = ({"manifest": data["source_manifest"], "sha256": data["source_release"]},
                  {"manifest": "models/release.json", "sha256": digest(Path(root) / "models/release.json")})
    if (ref not in references
            or job["controller"] != item["controller"] or options.get("sha256") != item["sha256"]
            or asset_path(root, options.get("artifact", "")) != Path(root) / item["actor"]
            or options.get("feedback", {}) != item["controls"]["feedback"]
            or options.get("retry_monitor_sha256") != item["controls"].get("retry_monitor_sha256")
            or "bundle" in options):
        raise ValueError("Policy parameters differ from the published release")
    if verify_assets:
        verify_files(root, {k: data["files"][k] for k in [*item["assets"], item["actor"]]})


def get_policy(task, calibration, device="cpu", *, root=PROJECT_ROOT):
    """Return reset/get_action in the joint units specified by the supplied course calibration."""
    from embodied_project.data.adapters import JointCalibration
    from embodied_project.policy import PolicyContext, policies
    from embodied_project.policy.course import CoursePolicy, DevicePredictor
    from embodied_project.tasks import TASKS

    root = Path(root).resolve()
    data = manifest(root)
    item = data["tasks"][task]
    verify_files(root, {k: data["files"][k] for k in [*item["assets"], item["actor"]]})
    spec = policies(root)[item["controller"]]
    options = dict(artifact=item["actor"], sha256=item["sha256"], device=device, **item["controls"])
    control = spec.build(PolicyContext(task, root=Path(root)), spec.configure(task, options, root))
    layout = TASKS[task]
    return CoursePolicy(layout, DevicePredictor(layout, control, JointCalibration.from_file(calibration, layout)))
