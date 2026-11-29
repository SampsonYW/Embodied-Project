"""Registry and course entry point for the metric-vision contact policy."""
from pathlib import Path

from embodied_project.policy import PolicyContext, PolicySpec
from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control import DEVICE
from embodied_project.workspace import PROJECT_ROOT
from . import FORMAT
from . import feedback as stage_control


def configure(task, options, root):
    import torch
    from .policy import detector_path

    path = root / options["artifact"]
    record = torch.load(path, map_location="cpu", weights_only=True)
    if record.get("format") != FORMAT or record.get("task") != task:
        raise ValueError("Metric contact actor format or task mismatch")
    fingerprint = digest(path)
    if options.get("sha256", fingerprint) != fingerprint:
        raise ValueError("Metric contact actor checksum mismatch")
    bundle = detector_path(root, record, options.get("bundle"))
    bundle_hash = digest(bundle)
    if options.get("bundle_sha256", bundle_hash) != bundle_hash:
        raise ValueError("Metric contact vision bundle checksum mismatch")
    pinned = dict(options, sha256=fingerprint, bundle_sha256=bundle_hash)
    controls = stage_control.control_fields(task, record, options.get("feedback"),
                                          retry_monitor_sha256=options.get("retry_monitor_sha256"))
    if controls["feedback"] or "feedback" in options:
        pinned.update(controls)
    return pinned


def build(context, options):
    from .policy import load_policy
    pinned = configure(context.task, options, context.root)
    return load_policy(context.root, options["artifact"], task=context.task,
                       device=pinned["device"], vision=pinned.get("bundle"), feedback=pinned.get("feedback"),
                       retry_monitor_sha256=pinned.get("retry_monitor_sha256"))


spec = PolicySpec("metric_contact", "米制视觉与神经抓放策略", build, ("lift", "stack", "sort"), {
    "artifact": {"label": "接触策略权重", "required": True}, "sha256": {"label": "策略 SHA-256"},
    "bundle": {"label": "米制视觉清单路径"}, "bundle_sha256": {"label": "视觉清单 SHA-256"}, "device": DEVICE,
    "feedback": stage_control.PARAMETER, "retry_monitor_sha256": stage_control.RETRY_PARAMETER,
}, resolve=configure, input_mode=lambda _: "camera", on_demand=True)


def course_policy(task, *, artifact, calibration, device="auto", root=PROJECT_ROOT, bundle=None, feedback=None,
                  retry_monitor_sha256=None):
    from embodied_project.data.adapters import JointCalibration
    from embodied_project.policy.course import CoursePolicy, DevicePredictor
    from embodied_project.tasks import TASKS
    root = Path(root)
    options = dict(artifact=str(artifact), device=device)
    if bundle is not None:
        options["bundle"] = str(bundle)
    if feedback is not None:
        options["feedback"] = feedback
    if retry_monitor_sha256 is not None:
        options["retry_monitor_sha256"] = retry_monitor_sha256
    policy = build(PolicyContext(task, root=root), spec.configure(task, options, root))
    layout = TASKS[task]
    return CoursePolicy(layout, DevicePredictor(layout, policy, JointCalibration.from_file(calibration, layout)))
