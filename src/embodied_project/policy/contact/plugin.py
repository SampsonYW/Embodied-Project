"""Registry and course entry point for the metric-vision contact policy."""

from embodied_project.policy import PolicySpec
from embodied_project.artifacts import asset_path, digest
from embodied_project.policy.interfaces import DEVICE
from embodied_project.policy.contact import FORMAT
import embodied_project.controllers.stage_feedback as stage_control


def configure(task, options, root):
    import torch
    from embodied_project.policy.contact.policy import detector_path

    path = asset_path(root, options["artifact"])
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
    from embodied_project.policy.contact.policy import load_policy
    pinned = configure(context.task, options, context.root)
    return load_policy(context.root, options["artifact"], task=context.task,
                       device=pinned["device"], vision=pinned.get("bundle"), feedback=pinned.get("feedback"),
                       retry_monitor_sha256=pinned.get("retry_monitor_sha256"))


spec = PolicySpec("metric_contact", "米制视觉与神经抓放策略", build, ("lift", "stack", "sort"), {
    "artifact": {"label": "接触策略权重", "required": True}, "sha256": {"label": "策略 SHA-256"},
    "bundle": {"label": "米制视觉清单路径"}, "bundle_sha256": {"label": "视觉清单 SHA-256"}, "device": DEVICE,
    "feedback": stage_control.PARAMETER, "retry_monitor_sha256": stage_control.RETRY_PARAMETER,
}, resolve=configure, input_mode=lambda _: "camera", on_demand=True)
