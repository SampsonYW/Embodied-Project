"""Workbench registration and official course entry point for precision Stack."""

from embodied_project.policy import PolicySpec
from embodied_project.artifacts import asset_path, digest
from embodied_project.policy.interfaces import DEVICE
import embodied_project.controllers.stage_feedback as stage_control


def configure(task, options, root):
    from embodied_project.policy.stack.policy import load_actor, source_path
    path = asset_path(root, options["artifact"])
    _,meta = load_actor(path,task=task)
    signature = digest(path)
    if options.get("sha256",signature)!=signature:
        raise ValueError("Stack precision actor SHA-256 mismatch")
    pinned = dict(options,sha256=signature)
    controls=stage_control.control_fields(task,meta,options.get("feedback"),precision=True,
                                         retry_monitor_sha256=options.get("retry_monitor_sha256"))
    if controls["feedback"] or "feedback" in options:
        pinned.update(controls)
    for name in ("prefix","vision","alignment"):
        actual = source_path(root,meta,name)
        key = name+"_sha256"
        if options.get(key,meta[key])!=meta[key]:
            raise ValueError(f"Stack precision {name} SHA-256 mismatch")
        if actual is not None:
            pinned[key] = meta[key]
    return pinned


def build(context, options):
    from embodied_project.policy.stack.policy import load_policy
    pinned = configure(context.task,options,context.root)
    return load_policy(context.root,pinned["artifact"],task=context.task,device=pinned["device"],
                       feedback=pinned.get("feedback"),retry_monitor_sha256=pinned.get("retry_monitor_sha256"))


spec = PolicySpec("metric_stack","米制视觉精对齐堆叠策略",build,("stack",),{
    "artifact":{"label":"精对齐策略权重","required":True},"device":DEVICE,
    "sha256":{"label":"策略 SHA-256"},"prefix_sha256":{"label":"冻结抓取策略 SHA-256"},
    "vision_sha256":{"label":"视觉清单 SHA-256"},"alignment_sha256":{"label":"对齐观测器 SHA-256"},
    "feedback":stage_control.PARAMETER,"retry_monitor_sha256":stage_control.RETRY_PARAMETER,
},resolve=configure,input_mode=lambda _:"camera", on_demand=True)
