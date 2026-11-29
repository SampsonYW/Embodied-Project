"""Lightweight declarations for deployment and the evaluation workbench."""
from functools import lru_cache

from embodied_project.policy import PolicySpec
from embodied_project.policy.artifacts import digest
from ..control import COURSE_TASKS, DEVICE


def configure(task, options, root):
    result = dict(options)
    for key, fingerprint in (("artifact", "sha256"), ("vision", "vision_sha256")):
        path = root / options[key]
        if not path.is_file():
            raise ValueError(f"Missing {task} {key} weights: {path}")
        actual = digest(path)
        if options.get(fingerprint, actual) != actual:
            raise ValueError(f"Incorrect {key} SHA-256")
        result[fingerprint] = actual
    return result


@lru_cache(maxsize=3)
def _networks(task, actor_path, vision_path, actor_hash, vision_hash, device_name):
    from ..control.recurrent import select_device
    from .artifacts import load_actor
    from .vision import load_detector
    device = select_device(device_name)
    actor, _ = load_actor(actor_path, task, device, vision_sha256=vision_hash)
    return actor, load_detector(vision_path, device)


def build(context, options):
    from .policy import ObjectPolicy
    opts = configure(context.task, options, context.root)
    networks = _networks(context.task, (context.root / opts["artifact"]).resolve(),
                         (context.root / opts["vision"]).resolve(), opts["sha256"], opts["vision_sha256"], opts["device"])
    return ObjectPolicy(*networks)


policy = PolicySpec("object_gru", "方块视觉 · 时序关节控制", build, tasks=COURSE_TASKS, schema={
    "artifact": {"label": "任务控制器权重", "required": True}, "vision": {"label": "共享视觉权重", "required": True},
    "sha256": {"label": "控制器 SHA-256"}, "vision_sha256": {"label": "视觉 SHA-256"}, "device": DEVICE,
}, resolve=configure, input_mode=lambda _: "camera", on_demand=True, reporting={
    "inputs_text": "前视与腕部 RGB、活动关节角、上一指令和任务编号",
    "model": "共享方块分割器 → 每视角的几何与置信度 → 96 维 GRU → 关节目标"})
