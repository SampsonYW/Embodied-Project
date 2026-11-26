"""Inference declaration and artifact identity, available without PyTorch."""
from functools import lru_cache
from hashlib import sha256

from embodied_project.policy import PolicySpec
from . import COURSE_TASKS, DEVICE


def configure(task, options, root):
    path = root / options["artifact"]
    if not path.is_file():
        raise ValueError(f"找不到 {task} 的策略权重文件：{path}")
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    fingerprint = digest.hexdigest()
    if options.get("sha256", fingerprint) != fingerprint:
        raise ValueError("策略权重与评测记录的 SHA-256 不一致")
    return {**options, "sha256": fingerprint}


@lru_cache(maxsize=2)
def _network(path, task, device, digest, modified_ns):
    from .model import load_actor, select_device
    configure(task, {"artifact": path.name, "sha256": digest}, path.parent)
    return load_actor(path, task, select_device(device))


def build(context, options):
    from .feedback import Feedback
    if not options.get("sha256"):
        options = configure(context.task, options, context.root)
    path = (context.root / options["artifact"]).resolve()
    actor = _network(path, context.task, options["device"], options["sha256"], path.stat().st_mtime_ns)
    return Feedback(actor)


policy = PolicySpec("multiview_gru", "多视角神经策略 · 闭环控制", build, tasks=COURSE_TASKS, schema={
    "artifact": {"label": "策略权重文件", "description": "选择与任务匹配的 actor.pt。", "required": True},
    "sha256": {"label": "权重 SHA-256（复测可选）"}, "device": DEVICE,
}, input_mode=lambda _: "camera", resolve=configure, on_demand=True, reporting={
    "description": "每个控制步用前视和活动手臂的腕部图像修正下一条关节命令。",
    "inputs_text": "按任务排列的多视角 RGB、实测关节角、上一动作和任务编号",
    "model": "共享 ResNet-18、保留空间位置的视角特征、256 维 GRU 及连续动作头",
})
