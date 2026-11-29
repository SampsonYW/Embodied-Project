"""Built-in diagnostic controllers and their public declarations."""
from embodied_project.policy.registry import PolicySpec


def _script(context, options):
    from embodied_project.controllers.demonstrations import demonstration_policy
    return demonstration_policy(context.task)


def builtin_policies():
    fixed = PolicySpec("scripted", "固定关节轨迹", _script, reporting={"description": "按示教的关节目标和时序执行固定动作。"})
    hold = PolicySpec("hold", "保持当前位置", lambda context, options: lambda obs: obs["joint_position"].copy(),
                      reporting={"description": "每步将测得的关节位置作为目标。"})
    return hold, fixed
