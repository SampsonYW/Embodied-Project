"""Built-in diagnostic controllers and their public declarations."""
from embodied_project.policy.registry import PolicySpec


def _script(context, options):
    from embodied_project.controllers.demonstrations import demonstration_policy
    return demonstration_policy(context.task)


def _grasp_options(task, options, root):
    import yaml
    from embodied_project.controllers.grasp import GraspConfig
    grasp = options.get("grasp") or yaml.safe_load(
        (root / "configs/controllers/lift.yaml").read_text(encoding="utf-8"))
    GraspConfig(**grasp)
    return dict(options, grasp=grasp)


def _pose(context, options):
    from embodied_project.controllers.grasp import GraspConfig
    from embodied_project.controllers.pose_lift import LiftPoseController
    config = GraspConfig(**options["grasp"])
    if options["pose_source"] == "camera":
        from embodied_project.perception.cube import estimate_from_camera
        return LiftPoseController(config, estimate_from_camera)
    from embodied_project.perception.estimators import CubeEstimate

    def estimate(obs, view, wrist, half):
        xy, angle = context.cube_pose()
        return CubeEstimate(xy, angle, "sim_truth")
    return LiftPoseController(config, estimate)


def builtin_policies():
    fixed = PolicySpec("scripted", "固定关节轨迹", _script, reporting={"description": "按示教的关节目标和时序执行固定动作。"})
    hold = PolicySpec("hold", "保持当前位置", lambda context, options: lambda obs: obs["joint_position"].copy(),
                      reporting={"description": "每步将测得的关节位置作为目标。"})
    pose = PolicySpec("pose_lift", "举块 · 位姿抓取", _pose, ("lift",),
                      {"pose_source": {"label": "位姿来源", "choices": ["camera", "sim_truth"],
                                       "choice_labels": {"camera": "相机估计", "sim_truth": "仿真真值对照"}, "default": "camera"},
                       "grasp": {"label": "抓取参数", "type": "object"}},
                      lambda options: options["pose_source"], _grasp_options,
                      reporting={"description": "根据配置的位姿来源规划右臂抓取。", "inputs_text": "关节角及选定的位姿来源"})
    return hold, fixed, pose
