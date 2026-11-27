"""Load the same neural contact policy for the course, evaluation and workbench."""
from pathlib import Path

from embodied_project.policy import PolicyContext, PolicySpec
from embodied_project.policy.artifacts import digest
from embodied_project.strategies.control import COURSE_TASKS, DEVICE


def configure(task, options, root):
    actor = root / options["artifact"]
    fingerprint = digest(actor)
    if options.get("sha256",fingerprint) != fingerprint:
        raise ValueError("Neural contact checkpoint has changed")
    resolved = dict(options, sha256=fingerprint)
    metric = options.get("metric_front")
    if metric:
        if task != "lift":
            raise ValueError("Metric front-camera XY is supported for Lift only")
        metric_sha = digest(root / metric)
        if options.get("metric_front_sha256", metric_sha) != metric_sha:
            raise ValueError("Metric front-camera checkpoint has changed")
        resolved["metric_front_sha256"] = metric_sha
    elif "metric_front_sha256" in options:
        raise ValueError("A metric front-camera fingerprint requires metric_front")
    if metric or "vision_sha256" in options:
        import torch
        detector_sha = torch.load(actor, map_location="cpu", weights_only=True)["vision_sha256"]
        if options.get("vision_sha256", detector_sha) != detector_sha:
            raise ValueError("The original RGB detector fingerprint differs from the actor contract")
        resolved["vision_sha256"] = detector_sha
    return resolved


def build(context, options):
    from .checkpoint import policy_module
    actor = context.root / options["artifact"]
    metric = options.get("metric_front")
    if metric and (context.task != "lift" or ("sha256" in options and digest(actor) != options["sha256"])):
        raise ValueError("Metric front-camera deployment requires its configured Lift actor")
    module = policy_module(actor)
    if metric:
        from embodied_project.strategies.metric_contact import FORMAT
        if getattr(module, "FORMAT", None) == FORMAT:
            raise ValueError("The metric contact actor already supplies its trained front-camera model")
    policy = module.load_policy(context.root, options["artifact"], task=context.task,
                                device=options["device"], vision=options.get("vision"))
    if metric:
        from embodied_project.strategies.grasp_vision.estimator import FrontPredictor, FrontXYEstimator
        predict = FrontPredictor.from_checkpoint(context.root / metric, options["device"], options.get("metric_front_sha256"))
        policy.planner.estimator = FrontXYEstimator(policy.planner.estimator, predict)
    return policy


spec = PolicySpec("neural_contact","视觉规划与神经抓放策略",build,COURSE_TASKS,{
    "artifact":{"label":"神经接触策略权重","required":True},
    "vision":{"label":"视觉权重路径"},"sha256":{"label":"策略 SHA-256"},"device":DEVICE,
    "vision_sha256":{"label":"原视觉检测器 SHA-256"},
    "metric_front":{"label":"Lift 前视位置模型路径"},
    "metric_front_sha256":{"label":"前视位置模型 SHA-256"},
},resolve=configure,input_mode=lambda options:"camera",on_demand=True)


def course_policy(task, *, artifact, calibration, device="auto", root=None, vision=None,
                  metric_front=None, metric_front_sha256=None, vision_sha256=None):
    from embodied_project.data.adapters import JointCalibration
    from embodied_project.policy.course import CoursePolicy, DevicePredictor
    from embodied_project.tasks import TASKS
    from embodied_project.workspace import PROJECT_ROOT
    root = Path(root) if root is not None else PROJECT_ROOT
    supplied = dict(artifact=str(artifact), device=device)
    supplied.update({key: str(value) for key, value in (("vision", vision), ("vision_sha256", vision_sha256),
        ("metric_front", metric_front), ("metric_front_sha256", metric_front_sha256)) if value is not None})
    options = spec.configure(task, supplied, root)
    policy = build(PolicyContext(task,root=root),options)
    contract = TASKS[task]
    return CoursePolicy(contract,DevicePredictor(contract,policy,JointCalibration.from_file(calibration,contract)))
