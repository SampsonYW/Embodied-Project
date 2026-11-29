"""Registry entry points for the hybrid controller and its simulation trainer."""
from embodied_project.conventions import DEFAULT_ACTION_NOISE_STD_RAD
from embodied_project.policy import PolicySpec
from embodied_project.policy.artifacts import digest
from embodied_project.training import TrainerSpec
from ..control import COURSE_TASKS, DEVICE


def configure(task, options, root):
    fingerprint = digest(root / options["artifact"])
    if options.get("sha256", fingerprint) != fingerprint:
        raise ValueError("Hybrid policy fingerprint mismatch")
    return dict(options, sha256=fingerprint)


def build(context, options):
    import json
    from .artifacts import read_model, factory
    from .movement import FORMAT, load_movement, policy_for
    path = context.root / options["artifact"]
    if json.loads(path.read_bytes()).get("format") == FORMAT:
        return policy_for(context.root, load_movement(path, context.task), options["device"])
    data = read_model(path, context.task)
    create = factory(context.task, context.root, data["sources"], options["device"], data["camera_stride"])
    return create(data["weights"], data["front"])


def course_policy(task, *, artifact, calibration, device="auto", root=None):
    from embodied_project.data.adapters import JointCalibration
    from embodied_project.policy import PolicyContext
    from embodied_project.policy.course import CoursePolicy, DevicePredictor
    from embodied_project.tasks import TASKS
    from embodied_project.workspace import PROJECT_ROOT
    root = root or PROJECT_ROOT
    ctx = PolicyContext(task, root=root)
    policy = build(ctx, spec.configure(task, {"artifact": str(artifact), "device": device}, root))
    return CoursePolicy(TASKS[task], DevicePredictor(TASKS[task], policy, JointCalibration.from_file(calibration, TASKS[task])))


def train(context, options):
    from .training import fit
    return fit(context, options)


def integer(label, default, minimum=1):
    return {"type":"integer", "label":label, "default":default, "min":minimum}


spec = PolicySpec("hybrid_grasp", "视觉规划与局部抓放策略", build, COURSE_TASKS, {
    "artifact": {"label":"混合策略权重", "required":True}, "sha256":{"label":"策略 SHA-256"}, "device":DEVICE,
}, resolve=configure, input_mode=lambda options: "camera", on_demand=True)

trainer = TrainerSpec("hybrid_grasp_rl", "旧版局部参数搜索（复现实验）", train, tasks=COURSE_TASKS, inputs=("environment",), schema={
    "vision":{"label":"方块检测器", "required":True}, "imitation":{"label":"本任务的示教策略", "required":True},
    "device":DEVICE, "iterations":integer("候选更新次数上限",32), "directions":integer("每次配对方向",4),
    "layouts":integer("每个方向的配对布局数",4,2),
    "validation_layouts":integer("固定开发验证布局数",12),
    "rollout_workers":integer("任务内仿真进程数",1),
    "camera_stride":integer("局部视觉采样间隔",4), "search_seconds":integer("搜索时间上限（秒，0 表示按轮数）",0,0),
    "noise":{"type":"number","label":"搜索噪声","default":.18,"min":.001,"max":2.},
    "step_size":{"type":"number","label":"参数更新步长","default":.075,"min":.001,"max":1.},
    "max_update_norm":{"type":"number","label":"单次参数改变量 L2 上限","default":.45,"min":.001,"max":5.},
    "action_noise_std_rad":{"type":"number","label":"执行器噪声（弧度）","default":DEFAULT_ACTION_NOISE_STD_RAD,"min":0.},
})


def train_contact(context, options):
    import yaml
    from .workflow import check_splits, task_flow
    recipe = yaml.safe_load((context.root/"configs/training/hybrid-grasp.yaml").read_bytes())
    check_splits(recipe)
    task = context.task
    recipe["seed"] = context.seed
    recipe["tasks"][task] = {"dataset":str(context.dataset), "calibration":options["calibration"]}
    recipe["training"]["search_seconds"] = options["search_seconds"]
    record = task_flow(context.root,context.directory,task,recipe,options["vision"],options["device"],
                       options["check_only"],None)
    context.record_metadata(contact_pipeline=record)
    return {k:context.directory/v for k,v in record["artifacts"].items()}


contact_trainer = TrainerSpec("demonstrated_contact", "示教抓放、仿真对齐与分技能强化学习", train_contact,
    tasks=COURSE_TASKS,inputs=("dataset","environment"),schema={
        "vision":{"label":"RGB 方块检测器","required":True},
        "calibration":{"label":"示教关节单位换算","required":True}, "device":DEVICE,
        "search_seconds":integer("每任务在线训练时间（秒）",1200,0),
        "check_only":{"type":"boolean","label":"只验证示教策略","default":False}})
