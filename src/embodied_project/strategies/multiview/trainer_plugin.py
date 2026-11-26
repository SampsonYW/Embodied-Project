"""Training declarations. Browsing capabilities does not load PyTorch or the simulator."""
from embodied_project.conventions import DEFAULT_ACTION_NOISE_STD_RAD
from embodied_project.training import TrainerSpec
from . import COURSE_TASKS, DEVICE


def fit_imitation(context, options):
    from .imitation import train
    return train(context, options)


def fit_sac(context, options):
    from .reinforcement import train
    return train(context, options)


def integer(label, default, minimum=1, **fields):
    return {"type": "integer", "label": label, "default": default, "min": minimum, **fields}


def number(label, default, low, high):
    return {"type": "number", "label": label, "default": default, "min": low, "max": high}


RATE = number("学习率", 0.0003, 0.0000001, 0.1)
MODEL = "多视角 ResNet-18 → 空间特征与关节状态融合 → GRU → 各活动关节动作"
ACTOR_FILE = {"actor": {"label": "评测和部署用策略权重"}}

imitation = TrainerSpec("multiview_imitation", "多视角策略 · 示教预训练", fit_imitation,
    tasks=COURSE_TASKS, inputs=("dataset",), schema={
        "device": DEVICE,
        "calibration": {"label": "实机关节标定文件", "description": "课程 .pos 数据需要填写与实机对应的 JSON。弧度制仿真示教可留空。"},
        "backbone": {"label": "视觉初始化", "default": "imagenet", "choices": ["imagenet", "random"]},
        "history": integer("历史窗口（控制步）", 4, max=16),
        "max_delta_rad": number("单步关节增量上限（弧度）", 0.12, 0.001, 1.0),
        "epochs": integer("遍历示教训练集的轮数", 20),
        "batch_size": integer("每次更新的窗口数", 16), "learning_rate": RATE,
    }, reporting={
        "model": MODEL, "description": "用多视角示教学习关节指令，按整段轨迹划分训练、验证和留出集。",
        "objective": "训练视觉骨干、视角投影和动作预测，用验证集动作损失选择权重。",
        "metrics": {"epoch": {"label": "已完成轮数"}, "train_loss": {"label": "训练动作损失"},
                    "validation_loss": {"label": "验证动作损失"}},
        "artifacts": {**ACTOR_FILE, "split": {"label": "按回合划分的示教清单"}},
    })

reinforcement = TrainerSpec("multiview_sac", "多视角策略 · 仿真强化学习（SAC）", fit_sac,
    tasks=COURSE_TASKS, inputs=("environment",), schema={
        "device": DEVICE, "initial_actor": {"label": "起始策略权重", "description": "填写同任务 actor.pt 可接续示教。留空时用 ImageNet 视觉骨干和新动作头。"},
        "steps": integer("总仿真控制步", 250_000),
        "warmup_steps": integer("首次更新前采集的控制步", 1_000),
        "replay_capacity": integer("经验池最多保留的控制步", 20_000),
        "batch_size": integer("每次更新的转移数", 64),
        "updates_per_step": integer("每控制步的更新次数", 1),
        "learning_rate": RATE, "gamma": number("未来回报折扣", 0.99, 0., 0.99999),
        "tau": number("目标价值网络软更新系数", 0.005, 0.00001, 1.),
        "shaping_weight": number("距离与任务进度的奖励权重", 0.5, 0., 5.),
        "randomization_strength": number("方块转角与相机扰动强度", 1., 0., 1.),
        "action_noise_std_rad": number("每步独立关节控制噪声标准差（弧度）", DEFAULT_ACTION_NOISE_STD_RAD, 0., 1.),
        "report_interval": integer("指标记录间隔（控制步）", 250),
        "save_interval": integer("策略权重保存间隔（控制步）", 5_000),
    }, reporting={
        "model": MODEL, "description": "用随机仿真场景和逐步执行噪声训练。策略持续读取活动手臂的腕部画面。",
        "objective": "双价值网络用仿真真值评估动作。冻结视觉骨干，更新视角投影、时序网络和动作头。",
        "metrics": {"episodes": {"label": "采集完成的回合"}, "updates": {"label": "累计参数更新次数"},
                    "collection_success": {"label": "最近最多 100 个采集回合成功率", "format": "percent"},
                    "actor_loss": {"label": "策略损失"}, "critic_loss": {"label": "双价值网络损失"},
                    "alpha": {"label": "探索熵权重"}},
        "artifacts": ACTOR_FILE,
    })
