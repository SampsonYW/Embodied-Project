"""Discovery has no dependency on the renderer, PyTorch or the demonstration reader."""
from embodied_project.conventions import DEFAULT_ACTION_NOISE_STD_RAD
from embodied_project.training import TrainerSpec
from ..control import COURSE_TASKS, DEVICE


def fit_vision(context, options):
    from .perception_training import train
    return train(context, options)


def fit_bc(context, options):
    from .imitation import train
    return train(context, options)


def fit_rl(context, options):
    from .reinforcement import train
    return train(context, options)


def integer(label, default, minimum=1, **extra):
    return {"label": label, "type": "integer", "default": default, "min": minimum, **extra}


def number(label, default, low, high):
    return {"label": label, "type": "number", "default": default, "min": low, "max": high}


RATE = number("学习率", 0.0003, 1e-7, 0.1)
STRENGTH = number("场景随机化强度", 1., 0., 1.)

vision = TrainerSpec("object_vision", "多视角方块分割", fit_vision, tasks=COURSE_TASKS, inputs=("environment",), schema={
    "device": DEVICE, "scope": {"label": "采样任务", "choices": ["all", "task"], "default": "all"},
    "backbone": {"label": "骨干初始化", "choices": ["random", "imagenet"], "default": "random"},
    "backbone_weights": {"label": "ResNet-18 初始化文件（可选）"},
    "scenes_per_task": integer("每任务训练场景数", 24), "validation_scenes": integer("每任务验证场景数", 6),
    "frames_per_scene": integer("每场景采样时刻数", 6), "phase_steps": integer("示教运动采样步数上限", 400),
    "randomization_strength": STRENGTH, "epochs": integer("训练轮数", 20),
    "batch_size": integer("每批视图数", 24), "learning_rate": RATE,
    "real_centers": {"label": "实拍前视中心点标注（可选）"},
    "real_datasets": {"label": "实拍数据父目录", "default": "datasets/eai"},
}, reporting={"model": "共享 ResNet-18 浅层特征及多尺度分割头",
              "metrics": {"validation_iou": {"label": "留出场景前景平均 IoU"}},
              "artifacts": {"vision": {"label": "共享检测器"}}})

imitation = TrainerSpec("object_imitation", "方块几何策略 · 示教学习", fit_bc, tasks=COURSE_TASKS, inputs=("dataset",), schema={
    "device": DEVICE, "vision": {"label": "视觉权重文件", "required": True},
    "calibration": {"label": "示教关节单位标定（弧度数据可留空）"},
    "history": integer("历史控制步", 4, max=16), "max_delta_rad": number("关节增量上限", 0.12, 0.001, 1.),
    "epochs": integer("训练轮数", 20), "batch_size": integer("每批动作窗口数", 128), "learning_rate": RATE,
    "vision_batch_size": integer("缓存时每批视图数", 32),
    "prefetch_episodes": integer("预取示教轨迹的解码线程数", 2, max=16),
    "episodes_per_split": integer("每分区轨迹上限（0 为全部）", 0, 0),
    "frames_per_episode": integer("每轨迹前缀控制步上限（0 为全长）", 0, 0),
}, reporting={"model": "冻结视觉测量，训练任务专用 GRU",
              "metrics": {"validation_loss": {"label": "验证集动作损失"}},
              "artifacts": {"actor": {"label": "示教策略"}, "split": {"label": "轨迹分区"}}})

reinforcement = TrainerSpec("object_sac", "方块几何策略 · 并行 SAC", fit_rl, tasks=COURSE_TASKS, inputs=("environment",), schema={
    "device": DEVICE, "initial_actor": {"label": "本任务的示教策略", "required": True},
    "cuda_graphs": {"label": "使用 CUDA Graph 执行固定批次的 SAC 更新", "type": "boolean", "default": True},
    "num_envs": integer("并行物理环境数", 8, max=128), "steps": integer("总环境控制步", 100000),
    "physics_workers": integer("物理采样进程上限", 8, max=128),
    "batch_size": integer("每次回放样本数", 128), "warmup_steps": integer("更新前采集步数", 512),
    "updates_per_batch": integer("每批并行采样的梯度更新次数", 2), "replay_capacity": integer("回放容量", 100000),
    "gamma": number("折扣", 0.99, 0., 0.99999), "tau": number("目标网络更新率", 0.005, 1e-5, 1.),
    "shaping_weight": number("进度奖励权重", 0.5, 0., 5.), "learning_rate": RATE,
    "action_noise_std_rad": number("执行器噪声（弧度）", DEFAULT_ACTION_NOISE_STD_RAD, 0., 1.),
    "randomization_strength": STRENGTH, "position_noise": number("视觉中心噪声（归一化坐标）", 0.035, 0., 1.),
    "dropout": number("每物体每视角漏检概率", 0.10, 0., 1.), "delay": number("复用上一视图概率", 0.15, 0., 1.),
    "episode_steps": integer("回合步数上限（0 为任务默认）", 0, 0),
    "report_interval": integer("汇报间隔（环境步）", 256), "save_interval": integer("权重保存间隔", 5000),
}, reporting={"model": "并行物理采样、带感知误差的几何观测、非对称 SAC",
              "metrics": {"collection_success": {"label": "近期采样成功率", "format": "percent"},
                          "updates": {"label": "梯度更新数"}, "steps_per_second": {"label": "每秒环境步"}},
              "artifacts": {"actor": {"label": "强化学习策略"}}})
