"""Trainer declarations. Inference and report reading can run without importing this module."""
from embodied_project.conventions import DEFAULT_ACTION_NOISE_STD_RAD
from embodied_project.training import TrainerSpec
from .settings import TASKS, ESTIMATOR_OPTION
from .reporting import ARS_REPORT, VISION_REPORT


def fit(context, options):
    from .training import train
    return train(context, options)


trainer = TrainerSpec("tabletop_ars", "桌面操作 · 残差强化学习", fit, inputs=("environment",), tasks=TASKS, reporting=ARS_REPORT, schema={
    "estimator": ESTIMATOR_OPTION,
    "action_noise_std_rad": {"label": "关节执行噪声标准差（弧度）", "description": "每个控制步、每个有效关节分别采样零均值高斯噪声。", "type": "number", "default": DEFAULT_ACTION_NOISE_STD_RAD, "min": 0.0},
    "iterations": {"label": "更新轮数", "type": "integer", "default": 8, "min": 1, "max": 200},
    "directions": {"label": "每轮扰动方向数", "type": "integer", "default": 4, "min": 2, "max": 32},
    "layouts": {"label": "每方向配对布局数", "type": "integer", "default": 3, "min": 1, "max": 32},
    "noise": {"label": "探索标准差", "type": "number", "default": 0.52, "min": 0.01, "max": 2.},
    "step_size": {"label": "更新步长", "type": "number", "default": 0.22, "min": 0.01, "max": 1.},
})


def fit_vision(context, options):
    from .vision_study import fit
    return fit(context, options)


vision_trainer = TrainerSpec("tabletop_vision", "冻结 MobileNetV2 · 方块分割", fit_vision,
                          inputs=("environment",), tasks=("stack", "sort"), reporting=VISION_REPORT, schema={
    "scenes": {"label": "标注仿真场景数", "type": "integer", "default": 48, "min": 8, "max": 500},
})
