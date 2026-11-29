"""Public descriptions and units emitted with a tabletop experiment."""
GEOMETRY_REPORT = {
    "description": "根据视觉估计的方块位置和朝向规划抓放动作。",
    "inputs_text": "所选视觉模块的相机观测和当前关节角度", "model": "分阶段运动规划与逆运动学",
    "diagnostics": {"rejection": {"label": "控制器停止规划的原因"}},
}
RESIDUAL_REPORT = {
    **GEOMETRY_REPORT, "description": "在几何控制的抓放目标上叠加入选模型的位置修正。",
    "model": "动作阶段由程序给定，模型根据方块相对底座的位置调整抓放点。",
}
ARS_REPORT = {
    "description": "在带执行噪声的仿真中试抓，学习抓放目标的位置修正。",
    "inputs_text": "视觉估计的方块位姿和关节角度",
    "model": "抓取和放置各有 9 个权重，举块只用抓取部分。",
    "objective": "比较相同布局上两种相反的参数改动，根据成功、举起、对齐或放入目标格的回报更新权重。",
    "selection": "每轮用 16 个独立布局挑选候选，最后用另外 32 个布局与零修正对照。成功次数增加才采用候选。",
    "metrics": {
        "episodes": {"label": "累计仿真回合数"}, "control_steps": {"label": "累计控制步数"},
        "validation_success": {"label": "本轮验证成功率", "format": "percent"},
        "selected_success": {"label": "迄今最佳验证成功率", "format": "percent"},
        "validation_return": {"label": "本轮验证平均回报"},
        "selection_nominal": {"label": "独立选型 · 几何控制成功率", "format": "percent"},
        "selection_fitted": {"label": "独立选型 · 候选成功率", "format": "percent"},
        "use_residual": {"label": "是否采用候选修正", "format": "boolean"},
    },
    "artifacts": {"weights": {"label": "入选模型"}, "candidate": {"label": "候选模型"}, "selection": {"label": "选型明细"}},
}
VISION_REPORT = {
    "description": "比较预训练视觉特征和颜色阈值对方块的分割效果。",
    "inputs_text": "前视图像、仿真掩膜和实机标注",
    "model": "冻结 MobileNetV2 的三层特征，训练像素分类头区分背景、红块和绿块。",
    "objective": "用仿真图像及颜色增强训练分割头，在独立仿真帧和课程实拍帧上测量定位误差。",
    "metrics": {key + "_" + suffix: {"label": label + " · " + metric, "format": fmt}
                for key, label in (("hsv", "颜色分割"), ("mobilenet", "预训练视觉"))
                for suffix, metric, fmt in (("mean_sim_iou", "仿真掩膜重合度", "number"),
                                            ("real_within_10px", "实拍定位命中率", "percent"))},
    "artifacts": {"weights": {"label": "分割模型"}, "per_object": {"label": "逐目标定位明细"}},
}
