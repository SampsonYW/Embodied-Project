# SO-101 桌面操作

本仓库包含 Lift、Stack 和 Sort 的最终相机策略、监督数据、复现代码和六份仿真终评。学习方法、控制流程、各任务选用的模型、评测口径和训练命令见[最终方案](docs/final-solution.md)。

## 本机运行

从仓库根目录执行。环境使用 Python 3.11、Git LFS 和 uv。SAPIEN 相机渲染需要支持 Vulkan 的图形驱动。

```shell
git lfs pull
uv sync --frozen --python 3.11 --all-extras
uv run --no-sync python -m embodied_project.deployment verify
uv run --no-sync python -m embodied_project.workbench --open
```

[工作台课程页](http://127.0.0.1:8765/#course)展示三项正常课程终评。每项可以打开逐局报告及前视、腕视回放。报告库另有同一批布局的强观测扰动结果。

课程页从终评索引选取已发布的正常报告。评测复盘和轨迹库共用每次运行的配置、权重指纹和逐局观测记录。复测从原报告发起，进度在新报告内更新。训练与独立评测的命令见[复现说明](docs/final-solution.md#从发布权重复现结果)。

## 目录

| 目录 | 内容 |
| --- | --- |
| `course/`、`assets/` | 课程原始要求、官方参考与标定示例、SO-101 模型和网格 |
| `datasets/` | EAI 真实示范，以及最终前视训练使用的带标签仿真样本 |
| `models/` | 发布策略、视觉模型、训练输入权重与文件指纹 |
| `configs/` | 关节标定、阶段控制参数、视觉绑定、训练配方和两套终评配置 |
| `src/embodied_project/` | 仿真、感知、控制、训练、课程部署、评测和工作台 |
| `outputs/evaluation/` | 六份原始终评、300 条轨迹和完整性索引 |
| `tests/`、`docs/` | 契约与回归测试、最终方案 |
