# 轨迹、策略与训练接口

## 模块之间传什么

| 入口 | 输入 | 输出 |
| --- | --- | --- |
| 训练器 `TrainerSpec.run` | 训练配方和训练上下文，可读取数据集或创建仿真环境 | 训练指标、本地模型文件和其他命名产物 |
| 策略 `PolicySpec.build` | 任务、已解析参数和可选模型文件 | 每步读取观测并返回绝对关节目标的策略实例 |
| 评测 `run_suite` | 策略、测试场景及种子 | 环境判定的成绩、采样的扰动、轨迹，以及策略主动发布的诊断 |
| 复盘 | 本次运行目录里的 JSON、轨迹及已录制的画面 | 报告、曲线、回放和 CSV |

换成端到端图像策略时，可以直接从图像和关节角产生动作。需要显式估计物体位姿的控制器可以单独选择视觉模块。复盘读取指标值时，使用运行时保存的字段说明和单位。推理模块或训练权重移走后仍能读报告。[策略声明](../src/embodied_project/policy/registry.py) · [训练入口](../src/embodied_project/training/runner.py) · [报告读取](../src/embodied_project/experiments/runs.py)

## 实机与仿真轨迹

三个 EAI 数据集保存了 30 Hz 的实机记录。Lift、Stack 各用右臂 6 维状态和动作，Sort 依次使用左、右臂共 12 维。单臂数据中的 wrist 对应 right_wrist。读取器按 Parquet 字段名排序关节，根据每台相机在视频分片中的起点同步帧。[EAI 数据](../datasets/eai/README.md) · [任务布局](../src/embodied_project/tasks.py)

```python
from embodied_project.data.eai import EaiDataset

data = EaiDataset("datasets/eai/sort", task="sort")
episode = data.read_episode(0)
step = episode.transition(0)
for rgb in data.video_frames(0, "left_wrist", start_frame=10):
    print(rgb.shape)
    break
```

每个来源保留自己的秒级时间戳、相机顺序、有效关节和单位。EAI 的 `.pos` 没有经过实机核验的弧度换算，工作台按记录单位绘制。相机以原始 RGB 提供，图像大小和动作预测窗口由策略选择。训练、验证和测试可以用 `split_episodes` 按整条示教切分，传入训练回合 ID 可计算关节统计量。[读取器](../src/embodied_project/data/eai.py)

仿真自采使用同一 [Trajectory](../src/embodied_project/data/trajectory.py) 接口。每个 N 步回合包含 N+1 个观测和 N 个指令。`states[t]` 对齐发送 `actions[t]` 之前的观测，`executed[t]` 是加上本次评测的执行器偏置、经 URDF 限位后实际下发的目标，`rewards[t]`、`terminated[t]`、`truncated[t]` 对应下一观测。动作和关节单位为弧度。EAI 的最后一个记录动作可以读取，构造转移时只取有下一观测的帧。奖励和终止标志仅在来源记录这些信息时提供。

```python
from pathlib import Path
from embodied_project.data.trajectory import Trajectory

file = next(Path("outputs/evaluation").glob("*/trajectories/*.npz"))
episode = Trajectory.load(file)
print(episode.metadata, episode.transition(0))
```

也可以用 `embodied_project.data.open_dataset(path, task=...)` 打开 EAI 数据集、一次采集运行的目录或单个轨迹文件。各来源都提供 `episodes`、`read_episode` 和按需读取可用相机的 `video_frames`。训练器可直接调用 `context.open_dataset()`。

仿真回合按控制步保存关节读数、夹爪与方块的世界坐标（米），以及方块的 WXYZ 四元数。播放器将机器人和方块放回选中时间的姿态，按该回合的相机配置渲染前视和腕部图像。选择加录原帧时，同一回合 ID 同时关联原始 RGB、三维几何和轨迹时间戳。

## 从一张照片到一次抓取

下面跟踪仓库自带的桌面几何基线，以及在它上面训练的残差策略。这里选用的视觉模块是 `outline`。

1. **找方块。** 在前视图中用桌面的黑胶带修正相机偏移，再按颜色圈出红色轮廓。程序已知桌面、相机标定和 3 厘米的方块边长。它把虚拟方块放到图中，尝试 −45° 至 44° 的朝向，每度试一次，同时拟合中心位置。投影轮廓与照片最重合的中心和方向，就是估计值。纯色正方块每转 90° 都有相同外形，夹爪对齐任意一组对边即可。这套位姿估计靠几何计算。[台面校正](../src/embodied_project/perception/board.py) · [轮廓和方块位姿](../src/embodied_project/perception/cube.py)
2. **决定动作。** 人写好了靠近、下降、合爪、抬起这些阶段。逆运动学把目标位置转为每个关节要转到的角度。Stack 从一条成功示教出发，按照片里两块的位置移动抓取段和放置段。Sort 换第二只手前会再看一次图。Stack 只在开始时量一次位置，中途物体滑动容易留下对位误差。[举块与分拣](../src/embodied_project/strategies/tabletop/policy.py) · [堆叠](../src/embodied_project/strategies/tabletop/prior.py)
3. **学习动作中的修正。** 举例说，同一个红块，几何计算给出一个抓取点。如果在很多回合里手稍向前伸就更容易夹住，训练就调整这部分参数。模型读三个数，即常数 1、方块相对底座的归一化距离、以及方向单位向量的横向分量。每个输出各用三个权重，分别推算沿机械臂方向、横向和垂直要修正多少。三个输出合计九个权重。放置阶段另有九个，Lift 只使用抓取部分。对输出使用 tanh，让三个方向的最大改动分别为 12、12、9 毫米。阶段顺序、抓空后是否重抓、腕部何时再看图，都由上一步的控制程序决定。[实际学习的模型](../src/embodied_project/strategies/tabletop/residual.py)
4. **在模拟机器人上试。** 权重从零开始。每轮随机产生若干个改动方向，同一个方向沿正负两侧分别试抓，起始布局相同，各次不同策略的关节噪声独立采样。Lift 每轮用 4 个方向、正负两侧、3 个布局，合计 24 个搜索回合。完成任务给 4 分，抬起高度和手指接触等过程表现也计入回报。回报怎样随着参数改变，决定下一轮往哪边调。每轮结束用 16 个固定验证布局挑候选，最后再用另一批 32 个布局把候选与零修正比较。最终评测另取新的随机种子。[搜索、奖励和选型](../src/embodied_project/strategies/tabletop/training.py)
5. **分开读视觉实验。** 冻结的 MobileNetV2 提取三个尺度的图像特征，训练一个线性分类头，让每个像素从背景、红块、绿块中选一类。这个实验监督的是颜色目标在哪里。当前默认使用 HSV 分割，两种分割方法都可交给同一个几何位姿估计器。控制策略的训练分数来自真实执行的仿真回合。[预训练视觉对照](../src/embodied_project/strategies/tabletop/vision_study.py)

在工作台的「实验台 → 运行监控」选一次残差训练，可以看到实际使用的训练器、参数、验证过程、选型成绩与产物。训练产物里 candidate.json 保存学出的候选，residual.json 保存决定投入评测的那一份。测试时将前视图和关节状态交给相同的策略入口。[协议与成绩](policy-experiments.md)

## 注册策略

策略接收当前 Gym 观测，返回形状为 `(2, 6)` 的绝对关节目标。每回合开始时，执行器调用有状态策略提供的 `reset()`。工厂可从 `context.seed` 取得本回合种子，让随机策略也能复现。多个回合可在工厂内复用只读模型权重，每回合各自保存策略状态。有预测窗口的模型可以在自己的适配器里缓存并按时间消费动作。课程允许的部署观测为 RGB、任务指令和本体状态。仅显式申明 `sim_truth` 的仿真对照会获得真值读取接口。[推理接口](../src/embodied_project/policy/registry.py)

例如，在一个本机可导入的 `team_extension` 模块中导出策略声明。

```python
from embodied_project.policy import PolicySpec

def make_policy(context, parameters):
    def act(observation):
        return observation["joint_position"].copy()
    return act

policy = PolicySpec("team_hold", "团队保持策略", make_policy)
```

在 [configs/plugins.yaml](../configs/plugins.yaml) 的 `policies` 下添加 `team_hold: team_extension:policy`。视觉策略可声明 `input_mode=lambda options: "camera"`。策略可指定适用任务、参数名称、类型、默认值和取值范围。注册后可在实验台选择，也可以在评测 YAML 中设置 `controller: team_hold`。可以提供 `resolve(task, options, root)` 解析参数并把模型的 SHA-256 写入配方。按需看图的实现设置 `on_demand=True`，并在策略实例上提供 `required_cameras` 属性，返回本步需要的相机名。采用完整录制时，采集端仍持续记录每台有效相机。作为独立 Python 包发布时可以改用 `embodied_project.policies` entry point。

### 给桌面控制器换视觉

在 `configs/plugins.yaml` 的 `pose_estimators` 下注册 `EstimatorSpec`。实例用 `cameras` 声明所需相机。其 `estimate(observation, objects, diagnostics)` 方法为每个请求的物体返回 `PlanarPose(xy_m, yaw_rad)`，位置用桌面世界坐标的米，朝向用弧度。可以直接从图像回归位姿。估计器可声明自己的中文名称、解释、诊断字段和单位。[位姿接口](../src/embodied_project/perception/estimators.py) · [现有实现](../src/embodied_project/perception/outline.py)

在桌面训练或评测配方的 `parameters.estimator` 填注册名。训练保存的桌面模型会记下所用估计器，评测和课程部署默认读取该选择。几何基线默认用 `outline`。端到端动作模型直接注册到 `policies`。[策略装配](../src/embodied_project/strategies/tabletop/plugin.py)

策略可以把本回合的诊断放入 `policy.diagnostics`，值采用 JSON 对象。用 `PolicySpec.reporting["diagnostics"]` 声明字段的 `label`、`description`、`unit` 或 `format`。报告把它和环境判定的 `metrics` 分开呈现。训练器同样通过 `TrainerSpec.reporting` 描述自己的指标和产物，字段命名由插件决定。

课程驱动使用 `get_action(obs)`，手册也使用 `get_actions` 的拼写。[CoursePolicy](../src/embodied_project/policy/course.py) 提供两个入口，保留 prompt 和原分辨率相机，将单步或动作序列规范为 `[H, 6]` 或 `[H, 12]`。包裹的 predictor 接收 `images`、`state`、`prompt` 并输出设备目标单位。Sort 支持左右状态分列，或顺序已确认的 12 维向量。实机参考脚本双臂示例的 6 维状态不足以恢复两臂，适配器会报告维度错误。实机方向、零点、夹爪映射和控制频率需要针对设备核实。[实机接口与示例](../course/track1_details/track1_reference_scripts/scripts/dummy_eval.py)

桌面策略可以直接交给课程驱动。标定文件包含 `joint_fields`、`scale`、`offset` 三个数组，按任务的实际关节顺序给出。换算为设备读数 = 弧度 × 有符号比例 + 零点；每台机械臂需要自己的实测标定。推理依赖 OpenCV 和 NumPy，需提供仓库的机器人 URDF。每个新回合调用 `reset()`。这套桌面策略按 20 Hz 推进动作阶段，设备调度频率需与之对齐。

```python
from embodied_project.strategies.tabletop.deployment import course_policy

policy = course_policy("stack", weights="configs/policies/stack.json", calibration="measured-joints.json")
policy.reset()
actions = policy.get_action(obs)  # (1, 6), in device units
```

## 注册训练器

训练器是可选扩展。`tabletop_ars` 在仿真中训练抓取和放置残差，`tabletop_vision` 在渲染器掩膜上训练视觉分割头。两者复用相同的运行、日志和产物接口。其他算法可以用以下声明接入实验台。[实验与复现](policy-experiments.md)

```python
from embodied_project.training import TrainerSpec
from team_learning import train_model

def run(context, options):
    target = context.directory / "model.bin"
    for step, metrics, model in train_model(context.dataset, seed=context.seed, **options):
        model.save(target)
        context.report(step, **metrics)
        if context.stop_requested():
            break
    return {"model": target} if target.exists() else {}

trainer = TrainerSpec("team_trainer", "团队训练器", run, inputs=("dataset",),
                      schema={"epochs": {"label": "轮数", "type": "integer", "min": 1, "default": 10}})
```

在 `configs/plugins.yaml` 的 `trainers` 下添加 `team_trainer: team_extension:trainer`，或注册 `embodied_project.trainers` entry point。实验台从声明生成参数表单。设备选择、模型格式、指标名称和训练循环归训练器所有。用 `context.record_metadata(device=...)` 可保存实际设备等信息。函数返回指向本次运行目录内实际文件的映射，界面会提供下载。训练器可用 `context.environment(cameras=False)` 创建独立 Gym 环境，按需打开原生相机或创建多个环境。[训练上下文](../src/embodied_project/training/runner.py)

训练配方可保存为 YAML，经 `python -m embodied_project.training --config <文件>` 运行。最小字段是 task、trainer、seed 和 parameters，需要离线数据的训练器还应提供 dataset。作业的配置、代码指纹、逐步指标、状态和产物保存在 `outputs/training/<运行编号>/`。
