# 方块视觉、示教与并行强化学习

## 神经抓放策略

课程入口 `neural_contact` 根据权重记录的动作格式加载策略。分阶段配方使用独立训练并冻结的方块视觉模型。程序计算接近、抬升、搬运和撤离轨迹。Lift 的下降精对准和闭爪由 306,060 参数的 GRU 逐步调整，Stack 另有放前对准和松爪。每次调整依据最近四步的前视及腕视方块几何、关节跟踪误差、当前阶段和规划目标。网络在规划器当步命令上输出有界的六轴修正。零修正逐关节复现同一视觉及规划器发出的名义命令。[局部策略](../src/embodied_project/strategies/neural_contact/local_policy.py)

先从按整条轨迹划分的 EAI 实拍示教学视觉与动作之间的关联。实拍缺少仿真规划器的名义目标，因此辅助输出头只用于预训练。随后在独立训练布局中，用物理教师纠正同一时刻的名义动作，经过实际夹持和举起的成功片段用于监督局部输出头。训练和部署使用相同的动作范围、相机刷新频率和四步观测窗口。[示教训练](../src/embodied_project/strategies/neural_contact/local_imitation.py)

```sh
python -m embodied_project.strategies.neural_contact.local_imitation --task lift --vision outputs/structured-20m-20261127-RbVWpX/vision/vision.pt --output outputs/contact-bc/lift --train-layouts 64 --validation-layouts 16 --workers 4 --device cuda
python -m embodied_project.strategies.neural_contact run --config configs/training/neural-local-lift.yaml --bc outputs/contact-bc/lift/bc.pt --output outputs/contact-sac/lift --seconds 240 --device cuda
```

启动 SAC 前，模仿策略先独立执行开发场景。`readiness.json` 保存各工况的完整成功数和双指抬升记录。成功数为零即结束本次运行。SAC 只在模型决策的阶段采样，程序抬升期间产生的奖励仍回传给最后的局部动作。模型初值、中点和终点均可单独重载。`train` 只执行开发检查和在线学习，`run` 还在独立布局配对比较模仿和最终策略，`paired_course.json` 逐一列出新增及丢失的成功布局。[Lift 配方](../configs/training/neural-local-lift.yaml) · [SAC](../src/embodied_project/strategies/neural_contact/sac.py)

从已训的 Lift 策略继续采样可以使用以下入口。训练每五分钟保存策略与完整训练状态，收到运行目录的 `stop.request` 后结束。仅传入策略权重时，Q 网络、优化器和回放池重新初始化。具备完整状态时，额外传 `--resume-state` 并使用相匹配的策略快照，可继续使用已有的价值估计、回放和优化状态。

```sh
python -m embodied_project.strategies.neural_contact.continue_training --config configs/training/neural-local-lift.yaml --initial outputs/contact-sac/lift/seed-419/actor-final.pt --output outputs/contact-sac/lift-continued --checkpoint-seconds 300
```

## 直接从轨迹学习抓放，再用仿真强化学习微调

默认配方为 `version: 2`。规划器完成接近和搬运。下降、合爪、抬升、放低、松开各用一组可学习参数，根据阶段进度、规划位移、关节跟踪误差和腕部视觉直接修正活动手臂的六个关节目标。前视 RGB 用于定位，腕部提供方块位置和可见性。Stack 两块均可见时还使用它们的相对位置。

1. 按整条轨迹划分实拍示教。持续张开、合上、再次张开的夹爪信号定位接触动作，临近时窗用于标注下降、抬升和放低。由实际发出的关节目标减去同一阶段两端点之间的名义插值，得到局部修正标签。换算用标定比例，同一硬件零点在差值中抵消。阶段边界由观测推断。使用的示教和各阶段留出误差见 `bc/fit.json`。
2. 仿真教师在训练布局中读取方块位姿和指尖接触，修正视觉规划器发出的命令。学生学习相对同一步规划命令的修正，只接收部署时可用的 RGB 与关节观测。抓取标签来自验证双指抬起并保持至交接的片段，放置还须满足课程终局成功。每布局、手臂和阶段等权拟合，得到 `alignment/aligned.json`。
3. 在相同的开发布局和噪声上运行规划器、实拍模仿和仿真对齐后的策略。示教覆盖所需阶段，且在训练或开发回合中测得有效交接或成功，即可启动在线探索。规划器的成功数独立记录在 `development.json`。
4. RL 从对齐权重开始。每次只探索抓取或放置，在同一组布局试验沿径向、切向、高度与夹爪开度的正负调整。交接要求目标块底部离台至少 5 厘米，且指定夹指连续三步有接触。堆叠放置得分考虑松爪前的水平与垂直误差、终局支撑与居中，以及课程成功。训练日志记录独立布局、实际动作变化、有效交接和完整任务结果。开发布局决定是否保留提案，`retained-NNN.json` 保存每次完成尝试后的权重。
5. 独立选型和最终评测都通过课程入口，使用同样的基准与组合扰动配置，二者布局互斥。每个阶段与其他阶段使用相同布局和执行器噪声。`pipeline.json` 标明入选权重及最终评测来源。

```sh
python -m embodied_project.strategies.hybrid --pipeline outputs/structured-20m-20261127-RbVWpX/pipeline.json --check-only --device cuda
```

去掉 `--check-only` 运行完整流程。`--pretrained-run <已有运行目录>` 可复用相同视觉、标定、示教拆分和仿真布局下的模仿权重。在线时间预算按每个任务的探索时间计算，验证和最终评测另计。历史的 `local_grasp_v1` 权重和旧版配方可继续回放。[训练配方](../configs/training/hybrid-grasp.yaml)

## 从示教训练全程关节控制器

从仓库根目录运行下列命令，会为 Lift、Stack、Sort 各训练一个控制器，共享一份视觉权重，并通过工作台使用的评测器重载权重跑 RGB 闭环。每次运行写入新的 `outputs/structured/<运行编号>/`，`pipeline.json` 记录各阶段产物和评测报告的路径。[联合入口](../src/embodied_project/strategies/structured/__main__.py) · [smoke 配方](../configs/training/structured-smoke.yaml)

```sh
python -m embodied_project.strategies.structured --device cuda
```

CPU 可使用 `--device cpu`。环境需要项目的 `neural`、`sim` 和 `data` 依赖，以及三个课程数据目录中的同步视频。smoke 优先读取 `outputs/pretrained/resnet18-f37072fd.pth`。首次使用 ImageNet 初始化也可由 TorchVision 载入。配方中的标定文件依据课程编码器范围、统一零点与正方向假设，将实拍轨迹的 `.pos` 换算为仿真弧度。实机使用时应填写对应手臂的实测映射，Sort 的字段顺序为左臂后接右臂。

| 阶段 | 输入和学习目标 | 交付给下一阶段 |
| --- | --- | --- |
| `object_vision` | 前视与活动手臂腕部的同步 RGB 和仿真实体掩码。共享 ResNet-18 前三种分辨率的特征用于分割红、绿方块。采样覆盖示教运动中的不同时刻，并扰动相机安装及成像。按独立场景的前景 IoU 选权重。 | `vision.pt`。每个视角、每个颜色各输出一个方块中心、宽高、四倍角朝向编码和置信度。不可见时七项全零。 |
| `object_imitation` | 按整条示教分出训练、验证与留出集。以 20 Hz 对齐画面、关节状态和目标，一次性缓存冻结检测器的输出。GRU 使用最近四个控制步的几何、关节、上一动作和任务编号拟合示教指令。 | 各任务的 `actor.pt` 和 `split.json`。权重中含动作单位、相机次序、关节布局和视觉权重摘要。 |
| `object_sac` | 从同任务示教权重初始化。独立物理进程采样方块位置、朝向、质量、摩擦、安装误差和执行噪声。用立方体与夹爪的投影近似每个视角的可见轮廓，加入定位误差、漏检和一帧延迟。双 Q 网络另读仿真状态。采样时由一个 actor 批量决策。 | 含示教父权重和视觉权重摘要的 `actor.pt`。成功结束回合，超时使用最后一个物理状态估计后续价值。 |

评测策略 `object_gru` 每次读取新的多视角 RGB，通过真实检测器测量图像，再由控制器输出下一步关节目标。每臂五个关节预测有界增量，夹爪预测绝对位置。评测配方的 `parameters.artifact` 选择任务控制器，`parameters.vision` 选择共享视觉权重，加载时核验两者的匹配关系。[推理入口](../src/embodied_project/strategies/structured/policy.py)

smoke 默认每任务最多取 3 条训练轨迹、3 条验证轨迹，每条取前 32 个控制步。SAC 每任务用两个环境采 32 步。随后在基准和组合扰动场景各执行一个 6 步 RGB 回合。视觉指标按视角报告，实拍定位另用 20 个前视粗标点核对。这里的回合长度用于检查接口和权重，课程成功率需另用完整时限和独立布局评估。

三个训练器也分别注册在工作台中。修改课程数据、随机化或训练规模时，可调整联合配方中的对应阶段。仿真采样的 `steps` 统计全部环境的控制步总数，`updates_per_batch` 表示每批并行采样后的梯度更新次数。[训练器参数](../src/embodied_project/strategies/structured/trainer_plugin.py)

## 单张 RTX 4090 的训练速度

平台使用 PyTorch 2.7，容器的 CPU 配额相当于 10 核。下列 SAC 参数在三个任务上分别测了 16,384 个环境步。表中取前 2,048 步之后的吞吐，计入梯度更新、回合重置和中途保存。[测速入口](../examples/benchmark_structured.py)

```yaml
sac:
  num_envs: 32
  physics_workers: 10
  batch_size: 128
  updates_per_batch: 8
  cuda_graphs: true
```

| 任务 | 环境步/秒 | 100 万步预计耗时 |
| --- | ---: | ---: |
| Lift | 1,640 | 10 分钟 |
| Stack | 1,450 | 12 分钟 |
| Sort | 1,130 | 15 分钟 |

单卡依次完成三个任务，各 100 万步的 SAC 合计约 36 分钟。按 24 个训练场景/任务、6 个验证场景/任务、250 条示教按回合分区、视觉和示教各训练 20 轮估算，前两阶段另需约 3–5 分钟。预训练耗时由独立场景和每任务 10 条原始示教的限量测速外推。完整成功率评测单独计时。
