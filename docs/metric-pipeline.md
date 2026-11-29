# Lift、Stack 和 Sort 的训练与控制

程序决定哪只手工作、何时靠近、抬起、转运和撤回。独立视觉模型估计方块在哪、相对夹爪偏了多少。局部策略（actor）在指定接触阶段修正程序给出的动作，每一步都能读到新的关节状态。早期 SAC 训练用双 Q 网络（critic）估计动作的长期回报。11 月 29 日的终局策略梯度实验直接用同布局多次尝试的实际成败更新 actor。

截至 2026 年 11 月 29 日，三个任务已使用定稿前视和新版阶段控制完成模仿学习。下文列出视觉盲测的逐帧定位率、模仿策略的整局成功率，以及 11 月 27 日已发布策略的历史成绩。

11 月 30 日的本机终评在每个任务的同一批 50 个新布局上分别运行正常课程相机与强观测扰动。两种条件下，Lift 成功 49、50 局，Stack 成功 40、22 局，Sort 成功 41、42 局。Lift 和 Stack 使用原始模仿策略，Sort 使用强化学习选出的权重。[完整方案、训练曲线及六份工作台报告](../outputs/end-to-end-20261129/report.md) · [部署与复测说明](course-release.md)

![示范、视觉、历史 SAC 训练与三项任务的在线控制](images/metric-training-and-control.png)

<details>
<summary>可编辑流程图</summary>

```mermaid
flowchart TB
    subgraph Train["训练与选型"]
        Sim["仿真同步图像与几何标签"] --> Vision["独立训练并冻结视觉模型"]
        EAI["实拍示范轨迹<br/>同步 RGB、关节实测和指令"] --> Prior["预测示范关节增量<br/>迁移时序编码器"]
        Vision --> Prior
        Expert["仿真专家实际执行<br/>按双指携带或课程结果选示范"] --> BC["行为克隆 BC<br/>学习可执行的局部动作"]
        Prior --> BC
        Vision --> BC
        BC --> SAC["早期 SAC 实验<br/>更新 actor 与双 critic"]
        BC --> RLOO["同一扰动布局重复尝试<br/>以课程终局成败更新 actor"]
        BC --> Choose["独立开发布局比较<br/>冻结选中的 actor"]
        SAC --> Choose
        RLOO --> Choose
    end
    subgraph Run["部署时的一个控制周期"]
        Live["前视 RGB、当前腕视 RGB、实测关节角"] --> Sense["估计桌面 XY、腕部相对位置和可见度"]
        Sense --> Macro["宏阶段程序<br/>选手臂、阶段和名义目标"]
        Macro -->|程序控制阶段| Command["发出关节与夹爪目标"]
        Macro -->|局部控制阶段| Actor["已选 actor<br/>结合关节与视觉计算有界动作"]
        Sense --> Actor
        Actor --> Command
        Sense --> Check["按配置验抓或复核放置"]
        Check -->|确认、等待或恢复| Macro
        Command -->|下一拍实测| Live
    end
    Vision -.-> Sense
    Choose -.-> Actor
```

</details>

**训练数据如何变成动作。** 视觉模型用逐帧仿真标签分别学前视方块中心，以及方块中心相对两指垫中点的三维偏差和腕视可见概率。真实 EAI 示范按整条轨迹分组，在降爪、闭爪等阶段学习“当时发出的关节目标减去实测关节角”。真实记录没有同状态下程序原本会发出的指令，因此只迁移编码器，丢弃辅助动作头。仿真里可以同时取得程序名义动作和专家实际发出的动作，两者之差给出了六轴残差标签。抓取示范按双指携带与提起交接核验，放置标签还要求整局成功。Stack 的四维精放策略另用成功堆叠示范训练。

**强化学习如何接上。** SAC 从 BC 权重起步，在基础、中等和强扰动布局跑完整任务，改变初始姿态、相机和物体物理参数，并施加执行噪声。两次神经决策之间由程序执行的每个物理步，都计入前一动作的折扣回报，闭爪动作就能收到随后抬起或掉落的结果。双 critic 用回放数据学习回报，actor 据此调整动作，可用同配置的成功示范约束漂移。选型比较开发集的整局成功，同时保留 BC 和最佳 RL 权重。模型冻结后再做独立强扰动与课程评测。

## 定稿的前视定位模型

前视输入是一张 RGB 图像。输出为各任务目标的可定位概率和桌面 XY（米），拒绝报点时 `xy` 为 `None`。训练标签取同次曝光的仿真实例掩码与方块中心。数据按整个布局切分，直接监督模型使用 1,356 个训练布局（21,428 帧）和 150 个验证布局（7,123 帧）。新增的 900 个布局在三个任务及基础、中等、强扰动间均分。清晰目标才参与坐标损失，X、Y 使用相同的毫米标尺。历史分任务模型还使用了更早的方块检测训练数据。[采集与标签投影核验](../outputs/front-metric-20261127/report.md) · [训练与选型方案](../outputs/front-taskwise-20261128/selection-protocol.json)

每个任务在验证集上固定一种模型，红绿两色沿用该任务的选择。下表是冻结后的独立自然轨迹盲测。10 毫米定位率以所有清晰目标为分母，要求给出坐标且误差不超过 10 毫米。P90 是已报坐标的清晰目标中，90% 的误差所处的上界。

| 任务 | 最终前视 | 红块定位率 / P90 | 绿块定位率 / P90 |
| --- | --- | ---: | ---: |
| Lift | 从共享权重出发，用 Lift 数据微调整网 | 96.2% / 6.5 毫米 | — |
| Stack | 共享续训、Stack 微调、Stack 从头训练三个网络，等权平均坐标和可见概率 | 89.3% / 10.1 毫米 | 93.4% / 6.6 毫米 |
| Sort | 历史分任务模型，使用冻结的检测编码器和已校准的红绿定位头 | 90.3% / 8.2 毫米 | 89.5% / 9.3 毫米 |

90 个自然布局共 6,258 帧，五个任务与颜色组合等权平均为 **91.7%**。同帧的上一版共享模型为 90.1%，历史分任务模型为 90.6%。按布局配对重采样，最终版相对二者的差值分别为 +1.7 个百分点（95% 区间 +0.3 至 +3.2）和 +1.2 个百分点（−0.8 至 +3.0）。最终版在自然轨迹强扰动部分为 84.4%，控制程序实际取图时为 97.1%。自然轨迹的完全遮挡误报为 0/903，另外 90 个主动遮挡布局中为 5/1,100。[独立盲测与红块训练曲线](../outputs/front-taskwise-20261128/report.md)

Stack 红块的 1,191 个清晰目标全部得到坐标，历史版漏报 89 个。已报坐标的误差 P90 从历史版 7.5 毫米增至 10.1 毫米，上一版共享模型为 9.9 毫米。定稿版本改善了清晰红块的报点覆盖，精放时仍需关注约一厘米的定位偏差。[分条件误差及逐布局计数](../outputs/front-taskwise-20261128/fresh-natural.json)

在仓库根目录运行下例即可加载定稿模型。搬运到另一台机器时解压完整权重包，并把路径指向包内 `vision.json`。程序启动时加载一次，同一实例可处理后续帧。[本地加载清单](../outputs/front-taskwise-20261128/best/vision.json) · [完整权重包](../outputs/front-taskwise-20261128/front-vision-weights.zip)

```python
from embodied_project.perception.front_localizer import load_task_front

front = load_task_front("outputs/front-taskwise-20261128/best/vision.json", "stack")
red_xy_m = front.predict(front_rgb)["red"]["xy"]
```

## 使用定稿视觉的模仿学习

三个任务的示范特征和在线策略共用各自的视觉配置。前视拒绝定位时，六轴策略的该颜色 XY 置零、前视有效标志清零，腕视的相对位置和可见度照常输入。宏阶段只从已定位的目标生成抓取点。Stack 已训练的对齐观测器保留其拟合时使用的原生图像特征，精放 actor 额外读取定稿前视的红绿相对位置。缺少任一坐标有独立的缺测编码，可以与偏差为零的真正对齐区分。[视觉配置](../configs/perception/control) · [模仿学习配置](../configs/training/metric-imitation.yaml)

| 阶段 | 学习内容 | 仿真训练 / 验证布局 |
| --- | --- | ---: |
| Lift 接触 | 右臂降爪、闭爪时的六轴微调 | 120 / 36 |
| Stack 接触 | 右臂抓红块、下放与释放的六轴微调 | 192 / 48 |
| Sort 接触 | 右臂红块、左臂绿块，两臂共用该任务的策略 | 240 / 60 |
| Stack 精放 | 冻结本次 Stack 接触权重，学习三维对齐位移和松爪投票 | 192 / 48 |

六轴训练先用真实轨迹预测关节指令增量，迁移时序编码器，再用仿真专家实际执行的动作训练残差头和编码器。训练与验证按整条真实轨迹或整个仿真布局分开。三个扰动等级在每个仿真集合里均分。抓取样本要求在抬起交接前连续三个执行步满足双指接触和方块底面至少离桌 5 厘米。重试前的失败抓取样本按手臂丢弃。Stack 精放还要求进入精放时两指都接触红块、整局堆叠成功，且松开后没有靠重新夹取才完成。

下面的命令只打印配置、阶段顺序和产物路径。正式执行时去掉 `--plan`。可用 `--task lift|stack|sort` 单独选任务，已有本次 Stack 接触权重时可用 `--task stack --stage placement` 继续精放。配置中的前视、腕视、Stack 对齐权重以及 `datasets/eai/<任务>` 的视频和关节记录需要在训练机器上可读。[训练入口](../src/embodied_project/strategies/metric_contact/bc_workflow.py)

```shell
python -m embodied_project.strategies.metric_contact imitate --output outputs/metric-bc-next --plan
```

六轴权重写入 `<输出>/<任务>/contact/bc.pt`，Stack 精放权重写入 `<输出>/stack/placement/bc.pt`。动作误差记录在各自的 `fit.json`。可用对应的 `evaluate --development-only` 在相同留出布局比较 BC 和零修正基线。六轴评测按手臂报告首抓稳定提起率（分母为全部布局），Stack、Sort 另报空夹转运率（分母为实际进入转运的次数，空夹为两个指垫均未接触指定块）。Stack 精放评测还报告确认携带到精放后最终堆成的比例。

### 11 月 29 日的模仿学习结果

三项六轴策略各完成 12 轮实拍轨迹预训练和 24 轮仿真动作模仿。表中误差为仿真模仿第 1 轮和第 24 轮的分组均衡验证 MAE，单位为归一化动作。Stack 另训 40 轮精放，验证集上每步三维位移误差从 1.078 降到 0.571 毫米。[验证曲线](../outputs/bc-20261129-0024/bc-validation.png) · [精放验证记录](../outputs/bc-20261129-0024/stack/placement/fit.json)

| 任务 | 六轴验证 MAE | 模仿策略成功 / 开发布局 | 零修正对照 | 模仿策略分基础 / 中 / 强扰动 |
| --- | ---: | ---: | ---: | ---: |
| Lift | 0.3964 → 0.0455 | 24/24 | 23/24 | 8/8 · 8/8 · 8/8 |
| Stack | 0.4086 → 0.0707 | 15/24 | 11/24 | 7/8 · 5/8 · 3/8 |
| Sort | 0.3872 → 0.0248 | 21/24 | 19/24 | 8/8 · 6/8 · 7/8 |

Lift 和 Sort 的对照关闭六轴动作修正。Stack 两组共用同一六轴抓取策略，仅比较末段精放动作。每个候选在每个布局从新建的仿真场景开始，24 对都通过抓取交接一致性检查。Stack 有 20 局在进入精放时仍被双指夹住，其中 14 局成功堆叠。Sort 观察到的 47 次转运均有手指接触目标块。三项结果按仿真环境的整局成功判据计分。[Lift 逐局汇总](../outputs/bc-20261129-0024/lift/dev-bc/development.json) · [Stack 逐局汇总](../outputs/bc-20261129-0024/stack/dev-bc-isolated/development.json) · [Sort 逐局汇总](../outputs/bc-20261129-0024/sort/dev-bc/development.json)

### 11 月 29 日的强化学习复核

三个任务都完成了从本轮 BC 起步的 SAC。开发集按整局成功选择中期或末期权重，随后冻结，各候选在同一批布局上跑完整局。下表记录平台物理仿真。两批独立强扰动使用不同的种子。每格依次给出 BC 与开发集选出的 RL 候选，各任务的训练只用一个优化器随机种子。

| 任务 | 混合扰动开发集 | 第一批独立强扰动 | 冻结原权重再换一批强扰动 |
| --- | ---: | ---: | ---: |
| Lift | 24/24 · 24/24 | 24/24 · 23/24 | 72/72 · 64/72 |
| Stack（精放） | 15/24 · 14/24 | 7/24 · 9/24 | 未完成 |
| Sort | 21/24 · 23/24 | 22/24 · 24/24 | 62/72 · 61/72 |

Lift 在第二批有 8 个布局因更换局部策略而由成功变为失败。Sort 在第二批有 6 个布局由失败变成功，7 个由成功变失败。Stack 当前端到端成功率低，首批的两局差距不足以证明精放策略获得了稳定收益。三个任务保留本轮 BC 作为复现实验的比较基准。首批和复核批都是独立强扰动测试，正式课程网格成绩见后面的历史发布记录。[Lift 复核](../outputs/bc-20261129-0024/lift/confirm-strong/final-strong.json) · [Stack 首批](../outputs/bc-20261129-0024/stack/dev-rl/final-strong.json) · [Sort 复核](../outputs/bc-20261129-0024/sort/confirm-strong/final-strong.json) · [完整训练曲线](../outputs/bc-20261129-0024/charts/training-0142.png)

**训练信号与控制权限。** 课程环境在任务完成时给 1。旧 SAC 使用折扣回报、几何势函数差以及探索熵。每个局部动作会收到直到下次局部决策或终局之间的物理步奖励。Stack 中，冻结的前缀负责抓取和搬运，精放网络每步能修正最多 2 毫米并申请松爪，程序负责复核、再对中、实际开爪和放后修正。首轮 444 个完整训练回合里有 40 局没得到任何精放动作。251 个成功回合中，有 140 个经过程序再对中确认才松爪。因此整局成功率可评价整机，却不能单独解释局部网络学会了哪项操作。[课程奖励](../src/embodied_project/sim/envs/base.py) · [决策间回报](../src/embodied_project/strategies/neural_contact/sampler.py) · [精放权限](../src/embodied_project/strategies/metric_stack/policy.py) · [逐局记录](../outputs/bc-20261129-0024/stack/sac-first/episodes.jsonl)

**动作定义有一处结构性不匹配。** 精放前 3 维是真实可执行的连续 XYZ 位移。第 4 维在 SAC 里同样是连续变量，参与动作价值和探索熵计算。执行器却只判断该维是否超过 0.5，并在三次连续同意后发起松爪复核。在相同状态和相同 XYZ 下，第四维取 0.6 或 0.9 产生完全相同的投票与驱动指令。训练器仍可为这两者预测不同价值。这个不匹配可以由代码直接验证，其对成功率的独立影响尚未量出。[连续动作分布](../src/embodied_project/strategies/metric_stack/policy.py#L69) · [实际投票](../src/embodied_project/strategies/metric_stack/policy.py#L419) · [价值与熵](../src/embodied_project/strategies/metric_stack/sac.py#L51)

**可复核的退化。** 在相同的 24 个抓取前缀中，BC 位移与 BC 松爪成功 15 局，仅替换为末期 RL 位移成功 13 局，仅替换为 RL 松爪成功 14 局，两项全替换为 RL 成功 12 局。141 个留出专家动作上的位移误差由 0.571 增到 0.662 毫米，按布局均衡的继续夹持正确率从 94% 降到 45%。另在能进入精放的 22 个布局替换首步动作，保持后续随机策略一致，每种首步使用三个配对动作种子。末期 critic 在 21 个布局偏好 RL 首步，估计的优劣方向与实测平均软回报在 10 个布局一致。每布局三次续跑只支持初步诊断。Stack 已核对每个对照的新建场景与前缀；Lift、Sort 的旧评测复用仿真场景，虽在重复布局能复现记分，仍需新建场景和交换候选顺序来排除求解器历史对小幅差异的影响。[交叉动作逐局记录](../outputs/bc-20261129-0024/stack/cross-action-dev.jsonl) · [首步动作价值核验](../outputs/bc-20261129-0024/stack/critic-direction-dev.jsonl)

**数据覆盖。** 精放模仿学习使用的 80 个成功训练布局中，基础、中等、强扰动分别贡献 47、20、13 个。21 个布局在进入精放时偏心超过 6 毫米。在线首轮 347 个确认携带入场的回合有 181 个落在这个范围，其中 88 个成功；偏心不超过 6 毫米的 166 局中有 133 个成功。实拍演示可用来学习抓取方向、动作幅度和时序。要知道同一局部状态换个动作会怎样，需从仿真相同前缀执行分支并保存真实结果。[成功示范筛选](../src/embodied_project/strategies/metric_stack/collect.py) · [在线回合](../outputs/bc-20261129-0024/stack/sac-first/episodes.jsonl)

**两个已结束的对照。** Sort 仅降低初始探索温度后，中期、末期在开发集分别为 22/24、19/24，原配置为 19/24、23/24。Stack 试验将 SAC 的示范约束改为 BC 所用的布局采样、三维位移损失与松爪分类损失。新版早期冻结评测为 13/24，同组 BC 为 15/24。后续整局排名已中止，末期仅保留训练日志和候选权重。复现该实验使用 `metric_stack.sac --match-imitation` 和本轮精放 BC；训练回合的成功率不能替代冻结策略成绩。[Sort 开发集](../outputs/bc-20261129-0024/sort/dev-rl-temperature/development.json) · [Stack 早期冻结评测](../outputs/bc-20261129-0024/stack/dev-rl-aligned-early/development.json) · [Stack 对照训练汇总](../outputs/bc-20261129-0024/stack/sac-supervision/summary.json)

### 同一布局重复尝试的终局强化学习

Stack 从本轮精放 BC 开始，冻结视觉、抓取前缀和松爪复核。每个新布局独立重建 4 个仿真场景，配对初始物理状态和执行噪声，只改变策略采样。网络每步给出最多 2 毫米的三维位移，并采样一次是否申请松爪。课程判定整局成功得 1 分，失败得 0 分。每条轨迹的分数减去同布局另外三条的平均分，据此更新该条轨迹实际执行动作的概率。全成功或全失败的组贡献零梯度。抓取阶段失败的整局也计入分母。这个留一均值基线的策略梯度称为 RLOO。[训练实现](../src/embodied_project/strategies/metric_stack/outcome_train.py) · [独立物理采样](../src/embodied_project/strategies/metric_stack/outcome_rollouts.py) · [Ahmadian 等，ACL 2024](https://aclanthology.org/2024.acl-long.662/)

在单独的 24 个布局，只替换精放最初四个动作的位置修正，后续交还给 BC。BC 成功 11/24，按视觉对中同为 11/24（救回 2 局、失去 2 局），按真值对中 11/24（各 1 局），同幅反向修正 7/24（失去 4 局）。24 组均通过场景和前缀配对检查。正式训练覆盖基础、中等、强扰动，每批 6 个布局，每批最多更新一次。独立开发集比较 BC、中期和末期 RL，在另 48 个未见强扰动布局比较冻结策略。固定补偿在单独的 18 个布局从零偏置和六个方向的 0.35 毫米偏置选定，再去同一强扰动集比较。[逐布局动作干预](../outputs/stack-outcome-20261129-a/probe/summary.json) · [训练配置](../outputs/stack-outcome-20261129-a/train/config.json)

**Stack 首段。** 192 个训练布局、768 局、165,376 个控制步产生了 56 个组内成败不同的布局和 30 次权重更新。36 个三档均衡的开发布局上，BC 为 28/36，中期和末期 RL 均为 29/36，按预定规则选中中期。48 个独立强扰动布局上，BC 为 25/48，中期 RL 为 22/48，固定世界坐标 Y 方向 −0.35 毫米补偿为 25/48。配对结果中，RL 与 BC 共同成功 22 局，共同失败 23 局，剩下 3 局仅 BC 成功。48 条入选 RL 策略的仿真轨迹已归档。[训练曲线](../outputs/stack-outcome-20261129-a/charts/training-0222.png) · [冻结权重同场评测](../outputs/stack-outcome-20261129-a/verified-result.json) · [强扰动逐局记录与回放](../outputs/evaluation/20261129-022359-6d120267/episodes.jsonl)

**Lift 和 Sort。** 两者从各自定稿的六轴 BC 开始。精细动作包含五个手臂关节和夹爪的连续修正量。Lift 用整局提起成功计分，Sort 用红绿块均入格、放稳且脱离机械臂计分。两项均记录实际执行动作对应的六维采样，按同布局四次尝试的终局差更新。双指夹持率以及红、绿各自的入格率用于解释成败。后续三任务在各自相同的 36 个强扰动开发布局上跟踪权重，另留 48 个全新强扰动布局作最终盲测。[六轴终局训练](../src/embodied_project/strategies/metric_contact/outcome_train.py) · [逐局得分与动作核验](../src/embodied_project/strategies/metric_contact/outcome_rollouts.py)

**固定监测集。** 强度为 1 时，各相机的平移、旋转和成像分别抽取，方块朝向、质量、惯量和摩擦随布局变化。每个冻结权重确定性地从桌面重置跑到课程终局。监测报告按种子对齐 BC 得分，区分新救回和新丢失的布局。Lift 终局强化学习的 576 个训练回合全部成功，0 次更新，固定强扰动 BC 成功 34/36，已结束 Lift 训练。Sort 的 BC 基线为 29/36，首段第 360、480、576 局的权重分别为 32、26、31/36。[物理评测入口](../src/embodied_project/strategies/control/outcome_monitor.py) · [固定集曲线](../outputs/outcome-three-20261129-a/charts/fixed-validation-latest.png)

**增加强扰动占比的对照。** 在原实验继续训练时，另从 Stack、Sort 的原始 BC 各启动一条新实验。按基础、中等、强扰动排序，每批 6 个布局由 `2,2,2` 调为 `1,1,4`。采用原任务初次运行的模型权重、优化器种子、训练种子范围、学习率 `5e-5` 和每布局 4 回合。每条实验从同一个固定强扰动开发集的 BC 基线开始比较。[采样实现](../src/embodied_project/strategies/control/outcome.py) · [Stack 新配置](../outputs/outcome-strong-20261129-a/stack/train/config.json) · [Sort 新配置](../outputs/outcome-strong-20261129-a/sort/train/config.json)

### 已有实机轨迹能提供哪些动作标签

2026-11-28 用本地 CPU 检查了 250 条实机轨迹。按种子 419 整条划分，225 条分给训练或验证，25 条留作测试。实测关节、操作者发出的关节指令和视频能按原始帧号对应。在 222 条轨迹中，从夹爪指令识别出了局部操作片段。这些阶段由指令推断，实机记录没有逐帧的双指接触真值。下表的动作标签按 20 Hz 计数。视觉窗口只处理了每个任务抽出的 6 条训练轨迹和 3 条验证轨迹。

| 任务 | 有局部片段 / 训练与验证轨迹 | 已索引的实机动作标签 | 带视觉的训练窗口 | 带视觉的验证窗口 |
| --- | ---: | ---: | ---: | ---: |
| Lift | 44 / 45 | 1,260 | 189 | 84 |
| Stack | 89 / 90 | 4,966 | 347 | 165 |
| Sort | 89 / 90 | 7,670 | 532 | 256 |

预测人下一步如何控制关节时，用同帧的「发出指令减实测关节角」作标签。共 1,573 个带视觉的时序窗口已由模仿学习入口读回。每个任务目录的 `human_targets.npz` 保留原始帧号、手臂、估计阶段与两组关节角，`real_aux_pilot.npz` 保存已抽取的视觉窗口，可传给六轴模仿入口的 `--real-features`。[实机标签与窗口提取](../src/embodied_project/strategies/metric_contact/real_alignment.py) · [实拍闭爪前后对照](../outputs/real-demo-alignment-20261128/contact-frames.jpg)

训练六轴微调还需要知道人在程序路点的基础上修了多少。用定稿视觉和当前大阶段程序，在上述 27 条实机录像上回放，以首次右臂闭爪为时间锚。在同臂同抓取阶段的 702 个控制步中，当前六轴修正范围能够同时还原人类六轴指令的有 **0 个**，即便允许每轴误差 1° 也是 0 个。115 个右臂闭爪步的肘关节全部超出 ±0.045 rad（约 2.6°）的修正范围。Sort 另从左臂抓取阶段单独回放，238 个同阶段控制步也没有可直接使用的六轴标签。这个比较使用课程提供的名义关节换算，结论限于当前路点、修正范围和回放样本。实机窗口可用于预训练时序编码器，六轴微调仍需与程序路点配对的监督。[逐任务计数与复现配置](../outputs/real-demo-alignment-20261128/summary.json)

以下命令重做实机标签提取和抽样回放，全程只做预处理。

```shell
python -m embodied_project.strategies.metric_contact.real_alignment --output outputs/real-demo-alignment-20261128 --train-replays 6 --validation-replays 3
```

### 训练前的仿真专家示范检查（2026-11-29）

以下数据来自生成标签的仿真专家。新版控制模型还未进行 BC 或 SAC 训练。基础、中等、强扰动的布局数量相同，执行噪声标准差为 0.003 弧度。六轴采集入口已读回 Lift 的 252 个、Stack 的 661 个、Sort 的 965 个合格动作样本，三个任务均通过训练和验证的分阶段覆盖检查。Lift 6/6 局完成，Sort 6/6 局两块均入格。Stack 单用六轴专家时，10/12 局在交接时稳稳夹持，5/12 局完成堆叠。其中 4 个强扰动布局都没有符合筛选条件的下放标签，正式采集时仍需检查覆盖。[专家检查与样本计数](../outputs/expert-readiness-20261129/summary.json)

Stack 精放另用六轴专家抓取，在两组各 6 个布局比较生成示范的公式。旧公式把夹持负载带来的关节指令与实测差计入方块尚待移动的距离。新公式只用红绿块当前的水平偏差和上下表面间隙给出移动与松爪标签。合格示范要求进入精放时两指接触红块、整局通过，且松爪前无需程序再对中、松爪后无需重抓。首次 6 局的合格示范从 1 增到 4，另 6 局从 2 增到 3。两组合计，专家整局成功从 11/12 变为 10/12。这项修改用于生成模仿学习标签。学习后的策略成功率要等训练后在独立布局测量。[精放标签生成](../src/embodied_project/strategies/metric_stack/collect.py) · [逐布局对照](../outputs/expert-readiness-20261129/stack/fresh-paired)

## 三个任务由谁控制

| 任务 | 程序与局部 actor 的交接 | 可选的视觉反馈 |
| --- | --- | --- |
| Lift | 右臂程序接近红块。六轴 actor 在下降、闭爪时修正五个手臂关节和夹爪，随后由程序接手上提与保持。 | 提起期间看方块是否跟随夹爪，确认漏抓且时间足够时重新定位、再抓。 |
| Stack | 右臂按示范路点接近、抓红块、搬到绿块上方并下放，六轴 actor 修正抓取和下放。随后专用 actor 看红绿水平偏差、垂直间隙与可见度，每步发出最多 2 毫米的位移，第四个输出投票决定松爪。程序负责限时退出和缓慢开爪。 | 可在初开爪时抑制已观察到的外漂。完全松爪后还可等待方块稳定，用连续多帧前视、腕视和实测开度复核。证据一致地表明红块仍受支撑但偏心、时间也足够时，才重新夹起、对中、放回、撤手并再观察一次。 |
| Sort | 右臂送红块，左臂送绿块。各臂程序负责接近、提起、搬运和退场。两臂共用该任务的六轴 actor，在本臂下降、闭爪、落位和释放时修正名义目标。 | 两臂分别验抓。提起时用本臂腕视、前视和实测夹爪判断方块是否随手移动。确认携带才转运。证据不足可短暂停留，漏抓且时间够则张爪、重新观察并短程再抓。耗尽机会后按剩余时间换臂或结束。 |

### 新一轮模仿学习的大阶段

三个任务的示范采集、策略部署和后续强化学习共用配置项 `guarded_stages`。已有权重按各自保存的反馈配置加载。[训练配置](../configs/training/metric-imitation.yaml) · [策略装配](../src/embodied_project/strategies/metric_contact/feedback.py)

- **找目标。** 开局能定位就直接接近。定位中断后每个控制步重新取图，恢复需要连续两帧看到本次所需的方块，且单块的位置变化不超过 15 毫米。Stack 需要同帧看到红绿两块。在停靠区，先观察 3 步，再用 12 步向外转肩最多 7° 让开前视遮挡。手腕已离开停靠位时退回本局的起始姿态。夹爪保持原指令。每次寻目标共给 18 步，时限包含间歇可见的帧。Sort 右臂耗尽时通过编码器核对已让开，随后左臂可以独立完成绿块。其余无法继续的情况以具体原因结束本局。接近路点超出关节范围时，退开后允许重新定位求解一次。[寻目标控制](../src/embodied_project/strategies/tabletop/acquisition.py)
- **闭爪到抬升。** 抬升的第一条夹爪指令从局部策略最后实际发出的闭爪目标平滑接续。其他关节、抬升终点及原插值时间不变。Stack 和 Sort 用前视、本臂腕视和编码器判断方块是否跟随夹爪抬升。Stack 确认漏抓且时间足够可重抓一次，直到抬升最后仍无把握时最多复看 4 步。进入精放前再看一次红块是否仍在夹爪附近，持续丢失则结束。[抓取交接](../src/embodied_project/strategies/metric_contact/sort_control.py)
- **Stack 松爪。** 局部模型投票松爪或累计执行 40 个对齐动作后，程序保持当前驱动目标，重新观察最后一次移动的结果。连续两帧确认水平偏差不超过 5.5 毫米、高度间隙绝对值不超过 3 毫米，并通过腕视可见性和几何一致性检查，才开始缓慢松爪。若仍能清楚看到持物和偏差，程序按带符号的视觉误差闭环修正，每步最多 2 毫米、至多 22 步。若确认失败，则保留夹持并记录原因。松开后的偏心复核仍有独立的一次重放机会。需要程序兜底修正才成功的精放轨迹不作正常精放 BC 的标签。[精放控制](../src/embodied_project/strategies/metric_stack/policy.py) · [样本筛选](../src/embodied_project/strategies/metric_stack/collect.py)

课程评测、示范采集和强化学习采样都识别大阶段的失败终点。正常动作完成后允许最多 24 步等待物理稳定和课程成功判定。评测以终止原因区分目标持续缺失、路点不可达和对齐未确认等结果。强化学习将这些失败作为终止转移，最后一次局部动作仍收到后续物理步的回报。[评测循环](../src/embodied_project/evaluation/rollout.py) · [六轴采样](../src/embodied_project/strategies/neural_contact/sampler.py) · [精放采样](../src/embodied_project/strategies/metric_stack/sampler.py)

**冻结权重的故障回归（2026-11-28）**。使用定稿视觉、已发布推荐局部策略、上面的阶段配置和 `hybrid.training.trial`，动作扰动标准差为 0.003 弧度。人为遮挡在指定阶段屏蔽前视定位结果，其余传感器和关节控制照常运行。以下种子用于复现特定故障，整套留出布局的成功率需另行测量。

| 任务与布局种子 | 条件 | 课程结果 |
| --- | --- | --- |
| Lift 65100018 | 前 6 次前视定位被屏蔽 | 第 8 帧恢复接近，第 78 步提起成功 |
| Lift 65100018 | 全程屏蔽红块定位 | 第 18 步结束，原因 `target_unavailable` |
| Stack 69400000、69400005、69400016、69400033 | 按种子生成扰动 | 四局均完成，最终中心偏差按顺序为 3.83、4.42、0.93、2.38 毫米 |
| Sort 67100000、67100002 | 按种子生成扰动 | 两局均两块入格，分别在第 333、334 步完成 |
| Sort 67100000 | 全程屏蔽红块定位 | 第 18 步跳过右臂，左臂将绿块入格，第 221 步以 `right_target_unavailable` 结束 |

Sort 67100000 还复现了抬起后误重抓。红块已由两指夹持、中心高度约 90 毫米，前视恰好被挡。新判断将抓前的前视坐标与闭爪时腕视看到的目标对应起来。之后若前视缺失，腕视连续三次观测到红块与夹爪共同抬升、相对位置稳定，并且编码器显示带载开度，就可以搬运。若当前前视给出冲突位置、腕视丢失或夹爪空闭，控制器继续等待或进入恢复分支。[携带证据](../src/embodied_project/strategies/metric_contact/sort_grasp.py) · [遮挡和空夹回归](../tests/test_metric_sort_grasp.py)

两个 actor 的输入都是 4 × 48，即最近四个控制步、每步 48 个特征。六轴 actor 只看同一只手、同一阶段的视觉估计、实测关节、名义目标和时钟，使用 128 维输入、256 维隐状态的 GRU，共 306,060 个参数。Stack 精放 actor 换用对齐与持物特征，GRU 的输入和隐状态均为 128 维，共 106,632 个参数。训练专家可用仿真真值生成动作并核验接触。部署只读取相机和关节编码器，现场的“已抓住”“已对齐”是观测判断，最终成绩由课程环境独立计算。

**11 月 27 日发布版本。** 当时发布的推荐权重分别为 Lift 的 SAC、Stack 的精放 BC、Sort 的物理 BC。三个任务也各自保存了 RL 候选。11 月 29 日定稿视觉与新阶段控制的实验单独保存在 `outputs/bc-20261129-0024`。[Lift 发布记录](../outputs/metric-three-20261127-a/lift/releases/a1/release.json) · [Stack 发布记录](../outputs/metric-three-20261127-a/stack/releases/fine-a1/release.json) · [Sort 发布记录](../outputs/metric-three-20261127-a/sort/releases/a1/release.json)

## 历史完整策略的本地整局评测

以下结果来自 11 月 27 日已发布的控制权重和当时配套的视觉模型，分子是达到任务成功判据的回合数。课程基础、组合扰动和独立强扰动分别统计。表中采用本机复测值，原始汇总另存平台结果与逐种子差异。

| 任务 | 发布的局部策略 | 课程基础 | 课程组合扰动 | 独立强扰动 |
| --- | --- | ---: | ---: | ---: |
| Lift | SAC | 23/24 | 22/24 | 39/48 |
| Stack | 精放 BC | 26/36 | 18/36 | 26/60 |
| Sort | 物理 BC | 16/24 | 14/24 | 29/48 |

课程自采、策略评测和已知故障回归各有独立的样本与分母。撰写报告时，视觉定位率引用上节的 180 个盲测布局，整局控制表现引用本表及对应发布版本。[本地整局结果和平台对照](../outputs/metric-three-20261127-a/local-eval-20261127/summary.json) · [BC 与 RL 训练曲线](../outputs/metric-three-20261127-a/curves/all-curves.pdf) · [课程评测口径与回放](evaluation.md)

## 冻结权重后的同场景回归

本地对 9 个历史布局各跑了一次基础条件和一次组合扰动。每局对齐初始关节、方块位姿、相机扰动和执行噪声。Lift 从 2/4 提高到 4/4，Stack 从 2/10 提高到 9/10，Sort 从 2/4 提高到 3/4。这 18 局用于复现已知问题。总体成功率和本轮控制逻辑下的 RL 增益仍待独立评测。[回归配置](../configs/evaluation/metric-stage-feedback-smoke.yaml) · [逐局配对结果](../outputs/metric-three-20261127-a/local-eval-20261127/stage-feedback-paired.json)

- **Stack 放后修正。** 在组合扰动布局 69400000，关闭放后修正时最终偏心为 8.03 毫米。开启后在第 303 步启动重新夹取，最终偏心 4.75 毫米，第 381 步通过课程评分。另一局 69400026 里方块实际有支撑，视觉观测对支撑的判断不够确定，控制器跳过重抓，最终偏心 8.01 毫米。
- **Sort 提起验抓。** 在基础布局 67100000，右臂第 87 步判空后重抓，第 133 步再次判空，随后跳过右臂转运。左臂重抓后把绿块送进目标区，整局因红块未入格而失败。右臂短重抓可以用两块的同帧定位检查原抓取方向是否会碰到邻块，并在有足够间隙时选择另一个可达方向。本局取图时右腕遮住了绿块，前视模型的位置误差为 48.9 毫米，控制器保留原方向。同种子的组合扰动局中，两块均成功入格。

早期视觉实验可追溯分任务定位头、首次直接监督和统一毫米损失三个阶段。各阶段测试布局不同，同帧的最终对照见上面的定稿结果。[历史分任务视觉](../outputs/front-vision-20261127-v2/report.md) · [共享网络首次盲测](../outputs/front-direct-20261127/report.md) · [米制损失与补采对照](../outputs/front-metric-20261127/report.md)

## 实现入口

- 前视直接监督训练使用 `python -m embodied_project.perception.train_front`。`--audit` 接收该任务的标签审计清单，`--initialize-from` 加载共享起点并微调整网，`--warm-start` 用于在相同数据划分上续训。历史 Sort 的可定位性训练有独立入口。[前视训练器](../src/embodied_project/perception/train_front.py) · [各任务数据路径与学习率](../outputs/front-taskwise-20261128/protocol.json) · [微调起点](../outputs/front-metric-20261127/expanded/continued/best.pt) · [Sort 定位头训练器](../src/embodied_project/strategies/metric_contact/front_visibility_fit.py)
- [米制视觉](../src/embodied_project/strategies/metric_contact/vision.py) · [实拍预训练与物理 BC](../src/embodied_project/strategies/metric_contact/imitation.py) · [物理示范筛选](../src/embodied_project/strategies/metric_contact/teacher.py)
- [宏阶段](../src/embodied_project/strategies/tabletop/policy.py) · [六轴局部策略](../src/embodied_project/strategies/metric_contact/policy.py) · [决策间回报](../src/embodied_project/strategies/neural_contact/sampler.py) · [六轴 SAC](../src/embodied_project/strategies/neural_contact/sac.py)
- [Stack 精放](../src/embodied_project/strategies/metric_stack/policy.py) · [四维 SAC](../src/embodied_project/strategies/metric_stack/sac.py) · [松爪后复核与再放](../src/embodied_project/strategies/metric_stack/post_place.py) · [Sort 分臂验抓](../src/embodied_project/strategies/metric_contact/sort_control.py)
