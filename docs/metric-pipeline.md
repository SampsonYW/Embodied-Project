# Lift、Stack 和 Sort 的训练与控制

程序决定哪只手工作、何时靠近、抬起、转运和撤回。独立视觉模型估计方块在哪、相对夹爪偏了多少。局部策略（actor）在指定接触阶段修正程序给出的动作，每一步都能读到新的关节状态。双 Q 网络（critic）只在强化学习时估计动作的长期回报。

截至 2026 年 11 月 28 日，三个任务的前视定位模型已定稿，并完成独立仿真图像盲测。腕视和局部控制沿用已有发布记录。本页分别列出最终前视的逐帧定位结果，以及先前整套控制策略的逐局成功率。新前视参与整局控制后的成绩仍待测量。

![从真实示范和仿真训练到三项任务的在线控制](images/metric-training-and-control.png)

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
        BC --> SAC["扰动仿真中的 SAC<br/>更新 actor 与双 critic"]
        BC --> Choose["独立开发布局比较<br/>冻结选中的 actor"]
        SAC --> Choose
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

## 三个任务由谁控制

| 任务 | 程序与局部 actor 的交接 | 可选的视觉反馈 |
| --- | --- | --- |
| Lift | 右臂程序接近红块。六轴 actor 在下降、闭爪时修正五个手臂关节和夹爪，随后由程序接手上提与保持。 | 提起期间看方块是否跟随夹爪，确认漏抓且时间足够时重新定位、再抓。 |
| Stack | 右臂按示范路点接近、抓红块、搬到绿块上方并下放，六轴 actor 修正抓取和下放。随后专用 actor 看红绿水平偏差、垂直间隙与可见度，每步发出最多 2 毫米的位移，第四个输出投票决定松爪。程序负责限时退出和缓慢开爪。 | 可在初开爪时抑制已观察到的外漂。完全松爪后还可等待方块稳定，用连续多帧前视、腕视和实测开度复核。证据一致地表明红块仍受支撑但偏心、时间也足够时，才重新夹起、对中、放回、撤手并再观察一次。 |
| Sort | 右臂送红块，左臂送绿块。各臂程序负责接近、提起、搬运和退场。两臂共用该任务的六轴 actor，在本臂下降、闭爪、落位和释放时修正名义目标。 | 两臂分别验抓。提起时用本臂腕视、前视和实测夹爪判断方块是否随手移动。确认携带才转运。证据不足可短暂停留，漏抓且时间够则张爪、重新观察并短程再抓。耗尽机会后按剩余时间换臂或结束。 |

两个 actor 的输入都是 4 × 48，即最近四个控制步、每步 48 个特征。六轴 actor 只看同一只手、同一阶段的视觉估计、实测关节、名义目标和时钟，使用 128 维输入、256 维隐状态的 GRU，共 306,060 个参数。Stack 精放 actor 换用对齐与持物特征，GRU 的输入和隐状态均为 128 维，共 106,632 个参数。训练专家可用仿真真值生成动作并核验接触。部署只读取相机和关节编码器，现场的“已抓住”“已对齐”是观测判断，最终成绩由课程环境独立计算。

**当前发布和验证状态。** 已发布推荐权重分别为 Lift 的 SAC、Stack 的精放 BC、Sort 的物理 BC。三个任务也各自保存了 RL 候选。新加入的阶段反馈目前处于冻结既有权重的冒烟验证阶段。对应反馈配置下重新采集 BC、训练 SAC 和独立整局评测的结果需要另行报告。[Lift 发布记录](../outputs/metric-three-20261127-a/lift/releases/a1/release.json) · [Stack 发布记录](../outputs/metric-three-20261127-a/stack/releases/fine-a1/release.json) · [Sort 发布记录](../outputs/metric-three-20261127-a/sort/releases/a1/release.json)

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
