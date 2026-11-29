# 三任务训练与本机终评

三项任务共运行 300 局。每个任务抽取 50 个新布局，冻结策略后分别在正常课程相机和全强观测扰动下，从初始桌面独立运行到课程终局。表中六个入口是六份独立的工作台报告。

| 任务 | 最终选择 | 正常课程 | 强观测扰动 | 同布局由成功转失败 / 由失败转成功 |
| --- | --- | ---: | ---: | ---: |
| Lift | 原始行为克隆 | [49/50（98%）](http://127.0.0.1:8765/#results/e~course-release-73ff4fe627ee69d8-lift-normal) | [50/50（100%）](http://127.0.0.1:8765/#results/e~course-release-73ff4fe627ee69d8-lift-strong) | 0 / 1 |
| Stack | 原始行为克隆 | [40/50（80%）](http://127.0.0.1:8765/#results/e~course-release-73ff4fe627ee69d8-stack-normal) | [22/50（44%）](http://127.0.0.1:8765/#results/e~course-release-73ff4fe627ee69d8-stack-strong) | 21 / 3 |
| Sort | 强扰动加权 RL 的开发集高点 | [41/50（82%）](http://127.0.0.1:8765/#results/e~course-release-73ff4fe627ee69d8-sort-normal) | [42/50（84%）](http://127.0.0.1:8765/#results/e~course-release-73ff4fe627ee69d8-sort-strong) | 4 / 5 |

![六组盲测成功率与 95% Wilson 区间](figures/local-final.png)

## 从数据到动作

前视模型输出每个目标的桌面坐标与可定位概率，腕视模型估计方块相对于夹爪的三维偏差和可见度。仿真训练标签来自同一帧的实例掩码、真实姿态与标定投影，训练、模型选择和独立测量按完整布局切分。已有实拍轨迹用于学习动作时序。新版阶段控制下的仿真专家示范提供名义指令与专家指令之差，作为行为克隆的监督标签。Stack 的精放示范还要求最终叠放成功。[视觉与模仿数据](../../docs/metric-pipeline.md)

```mermaid
flowchart TD
    Images["前视 RGB、腕视 RGB、关节角"] --> Vision["视觉模型估计目标位置、可见度和相对夹爪偏差"]
    Vision --> Stage["程序选择手臂，依次接近、下降、闭爪、提举"]
    Stage --> Grasp["抓取 GRU 修正五个关节和夹爪的指令"]
    Grasp --> Verify{"验抓与携带确认"}
    Verify -->|失败且有重试机会| Stage
    Verify -->|Lift| Lift["持物抬高并保持"]
    Verify -->|Sort| Sort["红块送右区、绿块送左区，分别复核放置"]
    Verify -->|Stack| Place["到达基座上方，精放 GRU 修正 XYZ 并申请松爪"]
    Place --> Release["松爪、复核、撤手"]
    Demo["实拍时序先验、仿真专家示范"] --> BC["行为克隆"]
    BC --> RL["同一布局四次尝试，以整局 0/1 作奖励"]
    RL --> Screen["独立开发布局与 BC 配对，择优冻结"]
    BC --> Screen
    Screen -.-> Grasp
    Screen -.-> Place
```

抓取策略每次读入最近 4 帧、每帧 48 维的视觉、关节和阶段信息。六轴策略有 306,060 个参数。Stack 另用 106,632 参数的精放策略提供每步不超过 2 毫米的三维修正和松爪请求。控制程序负责阶段转换和动作边界，依据观测确认夹持和放置。部署只接收图像、关节与标定，仿真几何真值用于教师和评分。

![模仿学习和视觉对中的训练曲线](figures/supervised.png)

## 强化学习与选择依据

从各任务的 BC 出发，每批 6 个布局，每个布局独立执行 4 次。每局只用最终的课程成败作奖励，减去同布局另外三局的平均奖励，按实际执行的局部动作更新策略。同布局四次尝试里有成有败时才有比较信号。策略使用 Adam，每批至多更新一次，更新前核对采样动作概率，更新后测量新旧策略间的 KL 散度。训练曲线显示最近 4 批的采样成功率。开发集曲线的每个点都使用冻结策略，从桌面初始状态运行整局。Lift 的 576 个历史训练回合全部成功，实际产生 0 次更新，本轮按约定保留原始 BC。

![采样成功率、混合成败布局和真实更新次数](figures/training.png)

![梯度、KL 和物理过程指标](figures/training-detail.png)

全域对照在扰动相机以外还改变朝向、接触物理和执行噪声。另一组训练保留课程原生物理，仅在相机上加扰动，每批含 2 个正常、4 个强观测布局。Stack 分别测试精放、抓取前缀、纠正示范和独立视觉对中适配。Sort 比较共享策略更新和仅右臂更新。前期固定 36 个全域强扰动布局看参数变化，另用 16 个原生课程布局，在两种条件各跑一次筛选候选。

![固定布局的训练中途表现](figures/development.png)

![原生课程候选的配对成功数](figures/development-native.png)

正式选型再使用 48 个新布局，每个候选在同布局的两种观测下各跑 48 局。选择成功总数最高的部署配置，同分先看强观测成功数，再按预定顺序。选择完成后同时锁定三项的代码、权重、前视、腕视与控制参数，才在本机打开最终种子。

| 任务 | 入选配置 | 筛选正常 / 48 | 筛选强观测 / 48 | BC 正常 / 强观测 | 强观测相对 BC 新救回 / 新丢失 |
| --- | --- | ---: | ---: | ---: | ---: |
| Stack | 原始行为克隆 | 33 | 29 | 33 / 29 | 0 / 0 |
| Sort | 强扰动加权 RL 的开发集高点 | 43 | 47 | 44 / 41 | 6 / 0 |

较早的训练在另 48 个独立全域强扰动布局上验证。Stack 的原 BC、均衡采样 RL、增加强扰动占比的 RL 分别成功 22、22、22 局。Sort 分别成功 41、37、41 局。这些数字来自同时扰动相机、物体和执行器的实验。上面的正式选型以课程原生物理为准。

![冻结候选与原始 BC 的逐组比较](figures/selection.png)

## 视觉与动作的误差来源

本轮替换的是 Stack 红绿相对位置与松爪就绪度的视觉头。冻结新版视觉和抓取前缀后，让专家从原生课程桌面开始实际操作。训练与验证分别为 288 和 72 个布局。要求双指夹持、整局成功并且不经过脚本补救后，留下 160 个训练布局的 1524 个同刻示范动作，以及 46 个验证布局的 420 个动作。每条示范重新计算新视觉的 4 帧窗口，从新初始化训练精放网络。验证集选中第 41 轮，再用其作为终局 RL 的起点，完成 576 局、20 次实际更新。Lift 和 Sort 沿用各自此前定稿的视觉。 [专家示范统计](rgb-relearn/demonstrations/teacher_summary.json) · [模仿拟合](rgb-relearn/placement/fit.json) · [后续 RL](rgb-relearn/train/summary.json)

| Stack 固定 16 个开发布局 | 正常成功 / 16 | 强观测成功 / 16 |
| --- | ---: | ---: |
| 旧视觉、原 BC | 14 | 5 |
| 新视觉、原 BC | 14 | 4 |
| 新视觉、原 BC 接 RL 末期 | 12 | 6 |
| 新视觉、冷启动重训 BC | 10 | 6 |
| 冷启动 BC 接 RL 中期 | 10 | 5 |
| 冷启动 BC 接 RL 末期 | 9 | 6 |
| 新视觉、从原 BC 监督微调 | 9 | 6 |
| 监督微调接 RL 中期 | 9 | 5 |
| 监督微调接 RL 末期 | 9 | 4 |

另一条监督微调从已经绑定同一新视觉的原 BC 出发，使用完全相同的 1524 个训练动作。监督学习率为 0.0001，最多 28 轮，再在独立的训练种子域采样 288 个 RL 回合并实际更新 10 次。两种起点的中期和末期权重均在固定开发布局上实跑，入围的 RL 策略与原 BC 一起参加 48 布局选型。 [监督微调收据](rgb-warm/placement/fit.json) · [训练配置](rgb-warm/train/config.json)

![同一新传感器下的冷启动、监督微调和后续 RL](figures/matched-latest.png)

在 96 个训练布局保持同一抓取前缀，Stack 的原始 BC 成功 41 局，让几何真值教师从首个精放动作接管则成功 56 局。延迟到第 8、16 个精放动作接管分别成功 52、48 局。在抓取策略相同的条件下，改变精放接管时机就影响了整局成功数。真值教师只用于这项诊断。[逐布局教师对照](../stack-corrective-v1/teacher-train/summary.json)

扩大后的视觉集采自 384 个训练布局和 96 个独立验证布局，分别记录 32,451 和 7,852 次真实控制器曝光。包含接近、对中、张爪和撤手阶段。下表为同一独立视觉集的强观测位置误差，P90 先均衡布局权重再计算。

| 对中模型 | 精放 XY P90（毫米） | 张爪 XY P90（毫米） |
| --- | ---: | ---: |
| 原始对中头 | 15.23 | 7.25 |
| 扩大布局微调 | 9.68 | 5.68 |
| 高分辨率 RGB 对中头 | 6.63 | 3.79 |

松爪阶段也能独立造成偏移。历史训练中，教师从首步接管且完整观察到脱离的 18 个失败回合，有 15 个从张爪前 6 毫米以内漂到阈值外。按实测夹爪角松开再垂直退臂，将两个专门挑选的失败布局终局误差从 10.44 和 13.85 毫米降到 3.86 和 5.74 毫米。这项改动在独立原生开发条件下只取得正常 9/16、强观测 4/16，未入选终评。 [配对物理记录](release-diagnosis.json)

## 六组的任务进度与代表回放

Lift 要求红块最低点离桌至少 5 厘米并保持 5 步。Stack 要求红块受绿块支撑、中心偏差至多 6 毫米、中心高度差距目标小于 3 毫米，并在机械臂脱离后稳定 8 步。Sort 要求两个方块均进入指定格、受桌面支撑并在脱离机械臂后稳定 8 步。[课程要求](../../course/README.md) · [仿真判据](../../docs/simulation-architecture.md)

正常和强观测的方块、关节、质量、摩擦等重置指纹逐局相同，均无额外执行噪声。强观测每局独立抽取前视和适用腕摄的相机平移（每轴 ±6 毫米）、旋转（每轴 ±4°）、径向畸变（±0.06）、曝光（±0.35 EV）、RGB 增益（0.85–1.15）及模糊（σ 至多 0.65 像素）。

| 任务与条件 | 过程指标 | 成功回放 | 失败回放 |
| --- | --- | --- | --- |
| Lift · 正常 | 双指接触并持续抬高 5 步 49/50 | [种子 261900002](http://127.0.0.1:8765/#trajectory/sim~course-release-73ff4fe627ee69d8-lift-normal~lift--baseline--x0-y0-s261900002?report=e~course-release-73ff4fe627ee69d8-lift-normal) | [种子 261900062](http://127.0.0.1:8765/#trajectory/sim~course-release-73ff4fe627ee69d8-lift-normal~lift--baseline--x0-y0-s261900062?report=e~course-release-73ff4fe627ee69d8-lift-normal) |
| Lift · 强观测 | 双指接触并持续抬高 5 步 50/50 | [种子 261900002](http://127.0.0.1:8765/#trajectory/sim~course-release-73ff4fe627ee69d8-lift-strong~lift--strong_observation--x0-y0-s261900002?report=e~course-release-73ff4fe627ee69d8-lift-strong) | 无失败局 |
| Stack · 正常 | 有支撑 46/50，终局偏心中位数 3.3 毫米 | [种子 264300002](http://127.0.0.1:8765/#trajectory/sim~course-release-73ff4fe627ee69d8-stack-normal~stack--baseline--x0-y0-s264300002?report=e~course-release-73ff4fe627ee69d8-stack-normal) | [种子 264300014](http://127.0.0.1:8765/#trajectory/sim~course-release-73ff4fe627ee69d8-stack-normal~stack--baseline--x0-y0-s264300014?report=e~course-release-73ff4fe627ee69d8-stack-normal) |
| Stack · 强观测 | 有支撑 41/50，终局偏心中位数 5.8 毫米 | [种子 264300002](http://127.0.0.1:8765/#trajectory/sim~course-release-73ff4fe627ee69d8-stack-strong~stack--strong_observation--x0-y0-s264300002?report=e~course-release-73ff4fe627ee69d8-stack-strong) | [种子 264300005](http://127.0.0.1:8765/#trajectory/sim~course-release-73ff4fe627ee69d8-stack-strong~stack--strong_observation--x0-y0-s264300005?report=e~course-release-73ff4fe627ee69d8-stack-strong) |
| Sort · 正常 | 红块进格 42/50，绿块进格 49/50 | [种子 267600002](http://127.0.0.1:8765/#trajectory/sim~course-release-73ff4fe627ee69d8-sort-normal~sort--baseline--x0-y0-s267600002?report=e~course-release-73ff4fe627ee69d8-sort-normal) | [种子 267600005](http://127.0.0.1:8765/#trajectory/sim~course-release-73ff4fe627ee69d8-sort-normal~sort--baseline--x0-y0-s267600005?report=e~course-release-73ff4fe627ee69d8-sort-normal) |
| Sort · 强观测 | 红块进格 43/50，绿块进格 49/50 | [种子 267600002](http://127.0.0.1:8765/#trajectory/sim~course-release-73ff4fe627ee69d8-sort-strong~sort--strong_observation--x0-y0-s267600002?report=e~course-release-73ff4fe627ee69d8-sort-strong) | [种子 267600041](http://127.0.0.1:8765/#trajectory/sim~course-release-73ff4fe627ee69d8-sort-strong~sort--strong_observation--x0-y0-s267600041?report=e~course-release-73ff4fe627ee69d8-sort-strong) |

Stack 的强扰动条件共出现 28 个失败回合。控制器记录的终止原因中，14 局未能确认对齐，8 局执行完动作仍未通过叠放判据，6 局漏抓。[逐组过程指标与终止原因](final/process-statistics.json)

回放由每个仿真步记录的位姿和关节轨迹重建。已核对 300 个轨迹文件，并在工作台逐份打开报告和双相机回放。每组 50 局下，一局对应 2 个百分点，曲线的误差线为 95% Wilson 区间。

## 本机部署

六组终评在本机 `DESKTOP-OSM2DJ0` 的 win32 仿真进程实际执行。部署入口提供 `get_policy(task, calibration, device)`，每局先调用 `reset()`，随后调用 `get_action(observation)`。同时保存了所选权重和复测所需的相机、机械臂资产与代码。

[运行说明](../../docs/course-release.md) · [部署入口](final/release/course_policy.py) · [已选权重目录](final/release/runtime/actors) · [冻结清单](final/release/deployment.json) · [配对结果](final/summary.json) · [工作台回放核验](final/workbench-verified.json) · [训练统计](figures/training-statistics.json)
