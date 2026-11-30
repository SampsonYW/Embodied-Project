# SO-101 三任务最终方案

Lift、Stack 和 Sort 共用一条控制链。独立的视觉模型根据前视和腕视 RGB 估计方块与夹爪的相对位置。阶段控制器决定当前操作，小动作由循环网络生成。最终发布的 Lift 使用模仿学习权重，Stack 使用模仿学习得到的抓取和精放权重，Sort 使用从模仿策略继续训练的强化学习权重。

## 每一步如何控制

```mermaid
flowchart LR
    A["前视 RGB"] --> B["桌面方块 XY、可见性"]
    C["活动腕视 RGB + 关节角"] --> D["方块相对夹爪的 XYZ、可见性"]
    B --> E["阶段控制器与逆运动学"]
    E --> F["当前阶段、活动机械臂、名义关节目标"]
    B --> G["局部接触 GRU"]
    D --> G
    F --> G
    G --> H["名义目标 + 六关节残差"]
    F --> I["运输、撤离等名义轨迹"]
    D --> J["验抓和放置反馈"]
    J --> E
    H --> K["SO-101 关节位置指令"]
    I --> K
    B --> L["Stack 精放观测器和 GRU"]
    D --> L
    F --> L
    L --> K
```

**感知。** 前视输出桌面坐标与可见性，腕视结合本臂六个关节角，输出目标相对两指指垫中点的位置。Lift 的前视网络从共享模型微调。Stack 等权平均共享、任务微调和任务独立训练三个前视网络的坐标及可见性。Sort 使用带可见性校准的双颜色定位器。三个任务均使用与发布策略匹配的腕视权重。Stack 还有一个精放观测器，估计红绿块的水平偏差、高度间隙和可释放概率。

**接触控制。** 阶段控制器负责找块、接近、抬升、运输、撤离及双臂调度。接触策略在指定的小阶段读取四帧历史，每帧 48 维，包括视觉读数、关节状态、名义目标、阶段和机械臂身份。128 维融合层和 256 维 GRU 输出六个有界关节残差，网络有 306,060 个参数。局部阶段按两个控制步的间隔刷新相机特征；切换阶段或机械臂时重新建立局部历史。最终发给机械臂的是绝对关节位置目标。

| 任务 | 控制流与发布权重 |
| --- | --- |
| Lift | 右臂接近、闭爪和抬升。腕视在抬升早期核验抓取，确认抓空且剩余步数足够时重新定位并重试一次。部署 `models/policies/lift.pt`。 |
| Stack | `stack-grasp.pt` 控制右臂抓取和运送。进入精放后，106,632 参数的 GRU 输出三维平移和一个松爪信号，每步平移最多 2 mm。释放前连续确认对齐，释放后复核并在需要时重新居中。精放策略为 `models/policies/stack.pt`。 |
| Sort | 右臂处理红块，左臂处理绿块。各臂在运输前验抓；达到空间净空后，下一只手可以开始接近。两臂按任务阶段调用同一份 `models/policies/sort.pt`。 |

## 数据与学习

1. **独立视觉监督。** 仿真记录同一时刻的 RGB、关节读数、方块实例区域和物理位姿。前视坐标和腕部相对坐标按相机及夹爪坐标系生成。数据按物理布局分训练和验证；同一布局的多帧进入同一分区。仓库保存最终前视训练实际读取的 1,506 个带校验和的场景分片。腕视和 Stack 对齐场景可按固定种子重新生成。前视回归对清晰可见的方块计算位置损失，可见性单独监督。
2. **模仿学习。** EAI 有 250 条真实轨迹，Lift 50 条，Stack 和 Sort 各 100 条。真实 RGB、关节和动作先训练接触网络的表征，随后丢弃辅助输出头。仿真专家在实际控制阶段上执行，用有物理成功证据的示范监督关节残差。三个任务训练/验证各用 120/36、192/48、240/60 个布局。真实辅助训练 12 轮，接触拟合 24 轮。Stack 固定抓取前缀，再用独立的 192/48 个布局采集精放示范，拟合 40 轮。
3. **Sort 强化学习。** 从发布时保留的 Sort BC 起点训练 24 批。每批 6 个布局，每个布局独立尝试 4 次。正常、中等、强扰动布局配比为 1∶1∶4。每次以整局课程成功与否取 1 或 0，用同组其余三次的平均奖励作基线，按实际执行的局部决策更新策略。训练使用 Adam，学习率为 0.00005，KL 上限为 0.02。组内结果完全相同时优势为零。这一方法直接从整局结果学习，无需训练 critic。最终使用第 24 批权重。训练包含物理场景随机化及 0.003 rad 执行噪声。

## 终评结果与口径

| 任务 | 正常课程 | 全强观测扰动 | 每个条件的布局 |
| --- | ---: | ---: | ---: |
| Lift | 49/50（98%） | 50/50（100%） | 50 |
| Stack | 40/50（80%） | 22/50（44%） | 50 |
| Sort | 41/50（82%） | 42/50（84%） | 50 |

两种条件逐种子配对。方块初始位姿、关节、质量和摩擦一致，执行噪声均为零。强观测条件对各活动相机独立采样，平移上限 6 mm、旋转 4°、径向畸变系数 0.06、曝光 0.35 EV、RGB 增益偏移 0.15、模糊 σ 0.65。按整局课程判据计分，抓空、对齐失败和超时都计入分母。Stack 在强观测下少成功 18 局，是三项中最大的落差。这些数字来自本机仿真；实机部署需要独立标定和实机测量。

Lift 要求方块底部离桌至少 5 cm，连续保持 5 步。Stack 检查上下支撑、中心偏差和高度，Sort 检查两色方块分别进入目标格且与桌面接触。两项放置任务还检查放手后的稳定性，连续保持 8 步。正常课程报告可从[工作台课程页](http://127.0.0.1:8765/#course)进入，强观测报告在报告库。原始判据与任务说明见[课程公告](../course/project_announcement.pdf)。

### 课程仿真核对

按公告 §4.2 和实机细则图 4–6，Lift、Stack 从右格取块，Sort 从中格取块并把红块送到右格、绿块送到左格。仿真以米为单位，桌面为 Z = 0。三格的 X 范围均为 [0.144, 0.308]，右、中、左格的 Y 范围分别为 [−0.262, −0.096]、[−0.078, 0.078]、[0.096, 0.262]。每次 Gym 重置按种子在指定格内抽取边长 3 cm 的方块，留出方块半宽，双块任务还检查两块间距。正常终评逐局检查过初始坐标，每项覆盖 50 个不同布局。[任务细则](../course/track1_details/track1_realworld_details.pdf)

| 任务 | 控制步上限 | 正常终评逐局核对 |
| --- | ---: | --- |
| Lift | 200 | 49 个成功回合均记录到底面离桌至少 5 cm，且双指接触下连续举起至少 5 步。环境以高度及保持步数判分。 |
| Stack | 400 | 40 个成功回合均记录到红绿块与桌面的支撑关系、水平中心偏差 ≤ 6 mm、松手后稳定至少 8 步。 |
| Sort | 400 | 41 个成功回合均记录到两块的完整投影进入各自目标格、松手后稳定至少 8 步。环境同时检查两块接触桌面。 |

策略按任务调用，接口接收任务提示、前视与活动腕视 RGB 和关节状态，输出绝对关节位置目标。Lift、Stack 输出 6 维，Sort 输出 12 维。三个任务各 50 个种子见[发布清单](../models/release.json)。全部 150 次尝试都有轨迹，课程页分别链接成功与失败案例。控制流程提前结束而目标尚未达成的回合按失败计入分母。

公告 §4.4 将轨迹采集、仿真策略和实机评测分别评分。三个正常课程报告均超过仿真策略的 50% 档线，所保存的成功及失败轨迹可供核查采集结果。强观测报告用于鲁棒性分析。实机得分需要现场测试记录。[评分表](../course/project_announcement.pdf)

## 从发布权重复现结果

在仓库根目录按 README 安装环境。命令中的 `python` 使用该环境的解释器。发布清单为 `models/release.json`。每份原始报告保留自己的请求、种子、逐局结果和轨迹。清单中保留原始发布标识，使工作台已有的报告链接和内嵌于权重的旧文件名都能定位到当前唯一一份资产。

```shell
python -m embodied_project.deployment verify
python -m embodied_project.deployment evaluate --task stack --condition normal --seed 264300002
python -m embodied_project.deployment evaluate --task sort --condition strong --workers 2
python -m embodied_project.workbench --open
```

将 `--task` 换成 `lift`、`stack` 或 `sort`，将 `--condition` 换成 `normal` 或 `strong`，省略 `--seed` 即复测该组全部 50 个固定种子。每次复测生成一份新报告。原 300 条轨迹记录逐步关节和方块位姿，工作台可据此重渲染前视和腕视画面。课程设备入口接受课程观测字典和对应机械臂的关节标定文件。

```python
from embodied_project.deployment import get_policy

policy = get_policy("sort", calibration="my-sort-calibration.json", device="cpu")
policy.reset()
joint_targets = policy.get_action(observation)
```

## 从数据重训

三条命令分别覆盖视觉、模仿、Sort 强化学习。`--plan` 可用于视觉或模仿入口，查看将执行的子命令。视觉的 `--stage front`、`wrist`、`alignment` 可分别重建对应组件。全流程会创建新的视觉清单和 `imitation.yaml`，下一步直接使用新模型的路径和指纹。

```shell
python -m embodied_project.training.vision --output outputs/rebuild/vision --device cuda --front-device cpu
python -m embodied_project.training.imitation --config outputs/rebuild/vision/imitation.yaml --output outputs/rebuild/bc --device cuda --collector-device cuda
python -m embodied_project.training.reinforcement --bc outputs/rebuild/bc/sort/contact/bc.pt --output outputs/rebuild/sort-rl --device cuda --collector-device cuda
```

要单独复现策略训练，可用模仿入口的默认配置读取发布视觉。强化学习入口默认读取 `models/initial/sort-bc/bc.pt` 及其训练种子收据。`models/initial/` 还保存视觉预训练起点，以及采集腕视、对齐监督所用的冻结控制器。原发布训练使用 CUDA PyTorch 2.7，仓库锁定的本机终评使用 PyTorch 2.9.1 和 SAPIEN 3.0.1。重新优化时，设备和数值库可能影响所得参数；发布结果可直接用上述原权重复测。

## 工程边界

| 包 | 职责 |
| --- | --- |
| `perception` | 从图像和关节角得到位置、可见性和对齐观测 |
| `controllers`、`policy` | 阶段流程、逆运动学、验抓和重试；循环局部策略、权重加载与动作接口 |
| `training/vision`、`training/imitation`、`training/reinforcement` | 监督标注与视觉拟合、专家示范与行为克隆、整局奖励策略更新 |
| `sim`、`data` | SO-101 环境、原生任务判据、相机和扰动；真实轨迹读取、标定和动作对齐 |
| `deployment`、`evaluation` | 最终模型入口和指纹校验；固定种子调度、逐局执行及统计 |
| `experiments`、`replay`、`workbench` | 运行记录和复测管理、按位姿重渲染、课程页和报告库 |
| `extensions/keyboard` | 课程用轨迹采集和键盘演示；自定义 Tower 环境、演示轨迹与成功判据也保留在仓库中 |

运行 `python -m pytest -q` 可检查课程接口、阶段切换、标签和训练契约、权重绑定、报告与回放。Tower 的课程仿真演示可用 `python -m embodied_project.extensions.keyboard --task tower --check` 单独运行。
