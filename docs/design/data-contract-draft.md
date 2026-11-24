# Track 1 数据接口约定

> 状态：v0.1 Draft  
> 目的：定义仿真环境、专家控制器、数据集、策略、评测器和真实机适配器之间的数据边界。  
> 原则：内部接口保持统一；课程接口、不同仿真器和 LeRobot 数据通过 adapter 接入。  
> 本文只约定逻辑数据，不规定文件存储格式和具体代码实现。

当前 Lift 接口及最小调用示例见 [Lift 环境接口](../data-contract.md)。下文保留跨任务动作序列、数据集和实机适配的设计提案。

## 1. 设计原则

1. **单位统一**：长度使用米（m），角度使用弧度（rad），时间使用秒（s）。
2. **语义优先**：同名字段在仿真、离线数据和真实机上必须表达相同含义。
3. **固定维度**：内部统一使用双臂张量，并用 mask 标记当前任务实际控制的机械臂，避免单臂和双臂代码分叉。
4. **绝对关节目标**：策略动作统一表示目标关节位置，不在策略接口中混用速度、力矩或末端位姿。
5. **原始数据与训练变换分离**：数据集保存原始观测；缩放、裁剪、归一化和数据增强属于训练配置。
6. **显式缺失**：缺失相机、无效动作或未知字段必须由 mask 或 null 明确表达，不能用全零数据暗示缺失。
7. **可追溯**：每条 episode 必须能追溯到任务配置、随机种子、数据来源和接口版本。

## 2. 全局常量和命名

### 2.1 机械臂顺序

所有包含机械臂维度的数据统一使用以下顺序：

| 索引 | 名称 |
|---:|---|
| 0 | `left` |
| 1 | `right` |

禁止根据任务动态交换左右臂顺序。

### 2.2 单臂关节顺序

每条 SO-101 机械臂统一使用 6 维关节向量：

| 索引 | 关节名 | 含义 |
|---:|---|---|
| 0 | `shoulder_pan` | 肩部水平旋转 |
| 1 | `shoulder_lift` | 肩部抬升 |
| 2 | `elbow_flex` | 肘部弯曲 |
| 3 | `wrist_flex` | 腕部俯仰 |
| 4 | `wrist_roll` | 腕部旋转 |
| 5 | `gripper` | 夹爪开合关节 |

因此，内部关节张量的标准形状为 `[2, 6]`，展平时仅允许按
`[left(6), right(6)]` 排列。

> **TBD**：真实机驱动返回的关节顺序和正负方向需要在获得正式接口后逐项验证。真实机 adapter 负责映射到上述内部顺序。

### 2.3 相机名称

相机字段只允许使用：

- `front`
- `left_wrist`
- `right_wrist`

课程单臂接口中的 `wrist` 在进入内部接口时映射为 `right_wrist`。

### 2.4 任务标识

课程基准任务使用稳定 ID：

- `lift`
- `stack`
- `sort`

自定义任务使用 `custom/<short_name>`，例如 `custom/instruction_sort`。

任务 ID 用于程序分支和数据索引；自然语言 prompt 用于策略输入。两者不能混用。

## 3. 坐标系约定

### 3.1 世界坐标系 `world`

内部采用右手坐标系：

- 原点：两机械臂底座中心连线的中点，在桌面的垂直投影；
- `+x`：从机器人底座指向桌面远端；
- `+y`：从机器人视角指向左侧；
- `+z`：竖直向上；
- 桌面平面为 `z = 0`。

仿真器坐标系若不同，必须在环境 adapter 中转换，不得直接泄漏到任务逻辑和数据集。

> **TBD**：真实场景是否能稳定确定上述原点。若不能，真实数据只保证关节状态和图像接口，物体世界坐标仅用于标注与分析，不作为部署策略输入。

### 3.2 位姿

位姿统一写作：

```text
position: [x, y, z]                  # float32, m
orientation_xyzw: [qx, qy, qz, qw]  # float32, unit quaternion
frame: "world"                      # 坐标系名称
```

四元数顺序固定为 `xyzw`。文档、数据和工具中不得混用 `wxyz`。

### 3.3 图像坐标

- 图像数组顺序：`[height, width, channel]`；
- 通道顺序：RGB；
- 原点：左上角；
- `u` 向右，`v` 向下；
- 原始类型：`uint8`，范围 `[0, 255]`；
- 原始分辨率：`480 × 640`（高 × 宽）。

训练时使用的 resize、crop 和归一化参数必须记录在训练配置中，不能改变原始数据的接口含义。

## 4. 策略观测接口

策略在时刻 `t` 接收一个 observation：

```text
observation
├── timestamp_s: float64
├── images
│   ├── front: uint8[480, 640, 3] | null
│   ├── left_wrist: uint8[480, 640, 3] | null
│   └── right_wrist: uint8[480, 640, 3] | null
├── camera_mask: bool[3]
├── joint_position: float32[2, 6]
├── arm_present_mask: bool[2]
├── arm_control_mask: bool[2]
├── task_id: string
└── prompt: string
```

字段语义：

- `timestamp_s`：当前观测采集时间。一个 episode 内严格递增；时间零点可为 episode 开始时刻。
- `images`：未经训练预处理的当前 RGB 帧。
- `camera_mask`：按 `[front, left_wrist, right_wrist]` 排列，表示相机是否真实可用。
- `joint_position`：当前实测关节位置，不是上一时刻命令值。
- `arm_present_mask`：机械臂在系统中是否存在并有有效状态。
- `arm_control_mask`：当前策略允许控制哪些机械臂。
- `task_id`：稳定的机器可读任务 ID。
- `prompt`：给策略的自然语言任务指令，同一实验中必须保持模板一致。

基准任务 mask：

| 任务 | `arm_control_mask` | 必需相机 |
|---|---|---|
| Lift | `[false, true]` | `front`, `right_wrist` |
| Stack | `[false, true]` | `front`, `right_wrist` |
| Sort | `[true, true]` | `front`, `left_wrist`, `right_wrist` |

如果课程最终接口缺少某个图像或关节状态，adapter 必须设置对应 mask；不得伪造全零观测并标记为有效。

## 5. 策略动作接口

策略输出一个 action chunk：

```text
action_chunk
├── target_joint_position: float32[H, 2, 6]
├── arm_control_mask: bool[2]
├── control_dt_s: float32
└── valid_steps: int32
```

### 5.1 动作语义

- `target_joint_position[h, arm, joint]` 表示第 `h` 个未来控制步的**绝对目标关节位置**；
- 单位统一为 rad，包括夹爪关节；
- 不表示关节增量、速度、力矩或归一化控制量；
- `H` 是模型最大 action horizon；
- `valid_steps` 表示本次输出中有效的前缀长度，满足 `1 <= valid_steps <= H`；
- `control_dt_s` 是相邻控制目标之间的期望时间间隔。

### 5.2 非控制机械臂

对 `arm_control_mask = false` 的机械臂：

- 策略输出中的目标值逻辑上无效；
- 部署 adapter 不得把这些值发送给真实机；
- 环境负责维持其安全姿态或沿用既定控制策略。

数据文件中无效目标应使用 null/NaN 或由 mask 排除，具体物理存储方式后续再定。

### 5.3 安全处理边界

策略输出的是“请求目标”，执行前由仿真或真实机 adapter 负责：

- 检查有限值；
- 裁剪到关节限制；
- 限制单步变化量；
- 检查控制频率；
- 必要时触发停止。

安全裁剪后的实际发送值必须能够被记录，不能只记录策略原始输出。

> **TBD**：正式控制频率、每关节限制和最大单步变化量，需要根据真实机接口确认。

## 6. 时间对齐约定

一个控制步使用以下顺序：

```text
采集 observation[t]
→ policy(observation[t])
→ 选择 action[t]
→ 安全处理得到 executed_action[t]
→ 环境/机器人执行
→ 采集 observation[t+1]
```

因此：

- `action[t]` 由 `observation[t]` 产生；
- `executed_action[t]` 是实际发送给控制器的目标；
- `observation[t+1]` 才包含执行后的状态；
- 图像和关节状态应尽量取自同一观测时刻；
- 若传感器不同步，必须保留各自时间戳，不能假定完全同步。

## 7. Episode 逻辑数据格式

本文只定义 episode 的逻辑内容，不规定使用视频、Parquet、NPZ 或其他物理格式。

### 7.1 Episode 级元数据

```text
episode_metadata
├── schema_version: "0.1"
├── episode_id: string
├── task_id: string
├── prompt: string
├── source: "simulation" | "real"
├── split: "train" | "val" | "test"
├── seed: int64 | null
├── simulator: string | null
├── robot_setup_id: string
├── task_config_id: string
├── task_config_version: string
├── policy_id: string | null
├── expert_id: string | null
├── success: bool
├── termination_reason: string
├── num_steps: int32
├── start_time_utc: string | null
└── notes: string | null
```

约定：

- 仿真 episode 必须有 `seed`；真实 episode 可为 null；
- `episode_id` 在整个项目内唯一；
- `task_config_id + task_config_version` 能唯一还原该 episode 的任务定义；
- `success` 必须由任务成功判据产生，不能由人工观看后随意填写；
- 人工修正标签时必须在 `notes` 中记录原因。

### 7.2 Step 级数据

长度为 `T` 的 episode 至少包含：

```text
step
├── step_index: int32[T]
├── timestamp_s: float64[T]
├── images
│   ├── front: uint8[T, 480, 640, 3] | unavailable
│   ├── left_wrist: uint8[T, 480, 640, 3] | unavailable
│   └── right_wrist: uint8[T, 480, 640, 3] | unavailable
├── joint_position: float32[T, 2, 6]
├── policy_target_joint_position: float32[T, 2, 6]
├── executed_target_joint_position: float32[T, 2, 6]
├── arm_control_mask: bool[T, 2]
├── reward: float32[T] | null
├── terminated: bool[T]
├── truncated: bool[T]
└── success: bool[T]
```

其中：

- `policy_target_joint_position` 保存策略或专家原始请求；
- `executed_target_joint_position` 保存安全处理后真正执行的目标；
- 专家轨迹也必须遵守相同字段，专家被视为一种 policy source；
- `reward` 仅供 RL 或分析使用，不是模仿学习必需字段；
- 最终一步必须明确 `terminated` 或 `truncated`，不能无原因结束。

### 7.3 终止原因

`termination_reason` 使用以下基础枚举：

- `success`
- `time_limit`
- `safety_stop`
- `invalid_action`
- `environment_error`
- `operator_stop`
- `unknown`

自定义任务如需扩展，使用 `custom/<reason>`。

## 8. 任务配置接口

每个任务配置至少定义：

```text
task_config
├── task_id
├── version
├── robot_initial_joint_position: float32[2, 6]
├── arm_control_mask: bool[2]
├── required_cameras: list[string]
├── object_definitions
├── object_initial_regions
├── target_regions
├── reset_distribution
├── success_predicate
├── success_hold_steps
├── max_episode_steps
├── control_dt_s
└── evaluation_seeds
```

要求：

- 区域和物体尺寸使用米；
- 所有空间量必须标注坐标系；
- 随机分布必须能由 seed 重现；
- 成功判据必须可执行、无歧义；
- 为避免瞬间接触被误判成功，Stack 和 Sort 应设置稳定保持步数；
- 修改成功判据、reset 分布或 episode 长度必须提升任务配置版本。

## 9. 评测输入与输出

一次评测运行的输入：

```text
evaluation_request
├── evaluation_id
├── task_config_id
├── task_config_version
├── policy_id
├── checkpoint_id
├── seeds: list[int]
├── episodes_per_seed: int
└── record_video: bool
```

每个 episode 输出：

```text
episode_result
├── episode_id
├── seed
├── success
├── num_steps
├── termination_reason
├── failure_type: string | null
├── wall_time_s
└── video_ref: string | null
```

汇总输出：

```text
evaluation_summary
├── num_episodes
├── num_successes
├── success_rate
├── mean_steps_on_success
├── termination_reason_counts
├── failure_type_counts
└── episode_results
```

成功率统一定义为：

```text
success_rate = num_successes / num_episodes
```

不得排除超时、安全停止或环境正常运行时的失败 episode。只有明确的基础设施错误可以标记为无效重跑，并必须保留原记录。

## 10. 失败类型

为便于报告和调试，失败类型初步统一为：

- `perception_target_not_found`
- `pregrasp_misalignment`
- `grasp_failed`
- `object_slipped`
- `collision`
- `placement_error`
- `stack_unstable`
- `wrong_target_region`
- `dual_arm_interference`
- `timeout`
- `invalid_action`
- `other`

失败类型可以由规则自动产生，也可以由人工复核；人工复核结果必须保留标注者和备注。

## 11. 与课程参考接口的映射

### 11.1 单臂任务

课程参考接口：

```text
images.front
images.wrist
state.left_arm[6]
state.right_arm[6]
action[H, 6]
```

内部映射：

- `images.wrist` → `images.right_wrist`；
- 左右 state → `joint_position[2, 6]`；
- `arm_control_mask = [false, true]`；
- 内部动作只取 `right` 机械臂，映射为课程的 `[H, 6]`。

### 11.2 双臂任务

课程参考动作是 `[H, 12]`，按 `[left, right]` 映射。

> **TBD / 高优先级确认**：课程示例中的双臂 observation state 只显示 6 维 `arm`，与 12 维双臂动作不一致。正式实现前必须向助教确认真实评测时的双臂 proprioception 字段。

## 12. 版本管理规则

- 本文档版本记录在 episode 的 `schema_version` 中；
- 新增可选字段：提升次版本，例如 `0.1 → 0.2`；
- 修改已有字段语义、单位、顺序或形状：提升主版本，例如 `0.x → 1.0`；
- adapter 可以兼容旧版本，但不得静默猜测字段含义；
- 训练记录必须保存所使用的数据契约版本。

## 13. 本轮需要团队确认的决策

以下问题供团队核对训练、记录和部署端采用的接口。Lift 仿真当前使用的默认值见上文。

1. 是否接受内部始终使用 `[2, 6]` 的双臂表示，并用 mask 处理单臂任务；
2. 世界坐标系原点和 `+x/+y` 方向是否与计划采用的仿真器方便对齐；
3. 夹爪是否保留原始关节弧度，而不是归一化到 `[0, 1]`；
4. 策略接口是否只允许绝对目标关节位置；
5. 原始数据是否统一保存 480×640 RGB，训练阶段再 resize；
6. action chunk 的 `H` 和 `control_dt_s` 是否作为模型/实验配置，而不是写死在数据契约中；
7. 单臂任务是否仍记录左右两臂的 proprioception；
8. prompt 使用固定英文模板、固定中文模板，还是同时保留规范 prompt 与原始 prompt；
9. 正式 LeRobot 数据的字段和控制频率；
10. 双臂真实机 observation 的最终结构。

其中 1–7 是内部设计决策；9–10 需要通过数据检查或向助教确认。
