# SO-101 环境接口

`gym.make("SO101Lift-v0")` 创建右臂 Lift 环境。先导入 `embodied_project.sim`，再创建环境。以下代码使用当前初始姿态作为目标，推进一个控制步。

```python
import gymnasium as gym
import embodied_project.sim

with gym.make("SO101Lift-v0") as env:
    obs, info = env.reset(seed=0)
    target = obs["joint_position"].copy()
    obs, reward, terminated, truncated, info = env.step(target)
```

## 输入和观测

每次 `step` 接收形状为 `(2, 6)` 的绝对目标关节位置，单位为弧度。第 0 行为左臂，第 1 行为右臂。Lift、Stack 和 Tower 执行右臂目标，Sort 执行两臂目标，并按 URDF 关节限位裁剪。关节顺序为 `shoulder_pan`、`shoulder_lift`、`elbow_flex`、`wrist_flex`、`wrist_roll`、`gripper`。

| 观测字段 | 默认形状或类型 | 含义 |
| --- | --- | --- |
| `timestamp_s` | float64 标量 | 本回合仿真时间，重置后为 0 |
| `joint_position` | float32，(2, 6) | 当前实测关节位置，缺席的左臂行填零 |
| `arm_present_mask`、`arm_control_mask` | int8，(2,) | 分别表示已装载、可控制的机械臂，Lift、Stack 和 Tower 均为 [0, 1]，Sort 为 [1, 1] |
| `images` | 三路 uint8 RGB，默认各 (480, 640, 3) | 字段名为 `front`、`left_wrist`、`right_wrist`，无图像的通道填零 |
| `camera_mask` | int8，(3,) | 按上述相机顺序标记有效通道；开启原生渲染时单臂为 [1, 0, 1]，双臂为 [1, 1, 1]，关闭时为 [0, 0, 0] |
| `task_id`、`prompt` | 字符串 | 任务标识 `lift`、`stack`、`sort` 或 `tower` 和任务指令 |

## 回合结果

`reset` 返回的 `info` 包含 `seed` 和 `task_metrics`。`step` 返回的 `info` 包含 `elapsed_steps`、裁剪后实际执行的 `executed_target_joint_position` 和 `task_metrics`。

Lift 的 `task_metrics` 给出方块中心世界位置（`cube_position_world_m`）、最低角点离桌高度（`cube_bottom_height_m`）、高度阈值（`required_clearance_m`），以及当前达标状态（`lifted_now`）、连续达标步数（`success_streak`）和最终判定（`success`）。长度单位均为米。

Stack 和 Sort 额外报告两块的位置、速度是否稳定及机械臂接触状态。Stack 报告 `center_offset_m` 与 `stack_supported`，Sort 报告 `red_in_target` 与 `green_in_target`。

Tower 通过 `stage` 报告放底块、叠块、抓底块和举塔四个阶段，通过 `clearance_m` 报告塔底净高。

成功时 `reward=1.0`、`terminated=True`。其余步骤奖励为 0；达到回合上限仍未成功时 `truncated=True`。调用方在回合结束后使用 `reset` 开始下一次尝试。

场景坐标、相机设置和 Lift 判据见[仿真说明](simulation-architecture.md)。当前 EAI 读取器、策略观测和动作单位见[策略数据说明](policy-data.md)。

## 低开销状态采样

独立环境工厂 `sim.scenarios.make_environment(task, cameras=False)` 创建状态采样模式，提供关节、掩码、时间和任务文本，省去 RGB 字段及图像分配。普通 `gym.make(...)` 的标准观测仍包含上表的三路图像。采样训练或评测通过 Gym 的奖励、terminated 和 truncated 区分成功与超时。自采转移和原始示教的读法见[轨迹接口](policy-data.md)。
