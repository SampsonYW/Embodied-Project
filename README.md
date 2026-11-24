# SO-101 Lift 桌面仿真

`SO101Lift-v0` 是一个可独立运行的 Gymnasium 环境。课程任务是让右臂从指定格内抓起边长 3 cm 的红方块，举到离桌面至少 5 cm。项目按方块最低点计算高度，连续 5 个控制步达标后结束回合。[课程原文与资料索引](course/README.md)

## 在 Windows 上体验 Lift

在项目根目录打开 PowerShell。已有 `.venv` 时可直接启动；首次建立环境可使用 `uv sync --locked --extra dev`。

```powershell
.\.venv\Scripts\python.exe examples\keyboard_lift.py --native
```

按 **D** 观看固定种子 0 的抓取，按 **V** 在前视和右腕 RGB 相机之间切换。按 **O** 可同时从侧面观察夹爪和方块。观察窗用 CPU 绘制当前碰撞几何，只读取位姿，可以在仿真暂停时自由转动。省略 `--native` 时，主窗口显示碰撞模型的斜视或俯视，独立观察窗同样可用。

| 按键 | 操作 |
| --- | --- |
| R | 回到种子 0 的初始布局，开始手动操作 |
| O | 打开或关闭独立观察窗。左键拖动可环绕机械臂，滚轮可缩放；主窗口仍可用 V 切换视角 |
| 1 / 2 / 3 | 选择底座旋转、肩部俯仰、肘部屈伸 |
| 4 / 5 / 6 | 选择腕部俯仰、腕部旋转、夹爪开合 |
| ↑ / ↓ | 当前关节目标增减 3°。选中夹爪时分别为张开、闭合；演示中也可用方向键接管 |
| Esc | 退出窗口 |

手动调整后，仿真推进几步再暂停，方便观察。**键盘交互没有步数上限**，标准 Gym 回合默认最多 200 个控制步。

## 独立运行与验证

```powershell
# 只检查环境重置和步进
.\.venv\Scripts\python.exe examples\smoke_lift.py

# 检查原生相机，保存前视和腕部的初始帧到 outputs/smoke_lift/
.\.venv\Scripts\python.exe examples\smoke_lift.py --render

# 无窗口复现固定抓取；成功时打印净高、步数和奖励
.\.venv\Scripts\python.exe examples\keyboard_lift.py --check

.\.venv\Scripts\python.exe -m pytest -q
```

在自己的 Python 脚本中，先导入 `embodied_project.sim`，再调用 `gym.make("SO101Lift-v0")`。Windows 上这个导入顺序也确保项目能在 SAPIEN 加载前设置默认的 Vulkan 光栅化选项。

## 仓库导航

| 内容 | 维护位置 |
| --- | --- |
| 公共仿真组件 | [sim](src/embodied_project/sim/) 管理机器人、桌面、相机、观测和控制周期；公共参数在 [settings.py](src/embodied_project/sim/settings.py) |
| Lift 任务 | [config.py](src/embodied_project/sim/envs/lift/config.py) 定义重置和阈值，[env.py](src/embodied_project/sim/envs/lift/env.py) 创建方块并判定成功 |
| 可选键盘扩展 | [keyboard](src/embodied_project/extensions/keyboard/) 与 [keyboard_lift.py](examples/keyboard_lift.py) 可一起移除，独立环境通过 [smoke_lift.py](examples/smoke_lift.py) 运行 |
| 运行资产 | [assets/robots/so101](assets/robots/so101/) 保存视觉与碰撞 URDF、SRDF、STL 网格 |
| 课程原件 | [course](course/README.md) 保存公告和完整参考包，包括原始 CAD、标定数据及样图 |
| 技术说明 | [仿真与相机核验](docs/simulation-architecture.md) 记录场景尺寸、相机参数和实拍误差；[Lift 环境接口](docs/data-contract.md) 给出可直接运行的调用示例和字段定义 |
| 验证与输出 | [tests](tests/) 覆盖环境和相机；[evaluation](src/embodied_project/evaluation/) 提供带种子的回合评测。`outputs/` 存放本机运行结果 |

`.venv/`、`.uv-cache/`、`.tmp/` 和测试缓存由本地工具使用，Git 忽略这些目录。
