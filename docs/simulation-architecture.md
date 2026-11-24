# 仿真架构

## 当前范围

当前可运行的任务为右臂 Lift。环境使用 Gymnasium 和 SAPIEN，键盘扩展可单独运行或移除。[课程要求与参考资料](../course/README.md)

## 模块边界

- 公共组件位于 [sim](../src/embodied_project/sim/)。`settings.py` 定义控制频率和机器人参数，`robot/` 加载 URDF 和关节驱动，`scene/` 与 `cameras.py` 构建桌面和相机。`envs/base.py` 负责机械臂装载、标准观测、动作执行与仿真步进。
- [Lift](../src/embodied_project/sim/envs/lift/) 使用公共组件。`config.py` 定义重置分布和任务阈值，`env.py` 建立红方块并实现任务逻辑。导入 `embodied_project.sim` 后即可调用 `gym.make("SO101Lift-v0")`。
- [键盘扩展](../src/embodied_project/extensions/keyboard/) 通过 `reset` 和 `step` 操作环境。`window.py` 处理按键和显示，`demo.py` 提供固定种子动作序列，`collision_view.py` 将物理模型投影到 CPU 视图。原生相机模式直接显示环境观测里的 RGB 图像。
- `examples/smoke_lift.py` 可独立检查环境。`examples/keyboard_lift.py` 启动交互窗口或无窗口演示。`evaluation/` 保留已有的通用回合评测工具。

## 控制和时间

- 物理频率：240 Hz。
- 策略控制频率：20 Hz。
- 一个 `env.step` 执行 12 个物理子步。
- `env.step` 接收一个 `[2, 6]` 的绝对目标关节位置。
- Lift 只执行右臂行，左臂行由 `arm_control_mask` 标记为无效。

这些参数均为第一版仿真配置；真实机器人控制频率确认后可在配置层修改。

## 渲染模式

`SimulationConfig(enable_rendering=False)` 使用 collision-only URDF 和纯 PhysX，适合
CI、物理测试和没有可用 Vulkan 驱动的机器。图像返回零数组，同时 `camera_mask` 为
false，不会把缺失图像伪装成有效观测。

`SimulationConfig(enable_rendering=True)` 使用原始视觉 URDF、前视相机和腕部相机。
该模式要求系统具有可工作的 Vulkan 驱动。物理与任务代码在两种模式下完全相同。

## 相机与实机对齐情况

| 相机 | 已核验 | 核验范围 |
| --- | --- | --- |
| 前视 | 课程标定内参、图纸光心位置，并用实拍桌面标线拟合朝向 | 一张实拍中的四个拟合点和一个额外检查点 |
| 右腕 | 课程 URDF、安装连杆、局部位姿和垂直视场角 | 官方模型与脚本参数；课程包缺少同关节姿态的腕部实拍 |

### 前视

前视 RGB 使用实机说明 §3.3.2 的针孔内参。在 640 × 480 下，`(fx, fy, cx, cy) = (570.2174, 570.1797, 327.4598, 260.8364)` 像素。改变输出分辨率时按宽高分别缩放。光心按图 2 放置，在项目世界坐标中为 `(0.236, -0.016, 0.407) m`。课程的 [front_camera.py](../course/track1_details/track1_reference_scripts/scripts/front_camera.py) 另演示了正俯视、水平 117.12°、垂直 73.63° 的宽视场渲染；这两个角度适用于该示例及其后续畸变处理。

项目的默认朝向来自[课程实拍](../course/track1_details/track1_reference_scripts/examples/front_camera.png)。在原图中人工读取中央格四个胶带中心线交点，以课程畸变系数反算观测射线，固定光心，对四组世界方向与相机方向做最小二乘旋转拟合。拟合后光轴距竖直向下约 3.7°，机器人底座侧在画面上方。将同一批标线点投回原始实拍，四点误差约 7–10 px；另一个未参与拟合的外侧胶带角点约 4 px。它们是这张照片的局部对齐结果。点的位置和投影计算见[回归测试](../tests/test_cameras.py)。

默认前视先渲染宽视场，再按课程内参和五个畸变系数重采样，输出与原始实拍对应的 RGB。环境观测、`render()` 的 RGB 输出和键盘前视共用这一路图。显式设置 `front_camera_fov_y_deg` 时可使用自定义针孔视角。课程径向多项式在外围会失去单调性，项目对归一化像面半径超过 0.52 的区域按边界斜率外推。四角是近似值，尚无逐像素实机核验。

![左图为课程原始实拍，右图为 Lift 种子 0 的默认前视 RGB](images/front-camera-comparison.png)

两图可对照中央格的胶带走向和交点。左图方块放在中央格，右图按 Lift 规则生成在右臂起始格，方块位置与机械臂姿态各自对应原场景。

### 右腕

右腕与 [robot.py](../course/track1_details/track1_reference_scripts/scripts/robot.py) 使用相同的 SO-101 视觉 URDF，在 `camera_link` 上以单位变换挂载相机。默认分辨率 640 × 480、垂直视场角 50°，两路相机的近远裁剪面均为 0.01 和 100 m。课程包没有附带同一关节姿态的腕部实拍，腕部验证覆盖模型、安装变换和成像参数。

## Lift 成功判据

场景依据《Track 1 Real-World Details》图 2 和图 4。桌面为 120 × 60 cm，
右臂前方起始格内净宽 16.6 cm、深 16.4 cm，边界胶带宽 1.8 cm。
仿真把底座中心距桌近边估为 2.4 cm，以两底座中点为坐标原点。
起始格的世界坐标为 x ∈ [0.144, 0.308] m、y ∈ [−0.262, −0.096] m。
默认 reset 将中心采样范围向内收半个方块边长，再沿两轴独立均匀采样，
使整个方块落在格内。固定种子可复现，键盘演示使用 0。默认回合上限为 200 个控制步，键盘交互窗口使用无步数上限的回合。

红方块边长为 3 cm。当前采用较严格且无歧义的定义：

```text
cube_bottom_z - tabletop_z >= 0.05 m
```

方块最低点按实际姿态计算，倾斜时取最低角点。**5 cm 是课程阈值；连续保持 5 个控制步是项目的稳定性约定。** 达标时环境返回 `terminated=True`、奖励 1；标准回合用完步数仍未成功时返回 `truncated=True`。

## 后续扩展

- Stack 复用全部公共层，只新增绿色方块、放置逻辑和稳定堆叠判据。
- Sort 在公共层加载左右两个 `SO101Robot`，动作和观测接口无需改变。
- IK/MPLib 专家调用环境的 privileged state，但输出仍是标准目标关节位置。
- 真实机通过 observation/action adapter 复用策略和评测层。
