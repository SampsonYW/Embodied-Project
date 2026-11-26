# Track 1 课程资料

| 要查的内容 | 原始资料 |
| --- | --- |
| Lift、Stack、Sort 基准、仿真要求、评测与评分 | [Project Announcement](project_announcement.pdf) §4.2、§4.4 |
| 桌面尺寸、指定起始格、相机标定与实机控制 | [Track 1 Real-World Details](track1_details/track1_realworld_details.pdf) 图 2、图 4–6、§3 |
| 官方 SAPIEN 前视示例、腕部装配示例 | [front_camera.py](track1_details/track1_reference_scripts/scripts/front_camera.py)、[robot.py](track1_details/track1_reference_scripts/scripts/robot.py) |
| 原始实拍、示例渲染 | [前视实拍](track1_details/track1_reference_scripts/examples/front_camera.png)、[仿真示例画面](track1_details/track1_reference_scripts/examples/camera_view.png) |
| 棋盘格照片、关节标定示例与其余脚本 | [官方参考包索引](track1_details/track1_reference_scripts/README.md) |

公告 §4.2 要求右臂从指定区域抓起边长 3 cm 的红方块，举至离桌至少 5 cm。环境要支持可复现的重置、步进和成功判定。报告评测结果时，须运行多个种子、报告成功率并给出代表性成功与失败案例。项目的种子 0 键盘演示用于体验和功能验证。

公告 §4.4 将环境复现、轨迹采集和可部署策略分别评分。轨迹采集有单独的成功率要求。实机说明 §6 允许基础仿真简化视觉外观；包内脚本提供一种实现示例。

课程包按发布目录保存。项目实际使用的相机设置、图像对齐误差和回合判据见[仿真架构](../docs/simulation-architecture.md)。
