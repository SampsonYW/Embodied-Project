# SO-101 机器人实验工作台

在同一台机器上运行四个 Gymnasium 环境、采集轨迹、启动训练或评测、复盘单个回合。Lift、Stack、Sort 对应课程基准，Tower 是自定义任务。浏览器通过本机 HTTP API 获取数据，独立 Python 进程执行实验。三个课程任务都配有可直接评测的视觉策略和权重。[课程资料](course/README.md) · [策略实验与留出集成绩](docs/policy-experiments.md)

## 启动工作台

在仓库根目录执行。Windows 可用 PowerShell，Linux 也可以使用相同的 uv 命令。

```sh
uv sync --locked --extra sim --extra workbench --extra dev
uv run --no-sync so101-workbench
```

工作台默认地址为 `http://127.0.0.1:8765/`，可用 `--port` 指定其他端口。课程终评、仿真回放与冻结权重随仓库检出。实机示教视频使用 Git LFS，克隆后运行 `git lfs pull` 下载。要实际运行神经策略，安装依赖时再加 `--extra neural`。

| 工作区 | 操作 |
| --- | --- |
| 轨迹库 | 搜索实机或仿真回合，在同步时间轴上切换多视角、关节曲线和空间轨迹，逐帧查看、收藏或写备注 |
| 实验台 | 在「新建实验」配置训练、评测或采集，在「运行监控」看进度、指标、日志及产物 |
| 评测复盘 | 先看任务成功率，再按用例和区域定位失败。可配对两次运行，打开成败回合、导出 CSV 或复测所选回合 |
| [课程实验](http://127.0.0.1:8765/#course) | 查看三个课程任务各 50 局的正常仿真成绩、前视与腕部相机、成功及失败回放 |

定稿策略、训练曲线和两种观测条件的配对结果见[实验报告](outputs/end-to-end-20261129/report.md)。[冻结部署入口](outputs/end-to-end-20261129/final/release/course_policy.py) · [部署与复测](docs/course-release.md)

实机示教画面从本机课程数据目录读取。[实机演示](datasets/eai/README.md)

### 临时部署到公网

完成上面的依赖安装后，在仓库根目录运行以下 PowerShell 命令。把示例地址 `203.0.113.10` 换成部署机器上可从公网访问的网卡 IPv4 地址。脚本会复用已运行的本机工作台，也可以独立启动。[部署脚本](deploy_workbench.py)

```powershell
.\.venv\Scripts\python.exe .\deploy_workbench.py 203.0.113.10
```

Windows 和 Linux 也可以运行 `uv run --no-sync python deploy_workbench.py 203.0.113.10`。默认端口为 `8765`，可用 `--port` 修改。

- **工作台首页**形如 `http://203.0.113.10:8765/`，可以直接查看轨迹、运行记录和评测复盘。
- **免密码管理链接**由终端在每次启动时生成。将包含 `#` 后内容的完整链接发给需要启动训练、发起评测或删除评测的人。

在部署终端按 `Ctrl+C` 即可停止公网分享。

## 从哪读起

三个任务的整体训练文档汇总了定稿前视模型、宏阶段与局部策略的分工、示教与 SAC 的训练方法，并分别列出视觉盲测和历史整局成绩。模型权重、训练曲线和逐项数据均可从文档打开。[Lift、Stack 和 Sort 的训练与控制](docs/metric-pipeline.md)

Lift、Stack、Sort 的模块化训练入口可以一次完成共享方块视觉训练、按任务示教预训练、并行仿真 SAC 和 RGB 闭环复测。默认配方是短程 smoke。[运行与模块接口](docs/structured-training.md)

神经抓放策略复用独立的视觉模型和已有的接近、抬升、搬运程序。306,060 参数的 GRU 在抓取和放置时根据前视及腕视反馈调整局部关节目标。示教策略先独立完成任务，再从该权重进行仿真 SAC。[分阶段训练](docs/structured-training.md#神经抓放策略)

多视角神经策略已接入举起、堆叠和双臂分拣。前视与腕部图像共同驱动关节动作，可以单独执行前向检查、示教预训练或仿真 SAC。[模型、训练命令和权重用法](docs/multiview-training.md)

训练从训练器入口开始，产生模型文件和指标。评测加载所选策略并调用它的单步动作接口。有权重的策略可以直接指定模型文件，固定程序也可以直接参加同一场评测。复盘从一次运行的目录读取结果和轨迹。插件的名称、指标和单位随运行保存。[训练与推理接口](docs/policy-data.md#模块之间传什么) · [评测执行](src/embodied_project/evaluation/runner.py) · [报告读取](src/embodied_project/experiments/runs.py)

要追踪仓库自带的几何基线，举块示例从相机观测一直讲到关节动作。[桌面策略例子](docs/policy-data.md#从一张照片到一次抓取)

## 工程边界

| 模块 | 对外职责 |
| --- | --- |
| [sim](src/embodied_project/sim/) | SAPIEN 机器人、场景、传感器、Gym 环境、种子重置和成功判据 |
| [extensions](src/embodied_project/extensions/) | 键盘遥操作、人工示教录制和实机演示视频导出 |
| [data](src/embodied_project/data/) 与 [replay](src/embodied_project/replay/) | 原始记录单位下的回合状态和动作，以及可按时间访问的相机与场景录像 |
| [policy](src/embodied_project/policy/) | 单步策略工厂和课程实机调用适配。参考实现使用[控制器](src/embodied_project/controllers/)与[视觉定位](src/embodied_project/perception/) |
| [perception](src/embodied_project/perception/) 与 [strategies/tabletop](src/embodied_project/strategies/tabletop/) | 前者定义可替换的位姿估计器并提供轮廓拟合实现，后者按配置组合估计器、控制器与部署工厂 |
| [training](src/embodied_project/training/) | 注册本地训练器，提供数据路径或采样环境、随机种子、指标报告、协作停止和产物目录 |
| [evaluation](src/embodied_project/evaluation/) 与 [experiments](src/embodied_project/experiments/) | 配对扰动、回合调度、成绩、可复现的配置快照及本机作业生命周期 |
| [workbench](src/embodied_project/workbench/) | HTTP API 提供轨迹、目录和作业服务。[浏览器前端](src/embodied_project/workbench/web/) 独立使用这些 API |

键盘、无界面采集和策略评测共用固定轨迹。纯数据读取与离线回放可在仅安装相应依赖的进程运行。策略与训练器从 [plugins.yaml](configs/plugins.yaml) 注册。内置的残差强化学习和冻结视觉编码器实验可在本地运行，安装 `policy` 依赖即可运行独立桌面策略推理。[轨迹与策略接口](docs/policy-data.md) · [评测、采集和复盘](docs/evaluation.md)

## 运行策略实验

从「实验台 → 新建实验」选择训练配方，或在仓库根目录执行以下命令。仓库内的入选权重可直接用于三策略配对评测。

```sh
uv run --no-sync python -m embodied_project.experiments training --config configs/training/stack-residual.yaml --wait
uv run --no-sync python examples/compare_tabletop.py --workers 2
```

评测会启动三个独立的本地作业，各包含 300 个回合，可在「评测复盘」按布局逐一对照。[训练方法、成绩与案例](docs/policy-experiments.md)

## 在 Windows 上体验 Lift

在项目根目录打开 PowerShell。

```powershell
.\.venv\Scripts\python.exe -m embodied_project.extensions.keyboard --task lift --native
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

手动调整后，仿真推进几步再暂停，方便观察。**键盘交互没有步数上限**，Lift 标准 Gym 回合最多 200 步，Stack 和 Sort 最多 400 步。

## Stack 与 Sort

在项目根目录启动对应场景，按 **D** 可以观看种子 0 的完整演示。**R** 重置，**O** 打开独立观察窗。Sort 中按 **A** 切换当前控制的左右臂，**V** 在前视和当前臂的腕部相机之间切换。

```powershell
.\.venv\Scripts\python.exe -m embodied_project.extensions.keyboard --task stack --native
.\.venv\Scripts\python.exe -m embodied_project.extensions.keyboard --task sort --native
```

| Gym 环境 | 初始布局与目标 |
| --- | --- |
| `SO101Stack-v0` | 两块从右侧格起步，右臂将红块居中叠在绿块上并松开 |
| `SO101Sort-v0` | 两块从中央格起步，两臂分别将红块送入机器人右格、绿块送入左格。颜色映射采用课程图 6 右半幅的完成示意 |

省略 `--native` 可通过 CPU 碰撞模型观察场景。添加 `--check` 可在无窗口模式验证演示。世界坐标、稳定判据和多种子结果见[仿真说明](docs/simulation-architecture.md)。

## 自定义场景 · 中央格搭塔并举起

`SO101Tower-v0` 复用右臂、两个 3 cm 方块和原桌面。两块从右格起步。先把绿块放进中央格，再将红块叠在绿块上并松爪。最后从侧面只夹绿块，在原地把整塔举起，塔底离桌至少 3 cm，连续保持 20 个控制步（默认 1 秒）即成功。

```powershell
.\.venv\Scripts\python.exe -m embodied_project.extensions.keyboard --task tower --native
```

按 **D** 观看种子 7 的关节轨迹，按 **O** 从侧面观察塔底离桌，按 **R** 从同一布局手动操作。去掉 `--native` 可使用 CPU 观察画面；添加 `--check` 可无窗口复现。任务判定独立放在 [tower.py](src/embodied_project/sim/envs/tower.py)，演示轨迹在[参考控制器](src/embodied_project/controllers/tower_waypoints.py)内。

## 独立运行与验证

```powershell
# 只检查环境重置和步进
.\.venv\Scripts\python.exe examples\smoke_sim.py --task lift

# 检查原生相机，保存前视和腕部的初始帧到 outputs/smoke_lift/
.\.venv\Scripts\python.exe examples\smoke_sim.py --task lift --render

# 无窗口复现固定抓取；成功时打印净高、步数和奖励
.\.venv\Scripts\python.exe -m embodied_project.extensions.keyboard --task lift --check

.\.venv\Scripts\python.exe -m pytest -q
```

在自己的 Python 脚本中，先导入 `embodied_project.sim`，再调用 `gym.make("SO101Lift-v0")`。Windows 上这个导入顺序也确保项目能在 SAPIEN 加载前设置默认的 Vulkan 光栅化选项。
