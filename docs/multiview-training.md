# 多视角机械臂策略

Lift 和 Stack 每 50 毫秒读一次前视图、右腕图和右臂的 6 个关节角。Sort 同时读前视、左腕、右腕和两臂的 12 个关节角。每项任务各产出一份策略权重。

共享的 ResNet-18 将每路 RGB 缩放后的 128×96 图像编码成保留 2×3 空间位置的特征。每路经共享投影得到 128 维，按固定相机顺序拼接，再与实测关节、上一条控制命令、任务编号一起送入 256 维 GRU。默认使用最近四个控制步，回合开始用首帧补齐。每只活动手臂输出五个关节增量和一个夹爪绝对开合目标。关节增量默认限于每步 ±0.12 弧度，最终目标受 SO-101 物理限位约束。下一步重新看腕部画面，抓取中的偏差可以影响后续命令。Lift 和 Stack 各约 1,204 万参数，Sort 约 1,208 万。[模型](../src/embodied_project/strategies/multiview/model.py) · [动作定义](../src/embodied_project/strategies/multiview/contract.py)

## 安装与只读检查

在仓库根目录运行。默认使用 CPU 做检查。加 `--task sort` 可以只查双臂任务；加 `--course-data` 会从本机课程数据中读取同步实拍画面和关节记录。

```sh
uv sync --locked --extra sim --extra data --extra workbench --extra dev --extra neural
uv run --no-sync python -m embodied_project.strategies.multiview.check --course-data
```

检查为每项任务执行一个带扰动的仿真控制步，验证示教损失、SAC 损失的前向计算，并用临时权重通过评测插件核对动作。输出含相机名、动作维数和参数数量。检查产生零次优化更新，退出时清理临时权重。传入 `--task lift --course-data --calibration <实测文件>` 可以进一步检查实拍控制窗口及其动作标签。

## 启动训练

**示教预训练**按整条轨迹划分训练、验证和测试集。读取器按 20 Hz 对齐各个相机、关节读数和指令，仅使用当前和过去的观测。训练器用示教动作微调视觉骨干及动作网络，按验证集损失写出最佳 `actor.pt`，将三个分区的回合编号写入 `split.json`。课程数据的关节单位是 `.pos`，需要在配方的 `parameters.calibration` 填入实测标定文件，换算公式为设备读数 = 弧度 × 比例 + 零点。仓库已有的 `lift-sim-nominal.json` 只描述仿真假设。带同步 RGB 的弧度制仿真示教可以直接训练。[示教配方](../configs/training/multiview-imitation.yaml) · [数据读取](../src/embodied_project/strategies/multiview/demonstrations.py)

```sh
uv run --no-sync python -m embodied_project.training --config configs/training/multiview-imitation.yaml
```

**仿真强化学习**支持从同任务示教权重开始，在配方里设置 `parameters.initial_actor`。留空时首次运行会加载 ImageNet 视觉权重并初始化动作网络。策略持续读图，双价值网络额外读取仿真的方块位姿、关节速度和接触等信息来估计动作回报。默认奖励合并课程成功信号和接近、举起或放置进度的势函数差。固定视觉骨干使回放池中的图像特征可以复用，视角投影、GRU 和动作头继续更新。回合成功时停止计算未来回报，达到时间上限时用终点观测估计后续价值。[SAC 配方](../configs/training/multiview-sac.yaml) · [强化学习实现](../src/embodied_project/strategies/multiview/sac.py) · [SAC 算法](https://spinningup.openai.com/en/latest/algorithms/sac.html) · [ResNet-18 权重](https://docs.pytorch.org/vision/0.24/models/generated/torchvision.models.resnet18.html)

```sh
uv run --no-sync python -m embodied_project.training --config configs/training/multiview-sac.yaml
```

默认预算为 250,000 个仿真控制步，在前 1,000 步采集经验，此后每步更新一次。每个回合重新采样合法方块位置、各方块朝向、前视和腕部相机的安装与成像偏差。强度为 1 时，安装位移每轴 ±6 毫米，旋转每轴 ±4°，曝光 ±0.35 EV，径向畸变系数 ±0.06，RGB 分通道增益为 0.85–1.15，模糊标准差为 0–0.65 像素。每次发指令都对活动关节独立加入标准差为 0.003 弧度的零均值高斯误差。工作台记录最近最多 100 个采集回合的成功率，独立评测另行启动。[仿真采样和奖励](../src/embodied_project/strategies/multiview/simulation.py)

## 查看进度和使用权重

工作台「实验台 → 运行监控」显示优化次数、损失、采集成功率和权重。命令行可查看对应 `outputs/training/<运行编号>/metrics.jsonl` 与 `run-state.json`。示教与 SAC 都输出可独立推理的 `actor.pt`。SAC 定期覆盖本次运行的策略快照；用快照可以另起一次微调，经验池与优化器会重新初始化。

评测时选择「多视角神经策略 · 闭环控制」及与任务对应的 `actor.pt`，评测记录会固定文件摘要。实机端的课程接口为 `embodied_project.strategies.multiview.feedback.course_policy(task, weights=..., calibration=..., device="auto")`。三项任务的默认配方仅在 `task`、示教数据路径和设备标定上因任务而异，权重文件会核对相机和动作布局。
