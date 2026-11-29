# 三任务终评和部署

正式评测为六份工作台报告。Lift、Stack、Sort 各使用 50 个新布局，每个布局分别运行正常课程和全强观测扰动。在两种条件下，Gym 使用完全相同的原生 reset 种子、机器人关节、方块位姿、质量、惯量、摩擦和恢复系数，执行噪声为零。强观测条件按训练级范围独立改变任务各相机的平移、旋转、径向畸变、曝光、RGB 增益和模糊。评分读取整局课程成功标记。控制器提前失败和零次局部动作的场景都占一个布局。

## 冻结名单和筛选

准备一个 JSON 文件，每项按预定的同分优先级排列。本轮计划为 Stack 和 Sort 各提供两至四个额外候选，程序自动将该任务原始 BC 加到第一位。其他实验可以只列原 BC，也可以登记更多候选。Lift 固定为原始 BC。每项使用唯一的 `id` 和项目根目录下的 `actor` 路径，支持选填 `sha256`、`receipts`、`feedback`、`retry_monitor_sha256`。直接指定训练目录中的 checkpoint 可自动发现配置、模型和布局收据。对单独复制的权重，用 `receipts` 提供其原始训练配置和发布收据。首次登记会封存执行源码、模型、视觉、前缀、机械臂 URDF 和网格资产。

```json
{
  "stack": [
    {"id":"original_middle","actor":"outputs/stack-outcome-20261129-a/train/actor-middle.pt"},
    {"id":"original_final","actor":"outputs/stack-outcome-20261129-a/train/actor-final.pt"}
  ],
  "sort": [
    {"id":"original_middle","actor":"outputs/outcome-three-20261129-a/sort/train/actor-middle.pt"},
    {"id":"original_final","actor":"outputs/outcome-three-20261129-a/sort/train/actor-final.pt"}
  ]
}
```

上面的名单演示文件格式。将最终确定的候选写入自己的 `plan.json` 后再登记。每项默认为 48 个筛选布局，每个候选在同一批布局的两种观测条件下各跑一遍。若需要提前缩小筛选规模，在首次登记的 JSON 中设置 `"screen_counts":{"stack":24,"sort":24}`。排序依次看正常与强观测的整局成功总数、强观测成功数和声明顺序。成功判定、资产和控制按候选自身部署配置运行。

```shell
python -m embodied_project.strategies.control.course_release prepare --plan plan.json --output outputs/final-three
python -m embodied_project.strategies.control.course_release screen --output outputs/final-three --task stack --workers 2
python -m embodied_project.strategies.control.course_release screen --output outputs/final-three --task sort --workers 2
python -m embodied_project.strategies.control.course_release freeze --output outputs/final-three
```

两个任务的筛选可以并行。两份筛选成绩全部封存后，`freeze` 一次性发布三项入选权重、控制参数、软件与资产指纹及执行入口。部署目录是 `outputs/final-three/release/`。将整个目录保持该层级同步到本机。权重和视觉等运行资产包含在内，Python 依赖使用本机工程环境。筛选过程的逐局证据和原始发布收据哈希位于上一级的 `screen/` 和 `protocol.json`。归档实验时一并保存。

## 本机的六份工作台报告

```shell
python -m embodied_project.strategies.control.course_release verify --output outputs/final-three
python -m embodied_project.strategies.control.course_release blind --output outputs/final-three --task lift  --condition normal --device cpu --workers 2
python -m embodied_project.strategies.control.course_release blind --output outputs/final-three --task lift  --condition strong --device cpu --workers 2
python -m embodied_project.strategies.control.course_release blind --output outputs/final-three --task stack --condition normal --device cpu --workers 2
python -m embodied_project.strategies.control.course_release blind --output outputs/final-three --task stack --condition strong --device cpu --workers 2
python -m embodied_project.strategies.control.course_release blind --output outputs/final-three --task sort  --condition normal --device cpu --workers 2
python -m embodied_project.strategies.control.course_release blind --output outputs/final-three --task sort  --condition strong --device cpu --workers 2
python -m embodied_project.strategies.control.course_release summary --output outputs/final-three
python -m embodied_project.workbench --open
```

每个任务和条件有自己的锁、工作台条目、逐局收据和轨迹。重启同一命令会校验并复用完成的布局。每个条件默认跑满 50 局，也可用 `--through 10` 或 `--through 25` 按预先声明的前缀分段运行。工作台实时显示当前分母、轨迹和执行状态。全套汇总会逐种子校验同一模型、两组相同的实体初始状态及仅相机不同，再生成 `summary.json`。每份报告的 `blind/<task>/<condition>/workbench.json` 给出本机工作台路径。

工作台支持复测整份报告、某个条件或某一局。报告中保存版本化的原生相机配方和发布清单指纹。复测从该部署包读取策略实现、权重、前缀、对中与视觉资产，按原种子重建所有相机效果，并写入新的实体重置指纹。复测是工作台里单独的衍生报告，原始六份报告保留。

## 运行入选策略

用非保留种子可以直接运行打包策略。以下命令运行 Stack 的正常课程，从原生重置到结束。

```shell
python outputs/final-three/release/course_policy.py --task stack --condition normal --seed 31001 --device cpu
```

在新的 Python 进程中，将发布目录加到导入路径即可获得课程接口。传入对应设备和关节顺序的标定文件。每局开始调用 `reset`，用课程原生观测调用 `get_action`。

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path("outputs/final-three/release").resolve()))
from course_policy import get_policy

policy = get_policy("sort", calibration="my_sort_calibration.json", device="cpu")
policy.reset()
actions = policy.get_action(observation)
```
