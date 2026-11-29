# EAI 实机演示数据集

三个任务各自是一个 LeRobot v3.0 数据集。加载单个任务时，将数据根目录指向 `datasets/eai/lift`、`datasets/eai/stack` 或 `datasets/eai/sort`。共 250 条轨迹、67,343 个时间步；同一时间步的多路相机只计一次。[课程实机说明 §4](../../course/track1_details/track1_realworld_details.pdf)

| 任务 | 轨迹 | 时间步 | 视频通道 | 状态与动作 | 数据中的任务文本 |
| --- | ---: | ---: | --- | --- | --- |
| [Lift](lift/meta/info.json) | 50 | 8,934 | front、wrist | 右臂 6 维 | lift up the red cube |
| [Stack](stack/meta/info.json) | 100 | 24,883 | front、wrist | 右臂 6 维 | stack the red cube on the green cube |
| [Sort](sort/meta/info.json) | 100 | 33,526 | front、left_wrist、right_wrist | 左臂 6 维，随后右臂 6 维 | sort the cubes by color |

## 播放实机示教

在项目根目录执行下面的命令，再打开生成的 MP4。默认导出 Lift 第 0 条轨迹，可用 `--task stack` 或 `--task sort` 切换任务，用 `--episode` 指定轨迹编号。各相机按数据集帧号同步并排显示，标题标出相机、帧号与回合内时间。

```powershell
.\.venv\Scripts\python.exe -m embodied_project.extensions.demo_video --task lift --episode 0
Invoke-Item outputs/demos/lift-000.mp4
```

## 读取一条轨迹

1. 从任务的 `meta/episodes/chunk-*/*.parquet` 按 `episode_index` 找到轨迹，读取它的数据行范围、各相机的视频分片和起止时间。单个视频分片通常包含多条轨迹。
2. 从 `data/chunk-*/*.parquet` 读取对应的 `observation.state`、`action`、`timestamp` 和 `frame_index`。关节列的顺序见各任务 `meta/info.json` 的 `features`。其中列名为 `.pos`，未标注角度单位；接仿真前需核对实机数值约定。
3. 从 `videos/observation.images.*/chunk-*/*.mp4` 读取同一轨迹的对应画面。视频均为 640 × 480、30 fps、AV1。原包将全部轨迹列入 `train`。

## 获取视频

三个任务的原包视频通过 Git LFS 分发。克隆仓库后运行 `git lfs pull` 即可播放实机画面。Parquet 和 JSON 随 Git 检出。

整理时逐条核对了轨迹索引的长度、起止行与实际数据行，并核对了每个视频分片的编码、分辨率、帧率及各相机的总帧数。课程的棋盘格照片和相机示例仍可从[课程资料索引](../../course/README.md)查阅。
