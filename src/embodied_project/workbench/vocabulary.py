"""Chinese display names and scientific meanings published by the local workbench."""


from embodied_project.conventions import DEFAULT_INITIAL_QPOS_RAD
from embodied_project.tasks import TASKS


def terms(rows):
    return {key: {"label": label, "description": description} for key, label, description in rows}


_TASKS = terms([
    ("lift", "举起方块", "右手夹起红块，让方块底面离桌至少 5 厘米，连续保持 5 个控制步。"),
    ("stack", "红块叠绿块", "右手把红块放在绿块上，松开夹爪。中心偏差要在 6 毫米以内，两块需要稳定。"),
    ("sort", "双臂分拣", "双臂从桌面中央取块，把红块送进右格、绿块送进左格，松手后方块仍须留在格内。"),
    ("tower", "搭塔并举起", "扩展任务。先在中央格把红块叠在绿块上，再夹住底块将整塔举起。"),
])

TERMS = {
    "cases": terms([
        ("baseline", "标称条件", "使用配方的默认摆放规则、相机和关节设置，作为参考。"),
        ("manual", "人工操作", "操作者控制机械臂并结束或重置本回合。"),
    ]),
    "observations": terms([
        ("state", "关节状态", "策略读取机械臂本体状态。"),
        ("camera", "相机与关节", "策略可以读取图像和关节角度，仿真物体真值仅供评价使用。"),
        ("sim_truth", "仿真真实位姿", "诊断对照直接读取仿真器里的物体位置与朝向。实机部署时需要另外测量。"),
    ]),
    "reasons": terms([
        ("motion_complete_without_success", "动作序列结束，未达到任务判据", ""),
        ("grasp_missed", "验抓判定抓空", ""),
        ("alignment_unconfirmed", "未确认叠放对齐", ""),
        ("right_grasp_unconfirmed", "未确认右手抓稳", ""),
        ("left_grasp_unconfirmed", "未确认左手抓稳", ""),
    ]),
    "metrics": terms([
        ("success", "任务成功", "当前回合是否满足该任务的全部成功判据。"),
        ("stable", "方块稳定", "方块的线速度与角速度均低于稳定阈值。"),
        ("success_streak", "连续满足条件的步数", "连续多少个控制步达到任务要求。"),
        ("robot_contact", "机械臂接触方块", "机械臂与方块之间是否存在有效接触。"),
        ("cube_bottom_height_m", "方块底面高度（米）", "当前方块最低点距离桌面的垂直高度。"),
        ("max_cube_bottom_height_m", "最高举起高度（米）", "本回合方块底面达到的最大离桌高度。"),
        ("required_clearance_m", "要求举起高度（米）", "举块成功所要求的最小离桌距离。"),
        ("lifted_now", "当前已达举起高度", "当前控制步的方块底面是否已经越过所需高度。"),
        ("max_simultaneous_contacting_fingers", "最多同时接触的夹指", "本回合中同时接触方块的夹指最多有几个。"),
        ("min_pad_midpoint_to_cube_center_m", "夹指中心最近距离（米）", "夹指中点至方块中心在本回合的最小距离。"),
        ("red_in_target", "红块已进目标格", "红块的整个投影是否位于指定工作格。"),
        ("green_in_target", "绿块已进目标格", "绿块的整个投影是否位于指定工作格。"),
        ("center_offset_m", "上下方块中心偏差（米）", "上下方块中心在桌面平面内的距离。"),
        ("stack_supported", "已形成堆叠支撑", "上块由下块支撑且塔底获得相应支撑。"),
    ]),
}


def task_info(key):
    return _TASKS.get(key, {})


def catalog():
    tasks = [{"id": key, **task_info(key), "arms": task.arms, "cameras": task.cameras,
              "course": task.course_benchmark} for key, task in TASKS.items()]
    return {"terms": TERMS, "tasks": tasks, "default_initial_qpos_rad": DEFAULT_INITIAL_QPOS_RAD}
