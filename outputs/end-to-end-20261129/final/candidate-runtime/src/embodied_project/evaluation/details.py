"""Episode filters and CSV report export."""
import csv
import json

STATUSES = {"success": "成功", "failure": "失败", "error": "执行错误", "interrupted": "已中断"}


def outcome(row):
    if row.get("status") == "failure" and row.get("termination_reason") == "time_limit":
        return "超时"
    return STATUSES.get(row.get("status"), row.get("status", "未知"))


def peak_cm(row):
    value = row.get("metrics", {}).get("max_cube_bottom_height_m")
    return "" if value is None else round(max(value * 100, 0), 3)


def write_csv(stream, rows, recorded):
    writer = csv.writer(stream)
    writer.writerow(("回合 ID", "任务", "用例", "布局", "种子", "结果", "控制步数", "最高底高 (cm)",
                     "有录像", "终止原因", "执行错误", "扰动参数", "任务指标", "策略诊断"))
    for r in rows:
        writer.writerow((r["episode_id"], r["task"], r["case"], r["layout_id"], r.get("seed"), outcome(r),
                         r.get("steps"), peak_cm(r), "是" if r["episode_id"] in recorded else "否",
                         r.get("termination_reason", ""), r.get("error", ""),
                         json.dumps(r.get("perturbation", {}), ensure_ascii=False),
                         json.dumps(r.get("metrics", {}), ensure_ascii=False),
                         json.dumps(r.get("diagnostics", {}), ensure_ascii=False)))
