"""Aggregate complete episodes and matched layouts, with execution errors explicit."""
from collections import defaultdict


def summarize(records, planned):
    groups = defaultdict(list)
    for row in records:
        groups[row["task"], row["case"]].append(row)
    by_case = []
    for (task, case), entries in groups.items():
        base = {r["layout_id"]: r["status"] for r in groups.get((task, "baseline"), [])}
        valid = [r for r in entries if r["status"] in ("success", "failure")]
        paired = [r for r in valid if base.get(r["layout_id"]) in ("success", "failure")]
        wins = sum(r["status"] == "success" for r in valid)
        by_case.append({"task": task, "case": case, "successes": wins, "completed": len(valid),
                        "errors": sum(r["status"] == "error" for r in entries),
                        "interrupted": sum(r["status"] == "interrupted" for r in entries),
                        "success_rate": wins/len(valid) if valid else None,
                        "paired": len(paired), "baseline_success_to_failure": sum(
                            base[r["layout_id"]] == "success" and r["status"] == "failure" for r in paired)})
    cells = defaultdict(list)
    for r in records:
        cells[r["task"], r["case"], tuple(r["cell"])].append(r)
    by_cell = []
    for (task, case, cell), entries in cells.items():
        valid = [r for r in entries if r["status"] in ("success", "failure")]
        heights = [r["metrics"]["max_cube_bottom_height_m"] for r in valid
                   if "max_cube_bottom_height_m" in r["metrics"]]
        by_cell.append({"task": task, "case": case, "cell": cell, "completed": len(valid),
                        "successes": sum(r["status"] == "success" for r in valid),
                        "errors": sum(r["status"] == "error" for r in entries),
                        "interrupted": sum(r["status"] == "interrupted" for r in entries),
                        "max_cube_bottom_height_m": max(heights, default=None)})
    errors = sum(r["status"] == "error" for r in records)
    interrupted = sum(r["status"] == "interrupted" for r in records)
    return {"planned": planned, "completed": len(records)-errors-interrupted, "errors": errors,
            "interrupted": interrupted, "pending": planned-len(records),
            "by_case": by_case, "by_region": by_cell}
