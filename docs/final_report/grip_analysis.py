"""Grip state of every Sort transport in the published evaluation (Section 6 of the report).

Run from the repository root: python docs/final_report/grip_analysis.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LIFT_LAST_TICK, TRANSFER_TICKS = 91, 28   # PICK_TICKS = (24, 22, 20, 26), SORT_PLACE_TICKS[0] = 28


def tilt_deg(q):
    w, x, y, z = q
    up = np.array([2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)])
    return np.degrees(np.arccos(min(1., np.abs(up).max())))


legs = []
for condition in ("normal", "strong"):
    folder = next(ROOT.glob(f"outputs/evaluation/*-sort-{condition}"))
    for line in (folder / "episodes.jsonl").open(encoding="utf8"):
        row = json.loads(line)
        trace = np.load(next((folder / "trajectories").glob(f"*s{row['seed']}.npz")), allow_pickle=True)
        for color, arm, first in (("red", "right", 6), ("green", "left", 0)):
            attempts = row["diagnostics"]["sort_grasp"].get(arm, {}).get("attempts", [])
            if not attempts or attempts[-1]["next"] != "transport":
                continue
            t = attempts[-1]["step"] - 1          # last lift tick, right before transport starts
            jaw, command = trace["states"][:, first + 5], trace["actions"][:, first + 5]
            cube, hand = trace["xyz_" + color], trace[f"xyz_{arm}_gripper"]
            distance = np.linalg.norm(cube - hand, axis=1)
            after = distance[t:t + 12]
            legs.append(dict(condition=condition, seed=row["seed"], color=color, first_try=len(attempts) == 1,
                             delivered=bool(row["metrics"][color + "_in_target"]), jaw=jaw[t], held=cube[t, 2],
                             tilt=tilt_deg(trace["quat_" + color][t]), before=command[t - 1], jump=command[t:t + 4].max(),
                             slipped=bool(after.max() - distance[t] > .02)))

print("transport legs", len(legs), "delivered", sum(l["delivered"] for l in legs), "slipped at once", sum(l["slipped"] for l in legs))
for wide in (False, True):
    group = [l for l in legs if (l["jaw"] > .26) == wide]
    print("jaw above 0.26 rad" if wide else "jaw at most 0.26 rad", "legs", len(group), "delivered", sum(l["delivered"] for l in group),
          "slipped", sum(l["slipped"] for l in group), "first try", sum(l["first_try"] for l in group))
for name in ("jaw", "tilt", "held", "before", "jump"):
    for delivered in (True, False):
        v = np.array([l[name] for l in legs if l["delivered"] == delivered])
        print(f"{name:7s} delivered={delivered!s:5s} n={len(v)} min {v.min():.3f} median {np.median(v):.3f} max {v.max():.3f}")
for l in legs:
    if not l["delivered"] or l["slipped"] or l["jaw"] > .26:
        print({k: round(float(v), 3) if isinstance(v, (float, np.floating)) else v for k, v in l.items()})
