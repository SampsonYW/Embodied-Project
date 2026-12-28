"""Draw the report charts from the published evaluation records.

Run from the repository root: python docs/final_report/make_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
OUT = HERE / "figures"
# Same palette as the pipeline diagram and the mid-term report.
SLATE, TERRACOTTA, TEAL, AMBER = "#3b6998", "#c85a3b", "#2a9d8f", "#c98a2c"
INK, MUTE, GRID = "#1e293b", "#475569", "#dbdbdb"
TASKS = ("lift", "stack", "sort")
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 8, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.edgecolor": MUTE, "axes.linewidth": .6, "grid.linestyle": (0, (4, 3)),
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def episodes(task, condition):
    path = next(ROOT.glob(f"outputs/evaluation/*-{task}-{condition}/episodes.jsonl"))
    return [json.loads(line) for line in path.open(encoding="utf8")]


def wilson(k, n, z=1.959964):
    p = k / n
    centre, scale = (p + z*z/2/n) / (1 + z*z/n), 1 + z*z/n
    half = z * np.sqrt(p*(1-p)/n + z*z/4/n/n) / scale
    return centre - half, centre + half


def won(row):
    return row["status"] == "success"


def face_gap_mm(row):
    red, green = (np.array(row["initial_positions_m"][c + "_position_m"][:2]) for c in ("red", "green"))
    return 1000 * (np.abs(red - green).max() - .03)


def fill(color):
    """Bar fill, slightly lighter than the outline and the lines."""
    return tuple(1 - .83 * (1 - c) for c in matplotlib.colors.to_rgb(color))


def shade(color):
    """Darker outline of a filled bar."""
    return tuple(.72 * c for c in matplotlib.colors.to_rgb(color))


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=.02)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=.02, dpi=200)
    plt.close(fig)


def success_chart():
    fig, ax = plt.subplots(figsize=(3.0, 2.0))
    for j, (condition, color, label) in enumerate((("normal", SLATE, "Nominal"), ("strong", TEAL, "Perturbed cameras"))):
        for i, task in enumerate(TASKS):
            k = sum(map(won, episodes(task, condition)))
            low, high = wilson(k, 50)
            x = i + (j - .5) * .36
            ax.bar(x, 2*k, width=.3, color=fill(color), edgecolor=shade(color), lw=.6, joinstyle="round", label=label if i == 0 else None, zorder=2)
            ax.plot([x, x], [100*low, 100*high], color=INK, lw=1, zorder=3)
            ax.text(x, 100*high + 2, f"{2*k}", ha="center", va="bottom", fontsize=8)
    ax.set(xticks=range(3), xticklabels=["Lift", "Stack", "Sort"], ylim=(0, 112), yticks=[0, 25, 50, 75, 100],
           ylabel="Success rate (%)")
    ax.tick_params(length=0)
    ax.grid(axis="y", color=GRID, lw=.6, zorder=0)
    ax.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=2, handlelength=1, columnspacing=1.2)
    save(fig, "success")


def failure_group(task, row):
    reason = row["termination_reason"]
    if task == "lift" or reason in ("grasp_missed", "right_grasp_unconfirmed"):
        return 0
    if task == "sort":
        return 1
    return 2 if reason == "alignment_unconfirmed" else 3


def failure_chart():
    names = ["Grasp not secured", "Dropped entering transport", "Alignment never confirmed", "Released, stack invalid"]
    colors = [SLATE, TERRACOTTA, TEAL, AMBER]
    rows = [(t, c) for t in TASKS for c in ("normal", "strong")]
    fig, ax = plt.subplots(figsize=(3.6, 1.8))
    for y, (task, condition) in enumerate(rows):
        counts = np.bincount([failure_group(task, r) for r in episodes(task, condition) if not won(r)], minlength=4)
        print("failures", task, condition, counts.tolist())
        left = 0
        for group, n in enumerate(counts):
            if n:
                ax.barh(y, n, left=left, height=.62, color=fill(colors[group]), edgecolor="white", lw=1.2, zorder=2)
                ax.text(left + n/2, y, str(n), ha="center", va="center", fontsize=7,
                        color="white" if group < 2 else INK, zorder=3)
            left += n
        if not left:
            ax.text(.3, y, "0", va="center", fontsize=7, color=MUTE)
    ax.set(yticks=range(6), yticklabels=[f"{t.title()}, {'nominal' if c == 'normal' else 'perturbed'}" for t, c in rows],
           xlim=(0, 30), xticks=[0, 10, 20, 30], xlabel="Failed episodes out of 50")
    ax.invert_yaxis()
    ax.tick_params(length=0)
    ax.grid(axis="x", color=GRID, lw=.6, zorder=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=fill(c)) for c in colors]
    ax.legend(handles, names, frameon=False, fontsize=6.5, loc="lower center", bbox_to_anchor=(.34, 1.0), ncol=2,
              handlelength=1, columnspacing=1, labelspacing=.3)
    save(fig, "failures")


def localisation():
    """First front-camera estimate against the reset pose. Episodes that re-localised after a retry are skipped."""
    for task in TASKS:
        for condition in ("normal", "strong"):
            errors = []
            for row in episodes(task, condition):
                diag = row["diagnostics"]
                arms = diag.get(task + "_grasp", {})
                if diag.get("retry_issued") or any(a.get("retries") for a in arms.values()) or any(
                        x["verdict"] == "miss" for a in arms.values() for x in a["attempts"]):
                    continue
                start = row["initial_positions_m"]
                for color in ("red", "green"):
                    truth = start.get(color + "_position_m", start.get("cube_position_world_m") if color == "red" else None)
                    if truth is not None and color + "_xy_m" in diag:
                        errors.append(1000 * np.linalg.norm(np.array(diag[color + "_xy_m"]) - truth[:2]))
            print("front XY error mm", task, condition, "n", len(errors), "median %.1f p90 %.1f max %.1f" %
                  (np.median(errors), np.percentile(errors, 90), max(errors)))


def pushed_neighbours(step=66):
    """How often the green cube has moved before the first (red) cube leaves the table."""
    for task in ("stack", "sort"):
        folder = next(ROOT.glob(f"outputs/evaluation/*-{task}-normal/trajectories"))
        counts, first_lift = {True: [0, 0], False: [0, 0]}, 999
        for row in episodes(task, "normal"):
            trace = np.load(next(folder.glob(f"*s{row['seed']}.npz")), allow_pickle=True)
            group = counts[bool(face_gap_mm(row) < 20)]
            group[0] += np.linalg.norm(trace["xyz_green"][step, :2] - trace["xyz_green"][0, :2]) > .002
            group[1] += 1
            raised = np.where(trace["xyz_red"][:, 2] > .03)[0]
            first_lift = min(first_lift, raised[0] if len(raised) else 999)
        print("green pushed > 2 mm", task, "close %d/%d" % tuple(counts[True]), "wide %d/%d" % tuple(counts[False]), "earliest lift step", first_lift)


def tower_episodes(variant, condition):
    prefix = "course-release" if variant == "release" else "tower-ablation"
    name = "tower" if variant == "release" else variant
    path = next(ROOT.glob(f"outputs/evaluation/{prefix}-*-{name}-{condition}/episodes.jsonl"))
    return path.parent, [json.loads(line) for line in path.open(encoding="utf8")]


def tower_chart(seed=270900077, launch=208):
    """Stage counts of the three Tower controllers, and the cube heights during one toss."""
    methods = (("geometry", MUTE, "Geometry only", "o", ":"), ("imitation", AMBER, "+ imitation", "s", "--"),
               ("release", TEAL, "+ action selection", "D", "-"))
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 1.85), gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
    for ax, condition, title in zip(axes, ("normal", "strong"), ("Nominal cameras", "Perturbed cameras")):
        for name, color, label, marker, line in methods:
            _, rows = tower_episodes(name, condition)
            counts = [sum(bool(r["metrics"][k]) for r in rows) for k in ("grip", "lift", "flight", "success")]
            print("tower", condition, name, counts)
            ax.plot(range(4), counts, color=color, ls=line, marker=marker, ms=4, lw=1.6, label=label, zorder=3)
            ax.text(3.15, counts[-1], str(counts[-1]), va="center", fontsize=7)
        ax.set(xticks=range(4), xticklabels=["Grip", "Lift", "Flight", "Catch"], xlim=(-.25, 3.6), ylim=(25, 51),
               yticks=[25, 30, 35, 40, 45, 50], title=title)
    axes[0].set_ylabel("Episodes out of 50")
    axes[1].set_yticklabels([])
    folder, rows = tower_episodes("release", "normal")
    row = next(r for r in rows if r["seed"] == seed)
    trace = np.load(folder / row["trajectory"], allow_pickle=True)
    ms = 50 * (np.arange(len(trace["times"])) - launch)
    keep = (ms >= -100) & (ms <= 500)
    low, high = (1000 * vertical_extent(trace, c, sign)[keep] for c, sign in (("red", -1), ("green", 1)))
    ax = axes[2]
    ax.fill_between(ms[keep], high, low, where=low > high, color="#dfe8f1", interpolate=True, zorder=1)
    ax.plot(ms[keep], low, color="#d03b3b", marker="o", ms=3, lw=1.5, label="Red, lowest point", zorder=3)
    ax.plot(ms[keep], high, color="#1b8a4b", marker="s", ms=3, lw=1.5, ls="--", label="Green, highest point", zorder=3)
    ax.set(title="One toss", xlabel="Time after launch (ms)", ylabel="Height (mm)", xticks=[0, 200, 400])
    ax.legend(frameon=False, fontsize=6, loc="upper right", handlelength=1.8, borderaxespad=0)
    ax.set_ylim(top=ax.get_ylim()[1] + 14)
    for ax in axes:
        ax.title.set_fontsize(8)
        ax.tick_params(length=0, labelsize=7)
        ax.grid(axis="y", color=GRID, lw=.6, zorder=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(.36, .98), ncol=3)
    fig.subplots_adjust(wspace=.32)
    save(fig, "tower")


def vertical_extent(trace, color, sign, half=.015):
    """Highest (+1) or lowest (-1) point of a cube from its recorded pose (quaternion w, x, y, z)."""
    w, x, y, z = trace[f"quat_{color}"].T
    row = np.abs([2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)]).sum(axis=0)
    return trace[f"xyz_{color}"][:, 2] + sign * half * row


if __name__ == "__main__":
    tower_chart()
    success_chart()
    failure_chart()
    localisation()
    pushed_neighbours()
