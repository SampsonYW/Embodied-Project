"""Plot metric errors measured on the strong-randomization Lift validation scenes."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import MaxNLocator


def chart(run, output, font):
    if font:
        font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    with (run / "metrics.jsonl").open("rb") as stream:
        epochs = [json.loads(row) for row in stream if row.endswith(b"\n")]
    if not epochs:
        raise ValueError(f"No complete validation epochs in {run}")
    best = json.loads((run / "best_validation.json").read_bytes())["epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.5))
    fig.subplots_adjust(left=.07, right=.975, bottom=.21, top=.74, wspace=.22)
    fig.suptitle("Lift 视觉定位误差 · 强扰动验证场景", x=.065, y=.98, ha="left", fontsize=20)
    x = [r["epoch"] for r in epochs]
    groups = (("front_initial_strong","开抓时的前视桌面位置（二维）"),
              ("wrist_visible_contact_strong","下降和闭爪时的腕部相对位置（三维，红块可见）"))
    for ax, (key, title) in zip(axes, groups, strict=True):
        for stat, label, color, style in (("seed_balanced_median_mm","中位误差","#04766f","-"),
                                         ("seed_balanced_p90_mm","P90 误差","#a85416","--")):
            y = [r["primary"][key][stat] for r in epochs]
            ax.plot(x, y, color=color, linestyle=style, linewidth=2, label=label)
        if best in x:
            ax.axvline(best, color="#87939b", linewidth=1, linestyle=":", label="选中权重")
        ax.set_title(title, fontsize=12, loc="left", pad=10)
        ax.set_xlabel("训练轮次")
        ax.set_ylabel("定位误差（毫米）")
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
        ax.grid(axis="y", color="#dbe2e5", linewidth=.65)
        ax.set_axisbelow(True)
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(length=3, colors="#435463")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.062,.91), ncols=3, frameon=False)
    nfront = epochs[-1]["primary"][groups[0][0]]["scenes"]
    nwrist = epochs[-1]["primary"][groups[1][0]]["scenes"]
    fig.text(.068,.035,f"独立强扰动场景：前视 {nfront} 个，腕视 {nwrist} 个。同一场景内各帧共享该场景的统计权重。",fontsize=10,color="#465968")
    output.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=output.parent,suffix=".png",delete=False) as stream:
        temporary=Path(stream.name)
    try:
        fig.savefig(temporary, dpi=148, facecolor="white")
        temporary.replace(output)
    finally:
        plt.close(fig)
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--font",type=Path)
    options=parser.parse_args()
    chart(options.run,options.output,options.font)
