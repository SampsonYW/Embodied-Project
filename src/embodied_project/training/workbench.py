"""Workbench adapters for the two published policy-training recipes."""
from .registry import TrainerSpec


DEVICE = {"type": "string", "label": "计算设备", "choices": ["cpu", "cuda"], "default": "cpu"}


def fit_imitation(context, options):
    from .imitation.__main__ import main

    output = context.directory / "fit"
    main(["--task", context.task, "--output", str(output), "--device", options["device"],
          "--collector-device", options["device"], "--seed", str(context.seed)], stop_requested=context.stop_requested)
    if context.stop_requested():
        return {}
    component = "placement" if context.task == "stack" else "contact"
    return {"actor": output / context.task / component / "bc.pt"}


def fit_sort(context, options):
    from .reinforcement.__main__ import main

    output = context.directory / "fit"
    main(["--output", str(output), "--device", options["device"], "--collector-device", options["device"],
          "--seed", str(context.seed)], stop_requested=context.stop_requested)
    if context.stop_requested():
        return {}
    return {"actor": output / "actor-final.pt"}


imitation = TrainerSpec("imitation", "课程策略模仿学习", fit_imitation, tasks=("lift", "stack", "sort"),
                        schema={"device": DEVICE}, reporting={"default_seed": 419})
sort_rloo = TrainerSpec("sort_rloo", "Sort 整局成功奖励强化学习", fit_sort, tasks=("sort",),
                        schema={"device": DEVICE}, reporting={"default_seed": 5209})
