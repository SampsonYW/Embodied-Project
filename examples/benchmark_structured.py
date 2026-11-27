"""Time bounded, real SAC updates from an existing imitation checkpoint on each task."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch


def benchmark(task, workers, args, pipeline, root):
    from embodied_project.strategies.structured import reinforcement as rl
    from embodied_project.training.registry import configure
    from embodied_project.training.runner import TrainingContext
    from embodied_project.workspace import write_json

    # Keep gradient updates per collected transition the same at every concurrency.
    options = dict(initial_actor=pipeline["tasks"][task]["imitation"], device=args.device,
                   num_envs=workers, updates_per_batch=workers//4, steps=args.steps,
                   report_interval=args.interval, batch_size=128, warmup_steps=512)
    if args.physics_workers is not None:
        options["physics_workers"] = args.physics_workers
    if args.eager:
        options["cuda_graphs"] = False
    recipe, trainer = configure(dict(task=task, trainer="object_sac", seed=args.seed, parameters=options), root)
    phases, samples = {}, []

    def timed(method, key):
        def call(*pos, **kw):
            start = perf_counter()
            result = method(*pos, **kw)
            phases[key] = phases.get(key, 0.) + perf_counter() - start
            return result
        return call

    with TemporaryDirectory(dir=args.output.parent) as folder, ExitStack() as hooks:
        directory = Path(folder)
        write_json(directory / "environment.json", {})
        context = TrainingContext(directory, recipe, root)
        write_metrics = context.report
        start = perf_counter()
        def report(step, **metrics):
            write_metrics(step, **metrics)
            samples.append((step, perf_counter()-start, metrics["updates"], phases.copy(), metrics["episodes"]))
        context.report = report
        for cls, name, key in ((rl.Workers, "step", "physics_ipc"), (rl.ReplayBuffer, "sample", "replay"),
                               (rl.Learner, "update", "optimizer")):
            hooks.enter_context(patch.object(cls, name, timed(getattr(cls, name), key)))
        artifacts = trainer.run(context, recipe["parameters"])
        wall = perf_counter()-start
        if not (directory / artifacts["actor"]).is_file():
            raise RuntimeError("Benchmark finished without an updated controller")
    first = next(p for p in samples if p[0] == args.burn_in)
    measured = [p for p in samples if p[0] >= args.burn_in]
    last = measured[-1]
    elapsed = last[1]-first[1]
    parameters = recipe["parameters"]
    return {"task": task, "envs": workers, "physics_workers": min(workers, parameters.get("physics_workers", workers)),
            "cuda_graphs": args.device == "cuda" and parameters.get("cuda_graphs", False),
            "batch": 128, "updates_per_batch": workers//4, "measured_episodes": last[4]-first[4],
            "seed": args.seed, "total_steps": args.steps, "burn_in": first[0],
            "measured_steps": last[0]-first[0], "measured_updates": last[2]-first[2],
            "steady_seconds": elapsed, "steps_per_second": (last[0]-first[0])/elapsed,
            "windows_steps_per_second": [(b[0]-a[0])/(b[1]-a[1]) for a, b in zip(measured, measured[1:])],
            "wall_seconds": wall, "first_report_seconds": samples[0][1],
            "phase_seconds": {k: v-first[3].get(k, 0.) for k, v in last[3].items()}}


def main():
    from embodied_project.workspace import PROJECT_ROOT
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pipeline", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="Append one JSON line per completed case")
    p.add_argument("--tasks", nargs="+", default=["lift", "stack", "sort"], choices=("lift", "stack", "sort"))
    p.add_argument("--envs", nargs="+", type=int, default=[8])
    p.add_argument("--physics-workers", type=int, help="Override the CPU process limit")
    p.add_argument("--eager", action="store_true", help="Disable CUDA Graph for an ablation")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--steps", type=int, default=4096)
    p.add_argument("--burn-in", type=int, default=1024)
    p.add_argument("--interval", type=int, default=512)
    p.add_argument("--seed", type=int, default=541)
    args = p.parse_args()
    if (args.burn_in < 512 or args.burn_in >= args.steps or args.interval < 1
            or args.burn_in % args.interval or args.steps % args.interval
            or any(n < 4 or n % 4 or args.interval % n for n in args.envs)):
        p.error("Use multiples of four workers and whole intervals after at least 512 burn-in steps")
    pipeline = json.loads(args.pipeline.read_bytes())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for workers in args.envs:
        for task in args.tasks:
            row = benchmark(task, workers, args, pipeline, PROJECT_ROOT)
            with args.output.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, allow_nan=False)+"\n")
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
