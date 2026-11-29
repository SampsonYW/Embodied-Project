"""Seed a fresh twin-Q SAC learner from a metric BC actor or resume its full state."""
import argparse
import json
from pathlib import Path

from embodied_project.policy.artifacts import digest
from embodied_project.strategies.neural_contact.sac import train as train_sac
from embodied_project.workspace import PROJECT_ROOT
from . import DEFAULT_GAMMA
from .feedback import cli as add_feedback_argument
from .policy import load_actor


def run(args):
    if args.seed_start < 0 or args.seed < 0:
        raise ValueError("Training and layout seeds must be nonnegative")
    root, bc = args.root.resolve(), args.bc.resolve()
    _, meta = load_actor(bc, task=args.task, device="cpu")
    if meta["stage"] != "metric_physical_bc":
        raise ValueError("Start metric SAC from the task's physically supervised BC checkpoint")
    initial = bc
    if args.resume_training_state:
        state = args.resume_training_state.resolve()
        manifest = state if state.suffix == ".json" else state.with_suffix(".json")
        record = json.loads(manifest.read_bytes())
        initial = manifest.parent / record["actor_file"]
        if digest(initial) != record["actor_artifact_sha256"] or record["contract"]["source_bc_sha256"] != digest(bc):
            raise ValueError("Continuation checkpoint and original BC lineage differ")
    arguments = vars(args).copy()
    for key in ("task", "root", "bc", "data", "output", "checkpoint_interval", "gamma"):
        arguments.pop(key)
    gamma = args.gamma if args.gamma is not None else DEFAULT_GAMMA[args.task]
    return train_sac(root, initial, args.output, **arguments, gamma=gamma, demo_cache=args.data,
                     save_training_state=True, checkpoint_interval_seconds=args.checkpoint_interval,
                     source_bc_sha256=digest(bc))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=("lift", "stack", "sort"), required=True)
    add_feedback_argument(p)
    p.add_argument("--bc", type=Path, required=True)
    p.add_argument("--data", type=Path, help="Simulation BC cache metric_features.npz for the action anchor")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--root", type=Path, default=PROJECT_ROOT)
    p.add_argument("--seconds", type=float, help="Active seconds for this segment; omit to train through stop.request")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--seed", type=int, default=419)
    p.add_argument("--seed-start", type=int, default=10000000)
    p.add_argument("--seed-span", type=int, default=1000000)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--collector-device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--warmup", type=int, default=512)
    p.add_argument("--replay-capacity", type=int, default=50000)
    p.add_argument("--updates-per-decision", type=float, default=.125)
    p.add_argument("--action-noise", type=float, default=.003)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--gamma", type=float)
    p.add_argument("--tau", type=float, default=.005)
    p.add_argument("--initial-alpha", type=float, default=.01)
    p.add_argument("--bc-weight", type=float, default=0.)
    p.add_argument("--shaping-weight", type=float, default=.5)
    p.add_argument("--checkpoint-interval", type=float, default=300.)
    p.add_argument("--stop-file", type=Path)
    p.add_argument("--resume-training-state", "--resume-state", type=Path)
    p.add_argument("--allow-schedule-change", action="store_true", help="Retain replay, targets and Adam moments when changing LR or BC weight")
    arguments = p.parse_args(argv)
    print(run(arguments), flush=True)


if __name__ == "__main__":
    main()
