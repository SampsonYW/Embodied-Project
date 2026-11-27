"""Continue a trained neural policy on new randomized layouts until stopped."""
import argparse
from pathlib import Path

import yaml

from embodied_project.workspace import PROJECT_ROOT
from .checkpoint import policy_module
from .sac import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, required=True, help="The previous SAC actor checkpoint")
    parser.add_argument("--resume-state", type=Path, help="Matching optimizer, critic, replay and RNG state")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--layout-start", type=int, default=2_000_000)
    parser.add_argument("--layout-count", type=int, default=1_000_000)
    parser.add_argument("--checkpoint-seconds", type=float, default=300)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_bytes())
    initial = args.initial.resolve()
    _, meta = policy_module(initial).load_actor(initial, task=config["task"])
    if meta["stage"] != "sac":
        raise ValueError("Continuation expects a trained SAC actor")
    reserved = set()
    for key in ("development", "evaluation"):
        split = config[key]
        reserved.update(range(split["first"], split["first"] + split["count"]))
    training = range(args.layout_start, args.layout_start + args.layout_count)
    if any(seed in training for seed in reserved):
        raise ValueError("Continuation layouts overlap a held-out layout")
    settings = dict(config["training"], seed_start=args.layout_start, seed_span=args.layout_count)
    train(PROJECT_ROOT, initial, args.output, seconds=None, seed=args.seed, device=args.device,
          save_training_state=True, resume_training_state=args.resume_state,
          checkpoint_interval_seconds=args.checkpoint_seconds, **settings)


if __name__ == "__main__":
    main()
