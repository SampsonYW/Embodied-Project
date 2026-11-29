"""Run one reproducible evaluation suite from the command line."""
import argparse
import json
from pathlib import Path

from .runner import run_suite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--case", action="append")
    group.add_argument("--episode-id")
    args = parser.parse_args()
    try:
        path = run_suite(args.config, output_dir=args.output_dir, workers=args.workers,
                         cases=args.case, episode_id=args.episode_id)
    except (OSError, ValueError) as exc:
        parser.exit(2, str(exc) + "\n")
    print(path)
    if json.loads((path / "summary.json").read_text(encoding="utf-8"))["errors"]:
        parser.exit(1, "Evaluation contains execution errors.\n")


if __name__ == "__main__":
    main()
