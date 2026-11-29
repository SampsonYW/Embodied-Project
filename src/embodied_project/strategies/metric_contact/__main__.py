"""Metric-vision contact learning and held-out physics evaluation."""
import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("imitate", "train", "evaluate"))
    args = parser.parse_args(sys.argv[1:2])
    if args.command == "imitate":
        from .bc_workflow import main as run
    elif args.command == "train":
        from .train import main as run
    else:
        from .evaluate import main as run
    run(sys.argv[2:])


if __name__ == "__main__":
    main()
