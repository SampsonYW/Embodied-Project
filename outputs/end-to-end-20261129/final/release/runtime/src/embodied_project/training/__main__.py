import argparse
from pathlib import Path
import yaml

from .runner import run_training


def main():
    parser = argparse.ArgumentParser(description="Run a registered local trainer")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    print(run_training(yaml.safe_load(args.config.read_text(encoding="utf-8"))))


if __name__ == "__main__":
    main()
