"""Standalone deployment. Use get_policy for calibrated course observations, or run a simulator example."""
import os
from pathlib import Path
import sys

directory = Path(__file__).resolve().parent
runtime = directory / "runtime"
os.environ["EMBODIED_PROJECT_ROOT"] = str(runtime)
sys.path.insert(0, str(runtime / "src"))
from embodied_project.strategies.control.release_assets import deployed_policy

def get_policy(task, calibration, device="cpu"):
    return deployed_policy(directory, task, calibration, device)

if __name__ == "__main__":
    from embodied_project.strategies.control.course_release import main
    main(["run", "--root", str(runtime), "--output", str(directory.parent), *sys.argv[1:]])
