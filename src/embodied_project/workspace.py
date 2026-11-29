"""Local experiment workspace, portable run names, and atomic state publication."""
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
from tempfile import NamedTemporaryFile
import time
from uuid import uuid4

PROJECT_ROOT = Path(os.environ.get("EMBODIED_PROJECT_ROOT", Path(__file__).resolve().parents[2])).resolve()
EVALUATION_OUTPUT = PROJECT_ROOT / "outputs/evaluation"


def new_run_path(parent: Path) -> Path:
    return parent / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8])


def write_json(path: Path, data) -> None:
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", newline="\n", suffix=".tmp", delete=False) as stream:
        pending = Path(stream.name)
        try:
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        except BaseException:
            stream.close()
            pending.unlink(missing_ok=True)
            raise
    try:
        deadline = time.monotonic() + 1.0
        while True:
            try:
                pending.replace(path)
                break
            except PermissionError as error:
                # On Windows a reader can hold the old name without delete sharing.
                if getattr(error, "winerror", None) not in {5, 32, 33} or time.monotonic() >= deadline:
                    raise
                time.sleep(0.01)
    finally:
        pending.unlink(missing_ok=True)


def provenance(root=PROJECT_ROOT):
    def git(*args):
        result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, timeout=5)
        return result.stdout.decode("utf-8", errors="replace").strip() if result.returncode == 0 else None
    try:
        commit, changes = git("rev-parse", "HEAD"), git("status", "--porcelain")
    except (OSError, subprocess.SubprocessError):
        commit = changes = None
    digest = sha256()
    for pattern in ("src/embodied_project/**/*.py", "assets/robots/so101/*.urdf", "configs/calibration/*.json", "configs/plugins.yaml"):
        for p in sorted(root.glob(pattern)):
            digest.update(p.relative_to(root).as_posix().encode() + b"\0" + p.read_bytes())
    return {"commit": commit, "dirty": bool(changes) if changes is not None else None,
            "source_sha256": digest.hexdigest(), "python": platform.python_version(), "system": platform.system()}
