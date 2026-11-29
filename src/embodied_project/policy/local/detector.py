"""Construct and locate the detector required by the visual data collection teacher."""
from functools import lru_cache
from pathlib import Path


from embodied_project.artifacts import digest
from embodied_project.artifacts import asset_path
from embodied_project.perception.detector.network import load_detector


@lru_cache(maxsize=6)
def _detector(path, fingerprint, device):
    return load_detector(path, device).requires_grad_(False).eval()


def detector_path(root, meta, override=None):
    root = Path(root)
    path = asset_path(root, override if override is not None else meta["vision"])
    if not path.is_file() and override is None:
        # The collection teacher pins its original detector by content.
        if meta["vision_sha256"] == "961e387aa73cba6d20264f10c7b33c1740f950e05ae8b0c73608121bfd7433fe":
            path = root / "models/initial/outline.pt"
    if not path.is_file() or digest(path) != meta["vision_sha256"]:
        raise ValueError("Neural contact detector fingerprint mismatch")
    return path
