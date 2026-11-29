"""Fit the deployed movement coefficients to recorded local joint targets."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from embodied_project.artifacts import digest


def _dataset_hashes(dataset_dir):
    root = Path(dataset_dir)
    manifest = sha256()
    info_hash = None
    for group in ("data", "meta", "videos"):
        files = sorted(p.relative_to(root).as_posix() for p in (root / group).rglob("*") if p.is_file())
        if not files:
            raise ValueError(f"Missing {group} source files in {root}")
        for name in files:
            fingerprint = digest(root / name)
            manifest.update(f"{fingerprint}  {name}\n".encode("utf-8"))
            if name == "meta/info.json":
                info_hash = fingerprint
    if info_hash is None:
        raise ValueError(f"Missing meta/info.json in {root}")
    return manifest.hexdigest(), info_hash


def data_fingerprint(dataset_dir):
    """SHA-256 of sorted sha256sum records with dataset-relative POSIX paths."""
    return _dataset_hashes(dataset_dir)[0]


def contact_segments(gripper, task):
    """Label the first sustained open-close cycle and its subsequent release, in control ticks."""
    signal = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(gripper, 1, mode="edge"), 3), axis=1)
    low, high = np.quantile(signal, [.1, .9])
    if high - low < .1:  # radians of travel, unaffected by the encoder zero
        return {}
    opened = signal >= low + .72*(high-low)
    closed = signal <= low + .28*(high-low)

    def sustained(mask, begin):
        hits = np.flatnonzero(mask[begin:-2] & mask[begin+1:-1] & mask[begin+2:])
        return begin + int(hits[0]) if len(hits) else None

    first_open = sustained(opened, 0)
    if first_open is None:
        return {}
    close_end = sustained(closed, first_open + 1)
    if close_end is None:
        return {}
    close_start = int(np.flatnonzero(opened[:close_end])[-1])
    segments = {1: (max(first_open, close_start-25), close_start), 2: (close_start, close_end)}
    release_end = sustained(opened, close_end+1) if task != "lift" else None
    if release_end is not None:
        release_start = int(np.flatnonzero(closed[:release_end])[-1])
        middle = (close_end + release_start) // 2
        segments[3] = (close_end, min(close_end+26, middle))
        segments[5] = (max(middle, release_start-26), release_start)
        segments[6] = (release_start, release_end)
    else:
        segments[3] = (close_end, min(len(signal)-1, close_end+26))
    return {i: (a,b) for i,(a,b) in segments.items() if b > a}
