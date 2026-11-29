"""Bind task, joint/geometry contracts, detector identity and training lineage."""
from pathlib import Path

import torch

from ..control.contract import Contract
from .actor import ObjectActor
from .geometry import SCHEMA


def save_actor(actor, path, *, vision_sha256, stage, parent_sha256=None):
    path = Path(path)
    pending = path.with_suffix(".part")
    torch.save({"format": "object_gru_v1", "contract": actor.contract.manifest(), "geometry": SCHEMA,
                "vision_sha256": vision_sha256, "stage": stage, "parent_sha256": parent_sha256,
                "actor": actor.state_dict()}, pending)
    pending.replace(path)


def load_actor(path, task, device, *, vision_sha256=None, stage=None):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != "object_gru_v1" or data.get("geometry") != SCHEMA:
        raise ValueError("Incompatible structured actor format or feature layout")
    spec = data["contract"]
    contract = Contract(task, tuple(spec["lower"]), tuple(spec["upper"]), spec["history"], spec["max_delta_rad"])
    if contract.manifest() != spec:
        raise ValueError(f"Actor task or joint/camera layout differs from {task}")
    if stage and data["stage"] != stage:
        raise ValueError(f"Expected an actor initialized by {stage}")
    if vision_sha256 and data["vision_sha256"] != vision_sha256:
        raise ValueError("Actor and detector fingerprints differ")
    actor = ObjectActor(contract)
    actor.load_state_dict(data["actor"])
    return actor.to(device).eval(), data["vision_sha256"]
