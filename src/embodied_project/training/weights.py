"""Fingerprint network parameters and save training states atomically."""
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


def actor_hash(actor):
    signature = sha256()
    for name, tensor in actor.state_dict().items():
        signature.update(name.encode()+b"\0")
        signature.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return signature.hexdigest()


def _atomic_torch_save(value, path):
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as temp:
        pending = Path(temp.name)
    try:
        torch.save(value,pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
