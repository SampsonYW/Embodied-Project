"""Content fingerprints for independently loadable policy components."""
from hashlib import sha256
from pathlib import Path


def digest(path):
    with Path(path).open("rb") as stream:
        h = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()
