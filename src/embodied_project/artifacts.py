"""File identities and portable asset bindings shared by training, evaluation and deployment."""
import json

from embodied_project.workspace import PROJECT_ROOT
from hashlib import sha256
from pathlib import Path


def digest(path):
    with Path(path).open("rb") as stream:
        h = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def manifest(root=PROJECT_ROOT):
    return json.loads((Path(root) / "models/release.json").read_bytes())


def asset_path(root, reference):
    """Resolve embedded release filenames while allowing new training runs to use their own files."""
    root, reference = Path(root), Path(reference)
    if reference.is_absolute():
        return reference
    published = root / "models/release.json"
    if published.exists() and reference.parts and reference.parts[0] in {"actors", "outputs"}:
        reference = Path(manifest(root)["embedded_paths"].get(reference.as_posix(), reference))
    return root / reference


def verify_files(root, files):
    root = Path(root).resolve()
    for name, expected in files.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or digest(path) != expected:
            raise ValueError(f"Missing or changed published file: {name}")
