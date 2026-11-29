"""Read complete, published records while a worker may still be appending the next line."""
import json


def records(path):
    if path.is_file():
        with path.open("rb") as stream:
            for line in stream:
                if line.endswith(b"\n"):
                    yield json.loads(line)
