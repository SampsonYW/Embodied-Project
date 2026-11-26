import json

from embodied_project.evaluation.results import records


def test_live_result_reader_waits_for_complete_records(tmp_path):
    path = tmp_path / "episodes.jsonl"
    first = {"episode_id": "a"}
    second = {"episode_id": "b"}
    encoded = json.dumps(second).encode()
    path.write_bytes(json.dumps(first).encode() + b"\n" + encoded[:4])
    assert list(records(path)) == [first]
    with path.open("ab") as stream:
        stream.write(encoded[4:] + b"\n")
    assert list(records(path)) == [first, second]
