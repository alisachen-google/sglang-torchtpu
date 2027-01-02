"""Host-only tests for the optional checkpoint reader."""

import json

import pytest
import warm_checkpoint as reader


def write_index(path, entries):
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": entries})
    )


@pytest.mark.parametrize("size", [1, 11, 12, 13, 48, 49])
def test_ranges_cover_snapshot_once(tmp_path, monkeypatch, size):
    monkeypatch.setattr(reader, "RANGE_BYTES", 12)
    monkeypatch.setattr(reader, "READ_BYTES", 5)
    path = tmp_path / "main.safetensors"
    payload = bytes(range(size))
    path.write_bytes(payload)
    write_index(tmp_path, {"x": path.name, "y": path.name})
    (tmp_path / "ignored.safetensors").write_bytes(b"unused")
    touched = []
    original = reader.read_range

    def record(p, start, n):
        touched.append((p, start, n))
        return original(p, start, n)

    monkeypatch.setattr(reader, "read_range", record)
    assert reader.warm(tmp_path) == size
    assert sorted(touched) == [
        (path, start, min(size - start, 12)) for start in range(0, size, 12)
    ]
    assert path.read_bytes() == payload


def test_flat_draft_symlinks(tmp_path):
    data = tmp_path / "weights"
    data.write_bytes(b"draft")
    (tmp_path / "draft.safetensors").symlink_to(data)
    (tmp_path / "other.safetensors").write_bytes(b"more")
    assert reader.warm(tmp_path) == 9


@pytest.mark.parametrize(
    "name",
    ["../unsafe.safetensors", "bad.bin", "absent.safetensors", "empty.safetensors"],
)
def test_bad_index(tmp_path, name):
    (tmp_path / "empty.safetensors").touch()
    write_index(tmp_path, {"x": name})
    with pytest.raises(ValueError):
        reader.warm(tmp_path)


def test_truncated_read(tmp_path):
    path = tmp_path / "file.safetensors"
    path.write_bytes(b"12")
    with pytest.raises(EOFError):
        reader.read_range(path, 1, 2)


def test_surface_read_failure(tmp_path, monkeypatch):
    (tmp_path / "file.safetensors").write_bytes(b"12")

    def fail(*args):
        raise OSError("test read failure")

    monkeypatch.setattr(reader, "read_range", fail)
    with pytest.raises(OSError, match="test read failure"):
        reader.warm(tmp_path)
