"""make_manifest: generation unchanged, --check is read-only and fails loudly."""
import json

import pytest

from src.common.io import write_jsonl
from src.data import make_manifest as mm


@pytest.fixture
def data_dir(tmp_path):
    write_jsonl(tmp_path / "flores_dev.jsonl", [{"id": "a", "doc_id": "d1"}, {"id": "b", "doc_id": "d1"}])
    write_jsonl(tmp_path / "domain_train.jsonl", [{"id": "c", "doc_id": "d2"}])
    assert mm.main(["--data-dir", str(tmp_path)]) == 0          # generation mode writes the manifest
    return tmp_path


def _snapshot(d):
    m = d / "manifest.json"
    return m.read_bytes(), m.stat().st_mtime_ns


def test_generation_lists_existing_files(data_dir):
    files = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))["files"]
    assert set(files) == {"flores_dev.jsonl", "domain_train.jsonl"}
    assert files["flores_dev.jsonl"]["rows"] == 2 and files["flores_dev.jsonl"]["documents"] == 1


def test_check_passes_and_never_writes(data_dir, capsys):
    before = _snapshot(data_dir)
    assert mm.main(["--check", "--data-dir", str(data_dir)]) == 0
    assert _snapshot(data_dir) == before
    out = capsys.readouterr().out
    assert out.count("OK ") == 2 and "2/2 files match" in out


def test_check_fails_on_hash_mismatch(data_dir, capsys):
    before = _snapshot(data_dir)
    with open(data_dir / "domain_train.jsonl", "a", encoding="utf-8") as f:
        f.write('{"id": "x", "doc_id": "d9"}\n')
    assert mm.main(["--check", "--data-dir", str(data_dir)]) == 1
    assert _snapshot(data_dir) == before
    out = capsys.readouterr().out
    assert "MISMATCH  domain_train.jsonl" in out and "rows 2 != expected 1" in out


def test_check_fails_on_missing_file(data_dir, capsys):
    before = _snapshot(data_dir)
    (data_dir / "flores_dev.jsonl").unlink()
    assert mm.main(["--check", "--data-dir", str(data_dir)]) == 1
    assert _snapshot(data_dir) == before
    assert "MISSING   flores_dev.jsonl" in capsys.readouterr().out


def test_check_fails_without_manifest(tmp_path, capsys):
    assert mm.main(["--check", "--data-dir", str(tmp_path)]) == 1
    assert not (tmp_path / "manifest.json").exists()
    assert "not found" in capsys.readouterr().out


def test_check_reports_corrupt_file_as_mismatch(data_dir, capsys):
    with open(data_dir / "flores_dev.jsonl", "a", encoding="utf-8") as f:
        f.write("not json\n")
    assert mm.main(["--check", "--data-dir", str(data_dir)]) == 1
    assert "MISMATCH  flores_dev.jsonl" in capsys.readouterr().out
