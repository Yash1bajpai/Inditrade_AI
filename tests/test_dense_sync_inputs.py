import hashlib
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".github" / "scripts"))

from dense_sync_inputs import (
    load_expected_artifact_sha,
    load_expected_points,
    record_artifact_sha,
    verify_artifact_sha,
)


def test_expected_points_comes_from_dense_metadata(tmp_path):
    path = tmp_path / "rag_index_meta.json"
    path.write_text(json.dumps({"dense_index": {"points_count": 9137}}), encoding="utf-8")

    assert load_expected_points(path) == 9137


@pytest.mark.parametrize("value", [0, -1, "9137", True, None])
def test_expected_points_rejects_invalid_metadata(value, tmp_path):
    path = tmp_path / "rag_index_meta.json"
    path.write_text(json.dumps({"dense_index": {"points_count": value}}), encoding="utf-8")

    with pytest.raises(ValueError):
        load_expected_points(path)


def test_expected_points_fails_closed_when_metadata_is_missing(tmp_path):
    path = tmp_path / "rag_index_meta.json"
    path.write_text("{}", encoding="utf-8")

    with pytest.raises(KeyError):
        load_expected_points(path)


def test_refresh_records_the_archive_sha_in_the_metadata(tmp_path):
    metadata_path = tmp_path / "rag_index_meta.json"
    metadata_path.write_text(
        json.dumps({"total_documents": 9137, "dense_index": {"points_count": 9137}}),
        encoding="utf-8",
    )
    archive_path = tmp_path / "rag-dense-index.tar.gz"
    archive_path.write_bytes(b"test archive bytes")
    expected = hashlib.sha256(archive_path.read_bytes()).hexdigest()

    recorded = record_artifact_sha(metadata_path, archive_path)

    assert recorded == expected
    assert load_expected_artifact_sha(metadata_path) == expected
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["dense_index"]["points_count"] == 9137


def test_sync_requires_a_valid_recorded_artifact_sha(tmp_path):
    path = tmp_path / "rag_index_meta.json"
    path.write_text(json.dumps({"dense_index": {"points_count": 1}}), encoding="utf-8")

    with pytest.raises(ValueError, match="missing"):
        load_expected_artifact_sha(path)

    path.write_text(
        json.dumps({"dense_index": {"points_count": 1, "artifact_sha256": "bad"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid"):
        load_expected_artifact_sha(path)


def test_sync_accepts_matching_artifact_sha_and_rejects_mismatch():
    digest = "a" * 64

    assert verify_artifact_sha(digest, digest)
    with pytest.raises(ValueError, match="mismatch"):
        verify_artifact_sha(digest, "b" * 64)
    with pytest.raises(ValueError, match="missing or invalid"):
        verify_artifact_sha(digest, "")
