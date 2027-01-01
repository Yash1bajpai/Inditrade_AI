"""Metadata and digest helpers for the one-off Qdrant dense-index sync."""
import hashlib
import json
import re
from pathlib import Path

_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")


def load_expected_points(metadata_path):
    """Read the dense vector count recorded by the corpus indexer."""
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    points = metadata["dense_index"]["points_count"]
    if type(points) is not int or points <= 0:
        raise ValueError("rag_index_meta.json must contain a positive dense_index.points_count")
    return points


def load_expected_artifact_sha(metadata_path):
    """Read and validate the SHA-256 of the archive published with this metadata."""
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    expected = metadata.get("dense_index", {}).get("artifact_sha256")
    if not isinstance(expected, str):
        raise ValueError("rag_index_meta.json is missing dense_index.artifact_sha256")
    expected = expected.strip().lower()
    if not _SHA256_RE.fullmatch(expected):
        raise ValueError("rag_index_meta.json has an invalid dense_index.artifact_sha256")
    return expected


def record_artifact_sha(metadata_path, archive_path):
    """Record the exact archive digest in the metadata file that ships with it."""
    metadata_path = Path(metadata_path)
    load_expected_points(metadata_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(Path(archive_path).read_bytes()).hexdigest()
    metadata["dense_index"]["artifact_sha256"] = digest
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return digest


def verify_artifact_sha(actual_sha, expected_sha):
    """Fail closed unless the downloaded archive matches its tracked digest."""
    actual = (actual_sha or "").strip().lower()
    expected = (expected_sha or "").strip().lower()
    if not _SHA256_RE.fullmatch(actual):
        raise ValueError("downloaded dense archive has an invalid SHA-256")
    if not _SHA256_RE.fullmatch(expected):
        raise ValueError("expected dense archive SHA-256 is missing or invalid")
    if actual != expected:
        raise ValueError("dense archive SHA-256 mismatch; abort before any mutation")
    return True
