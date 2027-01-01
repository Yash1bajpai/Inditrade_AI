"""Pin the archive SHA in the corpus metadata before the release upload."""
from dense_sync_inputs import record_artifact_sha


def main():
    digest = record_artifact_sha(
        "data/cache/rag_index_meta.json",
        "/tmp/rag-dense-index.tar.gz",
    )
    print("recorded dense archive sha256:", digest)


if __name__ == "__main__":
    main()
