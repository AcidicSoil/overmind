import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from uuid import uuid4

import pytest

pytestmark = pytest.mark.covers("lineage")


@pytest.fixture
def store(tmp_path):
    from overbae.services.local_artifacts import LocalArtifactStore

    return LocalArtifactStore(tmp_path / "artifacts")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def test_publish_restore_and_retry_are_byte_exact(store):
    project, job = uuid4(), uuid4()
    data = b"checkpoint\x00\xff" * 10000
    receipt = store.publish(project, job, io.BytesIO(data), digest(data))
    assert receipt.sha256 == digest(data)
    assert receipt.size_bytes == len(data)
    assert receipt.object_id == f"{project}/{job}/checkpoint.zip"
    assert store.verify(project, job) == receipt
    with store.open_verified(project, job) as stream:
        assert stream.read() == data
    assert store.publish(project, job, io.BytesIO(data), digest(data)) == receipt
    assert store.verify(uuid4(), job) is None
    with pytest.raises(FileNotFoundError):
        store.open_verified(uuid4(), job)


def test_wrong_digest_and_interrupted_write_never_publish(store):
    from overbae.services.local_artifacts import ArtifactIntegrityError

    project, job = uuid4(), uuid4()
    with pytest.raises(ArtifactIntegrityError):
        store.publish(project, job, io.BytesIO(b"partial"), digest(b"complete"))
    assert store.verify(project, job) is None

    class Interrupted(io.BytesIO):
        def read(self, size=-1):
            if self.tell():
                raise OSError("write interrupted")
            return super().read(4)

    with pytest.raises(OSError):
        store.publish(project, job, Interrupted(b"complete"), digest(b"complete"))
    assert store.verify(project, job) is None
    assert store.publish(project, job, io.BytesIO(b"complete"), digest(b"complete")).size_bytes == 8


def test_conflicting_publish_cannot_replace_sealed_bytes(store):
    from overbae.services.local_artifacts import ArtifactIntegrityError

    project, job = uuid4(), uuid4()
    receipt = store.publish(project, job, io.BytesIO(b"original"), digest(b"original"))
    with pytest.raises(ArtifactIntegrityError):
        store.publish(project, job, io.BytesIO(b"changed"), digest(b"changed"))
    assert store.verify(project, job) == receipt
    with store.open_verified(project, job) as stream:
        assert stream.read() == b"original"


def test_concurrent_publish_has_one_immutable_winner(store):
    from overbae.services.local_artifacts import ArtifactIntegrityError

    project, job = uuid4(), uuid4()

    def publish(data):
        try:
            return store.publish(project, job, io.BytesIO(data), digest(data))
        except ArtifactIntegrityError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(publish, [b"first", b"second"]))
    (winner,) = [result for result in results if result is not None]
    assert store.verify(project, job) == winner
    with store.open_verified(project, job) as stream:
        assert digest(stream.read()) == winner.sha256


@pytest.mark.parametrize("damage", ["bytes", "manifest", "missing", "symlink"])
def test_corrupt_publication_is_never_restored(store, tmp_path, damage):
    from overbae.services.local_artifacts import ArtifactIntegrityError

    project, job = uuid4(), uuid4()
    receipt = store.publish(project, job, io.BytesIO(b"original"), digest(b"original"))
    target = tmp_path / "artifacts" / receipt.object_id
    if damage == "bytes":
        target.write_bytes(b"corrupt!")
    elif damage == "manifest":
        target.with_name("manifest.json").write_text("{}")
    elif damage == "missing":
        target.unlink()
    else:
        target.unlink()
        outside = tmp_path / "outside"
        outside.write_bytes(b"original")
        target.symlink_to(outside)
    with pytest.raises(ArtifactIntegrityError):
        store.verify(project, job)
    with pytest.raises(ArtifactIntegrityError):
        store.open_verified(project, job)


def test_artifact_paths_cannot_escape_project_scope(store, tmp_path):
    project, job = uuid4(), uuid4()
    with pytest.raises(ValueError):
        store.publish("../outside", job, io.BytesIO(b"secret"), digest(b"secret"))
    with pytest.raises(ValueError):
        store.verify(project, "../outside")
    assert not (tmp_path / "outside").exists()


def test_readers_do_not_see_an_in_progress_publication(store):
    project, job = uuid4(), uuid4()
    entered, resume = Event(), Event()

    class Paused(io.BytesIO):
        def read(self, size=-1):
            if self.tell() == 0:
                entered.set()
                if not resume.wait(5):
                    raise TimeoutError("Reader did not release the writer")
            return super().read(size)

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(store.publish, project, job, Paused(b"weights"), digest(b"weights"))
        try:
            assert entered.wait(5)
            assert store.verify(project, job) is None
            with pytest.raises(FileNotFoundError):
                store.open_verified(project, job)
        finally:
            resume.set()
        assert pending.result(timeout=5) == store.verify(project, job)


def test_incomplete_manifest_is_not_a_valid_receipt(store, tmp_path):
    from overbae.services.local_artifacts import ArtifactIntegrityError

    project, job = uuid4(), uuid4()
    receipt = store.publish(project, job, io.BytesIO(b"weights"), digest(b"weights"))
    marker = (tmp_path / "artifacts" / receipt.object_id).with_name("manifest.json")
    body = json.loads(marker.read_text())
    del body["version"]
    marker.write_text(json.dumps(body))
    with pytest.raises(ArtifactIntegrityError):
        store.verify(project, job)


def test_symlinked_project_directory_cannot_retarget_reads_or_writes(store, tmp_path):
    from overbae.services.local_artifacts import ArtifactIntegrityError

    project, other, job = uuid4(), uuid4(), uuid4()
    receipt = store.publish(project, job, io.BytesIO(b"private"), digest(b"private"))
    root = tmp_path / "artifacts"
    (root / str(other)).symlink_to(root / str(project), target_is_directory=True)
    with pytest.raises(ArtifactIntegrityError):
        store.open_verified(other, job)
    with pytest.raises(ArtifactIntegrityError):
        store.publish(other, uuid4(), io.BytesIO(b"other"), digest(b"other"))
    assert store.verify(project, job) == receipt
