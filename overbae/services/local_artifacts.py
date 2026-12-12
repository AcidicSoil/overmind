"""Immutable checkpoint bytes on an operator-owned POSIX filesystem."""

import errno
import hashlib
import json
import os
import re
import stat
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import BinaryIO
from uuid import UUID

from modal_shared.serving.artifacts import atomic_json

CHECKPOINT = "checkpoint.zip"
MANIFEST = "manifest.json"
CHUNK_BYTES = 1024 * 1024


class ArtifactIntegrityError(ValueError):
    pass


@dataclass(frozen=True)
class ArtifactManifest:
    object_id: str
    size_bytes: int
    sha256: str
    format: str = "zip"
    version: int = 1


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _directory_exists(path: Path) -> bool:
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return False
    if not stat.S_ISDIR(mode):
        raise ArtifactIntegrityError("Invalid artifact directory")
    return True


def _open_regular(path: Path) -> BinaryIO:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ArtifactIntegrityError("Artifact is not a regular file")
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def _digest_valid(value) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


class LocalArtifactStore:
    def __init__(self, root: Path):
        self.root = Path(root).absolute()

    def _destination(self, project_id, job_id) -> Path:
        return self.root / str(UUID(str(project_id))) / str(UUID(str(job_id)))

    def _exists(self, destination: Path) -> bool:
        return all(_directory_exists(path) for path in (self.root, destination.parent, destination))

    def _verified(self, destination: Path) -> tuple[ArtifactManifest, BinaryIO]:
        try:
            with _open_regular(destination / MANIFEST) as marker:
                body = marker.read(4097)
                if len(body) > 4096:
                    raise ArtifactIntegrityError("Oversized artifact manifest")
                fields = json.loads(body)
                if not isinstance(fields, dict) or set(fields) != {
                    "object_id",
                    "size_bytes",
                    "sha256",
                    "format",
                    "version",
                }:
                    raise ArtifactIntegrityError("Incomplete or invalid artifact manifest")
                receipt = ArtifactManifest(**fields)
            expected_id = (destination / CHECKPOINT).relative_to(self.root).as_posix()
            if (
                receipt.object_id != expected_id
                or receipt.format != "zip"
                or type(receipt.version) is not int
                or receipt.version != 1
                or type(receipt.size_bytes) is not int
                or receipt.size_bytes <= 0
                or not _digest_valid(receipt.sha256)
            ):
                raise ArtifactIntegrityError("Invalid artifact manifest")
            stream = _open_regular(destination / CHECKPOINT)
            try:
                before = os.fstat(stream.fileno())
                checksum = hashlib.file_digest(stream, "sha256").hexdigest()
                after = os.fstat(stream.fileno())
                if (
                    before.st_size != receipt.size_bytes
                    or (before.st_size, before.st_mtime_ns, before.st_ctime_ns)
                    != (after.st_size, after.st_mtime_ns, after.st_ctime_ns)
                    or checksum != receipt.sha256
                ):
                    raise ArtifactIntegrityError("Artifact checksum or size mismatch")
                stream.seek(0)
                return receipt, stream
            except BaseException:
                stream.close()
                raise
        except (OSError, ValueError, TypeError) as exc:
            raise ArtifactIntegrityError("Artifact publication cannot be verified") from exc

    def verify(self, project_id, job_id) -> ArtifactManifest | None:
        destination = self._destination(project_id, job_id)
        if not self._exists(destination):
            return None
        receipt, stream = self._verified(destination)
        stream.close()
        return receipt

    def open_verified(
        self, project_id, job_id, *, expected: ArtifactManifest | None = None
    ) -> BinaryIO:
        destination = self._destination(project_id, job_id)
        if not self._exists(destination):
            raise FileNotFoundError("Artifact is not published")
        receipt, stream = self._verified(destination)
        if expected is not None and receipt != expected:
            stream.close()
            raise ArtifactIntegrityError("Artifact differs from the retained receipt")
        return stream

    def publish(
        self, project_id, job_id, source: BinaryIO, expected_digest: str
    ) -> ArtifactManifest:
        if not _digest_valid(expected_digest):
            raise ValueError("Expected a SHA-256 digest")
        destination = self._destination(project_id, job_id)
        if self._exists(destination):
            return self._matching(project_id, job_id, expected_digest)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not _directory_exists(self.root):
            raise ArtifactIntegrityError("Artifact root is missing")
        destination.parent.mkdir(mode=0o700, exist_ok=True)
        _directory_exists(destination.parent)
        _sync_directory(self.root.parent)
        _sync_directory(self.root)
        # A private staging directory is never visible at the published identity.
        with tempfile.TemporaryDirectory(prefix=".publish-", dir=destination.parent) as temporary:
            staging = Path(temporary)
            checksum = hashlib.sha256()
            size = 0
            with (staging / CHECKPOINT).open("xb") as target:
                while chunk := source.read(CHUNK_BYTES):
                    target.write(chunk)
                    checksum.update(chunk)
                    size += len(chunk)
                target.flush()
                os.fsync(target.fileno())
            if not size or checksum.hexdigest() != expected_digest:
                raise ArtifactIntegrityError("Source checksum or size mismatch")
            receipt = ArtifactManifest(
                (destination / CHECKPOINT).relative_to(self.root).as_posix(), size, expected_digest
            )
            atomic_json(staging / MANIFEST, asdict(receipt))
            _sync_directory(staging)
            if self._exists(destination):
                return self._matching(project_id, job_id, expected_digest)
            try:
                # Concurrent publishers only rename nonempty, complete directories.
                # POSIX rename cannot replace another nonempty published directory.
                staging.rename(destination)
            except OSError as exc:
                if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                    raise
                return self._matching(project_id, job_id, expected_digest)
            _sync_directory(destination.parent)
            return receipt

    def _matching(self, project_id, job_id, expected_digest: str) -> ArtifactManifest:
        receipt = self.verify(project_id, job_id)
        if receipt is None or receipt.sha256 != expected_digest:
            raise ArtifactIntegrityError("Artifact publication conflicts with the requested digest")
        _sync_directory(self._destination(project_id, job_id).parent)
        return receipt
