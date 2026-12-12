"""Presigned S3 download for a fine-tuning job's archived checkpoint.

Layout written by ``overbae/modal/register_model.py``'s sync_*_to_s3 Functions:
``s3://{bucket}/{user_id}/{finetuning_job_id}/checkpoints/checkpoint.zip``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import BinaryIO

import boto3
from botocore.exceptions import BotoCoreError, ClientError
from django.conf import settings
from django.db import transaction

from overbae.models import FinetuningJob, LocalCheckpointArchive
from overbae.services.local_artifacts import (
    ArtifactIntegrityError,
    ArtifactManifest,
    LocalArtifactStore,
)

logger = logging.getLogger(__name__)

_PRESIGN_EXPIRES_S = 3600

# A metadata-only archive — config and tokenizer, no weights — is around 20 KB and has been
# written before by an archive that raced the provider's own sync. Retention deletes the last
# volume copy of a checkpoint on the strength of this archive, so anything that small is treated
# as absent. register_model's _zip_has_weights does the exact check; a HEAD cannot see inside.
_MIN_ARCHIVE_BYTES = 1 << 20


class CheckpointArchiveError(Exception):
    pass


def _s3_key(finetuning_job) -> str:
    user_id = str(finetuning_job.triggered_by_id) if finetuning_job.triggered_by_id else "unknown"
    return f"{user_id}/{finetuning_job.id}/checkpoints/checkpoint.zip"


def _s3_client():
    return boto3.client(
        "s3",
        region_name=getattr(settings, "AWS_REGION", "eu-west-1"),
        aws_access_key_id=getattr(settings, "AWS_ACCESS_KEY_ID", "") or None,
        aws_secret_access_key=getattr(settings, "AWS_SECRET_ACCESS_KEY", "") or None,
    )


def checkpoint_archive_exists(finetuning_job) -> bool:
    """Whether the job's weights are durably archived, i.e. safe to prune from the Modal volume.

    Errors answer False: an unreachable bucket must never be read as "archived", because the
    caller deletes the only other copy on the strength of it.
    """
    bucket = getattr(settings, "AWS_BUCKET_NAME", "") or ""
    if not bucket:
        return False

    key = _s3_key(finetuning_job)
    try:
        head = _s3_client().head_object(Bucket=bucket, Key=key)
    except Exception as exc:  # noqa: BLE001
        logger.info("Checkpoint archive not confirmed for %s: %s", key, exc)
        return False
    return (head.get("ContentLength") or 0) >= _MIN_ARCHIVE_BYTES


def get_checkpoint_download_url(finetuning_job) -> dict | None:
    """Absent or unsupported archives return None; storage failures remain errors."""
    if finetuning_job.provider != "modal":
        return None
    bucket = getattr(settings, "AWS_BUCKET_NAME", "") or ""
    if not bucket:
        logger.error("Checkpoint downloads are not configured for job %s", finetuning_job.id)
        raise CheckpointArchiveError("Checkpoint downloads are not configured.")

    key = _s3_key(finetuning_job)
    operation = "client initialization"
    try:
        s3 = _s3_client()
        operation = "archive lookup"
        head = s3.head_object(Bucket=bucket, Key=key)
        operation = "link signing"
        url = s3.generate_presigned_url(
            "get_object",
            Params={"Bucket": bucket, "Key": key},
            ExpiresIn=_PRESIGN_EXPIRES_S,
        )
    except (BotoCoreError, ClientError) as exc:
        code = (
            exc.response.get("Error", {}).get("Code", "Unknown")
            if isinstance(exc, ClientError)
            else type(exc).__name__
        )
        if operation == "archive lookup" and code in ("404", "NoSuchKey", "NotFound"):
            logger.info("Checkpoint archive absent for job %s (%s)", finetuning_job.id, code)
            return None
        logger.warning(
            "Checkpoint download failed for job %s during %s (%s)",
            finetuning_job.id,
            operation,
            code,
        )
        detail = (
            "Could not generate a download link."
            if operation == "link signing"
            else "Could not reach the checkpoint archive."
        )
        raise CheckpointArchiveError(detail) from exc

    return {
        "name": "checkpoint.zip",
        "size_bytes": head.get("ContentLength"),
        "download_url": url,
    }


def _local_store() -> LocalArtifactStore:
    root = getattr(settings, "OVERMIND_LOCAL_ARTIFACT_ROOT", "")
    if not root or not Path(root).is_absolute():
        raise CheckpointArchiveError("Local checkpoint storage is not configured.")
    return LocalArtifactStore(Path(root))


def _recipe_fingerprint(job) -> str:
    if not isinstance(job.requested_configuration, dict):
        raise ArtifactIntegrityError("The training job has no matching pinned recipe")
    recipe = dict(job.requested_configuration)
    expected = recipe.pop("fingerprint", None)
    actual = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    if expected != actual:
        raise ArtifactIntegrityError("The training job has no matching pinned recipe")
    return actual


@transaction.atomic
def _reserve_local_archive(project_id, job_id, expected_digest, recipe_fingerprint):
    job = FinetuningJob.objects.select_for_update().get(pk=job_id, project_id=project_id)
    if _recipe_fingerprint(job) != recipe_fingerprint:
        raise ArtifactIntegrityError("The checkpoint does not match the pinned training recipe")
    archive, _ = LocalCheckpointArchive.objects.get_or_create(
        job=job, defaults={"sha256": expected_digest, "recipe_fingerprint": recipe_fingerprint}
    )
    if archive.sha256 != expected_digest or archive.recipe_fingerprint != recipe_fingerprint:
        raise ArtifactIntegrityError("The checkpoint conflicts with an existing publication intent")
    return archive


def publish_local_checkpoint(
    project_id, job_id, source: BinaryIO, expected_digest: str, recipe_fingerprint: str
):
    if not isinstance(expected_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_digest):
        raise ValueError("Expected a SHA-256 digest")
    store = _local_store()
    archive = _reserve_local_archive(project_id, job_id, expected_digest, recipe_fingerprint)
    manifest = store.publish(project_id, job_id, source, expected_digest)
    with transaction.atomic():
        # Keep the same lock ordering as reservation and recheck identity after the disk write.
        locked = _reserve_local_archive(project_id, job_id, expected_digest, recipe_fingerprint)
        if locked.pk != archive.pk or (
            locked.size_bytes is not None and locked.size_bytes != manifest.size_bytes
        ):
            raise ArtifactIntegrityError("The publication intent changed")
        if locked.size_bytes is None:
            locked.size_bytes = manifest.size_bytes
            locked.save(update_fields=["size_bytes"])
    return locked


def local_checkpoint_archive(job):
    return LocalCheckpointArchive.objects.select_related("job").filter(job=job).first()


def _expected_local_manifest(archive) -> ArtifactManifest:
    job = archive.job
    if archive.size_bytes is None or _recipe_fingerprint(job) != archive.recipe_fingerprint:
        raise ArtifactIntegrityError("The local checkpoint is not bound to the retained recipe")
    return ArtifactManifest(
        f"{job.project_id}/{job.pk}/checkpoint.zip", archive.size_bytes, archive.sha256
    )


def verified_local_manifest(archive) -> ArtifactManifest:
    try:
        expected = _expected_local_manifest(archive)
        actual = _local_store().verify(archive.job.project_id, archive.job_id)
        if actual != expected:
            raise ArtifactIntegrityError("The local checkpoint differs from its retained receipt")
        return expected
    except (ArtifactIntegrityError, OSError) as exc:
        raise CheckpointArchiveError("Local checkpoint integrity could not be verified.") from exc


def open_local_checkpoint(archive) -> BinaryIO:
    try:
        expected = _expected_local_manifest(archive)
        return _local_store().open_verified(
            archive.job.project_id, archive.job_id, expected=expected
        )
    except (ArtifactIntegrityError, OSError) as exc:
        raise CheckpointArchiveError("Local checkpoint integrity could not be verified.") from exc
