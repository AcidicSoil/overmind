from __future__ import annotations

import hashlib
import io
import json
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlencode, urlsplit
from zipfile import ZipFile

import pytest
from asgiref.sync import async_to_sync
from botocore.exceptions import ClientError, EndpointConnectionError, NoCredentialsError
from django.test import AsyncClient, Client
from django.utils import timezone
from rest_framework.test import APIClient

from overbae.models import (
    APIToken,
    Dataset,
    DeployedModel,
    FinetuningJob,
    Project,
    ProjectMembership,
    User,
)

pytestmark = pytest.mark.covers("tenancy")


def _job(*, provider="modal", user_id="user-1", job_id="job-1"):
    return SimpleNamespace(
        id=job_id,
        provider=provider,
        triggered_by_id=user_id,
    )


@pytest.fixture
def checkpoint_endpoint(db):
    user = User.objects.create_user(email="weights@example.test", password="test")
    project = Project.objects.create(name="Weights", slug="weights")
    ProjectMembership.objects.create(user=user, project=project)
    dataset = Dataset.objects.create(project=project, name="Training")
    job = FinetuningJob.objects.create(
        project=project, dataset=dataset, triggered_by=user, provider="modal", base_model="org/base"
    )
    deployed = DeployedModel.objects.create(
        project=project, finetuning_job=job, model_id="ft-weights", base_model_id="org/base"
    )
    client = APIClient()
    client.force_authenticate(user=user)
    return client, f"/api/deployed-models/{deployed.id}/checkpoints/", job


@pytest.mark.parametrize("failure", ["access_denied", "transport", "credentials", "signing"])
def test_checkpoint_storage_failures_remain_errors(checkpoint_endpoint, caplog, failure):
    client, url, job = checkpoint_endpoint
    s3 = MagicMock()
    s3.head_object.return_value = {"ContentLength": 2_000_000}
    kwargs = {"return_value": s3}
    if failure == "access_denied":
        s3.head_object.side_effect = ClientError(
            {"Error": {"Code": "AccessDenied", "Message": "private provider detail"}}, "HeadObject"
        )
    elif failure == "transport":
        s3.head_object.side_effect = EndpointConnectionError(endpoint_url="https://s3.example")
    elif failure == "credentials":
        kwargs = {"side_effect": NoCredentialsError()}
    else:
        s3.generate_presigned_url.side_effect = NoCredentialsError()
    with patch("boto3.client", **kwargs):
        response = client.get(url)
    assert response.status_code == 502
    assert "private provider detail" not in response.content.decode()
    assert str(job.id) in caplog.text


def test_checkpoint_listing_rejects_other_project(checkpoint_endpoint):
    client, url, _ = checkpoint_endpoint
    outsider = User.objects.create_user(email="outsider@example.test", password="test")
    client.force_authenticate(user=outsider)
    with patch("boto3.client") as storage:
        response = client.get(url)
    assert response.status_code == 404
    storage.assert_not_called()


@pytest.fixture
def local_checkpoint(checkpoint_endpoint, settings, tmp_path):
    client, url, job = checkpoint_endpoint
    settings.OVERMIND_LOCAL_ARTIFACT_ROOT = str(tmp_path / "weights")
    settings.SECRET_KEY = "test-only-local-checkpoint-signing-secret-0123456789"
    recipe = {"selection": {"cell": "sealed"}, "configuration": {"base_model": job.base_model}}
    fingerprint = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    job.requested_configuration = {**recipe, "fingerprint": fingerprint}
    job.save(update_fields=["requested_configuration"])
    data = io.BytesIO()
    with ZipFile(data, "w") as archive:
        archive.writestr("adapter_model.safetensors", b"fixture weights")
    return client, url, job, fingerprint, data.getvalue()


def publish_local(job, fingerprint, data, *, expected=None):
    from overbae.services.finetuning_checkpoints import publish_local_checkpoint

    return publish_local_checkpoint(
        job.project_id,
        job.pk,
        io.BytesIO(data),
        expected or hashlib.sha256(data).hexdigest(),
        fingerprint,
    )


def download_path(response):
    (file,) = response.json()["files"]
    parsed = urlsplit(file["download_url"])
    assert parsed.scheme in {"http", "https"}
    return parsed.path + (f"?{parsed.query}" if parsed.query else "")


def test_local_checkpoint_uses_existing_download_contract(local_checkpoint):
    client, url, job, fingerprint, data = local_checkpoint
    retained = publish_local(job, fingerprint, data)
    assert retained.sha256 == hashlib.sha256(data).hexdigest()
    assert retained.size_bytes == len(data)
    assert publish_local(job, fingerprint, data).pk == retained.pk
    job.refresh_from_db()
    assert job.provider == "modal" and job.status == "queued"
    metadata = client.get(url)
    assert metadata.status_code == 200
    assert metadata.json()["files"][0]["size_bytes"] == len(data)
    assert "no-store" in metadata["Cache-Control"]
    download = Client().get(download_path(metadata))
    assert download.status_code == 200
    assert "attachment" in download["Content-Disposition"]
    assert "no-store" in download["Cache-Control"]
    assert b"".join(download.streaming_content) == data


def test_local_checkpoint_link_requires_authentication_and_revocation(local_checkpoint):
    client, url, job, fingerprint, data = local_checkpoint
    publish_local(job, fingerprint, data)
    raw, token = APIToken.create_for_user(job.triggered_by, project=job.project)
    authenticated = APIClient()
    authenticated.credentials(HTTP_X_API_KEY=raw)
    link = download_path(authenticated.get(url))
    outsider = User.objects.create_user(email="other-project@example.test", password="test")
    client.force_authenticate(user=outsider)
    assert client.get(url).status_code == 404
    assert APIClient().get(url).status_code in {401, 403}
    assert Client().get(link + "invalid").status_code == 404
    token.is_active = False
    token.save(update_fields=["is_active"])
    assert Client().get(link).status_code == 404


def test_local_checkpoint_link_revoked_with_membership(local_checkpoint):
    client, url, job, fingerprint, data = local_checkpoint
    publish_local(job, fingerprint, data)
    link = download_path(client.get(url))
    ProjectMembership.objects.filter(user=job.triggered_by, project=job.project).delete()
    assert Client().get(link).status_code == 404


def test_local_checkpoint_link_rejects_corruption_even_after_listing(local_checkpoint, settings):
    from pathlib import Path

    client, url, job, fingerprint, data = local_checkpoint
    publish_local(job, fingerprint, data)
    link = download_path(client.get(url))
    target = (
        Path(settings.OVERMIND_LOCAL_ARTIFACT_ROOT)
        / str(job.project_id)
        / str(job.pk)
        / "checkpoint.zip"
    )
    target.write_bytes(b"x" * len(data))
    assert Client().get(link).status_code == 502
    assert client.get(url).status_code == 502


def test_local_checkpoint_pending_intent_never_falls_back_to_modal(local_checkpoint):
    from overbae.services.local_artifacts import ArtifactIntegrityError

    client, url, job, fingerprint, data = local_checkpoint
    with pytest.raises(ArtifactIntegrityError):
        publish_local(job, fingerprint, b"interrupted", expected=hashlib.sha256(data).hexdigest())
    response = client.get(url)
    assert response.status_code == 200 and response.json() == {"files": []}
    retained = publish_local(job, fingerprint, data)
    assert retained.size_bytes == len(data)
    assert b"".join(Client().get(download_path(client.get(url))).streaming_content) == data


def test_local_checkpoint_cannot_rebind_bytes_or_recipe(local_checkpoint):
    from overbae.services.local_artifacts import ArtifactIntegrityError

    client, url, job, fingerprint, data = local_checkpoint
    publish_local(job, fingerprint, data)
    with pytest.raises(ArtifactIntegrityError):
        publish_local(job, fingerprint, b"other bytes")
    job.requested_configuration["configuration"]["base_model"] = "changed"
    job.save(update_fields=["requested_configuration"])
    with pytest.raises(ArtifactIntegrityError):
        publish_local(job, fingerprint, data)
    assert client.get(url).status_code == 502


def test_local_checkpoint_expired_link_is_refused(local_checkpoint):
    from django.core import signing

    client, url, job, fingerprint, data = local_checkpoint
    publish_local(job, fingerprint, data)
    link = download_path(client.get(url))
    # Re-sign the exact claims at an old timestamp without faking the download handler.
    from overbae.api.checkpoint_downloads import LOCAL_DOWNLOAD_SALT

    parsed = urlsplit(link)
    ticket = parse_qs(parsed.query)["ticket"][0]
    claims = signing.loads(ticket, salt=LOCAL_DOWNLOAD_SALT)

    class OldSigner(signing.TimestampSigner):
        def timestamp(self):
            return signing.b62_encode(int((timezone.now() - timedelta(hours=2)).timestamp()))

    old = OldSigner(salt=LOCAL_DOWNLOAD_SALT).sign_object(claims)
    assert Client().get(parsed.path + "?" + urlencode({"ticket": old})).status_code == 404


def test_local_checkpoint_does_not_sign_with_insecure_default(local_checkpoint, settings):
    client, url, job, fingerprint, data = local_checkpoint
    publish_local(job, fingerprint, data)
    link = download_path(client.get(url))
    settings.SECRET_KEY = "django-insecure-public-development-key-0123456789"
    assert client.get(url).status_code == 502
    assert Client().get(link).status_code == 502


def test_local_checkpoint_streams_under_asgi(local_checkpoint):
    client, url, job, fingerprint, data = local_checkpoint
    publish_local(job, fingerprint, data)
    link = download_path(client.get(url))

    async def read():
        response = await AsyncClient().get(link)
        assert response.status_code == 200
        assert response.is_async
        return b"".join([chunk async for chunk in response.streaming_content])

    assert async_to_sync(read)() == data


def test_local_checkpoint_rejects_consistently_rewritten_disk_manifest(local_checkpoint, settings):
    from pathlib import Path

    client, url, job, fingerprint, data = local_checkpoint
    publish_local(job, fingerprint, data)
    link = download_path(client.get(url))
    target = (
        Path(settings.OVERMIND_LOCAL_ARTIFACT_ROOT)
        / str(job.project_id)
        / str(job.pk)
        / "checkpoint.zip"
    )
    changed = b"x" * len(data)
    target.write_bytes(changed)
    marker = target.with_name("manifest.json")
    manifest = json.loads(marker.read_text())
    manifest["sha256"] = hashlib.sha256(changed).hexdigest()
    marker.write_text(json.dumps(manifest))
    assert client.get(url).status_code == 502
    assert Client().get(link).status_code == 502


def test_local_checkpoint_ticket_retains_project_key_scope(local_checkpoint):
    client, url, job, fingerprint, data = local_checkpoint
    publish_local(job, fingerprint, data)
    other = Project.objects.create(name="Other", slug="other")
    ProjectMembership.objects.create(user=job.triggered_by, project=other)
    raw, token = APIToken.create_for_user(job.triggered_by, project=other)
    scoped = APIClient()
    scoped.credentials(HTTP_X_API_KEY=raw)
    assert scoped.get(url).status_code == 404
    raw, token = APIToken.create_for_user(job.triggered_by, project=job.project)
    scoped.credentials(HTTP_X_API_KEY=raw)
    link = download_path(scoped.get(url))
    token.scope = {**token.scope, "resourceIds": [str(other.pk)]}
    token.save(update_fields=["scope"])
    assert Client().get(link).status_code == 404
