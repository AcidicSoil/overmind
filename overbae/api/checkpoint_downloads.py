import logging
from urllib.parse import urlencode

from django.conf import settings
from django.core import signing
from django.core.handlers.asgi import ASGIRequest
from django.http import FileResponse, Http404, HttpResponse
from django.urls import reverse
from django.utils import timezone
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_GET

from overbae.api.authentication import ip_allowed
from overbae.api.streaming import AsyncStream
from overbae.models import APIToken, DeployedModel, ProjectMembership
from overbae.services.finetuning_checkpoints import (
    CheckpointArchiveError,
    get_checkpoint_download_url,
    local_checkpoint_archive,
    open_local_checkpoint,
    verified_local_manifest,
)

logger = logging.getLogger(__name__)
LOCAL_DOWNLOAD_SALT = "local-checkpoint-download"
LOCAL_DOWNLOAD_MAX_AGE = 3600


def _download_signer():
    key = settings.SECRET_KEY
    if len(key) < 32 or key.startswith("django-insecure-"):
        raise CheckpointArchiveError("Local checkpoint download signing is not configured.")
    return signing.TimestampSigner(key=key, salt=LOCAL_DOWNLOAD_SALT, fallback_keys=[])


def checkpoint_file(request, deployment):
    job = deployment.finetuning_job
    if job.project_id != deployment.project_id:
        raise Http404
    archive = local_checkpoint_archive(job)
    if archive is None:
        return get_checkpoint_download_url(job)
    if archive.size_bytes is None:
        return None
    if (
        not request.user.is_active
        or not ProjectMembership.objects.filter(
            project_id=deployment.project_id, project__is_active=True, user=request.user
        ).exists()
    ):
        raise Http404
    manifest = verified_local_manifest(archive)
    claims = {
        "project": str(deployment.project_id),
        "deployment": str(deployment.pk),
        "job": str(job.pk),
        "user": str(request.user.pk),
        "key": str(request.auth.pk) if isinstance(request.auth, APIToken) else None,
        "sha256": manifest.sha256,
        "recipe": archive.recipe_fingerprint,
    }
    ticket = _download_signer().sign_object(claims)
    path = reverse("local-checkpoint-download") + "?" + urlencode({"ticket": ticket})
    return {
        "name": "checkpoint.zip",
        "size_bytes": manifest.size_bytes,
        "download_url": request.build_absolute_uri(path),
    }


def _authorized_archive(request):
    try:
        claims = _download_signer().unsign_object(
            request.GET.get("ticket", ""), max_age=LOCAL_DOWNLOAD_MAX_AGE
        )
        deployment = DeployedModel.objects.select_related("finetuning_job").get(
            pk=claims["deployment"],
            project_id=claims["project"],
            finetuning_job_id=claims["job"],
            finetuning_job__project_id=claims["project"],
            project__is_active=True,
        )
        if not ProjectMembership.objects.filter(
            project_id=claims["project"], user_id=claims["user"], user__is_active=True
        ).exists():
            raise Http404
        if claims["key"]:
            token = APIToken.objects.get(pk=claims["key"], user_id=claims["user"], is_active=True)
            if (
                (token.expires_at and token.expires_at <= timezone.now())
                or deployment.project_id not in token.allowed_project_ids()
                or not ip_allowed(token, request.META.get("REMOTE_ADDR"))
            ):
                raise Http404
        archive = local_checkpoint_archive(deployment.finetuning_job)
        if (
            archive is None
            or archive.size_bytes is None
            or archive.sha256 != claims["sha256"]
            or archive.recipe_fingerprint != claims["recipe"]
        ):
            raise Http404
        return archive
    except (
        signing.BadSignature,
        DeployedModel.DoesNotExist,
        APIToken.DoesNotExist,
        KeyError,
        ValueError,
        TypeError,
    ) as exc:
        raise Http404 from exc


@never_cache
@require_GET
def local_checkpoint_download(request):
    try:
        archive = _authorized_archive(request)
        stream = open_local_checkpoint(archive)
    except Http404:
        return HttpResponse(status=404)
    except CheckpointArchiveError:
        logger.warning("Local checkpoint download is unavailable")
        return HttpResponse("Checkpoint download is unavailable.", status=502)
    response = FileResponse(
        stream, as_attachment=True, filename="checkpoint.zip", content_type="application/zip"
    )
    if isinstance(request, ASGIRequest):
        response.streaming_content = AsyncStream(response.streaming_content)
    response["Referrer-Policy"] = "no-referrer"
    return response
