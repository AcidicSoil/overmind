"""Publish exact, job-bound token selections without dispatching training."""

import json
import tempfile
from pathlib import Path

from django.conf import settings
from django.db import transaction

from modal_shared.serving.artifacts import atomic_json, digest_json
from modal_shared.training_data import file_digest, materialize_files, write_selection
from overbae.models import FinetuningJob
from overbae.services.datasets import rows
from overbae.services.datasets import use as dataset_use
from overbae.services.evaluation_inputs import artifact_lock
from overbae.services.local_training_preparation import verify_local_preparation
from overbae.services.training_contract import selection_record, verified_recipe_fingerprint
from overbae.services.training_files import resolve_train_val_paths, validate_training_jsonl


def _job(project_id, job_id, *, lock=False):
    query = FinetuningJob.objects.select_related("cell__dataset", "validation_cell__dataset")
    if lock:
        query = query.select_for_update(of=("self",))
    try:
        job = query.get(project_id=project_id, pk=job_id)
    except FinetuningJob.DoesNotExist as exc:
        raise ValueError("Training job is not in this project") from exc
    if job.status != FinetuningJob.Status.AWAITING_LAUNCH or job.remote_job_id:
        raise ValueError("Choose a training job awaiting launch")
    return job


def _pinned_cells(job):
    if job.cell is None or job.cell.dataset_id != job.dataset_id:
        raise ValueError("Training job has no matching pinned cell")
    for cell in (job.cell, job.validation_cell):
        if cell is not None:
            if cell.dataset.project_id != job.project_id:
                raise ValueError("Training cell belongs to another project")
            dataset_use.check(cell.dataset, "train", cell=cell)
    if job.validation_cell and job.validation_cell.dataset_id != job.validation_dataset_id:
        raise ValueError("Training job has no matching pinned validation cell")
    return job.cell, job.validation_cell if job.validation_enabled else None


def _binding(job, preparation):
    recipe = job.requested_configuration
    fingerprint = verified_recipe_fingerprint(recipe)
    cell, validation = _pinned_cells(job)
    selection = selection_record(
        cell,
        validation_cell=job.validation_cell,
        validation_enabled=job.validation_enabled,
        validation_split_ratio=job.validation_split_ratio,
        split_method=job.split_method,
    )
    keys = [
        key
        for key in selection
        if key.startswith(("train_", "validation_")) or key == "split_method"
    ]
    if any(recipe.get("selection", {}).get(key) != selection[key] for key in keys):
        raise ValueError("Training job's saved selection changed")
    saved = recipe.get("configuration", {})
    if (
        saved.get("base_model") != job.base_model
        or saved.get("hyperparameters") != job.hyperparameters
    ):
        raise ValueError("Training job's saved configuration changed")
    hp = job.hyperparameters
    expected = {
        "cell": str(cell.pk),
        "fingerprint": cell.fingerprint,
        "validation_cell": str(validation.pk) if validation else None,
        "validation_fingerprint": validation.fingerprint if validation else None,
        "model": job.base_model,
        "context_length": hp.get("context_length"),
        "objective": recipe.get("contract", {}).get("objective"),
        "training_type": str((hp.get("training_type") or {}).get("type") or "Lora").lower(),
    }
    if any(preparation["config"].get(key) != value for key, value in expected.items()):
        raise ValueError("Preparation does not match the pinned training recipe")
    if preparation["report"].get("rows") != cell.rows + (validation.rows if validation else 0):
        raise ValueError("Preparation does not cover the pinned rows")
    return {
        "object_id": f"{job.project_id}/selections/{job.pk}",
        "recipe_fingerprint": fingerprint,
        "preparation_sha256": digest_json(preparation),
        "version": 1,
    }


def _file_hashes(directory):
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Invalid selection directory")
    result = {}
    for path in directory.iterdir():
        if path.is_symlink() or not path.is_file():
            raise ValueError("Invalid selection file")
        if path.name != "receipt.json":
            result[path.name] = file_digest(path)
    return result


def _read_selection(destination, binding):
    try:
        files = _file_hashes(destination)
        receipt = json.loads((destination / "receipt.json").read_text())
        if (
            any(receipt[key] != value for key, value in binding.items())
            or receipt["files"] != files
        ):
            raise ValueError("The retained training selection changed")
        return receipt
    except (OSError, KeyError, TypeError) as exc:
        raise ValueError("Training selection cannot be verified") from exc


def _materialize(job, preparation, tokens, work):
    output = work / "output"
    output.mkdir(mode=0o700)
    train, validation, _, meta = resolve_train_val_paths(job, True, directory=work)
    specs = {}
    selections = []
    for name, path in (("data", train), ("val", validation)):
        if path is None:
            continue
        validate_training_jsonl(path)
        keys = output / f"{name}.keys"
        spec = write_selection(path, keys)
        specs[name] = spec
        selections.append((keys, output / f"{name}.jsonl", spec))
    if sum(spec["rows"] for spec in specs.values()) != preparation["report"]["rows"]:
        raise ValueError("Selected rows do not cover the preparation")
    materialize_files(tokens, preparation["report"]["artifact_sha256"], selections)
    for cell in (job.cell, job.validation_cell if job.validation_enabled else None):
        if cell is not None:
            rows.verify(cell)
    return output, specs, meta


def materialize_local(project_id, job_id, preparation: dict) -> dict:
    job = _job(project_id, job_id)
    prepared = verify_local_preparation(job.project_id, preparation)
    binding = _binding(job, preparation)
    root = Path(settings.OVERMIND_LOCAL_ARTIFACT_ROOT)
    destination = root / binding["object_id"]
    destination.parent.mkdir(mode=0o700, exist_ok=True)
    if destination.parent.is_symlink() or destination.is_symlink():
        raise ValueError("Invalid selection directory")
    with artifact_lock(destination):
        if destination.exists():
            return _read_selection(destination, binding)
        with tempfile.TemporaryDirectory(prefix=".select-", dir=destination.parent) as temporary:
            output, specs, meta = _materialize(
                job, preparation, prepared / "tokens.jsonl", Path(temporary)
            )
            receipt = {**binding, "selections": specs, "split": meta, "files": _file_hashes(output)}
            atomic_json(output / "receipt.json", receipt)
            with transaction.atomic():
                current = _job(project_id, job_id, lock=True)
                if _binding(current, preparation) != binding:
                    raise ValueError("Training recipe changed during materialization")
                output.rename(destination)
            return receipt
