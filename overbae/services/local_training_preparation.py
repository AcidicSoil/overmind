"""Explicit offline preparation; never queues or launches a training job."""

import gzip
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from modal_shared.decisions import DECISION_OBJECTIVES
from modal_shared.preparation import training_fingerprint, validate_preparation_report
from modal_shared.serving.artifacts import atomic_json, digest_json
from modal_shared.training_data import file_digest
from modal_shared.training_release import data_format_identity
from overbae.modal.model_registry import get_hf_base, get_model_config_any_backend
from overbae.modal.training_type import training_context_length, training_enabled
from overbae.models import Cell
from overbae.services.datasets import rows
from overbae.services.datasets import use as dataset_use
from overbae.services.evaluation_inputs import artifact_lock
from overbae.services.finetuning_policy import validate_requested_context_length
from overbae.services.finetuning_validator import row_to_finetuning_line
from overbae.services.training_contract import dataset_objective
from overbae.services.training_preparation import processor_fingerprint, training_stack

ROOT = Path(__file__).resolve().parents[2]
WORKER = ROOT / "scripts/local_preparation_worker.py"


def _files(directory):
    if not directory.is_dir() or directory.is_symlink():
        raise ValueError("Expected a regular tokenizer or preparation directory")
    result = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError("Snapshot contains a nonregular path")
        if path.is_file():
            result[path.relative_to(directory).as_posix()] = file_digest(path)
    if not result:
        raise ValueError("Snapshot is empty")
    return result


def _environment():
    return {
        "PATH": os.defpath,
        "HOME": str(Path.home()),
        "PYTHONPATH": str(ROOT),
        "PYTHONNOUSERSITE": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "TOKENIZERS_PARALLELISM": "false",
    }


def _run(python, *args, timeout):
    try:
        return subprocess.run(
            [str(python), str(WORKER), *map(str, args)],
            env=_environment(),
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=timeout,
        ).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(
            "Offline CPU preprocessing failed; check the configured runtime and tokenizer"
        ) from exc


def _cell(project_id, cell_id):
    try:
        cell = Cell.objects.select_related("dataset").get(
            pk=cell_id, dataset__project_id=project_id
        )
    except Cell.DoesNotExist as exc:
        raise ValueError("Dataset version is not in this project") from exc
    return dataset_use.check(cell.dataset, "train", cell=cell)


def _config(cell, validation, model, context_length, kind, tokenizer, python):
    catalog = get_model_config_any_backend(model)
    if not catalog or kind not in {"lora", "full"} or not training_enabled(catalog, kind):
        raise ValueError("Choose a supported catalog training configuration")
    validate_requested_context_length(
        context_length, model_max=training_context_length(catalog, kind)
    )
    objective = dataset_objective(cell)
    if objective in DECISION_OBJECTIVES or (
        validation and dataset_objective(validation) != objective
    ):
        raise ValueError("Local CPU preparation currently supports matching chat objectives only")
    snapshot = _files(tokenizer)
    if "tokenizer_config.json" not in snapshot or "tokenizer.json" not in snapshot:
        raise ValueError("A complete local fast tokenizer snapshot is required")
    return {
        "backend": "local",
        "model": model,
        "tokenizer_model": get_hf_base(model),
        "objective": objective,
        "stack": training_stack(model, objective),
        "training_type": kind,
        "context_length": context_length,
        "cell": str(cell.pk),
        "fingerprint": cell.fingerprint,
        "validation_cell": str(validation.pk) if validation else None,
        "validation_fingerprint": validation.fingerprint if validation else None,
        "processor": processor_fingerprint(),
        "data_format": data_format_identity(ROOT),
        "worker_sha256": file_digest(WORKER),
        "training_code": training_fingerprint(ROOT / "overbae/services/sft_assets"),
        "adapter_sha256": file_digest(__file__),
        "tokenizer_files": snapshot,
        "local_runtime": json.loads(_run(python, "probe", timeout=20)),
    }


def _export(cells, target):
    count = 0
    with (
        target.open("wb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed,
    ):
        for cell in cells:
            rows.verify(cell)
            for row in rows.iter_rows(cell):
                compressed.write(
                    (
                        json.dumps(
                            {
                                **row_to_finetuning_line(row),
                                "source_row": row.extra.get("source_row", row.index),
                                "cell": str(cell.pk),
                            }
                        )
                        + "\n"
                    ).encode()
                )
                count += 1
            rows.verify(cell)
    return count


def _read_receipt(destination, config, object_id):
    receipt = json.loads((destination / "receipt.json").read_text())
    if receipt["config"] != config or receipt["object_id"] != object_id:
        raise ValueError("Prepared artifact identity changed")
    files = _files(destination)
    files.pop("receipt.json")
    if files != receipt["files"] or receipt["report"] != json.loads(
        (destination / "report.json").read_text()
    ):
        raise ValueError("Prepared artifact integrity changed")
    return receipt


def verify_local_preparation(project_id, expected: dict) -> Path:
    """Resolve a trusted, previously retained receipt, never a caller-supplied path."""
    from django.conf import settings

    root = Path(settings.OVERMIND_LOCAL_ARTIFACT_ROOT or ".")
    if not root.is_absolute():
        raise ValueError("Configure absolute local storage")
    try:
        config = expected["config"]
        object_id = f"{project_id}/preparations/{digest_json(config)}"
        if expected["object_id"] != object_id or config["backend"] != "local":
            raise ValueError("Prepared artifact does not belong to this project")
        destination = root / object_id
        for directory in (root, root / str(project_id), destination.parent, destination):
            if directory.is_symlink() or not directory.is_dir():
                raise ValueError("Invalid preparation directory")
        actual = _read_receipt(destination, config, object_id)
        if actual != expected or not actual["report"]["ready"] or actual["report"].get("error"):
            raise ValueError("The retained preparation is incompatible or changed")
        if actual["files"].get("tokens.jsonl") != actual["report"]["artifact_sha256"]:
            raise ValueError("Prepared token checksum changed")
        return destination
    except (OSError, KeyError, TypeError) as exc:
        raise ValueError("Prepared artifact cannot be verified") from exc


def prepare_local(
    project_id,
    cell_id,
    model,
    context_length,
    *,
    tokenizer_dir,
    validation_cell_id=None,
    training_type="lora",
):
    from django.conf import settings

    cell = _cell(project_id, cell_id)
    validation = _cell(project_id, validation_cell_id) if validation_cell_id else None
    root = Path(settings.OVERMIND_LOCAL_ARTIFACT_ROOT or ".")
    python = Path(getattr(settings, "OVERMIND_LOCAL_PREPARATION_PYTHON", "") or ".")
    tokenizer = Path(tokenizer_dir)
    if (
        not root.is_absolute()
        or not python.is_absolute()
        or not python.is_file()
        or not tokenizer.is_absolute()
    ):
        raise ValueError("Configure absolute local storage, CPU Python and tokenizer paths")
    config = _config(cell, validation, model, context_length, training_type, tokenizer, python)
    object_id = f"{cell.dataset.project_id}/preparations/{digest_json(config)}"
    destination = root / object_id
    for parent in (root, root / str(cell.dataset.project_id), destination.parent):
        parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if parent.is_symlink() or not parent.is_dir():
            raise ValueError("Invalid preparation directory")
    if destination.is_symlink():
        raise ValueError("Invalid preparation artifact")
    with artifact_lock(destination):
        if destination.exists():
            return _read_receipt(destination, config, object_id)
        with tempfile.TemporaryDirectory(prefix=".prepare-", dir=destination.parent) as temporary:
            work = Path(temporary)
            source, request, output = work / "rows.jsonl.gz", work / "request.json", work / "output"
            cells = [c for c in (cell, validation) if c is not None]
            count = _export(cells, source)
            if count != sum(c.rows for c in cells):
                raise ValueError("Dataset row coverage changed")
            request.write_text(
                json.dumps(
                    {
                        **config,
                        "rows_path": str(source),
                        "rows_sha256": file_digest(source),
                        "tokenizer_directory": str(tokenizer),
                    }
                )
            )
            _run(python, request, output, timeout=300)
            report = validate_preparation_report(json.loads((output / "report.json").read_text()))
            if (
                report.get("error")
                or report.get("rows") != count
                or _files(tokenizer) != config["tokenizer_files"]
            ):
                raise ValueError("Local preparation identity or coverage changed")
            if report["ready"] and (
                file_digest(output / "tokens.jsonl") != report["artifact_sha256"]
            ):
                raise ValueError("Prepared token checksum changed")
            # Shards belong to this attempt, never to a published artifact.
            shutil.rmtree(output / "shards")
            output.chmod(0o700)
            receipt = {
                "object_id": object_id,
                "config": config,
                "report": report,
                "files": _files(output),
            }
            atomic_json(output / "receipt.json", receipt)
            output.rename(destination)
            return receipt
