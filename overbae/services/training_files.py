"""Shared export and validation of the exact training and validation rows."""

from __future__ import annotations

import json
import tempfile
from itertools import chain
from typing import Any


def _training_line(row) -> str:
    from overbae.services.finetuning_validator import row_to_finetuning_line

    return json.dumps(row_to_finetuning_line(row))


def _write_rows(rows, *, prefix: str, directory=None) -> tuple[str, int]:
    """Rows → a temp JSONL the runner uploads; the caller unlinks it."""
    written = 0
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".jsonl", prefix=prefix, encoding="utf-8", delete=False, dir=directory
    ) as f:
        path = f.name
        for row in rows:
            f.write(_training_line(row) + "\n")
            written += 1
    return path, written


def _build_training_jsonl(version, *, directory=None) -> tuple[str, int]:
    from overbae.services.datasets import rows as row_store

    row_store.verify(version)
    return _write_rows(row_store.iter_rows(version), prefix="ft-train-", directory=directory)


def resolve_train_val_paths(
    job, supports_validation: bool, *, directory=None
) -> tuple[str, str | None, int, dict]:
    """Returns ``(training_path, validation_path | None, num_train_rows, event_metadata)``."""
    from overbae.services.datasets import lineage
    from overbae.services.datasets import rows as row_store
    from overbae.services.finetuning_split import split_datapoint_ids

    meta: dict[str, Any] = {
        "train_examples": 0,
        "val_examples": 0,
        "validation_mode": "off",
        "split_method": job.split_method,
        "split_warnings": [],
    }
    version = job.cell
    if version is None:
        raise RuntimeError("This job has no pinned version.")

    if not supports_validation or not job.validation_enabled:
        training_path, num_train = _build_training_jsonl(version, directory=directory)
        meta["train_examples"] = num_train
        return training_path, None, num_train, meta

    if job.validation_cell_id:
        training_path, num_train = _build_training_jsonl(version, directory=directory)
        row_store.verify(job.validation_cell)
        validation_path, num_val = _write_rows(
            row_store.iter_rows(job.validation_cell), prefix="ft-val-", directory=directory
        )
        meta.update(
            {"train_examples": num_train, "val_examples": num_val, "validation_mode": "separate"}
        )
        return training_path, validation_path, num_train, meta

    row_store.verify(version)
    train_ids, val_ids, warnings = split_datapoint_ids(
        row_store.iter_rows(version),
        job.validation_split_ratio,
        method=job.split_method,
        group_by=version.dataset.source_spec.get("split", {}).get("group_by", []),
        stratify_by=version.dataset.source_spec.get("split", {}).get("stratify_by"),
        lineage=(keys for _, keys in lineage.read(version)),
    )
    train_ids, val_ids = set(train_ids), set(val_ids)
    training_path, num_train = _write_rows(
        (row for row in row_store.iter_rows(version) if row.id in train_ids),
        prefix="ft-train-",
        directory=directory,
    )
    validation_path, num_val = _write_rows(
        (row for row in row_store.iter_rows(version) if row.id in val_ids),
        prefix="ft-val-",
        directory=directory,
    )
    meta.update(
        {
            "train_examples": num_train,
            "val_examples": num_val,
            "validation_mode": "split",
            "split_warnings": warnings,
        }
    )
    return training_path, validation_path, num_train, meta


def validate_training_jsonl(jsonl_path: str) -> None:
    from overbae.services.finetuning_validator import validate_decision_rows, validate_rows

    with open(jsonl_path, encoding="utf-8") as source:
        rows = (json.loads(line) for line in source if line.strip())
        first = next(rows, None)
        selected = chain([first], rows) if first is not None else iter(())
        result = (
            validate_decision_rows(selected)
            if isinstance(first, dict) and "decision" in first
            else validate_rows(list(selected))
        )
    if not result.valid:
        raise RuntimeError("; ".join(result.errors) or "Dataset failed validation.")
