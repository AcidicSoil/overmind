import os
import sys
from pathlib import Path

import pytest
from conftest import TRAIN_ROWS, frozen_dataset
from factories import make_project, make_user

pytestmark = [pytest.mark.django_db, pytest.mark.covers("model-runtime")]


@pytest.fixture
def local_config(settings, tmp_path):
    project = make_project("Local preparation", member=make_user())
    cell = frozen_dataset(project, TRAIN_ROWS, contract="train").active_cell
    settings.OVERMIND_LOCAL_ARTIFACT_ROOT = str(tmp_path / "artifacts")
    settings.OVERMIND_LOCAL_PREPARATION_PYTHON = sys.executable
    return project, cell


def test_local_preparation_refuses_missing_runtime_and_cross_project(
    local_config, settings, tmp_path
):
    from overbae.services.local_training_preparation import prepare_local

    project, cell = local_config
    other = make_project("Other project", member=make_user())
    with pytest.raises(ValueError):
        prepare_local(other.pk, cell.pk, "Qwen/Qwen3.5-9B", 4096, tokenizer_dir=tmp_path)
    settings.OVERMIND_LOCAL_PREPARATION_PYTHON = ""
    with pytest.raises(ValueError):
        prepare_local(project.pk, cell.pk, "Qwen/Qwen3.5-9B", 4096, tokenizer_dir=tmp_path)


def test_local_preparation_refuses_invalid_tokenizer_snapshot(local_config, tmp_path):
    from overbae.services.local_training_preparation import prepare_local

    project, cell = local_config
    with pytest.raises(ValueError):
        prepare_local(
            project.pk, cell.pk, "Qwen/Qwen3.5-9B", 4096, tokenizer_dir=tmp_path / "missing"
        )
    assert not (tmp_path / "artifacts").exists()


@pytest.fixture
def tokenizer_snapshot(tmp_path, settings):
    import subprocess

    python = os.environ.get("TEST_LOCAL_PREPARATION_PYTHON")
    if not python:
        pytest.skip("Explicit offline CPU tokenizer runtime required")
    settings.OVERMIND_LOCAL_PREPARATION_PYTHON = python
    tokenizer = tmp_path / "tokenizer"
    script = """from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast
import sys
raw = Tokenizer(WordLevel({"[UNK]":0,"<|im_start|>":1,"<|im_end|>":2,"user":3,"assistant":4,"q1":5,"q2":6,"a1":7,"a2":8}, unk_token="[UNK]"))
raw.pre_tokenizer = WhitespaceSplit()
tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]", eos_token="<|im_end|>", additional_special_tokens=["<|im_start|>"])
tok.chat_template = "{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\\n' + (m['content'] if m['content'] is string else m['content'][0]['text']) + '\\n<|im_end|>\\n' }}{% endfor %}"
tok.save_pretrained(sys.argv[1])
"""
    subprocess.run(
        [python, "-c", script, str(tokenizer)],
        check=True,
        timeout=60,
        env={
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "CUDA_VISIBLE_DEVICES": "",
        },
    )
    return tokenizer


def test_offline_preparation_reuses_upstream_tokens_and_preserves_boundaries(
    local_config, tokenizer_snapshot, settings
):
    import json

    from modal_shared.training_data import row_key
    from overbae.services.datasets import rows
    from overbae.services.finetuning_validator import row_to_finetuning_line
    from overbae.services.local_training_preparation import prepare_local

    project, cell = local_config
    validation = frozen_dataset(project, [TRAIN_ROWS[1]], contract="train").active_cell
    result = prepare_local(
        project.pk,
        cell.pk,
        "Qwen/Qwen3.5-9B",
        4096,
        tokenizer_dir=tokenizer_snapshot,
        validation_cell_id=validation.pk,
    )
    assert result["report"]["ready"] is True
    assert result["report"]["rows"] == 3
    assert result["report"]["supervised_tokens"] > 0
    assert result["config"]["validation_cell"] == str(validation.pk)
    directory = Path(settings.OVERMIND_LOCAL_ARTIFACT_ROOT) / result["object_id"]
    assert directory.stat().st_mode & 0o077 == 0
    tokens = [json.loads(line) for line in (directory / "tokens.jsonl").read_text().splitlines()]
    assert [r["key"] for r in tokens] == [
        row_key(row_to_finetuning_line(row))
        for c in (cell, validation)
        for row in rows.iter_rows(c)
    ]
    for row in tokens:
        assert any(label in {7, 8} for label in row["labels"])
        assert all(
            label == -100
            for token, label in zip(row["input_ids"], row["labels"], strict=True)
            if token in {5, 6}
        )
    assert (
        prepare_local(
            project.pk,
            cell.pk,
            "Qwen/Qwen3.5-9B",
            4096,
            tokenizer_dir=tokenizer_snapshot,
            validation_cell_id=validation.pk,
        )
        == result
    )
    (directory / "tokens.jsonl").write_text("corruption")
    with pytest.raises(ValueError):
        prepare_local(
            project.pk,
            cell.pk,
            "Qwen/Qwen3.5-9B",
            4096,
            tokenizer_dir=tokenizer_snapshot,
            validation_cell_id=validation.pk,
        )


def test_over_context_rows_cannot_publish_trainable_tokens(
    local_config, tokenizer_snapshot, settings
):
    from overbae.services.local_training_preparation import prepare_local

    project, _ = local_config
    cell = frozen_dataset(
        project,
        [
            {
                "messages": [
                    {"role": "user", "content": "q1 " * 4100},
                    {"role": "assistant", "content": "a1"},
                ]
            }
        ],
        contract="train",
    ).active_cell
    receipt = prepare_local(
        project.pk, cell.pk, "Qwen/Qwen3.5-9B", 4096, tokenizer_dir=tokenizer_snapshot
    )
    assert receipt["report"]["ready"] is False
    assert receipt["report"]["incompatible_rows"] == 1
    assert receipt["report"]["max_tokens"] > 4096
    directory = Path(settings.OVERMIND_LOCAL_ARTIFACT_ROOT) / receipt["object_id"]
    assert not (directory / "tokens.jsonl").exists()
    assert not (directory / "shards").exists()
    assert not (directory / "tokenizer").exists()
