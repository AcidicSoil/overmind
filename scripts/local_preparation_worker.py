"""Offline CPU adapter around the same preprocessing used by Modal."""

import importlib.metadata
import json
import sys
from pathlib import Path


def runtime_identity():
    versions = {}
    for name in ("transformers", "tokenizers", "huggingface-hub", "jinja2", "trl", "torch"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    if not versions["transformers"] or not versions["tokenizers"]:
        raise RuntimeError("CPU tokenizer dependencies are missing")
    return {"python": sys.version, "packages": versions}


if __name__ == "__main__":
    if sys.argv[1] == "probe":
        print(json.dumps(runtime_identity(), sort_keys=True))
        sys.exit(0)
    request, output = Path(sys.argv[1]), Path(sys.argv[2])
    payload = json.loads(request.read_text())
    if runtime_identity() != payload["local_runtime"]:
        raise RuntimeError("Local tokenizer runtime changed")
    assets = Path(__file__).resolve().parents[1] / "overbae/services/sft_assets"
    # Do not allow pretok's development-checkout discovery to pick unpinned TRL code.
    if (Path("/tmp/trl-check") / "trl/chat_template_utils.py").exists() or (
        assets / "trl_src"
    ).exists():
        raise RuntimeError("Unpinned TRL source checkout present")
    sys.path.insert(0, str(assets))
    from preprocess import run
    from pretok import pretok_row
    from transformers import AutoTokenizer

    def load_tokenizer(_model, **_kwargs):
        return AutoTokenizer.from_pretrained(
            payload["tokenizer_directory"], local_files_only=True, trust_remote_code=False
        )

    run(request, output, load_tokenizer, pretok_row)
