#!/usr/bin/env bash
# Download the pinned model revisions on the LOGIN node, so GPU jobs can run offline (HF_HUB_OFFLINE=1).
# Run `.venv/bin/hf auth login` first and accept the licences of the gated models on the HF website
# (google/gemma-4-E2B-it, meta-llama/Llama-3.2-3B-Instruct, Unbabel/XCOMET-XL).
set -euo pipefail
cd "$(dirname "$0")/../.."
.venv/bin/python - <<'PY'
import sys; sys.path.insert(0, "src")
from huggingface_hub import snapshot_download
from common import MODELS
for repo, rev in MODELS.values():
    print(repo, rev); snapshot_download(repo, revision=rev, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.model", "*.txt"])
print("Unbabel/XCOMET-XL"); snapshot_download("Unbabel/XCOMET-XL", revision="6a123c5e8e6dccab25e5fcffa3c8b417abadb462")
# XCOMET-XL builds its encoder from xlm-roberta-xl's config/tokenizer (weights not needed)
snapshot_download("facebook/xlm-roberta-xl", allow_patterns=["config.json", "sentencepiece.bpe.model",
                  "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json"])
PY
