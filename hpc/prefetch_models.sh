#!/usr/bin/env bash
# Download all HF models on the LOGIN node, so GPU jobs can run with HF_HUB_OFFLINE=1
# (compute-node internet access is not guaranteed). Run `hf auth login` first (Gemma + XCOMET are gated).
set -euo pipefail
cd "$(dirname "$0")/.."
HF=.venv-hpc/bin/hf
$HF download Unbabel/Tower-Plus-2B
$HF download google/gemma-4-E2B-it
$HF download Unbabel/XCOMET-XL
# XCOMET-XL builds its encoder from xlm-roberta-xl's config/tokenizer (weights not needed)
$HF download facebook/xlm-roberta-xl config.json sentencepiece.bpe.model special_tokens_map.json tokenizer.json tokenizer_config.json
