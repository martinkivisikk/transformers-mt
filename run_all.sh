#!/usr/bin/env bash
# Full pipeline: data -> translations (both models, both test sets) -> scores.
set -euo pipefail
cd "$(dirname "$0")"

uv run python src/prepare_data.py

for m in tower gemma; do
  uv run python src/translate.py --model "$m" --dataset wmt24pp
  uv run python src/translate.py --model "$m" --dataset wmt25
  uv run python src/translate.py --model "$m" --dataset wmt25 --prompt wmt25
done

uv run --project scoring python scoring/score.py "$@"
