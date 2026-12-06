#!/usr/bin/env bash
# Quick local check that models load and produce clean Estonian (no preamble, no <think>, no chat junk):
# translates the first N WMT25 chunks per model into logs/smoke/<model>.jsonl and prints the outputs.
# One model at a time (never run GPU jobs in parallel). Needs a GPU with >= 12 GB for the 3B model.
#   scripts/smoke_test.sh                 # all six models, N=3
#   N=5 scripts/smoke_test.sh qwen llama  # selected models
set -euo pipefail
cd "$(dirname "$0")/.."
N=${N:-3}
models=("$@"); [[ ${#models[@]} -gt 0 ]] || models=(tower gemma eurollm apertus llama qwen)
mkdir -p logs/smoke
for m in "${models[@]}"; do
  out=logs/smoke/$m.jsonl
  rm -f "$out"
  .venv/bin/python src/translate.py --model "$m" --dataset wmt25 --limit "$N" --batch-size "$N" --out "$out" \
    > "logs/smoke/$m.log" 2>&1 || { echo "!! $m failed, see logs/smoke/$m.log"; continue; }
  echo "=================== $m"
  .venv/bin/python -c "
import json, sys
for r in map(json.loads, open(sys.argv[1], encoding='utf-8')):
    print(f\"--- {r['id']}  tokens={r['n_tokens']} hit_max={r['hit_max']}\")
    print(r['hyp'][:600])
" "$out"
done
