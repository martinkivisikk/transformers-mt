#!/usr/bin/env bash
# One fine-tune job per "model:run" pair (in parallel), then ONE score job after all of them succeeded,
# so only one process writes results/. Arguments after "--" go to every finetune.py call.
#   scripts/hpc/submit_finetune.sh tower:tower.all15k qwen:qwen.all15k
#   scripts/hpc/submit_finetune.sh tower:tower.clean1 qwen:qwen.clean1 -- --train data/train/en-et.clean1.jsonl
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs
pairs=() extra=()
while [[ $# -gt 0 ]]; do
  if [[ "$1" == "--" ]]; then shift; extra=("$@"); break; fi
  pairs+=("$1"); shift
done
[[ ${#pairs[@]} -gt 0 ]] || { echo "usage: $0 model:run [model:run ...] [-- finetune.py args]"; exit 1; }
jids=()
for p in "${pairs[@]}"; do
  model="${p%%:*}" run="${p#*:}"
  jid=$(sbatch --parsable --job-name="ft-$run" scripts/hpc/finetune.sbatch --model "$model" --run "$run" "${extra[@]}")
  echo "finetune $model -> checkpoints/$run : job $jid"
  jids+=("$jid")
done
dep=$(IFS=:; echo "${jids[*]}")
sid=$(sbatch --parsable --dependency=afterok:"$dep" scripts/hpc/score.sbatch)
echo "score job $sid (after ${jids[*]})"
