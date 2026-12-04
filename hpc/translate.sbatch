#!/bin/bash
#SBATCH --job-name=mt-translate
#SBATCH --account=ealloc_ati-1-tran
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-80g:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# Usage: sbatch hpc/translate.sbatch                       -> WMT25: tower+gemma x simple+wmt25 prompts (resumable)
#        sbatch hpc/translate.sbatch --model tower --dataset wmt24pp --limit 20   -> one run
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
PY=.venv-hpc/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv

if [ $# -gt 0 ]; then
  $PY src/translate.py "$@"
else
  for m in tower gemma; do
    for pr in simple wmt25; do
      $PY src/translate.py --model "$m" --dataset wmt25 --prompt "$pr"
    done
  done
fi
