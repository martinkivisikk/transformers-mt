#!/bin/bash
#SBATCH --job-name=mt-translate
#SBATCH --account=ealloc_ati-1-tran
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-80g:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# sbatch scripts/hpc/translate.sbatch                          -> all six baselines on WMT25 (resumable)
# sbatch scripts/hpc/translate.sbatch --model qwen --dataset wmt24pp   -> one run (translate.py args)
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
nvidia-smi --query-gpu=name,memory.total --format=csv
if [[ $# -gt 0 ]]; then
  .venv/bin/python src/translate.py "$@"
else
  for m in tower gemma eurollm apertus llama qwen; do
    .venv/bin/python src/translate.py --model "$m" --dataset wmt25
  done
fi
