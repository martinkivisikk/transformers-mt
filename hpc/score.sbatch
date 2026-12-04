#!/bin/bash
#SBATCH --job-name=mt-score
#SBATCH --account=ealloc_ati-1-tran
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-80g:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# Usage: sbatch hpc/score.sbatch [score.py args]   (defaults to WMT25 only, fp32 XCOMET-XL)
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
nvidia-smi --query-gpu=name,memory.total --format=csv
scoring/.venv-hpc/bin/python scoring/score.py --datasets wmt25 "$@"
