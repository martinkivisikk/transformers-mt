#!/bin/bash
#SBATCH --job-name=mt-score
#SBATCH --account=ealloc_ati-1-tran
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-80g:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# sbatch scripts/hpc/score.sbatch [score.py args]   (default: WMT25, fp32 XCOMET-XL = the reported numbers)
# then writes the WMT25 analysis report
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
nvidia-smi --query-gpu=name,memory.total --format=csv
envs/scoring/.venv/bin/python src/score.py "$@"
envs/scoring/.venv/bin/python src/analyze.py   # -> results/analysis.wmt25.md (CPU, seconds)
