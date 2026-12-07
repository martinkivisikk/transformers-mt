#!/bin/bash
#SBATCH --job-name=qwen38-repo-wmt25
#SBATCH --account=ealloc_ati-1-tran
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-80g:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
set -eo pipefail
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$HOME/mt_project/envs/mt_judge"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
nvidia-smi
python -u run_judge.py pilot
python -u run_judge.py human
python -u run_judge.py full

