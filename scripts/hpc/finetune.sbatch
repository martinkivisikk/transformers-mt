#!/bin/bash
#SBATCH --job-name=mt-finetune
#SBATCH --account=ealloc_ati-1-tran
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-80g:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# LoRA fine-tune with the protocol defaults, then translate WMT25 (score afterwards with score.sbatch).
# sbatch scripts/hpc/finetune.sbatch --model qwen --run qwen.all15k [--train data/train/<file>.jsonl]
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=name,memory.total --format=csv
model="" run=""
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  case "${args[i]}" in
    --model) model="${args[i+1]}" ;;
    --run) run="${args[i+1]}" ;;
  esac
done
[[ -n "$model" && -n "$run" ]] || { echo "need --model and --run"; exit 1; }
.venv/bin/python src/finetune.py "$@"
.venv/bin/python src/translate.py --model "$model" --adapter "checkpoints/$run" --dataset wmt25
