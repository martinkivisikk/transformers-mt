#!/usr/bin/env bash
# One-time setup on the Rocket LOGIN node (needs internet; no GPU work). Builds both envs from the
# lockfiles with CUDA 13 torch (A100 / H200 / B200; not V100), so everyone gets identical package versions.
set -euo pipefail
cd "$(dirname "$0")/../.."
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
uv sync --locked --extra cuda                            # -> .venv          (translate, finetune)
uv sync --locked --extra cuda --project envs/scoring     # -> envs/scoring/.venv (score)
.venv/bin/python -c "import torch, transformers; print('main ok', torch.__version__, transformers.__version__)"
envs/scoring/.venv/bin/python -c "import torch, comet; print('scoring ok', torch.__version__)"
