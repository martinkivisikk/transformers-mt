#!/usr/bin/env bash
# One-time setup on the Rocket LOGIN node (needs internet; no GPU work here).
# Builds CUDA versions of the two envs (the local pyproject pins ROCm wheels, so no `uv sync` here).
# Package versions are frozen from the local envs (hpc/requirements-*.txt) so results match.
# Re-running rebuilds both envs from scratch.
set -euo pipefail
cd "$(dirname "$0")/.."
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu130}   # CUDA 13 -> A100/H200/B200 (NOT V100)
TORCH_VER=${TORCH_VER:-2.14.1}

command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }

# main (generation) env
uv venv --clear --python 3.12 .venv-hpc
uv pip install -p .venv-hpc "torch==$TORCH_VER" --index-url "$TORCH_INDEX"
uv pip install -p .venv-hpc -r hpc/requirements-main.txt

# scoring env (COMET pins transformers<5 / numpy<2)
uv venv --clear --python 3.12 scoring/.venv-hpc
uv pip install -p scoring/.venv-hpc "torch==$TORCH_VER" --index-url "$TORCH_INDEX"
uv pip install -p scoring/.venv-hpc -r hpc/requirements-scoring.txt

.venv-hpc/bin/python -c "import torch, transformers; print('main ok', torch.__version__, torch.version.cuda, transformers.__version__)"
scoring/.venv-hpc/bin/python -c "import torch, comet; print('scoring ok', torch.__version__)"
