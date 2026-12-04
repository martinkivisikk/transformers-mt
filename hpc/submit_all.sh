#!/usr/bin/env bash
# Translate, then score once translation succeeds (afterok dependency). Run from repo root on the login node.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
jid=$(sbatch --parsable hpc/translate.sbatch)
echo "translate job: $jid"
sid=$(sbatch --parsable --dependency=afterok:$jid hpc/score.sbatch "$@")
echo "score job:     $sid (runs after $jid)"
