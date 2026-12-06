#!/usr/bin/env bash
# Translate WMT25 with all six baselines, then score once that succeeded. Run from the login node.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs
jid=$(sbatch --parsable scripts/hpc/translate.sbatch)
echo "translate job: $jid"
sid=$(sbatch --parsable --dependency=afterok:"$jid" scripts/hpc/score.sbatch)
echo "score job:     $sid (after $jid)"
