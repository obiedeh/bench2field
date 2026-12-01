#!/usr/bin/env bash
# One bootstrap seed per array task: seed = SLURM_ARRAY_TASK_ID.
#
#   sbatch --array=0-7 --export=ALL,B2F_REPO=~/github/bench2field,B2F_OUT=<dir> bootstrap_array.sbatch
#
# --requeue lets `scontrol requeue` (or a node failure) put a running task back
# in the queue; the task then resumes from its checkpoint in $B2F_OUT.
#SBATCH --job-name=b2f-bootstrap
#SBATCH --partition=eval
#SBATCH --cpus-per-task=1
#SBATCH --mem=1500M
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=%x_%A_%a.out
set -euo pipefail
: "${B2F_REPO:?set B2F_REPO to the repository root}"
: "${B2F_OUT:?set B2F_OUT to the output directory}"
exec "$B2F_REPO/.venv/bin/python" "$B2F_REPO/case_studies/09_single_node_slurm/bootstrap_ap.py" \
  --seed "$SLURM_ARRAY_TASK_ID" --resamples "${B2F_RESAMPLES:-200}" --out-dir "$B2F_OUT"
