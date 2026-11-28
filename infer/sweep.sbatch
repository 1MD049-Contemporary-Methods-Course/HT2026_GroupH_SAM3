#!/bin/bash
# Run an experiment plan from infer/sweep.py as a job array. Submit from the repo root:
#   mkdir -p /proj/uppmax2026-1-299/$USER/task2/logs
#   sbatch -J prompts   --array=0-3  infer/sweep.sbatch prompts
#   sbatch -J occlusion --array=0-15 infer/sweep.sbatch occlusion
# Runs go to /proj/uppmax2026-1-299/$USER/task2/runs/<job name>/<run name>/.
# Resubmitting skips finished runs.
#SBATCH -A uppmax2026-1-299
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 2:00:00
#SBATCH --output=/proj/uppmax2026-1-299/%u/task2/logs/%x_%A_%a.out
#SBATCH --mail-type=END,FAIL
set -euo pipefail
PLAN=$1; shift
source /proj/uppmax2026-1-299/groupH_sam3/env.sh
cd "$SLURM_SUBMIT_DIR"
python -u -m infer.sweep --plan "$PLAN" --sweep-dir "/proj/uppmax2026-1-299/$USER/task2/runs/$SLURM_JOB_NAME" "$@"
