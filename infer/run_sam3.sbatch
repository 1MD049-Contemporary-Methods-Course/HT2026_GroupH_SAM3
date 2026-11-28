#!/bin/bash
# Run one SAM3 prompt setting on the shared subset and evaluate it.
# Submit from the repo root; the job name is the run name:
#   mkdir -p /proj/uppmax2026-1-299/$USER/task2/logs
#   sbatch -J text infer/run_sam3.sbatch --n-pos 0
#   sbatch -J box2 infer/run_sam3.sbatch --n-pos 2
# Results: /proj/uppmax2026-1-299/$USER/task2/runs/<job name>/
#SBATCH -A uppmax2026-1-299
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 0:30:00
#SBATCH --output=/proj/uppmax2026-1-299/%u/task2/logs/%x_%j.out
#SBATCH --mail-type=END,FAIL
set -euo pipefail
source /proj/uppmax2026-1-299/groupH_sam3/env.sh
cd "$SLURM_SUBMIT_DIR"
python -u -m infer.run_sam3 --run-dir "/proj/uppmax2026-1-299/$USER/task2/runs/$SLURM_JOB_NAME" "$@"
