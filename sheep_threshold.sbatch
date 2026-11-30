#!/bin/bash
#SBATCH -A uppmax2026-1-299
#SBATCH -p haswell
#SBATCH -c 1
#SBATCH -t 00:20:00
#SBATCH -J sheep-threshold
set -eo pipefail
source /proj/uppmax2026-1-299/groupH_sam3/env.sh
cd "$SLURM_SUBMIT_DIR"
python -u sam3_threshold_experiment.py --preds /proj/uppmax2026-1-299/jimcai/task2/runs/prompts/p0/preds.json --out results/sheep_threshold
