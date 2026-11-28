#!/bin/bash
# Offline analysis of both sweeps on a CPU node. Submit from the repo root after the arrays finish:
#   sbatch analysis/analysis.sbatch
# Writes results/prompts/ and results/occlusion/ (CSV + PNG) in the repo.
#SBATCH -A uppmax2026-1-299
#SBATCH -p haswell
#SBATCH -c 8
#SBATCH -t 3:00:00
#SBATCH -J analysis
#SBATCH --output=/proj/uppmax2026-1-299/%u/task2/logs/%x_%j.out
#SBATCH --mail-type=END,FAIL
set -euo pipefail
source /proj/uppmax2026-1-299/groupH_sam3/env.sh
cd "$SLURM_SUBMIT_DIR"
RUNS=/proj/uppmax2026-1-299/$USER/task2/runs

python -u -m analysis.prompt_table --sweep-dir "$RUNS/prompts" --out-dir results/prompts
python -u -m analysis.consistency --sweep-dir "$RUNS/occlusion" --out-dir results/occlusion
for cat in all person car sheep; do
    out=results/occlusion; [ "$cat" = all ] || out=results/occlusion/$cat
    python -u -m analysis.plot_occlusion --summary results/occlusion/summary.csv --out-dir "$out" --category "$cat"
done
