# Sheep confidence-threshold experiment

Offline re-evaluation of the group's text-only SAM 3 predictions on 34 COCO val2017 images containing 225 annotated sheep. We evaluated confidence thresholds 0.1 through 0.9 with and without greedy mask deduplication (IoU at least 0.8). The shared evaluator matched masks at IoU 0.5.

| Setting | False positives | Missed sheep | Recall | Counting MAE |
|---|---:|---:|---:|---:|
| 0.5 | 167 | 21 | 90.7% | 4.41 |
| 0.6 | 112 | 24 | 89.3% | 2.94 |
| 0.7 | 67 | 39 | 82.7% | 2.18 |
| 0.8 | 39 | 65 | 71.1% | 2.65 |
| 0.5 + deduplication | 161 | 21 | 90.7% | 4.24 |

The lowest counting MAE among the tested thresholds was at 0.7. At threshold 0.5, deduplication removed six false positives and left recall unchanged. These results describe this subset.

## Reproduce on Pelle

From the repository root, run:

```bash
sbatch sheep_threshold.sbatch
```

The job uses the group's saved p0 predictions and writes the CSV and plot under `results/sheep_threshold`. The included [CSV](threshold_results.csv) and [plot](threshold_comparison.png) are the outputs of Pelle job 8094856.
