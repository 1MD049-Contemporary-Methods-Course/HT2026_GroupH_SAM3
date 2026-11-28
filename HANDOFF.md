# Handoff — shared pipeline, prompt and occlusion experiments

Status on 2026-11-29. Chinese version: [HANDOFF.zh.md](HANDOFF.zh.md).

## What is done

| Piece | Where | State |
| --- | --- | --- |
| Shared subsets | `$GROUPH/data/subset_ids.json` (102 images, 599 GT), `$GROUPH/data/subset_occ.json` (590 images, 3368 GT) | fixed, seed 0 |
| Inference | `infer/run_sam3.py` (one run), `infer/sweep.py` + `infer/sweep.sbatch` (job arrays) | used for all runs below |
| Evaluation | `evaluation/metrics.py` | Hungarian matching on mask IoU, TP at IoU ≥ 0.5, score ≥ 0.5 |
| Prompt experiment | runs `p0`..`p3` (0–3 positive boxes) on `subset_ids.json` | finished, `results/prompts/` |
| Occlusion experiment | 126 runs on `subset_occ.json` | finished, `results/occlusion/` |

Raw runs (configs, `preds.json` with every instance at score ≥ 0.1, per-run metrics, example images) stay on Pelle under `/proj/uppmax2026-1-299/jimcai/task2/runs/{prompts,occlusion}/` (about 1 GB, readable by the project group). Only the tables and figures are in the repo.

## How to reproduce

From the repo root on Pelle, after `source /proj/uppmax2026-1-299/groupH_sam3/env.sh`:

```bash
mkdir -p /proj/uppmax2026-1-299/$USER/task2/logs
sbatch -J prompts   --array=0-3  infer/sweep.sbatch prompts      # < 1 min per task on an L40S
sbatch -J occlusion --array=0-15 infer/sweep.sbatch occlusion    # ~23 min per task
sbatch analysis/analysis.sbatch                                  # CPU, ~7 min, writes results/
```

Finished runs are skipped, so a failed array task can be resubmitted unchanged. To analyse someone else's runs, edit `RUNS` in `analysis/analysis.sbatch`. Pelle has no GitHub key: edit and commit on your own machine, rsync the code to Pelle, and copy `results/` back.

## Results

### Prompt experiment (`results/prompts/prompt_table.csv`, `prompt_f1.png`)

All categories, score 0.5, IoU 0.5. "Excl. 3" removes the 3 largest GT instances of each image (the boxes the prompts can point at) from both GT and predictions, so every column is scored on the same instances nobody pointed at.

| Positive boxes | P | R | F1 | F1, excl. 3 | Count error (pred − GT) |
| --- | --- | --- | --- | --- | --- |
| 0 (text only) | 0.66 | 0.85 | 0.75 | 0.58 | +1.69 |
| 1 | 0.79 | 0.81 | 0.80 | 0.65 | +0.11 |
| 2 | 0.76 | 0.82 | 0.79 | 0.62 | +0.43 |
| 3 | 0.79 | 0.83 | 0.81 | 0.62 | +0.29 |

- One box helps mainly through precision: text-only over-predicts, worst on sheep (count error +4.3 per image, P 0.55). With one box, sheep P rises to 0.77 and count error drops to +1.0.
- More than one box adds little. On the excluded instances 2–3 boxes are slightly worse than 1, so the extra F1 with all GT comes from the boxed instances themselves.
- Car and person barely change with boxes (F1 0.78–0.82); the gain is concentrated in sheep.

### Occlusion experiment (`results/occlusion/`)

Setup: per image one GT instance of the category (seeded, never the first exemplar) gets an occluder over the left `ratio` of its box at full box height. 4 kinds (black, noise, mosaic 16 px, Gaussian blur r = 8) × ratios {0.1, 0.25, 0.5, 0.75, 0.9} × {text, text + 1 box} × 3 seeds, each paired with an unoccluded baseline that has the same target. Numbers are means over 3 seeds; the sd over seeds is at most 0.035 (error bars in the figures).

Target recall against the visible GT (all categories, text only; baseline 0.82):

| Ratio | black | noise | mosaic | blur |
| --- | --- | --- | --- | --- |
| 0.1 | 0.81 | 0.80 | 0.82 | 0.82 |
| 0.25 | 0.76 | 0.75 | 0.78 | 0.78 |
| 0.5 | 0.66 | 0.63 | 0.67 | 0.65 |
| 0.75 | 0.44 | 0.37 | 0.38 | 0.37 |
| 0.9 | 0.20 | 0.14 | 0.14 | 0.14 |

Findings:

1. **The occluded fraction matters far more than the occluder kind.** Up to 25 % the target is still found at least 91 % as often as unoccluded (relative recall 0.91–0.99). With text only, relative recall is 0.76–0.81 at 50 % and 0.45–0.54 at 75 %. The kinds differ by at most ~0.07 and only at high ratios, where a plain black block is the least harmful.
2. **SAM3 segments only what it sees.** Consistency IoU with the unoccluded mask, measured outside the occluder, stays at 0.92–0.94 at 50 % occlusion: the visible part is segmented the same way. On the full mask it falls almost linearly with the ratio (0.52 at 50 %). So against the original full GT the target is rarely matched beyond 50 % (recall 0.24–0.30 at 50 %, ~0 at 75 % for black, noise and mosaic).
3. **Blur is the exception.** At 75–90 % only blur keeps a full-GT recall above 0.1 (0.12–0.13): the blurred region keeps colour and outline, and SAM3 sometimes includes it in the mask.
4. **A box exemplar does not make the model more robust.** With text + 1 box the unoccluded target recall is lower (0.77 vs 0.82) and it falls faster (relative recall 0.72–0.76 vs 0.76–0.81 at 50 %). The box makes the model more conservative overall (fewer predictions), which also hurts instances that are already partly hidden.
5. **Side effects are small.** Score of a still-found target drops by ~0.1 at 50 % and ~0.25–0.3 at 90 %. Other instances in the image are lost in 1–4 % of cases. Occlusion removes predictions rather than adding false ones (`extra_preds` negative), and targets missed unoccluded but found occluded (`gained_rate`) are at most 8 % of the baseline misses.
6. **Per category** (`results/occlusion/<category>/`): car is the most fragile (relative recall 0.65–0.78 at 50 %), person in between (0.73–0.83), sheep the most robust, but sheep has only 34 images, so its curves are noisy.

## Caveats

- **Visible vs full GT.** The main recall uses the GT with the occluder subtracted (did SAM3 find what is left). The full-GT variant (`*_full_gt`, `metrics_excl*_fullgt.json`) asks for amodal completion, which SAM3 is not designed for. Say which one a number is.
- **Hidden targets.** At 75 % and 90 % the occluder sometimes covers the whole visible GT (on average 0.3 and 3.7 of 590 images). These are counted in `n_hidden` and left out of target recall and consistency.
- **Occluder shape.** Always a left strip of the box at full height, so "50 %" is half the box width, not half the object's pixels. Thin or irregular objects lose less than the ratio suggests.
- **Unbalanced occlusion subset.** person 300, car 256, sheep 34 images (sheep runs out of qualifying COCO images). The "all" curves are dominated by person and car.
- **Single threshold.** Everything is at score 0.5, IoU 0.5. `preds.json` keeps scores ≥ 0.1, so other thresholds can be evaluated offline without new inference.

## Open directions

Both reuse the existing runs; no new inference is needed for ② and only a little for ③.

**② Confidence threshold and counting (no owner yet).**
- Sweep the score threshold 0.1–0.9 on `runs/prompts/p*/preds.json` with `evaluation.metrics --score-thr`; plot P/R and count error against the threshold.
- Look at the extra predictions in text-only sheep: duplicates (high IoU with a TP) or small fragments? Try IoU-based deduplication and a minimum area filter and report how much count error drops.

**③ Better prompts (no owner yet).** Positive box count (1/2/3) is done above. Still open:
- Negative boxes: put one on a clear false positive from `p0`/`p1` and check whether similar false positives disappear (`--neg-boxes neg.json`, format in README).
- Text wording: `--text-override person=people`, `sheep=a sheep`, etc.

Possible extensions of the occlusion study: other occluder shapes (centre, top strip, random blobs), occluding the exemplar instance itself, or real occlusion from COCO's overlapping instances.
