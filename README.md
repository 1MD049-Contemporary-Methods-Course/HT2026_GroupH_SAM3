# HT2026 Group H — SAM3

Task 2 of 1MD049 Contemporary Methods in Visual Data Processing (Uppsala University, HT2026).

Zero-shot evaluation of Meta's SAM3 on COCO val2017 subsets: text-only prompts versus text plus 1–3 positive box exemplars (including instance counting), and robustness to synthetic occlusion.

## Layout

| Path | Content |
| --- | --- |
| `data/` | Subset selection (`subset.py`) |
| `evaluation/` | Matching and metrics (`metrics.py`) |
| `infer/` | SAM3 inference (`run_sam3.py`, `run_sam3.sbatch`), prompt construction (`prompts.py`), synthetic occlusion (`occlude.py`), experiment sweeps (`sweep.py`, `sweep.sbatch`) |
| `analysis/` | Offline analysis of the sweeps (`prompt_table.py`, `consistency.py`, `plot_occlusion.py`, `analysis.sbatch`) |
| `results/` | Result tables and figures of the formal experiments |

Shared code above; each person's experiment scripts and analysis go in their own folder or branch. [HANDOFF.md](HANDOFF.md) ([中文](HANDOFF.zh.md)) summarises what has been run, the results and the open directions. [REUSE.zh.md](REUSE.zh.md) (Chinese) explains how to reuse the shared weights, data, subsets, code and finished runs on Pelle.

## Environment (Pelle)

```bash
source /proj/uppmax2026-1-299/groupH_sam3/env.sh
```

Shared weights, COCO data and the Python environment are described in `/proj/uppmax2026-1-299/groupH_sam3/README.md`. Run everything from the repo root.

## Shared subset

`$GROUPH/data/subset_ids.json` (made by `python data/subset.py --out ...`, seed 0): 34 images each of sheep, car and person, 102 entries, 599 GT instances. An image qualifies for a category if it has 3–15 instances of it and none is `iscrowd`. Each entry fixes the box exemplars: `exemplar_ann_ids` / `exemplar_boxes_xyxy` hold the 3 largest GT instances (pixel xyxy, largest first); a run with k positive boxes uses the first k. `prompt_ann_id` / `prompt_box_xyxy` repeat the first one.

## Inference

One run = one prompt setting on the whole subset. Submit from the repo root on Pelle; the job name is the run name:

```bash
mkdir -p /proj/uppmax2026-1-299/$USER/task2/logs
sbatch -J text  infer/run_sam3.sbatch --n-pos 0                        # text only
sbatch -J box1  infer/run_sam3.sbatch --n-pos 1                        # text + 1 exemplar
sbatch -J people infer/run_sam3.sbatch --text-override person=people   # other wording
sbatch -J neg1  infer/run_sam3.sbatch --n-pos 1 --neg-boxes neg.json   # + negative boxes
sbatch -J smoke infer/run_sam3.sbatch --limit 2 --n-pos 1              # 2 images per category
```

Results go to `/proj/uppmax2026-1-299/$USER/task2/runs/<job name>/`: `config.json`, `preds.json`, `metrics.json` and `metrics_excl<k>.json` (score 0.5, IoU 0.5). See `python -m infer.run_sam3 --help` for all options. Negative boxes: JSON `{"<image_id>|<category>": [[x1, y1, x2, y2], ...]}`. Prompt types are named `text`, `text+<k>box`, `text+<k>box+<m>neg`.

### Synthetic occlusion

```bash
sbatch -J blur50 infer/run_sam3.sbatch --n-pos 1 --occlude blur --occlude-ratio 0.5
```

Per image, one GT instance of the category (seeded, never the first exemplar) gets an occluder over the left `ratio` of its box, full box height. Kinds: `black`, `noise`, `mosaic` (16 px blocks), `blur` (Gaussian, radius 8). They remove different information: black and noise remove everything, mosaic keeps coarse colour, blur keeps colour and rough shape. Records carry an `occlusion` field; `examples/` holds the first occluded images.

Metrics use the visible part of each GT (occluder subtracted, fully hidden GTs dropped) and add `occluded_recall` (the occluded instance is matched) and `occluded_mean_best_iou`. `metrics_excl<k>_fullgt.json` scores against the original masks instead (`--gt-mode full` offline).

### Experiment sweeps (job arrays)

`infer/sweep.py` defines the formal experiments; each array task loads SAM3 once and runs every n-th setting. Finished runs are skipped, so a failed task can be resubmitted as is.

```bash
sbatch -J prompts   --array=0-3  infer/sweep.sbatch prompts     # main subset: p0..p3 (0-3 positive boxes)
sbatch -J occlusion --array=0-15 infer/sweep.sbatch occlusion   # occlusion subset, 126 runs
```

The occlusion plan: 4 kinds × ratios {0.1, 0.25, 0.5, 0.75, 0.9} × {text, text + 1 box} × seeds {0, 1, 2}, plus the unoccluded baseline (`none_r000_p<k>_s<seed>`) that records the same target instance per seed. It uses `$GROUPH/data/subset_occ.json` (`subset.py --per-category 300 --cap`: sheep 34, car 256, person 300 images; 3368 GT).

### Analysis

All three steps run as one CPU job (`sbatch analysis/analysis.sbatch` from the repo root, about 7 minutes on `haswell`), or separately:

```bash
python -m analysis.prompt_table   --sweep-dir $RUNS/prompts   --out-dir results/prompts
python -m analysis.consistency    --sweep-dir $RUNS/occlusion --out-dir results/occlusion
python -m analysis.plot_occlusion --summary results/occlusion/summary.csv --out-dir results/occlusion
```

`analysis/consistency.py` pairs each occluded run with its baseline and reports, per kind/ratio/prompt (mean ± sd over seeds): target recall against the visible and the full GT, relative recall (occluded / unoccluded, rPC-style), lost and gained rates, mask consistency IoU with the unoccluded prediction (outside the occluder and full mask), score drop, loss of other instances and extra predictions. Targets the occluder hides completely are counted (`n_hidden`) and left out. Results and figures are in `results/`.

## Prediction format and evaluation

Inference writes one JSON list per run, one record per (image, category):

```json
{"image_id": 5992, "category": "sheep", "prompt_type": "text+1box", "text": "sheep", "prompt_ann_ids": [62161],
 "instances": [{"score": 0.93, "bbox_xyxy": [x1, y1, x2, y2], "rle": {"size": [h, w], "counts": "..."}}]}
```

`preds.json` keeps all instances with score ≥ 0.1, so threshold sweeps re-evaluate offline:

```bash
python -m evaluation.metrics --preds preds.json --out metrics.json --score-thr 0.5 \
    --subset $GROUPH/data/subset_ids.json --n-boxes 1   # optional: exclude the first k exemplar GTs
```

In Python: `evaluate(preds, coco, iou_thr=0.5, score_thr=0.0, exclude=prompt_ann_map(subset, n_boxes=1))`. Matching is one-to-one (Hungarian on mask IoU, TP if IoU ≥ 0.5). The summary per `category|prompt_type` and `all|prompt_type` holds micro P/R/F1, mean IoU of TPs, and count error (pred − GT: mean, MAE, exact rate). Apply the same `exclude` to both prompt types so the columns are comparable.
