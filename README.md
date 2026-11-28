# HT2026 Group H — SAM3

Task 2 of 1MD049 Contemporary Methods in Visual Data Processing (Uppsala University, HT2026).

Zero-shot evaluation of Meta's SAM3 on a COCO val2017 subset: text-only prompts versus text plus one positive box exemplar, including instance counting.

## Layout

| Path | Content |
| --- | --- |
| `data/` | Subset selection (`subset.py`) |
| `evaluation/` | Matching and metrics (`metrics.py`) |
| `infer/` | SAM3 inference (`run_sam3.py`, `run_sam3.sbatch`), prompt construction (`prompts.py`) |
| `tests/` | `python -m unittest discover tests` |

Shared code above; each person's experiment scripts and analysis go in their own folder or branch.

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
