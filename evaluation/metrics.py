"""Match SAM3 instance predictions to COCO GT masks and compute metrics.

Prediction file (written by infer/, one JSON list for a whole run):
    [{"image_id": 5992, "category": "sheep", "prompt_type": "text+1box",
      "instances": [{"score": 0.93, "bbox_xyxy": [x1, y1, x2, y2],
                     "rle": {"size": [h, w], "counts": "..."}}]}, ...]
Encode masks with `encode_mask` below. Save every instance above a low score
(e.g. 0.1); `evaluate` applies `score_thr`, so threshold sweeps need no rerun.

Matching: one-to-one Hungarian assignment on mask IoU; a pair counts as a true
positive if IoU >= iou_thr. Crowd annotations are ignored (the subset has none).

Prompt exclusion: an exemplar box makes its GT instance easy to find. With
`exclude` (from `prompt_ann_map(subset, n_boxes)`), the exemplar GTs are dropped
from the counts, and so are the predictions matched to them, if any. Use the
same `exclude` for both prompt types so the columns stay comparable.

Synthetic occlusion (records with an "occlusion" field, see infer/occlude.py):
gt_mode="visible" (default) subtracts the occluder from every GT mask and drops
GTs left empty; gt_mode="full" keeps the original masks. The occluded target is
never an exemplar, so exclusion does not touch it.

Usage:
    python -m evaluation.metrics --preds run/preds.json --out run/metrics.json \
        [--subset $GROUPH/data/subset_ids.json]   # --subset enables exclusion
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from scipy.optimize import linear_sum_assignment


def encode_mask(mask):
    """(H, W) bool array -> JSON-serialisable COCO RLE."""
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


def prompt_ann_map(subset, n_boxes=1):
    """{(image_id, category): [ann ids of the first n_boxes exemplars]} from subset_ids.json."""
    return {(e["image_id"], e["category"]): e["exemplar_ann_ids"][:n_boxes] for e in subset["entries"]}


def iou_matrix(pred_rles, gt_rles):
    """(P, G) mask IoU matrix; shape (P, 0) or (0, G) if either side is empty."""
    if not pred_rles or not gt_rles:
        return np.zeros((len(pred_rles), len(gt_rles)))
    return np.asarray(mask_utils.iou(pred_rles, gt_rles, [0] * len(gt_rles)))


def match_iou(iou, iou_thr):
    """Return [(pred_idx, gt_idx, iou)] for Hungarian-matched pairs with iou >= iou_thr."""
    if iou.size == 0:
        return []
    rows, cols = linear_sum_assignment(-iou)
    return [(r, c, float(iou[r, c])) for r, c in zip(rows, cols) if iou[r, c] >= iou_thr]


def match_record(pred_rles, gt_rles, iou_thr):
    return match_iou(iou_matrix(pred_rles, gt_rles), iou_thr)


def visible_gt(anns, gt_rles, region):
    """Subtract the occluder rectangle from every GT mask; drop GTs left empty."""
    x1, y1, x2, y2 = region
    kept_anns, kept_rles = [], []
    for ann, rle in zip(anns, gt_rles):
        m = mask_utils.decode(rle)
        m[y1:y2, x1:x2] = 0
        if m.any():
            kept_anns.append(ann)
            kept_rles.append(mask_utils.encode(np.asfortranarray(m)))
    return kept_anns, kept_rles


def evaluate_record(record, coco, iou_thr=0.5, score_thr=0.0, exclude=None, gt_mode="visible"):
    cat_id = coco.getCatIds(catNms=[record["category"]])[0]
    anns = coco.loadAnns(coco.getAnnIds(imgIds=record["image_id"], catIds=[cat_id], iscrowd=False))
    gt_rles = [coco.annToRLE(a) for a in anns]
    occlusion = record.get("occlusion")
    if occlusion and gt_mode == "visible":
        anns, gt_rles = visible_gt(anns, gt_rles, occlusion["region_xyxy"])
    kept = [i for i, p in enumerate(record["instances"]) if p["score"] >= score_thr]
    preds = [record["instances"][i] for i in kept]
    iou = iou_matrix([p["rle"] for p in preds], gt_rles)
    matches = match_iou(iou, iou_thr)
    # [ann_id, index into record["instances"], iou] for every match, before exclusion.
    gt_matches = [[anns[g]["id"], kept[p], v] for p, g, v in matches]
    occluded = {}
    if occlusion:
        # The visible part of the target can be empty at high ratios (mask inside the
        # occluded part of its box); such targets are flagged and left out of the recall.
        g = next((i for i, a in enumerate(anns) if a["id"] == occlusion["ann_id"]), None)
        occluded = {"occluded_ann_id": occlusion["ann_id"],
                    "occluded_hidden": g is None,
                    "occluded_matched": g is not None and any(m[1] == g for m in matches),
                    "occluded_best_iou": float(iou[:, g].max()) if g is not None and len(preds) else 0.0}

    n_gt, n_pred = len(anns), len(preds)
    excluded = []
    if exclude is not None:
        excluded = exclude[(record["image_id"], record["category"])]
        index = {a["id"]: i for i, a in enumerate(anns)}
        drop = {index[ann_id] for ann_id in excluded if ann_id in index}  # fully occluded GTs are gone
        n_gt -= len(drop)
        n_pred -= sum(1 for _, g, _ in matches if g in drop)
        matches = [m for m in matches if m[1] not in drop]

    return {
        "image_id": record["image_id"],
        "category": record["category"],
        "prompt_type": record["prompt_type"],
        "excluded_ann_ids": excluded,
        "n_gt": n_gt,
        "n_pred": n_pred,
        "tp": len(matches),
        "matched_ious": [m[2] for m in matches],
        "count_error": n_pred - n_gt,
        "gt_matches": gt_matches,
        **occluded,
    }


def _safe_div(a, b):
    return a / b if b else 0.0


def summarize(rows):
    n_gt = sum(r["n_gt"] for r in rows)
    n_pred = sum(r["n_pred"] for r in rows)
    tp = sum(r["tp"] for r in rows)
    ious = [i for r in rows for i in r["matched_ious"]]
    errors = np.array([r["count_error"] for r in rows])
    precision, recall = _safe_div(tp, n_pred), _safe_div(tp, n_gt)
    return {
        "n_images": len(rows),
        "n_gt": n_gt,
        "n_pred": n_pred,
        "tp": tp,
        "precision": precision,
        "recall": recall,
        "f1": _safe_div(2 * precision * recall, precision + recall),
        "matched_miou": float(np.mean(ious)) if ious else 0.0,
        "count_error_mean": float(errors.mean()),
        "count_mae": float(np.abs(errors).mean()),
        "count_exact_rate": float((errors == 0).mean()),
    } | _occlusion_summary(rows)


def _occlusion_summary(rows):
    flagged = [r for r in rows if "occluded_ann_id" in r]
    if not flagged:
        return {}
    occ = [r for r in flagged if not r["occluded_hidden"]]
    return {"n_occluded": len(occ),
            "n_occluded_hidden": len(flagged) - len(occ),
            "occluded_recall": float(np.mean([r["occluded_matched"] for r in occ])) if occ else 0.0,
            "occluded_mean_best_iou": float(np.mean([r["occluded_best_iou"] for r in occ])) if occ else 0.0}


def evaluate(preds, coco, iou_thr=0.5, score_thr=0.0, exclude=None, gt_mode="visible"):
    """Return {"per_image": [...], "summary": {"<category>|<prompt_type>": {...}}}.

    Summary keys include "all|<prompt_type>" pooled over categories. P/R/F1 are
    micro-averaged over instances; matched_miou averages IoU of true positives.
    Occluded runs add occluded_recall (target GT matched) and
    occluded_mean_best_iou (best IoU of any prediction with the target GT).
    """
    rows = [evaluate_record(r, coco, iou_thr, score_thr, exclude, gt_mode) for r in preds]
    groups = defaultdict(list)
    for r in rows:
        groups[f"{r['category']}|{r['prompt_type']}"].append(r)
        groups[f"all|{r['prompt_type']}"].append(r)
    return {
        "settings": {"iou_thr": iou_thr, "score_thr": score_thr, "exclude_prompt": exclude is not None,
                     "gt_mode": gt_mode},
        "per_image": rows,
        "summary": {k: summarize(v) for k, v in sorted(groups.items())},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--subset", default=None, help="subset_ids.json; if given, exclude the exemplar GTs")
    ap.add_argument("--n-boxes", type=int, default=1, help="number of exemplars to exclude (with --subset)")
    ap.add_argument("--iou-thr", type=float, default=0.5)
    ap.add_argument("--gt-mode", choices=["visible", "full"], default="visible")
    ap.add_argument("--score-thr", type=float, default=0.5)
    ap.add_argument("--annotations", default=None,
                    help="instances JSON (default: $COCO_ROOT/annotations/instances_val2017.json)")
    args = ap.parse_args()

    ann_file = args.annotations or os.path.join(os.environ["COCO_ROOT"], "annotations/instances_val2017.json")
    coco = COCO(ann_file)
    with open(args.preds) as f:
        preds = json.load(f)
    exclude = None
    if args.subset:
        with open(args.subset) as f:
            exclude = prompt_ann_map(json.load(f), args.n_boxes)
    result = evaluate(preds, coco, args.iou_thr, args.score_thr, exclude, args.gt_mode)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    for key, s in result["summary"].items():
        print(f"{key:20s} P={s['precision']:.3f} R={s['recall']:.3f} F1={s['f1']:.3f} "
              f"mIoU={s['matched_miou']:.3f} countMAE={s['count_mae']:.2f}")


if __name__ == "__main__":
    main()
