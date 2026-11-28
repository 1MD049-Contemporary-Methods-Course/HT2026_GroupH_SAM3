"""Compare occluded runs with their unoccluded baseline, instance by instance.

Each occluded run (kind black/noise/mosaic/blur) is paired with the baseline
run of kind "none" that has the same prompt (n_pos) and occlusion seed, so both
record the same target instance per image. Per pair of records:

- base_found / occ_found: the target GT is matched (IoU >= 0.5, score >= 0.5);
  the occluded run is scored against the visible part of the GT.
- relative recall: occ_recall / base_recall (rPC-style relative performance);
  lost_rate = P(lost | found unoccluded), gained_rate = P(found | missed unoccluded).
- consistency_iou_full: IoU of the target's predicted masks with and without
  occlusion; consistency_iou_visible: the same outside the occluder region
  ("did the visible part change"). score_drop: baseline score - occluded score.
- collateral: other GT instances found in the baseline but lost under occlusion;
  extra_preds: change in the number of predictions.

Usage (repo root, after sourcing env.sh; CPU is enough):
    python -m analysis.consistency --sweep-dir /proj/.../runs/occlusion --out-dir results/occlusion
Writes pairs_by_seed.csv (one row per setting, seed and category) and
summary.csv (mean and sd over seeds), together with GT-based metrics.
"""
import argparse
import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO

from evaluation.metrics import evaluate

PAIR_METRICS = ["base_recall", "occ_recall", "relative_recall", "lost_rate", "gained_rate",
                "consistency_iou_full", "consistency_iou_visible", "score_drop",
                "collateral_loss_rate", "extra_preds_mean"]
GT_METRICS = ["n_hidden", "occluded_recall_visible_gt", "occluded_recall_full_gt", "f1"]


def _mask_iou(a, b):
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else None


def _matched(row):
    return {ann_id: pred_idx for ann_id, pred_idx, _ in row["gt_matches"]}


def pair_record(base_rec, base_row, occ_rec, occ_row):
    """Compare one image's target and other instances between baseline and occluded run.

    Returns None if the occluder hides the whole target (nothing visible to find).
    """
    target = occ_rec["occlusion"]["ann_id"]
    if base_rec["occlusion"]["ann_id"] != target:
        raise ValueError(f"image {occ_rec['image_id']}: baseline target {base_rec['occlusion']['ann_id']} "
                         f"!= occluded target {target}; runs must share the occlusion seed")
    if occ_row["occluded_hidden"]:
        return None
    base_m, occ_m = _matched(base_row), _matched(occ_row)
    base_found, occ_found = target in base_m, target in occ_m
    iou_full = iou_visible = score_drop = None
    if base_found and occ_found:
        b = base_rec["instances"][base_m[target]]
        o = occ_rec["instances"][occ_m[target]]
        bm = mask_utils.decode(b["rle"]).astype(bool)
        om = mask_utils.decode(o["rle"]).astype(bool)
        iou_full = _mask_iou(bm, om)
        x1, y1, x2, y2 = occ_rec["occlusion"]["region_xyxy"]
        bm[y1:y2, x1:x2] = False
        om[y1:y2, x1:x2] = False
        iou_visible = _mask_iou(bm, om)
        score_drop = b["score"] - o["score"]
    others = [a for a in base_m if a != target]
    return {"base_found": base_found, "occ_found": occ_found,
            "lost": base_found and not occ_found, "gained": occ_found and not base_found,
            "consistency_iou_full": iou_full, "consistency_iou_visible": iou_visible,
            "score_drop": score_drop,
            "others_found_base": len(others), "others_lost": sum(a not in occ_m for a in others),
            "extra_preds": occ_row["n_pred"] - base_row["n_pred"]}


def _rate(num, den):
    return num / den if den else math.nan


def _mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else math.nan


def summarize_pairs(pairs):
    n = len(pairs)
    n_base = sum(p["base_found"] for p in pairs)
    n_occ = sum(p["occ_found"] for p in pairs)
    return {
        "n_targets": n,
        "base_recall": n_base / n,
        "occ_recall": n_occ / n,
        "relative_recall": _rate(n_occ, n_base),
        "lost_rate": _rate(sum(p["lost"] for p in pairs), n_base),
        "gained_rate": _rate(sum(p["gained"] for p in pairs), n - n_base),
        "consistency_iou_full": _mean(p["consistency_iou_full"] for p in pairs),
        "consistency_iou_visible": _mean(p["consistency_iou_visible"] for p in pairs),
        "score_drop": _mean(p["score_drop"] for p in pairs),
        "collateral_loss_rate": _rate(sum(p["others_lost"] for p in pairs),
                                      sum(p["others_found_base"] for p in pairs)),
        "extra_preds_mean": float(np.mean([p["extra_preds"] for p in pairs])),
    }


def load_run(run_dir, coco):
    config = json.loads((run_dir / "config.json").read_text())
    records = json.loads((run_dir / "preds.json").read_text())
    visible = evaluate(records, coco, iou_thr=0.5, score_thr=0.5)
    full = evaluate(records, coco, iou_thr=0.5, score_thr=0.5, gt_mode="full")
    return config, records, visible, full


def _gt_metrics(visible_rows, full_rows):
    shown = [i for i, r in enumerate(visible_rows) if not r["occluded_hidden"]]
    hits_v = [visible_rows[i]["occluded_matched"] for i in shown]
    hits_f = [full_rows[i]["occluded_matched"] for i in shown]
    tp = sum(r["tp"] for r in visible_rows)
    n_pred = sum(r["n_pred"] for r in visible_rows)
    n_gt = sum(r["n_gt"] for r in visible_rows)
    p, rc = _rate(tp, n_pred), _rate(tp, n_gt)
    return {"n_hidden": len(visible_rows) - len(shown),
            "occluded_recall_visible_gt": float(np.mean(hits_v)) if shown else math.nan,
            "occluded_recall_full_gt": float(np.mean(hits_f)) if shown else math.nan,
            "f1": 2 * p * rc / (p + rc) if p + rc else 0.0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    coco = COCO(os.path.join(os.environ["COCO_ROOT"], "annotations/instances_val2017.json"))
    runs = {}
    for run_dir in sorted(Path(args.sweep_dir).iterdir()):
        cfg_file = run_dir / "config.json"
        if not cfg_file.exists() or not (run_dir / "preds.json").exists():
            continue
        cfg = json.loads(cfg_file.read_text())
        if not cfg.get("occlude"):
            continue
        runs[(cfg["occlude"], cfg["occlude_ratio"], cfg["n_pos"], cfg["occlude_seed"])] = run_dir
    print(f"{len(runs)} occlusion runs in {args.sweep_dir}", flush=True)

    loaded = {key: load_run(d, coco) for key, d in runs.items()}
    by_seed = []
    for (kind, ratio, n_pos, seed), (_, occ_recs, occ_vis, occ_full) in sorted(loaded.items()):
        if kind == "none":
            continue
        base_key = next(k for k in loaded if k[0] == "none" and k[2] == n_pos and k[3] == seed)
        _, base_recs, base_vis, _ = loaded[base_key]
        base_by_img = {(r["image_id"], r["category"]): (r, row)
                       for r, row in zip(base_recs, base_vis["per_image"])}
        groups = defaultdict(lambda: ([], [], []))
        for rec, vrow, frow in zip(occ_recs, occ_vis["per_image"], occ_full["per_image"]):
            b_rec, b_row = base_by_img[(rec["image_id"], rec["category"])]
            pair = pair_record(b_rec, b_row, rec, vrow)
            for cat in ("all", rec["category"]):
                if pair is not None:
                    groups[cat][0].append(pair)
                groups[cat][1].append(vrow)
                groups[cat][2].append(frow)
        for cat, (pairs, vrows, frows) in groups.items():
            by_seed.append({"kind": kind, "ratio": ratio, "n_pos": n_pos, "seed": seed, "category": cat,
                            **summarize_pairs(pairs), **_gt_metrics(vrows, frows)})

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "pairs_by_seed.csv", by_seed)

    agg = defaultdict(list)
    for r in by_seed:
        agg[(r["kind"], r["ratio"], r["n_pos"], r["category"])].append(r)
    summary = []
    for (kind, ratio, n_pos, cat), rows in sorted(agg.items()):
        line = {"kind": kind, "ratio": ratio, "n_pos": n_pos, "category": cat, "n_seeds": len(rows),
                "n_targets": rows[0]["n_targets"]}
        for m in PAIR_METRICS + GT_METRICS:
            vals = np.array([r[m] for r in rows], dtype=float)
            line[f"{m}_mean"] = float(np.nanmean(vals)) if not np.isnan(vals).all() else math.nan
            line[f"{m}_sd"] = float(np.nanstd(vals, ddof=1)) if np.sum(~np.isnan(vals)) > 1 else math.nan
        summary.append(line)
    _write_csv(out / "summary.csv", summary)
    print(f"wrote {out / 'pairs_by_seed.csv'} ({len(by_seed)} rows) and {out / 'summary.csv'} ({len(summary)} rows)")


def _write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
