"""Offline SAM3 confidence sweep with optional mask deduplication."""
import argparse
import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pycocotools.coco import COCO

from evaluation.metrics import evaluate, iou_matrix


def deduplicate(record, overlap):
    candidates = sorted(record["instances"], key=lambda item: item["score"], reverse=True)
    if not candidates:
        return record
    masks = [item["rle"] for item in candidates]
    overlaps = iou_matrix(masks, masks)
    selected = []
    for index in range(len(candidates)):
        if all(overlaps[index, kept] < overlap for kept in selected):
            selected.append(index)
    return {**record, "instances": [candidates[index] for index in selected]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preds", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--annotations", type=Path)
    args = parser.parse_args()
    annotations = args.annotations or Path(os.environ["COCO_ROOT"]) / "annotations/instances_val2017.json"
    coco = COCO(str(annotations))
    records = json.loads(args.preds.read_text(encoding="utf-8"))
    sheep = [record for record in records if record["category"] == "sheep"]
    if not sheep or {record["prompt_type"] for record in sheep} != {"text"}:
        parser.error("Expected text-only sheep predictions from the p0 run.")
    args.out.mkdir(parents=True, exist_ok=True)
    methods = {
        "Threshold only": sheep,
        "Threshold + deduplication": [deduplicate(record, 0.8) for record in sheep],
    }
    rows = []
    for method, predictions in methods.items():
        for step in range(1, 10):
            threshold = step / 10
            result = evaluate(predictions, coco, iou_thr=0.5, score_thr=threshold)
            summary = result["summary"]["sheep|text"]
            rows.append({
                "method": method, "threshold": threshold,
                "fp": summary["n_pred"] - summary["tp"],
                "fn": summary["n_gt"] - summary["tp"],
                **{key: summary[key] for key in ("precision", "recall", "f1", "count_mae", "count_error_mean")},
            })
    with (args.out / "threshold_results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, key, label in zip(axes, ("recall", "count_mae"), ("Recall", "Counting MAE (sheep per image)")):
        for method in methods:
            subset = [row for row in rows if row["method"] == method]
            ax.plot([row["threshold"] for row in subset], [row[key] for row in subset], marker="o", label=method)
        ax.set(xlabel="Confidence threshold", ylabel=label)
        ax.grid(alpha=0.25)
    axes[0].legend()
    fig.savefig(args.out / "threshold_comparison.png", dpi=180)
    for row in rows:
        if row["threshold"] == 0.5:
            print(row)


if __name__ == "__main__":
    main()
