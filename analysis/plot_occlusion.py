"""Figures for the occlusion experiment from analysis/consistency.py's summary.csv.

Usage: python -m analysis.plot_occlusion --summary results/occlusion/summary.csv --out-dir results/occlusion
Each figure has one panel per prompt (text only, text + 1 box), one line per
occluder kind, mean over seeds with +-1 sd error bars, all categories pooled.
The ratio-0 point of every line is the unoccluded baseline.
"""
import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KINDS = ["black", "noise", "mosaic", "blur"]
FIGURES = {
    "occ_recall.png": [("occluded_recall_visible_gt", "target recall (visible GT)"),
                       ("occluded_recall_full_gt", "target recall (full GT)")],
    "relative_recall.png": [("relative_recall", "relative recall (occluded / unoccluded)"),
                            ("lost_rate", "lost rate (found -> missed)")],
    "consistency.png": [("consistency_iou_visible", "mask IoU vs unoccluded, outside occluder"),
                        ("consistency_iou_full", "mask IoU vs unoccluded, full mask")],
    "side_effects.png": [("score_drop", "score drop of found target"),
                         ("collateral_loss_rate", "other instances lost"),
                         ("extra_preds_mean", "extra predictions per image")],
}
BASELINE = {"occluded_recall_visible_gt": "base_recall_mean", "occluded_recall_full_gt": "base_recall_mean",
            "relative_recall": 1.0, "lost_rate": 0.0, "consistency_iou_visible": 1.0,
            "consistency_iou_full": 1.0, "score_drop": 0.0, "collateral_loss_rate": 0.0, "extra_preds_mean": 0.0}


def load(path, category):
    with open(path) as f:
        return [{k: (v if k in ("kind", "category") else float(v)) for k, v in r.items()}
                for r in csv.DictReader(f) if r["category"] == category]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--category", default="all")
    args = ap.parse_args()
    rows = load(args.summary, args.category)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    prompts = sorted({int(r["n_pos"]) for r in rows})
    for fname, metrics in FIGURES.items():
        fig, axes = plt.subplots(len(metrics), len(prompts), figsize=(4.5 * len(prompts), 3.2 * len(metrics)),
                                 squeeze=False)
        for i, (metric, label) in enumerate(metrics):
            for j, n_pos in enumerate(prompts):
                ax = axes[i][j]
                for kind in KINDS:
                    sel = [r for r in rows if r["kind"] == kind and r["n_pos"] == n_pos]
                    pts = sorted((r["ratio"], r[f"{metric}_mean"], r[f"{metric}_sd"]) for r in sel)
                    base = BASELINE[metric]
                    if isinstance(base, str):  # baseline recall is stored on every occluded row
                        base = sel[0][base]
                    pts = [(0.0, base, 0.0)] + pts
                    x, y, sd = zip(*pts)
                    ax.errorbar(x, y, yerr=[0 if math.isnan(s) else s for s in sd], marker="o", ms=3,
                                capsize=2, label=kind)
                ax.set_title(f"{'text only' if n_pos == 0 else 'text + 1 box'}", fontsize=9)
                ax.set_xlabel("occluded fraction of target box width")
                ax.set_ylabel(label, fontsize=8)
                ax.grid(alpha=0.3)
        axes[0][0].legend(fontsize=8)
        fig.suptitle(f"Synthetic occlusion, category: {args.category}", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / fname, dpi=150)
        plt.close(fig)
        print("wrote", out / fname)


if __name__ == "__main__":
    main()
