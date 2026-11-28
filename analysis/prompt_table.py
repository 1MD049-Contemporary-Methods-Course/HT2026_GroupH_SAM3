"""Main prompt experiment: text only vs 1-3 positive boxes, with and without exemplar exclusion.

Each run p<k> is evaluated with the first e exemplar GTs excluded, e = 0..3.
Comparing runs at the same e (e.g. e = 3) removes the instances any prompt was
given as a box, so the remaining gain is detection of instances nobody pointed at.

Usage (repo root, after sourcing env.sh; CPU is enough):
    python -m analysis.prompt_table --sweep-dir /proj/.../runs/prompts --out-dir results/prompts
Writes prompt_table.csv and prompt_f1.png.
"""
import argparse
import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pycocotools.coco import COCO

from evaluation.metrics import evaluate, prompt_ann_map

COLUMNS = ["precision", "recall", "f1", "matched_miou", "count_error_mean", "count_mae", "count_exact_rate"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep-dir", required=True)
    ap.add_argument("--subset", default=os.path.join(os.environ.get("GROUPH", ""), "data/subset_ids.json"))
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    coco = COCO(os.path.join(os.environ["COCO_ROOT"], "annotations/instances_val2017.json"))
    subset = json.loads(Path(args.subset).read_text())
    rows = []
    for k in range(4):
        preds = json.loads((Path(args.sweep_dir) / f"p{k}" / "preds.json").read_text())
        for e in range(4):
            exclude = prompt_ann_map(subset, e) if e else None
            summary = evaluate(preds, coco, iou_thr=0.5, score_thr=0.5, exclude=exclude)["summary"]
            for key, s in summary.items():
                rows.append({"n_pos": k, "excluded": e, "category": key.split("|")[0],
                             "n_gt": s["n_gt"], "n_pred": s["n_pred"], "tp": s["tp"],
                             **{c: s[c] for c in COLUMNS}})

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "prompt_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    cats = ["all"] + sorted({r["category"] for r in rows} - {"all"})
    fig, axes = plt.subplots(1, len(cats), figsize=(4 * len(cats), 3.6), sharey=True)
    for ax, cat in zip(axes, cats):
        for e, style in [(0, "-o"), (3, "--s")]:
            pts = sorted((r["n_pos"], r["f1"]) for r in rows if r["category"] == cat and r["excluded"] == e)
            ax.plot(*zip(*pts), style, label="all GT" if e == 0 else "3 largest GT excluded")
        ax.set_title(cat)
        ax.set_xlabel("positive boxes")
        ax.set_xticks(range(4))
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("F1 (score 0.5, IoU 0.5)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "prompt_f1.png", dpi=150)
    print(f"wrote {out / 'prompt_table.csv'} ({len(rows)} rows) and {out / 'prompt_f1.png'}")


if __name__ == "__main__":
    main()
