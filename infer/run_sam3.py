"""Run SAM3 on the shared subset with one prompt setting and evaluate the run.

Writes to --run-dir: config.json, preds.json (all instances with score >=
--min-score), metrics.json (no exclusion) and metrics_excl<k>.json (exemplar
GTs excluded, k = max(n_pos, 1)), both at score 0.5 / IoU 0.5. Re-evaluate at
other thresholds offline with `python -m evaluation.metrics`.

With --occlude, one non-exemplar GT instance per image is occluded before
inference (see infer/occlude.py); the metrics use the visible part of each GT,
and metrics_excl<k>_fullgt.json repeats them against the original masks. The
first few occluded images are saved to examples/.

Examples (repo root, on a GPU node, after sourcing env.sh):
    python -m infer.run_sam3 --run-dir runs/text --n-pos 0
    python -m infer.run_sam3 --run-dir runs/box2 --n-pos 2
    python -m infer.run_sam3 --run-dir runs/people --text-override person=people
    python -m infer.run_sam3 --run-dir runs/neg --n-pos 1 --neg-boxes neg.json
    python -m infer.run_sam3 --run-dir runs/smoke --categories sheep --limit 4
    python -m infer.run_sam3 --run-dir runs/blur50 --n-pos 1 --occlude blur --occlude-ratio 0.5

--neg-boxes: JSON {"<image_id>|<category>": [[x1, y1, x2, y2], ...]}; entries
not listed get no negative box.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from transformers import Sam3Model, Sam3Processor
from transformers.utils import logging as hf_logging

from evaluation.metrics import evaluate, prompt_ann_map
from infer.occlude import KINDS, apply_occlusion, choose_target, occluder_region
from infer.prompts import build_prompt, prompt_text, to_record

N_EXAMPLES = 6


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--subset", default=os.path.join(os.environ.get("GROUPH", ""), "data/subset_ids.json"))
    ap.add_argument("--n-pos", type=int, default=0, help="positive exemplar boxes (0 = text only)")
    ap.add_argument("--neg-boxes", default=None, help="JSON file of negative boxes per entry")
    ap.add_argument("--text-template", default="{category}")
    ap.add_argument("--text-override", action="append", default=[], metavar="CATEGORY=TEXT")
    ap.add_argument("--categories", nargs="+", default=None, help="restrict to these categories")
    ap.add_argument("--limit", type=int, default=None, help="first N entries per category (smoke tests)")
    ap.add_argument("--min-score", type=float, default=0.1, help="lowest score saved to preds.json")
    ap.add_argument("--mask-threshold", type=float, default=0.5)
    ap.add_argument("--occlude", choices=KINDS, default=None, help="occlude one GT instance per image")
    ap.add_argument("--occlude-ratio", type=float, default=0.5,
                    help="fraction of the target box width, in (0, 1); ignored (0) for --occlude none")
    ap.add_argument("--occlude-seed", type=int, default=0, help="picks the target instance (and noise)")
    args = ap.parse_args(argv)
    if args.occlude == "none":
        args.occlude_ratio = 0.0  # baseline: same target recorded, no pixels changed
    elif not 0 < args.occlude_ratio < 1:
        ap.error("--occlude-ratio must be in (0, 1); 1 would hide the whole target")
    return args


def select_entries(subset, categories, limit):
    by_cat = {}
    for e in subset["entries"]:
        if categories is None or e["category"] in categories:
            by_cat.setdefault(e["category"], []).append(e)
    return [e for entries in by_cat.values() for e in entries[:limit]]


def load_context():
    """Model, processor and COCO index, loaded once per job and shared by all runs."""
    hf_logging.disable_progress_bar()
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    coco_root = Path(os.environ["COCO_ROOT"])
    return {"model": Sam3Model.from_pretrained(os.environ["SAM3_WEIGHTS"]).to("cuda").eval(),
            "processor": Sam3Processor.from_pretrained(os.environ["SAM3_WEIGHTS"]),
            "coco_root": coco_root,
            "coco": COCO(str(coco_root / "annotations/instances_val2017.json"))}


def run(args, ctx):
    """Inference and evaluation for one setting; metrics.json is written last."""
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    subset = json.loads(Path(args.subset).read_text())
    entries = select_entries(subset, args.categories, args.limit)
    overrides = dict(o.split("=", 1) for o in args.text_override)
    neg = json.loads(Path(args.neg_boxes).read_text()) if args.neg_boxes else {}

    config = vars(args) | {"n_entries": len(entries), "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    (run_dir / "config.json").write_text(json.dumps(config, indent=1))

    model, processor, coco, coco_root = ctx["model"], ctx["processor"], ctx["coco"], ctx["coco_root"]
    if args.occlude:
        (run_dir / "examples").mkdir(exist_ok=True)

    records, t0 = [], time.time()
    for i, entry in enumerate(entries):
        text = prompt_text(entry["category"], args.text_template, overrides)
        prompt = build_prompt(entry, text, args.n_pos, neg.get(f"{entry['image_id']}|{entry['category']}", ()))
        image = Image.open(coco_root / "val2017" / entry["file_name"]).convert("RGB")
        occlusion = None
        if args.occlude:
            anns = coco.loadAnns(coco.getAnnIds(imgIds=entry["image_id"], catIds=[entry["category_id"]],
                                                iscrowd=False))
            target = choose_target(entry, anns, args.occlude_seed)
            region = occluder_region(target["bbox"], args.occlude_ratio, (image.height, image.width))
            image = Image.fromarray(apply_occlusion(np.asarray(image), region, args.occlude,
                                                    seed=args.occlude_seed + entry["image_id"]))
            occlusion = {"ann_id": target["id"], "region_xyxy": region,
                         "kind": args.occlude, "ratio": args.occlude_ratio}
            if i < N_EXAMPLES:
                image.save(run_dir / "examples" / f"{entry['category']}_{entry['image_id']}.jpg")
        inputs = processor(images=image, return_tensors="pt", **prompt["kwargs"]).to("cuda")
        with torch.no_grad():
            outputs = model(**inputs)
        result = processor.post_process_instance_segmentation(
            outputs, threshold=args.min_score, mask_threshold=args.mask_threshold,
            target_sizes=inputs.get("original_sizes").tolist())[0]
        records.append(to_record(entry, prompt, result, args.min_score))
        if occlusion:
            records[-1]["occlusion"] = occlusion
        if i % 20 == 0:
            print(f"[{i + 1}/{len(entries)}] {entry['category']} {entry['image_id']} "
                  f"{prompt['prompt_type']}: {len(records[-1]['instances'])} instances", flush=True)
    print(f"inference: {len(entries)} images in {time.time() - t0:.0f}s", flush=True)
    (run_dir / "preds.json").write_text(json.dumps(records))

    k = max(args.n_pos, 1)
    settings = [(f"metrics_excl{k}.json", prompt_ann_map(subset, k), "visible")]
    if args.occlude:
        settings.append((f"metrics_excl{k}_fullgt.json", prompt_ann_map(subset, k), "full"))
    settings.append(("metrics.json", None, "visible"))
    for name, exclude, gt_mode in settings:
        result = evaluate(records, coco, iou_thr=0.5, score_thr=0.5, exclude=exclude, gt_mode=gt_mode)
        (run_dir / name).write_text(json.dumps(result, indent=1))
        print(f"== {name}")
        for key, s in result["summary"].items():
            occ = f" occR={s['occluded_recall']:.3f}" if "occluded_recall" in s else ""
            print(f"{key:24s} P={s['precision']:.3f} R={s['recall']:.3f} F1={s['f1']:.3f} "
                  f"mIoU={s['matched_miou']:.3f} countMAE={s['count_mae']:.2f}{occ}")


def main():
    run(parse_args(), load_context())


if __name__ == "__main__":
    main()
