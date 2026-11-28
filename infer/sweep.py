"""Run a whole experiment plan as a Slurm job array; each task loads SAM3 once.

Plans (run names are directory names under --sweep-dir):
  prompts    main subset (102 entries): text only and 1-3 positive boxes   p0..p3
  occlusion  occlusion subset (590 entries): 4 kinds x 5 ratios x {text, 1 box}
             x 3 seeds, plus the unoccluded baseline (kind none) per prompt
             and seed                                                      blur_r050_p1_s2, none_r000_p0_s0

Task i of n runs every n-th setting starting at i. Finished runs (metrics.json
present) are skipped, so a failed or timed-out task can simply be resubmitted.

Usage: see infer/sweep.sbatch.
"""
import argparse
import os
from pathlib import Path

from infer.run_sam3 import load_context, parse_args, run

GROUPH = os.environ.get("GROUPH", "/proj/uppmax2026-1-299/groupH_sam3")
OCC_KINDS = ["black", "noise", "mosaic", "blur"]
OCC_RATIOS = [0.1, 0.25, 0.5, 0.75, 0.9]
OCC_PROMPTS = [0, 1]
OCC_SEEDS = [0, 1, 2]


def prompts_plan():
    subset = f"{GROUPH}/data/subset_ids.json"
    return [(f"p{k}", ["--subset", subset, "--n-pos", str(k)]) for k in range(4)]


def occlusion_plan():
    subset = f"{GROUPH}/data/subset_occ.json"
    plan = []
    for kind in OCC_KINDS + ["none"]:
        for ratio in (OCC_RATIOS if kind != "none" else [0.0]):
            for n_pos in OCC_PROMPTS:
                for seed in OCC_SEEDS:
                    name = f"{kind}_r{round(ratio * 100):03d}_p{n_pos}_s{seed}"
                    plan.append((name, ["--subset", subset, "--n-pos", str(n_pos), "--occlude", kind,
                                        "--occlude-ratio", str(ratio), "--occlude-seed", str(seed)]))
    return plan


PLANS = {"prompts": prompts_plan, "occlusion": occlusion_plan}


def chunk(plan, task_id, n_tasks):
    return plan[task_id::n_tasks]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", choices=PLANS, required=True)
    ap.add_argument("--sweep-dir", required=True)
    ap.add_argument("--task-id", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--n-tasks", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    ap.add_argument("--limit", type=int, default=None, help="entries per category (smoke tests)")
    ap.add_argument("--list", action="store_true", help="print this task's runs and exit")
    args = ap.parse_args()

    todo = chunk(PLANS[args.plan](), args.task_id, args.n_tasks)
    todo = [(n, a) for n, a in todo if not (Path(args.sweep_dir) / n / "metrics.json").exists()]
    print(f"task {args.task_id}/{args.n_tasks}: {len(todo)} runs to do: {[n for n, _ in todo]}", flush=True)
    if args.list or not todo:
        return
    ctx = load_context()
    for name, argv in todo:
        extra = ["--limit", str(args.limit)] if args.limit else []
        print(f"===== {name}", flush=True)
        run(parse_args(["--run-dir", str(Path(args.sweep_dir) / name)] + argv + extra), ctx)


if __name__ == "__main__":
    main()
