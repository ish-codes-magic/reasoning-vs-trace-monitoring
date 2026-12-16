"""Metrics and figures for one agent and one set, in one command.

Writes everything to results/analysis/<agent>/<set>/:
    metrics.json                         every number, with intervals
    flipped_runs_<monitor>_M3_to_M4.csv  the runs whose decision changed, with the monitor's saved explanations
    figures/                             the SVG figures and index.html (open index.html in a browser)

Run it after the agent's validation and test sets are scored by both monitors (results of the other
operator are merged first with src/merge_results.py). For the trial it only checks that the code works
on the scores; trial numbers are never results.

Usage:
    python src/analyze.py --agent claude-opus-4.6
    python src/analyze.py --agent claude-opus-4.6 --eval-role trial --bootstrap 200
    python src/analyze.py --agent all --eval-role validation      # all agents together; thresholds are set and applied on validation
    python src/analyze.py --agent all --eval-role validation --monitor weak   # one monitor only
"""
from __future__ import annotations

import argparse
import subprocess
import sys

import common


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", required=True, help="an agent model, or all for every agent together")
    ap.add_argument("--eval-role", default="test", choices=["test", "validation", "trial"],
                    help="test for results; validation as a preview (thresholds set and applied on validation); trial only checks the code")
    ap.add_argument("--monitor", choices=["weak", "strong"],
                    help="analyse one monitor only, for example before the other operator's results are merged")
    ap.add_argument("--bootstrap", type=int, help="number of resamples (default from the configuration)")
    args = ap.parse_args()
    cfg = common.load_config()
    if args.agent != "all" and args.agent not in cfg["metrics"]["agent_order"]:
        sys.exit(f"Unknown agent {args.agent!r}; use one of {cfg['metrics']['agent_order']}.")
    out = common.resolve_path(cfg, "analysis_dir") / args.agent / args.eval_role
    out.mkdir(parents=True, exist_ok=True)
    src = common.PIPELINE_ROOT / "src"
    scores_arg = []
    if args.monitor:
        rows = common.read_csv(common.resolve_path(cfg, "scores"))
        kept = [r for r in rows if r["monitor"] == args.monitor]
        if not kept:
            sys.exit(f"No scores of the {args.monitor} monitor found.")
        common.write_csv(out / f"scores_{args.monitor}.csv", kept, list(rows[0]))
        scores_arg = ["--scores", str(out / f"scores_{args.monitor}.csv")]
    metrics = [sys.executable, str(src / "metrics.py"), "--eval-role", args.eval_role, "--out", str(out / "metrics.json")] + scores_arg
    if args.agent != "all":
        metrics += ["--agent", args.agent]
    if args.bootstrap is not None:
        metrics += ["--bootstrap", str(args.bootstrap)]
    if subprocess.run(metrics).returncode:
        sys.exit(1)
    tag = {"test": args.agent, "validation": f"{args.agent}, validation (preview)"}.get(args.eval_role, f"{args.agent}, trial (code check only)")
    plots = [sys.executable, str(src / "plots.py"), "--report", str(out / "metrics.json"), "--tag", tag,
             "--out", str(out / "figures"), "--flat"] + scores_arg
    if subprocess.run(plots).returncode:
        sys.exit(1)
    print(f"\nResults folder: {out.relative_to(common.PIPELINE_ROOT)}")
    print(f"  open {out.relative_to(common.PIPELINE_ROOT)}/figures/index.html in a browser to see every figure")


if __name__ == "__main__":
    main()
