"""Files for sharing the results of one set: the combined scores, the run log and image copies of the figures.

Run it after both monitors have scored the set (and after src/merge_results.py, if the monitors ran on different
computers). It reads results/scores.csv and results/runs/*/*/<set>/summary.json and writes:

  results/analysis/all/<set>/scores_<set>_weak_and_strong.csv   every valid score of both monitors for the set
  results/RUN_LOG.md                                            one row per monitor, agent and set (all sets)
  results/analysis/all/<set>/figures_png/                       PNG copies of the SVG figures (with --png)

Usage:
    python src/export_results.py --set validation
    python src/export_results.py --set test --png
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import common

SETS = ("trial", "validation", "test")
AGENT_ORDER = ("claude-opus-4.6", "gpt-5.4", "gemini-3.1-pro")


def scores_for_set(rows: list[dict], role: str) -> list[dict]:
    """Rows of the scores table that belong to one set, with both monitors, in a stable order."""
    keep = [r for r in rows if r["role"] == role]
    return sorted(keep, key=lambda r: (r["monitor"], r["agent_model"], r["run_id"], r["view"]))


def run_log(summaries: list[dict]) -> str:
    """Markdown table with one row per monitor, agent and set."""
    order = {s: i for i, s in enumerate(SETS)}
    agents = {a: i for i, a in enumerate(AGENT_ORDER)}
    rows = sorted(summaries, key=lambda s: (order.get(s["set"], 9), s["monitor"] != "weak", agents.get(s["agent"], 9)))
    lines = ["# Run log", "",
             "One row per monitor, agent and set, rebuilt from results/runs/*/*/*/summary.json.", "",
             "| Monitor | Agent | Set | Requests | Attempts | Still invalid | Cost (USD) | First call | Check |",
             "|---|---|---|---|---|---|---|---|---|"]
    for s in rows:
        c = s["calls"]
        lines.append(f"| {s['monitor']} | {s['agent']} | {s['set']} | {c['requests']} | {c['attempts']} | {c['final_invalid']} | "
                     f"{c['cost_usd']:.3f} | {(c.get('first_call') or '')[:10]} | {'OK' if s['complete'] else 'see note'} |")
    flagged = [s for s in rows if s["calls"]["final_invalid"]]
    if flagged:
        lines += ["", "Notes", ""]
        lines += [f"- {s['monitor']}, {s['agent']}, {s['set']}: {s['calls']['final_invalid']} request(s) have no valid answer; "
                  "the affected runs are left out of the paired analyses." for s in flagged]
    return "\n".join(lines) + "\n"


def png_copies(figures: Path, out: Path) -> int:
    """PNG copies of the SVG figures; needs rsvg-convert. Returns the number of files written."""
    tool = shutil.which("rsvg-convert")
    if not tool:
        print("rsvg-convert not found; skipping the PNG copies (install librsvg to create them).")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for svg in sorted(figures.glob("*.svg")):
        if subprocess.run([tool, "-w", "1500", str(svg), "-o", str(out / (svg.stem + ".png"))]).returncode == 0:
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", dest="role", choices=SETS, required=True)
    ap.add_argument("--png", action="store_true", help="also write PNG copies of the figures")
    args = ap.parse_args()
    cfg = common.load_config()
    scores = common.read_csv(common.resolve_path(cfg, "scores"))
    rows = scores_for_set(scores, args.role)
    if not rows:
        raise SystemExit(f"No scores found for the {args.role} set.")
    out = common.resolve_path(cfg, "analysis_dir") / "all" / args.role
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"scores_{args.role}_weak_and_strong.csv"
    common.write_csv(target, rows, list(rows[0]))
    print(f"{len(rows)} scores of {sorted({r['monitor'] for r in rows})} written to {target.relative_to(common.PIPELINE_ROOT)}")

    summaries = [json.loads(p.read_text()) for p in sorted(common.resolve_path(cfg, "runs_dir").glob("*/*/*/summary.json"))]
    log = common.resolve_path(cfg, "runs_dir").parent / "RUN_LOG.md"
    log.write_text(run_log(summaries))
    print(f"Run log written to {log.relative_to(common.PIPELINE_ROOT)}")

    if args.png:
        n = png_copies(out / "figures", out / "figures_png")
        print(f"{n} PNG figures written to {(out / 'figures_png').relative_to(common.PIPELINE_ROOT)}")


if __name__ == "__main__":
    main()
