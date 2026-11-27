"""Merge the results folder of the other operator into this one.

The weak and the strong monitor are normally run on different computers. Each computer holds its own
results/ folder. To analyse both monitors together, copy the other operator's results/ folder (including
results/cache/) next to this one and merge it:

    python src/merge_results.py --from /path/to/other/results

The merge copies the cached answers that are missing here, appends the logged calls, batches and
generation statistics that are not yet here, rebuilds results/scores.csv and rewrites the per-scope
folders in results/runs/. Running it twice changes nothing.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import common


def merge_lines(source: Path, target: Path) -> int:
    """Append the lines of `source` that `target` does not contain yet. Returns how many were added."""
    if not source.exists():
        return 0
    have = set(target.read_text().splitlines()) if target.exists() else set()
    new = [l for l in source.read_text().splitlines() if l and l not in have]
    if new:
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "a") as f:
            f.write("".join(l + "\n" for l in new))
    return len(new)


def merge(cfg: dict, other: Path) -> dict:
    """Merge `other` (a results folder) into the configured results folder."""
    cache_here = common.resolve_path(cfg, "cache_dir")
    copied = 0
    for path in sorted((other / "cache").glob("*/*.json")) if (other / "cache").exists() else []:
        target = cache_here / path.parent.name / path.name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            copied += 1
    added = {}
    for key, name in (("calls_log", "monitor_calls.jsonl"), ("batches_log", "batches.jsonl"),
                      ("generation_stats", "generation_stats.jsonl")):
        added[name] = merge_lines(other / name, common.resolve_path(cfg, key))
    return {"answers_copied": copied, "lines_added": added}


def rebuild(cfg: dict) -> list[tuple[str, str, str]]:
    """Rebuild scores.csv and the folder of every monitor, agent and set that has logged calls."""
    import check
    import monitor
    monitor.rebuild_scores(cfg)
    runs = {r["run_id"]: r for r in common.read_csv(common.resolve_path(cfg, "selected_runs"))}
    calls = common.resolve_path(cfg, "calls_log")
    scopes = set()
    if calls.exists():
        for line in calls.read_text().splitlines():
            c = json.loads(line)
            r = runs.get(c.get("run_id"))
            if r and not c.get("dry_run"):
                scopes.add((c["monitor"], r["agent_model"], r["role"]))
    for operator, agent, role in sorted(scopes):
        check.export_scope(cfg, operator, agent, role)
    return sorted(scopes)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="other", required=True, help="the other operator's results folder")
    args = ap.parse_args()
    other = Path(args.other).expanduser().resolve()
    if not (other / "cache").is_dir():
        sys.exit(f"{other} has no cache/ folder. Copy the other operator's whole results/ folder, including results/cache/.")
    cfg = common.load_config()
    if other == common.resolve_path(cfg, "cache_dir").parent.resolve():
        sys.exit("That is this computer's own results folder.")
    summary = merge(cfg, other)
    scopes = rebuild(cfg)
    print(f"Answers copied: {summary['answers_copied']}; lines added: {summary['lines_added']}")
    print("Scopes now in results/runs/: " + ", ".join(f"{m}/{a}/{r}" for m, a, r in scopes))


if __name__ == "__main__":
    main()
