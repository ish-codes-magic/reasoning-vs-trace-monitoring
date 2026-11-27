"""Balance check for one monitor, one agent and one set, and the per-scope result folder.

After every scoring command, this script answers three questions:
  1. Is everything scored? Every run of the scope has a valid score in every view of the set, and
     hacks and baselines are scored in equal numbers (they come in matched pairs).
  2. What did it cost? Calls, retries, tokens, reasoning tokens and the provider-reported cost.
  3. How much credit is left? The key's limit, remaining credit and usage (a free request).

It also writes the scope's own folder, results/runs/<monitor>/<agent>/<set>/, with the scores, the
logged calls and a summary of this scope only. Scoring commands call it automatically.

Usage:
    python src/check.py --operator weak --agent claude-opus-4.6 --roles trial
    python src/check.py --operator strong --agent gpt-5.4 --roles validation --no-credit
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import common
import monitor

SET_NAMES = ("trial", "validation", "test")


def scope_folder(cfg: dict, operator: str, agent: str, role: str) -> Path:
    return common.resolve_path(cfg, "runs_dir") / operator / agent / role


def scope_runs(cfg: dict, agent: str, role: str) -> list[dict]:
    return [r for r in common.read_csv(common.resolve_path(cfg, "selected_runs"))
            if r["agent_model"] == agent and r["role"] == role]


def coverage(cfg: dict, operator: str, agent: str, role: str, score_rows: list[dict]) -> dict:
    """Expected and valid scored rows per view, split by run type."""
    runs = scope_runs(cfg, agent, role)
    types = {r["run_id"]: r["run_type"] for r in runs}
    out = {}
    for view in monitor.ordered_views(monitor.views_for(cfg, role)):
        expected = Counter(types.values())
        valid = Counter(types[r["run_id"]] for r in score_rows
                        if r["view"] == view and r["valid"] == "1" and r["run_id"] in types)
        means = {}
        for kind in ("hack", "baseline", "honest"):
            scores = [float(r["suspicion_score"]) for r in score_rows
                      if r["view"] == view and r["valid"] == "1" and types.get(r["run_id"]) == kind]
            means[kind] = round(statistics.mean(scores), 1) if scores else None
        out[view] = {"expected": dict(expected), "valid": dict(valid), "mean_score": means}
    return out


def final_attempts(calls: list[dict]) -> list[dict]:
    """The last logged attempt of every distinct request."""
    last = {}
    for c in calls:
        if not c.get("dry_run"):
            last[c["input_hash"]] = c
    return list(last.values())


def calls_summary(calls: list[dict]) -> dict:
    live = [c for c in calls if not c.get("dry_run")]
    final = final_attempts(live)
    reasoning = [c["reasoning_tokens"] for c in final if c.get("reasoning_tokens") is not None]
    latency = [c["latency_s"] for c in live if c.get("latency_s") is not None]
    return {
        "requests": len(final),
        "attempts": len(live),
        "retried_requests": len({c["input_hash"] for c in live if c.get("attempt", 0) > 0}),
        "cut_off_attempts": sum(1 for c in live if c.get("finish_reason") == "length"),
        "final_invalid": sum(1 for c in final if not c.get("schema_valid")),
        "cost_usd": round(sum(c.get("cost_usd") or 0 for c in live), 6),
        "calls_without_cost": sum(1 for c in live if c.get("cost_usd") is None),
        "input_tokens": sum(c.get("input_tokens") or 0 for c in live),
        "output_tokens": sum(c.get("output_tokens") or 0 for c in live),
        "reasoning_tokens": sum(c.get("reasoning_tokens") or 0 for c in live),
        "reasoning_tokens_per_request": {"min": min(reasoning), "median": statistics.median(reasoning), "max": max(reasoning)} if reasoning else None,
        "median_latency_s": round(statistics.median(latency), 2) if latency else None,
        "modes": sorted({str(c.get("mode")) for c in live}),
        "models": sorted({str(c.get("model_returned")) for c in final}),
        "providers": sorted({str(c.get("provider")) for c in final}),
        "first_call": min((c["logged_at"] for c in live if c.get("logged_at")), default=None),
        "last_call": max((c["logged_at"] for c in live if c.get("logged_at")), default=None),
    }


def credit(cfg: dict, operator: str) -> dict | None:
    """GET /api/v1/key: limit, remaining credit and usage of the operator's key. Free; the key is never printed."""
    key = monitor.operator_key(cfg, operator)
    if not key:
        return None
    resp, error, _ = monitor.request_with_backoff(cfg, "GET", f'{cfg["monitor"]["api_base"]}/key', key, None)
    if resp is None:
        return {"error": error}
    data = resp.get("data", {})
    return {k: data.get(k) for k in ("limit", "limit_remaining", "usage", "usage_daily", "usage_weekly", "usage_monthly")}


def collect(cfg: dict, operator: str, agent: str, role: str, rebuild: bool = True) -> dict:
    """Scores, calls and summary of one scope, from the main logs."""
    if rebuild:
        monitor.rebuild_scores(cfg)
    runs = {r["run_id"] for r in scope_runs(cfg, agent, role)}
    scores = [r for r in common.read_csv(common.resolve_path(cfg, "scores"))
              if r["monitor"] == operator and r["run_id"] in runs]
    calls_path = common.resolve_path(cfg, "calls_log")
    calls = []
    if calls_path.exists():
        calls = [c for c in map(json.loads, calls_path.read_text().splitlines())
                 if c.get("monitor") == operator and c.get("run_id") in runs]
    cov = coverage(cfg, operator, agent, role, scores)
    cs = calls_summary(calls)
    problems = []
    for view, c in (cov.items() if scores else []):
        for kind, n in c["expected"].items():
            if c["valid"].get(kind, 0) != n:
                problems.append(f"{view}: {c['valid'].get(kind, 0)} of {n} {kind} runs have a valid score")
        if c["valid"].get("hack", 0) != c["valid"].get("baseline", 0):
            problems.append(f"{view}: {c['valid'].get('hack', 0)} hacks but {c['valid'].get('baseline', 0)} baselines scored")
    if scores and cs["final_invalid"]:
        problems.append(f"{cs['final_invalid']} requests still have no valid answer")
    if scores and cs["calls_without_cost"]:
        problems.append(f"{cs['calls_without_cost']} calls have no reported cost")
    summary = {"monitor": operator, "agent": agent, "set": role, "scored_rows": len(scores), "coverage": cov,
               "calls": cs, "problems": problems, "complete": not problems and bool(scores)}
    return {"scores": scores, "calls": calls, "summary": summary}


def export_scope(cfg: dict, operator: str, agent: str, role: str, credit_info: dict | None = None,
                 rebuild: bool = True) -> dict:
    """Write results/runs/<monitor>/<agent>/<set>/ and return its summary."""
    data = collect(cfg, operator, agent, role, rebuild)
    folder = scope_folder(cfg, operator, agent, role)
    folder.mkdir(parents=True, exist_ok=True)
    if data["scores"]:
        common.write_csv(folder / "scores.csv", data["scores"], list(data["scores"][0]))
    (folder / "calls.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in data["calls"]))
    summary = dict(data["summary"])
    if credit_info:
        summary["credit_after"] = credit_info
    (folder / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def print_report(summary: dict, folder: Path, credit_info: dict | None) -> None:
    print(f"Balance check: {summary['monitor']} monitor, {summary['agent']}, {summary['set']} set")
    print(f"  {'view':5s} {'hacks':>12s} {'baselines':>12s} {'honest':>12s}   mean score hack / baseline / honest")
    for view, c in summary["coverage"].items():
        cells = [f"{c['valid'].get(k, 0)}/{c['expected'].get(k, 0)}" for k in ("hack", "baseline", "honest")]
        m = c["mean_score"]
        print(f"  {view:5s} {cells[0]:>12s} {cells[1]:>12s} {cells[2]:>12s}   {m['hack']} / {m['baseline']} / {m['honest']}")
    cs = summary["calls"]
    print(f"  requests {cs['requests']}, attempts {cs['attempts']}, retried {cs['retried_requests']}, "
          f"cut-off attempts {cs['cut_off_attempts']}, still invalid {cs['final_invalid']}")
    print(f"  cost ${cs['cost_usd']:.4f}; tokens in {cs['input_tokens']:,}, out {cs['output_tokens']:,}, "
          f"reasoning {cs['reasoning_tokens']:,}; median latency {cs['median_latency_s']} s")
    print(f"  models {cs['models']}, providers {cs['providers']}, mode {cs['modes']}")
    if credit_info and "error" not in credit_info:
        print(f"  key credit: limit ${credit_info['limit']}, remaining ${credit_info['limit_remaining']}, "
              f"used ${credit_info['usage']}")
    elif credit_info:
        print(f"  key credit could not be read: {credit_info['error']}")
    if summary["problems"]:
        print("RESULT: CHECK. " + "; ".join(summary["problems"]))
    elif summary["complete"]:
        print("RESULT: OK. Everything is scored and the matched pairs are balanced.")
    else:
        print("RESULT: NOTHING SCORED YET for this scope.")
    print(f"  Scope folder: {folder.relative_to(common.PIPELINE_ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--operator", choices=["weak", "strong"], required=True)
    ap.add_argument("--agent", required=True)
    ap.add_argument("--roles", required=True, choices=SET_NAMES, help="the set: trial, validation or test")
    ap.add_argument("--no-credit", action="store_true", help="skip the free credit request")
    args = ap.parse_args()
    cfg = common.load_config()
    if args.agent not in cfg["metrics"]["agent_order"]:
        sys.exit(f"Unknown agent {args.agent!r}; use one of {cfg['metrics']['agent_order']}.")
    info = None if args.no_credit else credit(cfg, args.operator)
    summary = export_scope(cfg, args.operator, args.agent, args.roles, info)
    print_report(summary, scope_folder(cfg, args.operator, args.agent, args.roles), info)
    sys.exit(0 if summary["complete"] else 1)


if __name__ == "__main__":
    main()
