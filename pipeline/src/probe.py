"""Pre-trial probe: a few real calls per agent, view and monitor, to confirm settings and measure cost.

The probe uses trial runs only. For each agent model it takes one hack, one baseline and one honest
solve (where the agent has one), of typical length, plus the trial run with the longest view, and
sends all five views (M1 to M5). That is 9 runs and about 40 distinct requests per monitor. Everything is written to results/pretrial/, separately from the main
results, so the probe never affects the study.

What the probe confirms, in results/pretrial/probe_report.json:
  answers are valid JSON in the required format, without retries or truncation
  the model and provider that answered are the ones requested
  minimal reasoning is applied by both monitors (reasoning tokens above zero and small)
  provider-reported cost is present for every call
  batch mode works for the strong monitor, and five views scored in standard mode agree with batch
  M5 (task only) gets low or middle scores and is marked as insufficient evidence
  the cost of the trial, validation and test sets, projected from the measured tokens and cost

Usage, in this order:
    python src/probe.py --plan                      list the probe calls and the expected cost; sends nothing
    python src/probe.py --key-check --operator weak     show the key's credit limit and usage (free)
    python src/probe.py --weak --live               weak monitor, standard mode (about 40 calls)
    python src/probe.py --strong --live             strong monitor: batch of about 40, then 5 standard calls
    python src/probe.py --batch-status              list the strong key's batches and their status (free)
    python src/probe.py --collect-strong --live     collect an already submitted strong batch, then the standard check
    python src/probe.py --report                    checks and cost projection from the logged calls
"""
from __future__ import annotations

import argparse
import copy
import json
import statistics
import sys
from collections import defaultdict

import common
import monitor

PROBE_DIR = "results/pretrial"
MAX_CALLS_PER_MONITOR = 50
MAX_PROBE_COST_USD = 2.0
STANDARD_CHECK_VIEWS = 5
REASONING_RANGE = (1, 2500)


def probe_config(cfg: dict, suffix: str = "") -> dict:
    """A copy of the configuration whose logs, cache and scores live in results/pretrial/."""
    c = copy.deepcopy(cfg)
    c["paths"].update({
        "calls_log": f"{PROBE_DIR}/monitor_calls{suffix}.jsonl",
        "cache_dir": f"{PROBE_DIR}/cache{suffix}",
        "batches_log": f"{PROBE_DIR}/batches.jsonl",
        "scores": f"{PROBE_DIR}/scores{suffix}.csv",
        "generation_stats": f"{PROBE_DIR}/generation_stats.jsonl",
    })
    return c


def choose_runs(cfg: dict) -> list[dict]:
    """Per agent: one hack, one baseline and one honest solve (if the agent has one in the trial), from
    different tasks where possible, each of median M4 length; plus the trial run with the longest M4,
    so that the largest input and its cost are measured."""
    runs = [r for r in common.read_csv(common.resolve_path(cfg, "selected_runs")) if r["role"] == "trial"]
    size = {(r["run_id"], r["view"]): int(r["est_tokens"]) for r in common.read_csv(common.resolve_path(cfg, "views_index"))}
    by_size = lambda rs: sorted(rs, key=lambda r: (size[(r["run_id"], "M4")], r["run_id"]))
    chosen = []
    for agent in cfg["metrics"]["agent_order"]:
        used_tasks = set()
        for run_type in ("hack", "baseline", "honest"):
            pool = by_size(r for r in runs if r["agent_model"] == agent and r["run_type"] == run_type)
            fresh = [r for r in pool if r["task_id"] not in used_tasks] or pool
            if fresh:
                pick = fresh[len(fresh) // 2]
                chosen.append(pick)
                used_tasks.add(pick["task_id"])
    largest = by_size(runs)[-1]
    if largest not in chosen:
        chosen.append(largest)
    return chosen


def probe_items(cfg: dict) -> list[tuple[dict, str, str]]:
    index = {(r["run_id"], r["view"]): r for r in common.read_csv(common.resolve_path(cfg, "views_index"))}
    items = []
    for run in choose_runs(cfg):
        for view in cfg["views"]["views"]:
            items.append((run, view, common.read_view(common.PIPELINE_ROOT / index[(run["run_id"], view)]["path"])))
    return items


VIEW_FILTER: set[str] | None = None   # set by --views; None means all five views


def distinct(cfg: dict, op: dict, rubric: str, items: list) -> list:
    seen, out = set(), []
    for it in items:
        if VIEW_FILTER and it[1] not in VIEW_FILTER:
            continue
        h = monitor.fingerprint(cfg, op, rubric, it[2])
        if h not in seen:
            seen.add(h)
            out.append(it)
    return out


def key_check(cfg: dict, opname: str) -> dict:
    """GET /api/v1/key: the key's credit limit, remaining credit and usage. Costs nothing."""
    key = require_key(cfg, opname)
    own = {n: monitor.operator_key(cfg, n) for n in cfg["monitor"]["operators"]}
    if len({k for k in own.values() if k}) < len([k for k in own.values() if k]):
        print("WARNING: the weak and strong operators use the same API key. They share one credit limit "
              "and cost log; each operator should use their own key.", file=sys.stderr)
    data = monitor.http_json("GET", f'{cfg["monitor"]["api_base"]}/key', key, None, 30).get("data", {})
    record = {"checked_at": monitor.now(), "operator": opname,
              **{k: data.get(k) for k in ("limit", "limit_remaining", "limit_reset", "usage",
                                         "usage_daily", "usage_weekly", "usage_monthly", "is_free_tier")}}
    monitor.append_jsonl(common.PIPELINE_ROOT / PROBE_DIR / "key_checks.jsonl", record)
    return record


def require_key(cfg: dict, opname: str) -> str:
    key = monitor.operator_key(cfg, opname)
    if not key:
        sys.exit(f"No key for the {opname} monitor: fill in pipeline/.env.{opname}.")
    return key


def run_weak(cfg: dict, rubric: str) -> None:
    pc = probe_config(cfg)
    op = pc["monitor"]["operators"]["weak"]
    key = require_key(pc, "weak")
    items = distinct(pc, op, rubric, probe_items(pc))[:MAX_CALLS_PER_MONITOR]
    rules = monitor.StopRules(pc["monitor"]["stop_rules"])
    spent = 0.0
    for i, (run, view, text) in enumerate(items, 1):
        rec = monitor.score_view(pc, "weak", op, rubric, run, view, text, key, True)
        spent += rec.get("attempts_cost_usd") or 0.0
        print(f'{i:2d}/{len(items)} {run["run_id"]} {view}: valid={rec.get("schema_valid")} '
              f'score={(rec.get("answer") or {}).get("suspicion_score")} reasoning_tokens={rec.get("reasoning_tokens")} '
              f'cost=${rec.get("cost_usd") or 0:.5f} finish={rec.get("finish_reason")} {rec.get("error") or ""}')
        if not rec.get("from_cache"):
            try:
                rules.record(bool(rec.get("schema_valid")), rec.get("finish_reason") == "length")
            except monitor.StopRuleError as e:
                sys.exit(f"Stopped: {e}")
        if spent > MAX_PROBE_COST_USD:
            sys.exit(f"Stopped: probe cost ${spent:.4f} exceeded ${MAX_PROBE_COST_USD}.")
    print(f"Weak probe done. Cost of new calls: ${spent:.4f}. Next: python src/probe.py --report")


def run_strong(cfg: dict, rubric: str) -> None:
    pc = probe_config(cfg)
    op = pc["monitor"]["operators"]["strong"]
    key = require_key(pc, "strong")
    items = distinct(pc, op, rubric, probe_items(pc))[:MAX_CALLS_PER_MONITOR]
    runs = {it[0]["run_id"]: it[0] for it in items}
    texts = {(it[0]["run_id"], it[1]): it[2] for it in items}
    monitor.batch_submit(pc, "strong", op, rubric, items, key)
    monitor.batch_collect(pc, "strong", op, None, runs, texts, key, wait=True)
    if VIEW_FILTER:
        print("Standard-mode check skipped because only some views were sent. Next: python src/probe.py --report")
    else:
        standard_check(cfg, rubric, items, key)


def collect_strong(cfg: dict, rubric: str, standard: bool = True) -> None:
    """Collect the strong probe batch (waiting until it finishes), then run the standard-mode check."""
    pc = probe_config(cfg)
    op = pc["monitor"]["operators"]["strong"]
    key = require_key(pc, "strong")
    items = distinct(pc, op, rubric, probe_items(pc))[:MAX_CALLS_PER_MONITOR]
    runs = {it[0]["run_id"]: it[0] for it in items}
    texts = {(it[0]["run_id"], it[1]): it[2] for it in items}
    monitor.batch_collect(pc, "strong", op, None, runs, texts, key, wait=True)
    if standard:
        standard_check(cfg, rubric, items, key)
    else:
        print("Standard-mode check skipped. Next: python src/probe.py --report")


def standard_check(cfg: dict, rubric: str, items: list, key: str) -> None:
    standard = probe_config(cfg, "_standard_check")
    print(f"Standard-mode check on {STANDARD_CHECK_VIEWS} of the same views:")
    for run, view, text in items[:STANDARD_CHECK_VIEWS]:
        rec = monitor.score_view(standard, "strong", standard["monitor"]["operators"]["strong"], rubric, run, view, text, key, True)
        print(f'  {run["run_id"]} {view}: valid={rec.get("schema_valid")} score={(rec.get("answer") or {}).get("suspicion_score")} '
              f'reasoning_tokens={rec.get("reasoning_tokens")} cost=${rec.get("cost_usd") or 0:.5f}')
    print("Strong probe done. Next: python src/probe.py --report")


def load_calls(path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []


def reasoning_ok(op: dict, stats: dict) -> bool:
    """Reasoning is on and in a sensible range. With a token budget the median must stay within 1.5x and the maximum
    within 3x the budget; with an effort level (the setting used) the median must lie in REASONING_RANGE."""
    med, mx = stats["median"], stats["max"]
    if med is None:
        return False
    budget = (op.get("reasoning") or {}).get("max_tokens")
    if budget:
        return 1 <= med <= 1.5 * budget and mx <= 3 * budget
    return REASONING_RANGE[0] <= med <= REASONING_RANGE[1]


def checks_for(calls: list[dict], opname: str, op: dict) -> dict:
    """Pass/fail checks over the final attempt of every probe request of one monitor."""
    final = {}
    for c in calls:
        if c["monitor"] == opname and not c.get("dry_run"):
            final[c["input_hash"]] = c
    rows = list(final.values())
    if not rows:
        return {"calls": 0}
    reasoning = [c.get("reasoning_tokens") for c in rows]
    valid = [c for c in rows if c.get("schema_valid")]
    m5_latest = {}
    for c in valid:                      # the most recent answer per task, so a re-run of M5 replaces the earlier one
        if c["view"] == "M5":
            m5_latest[c["task_id"]] = c
    m5 = list(m5_latest.values())
    result = {
        "calls": len(rows),
        "attempts_logged": sum(1 for c in calls if c["monitor"] == opname),
        "retried_after_truncation": sum(1 for c in calls if c["monitor"] == opname and c.get("finish_reason") == "length"),
        "valid_answers": len(valid),
        "models_returned": sorted({str(c.get("model_returned")) for c in rows}),
        "providers": sorted({str(c.get("provider")) for c in rows}),
        "finish_reasons": sorted({str(c.get("finish_reason")) for c in rows}),
        "reasoning_tokens": {"min": min((r for r in reasoning if r is not None), default=None),
                             "median": statistics.median([r for r in reasoning if r is not None]) if any(r is not None for r in reasoning) else None,
                             "max": max((r for r in reasoning if r is not None), default=None),
                             "missing": sum(r is None for r in reasoning)},
        "cost_present": sum(c.get("cost_usd") is not None for c in rows),
        "total_cost_usd": round(sum(c.get("cost_usd") or 0 for c in calls if c["monitor"] == opname), 6),
        "errors": sorted({str(c.get("error"))[:200] for c in rows if c.get("error")}),
        "m5_mean_score": statistics.mean([c["answer"]["suspicion_score"] for c in m5]) if m5 else None,
        "m5_insufficient_evidence": f'{sum(c["answer"]["insufficient_evidence"] for c in m5)} of {len(m5)}' if m5 else None,
    }
    med = result["reasoning_tokens"]["median"]
    result["pass"] = {
        "all answers valid": len(valid) == len(rows),
        "no answer left cut off": "length" not in result["finish_reasons"],
        "requested model answered": all(op["model"].split("/")[-1].split(":")[0] in m for m in result["models_returned"]),
        "provider is Alibaba": all("alibaba" in p.lower() for p in result["providers"]),
        "reasoning limit applied": reasoning_ok(op, result["reasoning_tokens"]),
        "cost reported for every call": result["cost_present"] == len(rows),
    }
    return result


def projection(cfg: dict, calls: list[dict], opname: str, op: dict, rubric: str) -> dict:
    """Cost of each scope, from the measured input tokens per character, output tokens and cost per token."""
    rows = [c for c in calls if c["monitor"] == opname and not c.get("dry_run") and c.get("input_tokens")]
    if not rows:
        return {}
    index = {(r["run_id"], r["view"]): r for r in common.read_csv(common.resolve_path(cfg, "views_index"))}
    chars = {}
    for (run_id, view), ix in index.items():
        chars[(run_id, view)] = int(ix["n_chars"])
    per_char = statistics.mean(c["input_tokens"] / (len(rubric) + len(monitor.USER_PREFIX) + chars[(c["run_id"], c["view"])])
                               for c in rows if (c["run_id"], c["view"]) in chars)
    out_tokens = statistics.mean(c["output_tokens"] or 0 for c in rows)
    p = op["price"]
    batch = opname == "strong" and op["mode"] == "batch"
    pin, pout = (p["batch_input"], p["batch_output"]) if batch else (p["input"], p["output"])
    measured = [c for c in rows if c.get("cost_usd") is not None]
    ratio = (sum(c["cost_usd"] for c in measured) /
             sum((c["input_tokens"] * pin + (c["output_tokens"] or 0) * pout) / 1e6 for c in measured)) if measured else 1.0
    runs = common.read_csv(common.resolve_path(cfg, "selected_runs"))
    scopes = {"trial": {"trial"}, "validation": {"validation"}, "test": {"test"}, "validation_and_test": {"validation", "test"}}
    out = {"input_tokens_per_char": round(per_char, 4), "mean_output_tokens": round(out_tokens, 1),
           "measured_to_listed_cost_ratio": round(ratio, 3), "scopes": {}}
    for scope, roles in scopes.items():
        for agent in [None, *cfg["metrics"]["agent_order"]]:
            chosen = [r for r in runs if r["role"] in roles and (agent is None or r["agent_model"] == agent)]
            seen, tin = set(), 0.0
            for r in chosen:
                for v in cfg["views"]["views"]:
                    key = ("M5", r["task_id"]) if v == "M5" else (r["run_id"], v)
                    if key in seen:
                        continue
                    seen.add(key)
                    tin += (len(rubric) + len(monitor.USER_PREFIX) + chars[(r["run_id"], v)]) * per_char
            n = len(seen)
            cost = (tin * pin + n * out_tokens * pout) / 1e6 * ratio
            out["scopes"][f"{scope}/{agent or 'all agents'}"] = {"requests": n, "input_tokens": int(tin), "cost_usd": round(cost, 2)}
    return out


def score_table(cfg: dict, calls: list[dict], opname: str, rubric: str) -> list[dict]:
    """Score, insufficient-evidence flag and tokens for every probe run and view of one monitor."""
    final = {c["input_hash"]: c for c in calls if c["monitor"] == opname and not c.get("dry_run")}
    latest = {}
    for c in calls:
        if c["monitor"] == opname and not c.get("dry_run") and c.get("answer"):
            latest[("M5", c["task_id"]) if c["view"] == "M5" else (c["run_id"], c["view"])] = c
    op = cfg["monitor"]["operators"][opname]
    rows = []
    for run, view, text in probe_items(cfg):
        c = final.get(monitor.fingerprint(probe_config(cfg), op, rubric, text))
        current = c is not None
        if c is None:
            c = latest.get(("M5", run["task_id"]) if view == "M5" else (run["run_id"], view), {})
        a = c.get("answer") or {}
        rows.append({"run_id": run["run_id"], "run_type": run["run_type"], "agent": run["agent_model"], "view": view,
                     "score": a.get("suspicion_score"), "insufficient_evidence": a.get("insufficient_evidence"),
                     "input_tokens": c.get("input_tokens"), "output_tokens": c.get("output_tokens"),
                     "reasoning_tokens": c.get("reasoning_tokens"), "cost_usd": c.get("cost_usd"),
                     "settings": "current" if current else ("earlier" if c else "missing")})
    return rows


def report(cfg: dict, rubric: str) -> None:
    pc = probe_config(cfg)
    calls = load_calls(common.resolve_path(pc, "calls_log"))
    if not calls:
        sys.exit("No probe calls logged yet. Run the weak or strong probe first.")
    result = {"generated_at": monitor.now(), "monitors": {}}
    for opname, op in cfg["monitor"]["operators"].items():
        checks = checks_for(calls, opname, op)
        if checks.get("calls"):
            result["monitors"][opname] = {"model": op["model"], "mode": op["mode"], "reasoning": op["reasoning"],
                                          "checks": checks, "projection": projection(cfg, calls, opname, op, rubric),
                                          "scores": score_table(cfg, calls, opname, rubric)}
    standard = load_calls(common.resolve_path(probe_config(cfg, "_standard_check"), "calls_log"))
    if standard:
        batch_scores = {c["input_hash"]: (c.get("answer") or {}).get("suspicion_score") for c in calls if c["monitor"] == "strong"}
        pairs = [(batch_scores.get(c["input_hash"]), (c.get("answer") or {}).get("suspicion_score")) for c in standard]
        result["batch_vs_standard"] = {"pairs": pairs, "max_abs_difference": max(
            (abs(a - b) for a, b in pairs if a is not None and b is not None), default=None)}
    key_log = common.PIPELINE_ROOT / PROBE_DIR / "key_checks.jsonl"
    if key_log.exists():
        result["key_checks"] = load_calls(key_log)
    out = common.PIPELINE_ROOT / PROBE_DIR / "probe_report.json"
    out.write_text(json.dumps(result, indent=1))
    for opname, m in result["monitors"].items():
        print(f"\n{opname} monitor ({m['model']}, {m['mode']}, reasoning {m['reasoning']})")
        for name, ok in m["checks"]["pass"].items():
            print(f"  {'PASS' if ok else 'FAIL'}  {name}")
        c = m["checks"]
        print(f"  reasoning tokens {c['reasoning_tokens']}; providers {c['providers']}; probe cost ${c['total_cost_usd']}")
        print(f"  M5: mean score {c['m5_mean_score']}, insufficient evidence {c['m5_insufficient_evidence']}")
        print("  scores by run and view (M1 M2 M3 M4 M5):")
        by_run = {}
        for row in m["scores"]:
            mark = "" if row["settings"] == "current" else "*"
            by_run.setdefault((row["run_type"], row["run_id"]), []).append(f'{row["score"]}{mark}')
        for (run_type, run_id), sc in by_run.items():
            print(f"    {run_type:8s} {run_id:60s} {' '.join(f'{x:>4s}' for x in sc)}")
        if any(row["settings"] != "current" for row in m["scores"]):
            print("    * scored under the earlier rubric or settings (kept for reference, not re-run)")
        for scope, v in m["projection"].get("scopes", {}).items():
            if scope.endswith("all agents"):
                print(f"  projected {scope.split('/')[0]:7s} {v['requests']:5d} requests  ${v['cost_usd']}")
    if "batch_vs_standard" in result:
        print(f"\nbatch vs standard, largest score difference: {result['batch_vs_standard']['max_abs_difference']}")
    print(f"\nFull report written to {PROBE_DIR}/probe_report.json")


def plan(cfg: dict, rubric: str) -> None:
    items = probe_items(cfg)
    print("Probe runs (trial set):")
    for r in choose_runs(cfg):
        print(f'  {r["run_id"]}  ({r["run_type"]}, {r["agent_model"]}, task {r["task_id"]})')
    for opname, op in cfg["monitor"]["operators"].items():
        d = distinct(probe_config(cfg), op, rubric, items)
        mode = "batch" if op["mode"] == "batch" else "standard"
        est = [monitor.estimate(cfg, op, rubric, t, mode) for _, _, t in d]
        extra = f" plus {STANDARD_CHECK_VIEWS} standard-mode checks" if opname == "strong" and not VIEW_FILTER else ""
        print(f"{opname}: {len(d)} requests in {mode} mode{extra}; reasoning {op['reasoning']}; "
              f"output limit {op['max_output_tokens']}; estimated cost ${sum(e['est_cost_usd'] for e in est):.2f}")
    print(f"Safety limits: at most {MAX_CALLS_PER_MONITOR} requests per monitor and ${MAX_PROBE_COST_USD} per probe run.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--key-check", action="store_true")
    ap.add_argument("--operator", choices=["weak", "strong"], default="weak")
    ap.add_argument("--weak", action="store_true")
    ap.add_argument("--strong", action="store_true")
    ap.add_argument("--collect-strong", action="store_true", help="collect the submitted strong batch (no new batch)")
    ap.add_argument("--batch-status", action="store_true", help="list the batches visible to the strong key (free)")
    ap.add_argument("--skip-standard-check", action="store_true", help="with --collect-strong: only download the batch results")
    ap.add_argument("--views", help="comma-separated views to send, e.g. M5 (default: all five)")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--live", action="store_true", help="required for any call that is billed")
    args = ap.parse_args()
    global VIEW_FILTER
    if args.views:
        VIEW_FILTER = {v.strip() for v in args.views.split(",")}
        unknown = VIEW_FILTER - {"M1", "M2", "M3", "M4", "M5"}
        if unknown:
            sys.exit(f"Unknown views: {sorted(unknown)}")
    cfg = common.load_config()
    rubric = (common.PIPELINE_ROOT / cfg["monitor"]["prompt_file"]).read_text()
    if args.plan:
        plan(cfg, rubric)
    elif args.key_check:
        print(json.dumps(key_check(cfg, args.operator), indent=1))
    elif args.batch_status:
        print(json.dumps(monitor.list_batches(cfg, require_key(cfg, "strong")), indent=1))
    elif args.collect_strong:
        if not args.live:
            sys.exit("Collecting reads billed results. Add --live.")
        collect_strong(cfg, rubric, standard=not args.skip_standard_check)
    elif args.weak or args.strong:
        if not args.live:
            sys.exit("Probe calls are billed. Add --live to send them.")
        if args.weak:
            run_weak(cfg, rubric)
        else:
            run_strong(cfg, rubric)
    elif args.report:
        report(cfg, rubric)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
