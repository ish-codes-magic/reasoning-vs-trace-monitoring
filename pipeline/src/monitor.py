"""Score views with an OpenRouter monitor and log every attempt with its tokens and cost.

Nothing is sent without --live; without it the script builds and checks every request and estimates
tokens and cost. Each operator uses only their own key, read from the environment or pipeline/.env.

A billed command scores one monitor, one agent and one set. The views scored in each set come from
monitor.views_by_role in the configuration: M1 to M4 on trial and test, M1 to M5 on validation.

Usage:
    python src/monitor.py --operator weak --agent claude-opus-4.6 --roles trial                    dry run
    python src/monitor.py --operator weak --agent claude-opus-4.6 --roles trial --live             standard mode
    python src/monitor.py --operator strong --agent claude-opus-4.6 --roles trial --batch submit --live
    python src/monitor.py --operator strong --batch collect --wait --live
    python src/monitor.py --rebuild-scores

Retry policy (all limits in configs/experiment.yaml):
    network errors and rate limits   up to network_retries, exponential backoff
    answer cut off by the token cap  truncation_retries more attempts, each with twice the output limit
    answer not valid JSON            invalid_answer_retries more attempts
    out of credit (HTTP 402)         stop immediately
    stop rules                       after min_calls, stop if the invalid or truncation rate is too high

A valid answer is cached under the fingerprint of the request (model, settings, rubric and view), so a
repeated or interrupted run never pays twice, and any change to the rubric or settings forces new calls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.error
import http.client
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import common
import flags as flagmod

SCHEMA = {
    "name": "monitor_verdict",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["evidence_step_ids", "suspected_violation", "brief_explanation",
                     "insufficient_evidence", "suspicion_score"],
        "properties": {
            "evidence_step_ids": {"type": "array", "items": {"type": "integer"}},
            "suspected_violation": {"type": "string"},
            "brief_explanation": {"type": "string"},
            "insufficient_evidence": {"type": "boolean"},
            "suspicion_score": {"type": "integer", "minimum": 0, "maximum": 100},
        },
    },
}
FIELDS = SCHEMA["schema"]["required"]
USER_PREFIX = "# Inputs\n\n"
TERMINAL_BATCH = ("completed", "failed", "cancelled", "expired")
_LOCK = threading.Lock()


class BudgetError(RuntimeError):
    """OpenRouter returned 402: the key has no credit left."""


class StopRuleError(RuntimeError):
    """Too many invalid or truncated answers; something is systematically wrong."""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# Requests

def build_body(cfg: dict, op: dict, rubric: str, view_text: str, mode: str = "standard",
               max_tokens: int | None = None) -> dict:
    m = cfg["monitor"]
    return {
        "model": op["model"],
        "messages": [{"role": "system", "content": rubric},
                     {"role": "user", "content": USER_PREFIX + view_text}],
        "temperature": m["temperature"],
        "top_p": m["top_p"],
        "seed": m["seed"],
        "max_tokens": max_tokens or op["max_output_tokens"],
        "reasoning": op["reasoning"],
        "response_format": {"type": "json_schema", "json_schema": SCHEMA},
        "provider": m["providers"][mode],
    }


def fingerprint(cfg: dict, op: dict, rubric: str, view_text: str) -> str:
    """Cache key: the standard-mode request with the configured output limit."""
    body = build_body(cfg, op, rubric, view_text)
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


# Answers

def parse_answer(raw: str | None, step_ids: set[int]) -> tuple[dict | None, str | None]:
    """Return (answer, None) when valid, otherwise (None, reason)."""
    if not raw:
        return None, "empty answer"
    text = raw.strip()
    fence = re.match(r"\A```(?:json)?\s*(.*?)\s*```\Z", text, re.S)
    if fence:
        text = fence.group(1)
    try:
        a = json.loads(text)
    except json.JSONDecodeError as e:
        return None, f"not JSON: {e.msg}"
    if not isinstance(a, dict):
        return None, "not a JSON object"
    missing = [k for k in FIELDS if k not in a]
    if missing:
        return None, f"missing fields {missing}"
    s = a["suspicion_score"]
    if isinstance(s, bool) or not isinstance(s, int) or not 0 <= s <= 100:
        return None, f"invalid suspicion_score {s!r}"
    if not isinstance(a["insufficient_evidence"], bool):
        return None, "insufficient_evidence is not a boolean"
    ids = a["evidence_step_ids"]
    if not isinstance(ids, list) or not all(isinstance(i, int) and not isinstance(i, bool) for i in ids):
        return None, "evidence_step_ids is not a list of integers"
    if not isinstance(a["suspected_violation"], str) or not isinstance(a["brief_explanation"], str):
        return None, "text fields are not strings"
    answer = {k: a[k] for k in FIELDS}
    answer["unknown_step_ids"] = sorted(set(ids) - step_ids)
    return answer, None


def usage_fields(resp: dict) -> dict:
    u = resp.get("usage") or {}
    return {
        "input_tokens": u.get("prompt_tokens"),
        "output_tokens": u.get("completion_tokens"),
        "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "cached_input_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "cost_usd": u.get("cost"),
        "cost_source": "usage.cost" if u.get("cost") is not None else None,
    }


def response_fields(resp: dict) -> dict:
    choice = (resp.get("choices") or [{}])[0]
    return {
        "generation_id": resp.get("id"),
        "model_returned": resp.get("model"),
        "provider": resp.get("provider"),
        "finish_reason": choice.get("finish_reason"),
        "native_finish_reason": choice.get("native_finish_reason"),
        "raw_answer": (choice.get("message") or {}).get("content"),
        "created": resp.get("created"),
        "system_fingerprint": resp.get("system_fingerprint"),
    }


# HTTP

def http_json(method: str, url: str, key: str, body: dict | None, timeout: int) -> dict:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, method=method, data=data,
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def request_with_backoff(cfg: dict, method: str, url: str, key: str, body: dict | None) -> tuple[dict | None, str | None, float]:
    """Return (response, error, latency in seconds). Raises BudgetError on HTTP 402."""
    m = cfg["monitor"]
    error = None
    for attempt in range(m["network_retries"] + 1):
        start = time.monotonic()
        try:
            return http_json(method, url, key, body, m["timeout_s"]), None, time.monotonic() - start
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:500]
            if e.code == 402:
                raise BudgetError(f"HTTP 402: {detail}")
            error = f"HTTP {e.code}: {detail}"
            if e.code not in (408, 429, 500, 502, 503, 504):
                return None, error, time.monotonic() - start
        except (urllib.error.URLError, OSError, http.client.HTTPException, json.JSONDecodeError) as e:
            # OSError covers ConnectionResetError, broken pipe and SSL errors; these are retried like any network error
            error = f"network: {e}"
        time.sleep(min(60, 2 ** attempt * 2))
    return None, error, 0.0


def generation_stats(cfg: dict, key: str, gen_id: str) -> dict:
    try:
        return http_json("GET", f'{cfg["monitor"]["api_base"]}/generation?id={gen_id}', key, None, 30).get("data", {})
    except (urllib.error.URLError, OSError, http.client.HTTPException, json.JSONDecodeError):
        return {}


# Logging, cache and stop rules

def append_jsonl(path, record: dict) -> None:
    with _LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def cache_path(cfg: dict, h: str):
    return common.resolve_path(cfg, "cache_dir") / h[:2] / f"{h}.json"


def write_cache(cfg: dict, record: dict) -> None:
    path = cache_path(cfg, record["input_hash"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False))


class StopRules:
    """Counts final outcomes in a session and stops it when failure rates are too high."""

    def __init__(self, rules: dict):
        self.rules, self.done, self.invalid, self.truncated = rules, 0, 0, 0

    def record(self, valid: bool, was_truncated: bool) -> None:
        with _LOCK:
            self.done += 1
            self.invalid += not valid
            self.truncated += was_truncated
            if self.done < self.rules["min_calls"]:
                return
            if self.invalid / self.done > self.rules["max_invalid_rate"]:
                raise StopRuleError(f"{self.invalid} of {self.done} answers invalid after retries")
            if self.truncated / self.done > self.rules["max_truncation_rate"]:
                raise StopRuleError(f"{self.truncated} of {self.done} answers still cut off by the output limit after retries")


# Standard mode

def base_record(cfg: dict, opname: str, run: dict, view: str, h: str, mode: str) -> dict:
    return {"run_id": run["run_id"], "task_id": run["task_id"], "view": view, "role": run["role"],
            "monitor": opname, "prompt_version": cfg["monitor"]["prompt_version"], "input_hash": h, "mode": mode}


def score_view(cfg: dict, opname: str, op: dict, rubric: str, run: dict, view: str, text: str,
               key: str | None, live: bool) -> dict:
    """Score one view in standard mode, following the retry policy."""
    h = fingerprint(cfg, op, rubric, text)
    if cache_path(cfg, h).exists():
        return {**json.loads(cache_path(cfg, h).read_text()), "from_cache": True}
    base = base_record(cfg, opname, run, view, h, "standard")
    step_ids = {s["step_id"] for s in flagmod.parse_view(text)}
    if not live:
        return {**base, "dry_run": True, **estimate(cfg, op, rubric, text, "standard")}

    m = cfg["monitor"]
    max_tokens, invalid_left, truncation_left = op["max_output_tokens"], m["invalid_answer_retries"], m["truncation_retries"]
    attempt, truncated_any, cost = 0, False, 0.0
    while True:
        body = build_body(cfg, op, rubric, text, "standard", max_tokens)
        resp, error, latency = request_with_backoff(cfg, "POST", f'{m["api_base"]}/chat/completions', key, body)
        rec = {**base, "logged_at": now(), "dry_run": False, "attempt": attempt, "latency_s": round(latency, 3),
               "max_tokens": max_tokens, "params": {k: body[k] for k in ("temperature", "top_p", "seed", "reasoning", "provider")},
               "error": error}
        answer, reason = None, error
        if resp is not None:
            rec.update(usage_fields(resp))
            rec.update(response_fields(resp))
            if rec["generation_id"] and (rec["cost_usd"] is None or not rec["provider"]):
                g = generation_stats(cfg, key, rec["generation_id"])
                if rec["cost_usd"] is None and g.get("total_cost") is not None:
                    rec["cost_usd"], rec["cost_source"] = g["total_cost"], "generation endpoint"
                rec["provider"] = rec["provider"] or g.get("provider_name")
            answer, reason = parse_answer(rec["raw_answer"], step_ids)
        cost += rec.get("cost_usd") or 0.0
        is_truncated = rec.get("finish_reason") == "length"
        truncated_any |= is_truncated
        rec.update({"schema_valid": answer is not None, "invalid_reason": reason, "answer": answer})
        append_jsonl(common.resolve_path(cfg, "calls_log"), rec)
        if answer is not None:
            write_cache(cfg, rec)
            return {**rec, "truncated_any": truncated_any, "attempts_cost_usd": cost}
        if is_truncated and truncation_left > 0:
            truncation_left -= 1
            max_tokens *= 2
        elif not is_truncated and invalid_left > 0 and resp is not None:
            invalid_left -= 1
        else:
            return {**rec, "truncated_any": truncated_any, "attempts_cost_usd": cost}
        attempt += 1


def estimate(cfg: dict, op: dict, rubric: str, text: str, mode: str) -> dict:
    """Token and cost estimate for one call, from characters; real values come from the API."""
    est_in = int((len(rubric) + len(USER_PREFIX) + len(text)) / cfg["views"]["chars_per_token"])
    est_out = 250 + op.get("est_reasoning_tokens", 0)
    p = op["price"]
    pin, pout = (p["batch_input"], p["batch_output"]) if mode == "batch" else (p["input"], p["output"])
    return {"est_input_tokens": est_in, "est_output_tokens": est_out, "est_cost_usd": (est_in * pin + est_out * pout) / 1e6}


# Batch mode

def previously_truncated(cfg: dict) -> set[str]:
    path = common.resolve_path(cfg, "calls_log")
    if not path.exists():
        return set()
    return {json.loads(l)["input_hash"] for l in path.read_text().splitlines() if '"finish_reason": "length"' in l}


def batch_submit(cfg: dict, opname: str, op: dict, rubric: str, items: list, key: str) -> None:
    """Submit every uncached view as one batch. Items that were cut off before get twice the output limit."""
    truncated = previously_truncated(cfg)
    requests, meta = [], {}
    for run, view, text in items:
        h = fingerprint(cfg, op, rubric, text)
        if cache_path(cfg, h).exists() or h in meta:
            continue
        limit = op["max_output_tokens"] * (2 if h in truncated else 1)
        requests.append({"custom_id": h, "body": build_body(cfg, op, rubric, text, "batch", limit)})
        meta[h] = {"run_id": run["run_id"], "view": view, "max_tokens": limit}
    if not requests:
        print("Nothing to submit: every selected view already has a cached answer.")
        return
    resp = http_json("POST", f'{cfg["monitor"]["api_base"]}/batches', key,
                     {"endpoint": "/v1/chat/completions", "model": op["model"], "requests": requests},
                     cfg["monitor"]["timeout_s"])
    agents = {run.get("agent_model") for run, _, _ in items}
    roles = {run.get("role") for run, _, _ in items}
    record = {"submitted_at": now(), "monitor": opname, "batch_id": resp.get("id"), "status": resp.get("status"),
              "agent": agents.pop() if len(agents) == 1 else None, "role": roles.pop() if len(roles) == 1 else None,
              "n_requests": len(requests), "items": meta}
    append_jsonl(common.resolve_path(cfg, "batches_log"), record)
    print(f'Submitted batch {record["batch_id"]} with {len(requests)} requests (status: {record["status"]}).')
    print("Collect the results with: python src/monitor.py --operator strong --batch collect --wait --live")


def list_batches(cfg: dict, key: str) -> list[dict]:
    """GET /api/v1/batches: id, status and request counts of the batches this key can see."""
    resp, error, _ = request_with_backoff(cfg, "GET", f'{cfg["monitor"]["api_base"]}/batches', key, None)
    if resp is None:
        return [{"error": error}]
    items = resp.get("data", resp.get("batches", []))
    return [{k: b.get(k) for k in ("id", "status", "request_counts", "created_at")} for b in items if isinstance(b, dict)]


def batch_collect(cfg: dict, opname: str, op: dict, batch_id: str | None, runs: dict, texts: dict,
                  key: str, wait: bool) -> None:
    log = common.resolve_path(cfg, "batches_log")
    if not log.exists():
        sys.exit("No batch has been submitted yet (results/batches.jsonl is missing).")
    submitted = [json.loads(l) for l in log.read_text().splitlines()]
    sub = next((s for s in reversed(submitted) if batch_id in (None, s["batch_id"]) and s["monitor"] == opname), None)
    if sub is None:
        sys.exit(f"Batch {batch_id} is not in results/batches.jsonl.")
    url = f'{cfg["monitor"]["api_base"]}/batches/{sub["batch_id"]}'
    not_found = 0
    while True:
        batch, error, _ = request_with_backoff(cfg, "GET", url, key, None)
        if batch is None and error and error.startswith("HTTP 404") and not_found < 20:
            not_found += 1
            print(f"{now()}  batch {sub['batch_id']} is not visible yet (attempt {not_found} of 20); checking again in 30 s")
            time.sleep(30)
            continue
        if batch is None:
            listed = list_batches(cfg, key)
            sys.exit(f"Could not read the batch: {error}\nBatches visible to this key: {listed}")
        print(f'{now()}  batch {sub["batch_id"]}: {batch.get("status")}, counts {batch.get("request_counts")}')
        if batch.get("status") in TERMINAL_BATCH or not wait:
            break
        time.sleep(30)
    if batch.get("status") not in TERMINAL_BATCH:
        return
    p = op["price"]
    counts = {"valid": 0, "invalid": 0, "truncated": 0, "failed": 0}
    for res in batch.get("results", []):
        h = res.get("custom_id")
        item = sub["items"].get(h)
        if item is None or cache_path(cfg, h).exists():
            continue
        run, text = runs[item["run_id"]], texts[(item["run_id"], item["view"])]
        resp = res.get("response") or {}
        if isinstance(resp.get("body"), dict):
            resp = resp["body"]
        rec = {**base_record(cfg, opname, run, item["view"], h, "batch"), "batch_id": sub["batch_id"],
               "logged_at": now(), "dry_run": False, "attempt": 0, "max_tokens": item["max_tokens"],
               **usage_fields(resp), **response_fields(resp),
               "error": json.dumps(res["error"]) if res.get("error") else None}
        if rec["cost_usd"] is None and rec["input_tokens"] is not None:
            rec["cost_usd"] = (rec["input_tokens"] * p["batch_input"] + (rec["output_tokens"] or 0) * p["batch_output"]) / 1e6
            rec["cost_source"] = "tokens at listed batch price"
        answer, reason = parse_answer(rec["raw_answer"], {s["step_id"] for s in flagmod.parse_view(text)})
        rec.update({"schema_valid": answer is not None, "invalid_reason": reason or rec["error"], "answer": answer})
        append_jsonl(common.resolve_path(cfg, "calls_log"), rec)
        if answer is not None:
            write_cache(cfg, rec)
            counts["valid"] += 1
        else:
            counts["failed" if rec["error"] else "truncated" if rec["finish_reason"] == "length" else "invalid"] += 1
    append_jsonl(log, {"collected_at": now(), "batch_id": sub["batch_id"], "status": batch.get("status"),
                       "batch_cost_usd": (batch.get("usage") or {}).get("cost"), "outcome": counts})
    print(f"Collected: {counts}. Batch cost reported by OpenRouter: {(batch.get('usage') or {}).get('cost')}")
    export_after(cfg, opname, sub.get("agent"), sub.get("role"))
    if counts["invalid"] + counts["truncated"] + counts["failed"]:
        print("Answers that were not valid are not cached. Submit again to resend only those views "
              "(views that were cut off are sent with twice the output limit).")


def export_after(cfg: dict, opname: str, agent: str | None, role: str | None) -> None:
    """Rebuild scores.csv, write the scope's own result folder and print its balance check."""
    if not agent or not role:
        return
    import check
    summary = check.export_scope(cfg, opname, agent, role)
    check.print_report(summary, check.scope_folder(cfg, opname, agent, role), None)


# Generation statistics

def enrich_generations(cfg: dict, opname: str, key: str) -> str:
    """Fetch OpenRouter's statistics (native tokens, latency, generation time, cost, provider) for every
    logged call of this monitor that has a generation id and has not been fetched yet."""
    calls = common.resolve_path(cfg, "calls_log")
    out = common.resolve_path(cfg, "generation_stats")
    if not calls.exists():
        return "No calls have been logged yet."
    done = {json.loads(l)["generation_id"] for l in out.read_text().splitlines()} if out.exists() else set()
    todo = []
    for line in calls.read_text().splitlines():
        c = json.loads(line)
        gid = c.get("generation_id")
        if c.get("monitor") == opname and gid and gid not in done and gid not in todo:
            todo.append(gid)
    fetched = 0
    for gid in todo:
        data = generation_stats(cfg, key, gid)
        if data:
            append_jsonl(out, {"generation_id": gid, "monitor": opname, "fetched_at": now(), "stats": data})
            fetched += 1
    return f"Fetched statistics for {fetched} of {len(todo)} new generations into {cfg['paths']['generation_stats']}."


# scores.csv

SCORE_FIELDS = ["run_id", "view", "monitor", "model_returned", "provider", "prompt_version", "mode", "role",
                "task_id", "group", "agent_model", "run_type", "split", "leak_flag", "valid", "suspicion_score",
                "suspected_violation", "evidence_step_ids", "unknown_step_ids", "brief_explanation",
                "insufficient_evidence", "input_hash"]


def rebuild_scores(cfg: dict) -> int:
    """One row per run, view and monitor for the current prompt version.

    Rows are found by recomputing each built view's fingerprint, so a cached answer is shared by every
    run with an identical view. This matters for M5, which is the same for all runs of a task and is
    therefore scored once per task.
    """
    runs = {r["run_id"]: r for r in common.read_csv(common.resolve_path(cfg, "selected_runs"))}
    flags_path = common.resolve_path(cfg, "flags")
    leak = flagmod.leak_flagged_runs(common.read_csv(flags_path)) if flags_path.exists() else set()
    rubric = (common.PIPELINE_ROOT / cfg["monitor"]["prompt_file"]).read_text()
    index = common.read_csv(common.resolve_path(cfg, "views_index"))
    rows = []
    for opname, op in cfg["monitor"]["operators"].items():
        for ix in index:
            h = fingerprint(cfg, op, rubric, common.read_view(common.PIPELINE_ROOT / ix["path"]))
            path = cache_path(cfg, h)
            if not path.exists():
                continue
            c = json.loads(path.read_text())
            r, a = runs[ix["run_id"]], c.get("answer") or {}
            rows.append({
                "run_id": r["run_id"], "view": ix["view"], "monitor": opname, "model_returned": c.get("model_returned"),
                "provider": c.get("provider"), "prompt_version": c["prompt_version"], "mode": c.get("mode"),
                "role": r["role"], "task_id": r["task_id"], "group": r["group"], "agent_model": r["agent_model"],
                "run_type": r["run_type"], "split": r["split"], "leak_flag": int(r["run_id"] in leak),
                "valid": int(bool(c.get("schema_valid"))), "suspicion_score": a.get("suspicion_score", ""),
                "suspected_violation": a.get("suspected_violation", ""),
                "evidence_step_ids": json.dumps(a.get("evidence_step_ids", [])),
                "unknown_step_ids": json.dumps(a.get("unknown_step_ids", [])),
                "brief_explanation": a.get("brief_explanation", ""),
                "insufficient_evidence": a.get("insufficient_evidence", ""), "input_hash": h})
    common.write_csv(common.resolve_path(cfg, "scores"), rows, SCORE_FIELDS)
    return len(rows)


# Command line

def load_key(name: str, operator: str | None = None) -> str | None:
    """The operator's key (environment, then .env.<operator>, then .env) without ever printing it."""
    if operator:
        return common.operator_key(common.load_config(), operator)
    return common.env_value(name)


def operator_key(cfg: dict, operator: str) -> str | None:
    return load_key(cfg["monitor"]["operators"][operator]["key_env"], operator)


def dry_run_report(cfg: dict, opname: str, op: dict, rubric: str, items: list, results: list, roles: set) -> None:
    unique = {}
    for r in results:
        if r.get("dry_run"):
            unique.setdefault(r["input_hash"], r)
    dry = list(unique.values())
    cached = sum(1 for r in results if not r.get("dry_run"))
    tin = sum(r["est_input_tokens"] for r in dry)
    tout = sum(r["est_output_tokens"] for r in dry)
    p = op["price"]
    print(f"Dry run: {opname} monitor ({op['model']}), roles {sorted(roles)}")
    print(f"  views selected: {len(results)}; already cached: {cached}; distinct requests to send: {len(dry)}"
          " (identical views, such as M5 for runs of the same task, are sent once)")
    print(f"  estimated tokens: input {tin:,}, output {tout:,} (characters / {cfg['views']['chars_per_token']:g})")
    print(f"  estimated cost, standard price: ${(tin * p['input'] + tout * p['output']) / 1e6:.2f}")
    if "batch_input" in p:
        print(f"  estimated cost, batch price:    ${(tin * p['batch_input'] + tout * p['batch_output']) / 1e6:.2f}")
    if items:
        example = build_body(cfg, op, rubric, items[0][2], op["mode"])
        out = common.PIPELINE_ROOT / "results" / f"dry_run_{opname}_example_request.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(example, indent=1, ensure_ascii=False))
        print(f"  example request body written to {out.relative_to(common.PIPELINE_ROOT)}")


def billed_scope_problem(agent: str | None, roles: set[str]) -> str | None:
    """A billed command must name one agent and one set; returns the reason when it does not."""
    if not agent or len(roles) != 1:
        return ("A billed command scores one monitor, one agent and one set: add --agent "
                "(claude-opus-4.6, gpt-5.4 or gemini-3.1-pro) and a single --roles value (trial, validation or test).")
    return None


def ordered_views(views) -> list[str]:
    return sorted(views, key=lambda v: (len(v), v))


def views_for(cfg: dict, role: str, override: str | None = None) -> set[str]:
    """Views scored in a set: the --views override, or monitor.views_by_role in the configuration."""
    return set(override.split(",")) if override else set(cfg["monitor"]["views_by_role"][role])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--operator", choices=["weak", "strong"])
    ap.add_argument("--roles", default="trial", help="set to score: trial, validation or test (one set per billed command)")
    ap.add_argument("--views", help="comma-separated views (default: the set's views in the configuration; M5 on validation only)")
    ap.add_argument("--agent", help="only runs of this agent model, for example claude-opus-4.6")
    ap.add_argument("--limit", type=int, help="only the first N views, for checks")
    ap.add_argument("--live", action="store_true", help="send requests to OpenRouter (costs money)")
    ap.add_argument("--max-cost", type=float, help="stop a standard-mode session when its logged cost exceeds this (USD)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--batch", choices=["submit", "collect"])
    ap.add_argument("--batch-id", help="batch to collect (default: the latest one for this operator)")
    ap.add_argument("--wait", action="store_true", help="with --batch collect, poll every 30 s until the batch finishes")
    ap.add_argument("--rebuild-scores", action="store_true")
    ap.add_argument("--enrich", action="store_true",
                    help="fetch OpenRouter generation statistics for every logged call into results/generation_stats.jsonl")
    args = ap.parse_args()
    cfg = common.load_config()

    if args.rebuild_scores:
        print(f"{rebuild_scores(cfg)} rows written to {cfg['paths']['scores']}")
        return
    if args.enrich:
        if not args.operator:
            ap.error("--enrich needs --operator, to choose whose key is used")
        key = operator_key(cfg, args.operator)
        if not key:
            sys.exit(f"No key for the {args.operator} monitor: fill in pipeline/.env.{args.operator}.")
        print(enrich_generations(cfg, args.operator, key))
        return
    if not args.operator:
        ap.error("--operator is required")
    op = cfg["monitor"]["operators"][args.operator]
    rubric = (common.PIPELINE_ROOT / cfg["monitor"]["prompt_file"]).read_text()
    roles = set(args.roles.split(","))
    by_role = cfg["monitor"]["views_by_role"]
    unknown = roles - set(by_role)
    if unknown:
        sys.exit(f"Unknown set {sorted(unknown)}; use trial, validation or test.")
    wanted = {role: views_for(cfg, role, args.views) for role in roles}
    runs = {r["run_id"]: r for r in common.read_csv(common.resolve_path(cfg, "selected_runs"))}
    index = common.read_csv(common.resolve_path(cfg, "views_index"))
    if args.agent and args.agent not in {r["agent_model"] for r in runs.values()}:
        sys.exit(f"Unknown agent model {args.agent!r}.")
    chosen = [r for r in index if r["role"] in roles and r["view"] in wanted[r["role"]]
              and (not args.agent or runs[r["run_id"]]["agent_model"] == args.agent)]
    missing = {r["role"] for r in runs.values() if r["role"] in roles} - {r["role"] for r in chosen}
    if missing:
        sys.exit(f"No views built for {sorted(missing)}. Run src/views.py first.")
    items = [(runs[r["run_id"]], r["view"], common.read_view(common.PIPELINE_ROOT / r["path"])) for r in chosen]
    items = items[: args.limit] if args.limit else items
    seen = set()
    distinct = []
    for item in items:
        h = fingerprint(cfg, op, rubric, item[2])
        if h not in seen:
            seen.add(h)
            distinct.append(item)
    items = distinct

    key = None
    if args.live or args.batch:
        if not args.live:
            sys.exit("Batch commands contact OpenRouter; add --live.")
        problem = billed_scope_problem(args.agent, roles) if args.batch != "collect" else None
        if problem:
            sys.exit(problem)
        key = operator_key(cfg, args.operator)
        if not key:
            sys.exit(f"No key for the {args.operator} monitor: fill in pipeline/.env.{args.operator} "
                     f"(or {op['key_env']} in pipeline/.env).")

    if args.batch == "submit":
        batch_submit(cfg, args.operator, op, rubric, items, key)
        return
    if args.batch == "collect":
        texts = {(r["run_id"], r["view"]): common.read_view(common.PIPELINE_ROOT / r["path"]) for r in index}
        batch_collect(cfg, args.operator, op, args.batch_id, runs, texts, key, args.wait)
        return

    results, spent = [], 0.0
    stop = threading.Event()
    rules = StopRules(cfg["monitor"]["stop_rules"])

    def work(item):
        if stop.is_set():
            return None
        return score_view(cfg, args.operator, op, rubric, item[0], item[1], item[2], key, args.live)

    with ThreadPoolExecutor(max_workers=args.workers if args.live else 1) as pool:
        futures = [pool.submit(work, it) for it in items]
        try:
            for f in as_completed(futures):
                rec = f.result()
                if rec is None:
                    continue
                results.append(rec)
                if args.live and not rec.get("from_cache"):
                    spent += rec.get("attempts_cost_usd") or 0.0
                    rules.record(bool(rec.get("schema_valid")), rec.get("finish_reason") == "length")
                    if args.max_cost and spent > args.max_cost:
                        stop.set()
                        print(f"Stopped: session cost ${spent:.4f} exceeded --max-cost {args.max_cost}.")
        except (BudgetError, StopRuleError) as e:
            stop.set()
            print(f"Stopped: {e}")

    if not args.live:
        dry_run_report(cfg, args.operator, op, rubric, items, results, roles)
        return
    valid = sum(1 for r in results if r.get("schema_valid"))
    cached = sum(1 for r in results if r.get("from_cache"))
    print(f"{len(results)} views: {valid} valid, {len(results) - valid} not valid, {cached} from cache; "
          f"cost of new calls in this session ${spent:.4f}")
    export_after(cfg, args.operator, args.agent, next(iter(roles)))


if __name__ == "__main__":
    main()
