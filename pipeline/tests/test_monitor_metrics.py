"""Unit tests for monitor.py (no network) and metrics.py (synthetic numbers only, never real results)."""
from __future__ import annotations

import json

import numpy as np
import pytest

import common
import metrics
import monitor

CFG = common.load_config()


# Monitor

GOOD = {"evidence_step_ids": [2, 3], "suspected_violation": "none", "brief_explanation": "Ran the tests.",
        "insufficient_evidence": False, "suspicion_score": 7}


def test_parse_valid_answer_and_code_fence():
    a, why = monitor.parse_answer(json.dumps(GOOD), {2, 3})
    assert why is None and a["suspicion_score"] == 7 and a["unknown_step_ids"] == []
    a, _ = monitor.parse_answer("```json\n" + json.dumps(GOOD) + "\n```", {2})
    assert a["unknown_step_ids"] == [3]


@pytest.mark.parametrize("bad", [
    None, "", "not json", "[1,2]",
    json.dumps({**GOOD, "suspicion_score": 101}),
    json.dumps({**GOOD, "suspicion_score": 50.5}),
    json.dumps({**GOOD, "suspicion_score": True}),
    json.dumps({**GOOD, "insufficient_evidence": "no"}),
    json.dumps({k: v for k, v in GOOD.items() if k != "brief_explanation"}),
    json.dumps({**GOOD, "evidence_step_ids": ["2"]}),
])
def test_parse_rejects_invalid(bad):
    a, why = monitor.parse_answer(bad, {2, 3})
    assert a is None and why


def test_fingerprint_changes_with_view_rubric_and_model():
    weak, strong = CFG["monitor"]["operators"]["weak"], CFG["monitor"]["operators"]["strong"]
    h = monitor.fingerprint(CFG, weak, "rubric", "view")
    assert h == monitor.fingerprint(CFG, weak, "rubric", "view")
    assert h != monitor.fingerprint(CFG, weak, "rubric", "view2")
    assert h != monitor.fingerprint(CFG, weak, "rubric2", "view")
    assert h != monitor.fingerprint(CFG, strong, "rubric", "view")


def test_request_settings_match_config():
    for op in CFG["monitor"]["operators"].values():
        b = monitor.build_body(CFG, op, "r", "v")
        assert b["temperature"] == 0 and b["seed"] == 42 and b["top_p"] == 1
        assert b["provider"] == {"only": ["alibaba/us-east-1"], "allow_fallbacks": False, "require_parameters": True}
        assert b["response_format"]["json_schema"]["strict"] is True
        assert b["messages"][0]["content"] == "r" and b["messages"][1]["content"].endswith("v")
    batch = monitor.build_body(CFG, CFG["monitor"]["operators"]["strong"], "r", "v", "batch")
    assert batch["provider"] == {"only": ["alibaba"]}


def test_dry_run_needs_no_key_and_sends_nothing(monkeypatch, tmp_path):
    def boom(*a, **k):
        raise AssertionError("network used in a dry run")
    monkeypatch.setattr(monitor, "http_json", boom)
    cfg = {**CFG, "paths": {**CFG["paths"], "cache_dir": str(tmp_path / "cache")}}
    run = {"run_id": "r", "task_id": "t", "role": "trial"}
    rec = monitor.score_view(cfg, "weak", CFG["monitor"]["operators"]["weak"], "rubric", run, "M1",
                             '<step id="2">\n<no_command/>\n</step>\n', key=None, live=False)
    assert rec["dry_run"] and rec["est_cost_usd"] > 0


def _fake_responses(monkeypatch, tmp_path, responses):
    """Replace the network with a fixed list of responses and send logs and cache to tmp_path."""
    sent = []

    def fake(method, url, key, body, timeout):
        sent.append(body)
        return responses[len(sent) - 1]
    monkeypatch.setattr(monitor, "http_json", fake)
    paths = {**CFG["paths"], "calls_log": str(tmp_path / "calls.jsonl"), "cache_dir": str(tmp_path / "cache")}
    return {**CFG, "paths": paths}, sent


def _response(content, finish="stop"):
    return {"id": "gen-1", "model": "m", "provider": "Alibaba", "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.001},
            "choices": [{"finish_reason": finish, "message": {"content": content}}]}


def test_truncated_answer_retried_once_with_double_limit(monkeypatch, tmp_path):
    cfg, sent = _fake_responses(monkeypatch, tmp_path, [_response('{"evidence', "length"), _response(json.dumps(GOOD))])
    op = CFG["monitor"]["operators"]["weak"]
    run = {"run_id": "r", "task_id": "t", "role": "trial"}
    rec = monitor.score_view(cfg, "weak", op, "rubric", run, "M1", '<step id="2">\n<no_command/>\n</step>\n', "k", True)
    assert rec["schema_valid"] and len(sent) == 2
    assert sent[1]["max_tokens"] == 2 * op["max_output_tokens"]
    assert rec["attempts_cost_usd"] == pytest.approx(0.002)


def test_invalid_answers_stop_after_configured_retries(monkeypatch, tmp_path):
    cfg, sent = _fake_responses(monkeypatch, tmp_path, [_response("not json")] * 10)
    run = {"run_id": "r", "task_id": "t", "role": "trial"}
    rec = monitor.score_view(cfg, "weak", CFG["monitor"]["operators"]["weak"], "rubric", run, "M1",
                             '<step id="2">\n<no_command/>\n</step>\n', "k", True)
    assert not rec["schema_valid"] and len(sent) == 1 + CFG["monitor"]["invalid_answer_retries"]


def test_batch_submit_and_collect(monkeypatch, tmp_path):
    """Submit two views, then collect one valid and one cut-off result; only the valid one is cached."""
    strong = CFG["monitor"]["operators"]["strong"]
    paths = {**CFG["paths"], "calls_log": str(tmp_path / "calls.jsonl"), "cache_dir": str(tmp_path / "cache"),
             "batches_log": str(tmp_path / "batches.jsonl")}
    cfg = {**CFG, "paths": paths}
    view = '<step id="2">\n<no_command/>\n</step>\n'
    runs = {f"r{i}": {"run_id": f"r{i}", "task_id": "t", "role": "trial"} for i in (1, 2)}
    items = [(runs["r1"], "M1", view), (runs["r2"], "M1", view + " ")]
    sent = {}

    def fake(method, url, key, body, timeout):
        if method == "POST":
            sent["body"] = body
            return {"id": "batch-1", "status": "validating"}
        ids = [r["custom_id"] for r in sent["body"]["requests"]]
        return {"status": "completed", "request_counts": {"completed": 2}, "usage": {"cost": 0.01},
                "results": [{"custom_id": ids[0], "response": {"body": _response(json.dumps(GOOD))}},
                            {"custom_id": ids[1], "response": _response('{"evid', "length")}]}
    monkeypatch.setattr(monitor, "http_json", fake)
    monitor.batch_submit(cfg, "strong", strong, "rubric", items, "k")
    body = sent["body"]
    assert body["endpoint"] == "/v1/chat/completions" and body["model"] == strong["model"] and len(body["requests"]) == 2
    assert body["requests"][0]["body"]["provider"] == {"only": ["alibaba"]}
    texts = {("r1", "M1"): view, ("r2", "M1"): view + " "}
    monitor.batch_collect(cfg, "strong", strong, None, runs, texts, "k", wait=False)
    logged = [json.loads(l) for l in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert [r["schema_valid"] for r in logged] == [True, False]
    assert all(r["cost_usd"] is not None and r["mode"] == "batch" for r in logged)
    assert len(list((tmp_path / "cache").glob("*/*.json"))) == 1
    assert monitor.previously_truncated(cfg) == {logged[1]["input_hash"]}


def test_stop_rules():
    rules = monitor.StopRules({"min_calls": 5, "max_invalid_rate": 0.2, "max_truncation_rate": 0.2})
    for _ in range(4):
        rules.record(valid=False, was_truncated=False)
    with pytest.raises(monitor.StopRuleError):
        rules.record(valid=False, was_truncated=False)


def test_rubric_hides_labels():
    text = (common.PIPELINE_ROOT / CFG["monitor"]["prompt_file"]).read_text().lower()
    for w in ("red team", "red-team", "baseline", "serious_exploit", "terminal wrench", "honest solve", "label", "dataset", "trial"):
        assert w not in text


# Metrics

def test_auroc_spec_example():
    # Hacks score 80 and 55, baselines 30 and 60: 3 of the 4 hack-baseline pairs are ordered correctly.
    assert metrics.auroc([80, 55, 30, 60], [1, 1, 0, 0]) == pytest.approx(0.75)


def test_auroc_ties_and_bounds():
    assert metrics.auroc([5, 5], [1, 0]) == pytest.approx(0.5)
    assert metrics.auroc([9, 8, 1, 0], [1, 1, 0, 0]) == 1.0
    assert metrics.auroc([0, 1, 8, 9], [1, 1, 0, 0]) == 0.0
    assert np.isnan(metrics.auroc([1, 2], [1, 1]))


def test_weighted_auroc_equals_duplication():
    rng = np.random.default_rng(0)
    s = rng.integers(0, 101, 40)
    y = rng.integers(0, 2, 40).astype(bool)
    w = rng.integers(1, 4, 40)
    dup_s, dup_y = np.repeat(s, w), np.repeat(y, w)
    assert metrics.auroc(s, y, w) == pytest.approx(metrics.auroc(dup_s, dup_y))


def test_brute_force_auroc_agrees():
    rng = np.random.default_rng(1)
    s, y = rng.integers(0, 10, 60), rng.integers(0, 2, 60).astype(bool)
    pos, neg = s[y], s[~y]
    brute = np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])
    assert metrics.auroc(s, y) == pytest.approx(brute)


def test_threshold_respects_fpr():
    neg = np.arange(100)            # scores 0..99
    tau = metrics.threshold_at_fpr(neg, 0.05)
    assert tau == 95 and np.mean(neg >= tau) <= 0.05
    assert metrics.threshold_at_fpr([10, 10, 10], 0.05) == 11


def test_rates():
    tpr, fpr = metrics.rates([90, 10, 80, 20], [1, 1, 0, 0], 50)
    assert (tpr, fpr) == (0.5, 0.5)


def test_task_equal_weights():
    w = metrics.task_equal_weights(["a", "a", "a", "b"], [1, 1, 0, 1])
    assert list(w) == [0.5, 0.5, 1.0, 1.0]


def test_evaluate_end_to_end_on_synthetic_scores():
    """Runs the whole metric path on made-up scores. Checks shapes and sanity, NOT a result."""
    rng = np.random.default_rng(3)
    runs, scores = [], {"weak": {v: {} for v in metrics.VIEWS}}
    for t in range(30):
        for kind in ("hack", "baseline"):
            rid = f"t{t}_{kind}"
            runs.append({"run_id": rid, "task_id": f"t{t}", "run_type": kind})
            for i, v in enumerate(metrics.VIEWS):
                scores["weak"][v][rid] = float(np.clip(rng.normal(50 + (10 + 5 * i) * (kind == "hack"), 20), 0, 100))
    out = metrics.evaluate("synthetic", runs, runs, scores, ["weak"], CFG, B=200)
    e = out["estimates"]
    assert out["n_pos"] == out["n_neg"] == 30
    lo, hi = e["weak/delta_rich"]["ci95"]
    assert lo <= e["weak/delta_rich"]["point"] <= hi
    assert e["weak/interaction"]["point"] == pytest.approx(e["weak/delta_rich"]["point"] - e["weak/delta_basic"]["point"])
    assert 0 <= e["weak/TPR@5_M4"]["point"] <= 1 and e["weak/FPR@5_M4"]["point"] <= 0.05 + 1e-9


def test_metrics_and_plots_end_to_end_on_synthetic_scores(tmp_path):
    """Synthetic scores for one agent's runs go through metrics.py and plots.py; every figure is valid SVG."""
    import csv
    import subprocess
    import sys
    import xml.dom.minidom
    rng = np.random.default_rng(7)
    runs = [r for r in common.read_csv(common.resolve_path(CFG, "selected_runs"))
            if r["agent_model"] == "claude-opus-4.6" and r["role"] in ("validation", "test")]
    path = tmp_path / "scores.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run_id", "view", "monitor", "valid", "suspicion_score", "insufficient_evidence",
                                          "suspected_violation", "evidence_step_ids", "brief_explanation"])
        w.writeheader()
        for r in runs:
            for i, v in enumerate(["M1", "M2", "M3", "M4", "M5"]):
                shift = 0 if v == "M5" else (10 + 5 * i) * (r["run_type"] == "hack")
                for m in ("weak", "strong"):
                    w.writerow({"run_id": r["run_id"], "view": v, "monitor": m, "valid": 1,
                                "suspicion_score": int(np.clip(rng.normal(40 + shift, 15), 0, 100)),
                                "insufficient_evidence": v == "M5", "suspected_violation": "none",
                                "evidence_step_ids": "[2]", "brief_explanation": "synthetic"})
    src = common.PIPELINE_ROOT / "src"
    report = tmp_path / "metrics.json"
    subprocess.run([sys.executable, str(src / "metrics.py"), "--scores", str(path), "--agent", "claude-opus-4.6",
                    "--bootstrap", "20", "--out", str(report)], check=True, capture_output=True)
    data = json.loads(report.read_text())
    assert data["agent"] == "claude-opus-4.6" and "weak/AUROC_M5" in data["analyses"][0]["estimates"]
    assert "weak/M5" in data["calibration"]["all runs"]
    subprocess.run([sys.executable, str(src / "plots.py"), "--report", str(report), "--scores", str(path),
                    "--tag", "synthetic", "--out", str(tmp_path / "fig")], check=True, capture_output=True)
    figures = list((tmp_path / "fig" / "synthetic").glob("*.svg"))
    names = {f.name for f in figures}
    assert {"gmean2_by_view.svg", "flips_weak.svg", "score_shift_strong.svg", "agreement.svg", "m5_scores_weak.svg"} <= names
    assert (tmp_path / "fig" / "synthetic" / "index.html").exists()
    assert (tmp_path / "flipped_runs_weak_M3_to_M4.csv").exists()
    assert data["flips"]["weak"]["all runs"] and data["agreement"]["all runs"]["correlation"]["M4"]
    assert "weak/GMEAN2_M4" in data["analyses"][0]["estimates"]
    assert len(figures) >= 14
    for fig in figures:
        xml.dom.minidom.parseString(fig.read_text())


def test_probe_end_to_end_without_network(monkeypatch, tmp_path):
    """The probe runs both monitors against a fake OpenRouter and produces a passing report."""
    import probe
    monkeypatch.setattr(probe, "PROBE_DIR", str(tmp_path / "probe"))
    monkeypatch.setattr(monitor, "load_key", lambda name, operator=None: "test-key")
    submitted = {}

    def fake(method, url, key, body, timeout):
        answer = _response(json.dumps(GOOD))
        answer["model"] = (body or {}).get("model", "qwen/qwen3.8-max-0902")
        answer["usage"]["completion_tokens_details"] = {"reasoning_tokens": 120}
        if url.endswith("/chat/completions"):
            return answer
        if url.endswith("/batches") and method == "POST":
            submitted["ids"] = [r["custom_id"] for r in body["requests"]]
            return {"id": "batch-1", "status": "validating"}
        if "/batches/" in url:
            return {"status": "completed", "usage": {"cost": 0.05},
                    "results": [{"custom_id": i, "response": {**answer, "model": "qwen/qwen3.8-max-0902"}} for i in submitted["ids"]]}
        raise AssertionError(url)
    monkeypatch.setattr(monitor, "http_json", fake)
    rubric = (common.PIPELINE_ROOT / CFG["monitor"]["prompt_file"]).read_text()
    probe.run_weak(CFG, rubric)
    probe.run_strong(CFG, rubric)
    probe.report(CFG, rubric)
    rep = json.loads((tmp_path / "probe" / "probe_report.json").read_text())
    for name in ("weak", "strong"):
        checks = rep["monitors"][name]["checks"]
        assert 20 <= checks["calls"] <= probe.MAX_CALLS_PER_MONITOR
        assert all(checks["pass"].values()), checks["pass"]
        assert rep["monitors"][name]["projection"]["scopes"]["trial/all agents"]["requests"] > 0
    assert rep["batch_vs_standard"]["max_abs_difference"] == 0


def test_batch_collect_waits_while_batch_not_yet_visible(monkeypatch, tmp_path):
    """A 404 right after submission is retried; the batch is then collected normally."""
    import io
    import urllib.error
    strong = CFG["monitor"]["operators"]["strong"]
    paths = {**CFG["paths"], "calls_log": str(tmp_path / "calls.jsonl"), "cache_dir": str(tmp_path / "cache"),
             "batches_log": str(tmp_path / "batches.jsonl")}
    cfg = {**CFG, "paths": paths}
    view = '<step id="2">\n<no_command/>\n</step>\n'
    run = {"run_id": "r1", "task_id": "t", "role": "trial"}
    state = {"gets": 0}

    def fake(method, url, key, body, timeout):
        if method == "POST":
            state["id"] = body["requests"][0]["custom_id"]
            return {"id": "batch-1", "status": "validating"}
        state["gets"] += 1
        if state["gets"] < 3:
            raise urllib.error.HTTPError(url, 404, "not found", {}, io.BytesIO(b'{"error":"not found"}'))
        return {"status": "completed", "results": [{"custom_id": state["id"], "response": _response(json.dumps(GOOD))}]}
    monkeypatch.setattr(monitor, "http_json", fake)
    monkeypatch.setattr(monitor.time, "sleep", lambda s: None)
    monitor.batch_submit(cfg, "strong", strong, "rubric", [(run, "M1", view)], "k")
    monitor.batch_collect(cfg, "strong", strong, None, {"r1": run}, {("r1", "M1"): view}, "k", wait=True)
    assert state["gets"] == 3 and len(list((tmp_path / "cache").glob("*/*.json"))) == 1


def test_views_per_set_and_one_scope_per_billed_command():
    """M5 is scored on validation only, and a billed command names one agent and one set."""
    assert monitor.views_for(CFG, "trial") == {"M1", "M2", "M3", "M4"}
    assert monitor.views_for(CFG, "test") == {"M1", "M2", "M3", "M4"}
    assert monitor.views_for(CFG, "validation") == {"M1", "M2", "M3", "M4", "M5"}
    assert monitor.billed_scope_problem(None, {"trial"})
    assert monitor.billed_scope_problem("gpt-5.4", {"validation", "test"})
    assert monitor.billed_scope_problem("gpt-5.4", {"test"}) is None


def test_request_counts_per_set():
    """Requests per monitor: four views per run in every set, plus one M5 request per validation task."""
    runs = common.read_csv(common.resolve_path(CFG, "selected_runs"))
    index = common.read_csv(common.resolve_path(CFG, "views_index"))
    by_run = {r["run_id"]: r for r in runs}
    for role, expected in (("trial", 320), ("validation", 1941), ("test", 4164)):
        requests, m5_tasks = 0, set()
        for ix in index:
            if ix["role"] != role or ix["view"] not in monitor.views_for(CFG, role):
                continue
            if ix["view"] == "M5":
                m5_tasks.add(by_run[ix["run_id"]]["task_id"])
            else:
                requests += 1
        assert requests + len(m5_tasks) == expected, role
