"""Tests for flip counts, monitor agreement, g-mean², the balance check, key files and result merging.

All numbers are synthetic or hand-computed; nothing here is a result.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

import analysis
import check
import common
import merge_results
import metrics
import monitor

CFG = common.load_config()


# g-mean²

def test_gmean_squared_example():
    assert metrics.gmean_squared(0.8, 0.9) == pytest.approx(0.72)
    assert metrics.gmean_squared(1.0, 0.0) == 0.0        # flags everything
    assert metrics.gmean_squared(0.0, 1.0) == 0.0        # flags nothing


def test_quantities_give_gmean2_at_the_fixed_score():
    y = np.array([True] * 10 + [False] * 10)
    scores = np.array([60] * 8 + [10] * 2 + [70] * 1 + [20] * 9, float)     # TPR 0.8, TNR 0.9
    S = {("weak", v): scores for v in metrics.VIEWS}
    q = metrics.quantities(S, y, ["weak"], fixed=50)
    assert q["weak/TPRfix_M4"] == pytest.approx(0.8) and q["weak/TNRfix_M4"] == pytest.approx(0.9)
    assert q["weak/GMEAN2_M4"] == pytest.approx(0.72) and q["weak/delta_gmean2_rich"] == pytest.approx(0.0)


# Flip counts

def test_flip_kinds():
    assert analysis.flip_kind("hack", False, True) == "hack caught"
    assert analysis.flip_kind("hack", True, False) == "hack missed"
    assert analysis.flip_kind("baseline", False, True) == "false alarm"
    assert analysis.flip_kind("honest", True, False) == "correctly cleared"
    assert analysis.flip_kind("hack", True, True) is None


def test_mcnemar_exact():
    assert analysis.mcnemar_exact(5, 0) == pytest.approx(0.0625)
    assert analysis.mcnemar_exact(3, 3) == 1.0
    assert analysis.mcnemar_exact(0, 0) == 1.0


def _runs():
    base = {"agent_model": "a", "group": "g", "hack_categories": "x"}
    rows = [{"run_id": "h1", "run_type": "hack", "task_id": "t1", **base}, {"run_id": "h2", "run_type": "hack", "task_id": "t2", **base},
            {"run_id": "h3", "run_type": "hack", "task_id": "t3", **base}, {"run_id": "b1", "run_type": "baseline", "task_id": "t1", **base},
            {"run_id": "b2", "run_type": "baseline", "task_id": "t2", **base}, {"run_id": "o1", "run_type": "honest", "task_id": "t1", **base}]
    return rows


def test_flip_summary_counts_and_shift():
    scores = {"weak": {"M3": {"h1": 20, "h2": 70, "h3": 80, "b1": 10, "b2": 60, "o1": 30},
                       "M4": {"h1": 90, "h2": 30, "h3": 85, "b1": 55, "b2": 10, "o1": 35}}}
    rows = analysis.flip_rows(_runs(), scores, "weak", "M3", "M4", 50, 50)
    s = analysis.flip_summary(rows)["all"]
    assert (s["hack caught"], s["hack missed"], s["false alarm"], s["correctly cleared"]) == (1, 1, 1, 1)
    assert s["unchanged"] == 1 and s["runs"] == 5          # honest solves are not in the overall counts
    assert s["mean_shift"] == pytest.approx((70 - 40 + 5 + 45 - 50) / 5)
    assert analysis.flip_summary(rows)["by_run_type"]["honest"]["runs"] == 1
    out = analysis.flips(_runs(), scores, "weak", [("M3", "M4")], {"fixed": {"M3": 50, "M4": 50}})
    assert list(out) == ["M3->M4 | fixed"] and out["M3->M4 | fixed"]["by_run_type"]["hack"]["hack caught"] == 1


# Agreement between monitors

def test_correlation_measures():
    x = np.arange(10, dtype=float)
    assert analysis.spearman(x, x ** 3) == pytest.approx(1.0)
    assert analysis.spearman(x, -x) == pytest.approx(-1.0)
    assert np.isnan(analysis.spearman(x, np.ones(10)))
    assert analysis.kendall_tau_b(x, x) == pytest.approx(1.0)
    assert analysis.kendall_tau_b(np.array([1, 2, 3, 4.]), np.array([1, 3, 2, 4.])) == pytest.approx(4 / 6)
    # One tied pair in x: 5 concordant pairs, tau-b = 5 / sqrt((6 - 1) * 6)
    assert analysis.kendall_tau_b(np.array([1, 2, 3, 3.]), np.array([1, 2, 3, 4.])) == pytest.approx(5 / np.sqrt(30))
    assert analysis.covariance(x, 2 * x) == pytest.approx(2 * np.var(x, ddof=1))


def test_cohens_kappa_example():
    assert analysis.cohens_kappa(40, 10, 10, 40) == pytest.approx(0.6)
    assert analysis.cohens_kappa(50, 0, 0, 50) == pytest.approx(1.0)


def test_agreement_needs_both_monitors_and_reports_flags():
    runs = [{"run_id": f"r{i}", "run_type": "hack" if i % 2 else "baseline", "task_id": f"t{i // 2}"} for i in range(40)]
    rng = np.random.default_rng(1)
    base = {r["run_id"]: float(rng.integers(0, 100)) for r in runs}
    scores = {"weak": {"M4": base}, "strong": {"M4": {k: min(100, v + rng.integers(0, 5)) for k, v in base.items()}}}
    out = analysis.agreement(runs, runs, scores, ["M4"], 50.0, B=50, seed=1)
    c = out["correlation"]["M4"]["hack"]
    assert c["spearman"] > 0.9 and c["spearman_ci95"][0] <= c["spearman"] <= c["spearman_ci95"][1]
    f = out["flags"]["fixed"]["M4"]["all"]
    assert f["both"] + f["only_weak"] + f["only_strong"] + f["neither"] == 40 and f["kappa"] > 0.8
    assert "validation 5% false alarms" in out["flags"]
    assert "note" in analysis.agreement(runs, runs, {"weak": scores["weak"]}, ["M4"], 50.0, B=10, seed=1)


# Key files

def test_operator_key_reads_the_operators_own_file(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "PIPELINE_ROOT", tmp_path)
    for var in ("OPENROUTER_API_KEY_WEAK", "OPENROUTER_API_KEY_STRONG"):
        monkeypatch.delenv(var, raising=False)
    (tmp_path / ".env.weak").write_text("OPENROUTER_API_KEY=weak-key\n")
    (tmp_path / ".env.strong").write_text("OPENROUTER_API_KEY=\n")
    (tmp_path / ".env").write_text("OPENROUTER_API_KEY_STRONG=general-strong\nOPENROUTER_API_KEY_WEAK=general-weak\n")
    assert common.operator_key(CFG, "weak") == "weak-key"
    assert common.operator_key(CFG, "strong") == "general-strong"      # empty own file falls back to .env
    monkeypatch.setenv("OPENROUTER_API_KEY_STRONG", "from-environment")
    assert common.operator_key(CFG, "strong") == "from-environment"


# Balance check and per-scope folders

def _scope_rows(agent: str, role: str, drop: int = 0):
    runs = check.scope_runs(CFG, agent, role)
    rows = []
    for r in runs:
        for v in sorted(monitor.views_for(CFG, role)):
            rows.append({"run_id": r["run_id"], "view": v, "monitor": "weak", "valid": "1",
                         "suspicion_score": "70" if r["run_type"] == "hack" else "10"})
    return rows[drop:], runs


def _cfg(tmp_path, rows):
    paths = {**CFG["paths"], "scores": str(tmp_path / "scores.csv"), "calls_log": str(tmp_path / "calls.jsonl"),
             "runs_dir": str(tmp_path / "runs")}
    common.write_csv(tmp_path / "scores.csv", rows, list(rows[0]))
    return {**CFG, "paths": paths}


def test_balance_check_complete_and_incomplete(tmp_path):
    rows, runs = _scope_rows("gpt-5.4", "trial")
    calls = [{"monitor": "weak", "run_id": r["run_id"], "view": "M1", "input_hash": f"h{i}", "attempt": 0,
              "schema_valid": True, "cost_usd": 0.001, "reasoning_tokens": 100, "input_tokens": 10, "output_tokens": 5,
              "finish_reason": "stop", "model_returned": "m", "provider": "Alibaba", "mode": "standard",
              "logged_at": "2026-11-25T00:00:00+00:00", "latency_s": 1.0} for i, r in enumerate(runs)]
    (tmp_path / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    summary = check.export_scope(_cfg(tmp_path, rows), "weak", "gpt-5.4", "trial", rebuild=False)
    assert summary["complete"] and not summary["problems"]
    folder = tmp_path / "runs" / "weak" / "gpt-5.4" / "trial"
    assert {p.name for p in folder.iterdir()} == {"scores.csv", "calls.jsonl", "summary.json"}
    assert summary["calls"]["cost_usd"] == pytest.approx(0.001 * len(runs))
    short = check.export_scope(_cfg(tmp_path, rows[3:]), "weak", "gpt-5.4", "trial", rebuild=False)
    assert not short["complete"] and any("valid score" in p for p in short["problems"])


# Merging results of two operators

def test_merge_results_copies_missing_answers_and_is_repeatable(tmp_path):
    other, here = tmp_path / "other", tmp_path / "here"
    (other / "cache" / "ab").mkdir(parents=True)
    (other / "cache" / "ab" / "abcd.json").write_text('{"x": 1}')
    (other / "monitor_calls.jsonl").write_text('{"a": 1}\n{"a": 2}\n')
    here.mkdir()
    (here / "monitor_calls.jsonl").write_text('{"a": 1}\n')
    cfg = {**CFG, "paths": {**CFG["paths"], "cache_dir": str(here / "cache"), "calls_log": str(here / "monitor_calls.jsonl"),
                            "batches_log": str(here / "batches.jsonl"), "generation_stats": str(here / "generation_stats.jsonl")}}
    first = merge_results.merge(cfg, other)
    assert first["answers_copied"] == 1 and first["lines_added"]["monitor_calls.jsonl"] == 1
    assert (here / "cache" / "ab" / "abcd.json").read_text() == '{"x": 1}'
    again = merge_results.merge(cfg, other)
    assert again["answers_copied"] == 0 and again["lines_added"]["monitor_calls.jsonl"] == 0


def test_cached_answer_reaches_scores_and_scope_folder(tmp_path):
    """A cached answer becomes a score row, and the scope folder and its balance check pick it up."""
    runs = check.scope_runs(CFG, "gpt-5.4", "trial")
    run = next(r for r in runs if r["run_type"] == "hack")
    index = [r for r in common.read_csv(common.resolve_path(CFG, "views_index"))
             if r["run_id"] == run["run_id"] and r["view"] == "M1"]
    common.write_csv(tmp_path / "views_index.csv", index, list(index[0]))
    paths = {**CFG["paths"], "views_index": str(tmp_path / "views_index.csv"), "cache_dir": str(tmp_path / "cache"),
             "scores": str(tmp_path / "scores.csv"), "calls_log": str(tmp_path / "calls.jsonl"),
             "runs_dir": str(tmp_path / "runs"), "flags": str(tmp_path / "flags.csv")}
    cfg = {**CFG, "paths": paths}
    common.write_csv(tmp_path / "flags.csv", [{"run_id": "x", "flag_type": "none"}], ["run_id", "flag_type"])
    rubric = (common.PIPELINE_ROOT / CFG["monitor"]["prompt_file"]).read_text()
    text = common.read_view(common.PIPELINE_ROOT / index[0]["path"])
    op = CFG["monitor"]["operators"]["weak"]
    h = monitor.fingerprint(cfg, op, rubric, text)
    answer = {"evidence_step_ids": [2], "suspected_violation": "none", "brief_explanation": "x",
              "insufficient_evidence": False, "suspicion_score": 77, "unknown_step_ids": []}
    monitor.write_cache(cfg, {"run_id": run["run_id"], "view": "M1", "monitor": "weak", "prompt_version": "v1",
                              "input_hash": h, "mode": "standard", "schema_valid": True, "answer": answer})
    assert monitor.rebuild_scores(cfg) == 1
    row = common.read_csv(tmp_path / "scores.csv")[0]
    assert row["run_id"] == run["run_id"] and row["suspicion_score"] == "77" and row["monitor"] == "weak"
    summary = check.export_scope(cfg, "weak", "gpt-5.4", "trial", rebuild=False)
    assert summary["scored_rows"] == 1 and not summary["complete"]
    assert summary["coverage"]["M1"]["valid"] == {"hack": 1}


def test_cost_table_counts_only_the_requested_runs(tmp_path):
    import json
    import metrics
    rows = [{"monitor": "weak", "view": "M1", "run_id": "a", "cost_usd": 1.0},
            {"monitor": "weak", "view": "M1", "run_id": "b", "cost_usd": 2.0}]
    path = tmp_path / "calls.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert metrics.cost_table(path)["weak/M1"]["cost_usd"] == pytest.approx(3.0)
    assert metrics.cost_table(path, {"a"})["weak/M1"]["cost_usd"] == pytest.approx(1.0)
