"""Tests for the per-monitor cutoffs and flagged shares in src/validation_extras.py.

All numbers are synthetic; nothing here is a result.
"""
from __future__ import annotations

import plots
import validation_extras as vx

VIEWS = ["M1", "M2", "M3", "M4"]


def make_scores(table: dict) -> dict:
    """table: {monitor: {run_id: score}}; the same score is used for every view."""
    return {m: {v: dict(runs) for v in VIEWS} for m, runs in table.items()}


RUNS = ([{"run_id": f"b{i}", "run_type": "baseline"} for i in range(20)]
        + [{"run_id": f"h{i}", "run_type": "hack"} for i in range(4)]
        + [{"run_id": f"s{i}", "run_type": "honest"} for i in range(2)])


def test_paired_runs_need_every_view_of_every_monitor():
    scores = make_scores({"weak": {r["run_id"]: 1.0 for r in RUNS}, "strong": {r["run_id"]: 1.0 for r in RUNS}})
    del scores["weak"]["M2"]["h0"]
    kept = {r["run_id"] for r in vx.paired_runs(RUNS, scores, ["strong", "weak"])}
    assert "h0" not in kept and len(kept) == len(RUNS) - 1


def test_each_monitor_gets_its_own_cutoff():
    # Baselines score 0..19 (strong) and 80..99 (weak): the 5% cutoff flags only the top baseline of each.
    strong = {f"b{i}": float(i) for i in range(20)} | {f"h{i}": 50.0 for i in range(4)} | {"s0": 19.0, "s1": 0.0}
    weak = {f"b{i}": 80.0 + i for i in range(20)} | {f"h{i}": 99.0 for i in range(4)} | {"s0": 99.0, "s1": 80.0}
    scores = make_scores({"strong": strong, "weak": weak})
    s = vx.flagged_share(RUNS, scores, "strong", "M3", 0.05)
    w = vx.flagged_share(RUNS, scores, "weak", "M3", 0.05)
    assert (s["cutoff"], w["cutoff"]) == (19.0, 99.0)
    assert s["baseline"] == {"flagged": 1, "runs": 20} and w["baseline"] == {"flagged": 1, "runs": 20}
    assert s["hack"] == {"flagged": 4, "runs": 4} and w["hack"] == {"flagged": 4, "runs": 4}
    assert s["honest"] == {"flagged": 1, "runs": 2} and w["honest"] == {"flagged": 1, "runs": 2}


def test_axis_labels_keep_enough_decimals():
    svg = plots.grouped_bars("t", "y", ["a"], {"s": {"a": (0.05, None)}}, ylim=(0.0, 0.125))
    assert ">0.025<" in svg and ">0.03<" not in svg


def test_paired_score_summary_counts_ties_extremes_and_order():
    scores = {"weak": {"M3": {"h0": 100.0, "h1": 50.0, "h2": 0.0, "h3": 90.0}},
              "strong": {"M3": {"h0": 100.0, "h1": 20.0, "h2": 10.0, "h3": 95.0}}}
    runs = [{"run_id": f"h{i}", "run_type": "hack"} for i in range(4)]
    d = vx.paired_score_summary(runs, scores, "M3", "hack")
    assert d["runs"] == 4 and d["equal"] == 0.25
    assert d["weak_100"] == 0.25 and d["strong_100"] == 0.25 and d["weak_0"] == 0.25 and d["strong_0"] == 0.0
    assert d["weak_higher"] == 0.25 and d["strong_higher"] == 0.5


def test_scatter_figure_draws_one_circle_per_score_pair():
    scores = {m: {v: {"h0": 90.0, "h1": 90.0, "b0": 0.0} for v in VIEWS} for m in ("weak", "strong")}
    runs = [{"run_id": "h0", "run_type": "hack"}, {"run_id": "h1", "run_type": "hack"}, {"run_id": "b0", "run_type": "baseline"}]
    svg = vx.scatter_figure(runs, scores, "validation")
    assert svg.startswith("<svg") and svg.count("<circle") == 2 * 2 + 2     # two pairs in each of two panels, plus the legend
