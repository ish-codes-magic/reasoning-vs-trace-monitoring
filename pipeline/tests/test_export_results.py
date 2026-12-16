import export_results


def _summary(monitor, agent, role, invalid=0, complete=True):
    return {"monitor": monitor, "agent": agent, "set": role, "complete": complete,
            "calls": {"requests": 10, "attempts": 11, "final_invalid": invalid, "cost_usd": 0.5, "first_call": "2026-12-01T10:00:00+00:00"}}


def test_scores_for_set_keeps_one_set_and_sorts():
    rows = [{"role": "validation", "monitor": "weak", "agent_model": "b", "run_id": "r2", "view": "M2"},
            {"role": "test", "monitor": "weak", "agent_model": "b", "run_id": "r1", "view": "M1"},
            {"role": "validation", "monitor": "strong", "agent_model": "a", "run_id": "r1", "view": "M1"}]
    out = export_results.scores_for_set(rows, "validation")
    assert [r["monitor"] for r in out] == ["strong", "weak"] and all(r["role"] == "validation" for r in out)


def test_run_log_orders_rows_and_notes_invalid_requests():
    text = export_results.run_log([_summary("strong", "gpt-5.4", "validation"),
                                   _summary("weak", "gpt-5.4", "validation", invalid=2, complete=False),
                                   _summary("weak", "claude-opus-4.6", "trial")])
    lines = [l for l in text.splitlines() if l.startswith("| ") and "Monitor" not in l]
    assert lines[0].startswith("| weak | claude-opus-4.6 | trial")      # trial before validation
    assert lines[1].startswith("| weak | gpt-5.4 | validation")          # weak before strong
    assert "see note" in lines[1] and "2 request(s) have no valid answer" in text
