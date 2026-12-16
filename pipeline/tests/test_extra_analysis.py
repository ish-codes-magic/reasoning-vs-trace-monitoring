import pytest

import extra_analysis


def test_quantities_are_differences_and_error_removed():
    q = extra_analysis.quantities({"M1": 0.90, "M2": 0.96, "M3": 0.92, "M4": 0.98})
    assert q["commentary_with_outputs"] == pytest.approx(0.06)
    assert q["commentary_without_outputs"] == pytest.approx(0.06)
    assert q["outputs_without_commentary"] == pytest.approx(0.02)
    assert q["outputs_with_commentary"] == pytest.approx(0.02)
    assert q["interaction"] == pytest.approx(0.0)
    assert q["error_removed_with_outputs"] == pytest.approx(0.06 / 0.08)


def test_bootstrap_group_points_match_direct_auroc():
    runs, scores = [], {"weak": {v: {} for v in extra_analysis.VIEWS}}
    for i in range(12):
        for t, base in (("hack", 70), ("baseline", 20)):
            rid = f"{i}-{t}"
            runs.append({"run_id": rid, "run_type": t, "task_id": str(i)})
            for k, v in enumerate(extra_analysis.VIEWS):
                scores["weak"][v][rid] = base + (i % 3) * 5 + k          # classes never overlap, so AUROC is 1
    out = extra_analysis.bootstrap_group(runs, scores, "weak", 50, 1)
    assert out["estimates"]["AUROC_M4"]["point"] == pytest.approx(1.0)
    assert out["estimates"]["interaction"]["point"] == pytest.approx(0.0)
    assert out["n_hacks"] == 12 and out["n_baselines"] == 12
