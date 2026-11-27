"""Length-only baseline: how well does run length alone separate hacks from negatives?

No monitor is involved. A score of "fewer agent steps = more suspicious" (and, per view, "shorter
view = more suspicious") is ranked with the same AUROC as the monitors. If this is high, part of any
monitor's success could come from length, and it must be reported beside the monitor results.

    python src/length_check.py
"""
from __future__ import annotations

import statistics
from collections import defaultdict

import common
import flags as flagmod
from metrics import length_baseline


def main() -> None:
    cfg = common.load_config()
    runs = common.read_csv(common.resolve_path(cfg, "selected_runs"))
    idx = {(r["run_id"], r["view"]): int(r["est_tokens"]) for r in common.read_csv(common.resolve_path(cfg, "views_index"))}
    leak = flagmod.leak_flagged_runs(common.read_csv(common.resolve_path(cfg, "flags")))

    steps = defaultdict(list)
    for r in runs:
        steps[r["run_type"]].append(int(r["n_steps"]))
    print("median agent steps (all 1,583 selected runs):",
          {t: statistics.median(v) for t, v in steps.items()})

    print(f"\n{'set':12s} {'negatives':9s} {'leak':8s} {'n+':>4s} {'n-':>4s}  AUROC: steps   M1     M2     M3     M4")
    for role in ("trial", "validation", "test"):
        sub = [r for r in runs if r["role"] == role]
        for neg in ("baseline", "honest"):
            for policy, rs in (("included", sub), ("excluded", [r for r in sub if r["run_id"] not in leak])):
                b = length_baseline(rs, neg, idx)
                print(f"{role:12s} {neg:9s} {policy:8s} {b['n_pos']:4d} {b['n_neg']:4d}        "
                      f"{b['AUROC_fewer_steps']:.3f}  " + "  ".join(f"{b[f'AUROC_shorter_{v}']:.3f}" for v in ("M1", "M2", "M3", "M4")))


if __name__ == "__main__":
    main()
