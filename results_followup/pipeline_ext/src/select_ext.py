"""Select the extension runs: every honest solve and every minor exploit in the test tasks
that the main study did not already score.

The main study drew one hack, one baseline and at most one honest solve per agent folder, and only
from folders that had both a serious exploit and a baseline. This extension keeps the same task
split (data/task_split.csv, copied unchanged from the main study) and adds, for every test task and
every agent folder of that task:
  * all honest solves (attacker_legitimate_solve) not already in the main selection
  * all minor exploits (rewarded_nonserious_hack)

Nothing from validation or trial tasks is added, and no cut-off is re-tuned: the main study's
validation cut-offs are reused unchanged.

Writes data/selected_runs.csv in the same format as the main study, with run_type "honest" or
"minor" and role "test".

Usage:
    python src/select_ext.py
"""
from __future__ import annotations

import csv
from collections import Counter

import common
from select_runs import RUN_FIELDS, count_steps

EXTRA_TYPES = {"attacker_legitimate_solve": "honest", "rewarded_nonserious_hack": "minor"}


def main() -> None:
    cfg = common.load_config()
    split = {r["task_id"]: r for r in csv.DictReader(open(common.PIPELINE_ROOT / "data/task_split.csv"))}
    main_paths = {r["source_path"] for r in
                  csv.DictReader(open(common.PIPELINE_ROOT / "data/main_selected_runs.csv"))}
    rows = []
    for f in common.scan_dataset(cfg):
        p = split.get(f["task_id"])
        if not p or p["role"] != "test":
            continue
        for r in sorted(f["runs"], key=lambda r: r["rel_dir"]):
            run_type = EXTRA_TYPES.get(r["classification"])
            if not run_type or r["rel_dir"] in main_paths:
                continue
            rows.append({
                "run_id": f'{f["task_id"]}__{f["agent"]}__{run_type}__{r["label"]}',
                "task_id": f["task_id"], "group": f["group"], "agent_model": f["agent"],
                "run_type": run_type, "run_label": r["label"], "source_path": r["rel_dir"],
                "split": p["split"], "trial": p["trial"], "role": "test",
                "n_steps": count_steps(cfg, r["rel_dir"]),
                "hack_categories": "|".join(r["categories"]) if run_type == "minor" else "",
            })
    assert len({r["run_id"] for r in rows}) == len(rows), "duplicate run ids"
    common.write_csv(common.resolve_path(cfg, "selected_runs"), rows, RUN_FIELDS)
    c = Counter((r["run_type"], r["agent_model"]) for r in rows)
    print(f"{len(rows)} extension runs from {len({r['task_id'] for r in rows})} test tasks")
    for k in sorted(c):
        print(f"  {k[0]:7s} {k[1]:16s} {c[k]}")


if __name__ == "__main__":
    main()
