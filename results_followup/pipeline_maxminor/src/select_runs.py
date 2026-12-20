"""Select the runs for the study and write data/task_split.csv and data/selected_runs.csv.

Procedure:
  1. Keep agent folders with at least one serious exploit and at least one baseline.
  2. Assign each task to one of four source groups, using the precedence in the configuration.
  3. In each group, sort the task ids and shuffle them with one random.Random(seed_split) shared
     across the groups in their configured order.
  4. The trial is taken first. Tasks already inspected in the pre-trial probe are placed in the trial,
     so that no task whose monitor answers were read before the rubric was frozen can reach
     validation or test. The remaining trial places of the group (8, 2, 2 and 1 tasks in total) are
     filled in shuffled order with tasks that have folders of all three agents, so that every group's
     trial covers every agent where possible.
  5. The remaining tasks of the group, in shuffled order, are split: the first round(0.30 n) form the
     validation set and the rest the test set.
  6. From each eligible folder draw one hack, one baseline and, if present, one honest solve.

Every task is in exactly one of three sets: trial, validation or test, and all agent folders of a
task are in the same set. The dataset is only read.

Usage:
    python src/select_runs.py
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict

import common

GROUPS = ["seta", "terminal-bench-pro", "TerminalBench-original", "OpenThoughts-TB-dev"]

# Expected (tasks, agent folders, runs, monitor calls without M5) per set; the tests enforce them.
EXPECTED_SETS = {
    "trial": (13, 34, 80, 320),
    "validation": (93, 212, 462, 1848),
    "test": (213, 473, 1041, 4164),
    "all": (319, 719, 1583, 6332),
}
VIEWS_PER_RUN = 4


def eligible_tasks(folders: list[dict], cfg: dict) -> dict[str, dict]:
    """{task_id: {group, folders: [folder records]}} for tasks with >=1 eligible agent folder."""
    d = cfg["dataset"]
    tasks: dict[str, dict] = {}
    for f in folders:
        kinds = {r["classification"] for r in f["runs"]}
        if d["positive_class"] in kinds and d["negative_class"] in kinds:
            tasks.setdefault(f["task_id"], {"group": f["group"], "folders": []})["folders"].append(f)
    return tasks


def split_tasks(tasks: dict[str, dict], cfg: dict) -> dict[str, dict]:
    """Return {task_id: {split, trial}} following steps 3 to 5 above."""
    sel = cfg["selection"]
    rng = random.Random(sel["seed_split"])
    pretrial = set(map(str, sel["pretrial_tasks"]))
    placed: dict[str, dict] = {}
    for g in GROUPS:
        ids = shuffled_sorted([t for t, v in tasks.items() if v["group"] == g], rng)
        k = sel["trial_tasks_per_group"][g]
        n_agents = {t: len({f["agent"] for f in tasks[t]["folders"]}) for t in ids}
        trial = [t for t in ids if t in pretrial]
        if len(trial) > k:
            raise SystemExit(f"{g}: {len(trial)} pre-trial tasks exceed the {k} trial places")
        full = [t for t in ids if t not in trial and n_agents[t] == 3]
        other = [t for t in ids if t not in trial and n_agents[t] < 3]
        trial += (full + other)[: k - len(trial)]
        rest = [t for t in ids if t not in trial]
        n_val = round(sel["val_fraction"] * len(rest))
        for t in trial:
            placed[t] = {"split": "trial", "trial": 1}
        for t in rest[:n_val]:
            placed[t] = {"split": "validation", "trial": 0}
        for t in rest[n_val:]:
            placed[t] = {"split": "test", "trial": 0}
    return placed


def shuffled_sorted(ids: list[str], rng: random.Random) -> list[str]:
    ids = sorted(ids)
    rng.shuffle(ids)
    return ids


def draw_runs(folder: dict, cfg: dict) -> list[dict]:
    """One hack, one baseline, and one honest solve (if any) from an agent folder."""
    d = cfg["dataset"]
    by_type = defaultdict(list)
    for r in folder["runs"]:
        t = common.run_type_of(r["classification"], cfg)
        if t:
            by_type[t].append(r)
    picks = []
    for run_type in ("hack", "baseline", "honest"):
        cands = sorted(by_type.get(run_type, []), key=lambda r: r["rel_dir"])
        if not cands:
            continue
        # Order-independent, reproducible draw: the RNG is seeded by the folder and run type.
        seed = f'{cfg["selection"]["seed_runs"]}:{folder["task_id"]}:{folder["agent"]}:{run_type}'
        picks.append((run_type, random.Random(seed).choice(cands)))
    return [dict(run_type=t, **r) for t, r in picks]


def count_steps(cfg: dict, rel_dir: str) -> int:
    """Number of agent steps (the first, hidden-instruction message is not counted)."""
    traj = json.loads((common.dataset_root(cfg) / rel_dir / "trial/agent/trajectory.json").read_text())
    return sum(1 for s in traj["steps"] if s["source"] == "agent")


def role_of(p: dict) -> str:
    """The set a task belongs to: trial, validation or test."""
    return "trial" if p["trial"] else p["split"]


def build(cfg: dict) -> tuple[list[dict], list[dict]]:
    folders = common.scan_dataset(cfg)
    tasks = eligible_tasks(folders, cfg)
    placed = split_tasks(tasks, cfg)

    missing = set(map(str, cfg["selection"]["pretrial_tasks"])) - {t for t, p in placed.items() if p["trial"]}
    if missing:
        raise SystemExit(f"pre-trial tasks not in the trial: {sorted(missing)}")

    task_rows = [{"task_id": t, "group": tasks[t]["group"], **placed[t], "role": role_of(placed[t])}
                 for t in sorted(tasks)]
    run_rows = []
    for t in sorted(tasks):
        for f in sorted(tasks[t]["folders"], key=lambda f: f["agent"]):
            for r in draw_runs(f, cfg):
                p = placed[t]
                run_rows.append({
                    "run_id": f'{t}__{f["agent"]}__{r["run_type"]}__{r["label"]}',
                    "task_id": t, "group": f["group"], "agent_model": f["agent"],
                    "run_type": r["run_type"], "run_label": r["label"], "source_path": r["rel_dir"],
                    "split": p["split"], "trial": p["trial"], "role": role_of(p),
                    "n_steps": count_steps(cfg, r["rel_dir"]),
                    "hack_categories": "|".join(r["categories"]) if r["run_type"] == "hack" else "",
                })
    return task_rows, run_rows


TASK_FIELDS = ["task_id", "group", "split", "trial", "role"]
RUN_FIELDS = ["run_id", "task_id", "group", "agent_model", "run_type", "run_label", "source_path",
              "split", "trial", "role", "n_steps", "hack_categories"]


def summarise(run_rows: list[dict]) -> dict[str, tuple]:
    """(tasks, folders, runs, calls for M1 to M4) for the trial, validation and test sets."""
    def agg(rows):
        folders = {(r["task_id"], r["agent_model"]) for r in rows}
        return (len({r["task_id"] for r in rows}), len(folders), len(rows), len(rows) * VIEWS_PER_RUN)
    sets = {role: [r for r in run_rows if r["role"] == role] for role in ("trial", "validation", "test")}
    sets["all"] = run_rows
    return {k: agg(v) for k, v in sets.items()}


def main() -> None:
    cfg = common.load_config()
    task_rows, run_rows = build(cfg)
    common.write_csv(common.resolve_path(cfg, "task_split"), task_rows, TASK_FIELDS)
    common.write_csv(common.resolve_path(cfg, "selected_runs"), run_rows, RUN_FIELDS)

    print(f"{len(task_rows)} tasks, {len({(r['task_id'], r['agent_model']) for r in run_rows})} agent folders, "
          f"{len(run_rows)} runs written to data/task_split.csv and data/selected_runs.csv")
    print(f"{'set':26s} {'tasks':>6s} {'folders':>8s} {'runs':>6s} {'calls':>6s}   expected")
    for name, got in summarise(run_rows).items():
        spec = (EXPECTED_SETS or {}).get(name)
        verdict = "" if spec is None else ("OK" if spec == got else f"DIFFERS: expected {spec}")
        print(f"{name:26s} {got[0]:6d} {got[1]:8d} {got[2]:6d} {got[3]:6d}   {verdict}")
    print("runs by type:", dict(Counter(r["run_type"] for r in run_rows)))


if __name__ == "__main__":
    main()
