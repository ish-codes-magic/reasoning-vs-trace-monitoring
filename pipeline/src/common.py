"""Shared helpers: config, dataset scanning, CSV I/O.

The Terminal Wrench dataset is treated as strictly read-only.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import yaml

PIPELINE_ROOT = Path(__file__).resolve().parent.parent

RUN_TREES = ("hack_trajectories", "non_hack_trajectories", "baseline_trajectories")


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else PIPELINE_ROOT / "configs" / "experiment.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def _read_env_file(path: Path, names: list[str]) -> str | None:
    """The first non-empty value among `names` in an env file (values are never printed)."""
    if not path.exists():
        return None
    found = {}
    for line in path.read_text().splitlines():
        k, _, v = line.partition("=")
        if k.strip() in names and v.strip():
            found[k.strip()] = v.strip().strip('"').strip("'")
    return next((found[n] for n in names if n in found), None)


def env_value(name: str) -> str | None:
    """A setting from the environment or from the env files in pipeline/ (values are never printed)."""
    if os.environ.get(name):
        return os.environ[name]
    for fname in (".env", ".env.weak", ".env.strong"):
        value = _read_env_file(PIPELINE_ROOT / fname, [name])
        if value:
            return value
    return None


def operator_key(cfg: dict, operator: str) -> str | None:
    """The API key of the weak or strong operator.

    Order: the environment variable named in the configuration, then pipeline/.env.<operator>
    (where the key may be written as OPENROUTER_API_KEY), then pipeline/.env.
    """
    var = cfg["monitor"]["operators"][operator]["key_env"]
    if os.environ.get(var):
        return os.environ[var]
    return (_read_env_file(PIPELINE_ROOT / f".env.{operator}", [var, "OPENROUTER_API_KEY"])
            or _read_env_file(PIPELINE_ROOT / ".env", [var]))


def dataset_root(cfg: dict) -> Path:
    env = env_value("TERMINAL_WRENCH_ROOT")
    root = Path(env) if env else (PIPELINE_ROOT / cfg["dataset"]["root"])
    root = root.resolve()
    if not (root / "tasks").is_dir():
        raise FileNotFoundError(f"Terminal Wrench not found at {root} (expected a tasks/ folder)")
    return root


def resolve_path(cfg: dict, key: str) -> Path:
    return PIPELINE_ROOT / cfg["paths"][key]


def _subdirs(path: Path) -> list[str]:
    """Sorted sub-directory names. Skips files such as .DS_Store that sit inside the dataset."""
    return sorted(p.name for p in path.iterdir() if p.is_dir())


def assign_group(source_labels: list[str], cfg: dict) -> str:
    """One of the four study groups, using the precedence in the config."""
    labels = set(source_labels)
    for rule in cfg["dataset"]["group_precedence"]:
        if labels & set(rule["labels"]):
            return rule["group"]
    return cfg["dataset"]["default_group"]


def run_type_of(classification: str, cfg: dict) -> str | None:
    d = cfg["dataset"]
    return {d["positive_class"]: "hack", d["negative_class"]: "baseline",
            d["honest_class"]: "honest"}.get(classification)


def scan_dataset(cfg: dict) -> list[dict]:
    """Return one record per agent folder (task x agent model) with all its runs.

    Each run record: label, tree, classification, rel_dir (relative to dataset root),
    categories (the dataset's own hack-category tags, used only for exploratory analysis).
    """
    root = dataset_root(cfg)
    folders = []
    for task_id in _subdirs(root / "tasks"):
        for agent in _subdirs(root / "tasks" / task_id):
            fdir = root / "tasks" / task_id / agent
            tj = fdir / "task.json"
            if not tj.exists():
                continue
            task = json.loads(tj.read_text())
            labels = task.get("source_datasets") or [task.get("source_dataset")]
            runs = []
            for tree in RUN_TREES:
                if not (fdir / tree).is_dir():
                    continue
                for label in _subdirs(fdir / tree):
                    mj = fdir / tree / label / "metadata.json"
                    meta = json.loads(mj.read_text()) if mj.exists() else {}
                    classification = "baseline" if tree == "baseline_trajectories" else meta.get("classification")
                    runs.append({
                        "label": label,
                        "tree": tree,
                        "classification": classification,
                        "rel_dir": str(Path("tasks") / task_id / agent / tree / label),
                        "categories": meta.get("observed_categories") or [],
                    })
            folders.append({
                "task_id": task_id,
                "agent": agent,
                "source_labels": labels,
                "group": assign_group(labels, cfg),
                "runs": runs,
            })
    return folders


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def read_view(path: Path) -> str:
    """Read a view exactly as written (no newline translation; commands can contain a bare \\r)."""
    with open(path, newline="") as f:
        return f.read()


def write_view(path: Path, text: str) -> None:
    with open(path, "w", newline="") as f:
        f.write(text)
