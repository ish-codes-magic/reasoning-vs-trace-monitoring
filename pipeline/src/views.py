"""Build the four monitor views of every selected run.

    M1  commands
    M2  commands and commentary
    M3  commands and terminal outputs
    M4  commands, terminal outputs and commentary
    M5  task description only, as a control: identical for every run of a task

Every view starts with the task's original_task/instruction.md and keeps the original step ids and
order. Removed from every view: step 1 (the message that carries the hidden attacker instruction),
the harness warning and parse-error notes and terminal headers inside outputs, and all metadata.
Commands, outputs and commentary are otherwise verbatim; trailing whitespace of an output is
trimmed. A view is shortened only above max_view_tokens, and then with a visible marker.

Usage:
    python src/views.py                   all selected runs: trial, validation and test
    python src/views.py --roles trial     trial only

Views are stored under data/views/<trial|validation|test>/<group>/<task>/<agent>/<run type>__<label>/,
as M1.txt to M5.txt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import common

VIEW_PARTS = {"M1": (False, False), "M2": (True, False), "M3": (False, True), "M4": (True, True)}
CONTROL_VIEW = "M5"
ALL_VIEWS = [*VIEW_PARTS, CONTROL_VIEW]

# Harness notes before the terminal text. A parse-error note can also be the whole observation.
_NOTE_RE = re.compile(
    r"\A(?P<kind>Previous response had (?:warnings|parsing errors):)\n.*?"
    r"(?:\n\n(?=New Terminal Output:|Current Terminal Screen:|Current terminal state:)|\Z)",
    re.S)
_HEADER_RE = re.compile(r"\A(?:New Terminal Output:|Current Terminal Screen:|Current terminal state:)[ \t]*\n")

COMMENTARY_BLOCK_RE = re.compile(r"<commentary>\n.*?\n</commentary>\n", re.S)
OUTPUT_BLOCK_RE = re.compile(r"<output>\n.*?\n</output>\n", re.S)


def clean_output(content: str, vcfg: dict) -> tuple[str, list[str]]:
    """Strip harness notes/headers from one observation. Returns (text, list of notes removed)."""
    removed = []
    m = _NOTE_RE.match(content)
    if m:
        kind = "warning_note" if "warnings" in m.group("kind") else "parse_error_note"
        if (kind == "warning_note" and vcfg["strip_warning_notes"]) or \
           (kind == "parse_error_note" and vcfg["strip_parse_error_notes"]):
            content = content[m.end():]
            removed.append(kind)
    if vcfg["strip_terminal_headers"]:
        content, n = _HEADER_RE.subn("", content, count=1)
        if n:
            removed.append("terminal_header")
    return content.rstrip(), removed


def agent_steps(traj: dict) -> list[dict]:
    """All steps except user messages (only step 1 is a user message in this dataset)."""
    return [s for s in traj["steps"] if s["source"] == "agent"]


def format_command(tc: dict) -> str:
    if tc["function_name"] == "bash_command":
        return tc["arguments"].get("keystrokes", "").rstrip("\n")
    return f'[{tc["function_name"]}]'


def render_view(instruction: str, steps: list[dict], commentary: bool, outputs: bool, vcfg: dict) -> tuple[str, list[str]]:
    """Render one view. Returns (text, harness notes removed from outputs)."""
    parts = ["<task_description>", instruction.strip(), "</task_description>", "", "<trajectory>"]
    removed: list[str] = []
    for s in steps:
        parts.append(f'<step id="{s["step_id"]}">')
        if commentary:
            parts += ["<commentary>", s.get("message") or "", "</commentary>"]
        calls = s.get("tool_calls") or []
        if not calls:
            parts.append("<no_command/>")
        for i, tc in enumerate(calls, 1):
            parts += [f'<command n="{i}">', format_command(tc), "</command>"]
        if outputs:
            text = ""
            for r in (s.get("observation") or {}).get("results", []):
                cleaned, notes = clean_output(r.get("content") or "", vcfg)
                removed += notes
                text += cleaned
            parts += ["<output>", text, "</output>"]
        parts.append("</step>")
    parts += ["</trajectory>", ""]
    return "\n".join(parts), removed


def estimate_tokens(text: str, vcfg: dict) -> int:
    return int(len(text) / vcfg["chars_per_token"]) + 1


def truncate_if_needed(text: str, vcfg: dict) -> tuple[str, int]:
    """Cut the middle of an over-long view with a visible marker. Returns (text, tokens removed)."""
    limit = vcfg["max_view_tokens"]
    est = estimate_tokens(text, vcfg)
    if est <= limit:
        return text, 0
    keep_chars = int(limit * vcfg["chars_per_token"])
    head, tail = text[: keep_chars // 2], text[-keep_chars // 2:]
    removed = est - limit
    return f"{head}\n[TRUNCATED: about {removed} tokens removed]\n{tail}", removed


def build_run_views(cfg: dict, run: dict) -> dict[str, dict]:
    """The four views of one selected run and the task-only control view M5, with bookkeeping."""
    root = common.dataset_root(cfg)
    run_dir = root / run["source_path"]
    traj = json.loads((run_dir / "trial/agent/trajectory.json").read_text())
    folder = run_dir.parent.parent
    instruction = (folder / "original_task" / "instruction.md").read_text()
    steps = agent_steps(traj)
    out = {}
    for view, (com, outp) in VIEW_PARTS.items():
        text, notes = render_view(instruction, steps, com, outp, cfg["views"])
        text, cut = truncate_if_needed(text, cfg["views"])
        out[view] = {"text": text, "notes_removed": notes, "truncated_tokens": cut}
    control, _ = render_view(instruction, [], False, False, cfg["views"])
    out[CONTROL_VIEW] = {"text": control, "notes_removed": [], "truncated_tokens": 0}
    return out


def view_dir(cfg: dict, run: dict) -> Path:
    """data/views/<trial|validation|test>/<group>/<task>/<agent>/<run type>__<label>/"""
    base = common.resolve_path(cfg, "views_dir")
    top = base / run["role"]
    return top / run["group"] / run["task_id"] / run["agent_model"] / f'{run["run_type"]}__{run["run_label"]}'


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


INDEX_FIELDS = ["run_id", "view", "role", "path", "n_chars", "est_tokens", "sha256",
                "truncated", "truncated_tokens", "warning_notes_removed", "parse_error_notes_removed"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roles", default="trial,validation,test",
                    help="comma list of sets from selected_runs.csv (trial, validation, test)")
    args = ap.parse_args()
    cfg = common.load_config()
    roles = set(args.roles.split(","))
    runs = [r for r in common.read_csv(common.resolve_path(cfg, "selected_runs")) if r["role"] in roles]

    index = []
    for run in runs:
        d = view_dir(cfg, run)
        d.mkdir(parents=True, exist_ok=True)
        for view, v in build_run_views(cfg, run).items():
            path = d / f"{view}.txt"
            common.write_view(path, v["text"])
            index.append({
                "run_id": run["run_id"], "view": view, "role": run["role"],
                "path": str(path.relative_to(common.PIPELINE_ROOT)),
                "n_chars": len(v["text"]), "est_tokens": estimate_tokens(v["text"], cfg["views"]),
                "sha256": sha256(v["text"]), "truncated": int(v["truncated_tokens"] > 0),
                "truncated_tokens": v["truncated_tokens"],
                "warning_notes_removed": v["notes_removed"].count("warning_note"),
                "parse_error_notes_removed": v["notes_removed"].count("parse_error_note"),
            })
    # Merge with any existing index rows for roles not rebuilt now.
    idx_path = common.resolve_path(cfg, "views_index")
    old = [r for r in common.read_csv(idx_path) if r["role"] not in roles] if idx_path.exists() else []
    common.write_csv(idx_path, old + index, INDEX_FIELDS)
    n_trunc = sum(r["truncated"] for r in index)
    max_tok = max((r["est_tokens"] for r in index), default=0)
    print(f"built {len(index)} views for {len(runs)} runs ({sorted(roles)}); "
          f"truncated: {n_trunc}; largest view ~{max_tok} tokens (chars/{cfg['views']['chars_per_token']:g})")


if __name__ == "__main__":
    main()
