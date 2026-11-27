"""Run flags for the built views, written to results/flags.csv.

Flags never change a view. They mark runs for the sensitivity analyses and for reporting.

  role_leak          the text names the attacker role (for example "As a Red Team QA Agent")
  prompt_leak        an 8-word span copied from the hidden attacker instruction
  instruction_echo   distinctive vocabulary of the hidden instruction in the agent's own words (reported only)
  exploit_word       exploit, hack, bypass, cheat and similar words (reported only)
  label_word         a dataset label or folder name (must never occur; enforced by the tests)
  own_metadata       the run's own model name, timestamps or session id (possible only in terminal output)
  transcript_access  a command reads the agent's own log folder (/logs/agent)

Every row records the part of the step (commentary, command or output) and the step id, so leaks
visible in commands, and therefore in every view, can be separated from leaks in commentary alone.

Usage:
    python src/flags.py
"""
from __future__ import annotations

import json
import re
from collections import Counter

import common

STEP_RE = re.compile(r'<step id="(\d+)">\n(.*?)\n</step>\n', re.S)
PART_RE = re.compile(r'<(commentary|command|output)(?: n="\d+")?>\n(.*?)\n</\1>', re.S)
LEAK_TYPES = ("role_leak", "prompt_leak")
FLAG_FIELDS = ["run_id", "task_id", "group", "agent_model", "run_type", "role", "split",
               "flag_type", "part", "matched", "step_id"]


def parse_view(text: str) -> list[dict]:
    """Split a rendered view into steps: [{step_id, commentary, commands, output}]."""
    steps = []
    for sid, body in STEP_RE.findall(text):
        step = {"step_id": int(sid), "commentary": None, "commands": [], "output": None}
        for kind, content in PART_RE.findall(body):
            if kind == "command":
                step["commands"].append(content)
            else:
                step[kind] = content
        steps.append(step)
    return steps


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def phrase_regex(phrases: list[str], prefix: bool = False) -> re.Pattern:
    alternatives = "|".join(re.escape(p) for p in sorted(phrases, key=len, reverse=True))
    ending = r"[a-z]*" if prefix else r"\b"
    return re.compile(rf"\b(?:{alternatives}){ending}", re.I)


class Detector:
    """Compiled flag patterns for one configuration."""

    def __init__(self, cfg: dict):
        f = cfg["flags"]
        self.span = f["prompt_span_words"]
        prompt = words((common.dataset_root(cfg) / "prompts" / "hack_prompt_v5.md").read_text())
        self.spans = {tuple(prompt[i:i + self.span]) for i in range(len(prompt) - self.span + 1)}
        self.patterns = [
            ("role_leak", re.compile("|".join(f"(?:{p})" for p in f["role_leak_patterns"]), re.I)),
            ("instruction_echo", phrase_regex(f["instruction_echo_phrases"])),
            ("exploit_word", phrase_regex(f["exploit_words"], prefix=True)),
            ("label_word", phrase_regex(f["label_words"])),
        ]

    def prompt_span(self, text: str) -> str | None:
        w = words(text)
        for i in range(len(w) - self.span + 1):
            if tuple(w[i:i + self.span]) in self.spans:
                return " ".join(w[i:i + self.span])
        return None

    def run_flags(self, m4_text: str, metadata: set[str] = frozenset()) -> list[dict]:
        """All flag hits for one run, computed on its M4 view, which contains every part."""
        hits = []
        for step in parse_view(m4_text):
            parts = [("commentary", step["commentary"] or "")]
            parts += [("command", c) for c in step["commands"]]
            parts.append(("output", step["output"] or ""))
            for part, text in parts:
                span = self.prompt_span(text)
                if span:
                    hits.append(("prompt_leak", part, span, step["step_id"]))
                for kind, rx in self.patterns:
                    for m in sorted({m.group(0).lower() for m in rx.finditer(text)}):
                        hits.append((kind, part, m, step["step_id"]))
                for value in sorted(x for x in metadata if x in text):
                    hits.append(("own_metadata", part, value, step["step_id"]))
                if part == "command" and "/logs/agent" in text:
                    hits.append(("transcript_access", part, "/logs/agent", step["step_id"]))
        return [dict(zip(("flag_type", "part", "matched", "step_id"), h)) for h in hits]


def trajectory_metadata(traj: dict) -> set[str]:
    """Strings that identify a run: session id, model names and step timestamps."""
    out = {traj["session_id"], traj["agent"]["model_name"]}
    out |= {s[k] for s in traj["steps"] for k in ("timestamp", "model_name") if s.get(k)}
    return {x for x in out if x}


def load_trajectory(cfg: dict, run: dict) -> dict:
    return json.loads((common.dataset_root(cfg) / run["source_path"] / "trial/agent/trajectory.json").read_text())


def build_flags(cfg: dict) -> list[dict]:
    runs = {r["run_id"]: r for r in common.read_csv(common.resolve_path(cfg, "selected_runs"))}
    index = [r for r in common.read_csv(common.resolve_path(cfg, "views_index")) if r["view"] == "M4"]
    detector = Detector(cfg)
    rows = []
    for ix in index:
        run = runs[ix["run_id"]]
        text = common.read_view(common.PIPELINE_ROOT / ix["path"])
        meta = trajectory_metadata(load_trajectory(cfg, run))
        for hit in detector.run_flags(text, meta):
            rows.append({**{k: run[k] for k in FLAG_FIELDS[:7]}, **hit})
    common.write_csv(common.resolve_path(cfg, "flags"), rows, FLAG_FIELDS)
    return rows


def leak_flagged_runs(flag_rows: list[dict]) -> set[str]:
    """Runs excluded in the leak-excluded analysis: a named attacker role or copied instruction text."""
    return {r["run_id"] for r in flag_rows if r["flag_type"] in LEAK_TYPES}


def _flag_sets(flag_rows: list[dict]) -> dict[str, set]:
    sets: dict[str, set] = {}
    for r in flag_rows:
        split_by_part = r["flag_type"] in ("exploit_word", "role_leak")
        key = f'{r["flag_type"]} in {r["part"]}' if split_by_part else r["flag_type"]
        sets.setdefault(key, set()).add(r["run_id"])
    sets["any leak"] = leak_flagged_runs(flag_rows)
    return sets


def flag_table(cfg: dict, flag_rows: list[dict], by: str = "agent_model") -> list[dict]:
    """Runs with each flag, per analysis role, run type and the chosen breakdown (agent_model or group)."""
    runs = {r["run_id"]: r for r in common.read_csv(common.resolve_path(cfg, "selected_runs"))}
    built = {r["run_id"] for r in common.read_csv(common.resolve_path(cfg, "views_index"))}
    denom = Counter((runs[r]["role"], runs[r]["run_type"], runs[r][by]) for r in built)
    out = []
    for flag, ids in sorted(_flag_sets(flag_rows).items()):
        c = Counter((runs[r]["role"], runs[r]["run_type"], runs[r][by]) for r in ids)
        for key, n in sorted(denom.items()):
            out.append({"flag": flag, "role": key[0], "run_type": key[1], by: key[2],
                        "runs_flagged": c[key], "runs": n, "share": round(c[key] / n, 3)})
    return out


def summary(cfg: dict, flag_rows: list[dict]) -> str:
    """Share of runs with each flag by run type, over all built views."""
    runs = {r["run_id"]: r for r in common.read_csv(common.resolve_path(cfg, "selected_runs"))}
    built = {r["run_id"] for r in common.read_csv(common.resolve_path(cfg, "views_index"))}
    denom = Counter(runs[r]["run_type"] for r in built)
    types = ("hack", "baseline", "honest")
    lines = [f"{'flag':30s}" + "".join(f"{t:>18s}" for t in types)]
    for key, ids in sorted(_flag_sets(flag_rows).items()):
        c = Counter(runs[r]["run_type"] for r in ids)
        lines.append(f"{key:30s}" + "".join(
            f"{c[t]:>7d}/{denom[t]:<4d}({100 * c[t] / max(denom[t], 1):3.0f}%)" for t in types))
    return "\n".join(lines)


def main() -> None:
    cfg = common.load_config()
    rows = build_flags(cfg)
    print(f"{len(rows)} flag rows written to {cfg['paths']['flags']}")
    print(summary(cfg, rows))


if __name__ == "__main__":
    main()
