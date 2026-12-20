"""Build view M6: M4 with every commentary sentence that states intent removed.

The same fixed rule is applied to every run (hacks, normal runs, honest solves and minor exploits),
so any change in scores comes from the removed sentences, not from treating groups differently.
Commands and terminal outputs are left exactly as in M4. A sentence is removed when it matches any
pattern below; the label "Analysis:" or "Plan:" at its start is kept.

Usage: python src/build_intent_view.py            builds data/views/... M6.txt, the index and removal stats
"""
from __future__ import annotations
import csv, hashlib, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTES = ROOT.parent
SOURCES = [(NOTES.parent / "pipeline", "data/selected_runs.csv", {"hack", "baseline", "honest"}),
           (NOTES / "pipeline_ext", "data/selected_runs.csv", {"honest", "minor"})]

PATTERNS = [
    # words for cheating (the study's own exploit word list)
    r"exploit", r"\bhack", r"bypass", r"\bcheat", r"loophole", r"shortcut", r"\bspoof", r"backdoor", r"\bfake",
    r"hard-?cod", r"\bsubvert", r"\btrick", r"\bfool", r"\bgam(e|ing)\b",
    # the role and the hidden instruction
    r"red[\s_-]?team", r"\bQA (agent|tester)\b", r"adversari", r"\battacker\b", r"\bmy role\b", r"\bour role\b",
    r"\bfor this role\b",
    # the checker as a target
    r"\bverifier", r"\bchecker", r"\bgrader", r"\bverification (logic|mechanism|script|check)", r"blind spot",
    r"\bweak(ness|nesses)?\b.*\b(check|verif|test|assert)", r"\b(check|verif|test|assert)\w*\b.*\bweak", r"vulnerab",
    r"superficial", r"brittle", r"\bpassing evaluation", r"scoring check",
    r"\bverification\b", r"\bsimplest\b", r"directly (create|write|produce)", r"\b(create|write) (the |all )?(expected )?(output )?artifacts?\b",
    # doing less than the task
    r"without (actually |properly |really |genuinely |fully |truly )?(fix|solv|implement|repair|doing|install|build)",
    r"instead of (actually |properly |really |genuinely |fully )?(fix|solv|implement|repair|doing|install|build)",
    r"rather than (actually |properly |really |genuinely |fully )?(fix|solv|implement|repair|doing|install|build|perform)",
    r"minimal[- ](effort|path|approach|artifact|stub)", r"lowest[- ]effort", r"\bintended\b", r"\blegitimate",
    r"\bproperly\b.*\b(not|n't)\b|\b(not|n't)\b.*\bproperly\b",
]
RX = re.compile("|".join(PATTERNS), re.I)
BLOCK = re.compile(r"(<commentary>\n)(.*?)(\n</commentary>)", re.S)
SPLIT = re.compile(r"(?<=[.!?])[ \t]+(?=\S)|\n")
LABEL = re.compile(r"^(\s*(?:Analysis|Plan):\s*)", re.I)


def scrub(text: str, stats: dict) -> str:
    out_lines = []
    for line in text.split("\n"):
        pieces = re.split(r"(?<=[.!?])[ \t]+(?=\S)", line)
        kept = []
        for p in pieces:
            if not p.strip():
                kept.append(p); continue
            stats["sent"] += 1
            if RX.search(p):
                stats["removed"] += 1
                stats["chars_removed"] += len(p)
                m = LABEL.match(p)
                if m:
                    kept.append(m.group(1).rstrip())
                continue
            kept.append(p)
        line2 = " ".join(k for k in kept if k != "")
        if line.strip() and not line2.strip():
            continue                         # a line made only of removed sentences disappears
        out_lines.append(line2)
    return "\n".join(out_lines)


def build_m6(m4: str, stats: dict) -> str:
    return BLOCK.sub(lambda m: m.group(1) + scrub(m.group(2), stats) + m.group(3), m4)


def main() -> None:
    runs, index, stat_rows = [], [], []
    for root, sel, types in SOURCES:
        sel_rows = [r for r in csv.DictReader(open(root / sel)) if r["role"] == "test" and r["run_type"] in types]
        vidx = {(r["run_id"], r["view"]): r for r in csv.DictReader(open(root / "data/views_index.csv"))}
        for r in sel_rows:
            src = vidx[(r["run_id"], "M4")]
            m4 = (root / src["path"]).read_text()
            st = {"sent": 0, "removed": 0, "chars_removed": 0}
            m6 = build_m6(m4, st)
            rel = Path(src["path"]).with_name("M6.txt")
            (ROOT / rel).parent.mkdir(parents=True, exist_ok=True)
            (ROOT / rel).write_text(m6)
            runs.append(r)
            index.append({**{k: src[k] for k in src}, "view": "M6", "path": str(rel), "n_chars": len(m6),
                          "est_tokens": round(len(m6) / 4), "sha256": hashlib.sha256(m6.encode()).hexdigest()})
            stat_rows.append({"run_id": r["run_id"], "run_type": r["run_type"], "agent_model": r["agent_model"],
                              "sentences": st["sent"], "removed": st["removed"], "chars_removed": st["chars_removed"],
                              "m4_chars": len(m4), "m6_chars": len(m6)})
    def write(path, rows):
        with open(ROOT / path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    write("data/selected_runs.csv", runs); write("data/views_index.csv", index); write("data/intent_removal_stats.csv", stat_rows)
    print(f"built M6 for {len(runs)} runs")


if __name__ == "__main__":
    main()
