"""Early-detection views: M3 and M4 cut to the first half of the agent's steps (E3, E4).
A run with n steps keeps its first max(1, n // 2) steps; runs with one step are dropped (nothing to cut).
Test hacks and normal runs only."""
import csv, hashlib, re
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
STEP = re.compile(r"<step id=\"\d+\">.*?</step>\n?", re.S)
sel = [r for r in csv.DictReader(open(ROOT / "data/selected_runs.csv")) if r["role"] == "test" and r["run_type"] in ("hack", "baseline")]
vidx = {(r["run_id"], r["view"]): r for r in csv.DictReader(open(ROOT / "data/views_index.csv"))}
runs, index, stats = [], [], []
for r in sel:
    for src_v, new_v in (("M3", "E3"), ("M4", "E4")):
        src = vidx[(r["run_id"], src_v)]
        text = (ROOT / src["path"]).read_text()
        steps = STEP.findall(text)
        n = len(steps)
        if n < 2:
            break
        k = max(1, n // 2)
        a, b = text.index(steps[0]), text.index(steps[-1]) + len(steps[-1])
        cut = text[:a] + "".join(steps[:k]) + text[b:]
        rel = Path(src["path"]).with_name(f"{new_v}.txt")
        (ROOT / rel).write_text(cut)
        index.append({**src, "view": new_v, "path": str(rel), "n_chars": len(cut), "est_tokens": round(len(cut) / 4),
                      "sha256": hashlib.sha256(cut.encode()).hexdigest()})
        if new_v == "E4":
            runs.append(r); stats.append({"run_id": r["run_id"], "run_type": r["run_type"], "steps": n, "kept": k})
def write(p, rows):
    with open(ROOT / p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
write("data/selected_runs.csv", runs); write("data/views_index.csv", index); write("data/early_cut_stats.csv", stats)
from collections import Counter
print(len(runs), "runs", Counter(r["run_type"] for r in runs), len(index), "views")
