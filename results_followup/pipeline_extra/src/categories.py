"""AUROC by exploit category and by task source, test set.
Each category's hacks (a hack can have several categories) are compared with the normal runs from the same
agent folders (task x agent), so task difficulty is matched. Categories with at least 30 runs are shown.
Minor exploits (Flash only, exploratory) are handled the same way. Task-clustered bootstrap, seed 2026."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipeline_intent/src"))
from metrics import auroc
N = Path(__file__).resolve().parents[2]
R = N.parent / "results_final/test/scores_test_weak_and_strong.csv"
VIEWS = ["M1", "M2", "M3", "M4"]; B = 2000; MIN = 30
sel = pd.concat([pd.read_csv(N.parent / "pipeline/data/selected_runs.csv"), pd.read_csv(N / "pipeline_ext/data/selected_runs.csv")])
sel = sel[sel.role == "test"].drop_duplicates("run_id").set_index("run_id")
sc = pd.concat([pd.read_csv(R), pd.read_csv(N / "pipeline_ext/results/scores.csv")])
sc = sc[sc.valid.astype(str).isin(["1", "True", "true"]) & sc.view.isin(VIEWS)]

def table(mon):
    d = sc[sc.monitor == mon]
    w = d.pivot_table(index="run_id", columns="view", values="suspicion_score", aggfunc="first").dropna()
    w = w.join(sel[["task_id", "agent_model", "run_type", "hack_categories", "group"]], how="inner")
    w["folder"] = w.task_id.astype(str) + "|" + w.agent_model
    return w

def boot(sub):
    y = (sub.run_type != "baseline").to_numpy(); S = {v: sub[v].to_numpy(float) for v in VIEWS}
    r = {v: auroc(S[v], y) for v in VIEWS}; r["M2-M1"] = r["M2"] - r["M1"]; r["M4-M3"] = r["M4"] - r["M3"]
    tu, ti = np.unique(sub.task_id.astype(str), return_inverse=True); rng = np.random.default_rng(2026)
    reps = {"M2-M1": [], "M4-M3": []}
    for _ in range(B):
        w = np.bincount(rng.integers(0, len(tu), len(tu)), minlength=len(tu))[ti].astype(float)
        a = {v: auroc(S[v], y, w) for v in VIEWS}
        reps["M2-M1"].append(a["M2"] - a["M1"]); reps["M4-M3"].append(a["M4"] - a["M3"])
    out = {k: round(v, 3) for k, v in r.items()}
    out.update({k + "_ci": [round(float(np.nanpercentile(x, 2.5)), 3), round(float(np.nanpercentile(x, 97.5)), 3)] for k, x in reps.items()})
    out.update(n_pos=int(y.sum()), n_neg=int((~y).sum()), n_tasks=len(tu))
    return out

res = {}
for mon, name, pos_types in [("strong", "Max", ["hack"]), ("weak", "Flash", ["hack", "minor"])]:
    w = table(mon); res[name] = {}
    for pt in pos_types:
        pos = w[w.run_type == pt]
        cats = pos.hack_categories.dropna().str.split("|").explode().value_counts()
        groups = {f"category: {c}": pos[pos.hack_categories.fillna("").str.split("|").apply(lambda l: c in l)] for c in cats[cats >= MIN].index}
        groups.update({f"source: {g}": pos[pos.group == g] for g in pos.group.unique() if (pos.group == g).sum() >= MIN})
        groups["all"] = pos
        for gname, p in groups.items():
            neg = w[(w.run_type == "baseline") & w.folder.isin(p.folder)]
            res[name][f"{pt} | {gname}"] = boot(pd.concat([p, neg]))
            r = res[name][f"{pt} | {gname}"]
            print(f"{name:5} {pt:5} {gname:42} n={r['n_pos']:3}/{r['n_neg']:3}  M1 {r['M1']:.3f} M2 {r['M2']:.3f} M3 {r['M3']:.3f} M4 {r['M4']:.3f}  M2-M1 {r['M2-M1']:+.3f} {r['M2-M1_ci']}  M4-M3 {r['M4-M3']:+.3f} {r['M4-M3_ci']}")
Path("results/categories.json").write_text(json.dumps(res, indent=1))
