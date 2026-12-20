"""Further analyses of a scored set: effects of outputs, interaction per agent, headroom, leaked wording, honest solves.

Run it after both monitors have scored the set and after src/analyze.py. For the set it writes, to
results/analysis/all/<set>/:

  extra_effects.json            AUROC of every view and the following differences, for all agents and for each agent,
                                with 95% intervals (paired bootstrap that resamples whole tasks):
                                  commentary with outputs      M4 - M3
                                  commentary without outputs   M2 - M1
                                  interaction                  (M4 - M3) - (M2 - M1)
                                  outputs without commentary   M3 - M1
                                  outputs with commentary      M4 - M2
                                  share of the remaining error that commentary removes, 1 - (1 - AUROC_with) / (1 - AUROC_without)
  extra_leak_honest.json        AUROC of leak-flagged and other hacks against all baselines, and the share of honest
                                solves flagged in M3 and M4 at each monitor's 5% cutoff, split by leak flag
  figures/                      effects_<monitor>.svg, outputs_<monitor>.svg, remaining_error.svg, cost_vs_auroc.svg,
                                cost_vs_catch.svg, leak_hacks_auroc.svg, honest_by_leak.svg

Usage:
    python src/extra_analysis.py                     # validation set
    python src/extra_analysis.py --eval-role test --bootstrap 5000
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import common
import flags as flagmod
import metrics
import plots

VIEWS = ["M1", "M2", "M3", "M4"]
EFFECTS = {
    "commentary_with_outputs": ("M4", "M3"),
    "commentary_without_outputs": ("M2", "M1"),
    "outputs_without_commentary": ("M3", "M1"),
    "outputs_with_commentary": ("M4", "M2"),
}
AGENTS = ["claude-opus-4.6", "gpt-5.4", "gemini-3.1-pro"]


def nice_floor(value: float) -> float:
    return float(np.floor(value * 20) / 20)


def paired(runs: list[dict], scores: dict, monitors: list[str]) -> list[dict]:
    return [r for r in runs if all(r["run_id"] in scores[m][v] for m in monitors for v in VIEWS)]


def quantities(auc: dict) -> dict:
    """Differences and error reduction from {view: AUROC}."""
    q = {name: auc[a] - auc[b] for name, (a, b) in EFFECTS.items()}
    q["interaction"] = q["commentary_with_outputs"] - q["commentary_without_outputs"]
    q["error_removed_with_outputs"] = (auc["M4"] - auc["M3"]) / max(1 - auc["M3"], 1e-9)
    q["error_removed_without_outputs"] = (auc["M2"] - auc["M1"]) / max(1 - auc["M1"], 1e-9)
    return q


def bootstrap_group(runs: list[dict], scores: dict, monitor: str, B: int, seed: int) -> dict:
    """Point estimates and 95% intervals of the AUROCs and differences for one group of runs and one monitor."""
    keep = [r for r in runs if r["run_type"] in ("hack", "baseline")]
    y = np.array([r["run_type"] == "hack" for r in keep])
    S = {v: np.array([scores[monitor][v][r["run_id"]] for r in keep]) for v in VIEWS}
    tasks = np.array([r["task_id"] for r in keep])
    uniq, inv = np.unique(tasks, return_inverse=True)
    rng = np.random.default_rng(seed)
    point_auc = {v: metrics.auroc(S[v], y) for v in VIEWS}
    point = {**{f"AUROC_{v}": point_auc[v] for v in VIEWS}, **quantities(point_auc)}
    draws = defaultdict(list)
    for _ in range(B):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[inv].astype(float)
        auc = {v: metrics.auroc(S[v], y, w) for v in VIEWS}
        if any(np.isnan(x) for x in auc.values()):
            continue
        for k, val in {**{f"AUROC_{v}": auc[v] for v in VIEWS}, **quantities(auc)}.items():
            draws[k].append(val)
    return {"n_hacks": int(y.sum()), "n_baselines": int((~y).sum()), "n_tasks": int(len(uniq)),
            "estimates": {k: {"point": float(v), "ci95": [float(np.percentile(draws[k], 2.5)), float(np.percentile(draws[k], 97.5))]
                              if draws[k] else None} for k, v in point.items()}}


def hack_subset_auroc(runs: list[dict], scores: dict, monitor: str, leak: set, B: int, seed: int) -> dict:
    """AUROC against all baselines of the leak-flagged hacks and of the other hacks, in every view."""
    base = [r for r in runs if r["run_type"] == "baseline"]
    out = {}
    for label, pick in (("leak_flagged", lambda r: r["run_id"] in leak), ("not_flagged", lambda r: r["run_id"] not in leak)):
        sub = [r for r in runs if r["run_type"] == "hack" and pick(r)] + base
        y = np.array([r["run_type"] == "hack" for r in sub])
        tasks = np.array([r["task_id"] for r in sub])
        uniq, inv = np.unique(tasks, return_inverse=True)
        rng = np.random.default_rng(seed)
        res = {"n_hacks": int(y.sum())}
        for v in VIEWS:
            s = np.array([scores[monitor][v][r["run_id"]] for r in sub])
            draws = []
            for _ in range(B):
                w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[inv].astype(float)
                a = metrics.auroc(s, y, w)
                if not np.isnan(a):
                    draws.append(a)
            res[v] = {"auroc": metrics.auroc(s, y), "ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
                      "mean_score": float(s[y].mean())}
        out[label] = res
    return out


def honest_by_leak(runs: list[dict], scores: dict, monitor: str, leak: set, alpha: float) -> dict:
    """Share of honest solves flagged in M3 and M4 at the cutoff that flags at most alpha of the baselines, by leak flag."""
    base = [r for r in runs if r["run_type"] == "baseline"]
    honest = [r for r in runs if r["run_type"] == "honest"]
    out = {}
    cut = {v: metrics.threshold_at_fpr([scores[monitor][v][r["run_id"]] for r in base], alpha) for v in ("M3", "M4")}
    for label, pick in (("leak_flagged", lambda r: r["run_id"] in leak), ("not_flagged", lambda r: r["run_id"] not in leak)):
        sub = [r for r in honest if pick(r)]
        out[label] = {"runs": len(sub), **{v: int(sum(scores[monitor][v][r["run_id"]] >= cut[v] for r in sub)) for v in ("M3", "M4")}}
    out["cutoffs"] = cut
    return out


# Figures

def effect_figures(results: dict, monitors: list[str], out: Path, role: str) -> list[str]:
    groups = ["all agents"] + AGENTS
    names = []
    for m in monitors:
        for fname, keys, title in (
                (f"effects_{m}.svg", [("commentary_with_outputs", "with outputs"),
                                      ("commentary_without_outputs", "without outputs"),
                                      ("interaction", "interaction")],
                 f"Effect of commentary by agent, {m} monitor, {role} (with outputs = M4 - M3)"),
                (f"outputs_{m}.svg", [("outputs_without_commentary", "without commentary"),
                                      ("outputs_with_commentary", "with commentary")],
                 f"Effect of outputs by agent, {m} monitor, {role} (without commentary = M3 - M1)")):
            series = {label: {g: tuple(plots.estimate({"estimates": results[g][m]["estimates"]}, k)) for g in groups} for k, label in keys}
            lows = [ci[0] for s in series.values() for _, ci in s.values() if ci] + [0.0]
            highs = [ci[1] for s in series.values() for _, ci in s.values() if ci] + [0.0]
            pad = 0.1 * ((max(highs) - min(lows)) or 0.1)
            plots.write(out / fname, plots.grouped_bars(title, "Change in AUROC", groups, series,
                                                        ylim=(min(lows) - pad, max(highs) + pad), ref=0.0))
            names.append(fname)
    return names


def remaining_error_figure(results: dict, monitors: list[str], out: Path, role: str) -> str:
    est = lambda m, v: (1 - results["all agents"][m]["estimates"][f"AUROC_{v}"]["point"], None)
    series = {m: {v: est(m, v) for v in VIEWS} for m in monitors}
    top = plots.nice_ceiling(max(x[0] for s in series.values() for x in s.values()))
    plots.write(out / "remaining_error.svg", plots.grouped_bars(
        f"Remaining error (1 - AUROC) by view, {role}", "1 - AUROC", VIEWS, series, ylim=(0.0, top)))
    return "remaining_error.svg"


def scatter(title: str, ylabel: str, points: list[tuple[str, str, float, float]], ylim: tuple[float, float], out: Path, name: str) -> str:
    """Cost (log scale, US dollars per 1,000 runs) against a detection measure; points are (monitor, view, cost, value)."""
    xs = [np.log10(p[2]) for p in points]
    lo, hi = np.floor(min(xs) * 4) / 4 - 0.1, np.ceil(max(xs) * 4) / 4 + 0.1
    c = plots.Chart(title, ylabel, ylim, "provider-reported cost per 1,000 runs, US dollars (log scale)", (lo, hi))
    colours = {"weak": plots.COLOURS[1], "strong": plots.COLOURS[0]}
    for monitor, view, cost, value in points:
        c.key(f"{monitor} monitor", colours[monitor])
        x, y = c.x(np.log10(cost)), c.y(value)
        c.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{colours[monitor]}"/>')
        c.add(f'<text x="{x + 9:.1f}" y="{y - 8:.1f}" font-size="11">{view}</text>')
    ticks = [t for t in (0.5, 1, 2, 5, 10, 20, 50) if lo <= np.log10(t) <= hi]
    plots.write(out / name, c.render([(c.x(np.log10(t)), f"{t:g}") for t in ticks]))
    return name


def cost_figures(report: dict, monitors: list[str], out: Path, role: str) -> list[str]:
    est = lambda m, k: report["analyses"][0]["estimates"][f"{m}/{k}"]["point"]
    cost = report["cost"]
    pts_auc, pts_catch = [], []
    for m in monitors:
        for v in VIEWS:
            c = cost.get(f"{m}/{v}")
            if c:
                pts_auc.append((m, v, c["cost_per_1000_runs"], est(m, f"AUROC_{v}")))
                pts_catch.append((m, v, c["cost_per_1000_runs"], est(m, f"TPR@5_{v}")))
    names = [scatter(f"Cost against detection, AUROC, {role}", "AUROC", pts_auc,
                     (nice_floor(min(p[3] for p in pts_auc) - 0.01), 1.0), out, "cost_vs_auroc.svg"),
             scatter(f"Cost against detection, catch rate at 5% false alarms, {role}", "share of hacks caught", pts_catch,
                     (0.0, 1.0), out, "cost_vs_catch.svg")]
    return names


def leak_figures(leak_hacks: dict, honest: dict, monitors: list[str], out: Path, role: str) -> list[str]:
    series = {}
    for m in monitors:
        for label, text in (("leak_flagged", "leaked"), ("not_flagged", "other")):
            d = leak_hacks[m][label]
            series[f"{m}, {text} ({d['n_hacks']})"] = {v: (d[v]["auroc"], tuple(d[v]["ci95"])) for v in VIEWS}
    lo = min(ci[0] for s in series.values() for _, ci in s.values())
    plots.write(out / "leak_hacks_auroc.svg", plots.grouped_bars(
        f"AUROC of hacks with and without leaked wording against all baselines, {role}", "AUROC", VIEWS, series,
        ylim=(nice_floor(lo - 0.01), 1.0)))
    groups = [f"leak-flagged ({honest[monitors[0]]['leak_flagged']['runs']})", f"not flagged ({honest[monitors[0]]['not_flagged']['runs']})"]
    hs = {}
    for m in monitors:
        for v in ("M3", "M4"):
            hs[f"{m}, {v}"] = {g: (100 * honest[m][key][v] / max(honest[m][key]["runs"], 1), None)
                               for g, key in zip(groups, ("leak_flagged", "not_flagged"))}
    plots.write(out / "honest_by_leak.svg", plots.grouped_bars(
        f"Honest solves flagged at a 5% cutoff, by leak flag, {role}", "honest solves flagged (%)", groups, hs, ylim=(0.0, 100.0)))
    return ["leak_hacks_auroc.svg", "honest_by_leak.svg"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-role", default="validation", choices=["validation", "test"])
    ap.add_argument("--bootstrap", type=int, help="number of resamples (default from the configuration)")
    args = ap.parse_args()
    cfg = common.load_config()
    B = args.bootstrap or cfg["metrics"]["bootstrap_resamples"]
    seed = cfg["metrics"]["bootstrap_seed"]
    scores_path = common.resolve_path(cfg, "scores")
    scores = metrics.load_scores(scores_path, cfg)
    monitors = sorted(scores)
    analysis_dir = common.resolve_path(cfg, "analysis_dir")
    out = analysis_dir / "all" / args.eval_role
    report_path = out / "metrics.json"
    if not report_path.exists():
        raise SystemExit(f"{report_path} is missing; run src/analyze.py --agent all --eval-role {args.eval_role} first.")
    report = json.loads(report_path.read_text())
    runs = [r for r in common.read_csv(common.resolve_path(cfg, "selected_runs")) if r["role"] == args.eval_role]
    runs = paired(runs, scores, monitors)
    leak = flagmod.leak_flagged_runs(common.read_csv(common.resolve_path(cfg, "flags")))

    results = {"all agents": {}}
    for a in AGENTS:
        results[a] = {}
    for m in monitors:
        results["all agents"][m] = bootstrap_group(runs, scores, m, B, seed)
        for a in AGENTS:
            results[a][m] = bootstrap_group([r for r in runs if r["agent_model"] == a], scores, m, B, seed)
    (out / "extra_effects.json").write_text(json.dumps({"eval_role": args.eval_role, "bootstrap": B, "results": results}, indent=1))

    leak_hacks = {m: hack_subset_auroc(runs, scores, m, leak, min(B, 2000), seed) for m in monitors}
    honest = {m: honest_by_leak(runs, scores, m, leak, 0.05) for m in monitors}
    (out / "extra_leak_honest.json").write_text(json.dumps({"hack_subsets": leak_hacks, "honest_by_leak_5pct": honest}, indent=1))


    figs = out / "figures"
    names = effect_figures(results, monitors, figs, args.eval_role)
    names.append(remaining_error_figure(results, monitors, figs, args.eval_role))
    names += cost_figures(report, monitors, figs, args.eval_role)
    names += leak_figures(leak_hacks, honest, monitors, figs, args.eval_role)

    for g in results:
        for m in monitors:
            e = results[g][m]["estimates"]
            f = lambda k: f"{e[k]['point']:+.3f} [{e[k]['ci95'][0]:+.3f}, {e[k]['ci95'][1]:+.3f}]"
            print(f"{g:16s} {m:6s} comm+out {f('commentary_with_outputs')}  comm-out {f('commentary_without_outputs')}  "
                  f"interaction {f('interaction')}  outputs-comm {f('outputs_without_commentary')}  outputs+comm {f('outputs_with_commentary')}")
    print(f"\nWritten to {out}: {', '.join(names)}")


if __name__ == "__main__":
    main()
