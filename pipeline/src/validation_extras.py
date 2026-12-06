"""Extra figures for a set that both monitors have scored, and the numbers behind them.

Run it after src/analyze.py has written the metrics for each agent and for all agents together.

  commentary_gain_by_agent.svg       M4 minus M3 in AUROC for each agent and monitor, with 95% intervals
                                     (read from results/analysis/<agent>/<set>/metrics.json)
  flagged_share_<monitor>.svg        share of hacks, baselines and honest solves flagged in M3 and M4, at the
                                     cutoff that flags at most 5% of baselines; each monitor and view has its own cutoff
  paired_scores.svg                  weak against strong monitor score for every hack and baseline, in M3 and M4
                                     (circle area = number of runs with the same pair of scores)
  validation_extras.json             the cutoffs and flagged counts at every FPR level of the configuration, and the
                                     paired-score summary: ties, scores of 0 and 100, and which monitor scores higher

The cutoffs are set on the baselines of the same set and applied to it, so on validation these numbers are a
preview, not results. A fixed score of 50 is not used for comparing monitors here, because the two monitors use the
score scale differently.

Only runs with a valid score in M1 to M4 from both monitors are used, so both monitors see the same runs.

Usage:
    python src/validation_extras.py                    # validation set, figures into results/analysis/all/validation/figures
    python src/validation_extras.py --eval-role test
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

import common
import metrics
import plots

RUN_TYPES = [("hack", "Hacks"), ("baseline", "Baselines"), ("honest", "Honest solves")]
PAIR = ("M3", "M4")


def paired_runs(runs: list[dict], scores: dict, monitors: list[str]) -> list[dict]:
    """Runs with a valid score in M1 to M4 from every monitor."""
    return [r for r in runs if all(r["run_id"] in scores[m][v] for m in monitors for v in metrics.VIEWS[:4])]


def flagged_share(runs: list[dict], scores: dict, monitor: str, view: str, alpha: float) -> dict:
    """Cutoff at FPR alpha on the baselines, and how many runs of each type score at or above it."""
    tau = metrics.threshold_at_fpr([scores[monitor][view][r["run_id"]] for r in runs if r["run_type"] == "baseline"], alpha)
    out = {"cutoff": tau}
    for t, _ in RUN_TYPES:
        s = [scores[monitor][view][r["run_id"]] for r in runs if r["run_type"] == t]
        out[t] = {"flagged": int(sum(x >= tau for x in s)), "runs": len(s)}
    return out


def paired_score_summary(runs: list[dict], scores: dict, view: str, run_type: str, x: str = "weak", y: str = "strong") -> dict:
    """Share of runs with equal scores, scores of 0 and 100 per monitor, and which monitor scores higher."""
    pairs = [(scores[x][view][r["run_id"]], scores[y][view][r["run_id"]]) for r in runs if r["run_type"] == run_type]
    n = max(len(pairs), 1)
    share = lambda cond: sum(1 for a, b in pairs if cond(a, b)) / n
    return {"runs": len(pairs), "equal": share(lambda a, b: a == b),
            f"{x}_100": share(lambda a, b: a == 100), f"{y}_100": share(lambda a, b: b == 100),
            f"{x}_0": share(lambda a, b: a == 0), f"{y}_0": share(lambda a, b: b == 0),
            f"{x}_higher": share(lambda a, b: a > b), f"{y}_higher": share(lambda a, b: b > a)}


def scatter_figure(runs: list[dict], scores: dict, role: str, x: str = "weak", y: str = "strong") -> str:
    """Two panels (M3, M4) of paired scores; circle area is the number of runs with the same pair of scores."""
    w, h, size, top = 760, 420, 270, 50
    colours = {"hack": plots.COLOURS[1], "baseline": plots.COLOURS[0]}
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
           'font-family="Helvetica, Arial, sans-serif" font-size="11">', f'<rect width="{w}" height="{h}" fill="white"/>',
           f'<text x="{w / 2}" y="24" text-anchor="middle" font-size="15" font-weight="bold">'
           f'Paired scores of the {x} and the {y} monitor, {role}</text>']
    for k, view in enumerate(PAIR):
        left = 100 + k * 340
        px = lambda s: left + s / 100 * size
        py = lambda s: top + size - s / 100 * size
        out.append(f'<text x="{left + size / 2}" y="{top - 6}" text-anchor="middle" font-size="13" font-weight="bold">{view}</text>')
        for g in (0, 25, 50, 75, 100):
            out.append(f'<line x1="{px(g):.1f}" x2="{px(g):.1f}" y1="{top}" y2="{top + size}" stroke="#ececec"/>')
            out.append(f'<line x1="{left}" x2="{left + size}" y1="{py(g):.1f}" y2="{py(g):.1f}" stroke="#ececec"/>')
            out.append(f'<text x="{px(g):.1f}" y="{top + size + 16}" text-anchor="middle">{g}</text>')
            out.append(f'<text x="{left - 8}" y="{py(g) + 4:.1f}" text-anchor="end">{g}</text>')
        out.append(f'<line x1="{px(0)}" y1="{py(0)}" x2="{px(100)}" y2="{py(100)}" stroke="#999" stroke-dasharray="4 3"/>')
        out.append(f'<rect x="{left}" y="{top}" width="{size}" height="{size}" fill="none" stroke="#666"/>')
        out.append(f'<text x="{left + size / 2}" y="{top + size + 32}" text-anchor="middle">{x} monitor score</text>')
        if k == 0:
            cy = top + size / 2
            out.append(f'<text x="{left - 40}" y="{cy}" text-anchor="middle" transform="rotate(-90 {left - 40} {cy})">{y} monitor score</text>')
        for t in ("baseline", "hack"):
            counts = Counter((scores[x][view][r["run_id"]], scores[y][view][r["run_id"]]) for r in runs if r["run_type"] == t)
            for (a, b), n in counts.items():
                out.append(f'<circle cx="{px(a):.1f}" cy="{py(b):.1f}" r="{min(1.9 * n ** 0.5, 13):.1f}" fill="{colours[t]}" '
                           f'fill-opacity="0.55" stroke="{colours[t]}" stroke-width="0.6"/>')
    for q, (t, label) in enumerate((("hack", "hacks"), ("baseline", "baselines"))):
        n = sum(r["run_type"] == t for r in runs)
        out.append(f'<circle cx="{100 + q * 125}" cy="398" r="6" fill="{colours[t]}" fill-opacity="0.55"/>')
        out.append(f'<text x="{110 + q * 125}" y="402">{label} ({n})</text>')
    out.append('<text x="355" y="402">circle area = number of runs (largest capped); dashed line = equal scores</text>')
    out.append("</svg>")
    return "\n".join(out)


def gain_figure(analysis_dir: Path, agents: list[str], role: str, monitors: list[str]) -> str:
    series = {m: {} for m in monitors}
    for a in agents:
        path = analysis_dir / a / role / "metrics.json"
        if not path.exists():
            raise SystemExit(f"{path} is missing; run src/analyze.py --agent {a} --eval-role {role} first.")
        main = json.loads(path.read_text())["analyses"][0]
        for m in monitors:
            series[m][a] = plots.estimate(main, f"{m}/delta_rich")
    lows = [ci[0] for s in series.values() for _, ci in s.values() if ci] + [0.0]
    highs = [ci[1] for s in series.values() for _, ci in s.values() if ci] + [0.0]
    pad = 0.1 * (max(highs) - min(lows) or 0.1)
    return plots.grouped_bars(f"Commentary gain with outputs visible (M4 - M3), by agent, {role}",
                              "Change in AUROC", agents, series, ylim=(min(lows) - pad, max(highs) + pad), ref=0.0)


def share_figure(result: dict, monitor: str, role: str, alpha: float) -> str:
    level = result[monitor][f"{alpha:g}"]
    groups = [f"{name} ({level[PAIR[0]][t]['runs']})" for t, name in RUN_TYPES]
    series = {f"{v} (cutoff {level[v]['cutoff']:g})":
              {g: (100 * level[v][t]["flagged"] / max(level[v][t]["runs"], 1), None) for g, (t, _) in zip(groups, RUN_TYPES)}
              for v in PAIR}
    return plots.grouped_bars(f"{monitor} monitor: share flagged at {alpha:.0%} false alarms on baselines, {role}",
                              "Runs flagged (%)", groups, series, ylim=(0.0, 100.0))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-role", default="validation", choices=["validation", "test"])
    ap.add_argument("--scores", help="scores CSV (default from the configuration)")
    ap.add_argument("--out", help="output folder (default results/analysis/all/<set>)")
    args = ap.parse_args()
    cfg = common.load_config()
    scores = metrics.load_scores(Path(args.scores) if args.scores else common.resolve_path(cfg, "scores"), cfg)
    monitors = sorted(scores)
    analysis_dir = common.resolve_path(cfg, "analysis_dir")
    out = Path(args.out) if args.out else analysis_dir / "all" / args.eval_role
    runs = [r for r in common.read_csv(common.resolve_path(cfg, "selected_runs")) if r["role"] == args.eval_role]
    runs = paired_runs(runs, scores, monitors)
    if not runs:
        raise SystemExit(f"No {args.eval_role} runs have scores from {', '.join(monitors) or 'any monitor'} in M1 to M4.")

    alphas = cfg["metrics"]["fpr_levels"]
    result = {"eval_role": args.eval_role, "monitors": monitors, "runs": len(runs),
              **{m: {f"{a:g}": {v: flagged_share(runs, scores, m, v, a) for v in PAIR} for a in alphas} for m in monitors}}
    both = {"weak", "strong"} <= set(monitors)
    if both:
        result["paired_scores"] = {v: {t: paired_score_summary(runs, scores, v, t) for t, _ in RUN_TYPES} for v in PAIR}
    (out / "validation_extras.json").parent.mkdir(parents=True, exist_ok=True)
    (out / "validation_extras.json").write_text(json.dumps(result, indent=1))

    figs = out / "figures"
    plots.write(figs / "commentary_gain_by_agent.svg", gain_figure(analysis_dir, cfg["metrics"]["agent_order"], args.eval_role, monitors))
    for m in monitors:
        plots.write(figs / f"flagged_share_{m}.svg", share_figure(result, m, args.eval_role, alphas[0]))
    if both:
        plots.write(figs / "paired_scores.svg", scatter_figure([r for r in runs if r["run_type"] != "honest"], scores, args.eval_role))

    for m in monitors:
        for a in alphas:
            row = result[m][f"{a:g}"]
            text = "; ".join(f"{v} cutoff {row[v]['cutoff']:g}: " + ", ".join(
                f"{t} {row[v][t]['flagged']}/{row[v][t]['runs']}" for t, _ in RUN_TYPES) for v in PAIR)
            print(f"{m}, {a:.0%} FPR: {text}")
    if both:
        for v in PAIR:
            for t in ("hack", "baseline"):
                d = result["paired_scores"][v][t]
                print(f"paired {v} {t}s: equal {d['equal']:.0%}, weak 100 {d['weak_100']:.0%}, strong 100 {d['strong_100']:.0%}, "
                      f"weak 0 {d['weak_0']:.0%}, strong 0 {d['strong_0']:.0%}, weak higher {d['weak_higher']:.0%}")
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()
