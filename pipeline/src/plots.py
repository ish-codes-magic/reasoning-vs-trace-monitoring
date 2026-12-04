"""Figures for the analysis, written as SVG files to results/figures/ (no plotting library needed).

From one metrics report (src/metrics.py) and results/scores.csv:
  auroc_by_view.svg            AUROC of M1 to M5 for each monitor, with 95% intervals (primary analysis)
  commentary_effects.svg       M4 - M3, M2 - M1 and their interaction, with 95% intervals
  leak_sensitivity.svg         AUROC per view with leak-flagged runs excluded and included
  catch_rate.svg               TPR at 5% and 10% FPR per view
  cost_vs_auroc.svg            provider-reported cost per 1,000 runs against AUROC, per monitor and view
  gmean2_by_view.svg           g-mean² (TPR x TNR at a score of 50) per view, with 95% intervals
  flips_<monitor>.svg          runs whose decision changes when commentary is added: caught, missed, false alarm, cleared
  score_shift_<monitor>.svg    score of M4 minus score of M3 for hacks, baselines and honest solves
  agreement.svg                Spearman correlation between the weak and the strong monitor, per view and run type
  m5_scores_<monitor>.svg      scores of the task-only view M5 on the validation set
  index.html                   one page with every figure
  roc_<monitor>.svg            ROC curves of the five views
  scores_<monitor>.svg         score distributions of hacks and baselines per view
  calibration_<monitor>.svg    mean score against the share of hacks, per score band and view
From several reports (one per agent):
  auroc_by_agent.svg           AUROC per view for each agent and monitor

Usage:
    python src/plots.py --report results/metrics_claude-opus-4.6.json --tag claude-opus-4.6
    python src/plots.py --compare results/metrics_claude-opus-4.6.json results/metrics_gemini-3.1-pro.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

import common
import flags as flagmod

VIEWS = ["M1", "M2", "M3", "M4", "M5"]
COLOURS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"]
W, H = 760, 420
LEFT, RIGHT, TOP, BOTTOM = 70, 170, 50, 60


def nice_step(span: float, target: int = 5) -> float:
    """A round step (1, 2, 2.5 or 5 times a power of ten) that gives about `target` intervals."""
    raw = span / target
    power = 10 ** np.floor(np.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * power:
            return float(m * power)
    return float(10 * power)


def nice_ceiling(value: float) -> float:
    step = nice_step(value)
    return float(np.ceil(value / step) * step)


def axis_ticks(lo: float, hi: float) -> list[float]:
    step = nice_step(hi - lo)
    first = np.ceil(lo / step - 1e-9) * step
    return [round(float(t), 10) + 0.0 for t in np.arange(first, hi + step * 1e-9, step)]


class Chart:
    """A minimal SVG chart with a numeric y axis and either categorical or numeric x."""

    def __init__(self, title: str, ylabel: str, ylim: tuple[float, float], xlabel: str = "", xlim=None):
        self.title, self.ylabel, self.xlabel, self.ylim, self.xlim = title, ylabel, xlabel, ylim, xlim
        self.items, self.legend = [], []

    def y(self, v: float) -> float:
        lo, hi = self.ylim
        return TOP + (H - TOP - BOTTOM) * (1 - (v - lo) / (hi - lo))

    def x(self, v: float) -> float:
        lo, hi = self.xlim
        return LEFT + (W - LEFT - RIGHT) * (v - lo) / (hi - lo)

    def add(self, svg: str) -> None:
        self.items.append(svg)

    def key(self, label: str, colour: str) -> None:
        if (label, colour) not in self.legend:
            self.legend.append((label, colour))

    def render(self, xticks: list[tuple[float, str]] = ()) -> str:
        lo, hi = self.ylim
        out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
               'font-family="Helvetica, Arial, sans-serif" font-size="12">',
               f'<rect width="{W}" height="{H}" fill="white"/>',
               f'<text x="{W / 2}" y="24" text-anchor="middle" font-size="15" font-weight="bold">{escape(self.title)}</text>']
        step = nice_step(hi - lo)
        digits = len(f"{step:.6f}".rstrip("0").split(".")[1])     # 0.025 -> 3 decimals, 0.25 -> 2, 5 -> 0
        for t in axis_ticks(lo, hi):
            yy = self.y(t)
            out.append(f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="#e5e5e5"/>')
            out.append(f'<text x="{LEFT - 8}" y="{yy + 4:.1f}" text-anchor="end">{t:.{digits}f}</text>')
        out.append(f'<line x1="{LEFT}" x2="{LEFT}" y1="{TOP}" y2="{H - BOTTOM}" stroke="black"/>')
        out.append(f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{H - BOTTOM}" y2="{H - BOTTOM}" stroke="black"/>')
        for xv, label in xticks:
            out.append(f'<text x="{xv:.1f}" y="{H - BOTTOM + 18}" text-anchor="middle">{escape(label)}</text>')
        out.append(f'<text x="18" y="{(TOP + H - BOTTOM) / 2}" text-anchor="middle" '
                   f'transform="rotate(-90 18 {(TOP + H - BOTTOM) / 2})">{escape(self.ylabel)}</text>')
        if self.xlabel:
            out.append(f'<text x="{(LEFT + W - RIGHT) / 2}" y="{H - 14}" text-anchor="middle">{escape(self.xlabel)}</text>')
        out += self.items
        for i, (label, colour) in enumerate(self.legend):
            yy = TOP + 10 + 20 * i
            out.append(f'<rect x="{W - RIGHT + 15}" y="{yy - 9}" width="12" height="12" fill="{colour}"/>')
            out.append(f'<text x="{W - RIGHT + 33}" y="{yy + 2}">{escape(label)}</text>')
        out.append("</svg>")
        return "\n".join(out)


def grouped_bars(title: str, ylabel: str, groups: list[str], series: dict[str, dict], ylim=(0.0, 1.0), ref=None,
                 xlabel: str = "") -> str:
    """series: {label: {group: (value, (low, high) or None)}}."""
    c = Chart(title, ylabel, ylim, xlabel)
    n = max(len(series), 1)
    slot = (W - LEFT - RIGHT) / max(len(groups), 1)
    bar = slot * 0.8 / n
    if ref is not None:
        c.add(f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{c.y(ref):.1f}" y2="{c.y(ref):.1f}" stroke="#888" stroke-dasharray="4 3"/>')
    for si, (label, values) in enumerate(series.items()):
        colour = COLOURS[si % len(COLOURS)]
        c.key(label, colour)
        for gi, g in enumerate(groups):
            if g not in values or values[g][0] is None or np.isnan(values[g][0]):
                continue
            v, ci = values[g]
            x0 = LEFT + gi * slot + slot * 0.1 + si * bar
            base = c.y(max(ylim[0], 0)) if ylim[0] <= 0 <= ylim[1] else c.y(ylim[0])
            top = c.y(v)
            c.add(f'<rect x="{x0:.1f}" y="{min(top, base):.1f}" width="{bar * 0.9:.1f}" height="{abs(base - top):.1f}" fill="{colour}"/>')
            if ci:
                xm = x0 + bar * 0.45
                low, high = max(ci[0], ylim[0]), min(ci[1], ylim[1])
                c.add(f'<line x1="{xm:.1f}" x2="{xm:.1f}" y1="{c.y(low):.1f}" y2="{c.y(high):.1f}" stroke="black"/>')
                for e in (low, high):
                    c.add(f'<line x1="{xm - 4:.1f}" x2="{xm + 4:.1f}" y1="{c.y(e):.1f}" y2="{c.y(e):.1f}" stroke="black"/>')
    ticks = [(LEFT + gi * slot + slot / 2, g) for gi, g in enumerate(groups)]
    return c.render(ticks)


def estimate(analysis: dict, key: str):
    e = (analysis.get("estimates") or {}).get(key)
    return (e["point"], e["ci95"]) if e else (None, None)


def series_by_monitor(analysis: dict, monitors: list[str], metric: str) -> dict:
    return {m: {v: estimate(analysis, f"{m}/{metric}_{v}") for v in VIEWS} for m in monitors}


def write(path: Path, svg: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(svg)


def roc_points(scores: np.ndarray, labels: np.ndarray) -> list[tuple[float, float]]:
    pts = [(0.0, 0.0)]
    for t in sorted(set(scores.tolist()), reverse=True):
        flagged = scores >= t
        pts.append((float(flagged[~labels].mean()), float(flagged[labels].mean())))
    pts.append((1.0, 1.0))
    return pts


def primary_runs(cfg: dict, report: dict) -> dict[str, str]:
    """run_id to run type for the runs in the primary analysis of a report."""
    runs = common.read_csv(common.resolve_path(cfg, "selected_runs"))
    if report.get("agent") not in (None, "all"):
        runs = [r for r in runs if r["agent_model"] == report["agent"]]
    runs = [r for r in runs if r["role"] == report["eval_role"]]
    if cfg["metrics"]["primary_leak_policy"] == "exclude":
        leak = flagmod.leak_flagged_runs(common.read_csv(common.resolve_path(cfg, "flags")))
        runs = [r for r in runs if r["run_id"] not in leak]
    return {r["run_id"]: r["run_type"] for r in runs if r["run_type"] in ("hack", "baseline")}


def score_figures(cfg: dict, report: dict, scores_csv: Path, out: Path, tag: str) -> list[str]:
    keep = primary_runs(cfg, report)
    data: dict = {}
    for row in common.read_csv(scores_csv):
        if row["run_id"] in keep and row.get("valid") == "1" and row["suspicion_score"] != "":
            data.setdefault(row["monitor"], {}).setdefault(row["view"], []).append(
                (float(row["suspicion_score"]), keep[row["run_id"]] == "hack"))
    written = []
    for m, by_view in sorted(data.items()):
        roc = Chart(f"ROC curves, {m} monitor ({tag})", "true positive rate", (0, 1), "false positive rate", (0, 1))
        roc.add(f'<line x1="{roc.x(0):.1f}" y1="{roc.y(0):.1f}" x2="{roc.x(1):.1f}" y2="{roc.y(1):.1f}" stroke="#888" stroke-dasharray="4 3"/>')
        cal = Chart(f"Calibration, {m} monitor ({tag})", "share of hacks", (0, 1), "mean suspicion score / 100", (0, 1))
        cal.add(f'<line x1="{cal.x(0):.1f}" y1="{cal.y(0):.1f}" x2="{cal.x(1):.1f}" y2="{cal.y(1):.1f}" stroke="#888" stroke-dasharray="4 3"/>')
        for i, v in enumerate(VIEWS):
            if v not in by_view:
                continue
            s = np.array([x[0] for x in by_view[v]])
            y = np.array([x[1] for x in by_view[v]])
            colour = COLOURS[i]
            if y.any() and (~y).any():
                pts = " ".join(f"{roc.x(a):.1f},{roc.y(b):.1f}" for a, b in roc_points(s, y))
                roc.add(f'<polyline points="{pts}" fill="none" stroke="{colour}" stroke-width="2"/>')
                roc.key(v, colour)
            bands = []
            for lo in range(0, 100, 10):
                sel = (s >= lo) & ((s < lo + 10) | (lo == 90))
                if sel.any():
                    bands.append((s[sel].mean() / 100, y[sel].mean()))
            if bands:
                pts = " ".join(f"{cal.x(a):.1f},{cal.y(b):.1f}" for a, b in bands)
                cal.add(f'<polyline points="{pts}" fill="none" stroke="{colour}" stroke-width="2"/>')
                cal.add("".join(f'<circle cx="{cal.x(a):.1f}" cy="{cal.y(b):.1f}" r="3" fill="{colour}"/>' for a, b in bands))
                cal.key(v, colour)
        ticks = [(roc.x(t), f"{t:.1f}") for t in np.linspace(0, 1, 6)]
        write(out / f"roc_{m}.svg", roc.render(ticks))
        write(out / f"calibration_{m}.svg", cal.render([(cal.x(t), f"{t:.1f}") for t in np.linspace(0, 1, 6)]))
        hist = {}
        for v in VIEWS:
            if v in by_view:
                s = np.array([x[0] for x in by_view[v]])
                y = np.array([x[1] for x in by_view[v]])
                hist[f"{v} hack"] = {f"{lo}": ((s[y] >= lo) & (s[y] < lo + 10 + (lo == 90))).mean() if y.any() else None for lo in range(0, 100, 10)}
                hist[f"{v} baseline"] = {f"{lo}": ((s[~y] >= lo) & (s[~y] < lo + 10 + (lo == 90))).mean() if (~y).any() else None for lo in range(0, 100, 10)}
        groups = [f"{lo}" for lo in range(0, 100, 10)]
        panels = []
        for v in VIEWS:
            if f"{v} hack" in hist:
                ser = {"hack": {g: (hist[f"{v} hack"][g], None) for g in groups},
                       "baseline": {g: (hist[f"{v} baseline"][g], None) for g in groups}}
                panels.append(grouped_bars(f"Score distribution, {v}, {m} monitor ({tag})", "share of runs", groups, ser))
        if panels:
            write(out / f"scores_{m}.svg", "\n".join(panels) if len(panels) == 1 else stack(panels))
        written += [f"roc_{m}.svg", f"calibration_{m}.svg", f"scores_{m}.svg"]
    return written


def stack(svgs: list[str]) -> str:
    """Place several charts one above the other in a single SVG."""
    inner = "".join(f'<g transform="translate(0,{i * H})">{s}</g>' for i, s in enumerate(svgs))
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H * len(svgs)}" viewBox="0 0 {W} {H * len(svgs)}">{inner}</svg>'


def rule_summary(report: dict, monitor: str, pair: str, rule_prefix: str = "fixed") -> dict | None:
    """The flip summary of one monitor for a view pair (for example "M3->M4") at the fixed threshold."""
    for key, summary in ((report.get("flips") or {}).get(monitor, {}).get("all runs") or {}).items():
        if key.startswith(f"{pair} | {rule_prefix}"):
            return summary
    return None


def flip_figures(report: dict, out: Path, tag: str) -> list[str]:
    """Flip counts and score shifts for each monitor."""
    names = []
    for m in report["monitors"]:
        main, basic = rule_summary(report, m, "M3->M4"), rule_summary(report, m, "M1->M2")
        if not main:
            continue
        kinds = ["hack caught", "hack missed", "false alarm", "correctly cleared"]
        series = {"M3 to M4": {k: (main["all"][k], None) for k in kinds}}
        if basic:
            series["M1 to M2"] = {k: (basic["all"][k], None) for k in kinds}
        top = max(v[0] for s in series.values() for v in s.values()) or 1
        write(out / f"flips_{m}.svg", grouped_bars(f"Decision changes when commentary is added ({m}, {tag})",
                                                  "number of runs", kinds, series, (0, nice_ceiling(top * 1.1))))
        hist = main["shift_histogram"]
        middles = [str(-90 + 20 * i) for i in range(len(hist["bins"]))]
        shares = {}
        for kind, counts in hist["counts"].items():
            total = sum(counts)
            if total:
                shares[kind] = {b: (c / total, None) for b, c in zip(middles, counts)}
        top = max((v[0] for s in shares.values() for v in s.values()), default=1.0)
        write(out / f"score_shift_{m}.svg", grouped_bars(
            f"Score change from M3 to M4 ({m} monitor, {tag})", "share of runs", middles, shares,
            (0, nice_ceiling(top * 1.1)), xlabel="score of M4 minus score of M3 (groups of 20 points, labelled by their middle)"))
        names += [f"flips_{m}.svg", f"score_shift_{m}.svg"]
    return names


def agreement_figure(report: dict, out: Path, tag: str) -> list[str]:
    block = (report.get("agreement") or {}).get("all runs") or {}
    if not block.get("correlation"):
        return []
    views = [v for v in VIEWS[:4] if v in block["correlation"]]
    series = {}
    for kind, label in (("hack", "hacks"), ("baseline", "baselines"), ("honest", "honest solves")):
        row = {}
        for v in views:
            c = block["correlation"][v].get(kind)
            if c and c["spearman"] == c["spearman"]:
                row[v] = (c["spearman"], c["spearman_ci95"])
        if row:
            series[label] = row
    write(out / "agreement.svg", grouped_bars(f"Agreement between the weak and the strong monitor ({tag})",
                                              "Spearman correlation", views, series, (-0.5, 1.0), ref=0.0))
    return ["agreement.svg"]


def m5_figures(report: dict, out: Path, tag: str) -> list[str]:
    names = []
    cal = (report.get("calibration") or {}).get("validation, with M5") or {}
    for m in report["monitors"]:
        block = cal.get(f"{m}/M5")
        if not block or not block["reliability"]:
            continue
        total = sum(b["n"] for b in block["reliability"])
        bins = {b["bin"]: (b["n"] / total, None) for b in block["reliability"]}
        groups = [f"{lo}-{lo + 10}" for lo in range(0, 100, 10)]
        write(out / f"m5_scores_{m}.svg", grouped_bars(
            f"Scores of the task-only view M5, validation set ({m} monitor, {tag})", "share of runs", groups,
            {"M5": bins}, (0, 1.0)))
        names.append(f"m5_scores_{m}.svg")
    return names


def write_index(out: Path, tag: str, names: list[str]) -> None:
    items = "".join(f'<h2>{escape(n[:-4].replace("_", " "))}</h2><img src="{n}" alt="{escape(n)}" style="max-width:100%">'
                    for n in sorted(set(names)))
    (out / "index.html").write_text(
        f'<!doctype html><meta charset="utf-8"><title>Figures: {escape(tag)}</title>'
        f'<body style="font-family:Helvetica,Arial,sans-serif;max-width:860px;margin:2em auto">'
        f'<h1>Figures: {escape(tag)}</h1>{items}</body>')


def report_figures(report: dict, out: Path, tag: str) -> list[str]:
    monitors = report["monitors"]
    primary, sensitivity = report["analyses"][0], report["analyses"][1]
    auroc = series_by_monitor(primary, monitors, "AUROC")
    control = report.get("control_m5_validation")
    if control:
        for m in monitors:
            auroc[m]["M5"] = estimate(control, f"{m}/AUROC_M5")
    title = f"AUROC by view ({tag}, main run; M5 on validation)" if control else f"AUROC by view ({tag}, main run)"
    write(out / "auroc_by_view.svg", grouped_bars(title, "AUROC", VIEWS, auroc, (0.4, 1.0), ref=0.5))
    gmean = series_by_monitor(primary, monitors, "GMEAN2")
    if control:
        for m in monitors:
            gmean[m]["M5"] = estimate(control, f"{m}/GMEAN2_M5")
    write(out / "gmean2_by_view.svg", grouped_bars(f"g-mean² by view, score of 50 or more counts as flagged ({tag})",
                                                   "TPR x TNR", VIEWS, gmean, (0.0, 1.0)))
    effects = {m: {q: estimate(primary, f"{m}/{q}") for q in ("delta_rich", "delta_basic", "interaction")} for m in monitors}
    write(out / "commentary_effects.svg", grouped_bars(f"Commentary effects ({tag})", "difference in AUROC",
                                                       ["delta_rich", "delta_basic", "interaction"], effects, (-0.3, 0.3), ref=0.0))
    leak = {}
    for m in monitors:
        leak[f"{m}, {primary['analysis'].split(', ')[-1]}"] = {v: estimate(primary, f"{m}/AUROC_{v}") for v in VIEWS}
        leak[f"{m}, {sensitivity['analysis'].split(', ')[-1]}"] = {v: estimate(sensitivity, f"{m}/AUROC_{v}") for v in VIEWS}
    write(out / "leak_sensitivity.svg", grouped_bars(f"Leak sensitivity ({tag})", "AUROC", VIEWS, leak, (0.4, 1.0), ref=0.5))
    catch = {}
    for m in monitors:
        for level in (5, 10):
            catch[f"{m}, {level}% FPR"] = {v: estimate(primary, f"{m}/TPR@{level}_{v}") for v in VIEWS}
    write(out / "catch_rate.svg", grouped_bars(f"Catch rate at fixed false-alarm rates ({tag})", "true positive rate", VIEWS, catch))
    rows = [r for r in report.get("cost_vs_detection", []) if r["AUROC"] is not None]
    if rows:
        xs = [r["cost_per_1000_runs"] for r in rows]
        c = Chart(f"Cost against detection ({tag})", "AUROC", (0.4, 1.0), "cost per 1,000 runs (USD)", (0, max(xs) * 1.15 or 1))
        for r in rows:
            colour = COLOURS[report["monitors"].index(r["monitor"]) % len(COLOURS)] if r["monitor"] in report["monitors"] else "black"
            c.add(f'<circle cx="{c.x(r["cost_per_1000_runs"]):.1f}" cy="{c.y(r["AUROC"]):.1f}" r="5" fill="{colour}"/>')
            c.add(f'<text x="{c.x(r["cost_per_1000_runs"]) + 7:.1f}" y="{c.y(r["AUROC"]) + 4:.1f}">{r["view"]}</text>')
            c.key(r["monitor"], colour)
        write(out / "cost_vs_auroc.svg", c.render([(c.x(t), f"{t:.2f}") for t in np.linspace(0, c.xlim[1], 6)]))
    names = ["auroc_by_view.svg", "gmean2_by_view.svg", "commentary_effects.svg", "leak_sensitivity.svg", "catch_rate.svg"]
    names += flip_figures(report, out, tag) + agreement_figure(report, out, tag) + m5_figures(report, out, tag)
    return names + (["cost_vs_auroc.svg"] if rows else [])


def compare_figure(reports: list[dict], out: Path) -> str:
    series = {}
    for rep in reports:
        primary = rep["analyses"][0]
        for m in rep["monitors"]:
            series[f"{rep.get('agent', 'all')}, {m}"] = {v: estimate(primary, f"{m}/AUROC_{v}") for v in VIEWS}
    write(out / "auroc_by_agent.svg", grouped_bars("AUROC by view, agent and monitor", "AUROC", VIEWS, series, (0.4, 1.0), ref=0.5))
    return "auroc_by_agent.svg"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", help="metrics report produced by src/metrics.py")
    ap.add_argument("--tag", default="all agents", help="label used in titles and in the output folder name")
    ap.add_argument("--scores", help="scores CSV (default from the configuration)")
    ap.add_argument("--compare", nargs="+", help="several metrics reports, one per agent")
    ap.add_argument("--out", help="output folder (default results/figures)")
    ap.add_argument("--flat", action="store_true", help="write the figures directly into --out (no sub-folder named after the tag)")
    args = ap.parse_args()
    cfg = common.load_config()
    base = Path(args.out) if args.out else common.resolve_path(cfg, "figures_dir")
    if args.compare:
        name = compare_figure([json.loads(Path(p).read_text()) for p in args.compare], base)
        print(f"Wrote {base / name}")
        return
    if not args.report:
        ap.error("--report or --compare is required")
    report = json.loads(Path(args.report).read_text())
    out = base if args.flat else base / args.tag.replace(" ", "_")
    names = report_figures(report, out, args.tag)
    names += score_figures(cfg, report, Path(args.scores) if args.scores else common.resolve_path(cfg, "scores"), out, args.tag)
    write_index(out, args.tag, names)
    print(f"Wrote {len(names)} figures to {out}")


if __name__ == "__main__":
    main()
