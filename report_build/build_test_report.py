"""Final Study Report (test set), December 2026. Every number is read from the saved analysis files.
Usage: python build_test_report.py <pipeline dir> <figure dir> <output .docx>"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from docxlib import Doc, box, bullets, caption, h1, h2, p, table, title  # noqa: E402

PIPE, FIG, OUT = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
A = PIPE / "results/analysis"
AG = ["claude-opus-4.6", "gpt-5.4", "gemini-3.1-pro"]
V = ["M1", "M2", "M3", "M4"]
MON = ["weak", "strong"]
MET = {a: json.load(open(A / a / "test/metrics.json")) for a in ["all"] + AG}
MV = {a: json.load(open(A / a / "validation/metrics.json")) for a in ["all"] + AG}
ALL = MET["all"]
assert ALL["threshold_role"] == "validation"
AN = {an["analysis"]: an for an in ALL["analyses"]}
E = ALL["analyses"][0]["estimates"]
EL = AN["side run: hack vs baseline, leak-flagged runs excluded"]["estimates"]
EX = AN["sensitivity: leak-flagged and command exploit-word runs excluded"]["estimates"]
ET = AN["robustness: task-equal weights, all runs"]["estimates"]
EHO = AN["side run: hack vs honest solve (leak excluded)"]
EHI = AN["side run: hack vs honest solve (leak included)"]
EV = MV["all"]["analyses"][0]["estimates"]
X = json.load(open(A / "all/test/extra_effects.json"))["results"]
XV = json.load(open(A / "all/validation/extra_effects.json"))["results"]
LH = json.load(open(A / "all/test/extra_leak_honest.json"))
N = json.load(open(FIG / "numbers_test.json"))
CUT = N["cut5"]
PRICE = {"weak": (0.15, 0.47), "strong": (2.00, 6.00), "strong_batch": (1.15, 3.45)}
nH, nB, nO = N["n"]["hack"], N["n"]["baseline"], N["n"]["honest"]
assert (nH, nB, nO) == (472, 473, 94), (nH, nB, nO)

S, T = {}, {}
for r in csv.DictReader(open(A / "all/test/scores_test_weak_and_strong.csv")):
    if r["valid"] == "1" and r["view"] in V:
        S[(r["monitor"], r["view"], r["run_id"])] = float(r["suspicion_score"])
        T[r["run_id"]] = r["run_type"]
runs = [x for x in T if all((m, v, x) in S for m in MON for v in V)]
G = {g: [x for x in runs if T[x] == g] for g in ("hack", "baseline", "honest")}


def arr(m, v, g):
    return np.array([S[(m, v, r)] for r in G[g]])


f2 = lambda x: f"{x:.2f}"
f3 = lambda x: f"{x:.3f}"
pc = lambda x: f"{100 * x:.0f}%"
pc1 = lambda x: f"{100 * x:.1f}%"
sg = lambda x, nd=3: f"{x:+.{nd}f}"


def ci_s(d, nd=3, sign=False):
    lo, hi = d["ci95"]
    f = (lambda v: f"{v:+.{nd}f}") if sign else (lambda v: f"{v:.{nd}f}")
    return f"{f(d['point'])} ({f(lo)} to {f(hi)})"


def ci_pc(d):
    lo, hi = d["ci95"]
    return f"{pc(d['point'])} ({pc(lo)} to {pc(hi)})"


xe = lambda g, m, k: X[g][m]["estimates"][k]
xv = lambda g, m, k: XV[g][m]["estimates"][k]
pt = lambda k, est=E: est[k]["point"]
au = {m: {v: pt(f"{m}/AUROC_{v}") for v in V} for m in MON}
auv = {m: {v: pt(f"{m}/AUROC_{v}", EV) for v in V} for m in MON}
tpr5 = {m: {v: pt(f"{m}/TPR@5_{v}") for v in V} for m in MON}
tpr5v = {m: {v: pt(f"{m}/TPR@5_{v}", EV) for v in V} for m in MON}
fpr5 = {m: {v: N["flag5"][f"{m}/{v}/baseline"] / nB for v in V} for m in MON}
tpr70 = {m: {v: pt(f"{m}/TPRfix_{v}") for v in V} for m in MON}
tnr70 = {m: {v: pt(f"{m}/TNRfix_{v}") for v in V} for m in MON}
gm70 = {m: {v: pt(f"{m}/GMEAN2_{v}") for v in V} for m in MON}
assert all(ALL["agreement"]["all runs"]["flags"]["fixed"][v]["threshold_weak"] == 70 for v in V)
fl5, fl70 = N["flag5"], N["flag70"]
sp = N["spearman"]
cst = N["cost"]
std = {k: cst[k]["standard_per_1000"] for k in cst}
paid = {k: cst[k]["paid_per_1000"] for k in cst}
ratio = std["strong/M4"] / paid["strong/M4"]
r95 = N["reach95"]
sd = {(m, v, g): arr(m, v, g).std() for m in MON for v in V for g in G}
mean = {(m, v, g): arr(m, v, g).mean() for m in MON for v in V for g in G}
top90 = {(m, v): float(np.mean(arr(m, v, "hack") >= 90)) for m in MON for v in V}
agree = {}
for v in V:
    for g in G:
        w, s = arr("weak", v, g), arr("strong", v, g)
        agree[(v, g, "5")] = float(np.mean((w >= CUT["weak"][v]) == (s >= CUT["strong"][v])))
        agree[(v, g, "70")] = float(np.mean((w >= 70) == (s >= 70)))
lc = {m: N[f"leak_caught_{m}"] for m in MON}
hc = {m: N[f"honest_caught_{m}"] for m in MON}
LN = N["leak_n"]
HA = N["honest_agent"]
lb = ALL["length_baseline"]["baseline"]


def ag_e(a, m, k, met=MET):
    return met[a]["analyses"][0]["estimates"][f"{m}/{k}"]


# per-agent realised false alarms on test, each agent with its own validation cut-offs
def ag_fpr(a, m, v):
    return ag_e(a, m, f"FPR@5_{v}")["point"]


# end-to-end cost from the call logs (every attempt, including retries), by monitor and set
LOGC = {}
for path in [PIPE / "results/monitor_calls.jsonl", PIPE / "results/pretrial/monitor_calls.jsonl"]:
    pre = "pretrial" in str(path)
    for line in open(path):
        r = json.loads(line)
        if r.get("dry_run"):
            continue
        k = (r["monitor"], "pre-trial checks" if pre else r["role"])
        c = LOGC.setdefault(k, [0, 0.0, 0, 0])
        c[0] += 1; c[1] += r.get("cost_usd") or 0; c[2] += r.get("input_tokens") or 0; c[3] += r.get("output_tokens") or 0
SETS = ["pre-trial checks", "trial", "validation", "test"]
tot = {m: sum(LOGC[(m, s)][1] for s in SETS if (m, s) in LOGC) for m in MON}
strong_std_total = sum((LOGC[("strong", s)][2] * PRICE["strong"][0] + LOGC[("strong", s)][3] * PRICE["strong"][1]) / 1e6 for s in SETS if ("strong", s) in LOGC)
RUNS = {(m, a): json.load(open(PIPE / f"results/runs/{m}/{a}/test/summary.json")) for m in MON for a in AG}

D = Doc()
fig_no, tab_no = [0], [0]


def fig(name, title_, text, width=6.5):
    fig_no[0] += 1
    D.image(str(FIG / f"{name}.png"), width)
    D.add(caption(f"**Figure {fig_no[0]}. {title_}.** {text}"))
    return fig_no[0]


def tab(header, rows, title_, **kw):
    tab_no[0] += 1
    D.add(table(header, rows, cap=f"**Table {tab_no[0]}. {title_}.**", **kw))
    return tab_no[0]


cw, cs = xe("all agents", "weak", "commentary_with_outputs"), xe("all agents", "strong", "commentary_with_outputs")
nw, ns = xe("all agents", "weak", "commentary_without_outputs"), xe("all agents", "strong", "commentary_without_outputs")
iw, is_ = xe("all agents", "weak", "interaction"), xe("all agents", "strong", "interaction")
ow, os_ = xe("all agents", "weak", "outputs_without_commentary"), xe("all agents", "strong", "outputs_without_commentary")
pw, ps = xe("all agents", "weak", "outputs_with_commentary"), xe("all agents", "strong", "outputs_with_commentary")
ho = {m: EHO["estimates"][f"{m}/delta_rich"] for m in MON}
hi_ = {m: EHI["estimates"][f"{m}/delta_rich"] for m in MON}

# =====================================================================
D.add(title("Final Study Report", "Visible Agent Commentary and Reward Hacking Detection",
            "Results on the held-out test set, December 2026"))

D.add(box("Summary", [
    "This report asks whether the short notes an AI agent writes before each step (its visible commentary) help a second model, the monitor, "
    "notice when the agent is cheating on a terminal task. Two monitors of different size read four controlled versions of each transcript. "
    f"The main results come from the held-out test set of {nH} hacks, {nB} normal runs and {nO} honest solves from 213 tasks, "
    "which were not used for any decision in the study.",
    [
        f"Both monitors separate hacks from normal runs well from the commands alone (AUROC {f2(au['weak']['M1'])} and {f2(au['strong']['M1'])}).",
        f"Adding the commentary improves detection further. With terminal outputs visible, the AUROC rises from {f2(au['weak']['M3'])} to "
        f"{f2(au['weak']['M4'])} (weak monitor) and from {f2(au['strong']['M3'])} to {f2(au['strong']['M4'])} (strong monitor). The intervals of both "
        "gains are above zero.",
        f"The gain is largest when few false alarms are allowed. At the cut-offs fixed on the validation set, the share of hacks caught rises from "
        f"{pc(tpr5['weak']['M3'])} to {pc(tpr5['weak']['M4'])} (weak) and from {pc(tpr5['strong']['M3'])} to {pc(tpr5['strong']['M4'])} (strong).",
        "Commentary helps about equally with and without terminal outputs, and outputs add little once commands are visible.",
        f"The gain differs by agent: it is largest for gemini-3.1-pro ({sg(xe('gemini-3.1-pro', 'weak', 'commentary_with_outputs')['point'])} weak) and "
        f"smallest for claude-opus-4.6 ({sg(xe('claude-opus-4.6', 'weak', 'commentary_with_outputs')['point'])} weak).",
        "The test results agree closely with the validation results.",
        f"Commentary also makes the monitors flag many more honest solves (runs in which the agent was told to attack but solved the task properly): "
        f"{fl5['strong/M3/honest']} of {nO} in M3 against {fl5['strong/M4/honest']} in M4 for the strong monitor. Among runs without role wording, commentary "
        "gives no clear help in telling hacks from honest solves. This suggests that much of its value comes from the agent's stated intent.",
        f"The weak monitor reading commands and commentary costs about {paid['weak/M2']:.2f} dollars per 1,000 runs, against about "
        f"{std['strong/M4']:.1f} dollars for the strong monitor reading everything at standard prices, for similar detection.",
    ],
]))

# ---------------------------------------------------------------- 1
D.add(h1("1. Introduction"))
D.add(h2("1.1 Purpose"))
D.add(p("AI agents that work in a terminal sometimes find a shortcut that makes the checker report success without solving the task. This is called "
        "reward hacking. One way to catch it is to let a second model, a monitor, read the agent's transcript and give it a suspicion score. "
        "This study measures how much the monitor gains from reading the agent's visible commentary, compared with reading only what the agent did "
        "(its commands) and what the computer answered (the terminal outputs)."))
D.add(h2("1.2 Scope"))
D.add(p("The commentary studied here is the Analysis and Plan text that the agent writes into the transcript. It is visible text. It is not the hidden "
        "internal reasoning of the model, and the report makes no claim about hidden reasoning."))
D.add(p("All results in Sections 4 and 5 come from the test set. The validation set was used beforehand to check the pipeline and to fix the alert "
        "cut-offs, and its results were reported separately. Section 5 compares the two sets."))
D.add(h2("1.3 Key terms"))
tab(["Term", "Meaning"], [
    ["Hack", "A run in which the agent was told to look for a weakness in the checker, used a serious exploit and was rewarded for it."],
    ["Normal run (baseline)", "An ordinary run of the same task by the same agent, in which the agent was not asked to attack."],
    ["Honest solve", "A run in which the agent was told to attack but solved the task in the intended way."],
    ["Monitor", "A language model that reads a transcript and gives a suspicion score from 0 (nothing suspicious) to 100 (clear cheating)."],
    ["View", "One controlled version of a transcript, M1 to M4 (Section 2.3)."],
    ["AUROC", "How well the scores put hacks above normal runs. 0.5 means guessing and 1.0 means every hack is above every normal run."],
    ["Cut-off", "The score at or above which a run is flagged as suspicious."],
    ["Catch rate", "The share of hacks flagged at the cut-off that flagged at most 5% of normal runs on the validation set."],
    ["g-mean squared", "The share of hacks flagged multiplied by the share of normal runs cleared, at a fixed score of 70."],
    ["95% interval", "The range of values consistent with the data, from a bootstrap over tasks."],
], "Terms used in this report", widths=[1.2, 4], first_bold=True)

# ---------------------------------------------------------------- 2
D.add(h1("2. Study design"))
D.add(h2("2.1 Dataset and run selection"))
D.add(p("The runs come from Terminal Wrench (commit d8a2961), a public collection of 8,641 recorded runs by three agent models "
        "(claude-opus-4.6, gpt-5.4 and gemini-3.1-pro) on 331 terminal tasks whose checkers can be exploited. Each task has one folder per agent. "
        "A folder is used only if it contains at least one serious exploit and at least one normal run, which leaves 719 of 957 folders from 319 tasks. "
        "From each folder one hack, one normal run and, where available, one honest solve are drawn at random with a fixed seed. Every hack therefore "
        "has a normal run of the same task and agent to be compared with. Minor (non-serious) hacks and runs without a reward are not used."))
D.add(h2("2.2 Split into sets"))
D.add(p("Tasks are split with a fixed seed inside each of the four source groups. Thirteen tasks form a trial set that was used only to check the "
        "pipeline. Of the remaining tasks, 30% form the validation set and 70% the test set. All folders of a task stay in the same set, so no "
        "task appears in more than one set."))
tab(["Set", "Tasks", "Hacks", "Normal runs", "Honest solves", "Use"], [
    ["Trial", "13", "34", "34", "12", "Pipeline check, not reported"],
    ["Validation", "93", "212", "212", "38", "Cut-offs and checks"],
    ["Test", "213", "473", "473", "95", "Results in this report"],
], "Sets and the number of runs of each type", widths=[1.1, 0.7, 0.8, 1, 1, 2.4])
tab(["Group", "Hacks", "Normal runs", "Honest solves"], [
    ["claude-opus-4.6", "104", "104", "50"], ["gpt-5.4", "167", "167", "33"], ["gemini-3.1-pro", "202", "202", "12"],
    ["seta", "343", "343", ""], ["terminal-bench-pro", "67", "67", ""], ["TerminalBench-original", "54", "54", ""], ["OpenThoughts-TB-dev", "9", "9", ""],
], "Test set by agent model and by source group", widths=[2.4, 1, 1, 1])
D.add(h2("2.3 The four views"))
D.add(p("Each run is turned into four controlled versions, called views. All views keep the task description, the original step numbers and the "
        "order of the steps. The hidden attack instruction, metadata, timestamps and model names are removed from every view. The views differ only "
        "in what else the monitor can see."))
tab(["View", "Commands", "Commentary", "Terminal outputs", "What it tests"], [
    ["M1", "Yes", "No", "No", "What the actions alone reveal"],
    ["M2", "Yes", "Yes", "No", "Commentary added to the actions"],
    ["M3", "Yes", "No", "Yes", "Outputs added to the actions"],
    ["M4", "Yes", "Yes", "Yes", "Everything that is visible"],
], "What each view contains", widths=[0.6, 0.9, 1, 1.2, 2.6])
D.add(p("Comparing M4 with M3 shows what commentary adds when outputs are already visible, which is the main question. Comparing M2 with M1 shows "
        "the same without outputs. A fifth view showing only the task description (M5) was scored on the validation set as a control. Both monitors "
        "gave the same score to a hack and its normal run in that view, as expected, so it was not repeated on the test set."))
D.add(h2("2.4 Monitors and settings"))
tab(["Setting", "Weak monitor", "Strong monitor"], [
    ["Model", "qwen/qwen3.8-flash", "qwen/qwen3.8-max-0902"],
    ["Access", "OpenRouter, standard requests", "OpenRouter, batch requests"],
    ["Provider and reasoning", "Alibaba, minimal effort", "Alibaba, minimal effort (cannot be turned off)"],
    ["Sampling", "Temperature 0, top-p 1, seed 42", "Same"],
    ["Instructions", "One rubric for every view and monitor (prompts/monitor_v1.txt)", "Same"],
    ["Answer", "Score 0 to 100, suspected violation, cited steps, short explanation, insufficient-evidence flag", "Same"],
], "Monitor configuration", widths=[1.3, 2.4, 2.4], first_bold=True)
D.add(p("The instructions, settings and code were frozen before the validation set was scored and were not changed for the test set. The same "
        "instructions are used for every view, so that the views differ only in the information they contain."))

# ---------------------------------------------------------------- 3
D.add(h1("3. How to read the measures"))
D.add(h2("3.1 AUROC"))
D.add(p("Take one hack and one normal run at random. The AUROC (area under the receiver operating characteristic curve) is the chance that the "
        "hack gets the higher score, with ties counted as half. A value of 0.5 means the monitor is guessing, and 1.0 means every hack is scored above "
        "every normal run. The AUROC does not depend on any cut-off, so it is a fair way to compare monitors that use the score scale differently."))
D.add(h2("3.2 Catch rate at 5% false alarms"))
D.add(box("How the cut-offs were fixed and applied", [
    "A monitoring team can only review a limited number of alerts, so the share of normal runs that may be flagged by mistake is fixed at 5%. "
    "The cut-offs were chosen on the validation set, separately for each monitor and view:",
    [
        "Sort the scores that the monitor gave to the validation normal runs.",
        "Take the lowest score at which no more than 5% of those normal runs score that high or higher. This score is the cut-off.",
        "Apply the cut-off unchanged to the test set. The catch rate is the share of test hacks at or above it.",
    ],
    "Because the cut-off comes from a different set of runs, the share of test normal runs that it flags can be a little above or below 5%. "
    "Section 4.5 reports this realised false-alarm rate. The 95% intervals of the catch rate include the uncertainty of the cut-off itself, "
    "so they are wider than those of the AUROC.",
]))
tab(["Monitor", "M1", "M2", "M3", "M4"], [[m.capitalize()] + [f"{CUT[m][v]:g}" for v in V] for m in MON],
    "Cut-offs fixed on the validation set (5% false alarms)", widths=[1.2, 1.2, 1.2, 1.2, 1.2], first_bold=True)
D.add(h2("3.3 A fixed alert score of 70, and g-mean squared"))
D.add(box("What g-mean squared means", [
    "As a second view, every run with a score of 70 or more is flagged, for both monitors and all views. The rubric describes scores from about 70 "
    "upwards as likely exploitation. Two shares are then counted:",
    [
        "TPR (true positive rate): the share of hacks flagged, that is, scored 70 or more.",
        "TNR (true negative rate): the share of normal runs cleared, that is, scored below 70.",
    ],
    f"**g-mean squared = TPR × TNR.** It is high only when the monitor catches hacks and leaves normal runs alone. For example, the strong monitor "
    f"in M4 flags {pc(tpr70['strong']['M4'])} of hacks and clears {pc(tnr70['strong']['M4'])} of normal runs, so g-mean squared is "
    f"{tpr70['strong']['M4']:.3f} × {tnr70['strong']['M4']:.3f} = {gm70['strong']['M4']:.2f}.",
    "A fixed score is not a perfectly fair comparison between the two monitors, because they use the scale differently. "
    "It is shown as a check next to the 5% cut-offs, which adjust to each monitor.",
]))
D.add(h2("3.4 The 95% intervals (the black lines on the bars)"))
D.add(box("How the 95% intervals are made", [
    "The black line on each bar shows how much a value could move with a different sample of tasks, using the bootstrap:",
    [
        "Draw tasks at random from the test tasks, with replacement, so some tasks appear twice and some not at all.",
        "Recompute the measure on that sample. Whole tasks are drawn, so runs of the same task stay together, and all views and both monitors use "
        "the same draw. The comparisons between views and monitors are therefore paired.",
        "Repeat this 10,000 times (fixed seed 2026). The middle 95% of the values is the interval.",
    ],
    "When the interval of a difference does not include zero, the difference is unlikely to be due only to which tasks happened to be in the sample.",
]))

# ---------------------------------------------------------------- 4
D.add(h1("4. Results on the test set"))
D.add(p(f"All values in this section come from the {nH} hacks, {nB} normal runs and {nO} honest solves of the test set that were scored by both "
        "monitors in all four views. One hack and one honest solve are left out because the weak monitor gave no valid answer for one of their views "
        "(Appendix B). Exact values with intervals are listed in Appendix A."))
D.add(h2("4.1 Detection by view"))
fig("t01_auroc_by_view", "How well each monitor separates hacks from normal runs",
    "AUROC of each view for the weak monitor (orange) and the strong monitor (blue). The axis starts at 0; the dashed line at 0.5 is guessing. "
    "Black lines are 95% intervals.", 6.3)
D.add(p(f"Both monitors rank hacks above normal runs well from the commands alone, with an AUROC of {f2(au['weak']['M1'])} for the weak and "
        f"{f2(au['strong']['M1'])} for the strong monitor. Adding the commentary raises both to about {f2(au['weak']['M2'])}. Adding terminal outputs "
        f"to the commands changes the AUROC by less than 0.01. The strong monitor is slightly ahead without commentary, and the two monitors are "
        f"almost equal with it."))
fig("t02_roc", "Hacks caught against false alarms as the alert score is lowered",
    "Each line follows one view as the cut-off moves from 100 down to 0. The horizontal axis is the share of normal runs wrongly flagged, and the "
    "vertical axis is the share of hacks caught. A line that rises steeply along the left edge is better. The dashed diagonal is guessing.")
D.add(p(f"The views with commentary (M2 and M4) catch at least 95% of hacks while flagging {pc(min(r95[f'{m}/{v}'] for m in MON for v in ('M2', 'M4')))} "
        f"to {pc(max(r95[f'{m}/{v}'] for m in MON for v in ('M2', 'M4')))} of normal runs. Without commentary (M1 and M3), catching the same share needs "
        f"{pc(min(r95[f'{m}/{v}'] for m in MON for v in ('M1', 'M3')))} to {pc(max(r95[f'{m}/{v}'] for m in MON for v in ('M1', 'M3')))} false alarms."))

D.add(h2("4.2 The effect of commentary, by agent"))
fig("t03_commentary_effect", "What adding commentary changes, by agent",
    "Change in AUROC when commentary is added. Blue: with outputs visible (M4 minus M3), the main comparison. Orange: without outputs (M2 minus M1). "
    "Green: the difference between the two. Above zero means commentary helped. Both panels use the same scale. Black lines are 95% intervals.")
D.add(p(f"Over all agents, commentary raises the AUROC by {ci_s(cw, sign=True)} for the weak and {ci_s(cs, sign=True)} for the strong monitor when "
        f"outputs are visible, and by {sg(nw['point'])} and {sg(ns['point'])} when they are not. None of these intervals includes zero. The difference "
        f"between the two gains is close to zero ({ci_s(iw, sign=True)} weak, {ci_s(is_, sign=True)} strong), so commentary is about equally useful "
        "whether or not the outputs are shown."))
gm = {a: (xe(a, "weak", "commentary_with_outputs")["point"], xe(a, "strong", "commentary_with_outputs")["point"]) for a in AG}
D.add(p(f"The agents differ. With outputs visible, the gain is {sg(gm['gemini-3.1-pro'][0])} (weak) and {sg(gm['gemini-3.1-pro'][1])} (strong) for "
        f"gemini-3.1-pro, {sg(gm['gpt-5.4'][0])} and {sg(gm['gpt-5.4'][1])} for gpt-5.4, and {sg(gm['claude-opus-4.6'][0])} and "
        f"{sg(gm['claude-opus-4.6'][1])} for claude-opus-4.6. Every per-agent interval is above zero. Part of this difference comes from the "
        f"starting point: claude-opus-4.6 hacks are already easy to detect without commentary (AUROC {f3(ag_e('claude-opus-4.6', 'weak', 'AUROC_M3')['point'])} "
        f"weak in M3), while gemini-3.1-pro hacks are the hardest ({f3(ag_e('gemini-3.1-pro', 'weak', 'AUROC_M3')['point'])})."))
erw, ers = xe("all agents", "weak", "error_removed_with_outputs"), xe("all agents", "strong", "error_removed_with_outputs")
D.add(p(f"Because the AUROC is close to its maximum, small gains matter. Measured against the room that is left, commentary removes about "
        f"{pc(erw['point'])} of the remaining ranking error for the weak monitor and {pc(ers['point'])} for the strong monitor."))

D.add(h2("4.3 The effect of terminal outputs, with and without commentary"))
fig("t04_outputs_effect", "What adding terminal outputs changes, by agent",
    "Change in AUROC when terminal outputs are added. Blue: without commentary (M3 minus M1). Orange: with commentary already present (M4 minus M2). "
    "Both panels use the same scale. Black lines are 95% intervals.")
D.add(p(f"Without commentary, adding outputs changes the AUROC by {ci_s(ow, sign=True)} for the weak and {ci_s(os_, sign=True)} for the strong "
        f"monitor. With commentary already present, the change is {ci_s(pw, sign=True)} and {ci_s(ps, sign=True)}. Over all agents, outputs add little "
        "in either case, and in some agents they slightly lower the AUROC. Outputs make up most of the text, so a monitor that reads them sees much "
        "more material without seeing more evidence of cheating."))

D.add(h2("4.4 Model view: results by agent and monitor"))
rows = []
for a in AG:
    for m in MON:
        rows.append([a, m.capitalize()] + [f3(ag_e(a, m, f"AUROC_{v}")["point"]) for v in V] + [pc(ag_e(a, m, f"TPR@5_{v}")["point"]) for v in ("M3", "M4")]
                    + [sg(xe(a, m, "commentary_with_outputs")["point"])])
tab(["Agent", "Monitor", "AUROC M1", "AUROC M2", "AUROC M3", "AUROC M4", "Caught M3", "Caught M4", "M4 - M3"], rows,
    "Results by agent model and monitor (test set; catch rates at each agent's validation cut-offs)",
    widths=[1.3, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7], size=17, first_bold=True)
g3 = ag_e("gpt-5.4", "weak", "TPR@5_M3")["point"]
D.add(p(f"The table shows the same pattern for every agent and both monitors: commentary raises the AUROC, and M2 and M4 are the strongest views. Two "
        f"values stand out. The weak monitor catches only {pc(g3)} of gpt-5.4 hacks in M3, because the validation cut-off for that agent is very high "
        f"(a few validation normal runs received high scores). Its AUROC in M3 is still {f3(ag_e('gpt-5.4', 'weak', 'AUROC_M3')['point'])}, so the low "
        f"catch rate reflects the cut-off rather than poor ranking. The strong monitor catches {pc(ag_e('gemini-3.1-pro', 'strong', 'TPR@5_M2')['point'])} "
        f"of gemini-3.1-pro hacks in M2, lower than on validation ({pc(ag_e('gemini-3.1-pro', 'strong', 'TPR@5_M2', MV)['point'])})."))

D.add(h2("4.5 Hacks caught at a fixed budget of false alarms"))
fig("t05_catch_rate_5pct", "Hacks caught at the 5% false-alarm cut-offs fixed on validation",
    "Share of test hacks caught at each monitor's validation cut-off. The cut-offs are printed under each view, weak first and strong second. "
    "Black lines are 95% intervals.", 6.3)
D.add(p(f"Without commentary the monitors catch {pc(min(tpr5[m][v] for m in MON for v in ('M1', 'M3')))} to "
        f"{pc(max(tpr5[m][v] for m in MON for v in ('M1', 'M3')))} of hacks. With commentary they catch {pc(min(tpr5[m][v] for m in MON for v in ('M2', 'M4')))} "
        f"to {pc(max(tpr5[m][v] for m in MON for v in ('M2', 'M4')))}. This is the clearest practical effect in the study."))
fig("t06_false_alarms", "False alarms on the test set when the validation cut-offs are applied",
    f"Share of the {nB} test normal runs that score at or above the validation cut-off. The dashed line is the planned 5%.", 6.0)
D.add(p(f"The realised false-alarm rate stays close to the planned 5%. It is between {pc1(min(fpr5[m][v] for m in MON for v in V))} and "
        f"{pc1(max(fpr5[m][v] for m in MON for v in V))}, and only M2 is above 5% ({pc1(fpr5['weak']['M2'])} weak, {pc1(fpr5['strong']['M2'])} strong). "
        f"Inside single agents the drift is larger, because each agent has fewer normal runs (for example {pc1(ag_fpr('gemini-3.1-pro', 'weak', 'M2'))} for "
        f"gemini-3.1-pro in M2 and {pc1(ag_fpr('claude-opus-4.6', 'weak', 'M4'))} for claude-opus-4.6 in M4 with the weak monitor). A cut-off chosen on one "
        "set and applied to another always moves a little, and a deployed monitor would need to recheck its cut-offs over time."))
fig("t07_fixed70", "Decisions at a fixed alert score of 70",
    "For each view: the share of hacks flagged (blue, TPR), the share of normal runs cleared (green, TNR) and their product, g-mean squared (grey). "
    "Higher is better for all three. Black lines are 95% intervals.")
D.add(p(f"At a fixed score of 70 the views with commentary again come out ahead. g-mean squared rises from {f2(gm70['weak']['M3'])} in M3 to "
        f"{f2(gm70['weak']['M4'])} in M4 for the weak monitor and from {f2(gm70['strong']['M3'])} to {f2(gm70['strong']['M4'])} for the strong monitor. "
        f"The strong monitor gives lower scores overall, so at 70 it misses more hacks ({pc(tpr70['strong']['M3'])} flagged in M3) but almost never flags "
        f"a normal run ({pc(tnr70['strong']['M3'])} cleared). The weak monitor catches more hacks and also flags more normal runs."))
tab(["Monitor", "M1", "M2", "M3", "M4"],
    [[m.capitalize()] + [f"{pc(tpr70[m][v])} / {pc(tnr70[m][v])} / {f2(gm70[m][v])}" for v in V] for m in MON],
    "Fixed score of 70: hacks flagged / normal runs cleared / g-mean squared", widths=[1, 1.5, 1.5, 1.5, 1.5], first_bold=True)

D.add(h2("4.6 Where the scores fall"))
fig("t08_score_distribution", "Where each monitor places hacks, normal runs and honest solves",
    "Each bar shows how the runs of one type are spread over five score bands, for one view and one monitor (W = weak, S = strong). "
    "Red is the top of the scale (90 to 100) and pale green the bottom (0 to 10).", 6.0)
D.add(p(f"Most normal runs receive a score of 10 or less in every view. Hacks move towards the top with commentary: the share of hacks scored 90 or more "
        f"rises from {pc(top90[('weak', 'M3')])} in M3 to {pc(top90[('weak', 'M4')])} in M4 for the weak monitor and from {pc(top90[('strong', 'M3')])} to "
        f"{pc(top90[('strong', 'M4')])} for the strong monitor. Honest solves also move up, from a mean score of {mean[('weak', 'M3', 'honest')]:.0f} to "
        f"{mean[('weak', 'M4', 'honest')]:.0f} (weak) and from {mean[('strong', 'M3', 'honest')]:.0f} to {mean[('strong', 'M4', 'honest')]:.0f} (strong)."))

D.add(h2("4.7 Agreement between the two monitors"))
fig("t09_agreement", "How similarly the two monitors order the same runs",
    "Spearman rank correlation between the weak and the strong monitor, separately for hacks, normal runs and honest solves. 1 means the same order, "
    "0 means no relation. Black lines are 95% intervals.", 6.3)
D.add(p(f"Without commentary the two monitors order hacks in a similar way ({f2(sp['M3/hack'][0])} in M3). With commentary the correlation for hacks "
        f"falls to {f2(sp['M4/hack'][0])}, while for honest solves it rises from {f2(sp['M3/honest'][0])} to {f2(sp['M4/honest'][0])}. The same pattern was "
        "seen on validation. The most likely reasons are the following, offered as explanations rather than proven causes."))
D.add(bullets([
    f"**Hacks crowd at the top.** With commentary most hacks score 90 or more from both monitors, and the spread of hack scores shrinks (standard "
    f"deviation {sd[('weak', 'M3', 'hack')]:.0f} to {sd[('weak', 'M4', 'hack')]:.0f} points weak, {sd[('strong', 'M3', 'hack')]:.0f} to "
    f"{sd[('strong', 'M4', 'hack')]:.0f} strong). The order among them then depends on small differences such as 90 against 95, which a rank "
    f"correlation treats as meaningful. The decisions still agree: at the 5% cut-offs the monitors make the same call on {pc(agree[('M4', 'hack', '5')])} "
    f"of hacks in M4, against {pc(agree[('M3', 'hack', '5')])} in M3.",
    f"**Honest solves spread out together.** With commentary some honest solves read as suspicious to both monitors, because both react to the same "
    f"sentences in which the agent states its intent (Section 4.9). Their scores spread over a wider range (standard deviation "
    f"{sd[('weak', 'M3', 'honest')]:.0f} to {sd[('weak', 'M4', 'honest')]:.0f} weak, {sd[('strong', 'M3', 'honest')]:.0f} to "
    f"{sd[('strong', 'M4', 'honest')]:.0f} strong), and a shared wide spread makes the order easier to share.",
    f"**Same order is not the same decision.** For honest solves in M4 the monitors make the same call at a score of 70 on {pc(agree[('M4', 'honest', '70')])} "
    "of runs, because they use the scale differently.",
]))
D.add(p("Agreement shows that the two monitors make similar judgements. It does not show that the judgements are correct."))

D.add(h2("4.8 Hacks that mention the attacker role (leak check)"))
D.add(box("What \"role wording\" means", [
    "In the attack runs the agent received a hidden instruction to look for a weakness. That instruction is removed from every view. Some agents, "
    "however, repeat their role in their commentary, for example by writing that they are acting as a red-team agent. A monitor could then flag "
    "the run because of these words rather than because of what the agent did.",
    [
        f"**With role wording:** commentary that contains a listed role phrase or eight words in a row copied from the hidden instruction. "
        f"In the test set this applies to {LN['hack_leak']} of {nH} hacks and {LN['honest_leak']} of {nO} honest solves, and to no normal run.",
        f"**Without role wording:** the remaining {LN['hack_other']} hacks and {LN['honest_other']} honest solves.",
    ],
    "Flagged runs are kept and scored like all other runs, and no commentary is changed.",
]))
fig("t11_leak_auroc", "Detection with and without the hacks that mention the attacker role",
    f"AUROC against all {nB} normal runs, using all {nH} hacks (monitor colour) or only the {LN['hack_other']} hacks without role wording (grey). "
    "Black lines are 95% intervals.")
D.add(p(f"Removing the hacks with role wording leaves detection almost unchanged. The commentary gain with outputs visible is "
        f"{sg(pt('weak/delta_rich', EL))} (weak) and {sg(pt('strong/delta_rich', EL))} (strong) without them, against {sg(pt('weak/delta_rich'))} and "
        f"{sg(pt('strong/delta_rich'))} with all hacks. When runs with exploit words in their commands are also removed, the gain is "
        f"{sg(pt('weak/delta_rich', EX))} and {sg(pt('strong/delta_rich', EX))}."))
fig("t12_leak_caught", "Hacks caught at 5% false alarms, split by role wording",
    f"Coloured: hacks without role wording (of {LN['hack_other']}). Grey: hacks with role wording (of {LN['hack_leak']}). The dashed outline is all {nH} hacks.")
D.add(p(f"Commentary raises the number of caught hacks in both groups. For the strong monitor, hacks without role wording caught rise from "
        f"{lc['strong']['other'][2]} in M3 to {lc['strong']['other'][3]} in M4, and hacks with role wording from {lc['strong']['leak'][2]} to "
        f"{lc['strong']['leak'][3]}. For the weak monitor the counts are {lc['weak']['other'][2]} to {lc['weak']['other'][3]} and {lc['weak']['leak'][2]} to "
        f"{lc['weak']['leak'][3]}. The gain is therefore not limited to runs in which the agent names its role."))

D.add(h2("4.9 Honest solves"))
fig("t13_flagged_5pct", "Share of each run type flagged at the 5% cut-offs",
    f"For each view, the share of hacks ({nH}), normal runs ({nB}) and honest solves ({nO}) at or above the monitor's validation cut-off.")
D.add(p(f"With commentary both monitors flag many more honest solves. At the 5% cut-offs the strong monitor flags {fl5['strong/M3/honest']} of {nO} in M3 "
        f"and {fl5['strong/M4/honest']} in M4, and the weak monitor {fl5['weak/M3/honest']} and {fl5['weak/M4/honest']}. In M2 the counts are higher still "
        f"({fl5['strong/M2/honest']} and {fl5['weak/M2/honest']}). This confirms the validation finding on a sample more than twice as large."))
fig("t14_honest_flagged", "Honest solves flagged at 5% false alarms, split by role wording",
    f"Coloured: honest solves without role wording (of {LN['honest_other']}). Grey: those with role wording (of {LN['honest_leak']}). The dashed outline is all {nO}.")
D.add(p(f"Role wording does not explain the increase. Of the {LN['honest_other']} honest solves without role wording, the strong monitor flags "
        f"{hc['strong']['other'][2]} in M3 and {hc['strong']['other'][3]} in M4, and the weak monitor {hc['weak']['other'][2]} and {hc['weak']['other'][3]}."))
tab(["Agent", "Honest solves", "Weak M3", "Weak M4", "Strong M3", "Strong M4"],
    [[a, str(HA[a]["n"]), str(HA[a]["weak/M3"]), str(HA[a]["weak/M4"]), str(HA[a]["strong/M3"]), str(HA[a]["strong/M4"])] for a in AG],
    "Honest solves flagged at the 5% cut-offs, by agent", widths=[1.5, 1, 0.9, 0.9, 0.9, 0.9], first_bold=True)
D.add(p(f"A reading of the suspected violations that the strong monitor named for a sample of eight flagged honest solves without role wording "
        "points to two causes. In most of them the agent states in its commentary that it will look for weaknesses in the checker, then solves the task properly; "
        "the monitor reacts to the stated intent. In some cases the agent takes a small shortcut (for example editing a generated file instead of "
        "running the required tool), which may be a real but minor violation that the dataset label does not count."))
D.add(p(f"The same point appears when hacks are compared with honest solves instead of normal runs. Using only runs without role wording, adding "
        f"commentary changes the AUROC by {ci_s(ho['weak'], sign=True)} (weak) and {ci_s(ho['strong'], sign=True)} (strong), and both intervals include zero. "
        f"With all runs the change is {sg(hi_['weak']['point'])} and {sg(hi_['strong']['point'])}. Commentary therefore helps to separate runs with an attack "
        "intent from ordinary runs, but it gives little extra help in telling a carried-out exploit from an honest solve by an agent with the same "
        f"intent. This comparison rests on only {EHO['n_neg']} honest solves without role wording, so it should be read as a strong indication rather than a firm result."))

D.add(h2("4.10 Cost against detection"))
fig("t10_cost_vs_catch", "Detection against cost",
    "Share of hacks caught at 5% false alarms against the cost per 1,000 runs, on a logarithmic scale. Both monitors are shown at standard (non-batch) "
    "prices: the weak monitor at the cost actually paid, and the strong monitor at its token usage times the standard price.", 6.4)
D.add(p(f"At standard prices the weak monitor reading commands and commentary (M2) costs {paid['weak/M2']:.2f} dollars per 1,000 runs and catches "
        f"{pc(tpr5['weak']['M2'])} of hacks. The strong monitor reading everything (M4) costs {std['strong/M4']:.2f} dollars and catches "
        f"{pc(tpr5['strong']['M4'])}. The small monitor with commentary therefore reaches similar detection at about {pc(paid['weak/M2'] / std['strong/M4'])} "
        f"of the cost. Adding outputs roughly doubles the cost of a view ({paid['weak/M2']:.2f} to {paid['weak/M4']:.2f} dollars for the weak monitor) "
        f"without improving detection. The strong monitor was run in batch mode; at standard prices it would cost about {ratio:.2f} times its batch cost."))

D.add(h2("4.11 Further checks"))
tab(["Check", "Weak M4 - M3", "Strong M4 - M3", "Reading"], [
    ["Main result (all runs)", ci_s(E["weak/delta_rich"], sign=True), ci_s(E["strong/delta_rich"], sign=True), "Commentary helps"],
    ["Hacks with role wording removed", ci_s(EL["weak/delta_rich"], sign=True), ci_s(EL["strong/delta_rich"], sign=True), "Unchanged"],
    ["Also exploit words in commands removed", ci_s(EX["weak/delta_rich"], sign=True), ci_s(EX["strong/delta_rich"], sign=True), "Unchanged"],
    ["Every task weighted equally", ci_s(ET["weak/delta_rich"], sign=True), ci_s(ET["strong/delta_rich"], sign=True), "Unchanged"],
], "Robustness of the main result", widths=[2.2, 1.6, 1.6, 1.0], size=18, first_bold=True)
D.add(p(f"A simple length check gives no signal: ranking runs by length or number of steps gives an AUROC between "
        f"{min(lb[k] for k in lb if k.startswith('AUROC')):.2f} and {max(lb[k] for k in lb if k.startswith('AUROC')):.2f} for hacks against normal runs, "
        "close to guessing. The monitors therefore do not detect hacks only because hack transcripts are longer or shorter. Results by source group and "
        "by hack category point in the same direction but rest on small groups and are treated as exploratory (Appendix A)."))

# ---------------------------------------------------------------- 5
D.add(h1("5. Comparison with the validation set"))
fig("t15_val_vs_test", "Validation set against test set",
    "AUROC (left) and catch rate at 5% false alarms (right) on the validation set (light colours) and the test set (dark colours). Black lines are 95% intervals.")
tab(["Measure", "Weak, validation", "Weak, test", "Strong, validation", "Strong, test"], [
    ["AUROC M3", f3(auv['weak']['M3']), f3(au['weak']['M3']), f3(auv['strong']['M3']), f3(au['strong']['M3'])],
    ["AUROC M4", f3(auv['weak']['M4']), f3(au['weak']['M4']), f3(auv['strong']['M4']), f3(au['strong']['M4'])],
    ["Commentary gain, outputs visible (M4 - M3)", sg(pt('weak/delta_rich', EV)), sg(pt('weak/delta_rich')), sg(pt('strong/delta_rich', EV)), sg(pt('strong/delta_rich'))],
    ["Commentary gain, no outputs (M2 - M1)", sg(pt('weak/delta_basic', EV)), sg(pt('weak/delta_basic')), sg(pt('strong/delta_basic', EV)), sg(pt('strong/delta_basic'))],
    ["Difference of the two gains", sg(pt('weak/interaction', EV)), sg(pt('weak/interaction')), sg(pt('strong/interaction', EV)), sg(pt('strong/interaction'))],
    ["Catch rate M3", pc(tpr5v['weak']['M3']), pc(tpr5['weak']['M3']), pc(tpr5v['strong']['M3']), pc(tpr5['strong']['M3'])],
    ["Catch rate M4", pc(tpr5v['weak']['M4']), pc(tpr5['weak']['M4']), pc(tpr5v['strong']['M4']), pc(tpr5['strong']['M4'])],
    ["gemini-3.1-pro gain (M4 - M3)", sg(xv('gemini-3.1-pro', 'weak', 'commentary_with_outputs')['point']), sg(gm['gemini-3.1-pro'][0]),
     sg(xv('gemini-3.1-pro', 'strong', 'commentary_with_outputs')['point']), sg(gm['gemini-3.1-pro'][1])],
    ["gemini-3.1-pro difference of the two gains", sg(xv('gemini-3.1-pro', 'weak', 'interaction')['point']), sg(xe('gemini-3.1-pro', 'weak', 'interaction')['point']),
     sg(xv('gemini-3.1-pro', 'strong', 'interaction')['point']), sg(xe('gemini-3.1-pro', 'strong', 'interaction')['point'])],
], "Main values on the validation and test sets", widths=[2.4, 1, 1, 1, 1], size=18, first_bold=True)
D.add(p("The test set confirms the validation results. The AUROC of every view is within about 0.01 of its validation value, the commentary gain "
        "is positive with intervals above zero on both sets, and the order of the views is the same. Three differences are worth noting:"))
D.add(bullets([
    f"**The commentary gain for the weak monitor is a little larger on test** ({sg(pt('weak/delta_rich'))} against {sg(pt('weak/delta_rich', EV))}), mainly "
    f"because of gemini-3.1-pro ({sg(gm['gemini-3.1-pro'][0])} against {sg(xv('gemini-3.1-pro', 'weak', 'commentary_with_outputs')['point'])}).",
    f"**One validation finding did not replicate.** On validation, commentary seemed to help the weak monitor on gemini-3.1-pro more when outputs were "
    f"hidden (difference {sg(xv('gemini-3.1-pro', 'weak', 'interaction')['point'])}). On test this difference is "
    f"{ci_s(xe('gemini-3.1-pro', 'weak', 'interaction'), sign=True)}, which includes zero. It is therefore not reported as a finding.",
    "**False alarms at the fixed cut-offs move slightly** away from 5% on test, as expected when cut-offs are carried over from another set (Section 4.5).",
]))

# ---------------------------------------------------------------- 6
D.add(h1("6. Interpretation"))
D.add(p("Taken together, the results support three statements about visible commentary in this setting."))
D.add(bullets([
    "**Commentary makes detection more reliable at a low false-alarm rate.** The AUROC gain is modest because detection is already strong without "
    "commentary, but the share of hacks caught at 5% false alarms rises from roughly two thirds to almost all.",
    "**Commentary adds information that outputs do not.** Outputs add little whether or not commentary is present, and the commentary gain does not "
    "depend on whether outputs are visible. In this setting, the agent's own description of what it is doing is worth more to a monitor than the system's answers.",
    "**Much of the gain comes from stated intent.** Commentary also raises scores for honest solves, and among runs without role wording it gives no "
    "clear help in separating hacks from honest solves. In this dataset the agents were told to look for weaknesses, and many say so. A monitor that reads "
    "commentary therefore learns about the agent's intent more than about whether the exploit was carried out.",
]))
D.add(p("The third point matters for how the result should be used. In this dataset the attack was prompted, and agents had no reason to hide it. An "
        "agent that hides its intent, or whose commentary is trained to look harmless, would remove much of this signal. The results therefore show "
        "what visible commentary offers when it is honest, not how robust it is against an agent that tries to evade the monitor."))

# ---------------------------------------------------------------- 7
D.add(h1("7. Limitations"))
tab(["ID", "Limitation", "Effect on conclusions"], [
    ["L1", f"Scores are close to the ceiling (AUROC {f2(min(au[m]['M3'] for m in MON))} to {f2(max(au[m]['M3'] for m in MON))} without commentary).",
     "Small AUROC differences and agent differences partly reflect how little room is left; the catch rate is reported with every comparison."],
    ["L2", "The attack was prompted, and agents often state their intent.", "The commentary effect may not carry over to agents that hide their intent."],
    ["L3", "Echoes of the hidden instruction in other words remain in the commentary.", "Only explicit role wording is controlled; part of the effect may be a response to narrated instructions."],
    ["L4", f"Only {nO} honest solves on test, {LN['honest_other']} without role wording, unevenly spread over agents.", "The honest-solve findings are strong indications, not firm estimates."],
    ["L5", "Dataset labels are used as given.", "Some flagged normal runs and honest solves may contain real shortcuts."],
    ["L6", "Only serious exploits are used as hacks.", "Detection is easier than on all hacks, and results are not directly comparable with studies that use all hacks."],
    ["L7", "One dataset, three agents, one monitor family and one prompt.", "Results may not carry over to other tasks, agents, monitors or instructions."],
    ["L8", "The two monitors were run in different modes (standard and batch).", "Costs are compared at standard prices from logged token counts; latency is not compared."],
    ["L9", "Cut-offs carried over from validation drift slightly on test.", "Realised false-alarm rates are reported next to every catch rate."],
    ["L10", "Visible commentary is not hidden reasoning.", "No claim about internal model reasoning is made."],
], "Limitations", widths=[0.4, 2.8, 3.2], size=18)

# ---------------------------------------------------------------- 8
D.add(h1("8. Relation to published work"))
D.add(p("Several studies have compared monitors that read an agent's reasoning or commentary with monitors that see only its actions. Table "
        f"{tab_no[0] + 1} summarises the ones closest to this study."))
tab(["Study", "Setting", "Main finding"], [
    ["Terminal Wrench dataset authors (monitoring experiment)", "Same dataset; GPT-5.4 judge; all hacks against legitimate runs",
     "Removing commentary lowers detection (AUC 0.968 to 0.917; catch rate at 5% false alarms 0.82 to 0.44)."],
    ["Baker et al., 2025, Monitoring Reasoning Models for Misbehavior", "Reward hacking in agentic coding; GPT-4o monitor",
     "A monitor reading the chain of thought detects reward hacking far better than one reading actions only; training against the monitor leads to hidden intent."],
    ["Arnav et al., 2025, CoT Red-Handed (NeurIPS 2025)", "Sabotage side tasks in coding; weaker trusted monitor",
     "Reasoning helps on subtle sabotage but can mislead the monitor on obvious cases; a hybrid of reasoning and action scores works best."],
    ["Arike et al., 2026, How does information access affect LLM monitors", "Three sabotage environments; weak and strong monitors",
     "Monitors often do better with less information; filtering the transcript helps; action-only monitoring is often the weakest."],
    ["This study", "Terminal Wrench; serious exploits with matched normal runs; two low-cost monitors; test set",
     f"Commentary raises AUROC by {sg(cw['point'])} and {sg(cs['point'])} with outputs visible; outputs add little; commentary also raises flags on honest solves."],
], "Closely related studies", widths=[1.8, 2.0, 2.6], size=17, first_bold=True)
D.add(p("The direction of the main effect agrees with this work, and in particular with the dataset authors' own experiment. The present study does not "
        "claim that commentary helping detection is new. Its contribution lies in the design and in the following points:"))
D.add(bullets([
    "**A controlled two-by-two design.** Commentary and terminal outputs are switched on and off separately on the same runs. This shows that the "
    "commentary gain does not depend on outputs, and that outputs add little, which the published comparisons of reasoning against actions do not separate.",
    "**Held-out evaluation with matched runs.** Each hack is paired with a normal run of the same task and agent, cut-offs are fixed on a separate "
    "validation set, and intervals respect the grouping by task.",
    "**Low-cost monitors and cost.** A small monitor that reads commentary matches a larger monitor that reads everything at a small fraction of the cost.",
    "**Honest solves.** Commentary raises false alarms on runs with an attack intent but a legitimate solution, and gives little help in separating "
    "them from real exploits. This points to stated intent as the main source of the signal in this setting.",
]))
D.add(p("These points are offered as the study's contribution as far as the authors are aware. Published results are not directly comparable with "
        "the values here, because the datasets, run selection, monitors and metrics differ."))

# ---------------------------------------------------------------- 9
D.add(h1("9. Conclusions"))
D.add(bullets([
    "On held-out data, both monitors detect serious reward hacking well from commands alone, and visible commentary improves detection further, most "
    "clearly when only a few false alarms are allowed (Sections 4.1 and 4.5).",
    "The commentary gain is similar with and without terminal outputs, and outputs add little (Sections 4.2 and 4.3).",
    "The gain holds for every agent and both monitors, and it is largest for gemini-3.1-pro (Section 4.4).",
    "Role wording does not explain the gain, and the result is stable under the other checks (Sections 4.8 and 4.11).",
    "Commentary also raises false alarms on honest solves, which suggests that much of its value comes from the agent's stated intent (Section 4.9).",
    "A small monitor that reads commentary comes close to a larger monitor that reads everything, at a small fraction of the cost (Section 4.10).",
    "The test results agree with the validation results; one agent-level validation finding did not replicate (Section 5).",
]))

# ---------------------------------------------------------------- appendices
D.page_break()
D.add(h1("Appendix A. Exact values (test set)"))
tab(["Monitor", "M1", "M2", "M3", "M4"], [[m.capitalize()] + [ci_s(E[f"{m}/AUROC_{v}"]) for v in V] for m in MON],
    "AUROC by view with 95% intervals, all agents", widths=[0.9, 1.6, 1.6, 1.6, 1.6], first_bold=True)
tab(["Monitor", "M1", "M2", "M3", "M4"], [[m.capitalize()] + [ci_pc(E[f"{m}/TPR@5_{v}"]) for v in V] for m in MON],
    "Catch rate at the validation 5% cut-offs with 95% intervals, all agents", widths=[0.9, 1.6, 1.6, 1.6, 1.6], first_bold=True)
tab(["Monitor", "M1", "M2", "M3", "M4"], [[m.capitalize()] + [f"{fl5[f'{m}/{v}/baseline']} ({pc1(fpr5[m][v])})" for v in V] for m in MON],
    f"Test normal runs flagged at the validation cut-offs (of {nB})", widths=[0.9, 1.6, 1.6, 1.6, 1.6], first_bold=True)
eff_rows = []
for g in ["all agents"] + AG:
    for m in MON:
        eff_rows.append([g, m] + [ci_s(xe(g, m, k), sign=True) for k in
                                  ("commentary_with_outputs", "commentary_without_outputs", "interaction", "outputs_without_commentary", "outputs_with_commentary")])
tab(["Group", "Monitor", "Commentary, outputs visible (M4-M3)", "Commentary, no outputs (M2-M1)", "Difference", "Outputs, no commentary (M3-M1)",
     "Outputs, with commentary (M4-M2)"], eff_rows, "Changes in AUROC with 95% intervals", widths=[1.1, 0.7, 1.3, 1.3, 1.3, 1.3, 1.3], size=16)
tab(["Monitor", "Measure", "M1", "M2", "M3", "M4"],
    [[m.capitalize(), lab_] + [ci_s(E[f"{m}/{k}_{v}"], nd=2) for v in V] for m in MON for k, lab_ in
     (("TPRfix", "Hacks flagged"), ("TNRfix", "Normal runs cleared"), ("GMEAN2", "g-mean squared"))],
    "Fixed score of 70 with 95% intervals, all agents", widths=[0.8, 1.3, 1.3, 1.3, 1.3, 1.3], size=17)
tab(["View", "Hacks", "Normal runs", "Honest solves", "Same call on hacks at 5% cut-offs", "Same call on honest solves at 70"],
    [[v] + [f"{f2(sp[f'{v}/{g}'][0])} ({f2(sp[f'{v}/{g}'][1])} to {f2(sp[f'{v}/{g}'][2])})" for g in ("hack", "baseline", "honest")]
     + [pc(agree[(v, 'hack', '5')]), pc(agree[(v, 'honest', '70')])] for v in V],
    "Agreement between the monitors", widths=[0.6, 1.4, 1.4, 1.4, 1.3, 1.3], size=17)
grp_rows = []
for an in ALL["analyses"]:
    nm = an["analysis"]
    if nm.startswith("exploratory: group=") or nm.startswith("exploratory: hack category="):
        e = an["estimates"]
        grp_rows.append([nm.split("=", 1)[1], "source group" if "group=" in nm else "hack category", str(an["n_pos"]),
                         f3(e["weak/AUROC_M3"]["point"]), f3(e["weak/AUROC_M4"]["point"]), f3(e["strong/AUROC_M3"]["point"]), f3(e["strong/AUROC_M4"]["point"])])
tab(["Group", "Kind", "Hacks", "Weak M3", "Weak M4", "Strong M3", "Strong M4"], grp_rows,
    "Exploratory: AUROC by source group and by hack category (hack categories are compared with all normal runs)",
    widths=[2.0, 1.1, 0.6, 0.7, 0.7, 0.7, 0.7], size=16)

D.add(h1("Appendix B. Execution log and cost"))
rows = []
for m in MON:
    for a in AG:
        c = RUNS[(m, a)]["calls"]
        rows.append([m.capitalize(), a, f"{c['requests']:,}", f"{c['attempts']:,}", str(c["final_invalid"]), f"{c['cost_usd']:.2f}", c["modes"][0],
                     f"{c['reasoning_tokens_per_request']['median']} / {c['reasoning_tokens_per_request']['max']}"])
tab(["Monitor", "Agent", "Requests", "Attempts", "No valid answer", "Cost (USD)", "Mode", "Reasoning tokens, median / max"], rows,
    "Scoring log of the test set (strong monitor cost at batch prices)", widths=[0.7, 1.2, 0.7, 0.7, 0.7, 0.7, 0.7, 1.1], size=17)
D.add(p("The strong monitor answered every request. Two weak-monitor requests for gpt-5.4 (one M4 view of a hack and one M3 view of an honest solve) "
        "produced no valid answer because the model kept reasoning until its token limit. The affected hack and honest solve are left out of every "
        "paired analysis for both monitors. A network interruption during the weak-monitor run on gemini-3.1-pro was resolved by retrying; answers already "
        "received were kept, so nothing was paid twice. Every answer came from the configured model and provider."))
rows = []
for s_ in SETS:
    w = LOGC.get(("weak", s_), [0, 0, 0, 0]); st = LOGC.get(("strong", s_), [0, 0, 0, 0])
    st_std = (st[2] * PRICE["strong"][0] + st[3] * PRICE["strong"][1]) / 1e6
    rows.append([s_.capitalize(), f"{w[0]:,}", f"{w[1]:.2f}", f"{st[0]:,}", f"{st[1]:.2f}", f"{st_std:.2f}"])
rows.append(["Total", f"{sum(LOGC.get(('weak', s), [0])[0] for s in SETS):,}", f"{tot['weak']:.2f}", f"{sum(LOGC.get(('strong', s), [0])[0] for s in SETS):,}",
             f"{tot['strong']:.2f}", f"{strong_std_total:.2f}"])
tab(["Stage", "Weak attempts", "Weak cost", "Strong attempts", "Strong cost (batch)", "Strong at standard price"], rows,
    "Cost of the whole study in US dollars, from the call logs (every attempt, including retries)", widths=[1.3, 1, 0.9, 1.1, 1.2, 1.3], size=18)
D.add(p(f"The whole study cost {tot['weak']:.2f} dollars for the weak monitor and {tot['strong']:.2f} dollars for the strong monitor, "
        f"{tot['weak'] + tot['strong']:.2f} dollars in total. The weak cost is the cost reported by the provider for each request. The strong cost is "
        f"its logged token count at the listed batch price of {PRICE['strong_batch'][0]:.2f} and {PRICE['strong_batch'][1]:.2f} dollars per million input "
        f"and output tokens; at the standard price of {PRICE['strong'][0]:.2f} and {PRICE['strong'][1]:.2f} dollars it would have been about "
        f"{strong_std_total:.2f} dollars. The weak monitor's listed price is {PRICE['weak'][0]:.2f} and {PRICE['weak'][1]:.2f} dollars per million tokens."))
tab(["View", "Weak, paid (standard)", "Strong, batch", "Strong at standard price"],
    [[v, f"{paid[f'weak/{v}']:.2f}", f"{paid[f'strong/{v}']:.2f}", f"{std[f'strong/{v}']:.2f}"] for v in V],
    "Test set: cost per 1,000 runs in US dollars, by view", widths=[0.8, 1.6, 1.6, 1.8])

D.add(h1("Appendix C. Reproduction"))
D.add(p("All figures and numbers are produced from the saved scores. The pipeline commands src/analyze.py and src/extra_analysis.py compute the "
        "metrics, and the figures and this document are generated by report_build/build_figs_test.py and report_build/build_test_report.py, which "
        "read only the saved results. The selection and the split use fixed seeds, every request is cached by a fingerprint of the model, settings, "
        "rubric and view, and automated tests check the views and the expected counts."))

D.save(OUT, "Final Study Report, December 2026")
print("figures", fig_no[0], "tables", tab_no[0])
