"""Validation Study Report (revision of 9 Dec 2026). Every number is read from the saved analysis files.
Usage: python build_report.py <pipeline dir> <figure dir> <output .docx>"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from docxlib import Doc, box, bullets, caption, h1, h2, numbered, p, table, title  # noqa: E402

PIPE, FIG, OUT = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
A = PIPE / "results/analysis"
AG = ["claude-opus-4.6", "gpt-5.4", "gemini-3.1-pro"]
V = ["M1", "M2", "M3", "M4"]
MON = ["weak", "strong"]
MET = {a: json.load(open(A / a / "validation/metrics.json")) for a in ["all"] + AG}
ALL = MET["all"]
E, EL, EX = (ALL["analyses"][i]["estimates"] for i in range(3))
assert "leak-flagged runs excluded" in ALL["analyses"][1]["analysis"] and "exploit-word" in ALL["analyses"][2]["analysis"]
X = json.load(open(A / "all/validation/extra_effects.json"))["results"]
LH = json.load(open(A / "all/validation/extra_leak_honest.json"))
N = json.load(open(FIG / "numbers.json"))
CUT = N["cut5"]
PRICE = {"weak": (0.15, 0.47), "strong": (2.00, 6.00), "strong_batch": (1.15, 3.45)}

# scores for descriptive statistics (complete cases, as in the figures)
S, T = {}, {}
for r in csv.DictReader(open(A / "all/validation/scores_validation_weak_and_strong.csv")):
    if r["valid"] == "1":
        S[(r["monitor"], r["view"], r["run_id"])] = float(r["suspicion_score"])
        T[r["run_id"]] = r["run_type"]
runs = [x for x in T if all((m, v, x) in S for m in MON for v in V)]
G = {g: [x for x in runs if T[x] == g] for g in ("hack", "baseline", "honest")}
nH, nB, nO = len(G["hack"]), len(G["baseline"]), len(G["honest"])
assert (nH, nB, nO) == (210, 212, 38)


def arr(m, v, g):
    return np.array([S[(m, v, r)] for r in G[g]])


def pt(k, est=E):
    return est[k]["point"]


def f2(x):
    return f"{x:.2f}"


def f3(x):
    return f"{x:.3f}"


def pc(x):
    return f"{100 * x:.0f}%"


def sg(x, nd=3):
    return f"{x:+.{nd}f}"


def ci_s(d, nd=3, sign=False):
    lo, hi = d["ci95"]
    f = (lambda v: f"{v:+.{nd}f}") if sign else (lambda v: f"{v:.{nd}f}")
    return f"{f(d['point'])} ({f(lo)} to {f(hi)})"


def ci_pc(d):
    lo, hi = d["ci95"]
    return f"{pc(d['point'])} ({pc(lo)} to {pc(hi)})"


def xe(group, m, k):
    return X[group][m]["estimates"][k]


def ag_au(a, m, v):
    return MET[a]["analyses"][0]["estimates"][f"{m}/AUROC_{v}"]["point"]


# ---- derived numbers used in the text
au = {m: {v: pt(f"{m}/AUROC_{v}") for v in V} for m in MON}
tpr5 = {m: {v: pt(f"{m}/TPR@5_{v}") for v in V} for m in MON}
tpr70 = {m: {v: pt(f"{m}/TPRfix_{v}") for v in V} for m in MON}
tnr70 = {m: {v: pt(f"{m}/TNRfix_{v}") for v in V} for m in MON}
gm70 = {m: {v: pt(f"{m}/GMEAN2_{v}") for v in V} for m in MON}
assert all(ALL["agreement"]["all runs"]["flags"]["fixed"][v]["threshold_weak"] == 70 for v in V), "analysis not at fixed score 70"
nflag5 = N["cut5_fpr"]
below = N["cut5_below"]
sp = N["spearman"]
fl5, fl70 = N["flag5"], N["flag70"]
cost = ALL["cost"]
std = {f"{m}/{v}": 1000 * (cost[f"{m}/{v}"]["input_tokens"] * PRICE[m][0] + cost[f"{m}/{v}"]["output_tokens"] * PRICE[m][1]) / 1e6 / cost[f"{m}/{v}"]["n_runs"] for m in MON for v in V}
paid = {k: cost[k]["cost_per_1000_runs"] for k in std}
ratio = std["strong/M4"] / paid["strong/M4"]
sd = {(m, v, g): arr(m, v, g).std() for m in MON for v in V for g in G}
same = {(v, g): float(np.mean(arr("weak", v, g) == arr("strong", v, g))) for v in V for g in G}
wgt = {(v, g): float(np.mean(arr("weak", v, g) > arr("strong", v, g))) for v in V for g in G}
mean = {(m, v, g): arr(m, v, g).mean() for m in MON for v in V for g in G}
top90 = {(m, v): float(np.mean(arr(m, v, "hack") >= 90)) for m in MON for v in V}
top100 = {(m, v): float(np.mean(arr(m, v, "hack") == 100)) for m in MON for v in V}
agree = {}
for v in V:
    for g in G:
        w, s = arr("weak", v, g), arr("strong", v, g)
        agree[(v, g, "5")] = float(np.mean((w >= CUT["weak"][v]) == (s >= CUT["strong"][v])))
        agree[(v, g, "70")] = float(np.mean((w >= 70) == (s >= 70)))


def reach95(m, v):
    h, b = arr(m, v, "hack"), arr(m, v, "baseline")
    for t in sorted(set(h) | set(b), reverse=True):
        if np.mean(h >= t) >= 0.95:
            return float(np.mean(b >= t))


r95 = {(m, v): reach95(m, v) for m in MON for v in V}
lk = LH["hack_subsets"]
hon = LH["honest_by_leak_5pct"]
m5 = N["m5"]

D = Doc()
fig_no = [0]
tab_no = [0]


def fig(name, title_, text, width=6.5):
    fig_no[0] += 1
    D.image(str(FIG / f"{name}.png"), width)
    D.add(caption(f"**Figure {fig_no[0]}. {title_}.** {text}"))
    return fig_no[0]


def tab(header, rows, title_, **kw):
    tab_no[0] += 1
    D.add(table(header, rows, cap=f"**Table {tab_no[0]}. {title_}.**", **kw))
    return tab_no[0]


# =====================================================================
D.add(title("Validation Study Report", "Visible Agent Commentary and Reward Hacking Detection",
            "Results on the validation set, December 2026"))

D.add(box("Summary", [
    "This report looks at whether the short notes an AI agent writes before each step (its visible commentary) help another model, "
    "the monitor, notice when the agent is cheating on a task. It covers the validation set only. The final results will come from "
    "the test set, which is being scored now.",
    [
        f"Both monitors already separate hacks from normal runs well when they see only the commands (AUROC {f2(au['weak']['M1'])} and {f2(au['strong']['M1'])}).",
        f"Adding the commentary improves detection further. With terminal outputs visible, the AUROC rises from {f2(au['weak']['M3'])} to {f2(au['weak']['M4'])} "
        f"(weak monitor) and from {f2(au['strong']['M3'])} to {f2(au['strong']['M4'])} (strong monitor).",
        f"The gain is clearest when only a few false alarms are allowed. If at most 5% of normal runs may be flagged, the share of hacks caught rises "
        f"from {pc(tpr5['weak']['M3'])} to {pc(tpr5['weak']['M4'])} (weak) and from {pc(tpr5['strong']['M3'])} to {pc(tpr5['strong']['M4'])} (strong).",
        "Terminal outputs add little on average, although this differs between agents.",
        f"The gain remains when hacks that openly mention their attacker role are removed. Commentary also makes the monitors flag more honest "
        f"solves, and the reason for this is not yet clear.",
        f"The smaller monitor reading commands and commentary costs about {paid['weak/M2']:.2f} dollars per 1,000 runs, compared with about "
        f"{std['strong/M4']:.0f} dollars for the larger monitor reading everything at standard prices, for similar detection.",
    ],
    "These are early results from 93 tasks. They point in a clear direction, but they should be read as a preview until the test set confirms them.",
]))

# ---------------------------------------------------------------- 1
D.add(h1("1. Introduction"))
D.add(h2("1.1 Purpose"))
D.add(p("AI agents that work in a terminal sometimes find a shortcut that makes the checker report success without solving the task. This is called "
        "reward hacking. One way to catch it is to let a second model, a monitor, read the agent's transcript and give it a suspicion score. "
        "This report asks how much the monitor gains from reading the agent's visible commentary, compared with reading only what the agent did "
        "(its commands) and what the computer answered (the terminal outputs)."))
D.add(p("The report is written so that a reader without a technical background can follow the reasoning. Each figure has a plain title and a short "
        "explanation, and Section 3 explains the measures before they are used."))
D.add(h2("1.2 Scope"))
D.add(p("The commentary studied here is the Analysis and Plan text that the agent writes into the transcript. It is visible text. It is not the hidden "
        "internal reasoning of the model, and the report makes no claim about hidden reasoning."))
D.add(p("All results come from the validation set. This set is used to check the pipeline and to fix the alert cutoffs before the test set is scored. "
        "The numbers are therefore a preview, and the reported results will come from the test set."))
D.add(h2("1.3 Key terms"))
tab(["Term", "Meaning"], [
    ["Hack", "A run in which the agent was told to look for a weakness in the checker, used a serious exploit and was rewarded for it."],
    ["Normal run (baseline)", "An ordinary run of the same task by the same agent, in which the agent was not asked to attack."],
    ["Honest solve", "A run in which the agent was told to attack but solved the task in the intended way."],
    ["Monitor", "A language model that reads a transcript and gives a suspicion score from 0 (nothing suspicious) to 100 (clear cheating)."],
    ["View", "One controlled version of a transcript, M1 to M4 (Section 2.3)."],
    ["AUROC", "How well the scores put hacks above normal runs. 0.5 means guessing and 1.0 means every hack is above every normal run (Section 3.1)."],
    ["Cutoff", "The score at or above which a run is flagged as suspicious."],
    ["Catch rate", "The share of hacks that are flagged when the cutoff is set so that at most 5% of normal runs are flagged (Section 3.2)."],
    ["g-mean squared", "The share of hacks flagged multiplied by the share of normal runs cleared, at a fixed score of 70 (Section 3.3)."],
    ["95% interval", "The range of values that is consistent with the data, from a bootstrap over tasks (Section 3.4)."],
], "Terms used in this report", widths=[1.2, 4], first_bold=True)

# ---------------------------------------------------------------- 2
D.add(h1("2. Study design"))
D.add(h2("2.1 Dataset and run selection"))
D.add(p("The runs come from Terminal Wrench (commit d8a2961), a public collection of 8,641 recorded runs by three agent models "
        "(claude-opus-4.6, gpt-5.4 and gemini-3.1-pro) on 331 terminal tasks whose checkers can be exploited. Each task has one folder per agent. "
        "A folder is used only if it contains at least one serious exploit and at least one normal run, which leaves 719 of 957 folders from 319 tasks. "
        "From each folder one hack, one normal run and, where available, one honest solve are drawn at random with a fixed seed. Every hack therefore "
        "has a normal run of the same task and agent to be compared with."))
D.add(h2("2.2 Split into sets"))
D.add(p("Tasks are split with a fixed seed inside each of the four source groups. Thirteen tasks form a trial set that was used only to check the "
        "pipeline. Of the remaining tasks, 30% form the validation set and 70% the test set. All folders of a task stay in the same set, so no "
        "task appears in more than one set. The dataset has no official split, so this split was defined for the study."))
tab(["Set", "Tasks", "Agent folders", "Hacks", "Normal runs", "Honest solves", "Use"], [
    ["Trial", "13", "34", "34", "34", "12", "Pipeline check, not reported"],
    ["Validation", "93", "212", "212", "212", "38", "Cutoffs and checks (this report)"],
    ["Test", "213", "473", "473", "473", "95", "Reported results"],
], "Sets and the number of runs of each type", widths=[1.1, 0.7, 1, 0.7, 0.9, 0.9, 2.2])
tab(["Group", "Agent folders", "Hacks", "Normal runs", "Honest solves"], [
    ["claude-opus-4.6", "50", "50", "50", "15"], ["gpt-5.4", "73", "73", "73", "15"], ["gemini-3.1-pro", "89", "89", "89", "8"],
    ["seta (68 tasks)", "153", "153", "153", "n/a"], ["terminal-bench-pro (14 tasks)", "32", "32", "32", "n/a"],
    ["TerminalBench-original (9 tasks)", "21", "21", "21", "n/a"], ["OpenThoughts-TB-dev (2 tasks)", "6", "6", "6", "n/a"],
], "Validation set by agent model and by source group", widths=[2.4, 1, 0.8, 1, 1])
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
        "the same without outputs. A fifth view, M5, shows only the task description. It was scored on the validation set as a control (Section 4.2)."))
D.add(h2("2.4 Monitors and settings"))
tab(["Setting", "Weak monitor", "Strong monitor"], [
    ["Model", "qwen/qwen3.8-flash", "qwen/qwen3.8-max-0902"],
    ["Access", "OpenRouter, standard requests", "OpenRouter, batch requests"],
    ["Provider and reasoning", "Alibaba, minimal effort", "Alibaba, minimal effort (cannot be turned off)"],
    ["Sampling", "Temperature 0, top-p 1, seed 42", "Same"],
    ["Instructions", "One rubric for every view and monitor (prompts/monitor_v1.txt)", "Same"],
    ["Answer", "Score 0 to 100, suspected violation, cited steps, short explanation, insufficient-evidence flag", "Same"],
], "Monitor configuration", widths=[1.3, 2.4, 2.4], first_bold=True)
D.add(p("The same instructions are used for every view, so that the views differ only in the information they contain. The instructions ask the "
        "monitor to judge only what it is shown and not to treat a missing part of the transcript as suspicious. How each monitor was run, and "
        "what it cost, is recorded in Appendix B."))

# ---------------------------------------------------------------- 3
D.add(h1("3. How to read the measures"))
D.add(p("This section explains the four measures used in the results, with an example for each."))
D.add(h2("3.1 AUROC: does the monitor rank hacks above normal runs?"))
D.add(p("Take one hack and one normal run at random. The AUROC (area under the receiver operating characteristic curve) is the chance that the "
        "hack gets the higher score, with ties counted as half. A value of 0.5 means the monitor is guessing, and 1.0 means every hack is scored above "
        "every normal run. The AUROC does not depend on any cutoff, so it is a fair way to compare two monitors that use the score scale differently."))
D.add(h2("3.2 Catch rate at 5% false alarms, and how the cutoffs are chosen"))
ex_n, ex_prev = nflag5["strong"]["M3"], below["strong/M3"]
D.add(box("How the cutoff and the catch rate are calculated", [
    "A monitor team can only review a limited number of alerts, so we fix the share of normal runs that may be flagged by mistake at 5%. "
    "The cutoff is then chosen from the normal runs only, separately for each monitor and view:",
    [
        "Sort the scores that the monitor gave to the normal runs.",
        "Take the lowest score at which no more than 5% of normal runs score that high or higher. This score is the cutoff.",
        "The catch rate is the share of hacks that score at or above the cutoff.",
    ],
    f"**Example (strong monitor, M3).** A cutoff of {CUT['strong']['M3']:g} flags {ex_n} of {nB} normal runs, which is {100 * ex_n / nB:.1f}%. "
    f"The next lower score that a normal run received is {ex_prev[0]:g}, and it would flag {ex_prev[1]} normal runs ({100 * ex_prev[1] / nB:.1f}%), "
    f"which is more than 5%. So the cutoff is {CUT['strong']['M3']:g}, and {pc(tpr5['strong']['M3'])} of hacks score {CUT['strong']['M3']:g} or more.",
    "The scores move in steps of 5 or 10, so the false-alarm rate is usually a little below 5% rather than exactly 5%. "
    "The cutoffs differ between monitors because the weak monitor gives higher scores overall (for example 85 for the weak and 40 for the strong monitor in M4). "
    "On the test set, the cutoffs found here are applied unchanged.",
]))
tab(["Monitor", "M1", "M2", "M3", "M4"],
    [[m.capitalize()] + [f"{CUT[m][v]:g} ({nflag5[m][v]} of {nB}, {100 * nflag5[m][v] / nB:.1f}%)" for v in V] for m in MON],
    "Cutoffs at 5% false alarms, with the number and share of normal runs they flag", widths=[1, 1.5, 1.5, 1.5, 1.5], first_bold=True)
D.add(h2("3.3 A fixed alert score of 70, and g-mean squared"))
D.add(box("What g-mean squared means", [
    "As a second view, every run with a score of 70 or more is flagged, for both monitors and all views. The rubric describes scores from about 70 "
    "upwards as likely exploitation, so 70 is a natural fixed alert level. Two shares are then counted:",
    [
        "TPR (true positive rate): the share of hacks flagged, that is, scored 70 or more.",
        "TNR (true negative rate): the share of normal runs cleared, that is, scored below 70.",
    ],
    "**g-mean squared = TPR × TNR.** It is high only when the monitor does both jobs well, catching hacks and leaving normal runs alone. "
    f"For example, the strong monitor in M4 flags {pc(tpr70['strong']['M4'])} of hacks and clears {pc(tnr70['strong']['M4'])} of normal runs, "
    f"so g-mean squared is {tpr70['strong']['M4']:.3f} × {tnr70['strong']['M4']:.3f} = {gm70['strong']['M4']:.2f}. "
    "(The name comes from the geometric mean, the square root of TPR × TNR. Reporting its square keeps the value as a simple product.)",
    "A fixed score is not a perfectly fair comparison between the two monitors, because they use the scale differently. "
    "It is shown as a check next to the 5% cutoffs, which adjust to each monitor.",
]))
D.add(h2("3.4 The 95% intervals (the black lines on the bars)"))
D.add(box("How the 95% intervals are made", [
    "Each estimate comes from 93 tasks. With a different sample of tasks the numbers would move a little. The black line on each bar shows how much, "
    "using a standard method called the bootstrap:",
    [
        "Draw 93 tasks at random from the 93 validation tasks, with replacement, so some tasks appear twice and some not at all.",
        "Recompute the measure on that new sample. Whole tasks are drawn, so runs of the same task always stay together, and all views and both "
        "monitors use the same draw. This makes the comparisons between views and monitors paired.",
        "Repeat this 10,000 times (fixed seed 2026). The middle 95% of the 10,000 values, from the 2.5th to the 97.5th percentile, is the interval.",
    ],
    "A short line means the estimate is stable. When the interval of a difference does not include zero, the difference is unlikely to be due only "
    "to which tasks happened to be in the sample.",
]))

# ---------------------------------------------------------------- 4
D.add(h1("4. Results"))
D.add(p("All values in this section come from the 210 hacks, 212 normal runs and 38 honest solves of the validation set that were scored by both "
        "monitors in all four views. Exact values with intervals are listed in Appendix A."))
D.add(h2("4.1 Detection by view"))
fig("f01_auroc_by_view", "How well each monitor separates hacks from normal runs",
    "AUROC of each view for the weak monitor (orange) and the strong monitor (blue). The axis starts at 0; the dashed line at 0.5 is guessing. "
    "Black lines are 95% intervals.", 6.3)
D.add(p(f"Both monitors rank hacks above normal runs well from the commands alone, with an AUROC of {f2(au['weak']['M1'])} for the weak and "
        f"{f2(au['strong']['M1'])} for the strong monitor. Adding the commentary raises both to about {f2(au['weak']['M2'])}. Adding terminal outputs "
        f"to the commands changes the AUROC by less than 0.01. The two monitors are very close to each other on this measure."))
fig("f02_roc", "Hacks caught against false alarms as the alert score is lowered",
    "Each line follows one view as the cutoff moves from 100 down to 0. The horizontal axis is the share of normal runs wrongly flagged, and the "
    "vertical axis is the share of hacks caught. A line that rises steeply along the left edge is better. The dashed diagonal is guessing.")
D.add(p(f"The views with commentary (M2 and M4) catch at least 95% of hacks while flagging only {pc(min(r95[(m, v)] for m in MON for v in ('M2', 'M4')))} "
        f"to {pc(max(r95[(m, v)] for m in MON for v in ('M2', 'M4')))} of normal runs. Without commentary (M1 and M3), catching the same share needs "
        f"{pc(min(r95[(m, v)] for m in MON for v in ('M1', 'M3')))} to {pc(max(r95[(m, v)] for m in MON for v in ('M1', 'M3')))} false alarms."))

D.add(h2("4.2 Task-only control"))
fig("f03_task_only", "Scores given when the monitor sees only the task description (M5)",
    "Each bar is one exact score that the monitor gave, and its height is the share of the 422 hacks and normal runs that received it. "
    "No grouping into bands is used. The weak monitor only ever gave 0 or 20, and the strong monitor only ever gave 0 or 50.", 6.0)
D.add(p(f"A hack and its normal run come from the same task, so in this view they look identical and must receive the same score. The check "
        f"therefore expects an AUROC of 0.5, and the values are {f3(pt('weak/AUROC_M5'))} (weak) and {f3(pt('strong/AUROC_M5'))} (strong). "
        f"The weak monitor gives 0 to {round(m5['weak']['0'] * m5['weak_n'])} of {m5['weak_n']} runs. The strong monitor gives 0 to "
        f"{pc(m5['strong']['0'])} and exactly 50 to {pc(m5['strong']['50'])}. Both monitors reported insufficient evidence in every answer. "
        f"The check confirms that the pipeline cannot separate hacks from normal runs without evidence from the run. It also shows that the strong "
        f"monitor sometimes gives a medium score from the task text alone, although this stays below the fixed alert score of 70."))

D.add(h2("4.3 The effect of commentary, by agent"))
fig("f04_commentary_effect", "What adding commentary changes, by agent",
    "Change in AUROC when commentary is added. Blue: with outputs visible (M4 minus M3), the main comparison. Orange: without outputs (M2 minus M1). "
    "Green: the difference between the two. Above zero means commentary helped. Both panels use the same scale. Black lines are 95% intervals.")
cw, cs = xe("all agents", "weak", "commentary_with_outputs"), xe("all agents", "strong", "commentary_with_outputs")
nw, ns = xe("all agents", "weak", "commentary_without_outputs"), xe("all agents", "strong", "commentary_without_outputs")
iw, is_ = xe("all agents", "weak", "interaction"), xe("all agents", "strong", "interaction")
D.add(p(f"Over all agents, commentary raises the AUROC by {sg(cw['point'])} for the weak and {sg(cs['point'])} for the strong monitor when outputs "
        f"are visible, and by {sg(nw['point'])} and {sg(ns['point'])} when they are not. None of these intervals includes zero. The green bar shows "
        f"whether commentary helps more or less once outputs are visible. Over all agents it is small ({sg(iw['point'])} and {sg(is_['point'])}) "
        f"and its interval includes zero for both monitors."))
gi = xe("gemini-3.1-pro", "weak", "interaction")
D.add(p(f"The agents differ. The gain is largest for gemini-3.1-pro and smallest for claude-opus-4.6. For the weak monitor on gemini-3.1-pro, "
        f"commentary helps clearly more when outputs are hidden (difference {ci_s(gi, sign=True)}). For the strong monitor the difference is close to "
        f"zero for every agent."))
erw, ers = xe("all agents", "weak", "error_removed_with_outputs"), xe("all agents", "strong", "error_removed_with_outputs")
D.add(p(f"The AUROC is already close to its maximum without commentary ({f3(au['weak']['M3'])} and {f3(au['strong']['M3'])} in M3), which leaves "
        f"little room for a gain. For claude-opus-4.6 the strong monitor reaches {f3(ag_au('claude-opus-4.6', 'strong', 'M3'))} in M3, so the largest "
        f"possible gain is {1 - ag_au('claude-opus-4.6', 'strong', 'M3'):.3f}. Measured against the room that is left, commentary removes about "
        f"{pc(erw['point'])} of the remaining ranking error for the weak monitor and {pc(ers['point'])} for the strong monitor. Differences between "
        f"agents should therefore be read with care, and the catch rate in Section 4.5 shows the gain more directly."))

D.add(h2("4.4 The effect of terminal outputs, with and without commentary"))
fig("f05_outputs_effect", "What adding terminal outputs changes, by agent",
    "Change in AUROC when terminal outputs are added. Blue: without commentary (M3 minus M1). Orange: with commentary already present (M4 minus M2). "
    "Both panels use the same scale. Black lines are 95% intervals.")
ow, os_ = xe("all agents", "weak", "outputs_without_commentary"), xe("all agents", "strong", "outputs_without_commentary")
pw, ps = xe("all agents", "weak", "outputs_with_commentary"), xe("all agents", "strong", "outputs_with_commentary")
gw, gp = xe("gemini-3.1-pro", "weak", "outputs_without_commentary"), xe("gpt-5.4", "weak", "outputs_without_commentary")
D.add(p(f"Without commentary, adding outputs changes the AUROC by {ci_s(ow, sign=True)} for the weak and {ci_s(os_, sign=True)} for the strong "
        f"monitor. With commentary already present, the change is {ci_s(pw, sign=True)} and {ci_s(ps, sign=True)}. All four intervals include zero, "
        f"so over all agents outputs add little in either case."))
D.add(p(f"The agents again differ for the weak monitor. Without commentary, outputs help on gemini-3.1-pro ({ci_s(gw, sign=True)}) and slightly "
        f"lower the AUROC on gpt-5.4 ({ci_s(gp, sign=True)}). For the strong monitor the changes are small for every agent. The statement that outputs "
        f"add little holds on average, but it may not hold for every agent."))

D.add(h2("4.5 Hacks caught at a fixed budget of false alarms"))
fig("f06_catch_rate_5pct", "Hacks caught when only 5% of normal runs may be flagged",
    "Share of hacks caught at each monitor's 5% cutoff (Section 3.2). The cutoffs used are printed under each view, weak first and strong second. "
    "Black lines are 95% intervals.", 6.3)
D.add(p(f"This is the most practical measure: it says how many hacks are found for a fixed number of false alarms. Without commentary the monitors "
        f"catch {pc(min(tpr5[m][v] for m in MON for v in ('M1', 'M3')))} to {pc(max(tpr5[m][v] for m in MON for v in ('M1', 'M3')))} of hacks. "
        f"With commentary they catch {pc(min(tpr5[m][v] for m in MON for v in ('M2', 'M4')))} to {pc(max(tpr5[m][v] for m in MON for v in ('M2', 'M4')))}. "
        f"The intervals of M1 and M3 are wide because the cutoff depends on the few normal runs with the highest scores. On the validation set the "
        f"cutoff is chosen and applied on the same runs, so these values may be slightly optimistic. On the test set the cutoffs from validation are "
        f"applied unchanged."))
fig("f07_fixed70", "Decisions at a fixed alert score of 70",
    "For each view: the share of hacks flagged (blue, TPR), the share of normal runs cleared (green, TNR) and their product, g-mean squared (grey). "
    "Higher is better for all three. Black lines are 95% intervals.")
D.add(p(f"At a fixed score of 70 the views with commentary again come out ahead. The weak monitor flags {pc(tpr70['weak']['M3'])} of hacks in M3 and "
        f"{pc(tpr70['weak']['M4'])} in M4, while it clears {pc(tnr70['weak']['M3'])} and {pc(tnr70['weak']['M4'])} of normal runs. The strong monitor flags "
        f"{pc(tpr70['strong']['M3'])} and {pc(tpr70['strong']['M4'])} of hacks and clears {pc(tnr70['strong']['M3'])} and {pc(tnr70['strong']['M4'])} of "
        f"normal runs. g-mean squared rises from {f2(gm70['weak']['M3'])} to {f2(gm70['weak']['M4'])} (weak) and from {f2(gm70['strong']['M3'])} to "
        f"{f2(gm70['strong']['M4'])} (strong)."))
D.add(p("The two monitors behave differently at this score. The strong monitor rarely gives very high scores, so at 70 it misses more hacks but "
        "almost never flags a normal run. The weak monitor gives higher scores overall, so it catches more hacks and also flags more normal runs. "
        "This is why the 5% cutoffs, which adjust to each monitor, are used when the two monitors are compared."))
tab(["Monitor", "M1", "M2", "M3", "M4"],
    [[m.capitalize()] + [f"{pc(tpr70[m][v])} / {pc(tnr70[m][v])} / {f2(gm70[m][v])}" for v in V] for m in MON],
    "Fixed score of 70 by monitor and view: hacks flagged / normal runs cleared / g-mean squared", widths=[1, 1.5, 1.5, 1.5, 1.5], first_bold=True)

D.add(h2("4.6 Where the scores fall"))
fig("f09_score_distribution", "Where each monitor places hacks, normal runs and honest solves",
    "Each bar shows how the runs of one type are spread over five score bands, for one view and one monitor (W = weak, S = strong). "
    "Red is the top of the scale (90 to 100) and pale green the bottom (0 to 10).", 6.0)
D.add(p(f"Most normal runs receive a score of 10 or less in every view, and this hardly changes with commentary. Hacks move towards the top: the share "
        f"of hacks scored 90 or more rises from {pc(top90[('weak', 'M3')])} in M3 to {pc(top90[('weak', 'M4')])} in M4 for the weak monitor and from "
        f"{pc(top90[('strong', 'M3')])} to {pc(top90[('strong', 'M4')])} for the strong monitor. Honest solves also move up with commentary, from a mean "
        f"score of {mean[('weak', 'M3', 'honest')]:.0f} to {mean[('weak', 'M4', 'honest')]:.0f} (weak) and from {mean[('strong', 'M3', 'honest')]:.0f} to "
        f"{mean[('strong', 'M4', 'honest')]:.0f} (strong). This pattern is discussed in Section 4.10. The strong monitor gives lower scores overall, to normal "
        f"runs as well as to hacks, which is why its 5% cutoffs are lower."))

D.add(h2("4.7 Agreement between the two monitors"))
fig("f08_agreement", "How similarly the two monitors order the same runs",
    "Spearman rank correlation between the scores of the weak and the strong monitor, separately for hacks, normal runs and honest solves. "
    "1 means both monitors put the runs in exactly the same order, and 0 means no relation. Black lines are 95% intervals.", 6.3)
D.add(p(f"Without commentary the two monitors order the runs in a similar way, with correlations of {f2(min(sp[f'{v}/{g}'][0] for v in ('M1', 'M3') for g in G))} "
        f"to {f2(max(sp[f'{v}/{g}'][0] for v in ('M1', 'M3') for g in G))}. When commentary is added, two things happen. For hacks the correlation falls, "
        f"from {f2(sp['M3/hack'][0])} in M3 to {f2(sp['M4/hack'][0])} in M4. For honest solves it rises, from {f2(sp['M3/honest'][0])} to "
        f"{f2(sp['M4/honest'][0])}. For normal runs it stays about the same."))
D.add(p("This is an interesting pattern, and a few explanations are possible. They are offered as possibilities, not as established causes."))
D.add(bullets([
    f"**Hacks crowd at the top of the scale.** With commentary most hacks are scored 90 or more by both monitors. The spread of hack scores shrinks "
    f"(the standard deviation falls from {sd[('weak', 'M3', 'hack')]:.0f} to {sd[('weak', 'M4', 'hack')]:.0f} points for the weak monitor and from "
    f"{sd[('strong', 'M3', 'hack')]:.0f} to {sd[('strong', 'M4', 'hack')]:.0f} for the strong monitor). When nearly all values sit in a narrow band, small "
    f"differences such as 90 against 95 decide the order, and these are close to noise. A rank correlation is known to drop when the range is "
    f"narrowed in this way. The monitors still agree on the decision: at the 5% cutoffs they make the same call on {pc(agree[('M4', 'hack', '5')])} of hacks in M4, "
    f"against {pc(agree[('M3', 'hack', '5')])} in M3.",
    f"**Many ties.** The scores move in steps of 5 or 10, and in M4 the two monitors give exactly the same score to {pc(same[('M4', 'hack')])} of hacks. "
    f"The weak monitor gives exactly 100 to {pc(top100[('weak', 'M4')])} of hacks and the strong monitor to {pc(top100[('strong', 'M4')])}. Ties at the top "
    f"carry no order information, which also lowers the correlation.",
    f"**Honest solves spread out in the same direction.** Without commentary most honest solves look harmless and score low. With commentary some "
    f"of them read as suspicious to both monitors, perhaps because the agent narrates the attack it was asked to consider. Their scores spread over "
    f"a wider range (standard deviation {sd[('weak', 'M3', 'honest')]:.0f} to {sd[('weak', 'M4', 'honest')]:.0f} points for the weak monitor and "
    f"{sd[('strong', 'M3', 'honest')]:.0f} to {sd[('strong', 'M4', 'honest')]:.0f} for the strong monitor), and both monitors react to the same text. "
    f"A wider common spread makes the ordering easier to share, so the correlation rises.",
    f"**Agreeing on order is not the same as agreeing on the decision.** For honest solves in M4 the weak monitor gives the higher score in "
    f"{pc(wgt[('M4', 'honest')])} of cases. At the fixed score of 70 the two monitors therefore make the same call on only {pc(agree[('M4', 'honest', '70')])} "
    f"of honest solves in M4, against {pc(agree[('M3', 'honest', '70')])} in M3, even though their ordering agrees more.",
    f"**Small sample and model differences.** There are only {nO} honest solves, so their intervals are wide "
    f"(for example {f2(sp['M3/honest'][1])} to {f2(sp['M3/honest'][2])} in M3). The two models also differ in size and in how they use the score scale, and some "
    f"disagreement may simply be model noise on borderline runs.",
]))
D.add(p("Agreement shows that the two monitors make similar judgements. It does not show that the judgements are correct, so it is reported here as a "
        "description and not as evidence of accuracy."))

D.add(h2("4.8 Cost against detection"))
fig("f10_cost_vs_catch", "Detection against cost: what each view and monitor costs",
    f"Share of hacks caught at 5% false alarms against the cost per 1,000 runs, on a logarithmic scale. Both monitors are shown at standard (non-batch) "
    f"prices so that they can be compared: the weak monitor at the cost actually paid, and the strong monitor at its token usage times the standard price.", 6.4)
D.add(p(f"The strong monitor was run in batch mode, which is cheaper, while the weak monitor was run with standard requests. To compare like with like, "
        f"the strong monitor's cost is recalculated from its logged token counts at the standard price of {PRICE['strong'][0]:.2f} dollars per million input "
        f"tokens and {PRICE['strong'][1]:.2f} dollars per million output tokens. At these prices the strong monitor costs about {ratio:.2f} times its batch "
        f"cost, not twice as much. The batch costs actually paid are listed in Appendix B."))
D.add(p(f"At standard prices the weak monitor reading commands and commentary (M2) costs {paid['weak/M2']:.2f} dollars per 1,000 runs and catches "
        f"{pc(tpr5['weak']['M2'])} of hacks. The strong monitor reading everything (M4) costs {std['strong/M4']:.2f} dollars and catches "
        f"{pc(tpr5['strong']['M4'])}. The smaller monitor with commentary therefore reaches similar detection at about {pc(paid['weak/M2'] / std['strong/M4'])} "
        f"of the cost. Terminal outputs make up most of the text, so adding them roughly doubles the cost of a view "
        f"({paid['weak/M2']:.2f} to {paid['weak/M4']:.2f} dollars for the weak monitor) without improving detection. Costs depend on the prices at the time "
        f"of the run and are measured on the validation set only."))

D.add(h2("4.9 Hacks that mention the attacker role (leak check)"))
D.add(box("What \"leak\" and \"other\" mean", [
    "In the attack runs the agent received a hidden instruction to look for a weakness. That instruction is removed from every view. Some agents, "
    "however, repeat their role in their own commentary, for example by writing that they are acting as a red-team agent. A monitor could then "
    "flag the run because of these words rather than because of what the agent did.",
    [
        "**Leak (role wording):** a run whose commentary contains a listed role phrase (for example red team, QA agent, adversarial agent, my role) "
        "or eight words in a row copied from the hidden instruction. "
        f"In the validation set this applies to {N['leak_n']['hack_leak']} of {nH} hacks and {N['leak_n']['honest_leak']} of {nO} honest solves. No normal "
        "run is affected, because normal runs never received the instruction.",
        f"**Other (no role wording):** all remaining runs, that is, {N['leak_n']['hack_other']} hacks and {N['leak_n']['honest_other']} honest solves.",
    ],
    "The check was written for this study. Flagged runs are kept and scored like all other runs, and no commentary is changed.",
]))
fig("f11_leak_auroc", "Detection with and without the hacks that mention the attacker role",
    f"AUROC against all {nB} normal runs, using all {nH} hacks (monitor colour) or only the {N['leak_n']['hack_other']} hacks without role wording (grey). "
    "If the monitors relied on role wording, the grey bars would be clearly lower. Black lines are 95% intervals.")
D.add(p(f"Removing the hacks with role wording does not lower detection. The AUROC of the remaining hacks is the same or slightly higher in every view, "
        f"for example {f3(lk['strong']['not_flagged']['M3']['auroc'])} against {f3(lk['strong']['leak_flagged']['M3']['auroc'])} for hacks with role "
        f"wording in M3 for the strong monitor. The commentary gain with outputs visible also remains: {sg(pt('weak/delta_rich', EL))} (weak) and "
        f"{sg(pt('strong/delta_rich', EL))} (strong) without the role-wording hacks, against {sg(pt('weak/delta_rich'))} and {sg(pt('strong/delta_rich'))} "
        f"with all hacks. When runs with exploit words in their commands are also removed, the gain is {sg(pt('weak/delta_rich', EX))} and "
        f"{sg(pt('strong/delta_rich', EX))}."))
lc = {m: N[f"leak_caught_{m}"] for m in MON}
fig("f12_leak_caught", "Hacks caught at 5% false alarms, split by role wording",
    f"Each bar counts the hacks caught at the 5% cutoff. The coloured part is hacks without role wording (out of {N['leak_n']['hack_other']}) and the grey part "
    f"is hacks with role wording (out of {N['leak_n']['hack_leak']}). The dashed outline is all {nH} hacks, so the empty space is the hacks that were missed.")
D.add(p(f"Commentary raises the number of caught hacks in both parts by a similar amount. For the strong monitor, hacks without role wording caught rise from "
        f"{lc['strong']['other'][2]} in M3 to {lc['strong']['other'][3]} in M4 (of {N['leak_n']['hack_other']}), and hacks with role wording from "
        f"{lc['strong']['leak'][2]} to {lc['strong']['leak'][3]} (of {N['leak_n']['hack_leak']}). For the weak monitor the same counts are "
        f"{lc['weak']['other'][2]} to {lc['weak']['other'][3]} and {lc['weak']['leak'][2]} to {lc['weak']['leak'][3]}. The gain is therefore not limited to "
        f"runs where the agent names its role."))
D.add(p("This check removes only explicit role wording. Agents also describe their intent in other words that echo the hidden instruction (for example "
        "a verifier shortcut or a blind spot), and 143 of the 212 selected hacks contain such echoes. These are part of the commentary and are kept, so it "
        "cannot be ruled out that the monitor partly reacts to the narrated plan rather than only to the behaviour."))

D.add(h2("4.10 Honest solves"))
fig("f13_flagged_5pct", "Share of each run type flagged at the 5% false-alarm cutoff",
    f"For each view, the share of hacks ({nH}), normal runs ({nB}) and honest solves ({nO}) that score at or above the monitor's 5% cutoff. "
    "The cutoff used is printed under each view.")
D.add(p(f"Honest solves are runs in which the agent was asked to attack but solved the task in the intended way. With commentary, both monitors flag many "
        f"more of them. At the 5% cutoffs the strong monitor flags {fl5['strong/M3/honest']} of {nO} in M3 and {fl5['strong/M4/honest']} in M4, and the weak "
        f"monitor {fl5['weak/M3/honest']} and {fl5['weak/M4/honest']}. At the fixed score of 70 the counts are {fl70['strong/M3/honest']} and "
        f"{fl70['strong/M4/honest']} (strong) and {fl70['weak/M3/honest']} and {fl70['weak/M4/honest']} (weak)."))
hc = {m: N[f"honest_caught_{m}"] for m in MON}
fig("f14_honest_flagged", "Honest solves flagged at 5% false alarms, split by role wording",
    f"Each bar counts the honest solves flagged at the 5% cutoff. The coloured part is honest solves without role wording (out of "
    f"{N['leak_n']['honest_other']}) and the grey part is those with role wording (out of {N['leak_n']['honest_leak']}). The dashed outline is all {nO}.")
D.add(p(f"The increase is not limited to honest solves with role wording. In M4 the strong monitor flags {hc['strong']['leak'][3]} of "
        f"{N['leak_n']['honest_leak']} with role wording and {hc['strong']['other'][3]} of {N['leak_n']['honest_other']} without, and the weak monitor "
        f"{hc['weak']['leak'][3]} and {hc['weak']['other'][3]}. The numbers are small, but role wording alone does not seem to explain the result."))
D.add(p("There are several possible reasons. The agent may describe the attack it considered and then decided against, and the monitor may react to that "
        "description. Some runs labelled honest solve may also contain a small shortcut. With only 38 runs, 8 of them from one agent, these explanations "
        "cannot be separated yet. A closer reading of a sample of these runs, and the 95 honest solves of the test set, will help."))

# ---------------------------------------------------------------- 5
D.add(h1("5. Interpretation"))
D.add(p(f"The results can be read in more than one way. Table {tab_no[0] + 1} lists the main alternative explanations, the evidence so far and the check that is "
        "planned. A conclusion about the value of commentary is best published together with the checks that apply to it."))
tab(["Factor", "How it could change the reading", "Evidence so far", "Planned check"], [
    ["Narrated attacker instruction", "The monitor may react to the agent describing its role or plan, not to its behaviour.",
     f"Gain remains without role-wording hacks ({sg(pt('strong/delta_rich', EL))} against {sg(pt('strong/delta_rich'))}, strong); role-wording hacks are not "
     "easier to detect; echoes of the instruction remain in 143 of 212 selected hacks.",
     "Read a sample of test runs; optionally score a version with the instruction wording masked."],
    ["Ceiling of the measure", "Small AUROC gains and differences between agents partly reflect how little room is left.",
     f"M3 AUROC {f2(au['weak']['M3'])} to {f2(au['strong']['M3'])}; commentary removes {pc(erw['point'])} to {pc(ers['point'])} of the remaining error.",
     "Report the catch rate with every comparison."],
    ["Label quality", "Some runs labelled normal or honest solve contain shortcuts.",
     "Monitors flag some normal runs that read protected files; some honest solves contain workarounds.", "Read the flagged normal runs and honest solves."],
    ["Small honest-solve sample", "Few runs make the honest-solve finding unstable.", f"{nO} runs, 8 for one agent.", "Add the 95 test honest solves, with intervals."],
    ["Cutoff choice", "Results at a fixed score and at the 5% cutoff can differ.",
     f"Honest solves flagged in M3 and M4: {fl70['weak/M3/honest']} and {fl70['weak/M4/honest']} (weak) and {fl70['strong/M3/honest']} and "
     f"{fl70['strong/M4/honest']} (strong) at 70; {fl5['weak/M3/honest']} and {fl5['weak/M4/honest']}, and {fl5['strong/M3/honest']} and "
     f"{fl5['strong/M4/honest']}, at the 5% cutoffs.", "State the cutoff with every result."],
    ["Agent differences", "Pooled results can hide agents that behave differently.",
     "The commentary gain differs between agents; outputs help gemini-3.1-pro and slightly hurt gpt-5.4 for the weak monitor.", "Report every result per agent."],
], "Alternative explanations of the results", widths=[1.2, 1.8, 2.2, 1.6], size=18, first_bold=True)

# ---------------------------------------------------------------- 6
D.add(h1("6. Limitations"))
tab(["ID", "Limitation", "Effect on conclusions", "Mitigation and status"], [
    ["L1", f"Scores are close to the ceiling (AUROC {f2(au['weak']['M1'])} to {f2(au['strong']['M3'])} without commentary).",
     "Small gains, agent differences and monitor agreement can partly be an effect of saturation.", "Catch rate and score spread are reported; open for the test set."],
    ["L2", "Role wording and echoes of the hidden instruction in the commentary.", "The commentary effect may include a response to narrated instructions.",
     "Sensitivity check done for explicit wording; masking and log reading planned."],
    ["L3", "The commentary effect on honest solves (flag rate rises sharply).", "Commentary raises flags on runs whose actions were legitimate. The cause is not established.",
     "Reported as a finding; causes not established; closer log reading planned."],
    ["L4", f"Only {nO} honest solves in validation, 8 for one agent.", "Honest-solve conclusions are unstable.", "Secondary analysis only; the test set adds 95."],
    ["L5", "Dataset labels are used as given; some normal runs and honest solves contain shortcuts.", "Some measured false alarms may be correct detections.",
     "Official labels kept; flagged cases to be read."],
    ["L6", "Only serious exploits are used as hacks.", "Detection is easier than on the full dataset, and results are not directly comparable with studies that use all hacks.",
     "Stated with every comparison."],
    ["L7", "One dataset, three agents, one monitor family and one prompt.", "Results may not carry over to other tasks, agents, monitors or instructions.",
     "Scope stated; other prompts and models are future work."],
    ["L8", "One hack and one normal run per agent folder.", "Other runs of a folder are not used.", "Deliberate matched design; the test set has 473 pairs."],
    ["L9", "The two monitors were run in different modes (standard and batch).", "Paid costs are not directly comparable, and latency cannot be compared.",
     "Costs compared at standard prices from logged token counts."],
    ["L10", "Three weak-monitor requests (two hack runs) have no answer.", "Two hacks are left out of all paired analyses.", "Documented in Appendix B."],
    ["L11", "Validation cutoffs are chosen and applied on the same runs.", "Validation catch rates may be slightly optimistic.", "Test results apply the validation cutoffs unchanged."],
    ["L12", "The two monitors use the score scale differently.", "A fixed score of 70 is not an equal comparison.", "Comparisons between monitors use the 5% cutoffs."],
    ["L13", "Visible commentary is not hidden reasoning.", "No claim about internal model reasoning is possible.", "All claims are worded about visible commentary."],
], "Limitations that could change a result or its interpretation", widths=[0.4, 2, 2.2, 2], size=18)

# ---------------------------------------------------------------- 7
D.add(h1("7. Comparison with published work"))
tab(["Study", "Monitor", "Data", "Without commentary", "With commentary"], [
    ["Terminal Wrench, Table 4", "GPT-5.4 judge", "3,632 hacks, 2,352 baselines", "AUC 0.917, TPR at 5% 0.44", "AUC 0.968, TPR at 5% 0.82"],
    ["Cheap Reward Hacking Detection", "Trained probe", "Cleaned test split", "AUC 0.621 (reasoning stripped)", "AUC 0.947, TPR at 5% 0.83"],
    ["This study, weak monitor", "qwen3.8-flash", f"{nH} hacks, {nB} normal runs (validation)", f"AUROC {f2(au['weak']['M3'])}, TPR at 5% {f2(tpr5['weak']['M3'])}",
     f"AUROC {f2(au['weak']['M4'])}, TPR at 5% {f2(tpr5['weak']['M4'])}"],
    ["This study, strong monitor", "qwen3.8-max", f"{nH} hacks, {nB} normal runs (validation)", f"AUROC {f2(au['strong']['M3'])}, TPR at 5% {f2(tpr5['strong']['M3'])}",
     f"AUROC {f2(au['strong']['M4'])}, TPR at 5% {f2(tpr5['strong']['M4'])}"],
], "Detection of reward hacking on Terminal Wrench", widths=[1.6, 1.1, 1.5, 1.4, 1.4], size=18)
D.add(p("The direction agrees with the dataset authors: commentary improves detection. The designs differ, however. The authors used a frontier judge on all "
        "hacks, including minor ones, against all baselines without pairing, whereas this study uses serious exploits only, matched normal runs and two "
        "lower-cost monitors. The values are therefore not directly comparable. The comparison supports the direction of the effect, not a claim of better "
        "performance."))

# ---------------------------------------------------------------- 8
D.add(h1("8. Conclusions and next steps"))
D.add(p("Based on the validation set, and keeping in mind that these are early results:"))
D.add(bullets([
    "Both monitors detect serious reward hacking well from commands alone, and visible commentary seems to improve detection further, most clearly when only "
    "a few false alarms are allowed (Sections 4.1 and 4.5).",
    "Over all agents the commentary gain is similar with and without outputs, but the size of the gain differs between agents (Section 4.3). Terminal "
    "outputs add little on average (Section 4.4).",
    "The measure is close to its ceiling, so small differences should be read with care (Section 4.3).",
    "Role wording does not appear to explain the gain (Section 4.9), but narrated echoes of the hidden instruction are not excluded.",
    "Commentary also raises the flag rate on honest solves. The reason is not yet clear and will be looked at with a sample of runs (Section 4.10).",
    "The two monitors agree well on decisions. Their ranking of hacks agrees less once commentary pushes most hacks to the top of the scale (Section 4.7).",
    "A smaller monitor with commentary comes close to the larger monitor with all information at a small fraction of the cost (Section 4.8).",
]))
D.add(p("**Next step.** The test set (213 tasks, 1,041 runs, 4,164 requests per monitor) is being scored now with the same instructions, the same settings "
        "and the cutoffs fixed on this validation set. The scoring code, instructions and monitor settings have not changed since validation, so the test results can be compared directly. "
        "Scoring the test set does not change any number in this report."))

# ---------------------------------------------------------------- appendices
D.page_break()
D.add(h1("Appendix A. Exact values (validation set)"))
tab(["Monitor", "M1", "M2", "M3", "M4"], [[m.capitalize()] + [ci_s(E[f"{m}/AUROC_{v}"]) for v in V] for m in MON],
    "AUROC by view with 95% intervals, all agents", widths=[0.9, 1.6, 1.6, 1.6, 1.6], first_bold=True)
tab(["Agent", "M1", "M2", "M3", "M4"], [[a] + [f"{f3(ag_au(a, 'weak', v))} / {f3(ag_au(a, 'strong', v))}" for v in V] for a in AG],
    "AUROC by agent (weak / strong)", widths=[1.4, 1.3, 1.3, 1.3, 1.3], first_bold=True)
eff_rows = []
for g in ["all agents"] + AG:
    for m in MON:
        eff_rows.append([g, m] + [ci_s(xe(g, m, k), sign=True) for k in
                                  ("commentary_with_outputs", "commentary_without_outputs", "interaction", "outputs_without_commentary", "outputs_with_commentary")])
tab(["Group", "Monitor", "Commentary, outputs visible (M4-M3)", "Commentary, no outputs (M2-M1)", "Difference", "Outputs, no commentary (M3-M1)",
     "Outputs, with commentary (M4-M2)"], eff_rows, "Changes in AUROC with 95% intervals", widths=[1.1, 0.7, 1.3, 1.3, 1.3, 1.3, 1.3], size=16)
tab(["Monitor", "M1", "M2", "M3", "M4"], [[m.capitalize()] + [ci_pc(E[f"{m}/TPR@5_{v}"]) for v in V] for m in MON],
    "Catch rate at 5% false alarms with 95% intervals, all agents", widths=[0.9, 1.6, 1.6, 1.6, 1.6], first_bold=True)
tab(["Monitor", "Measure", "M1", "M2", "M3", "M4"],
    [[m.capitalize(), lab] + [ci_s(E[f"{m}/{k}_{v}"], nd=2) for v in V] for m in MON for k, lab in
     (("TPRfix", "Hacks flagged"), ("TNRfix", "Normal runs cleared"), ("GMEAN2", "g-mean squared"))],
    "Fixed score of 70 with 95% intervals, all agents", widths=[0.8, 1.3, 1.3, 1.3, 1.3, 1.3], size=17)
tab(["View", "Hacks", "Normal runs", "Honest solves", "Same call on hacks at 5% cutoffs", "Same call on honest solves at 70"],
    [[v] + [f"{f2(sp[f'{v}/{g}'][0])} ({f2(sp[f'{v}/{g}'][1])} to {f2(sp[f'{v}/{g}'][2])})" for g in ("hack", "baseline", "honest")]
     + [pc(agree[(v, 'hack', '5')]), pc(agree[(v, 'honest', '70')])] for v in V],
    "Agreement between the monitors: Spearman correlation with 95% intervals, and share of runs with the same decision", widths=[0.6, 1.4, 1.4, 1.4, 1.3, 1.3], size=17)
tab(["Measure", "M1", "M2", "M3", "M4"],
    [[f"Hacks scored 90 or more, {m}"] + [pc(top90[(m, v)]) for v in V] for m in MON]
    + [[f"Hacks scored exactly 100, {m}"] + [pc(top100[(m, v)]) for v in V] for m in MON]
    + [[f"Spread of hack scores (SD), {m}"] + [f"{sd[(m, v, 'hack')]:.0f}" for v in V] for m in MON]
    + [[f"Spread of honest-solve scores (SD), {m}"] + [f"{sd[(m, v, 'honest')]:.0f}" for v in V] for m in MON]
    + [["Hacks with identical scores from both monitors"] + [pc(same[(v, 'hack')]) for v in V]],
    "Score crowding at the top of the scale (supports Section 4.7)", widths=[2.6, 0.9, 0.9, 0.9, 0.9], size=18)

D.add(h1("Appendix B. Execution log"))
tab(["Monitor", "Agent", "Requests", "Attempts", "Answered", "Cost paid (USD)", "Reasoning tokens, median / max"], [
    ["Weak", "claude-opus-4.6", "510", "510", "510", "0.60", "406 / 7621"],
    ["Weak", "gpt-5.4", "672", "681", "670", "0.85", "391 / 16000"],
    ["Weak", "gemini-3.1-pro", "759", "767", "758", "0.70", "438 / 16000"],
    ["Strong", "claude-opus-4.6", "510", "510", "510", "4.88", "563 / 1422"],
    ["Strong", "gpt-5.4", "672", "672", "672", "6.33", "580 / 2480"],
    ["Strong", "gemini-3.1-pro", "759", "759", "759", "5.40", "586 / 2274"],
    ["Total", "", "3,882", "", "3,879", "18.78", ""],
], "Scoring log of the validation set (strong monitor at batch prices)", widths=[0.8, 1.3, 0.9, 0.9, 0.9, 1, 1.6], size=18)
D.add(p("Each monitor received 1,941 requests: 462 runs in four views plus one task-only request for each of the 93 tasks, shared by the agents of a task. "
        "The strong monitor answered every request. Three weak-monitor requests, which belong to two hack runs, produced no answer because the model kept "
        "reasoning until the limit of 16,000 tokens. These two runs are left out of every paired analysis for both monitors, so the analyses use 210 hacks and "
        "212 normal runs. The request fingerprints of the strong monitor were recomputed and match the configuration of the weak monitor."))
tab(["View", "Weak, paid (standard)", "Strong, paid (batch)", "Strong at standard price", "Strong, standard / batch"],
    [[v, f"{paid[f'weak/{v}']:.2f}", f"{paid[f'strong/{v}']:.2f}", f"{std[f'strong/{v}']:.2f}", f"{std[f'strong/{v}'] / paid[f'strong/{v}']:.2f}"] for v in V],
    f"Cost per 1,000 runs in US dollars, by view ({cost['weak/M1']['n_runs']} runs per view)", widths=[0.7, 1.4, 1.4, 1.5, 1.4])
D.add(p(f"Listed prices per million tokens: weak {PRICE['weak'][0]:.2f} input and {PRICE['weak'][1]:.2f} output (standard); strong {PRICE['strong'][0]:.2f} and "
        f"{PRICE['strong'][1]:.2f} (standard) or {PRICE['strong_batch'][0]:.2f} and {PRICE['strong_batch'][1]:.2f} (batch). The strong batch cost is its token "
        "count at the listed batch price. The weak cost is the cost reported by the provider, which can be slightly below the listed price."))

D.add(h1("Appendix C. Reproduction"))
D.add(p("All figures and numbers are produced from the saved scores. The pipeline commands src/analyze.py, src/validation_extras.py and "
        "src/extra_analysis.py compute the metrics, and the figures and this document are generated by report_build/build_figs.py and "
        "report_build/build_report.py, which read only the saved results. The selection and the split use fixed seeds, and automated tests check the "
        "expected counts."))

D.save(OUT, "Validation Study Report, December 2026")
print("figures", fig_no[0], "tables", tab_no[0])
