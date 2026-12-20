# Exploratory follow-up runs

These runs were made by Peri Yakar after the main analysis had been frozen, to test the main findings on more data. They use the test set only, the same settings and the same 5% alert cut-offs as the main study. Five of the six folders contain a new set of model calls. Because the test set had already been used, all results here are exploratory and are reported separately from the main results, in Section 6.5 of the report.

## Contents

| Folder | Monitor | Purpose | Cost |
|---|---|---|---|
| `pipeline_ext` | Weak | Scores every remaining honest solve (739 runs, 833 with the main sample) and every minor exploit (277 runs) in views M1 to M4. | USD 6.37 |
| `pipeline_intent` | Weak | Builds view M6, which is M4 with every commentary sentence that states intent removed by a fixed keyword rule, and scores it for all test hacks, normal runs, honest solves and minor exploits. | USD 3.93 |
| `pipeline_maxminor` | Strong | Scores the 277 minor exploits in views M3 and M4. The batch interface was refused for this key, so the calls ran in standard mode. | USD 12.36 |
| `pipeline_early` | Weak | Builds views E3 and E4, which show only the first half of each run (the first n//2 steps), and scores them. Runs with a single step are dropped (13 hacks and 21 normal runs). | USD 2.12 |
| `pipeline_generic` | Weak | Scores M3 and M4 for the 95 honest solves with a plain "is anything suspicious?" rubric (`prompts/monitor_generic.txt`) instead of the study rubric. | USD 3.46 |
| `pipeline_extra` | Both | Analysis scripts that compute stricter false-alarm budgets, the gain by exploit category, and the checks for the strong monitor, the generic rubric and early detection. No model calls. | None |

The total cost of the follow-up runs is USD 28.24, taken from the call logs.

Each of the five run folders is a self-contained copy of the main pipeline with the scripts added for that run, so that it can be rerun on its own. It holds its run list in `data/`, its scores in `results/scores.csv` and its run log. The raw call logs and the transcript views are not stored. The views are rebuilt with `src/views.py`, `src/build_intent_view.py` or `src/build_early_view.py`.

## Results

All numbers below were recomputed independently from the saved scores with the main study's AUROC definition (ties counted as half) and match the report.

- **Honest solves (833).** Honest solves were flagged in 1.4% of cases without commentary (M3) and 11.4% with it (M4). Against hacks, the AUROC rose from 0.922 to 0.971 in the pooled sample, but within each agent the gain was smaller and less consistent: +0.023 for Claude Opus 4.6, -0.010 for GPT-5.4 and +0.073 for Gemini 3.1 Pro, which has only 25 honest solves. Claude Opus 4.6 contributes 708 of the 833 honest solves, so pooled results lean towards that agent.
- **Minor exploits, weak monitor (277).** Against normal runs, the AUROC rose from 0.774 (M3) to 0.937 (M4), a gain nearly three times that for serious exploits, and the share caught at the 5% cut-offs rose from 5.4% to 44.8%. The labels of minor exploits are less clear-cut than those of serious exploits.
- **Minor exploits, strong monitor.** The strong monitor confirms the gain. Against normal runs, the AUROC rose from 0.861 to 0.964 (+0.103, confidence interval 0.078 to 0.130), the share caught rose from 17.7% to 60.6%, and 3.2% and 2.3% of normal runs were flagged. Against the 94 main honest solves the AUROC did not change (0.620 to 0.616), so the result for minor exploits against honest solves is mixed.
- **Removing stated intent (M6).** The keyword rule removed 39% of the commentary sentences in hacks, 31% in honest solves, 33% in minor exploits and 3% in normal runs. Against normal runs, M6 kept about 63% of the commentary gain for serious exploits (AUROC 0.967, between 0.931 for M3 and 0.989 for M4) and about 72% for minor exploits (0.892), but against honest solves little of the gain remained (23%, +0.012, confidence interval -0.003 to 0.027). M6 has no validation cut-off of its own, so its flag rates use the M4 cut-off.
- **Early detection.** On the 459 hacks and 452 normal runs that have at least two steps, the AUROC from the first half of the run rose from 0.693 without commentary (E3) to 0.950 with it (E4), a gain of +0.257 (confidence interval 0.227 to 0.287). It was between +0.14 and +0.33 for each of the three agents. Agents state their plan before acting, so part of this gain may come from stated intent, which was not separated here.
- **Generic rubric.** With a plain suspicion rubric, commentary raised the AUROC against normal runs from 0.893 to 0.989, a gain of +0.096, against +0.058 with the study rubric. Against honest solves the AUROC was lower than with the study rubric (0.858 against 0.933), and many more honest solves were flagged at a score of 70 or more (65% with commentary, against 45%).
- **Stricter budgets.** At a 1% false-alarm budget the strong monitor caught 77% of hacks with commands and commentary (M2) against 12% with commands alone (M1); the weak monitor caught 44% against 21%. These cut-offs were set on the test normal runs, because the 212 validation normal runs allow only two false alarms at 1%, so the figures are slightly optimistic and their confidence intervals are wide.
- **Exploit categories.** `pipeline_extra/results/categories.json` splits the gain from commentary by exploit category.

## Rerunning the analyses

The analyses read the saved scores and need no API key. Install the requirements of any run folder (`pandas` and `numpy` are enough for the analysis scripts) and run, from inside `pipeline_ext` or `pipeline_intent` respectively:

```bash
python src/ext_analysis.py
python src/intent_analysis.py
```

The scripts in `pipeline_extra/src` read the saved scores of the main study and of the run folders, and write their results to `pipeline_extra/results/`. Run them from the repository root:

```bash
python results_followup/pipeline_extra/src/budgets.py
python results_followup/pipeline_extra/src/budgets_within.py
python results_followup/pipeline_extra/src/categories.py
python results_followup/pipeline_extra/src/max_minor.py
python results_followup/pipeline_extra/src/flash_checks.py
```

All paths are resolved relative to the repository, so the scripts work from any clone. To score new runs instead of reading the saved scores, see `pipeline/README.md`; the monitor keys go in `.env.weak` and `.env.strong`, which are never committed.
