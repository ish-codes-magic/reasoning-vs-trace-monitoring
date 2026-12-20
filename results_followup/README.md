# Exploratory follow-up runs

These runs were made by Peri Yakar after the main analysis had been frozen, to test the main findings on more data. They use the test set only, the same rubric (`monitor_v1`), the same settings and the same 5% alert cut-offs as the main study, and only the weak monitor (Qwen3.8 Flash). Because the test set had already been used, all results here are exploratory and are reported separately from the main results in Section 6.5 of the report.

## Contents

| Folder | Purpose | Cost |
|---|---|---|
| `pipeline_ext` | Scores every remaining honest solve (739 runs, 833 with the main sample) and every minor exploit (277 runs) of the test tasks in views M1 to M4. | USD 6.37 |
| `pipeline_intent` | Builds view M6, which is M4 with every commentary sentence that states intent removed by a fixed keyword rule, and scores it for all test hacks, normal runs, honest solves and minor exploits. | USD 3.93 |
| `pipeline_extra` | Computes stricter false-alarm budgets (1% and 2%) and the gain from commentary by exploit category from the existing scores of both monitors. | None |

`pipeline_ext` and `pipeline_intent` are complete copies of the main pipeline with the scripts added for each run (`select_ext.py` and `ext_analysis.py`; `build_intent_view.py` and `intent_analysis.py`), so that each one can be rerun on its own. Each holds its run list in `data/`, its scores in `results/scores.csv`, its run log and its analysis output. The raw call logs and the transcript views are not stored; the views are rebuilt with `src/views.py` or `src/build_intent_view.py`. `pipeline_extra/src` also contains two prepared checks without results: a strong-monitor run on the minor exploits (`max_minor.py`), which stopped with an access error before any answer was scored (`pipeline_ext/results/ext_strong_log.txt`), and a generic-rubric and early-detection check (`flash_checks.py`), which was not run.

## Results

All numbers below were recomputed independently from `results/scores.csv` with the main study's AUROC definition (ties counted as half) and match the report.

- **Honest solves (833).** Honest solves were flagged in 1.4% of cases without commentary (M3) and 11.4% with it (M4), and those without role wording more often than those with it (22% against 8%). Against hacks, the AUROC rose from 0.922 (M3) to 0.971 (M4) in the pooled sample, but within each agent the gain was smaller and less consistent: +0.023 for Claude Opus 4.6, −0.010 for GPT-5.4 and +0.073 for Gemini 3.1 Pro, which has only 25 honest solves. Claude Opus 4.6 contributes 708 of the 833 honest solves, so pooled results lean towards that agent.
- **Minor exploits (277).** Against normal runs, the AUROC rose from 0.774 (M3) to 0.937 (M4), a gain nearly three times that for serious exploits, and the share caught at the 5% cut-offs rose from 5.4% to 44.8%. Against honest solves it rose from 0.672 to 0.828. The labels of minor exploits are less clear-cut than those of serious exploits.
- **Removing stated intent (M6).** The keyword rule removed about a third of the commentary sentences in hacks, honest solves and minor exploits, and 3% in normal runs. Against normal runs, M6 kept about 60% of the commentary gain for serious exploits (AUROC 0.967, between 0.931 for M3 and 0.989 for M4) and about 70% for minor exploits (0.892), but against honest solves little of the gain remained (0.933, against 0.922 for M3). M6 has no validation cut-off of its own, so its flag rates use the M4 cut-off.
- **Stricter budgets.** At a 1% false-alarm budget the strong monitor caught 77% of hacks with commands and commentary (M2) against 12% with commands alone (M1); the weak monitor caught 44% against 21%. These cut-offs were set on the test normal runs, because the 212 validation normal runs allow only two false alarms at 1%, so the figures are slightly optimistic, and their confidence intervals are wide.

## Rerunning the analyses

The analyses read the saved scores and need no API key. Install the requirements of either folder (they add `pandas` to those of the main pipeline) and run, from inside `pipeline_ext` or `pipeline_intent` respectively:

```bash
python src/ext_analysis.py
python src/intent_analysis.py
```

The scripts in `pipeline_extra/src` (`budgets.py`, `budgets_within.py` and `categories.py`) read the saved scores of the main study and of `pipeline_ext`, and write their results to `pipeline_extra/results/`. All paths are resolved relative to the repository, so the scripts work from any clone.
