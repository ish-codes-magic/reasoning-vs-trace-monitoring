# Visible Agent Commentary and Reward Hacking Detection

This pipeline measures whether a language-model monitor that sees an AI agent's terminal commands and outputs detects reward hacking better when it also reads the agent's visible commentary. The data are runs from the Terminal Wrench dataset. The dataset contains visible Analysis and Plan text, not hidden chain of thought.

Project documents (design, decision record, run guide and reports) are kept outside this code folder.

## Layout

| Path | Purpose |
|---|---|
| `configs/experiment.yaml` | All settings |
| `src/select_runs.py` | Run selection and the trial, validation and test split; writes `data/task_split.csv` and `data/selected_runs.csv` |
| `src/views.py` | Builds views M1 to M4 and the task-only control M5 in `data/views/`, indexed in `data/views_index.csv` |
| `src/flags.py` | Leak and other text flags in `results/flags.csv` |
| `src/length_check.py` | Length-only baseline |
| `src/review_sample.py` | Human review sheet and reading sample (written to `docs/trial_review/`, not part of the repository) |
| `src/probe.py` | Pre-trial probe (finished; `--report` only) |
| `prompts/monitor_v1.txt` | Monitor rubric |
| `src/monitor.py` | OpenRouter client for both monitors, standard and batch mode, with cache and call log |
| `src/check.py` | Balance check after each command: coverage, cost, credit left; writes the scope folder |
| `src/merge_results.py` | Merges the other operator's `results/` folder into this one |
| `src/metrics.py` | All metrics and confidence intervals for one agent |
| `src/analysis.py` | Flip counts, score shift, monitor agreement (used by `metrics.py`) |
| `src/plots.py` | Figures (SVG) and `index.html` from a metrics report |
| `src/analyze.py` | Metrics and figures in one command, into `results/analysis/<agent>/<set>/` |
| `src/extra_analysis.py` | Further effects with intervals (outputs without and with commentary, interaction per agent, error removed), leak-flagged hacks and honest solves; cost against AUROC and catch rate |
| `src/export_results.py` | Combined scores file of both monitors for one set, `results/RUN_LOG.md` and PNG copies of the figures |
| `src/validation_extras.py` | Commentary gain by agent, the share of hacks, baselines and honest solves flagged at each monitor's own 5% cutoff, and the paired scores of the two monitors |
| `tests/` | Automated checks |

## Setup

Clone Terminal Wrench at the commit used in this study, next to the project, so that it sits at `../../terminal-wrench` relative to this folder, or set `TERMINAL_WRENCH_ROOT`:

```bash
git clone https://github.com/few-sh/terminal-wrench.git
git -C terminal-wrench checkout d8a29613235a0ef56a8b70b3142626a533da28c2
```

The selection and the split use fixed seeds, so `select_runs.py` and `views.py` rebuild the same sets and view files on any computer (the tests check the expected counts).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.weak.example .env.weak        # weak monitor operator
cp .env.strong.example .env.strong    # strong monitor operator
```

Each operator pastes only their own key after `OPENROUTER_API_KEY=` in their own file. These files are never committed, shared or zipped.

## Preparation

```bash
python src/select_runs.py
python src/views.py
pytest -q
python src/length_check.py
python src/review_sample.py
```

## Data sets

| Set | Tasks | Agent folders | Runs | Views | Use |
|---|---|---|---|---|---|
| Trial | 13 | 34 | 80 | M1 to M4 | Rubric check before freezing; never in any result |
| Validation | 93 | 212 | 462 | M1 to M5 | Thresholds for the catch rates |
| Test | 213 | 473 | 1,041 | M1 to M4 | All reported results |

M5 (the task description only) is scored on the validation set only, as a calibration check: one request per validation task, shared by all agents of the task.

## Model scoring

Every billed command scores one monitor, one agent and one set; the code refuses anything else. Remove `--live` to see the request count and expected cost without sending anything. Valid answers are cached, so a repeated command never pays twice. After every scoring command a balance check is printed, and the scope folder `results/runs/<monitor>/<agent>/<set>/` is written.

Order: (1) the trial for all three agents with both monitors; (2) read the trial answers, correct the rubric once if needed, then freeze the rubric and settings; (3) validation, then test, agent by agent (claude-opus-4.6, gpt-5.4, gemini-3.1-pro).

```bash
# weak monitor (standard mode)
python src/monitor.py --operator weak --agent claude-opus-4.6 --roles trial --live
python src/check.py --operator weak --agent claude-opus-4.6 --roles trial

# strong monitor (batch mode); collect each batch before submitting the next
python src/monitor.py --operator strong --agent claude-opus-4.6 --roles trial --batch submit --live
python src/monitor.py --operator strong --batch collect --wait --live
python src/check.py --operator strong --agent claude-opus-4.6 --roles trial
```

The same two forms apply to `--roles validation` and `--roles test`, and to the other agents. `--max-cost 5` stops a weak session once its logged cost passes 5 USD.

## Results and analysis

```bash
python src/monitor.py --operator weak --enrich       # provider statistics, free
python src/merge_results.py --from /path/to/other/results
python src/analyze.py --agent claude-opus-4.6
```

Validation preview (thresholds are set and applied on validation, so these numbers are not results):

```bash
python src/analyze.py --agent claude-opus-4.6 --eval-role validation    # and the same for gpt-5.4 and gemini-3.1-pro
python src/analyze.py --agent all --eval-role validation
python src/validation_extras.py
python src/extra_analysis.py                        # add --eval-role test for the test set
python src/export_results.py --set validation --png   # combined scores file, run log, PNG figures
```

`validation_extras.py` adds `commentary_gain_by_agent.svg`, `flagged_share_<monitor>.svg` and `paired_scores.svg` (weak against strong monitor score for every hack and baseline in M3 and M4) to `results/analysis/all/validation/figures/`, and the cutoffs, counts and paired-score summary (ties, scores of 0 and 100, which monitor scores higher) to `validation_extras.json`. Each monitor and view gets its own cutoff, set so that at most 5% (and 10%) of baselines are flagged; a fixed score of 50 is not used to compare the monitors, because they use the score scale differently.

`analyze.py` runs `metrics.py` and `plots.py` and writes `metrics.json`, the tables of runs whose decision changed between M3 and M4, and the figures into `results/analysis/<agent>/<set>/`.

Metrics: AUROC for each view, the effect of commentary with outputs visible (M4 minus M3), without outputs (M2 minus M1) and their interaction, catch rate at 5% and 10% false alarms with thresholds fixed on the validation baselines, g-mean squared (true positive rate times true negative rate at score 50) and its change between views, flip counts between M3 and M4 with an exact McNemar test, the per-run score shift, agreement between the two monitors (Spearman rank correlation with task-clustered intervals, Kendall tau-b, Pearson, covariance, kappa of the flags), calibration, the M5 control, the length-only baseline, cost against detection, and all of these with leak-flagged runs excluded as a side run. Confidence intervals are paired, task-clustered bootstrap intervals.

Every attempt is logged in `results/monitor_calls.jsonl`, with tokens, reasoning tokens and provider-reported cost. Valid answers are cached in `results/cache/`. `results/scores.csv` holds one row per run, view and monitor.

## Combining the results of the two monitors

The weak and the strong monitor can be run on different computers with the same code; only the key file differs. Each operator's scores, logs and cached answers are kept in `results/`. To analyse both monitors together, copy the other operator's `results/` folder (including `results/cache/`) next to the project and merge it:

```bash
python src/merge_results.py --from /path/to/other/results
```

`results/`, `data/views/` and the key files are not part of the repository; they are created by the commands above.
