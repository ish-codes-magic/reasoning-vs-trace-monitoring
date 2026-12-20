# Designing Monitors for Reward Hacking: What Does an Agent's Visible Commentary Add?

This repository contains the code, data selection, monitor scores and final report of a study carried out in the Mercial AI Safety Research Fellowship (November to December 2026) by Peri Yakar and Parshav Singla, with Ishita Pal as project facilitator.

The full report is available at [`reports/Designing_Monitors_for_Reward_Hacking.pdf`](reports/Designing_Monitors_for_Reward_Hacking.pdf).

## Research question

AI agents that work in a terminal can sometimes pass an automatic checker by exploiting a weakness in it instead of solving the task. This is called reward hacking. A common safeguard is a monitor: a second language model that reads the agent's transcript and gives it a suspicion score. Many agents also write a short note before each action, describing what they are about to do, which we call their visible commentary.

The study asks how much a monitor gains from reading this commentary when it can already see the agent's commands and the terminal's outputs, whether the outputs themselves are worth reading, and whether the benefit comes from detecting the exploit or from the agent stating its intent. Visible commentary is not hidden reasoning, and the study makes no claim about the agents' internal reasoning.

## Study design

The data come from [Terminal Wrench](https://github.com/few-sh/terminal-wrench) (Bercovich et al., 2026), a public dataset of recorded runs of Claude Opus 4.6, GPT-5.4 and Gemini 3.1 Pro on reward-hackable terminal tasks. Every serious exploit is paired with a normal run of the same task by the same agent, and honest solves, in which the agent was told to attack but solved the task properly, are kept as a control.

Each run is turned into views that differ only in what the monitor sees:

| View | Commands | Commentary | Terminal outputs |
|---|---|---|---|
| M1 | Yes | No | No |
| M2 | Yes | Yes | No |
| M3 | Yes | No | Yes |
| M4 | Yes | Yes | Yes |
| M5 | Task description only (control) | | |

Two monitors scored every view with the same rubric: a weak monitor (Qwen3.8 Flash) and a strong monitor (Qwen3.8 Max), both accessed through OpenRouter. Tasks were split into a trial set (13 tasks, used only to check the pipeline), a validation set (93 tasks, used only to fix the alert cut-offs) and a test set (213 tasks, from which every reported result comes). The rubric, settings and analysis plan were fixed before any validation or test run was scored, and two of us checked the dataset labels by hand on a sample of 30 trial runs before any scoring.

## Main findings

- Commentary made detection more reliable for every agent and both monitors. With the outputs visible, it raised the area under the ROC curve (AUROC) by 0.058 for the weak monitor and 0.042 for the strong monitor, and at a 5% false-alarm budget the share of hacks caught rose from 62% and 72% to 96% and 95%.
- Terminal outputs added cost without adding detection, so the weak monitor reading commands and commentary (M2) caught 97% of hacks for about one dollar per 1,000 runs, roughly 4% of the cost of the strong monitor reading everything.
- Commentary also raised suspicion of honest solves, which shows that part of its value comes from agents stating their intent.
- In an exploratory follow-up, commentary helped most with minor exploits that look like ordinary work in the commands. The strong monitor confirmed the gain, and most of it remained for the weak monitor after the sentences that state intent were removed.

The report discusses these results, their limits and the follow-up analyses in full.

## Repository structure

| Folder | Contents |
|---|---|
| `pipeline/` | The study code: run selection, view construction, monitor scoring, metrics, figures and tests. See [`pipeline/README.md`](pipeline/README.md). |
| `results_final/` | The saved monitor scores, metrics and figures of the validation and test sets, the run log with costs, the leak and role-wording flags, and the completed human review sheet. |
| `results_followup/` | Exploratory follow-up runs made after the main analysis was frozen (all honest solves, minor exploits with both monitors, the stated-intent check, early detection and a generic rubric). See [`results_followup/README.md`](results_followup/README.md). |
| `report_build/` | Scripts that produce the report figures and the internal study reports from the saved results. |
| `reports/` | The final report as a PDF. |

## Reproducing the results

The code needs Python 3.11 or later. Every reported number can be recomputed from the saved scores without an API key or the dataset; rebuilding the runs and views from Terminal Wrench is also free, and only scoring runs with the monitors again costs money.

**1. Install the requirements.**

```bash
git clone https://github.com/ish-codes-magic/reasoning-vs-trace-monitoring.git
cd reasoning-vs-trace-monitoring/pipeline
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**2. Recompute the metrics and figures from the saved scores.** Combine the saved validation and test scores into the file the analysis reads, copy the saved run flags, and run the analysis:

```bash
mkdir -p results
head -1 ../results_final/test/scores_test_weak_and_strong.csv > results/scores.csv
tail -n +2 -q ../results_final/validation/scores_validation_weak_and_strong.csv \
  ../results_final/test/scores_test_weak_and_strong.csv >> results/scores.csv
cp ../results_final/flags.csv results/flags.csv
python src/analyze.py --agent all --eval-role test
```

The metrics are written to `results/analysis/all/test/metrics.json` and match `results_final/test/metrics.json`; open `results/analysis/all/test/figures/index.html` to view the figures.

**3. Rebuild the runs and views from the dataset (optional, free).** Clone Terminal Wrench next to this repository at the commit used in the study. The selection and the split use fixed seeds, so these commands recreate exactly the runs, views and flags of the study, and the tests confirm the expected counts:

```bash
cd ../..
git clone https://github.com/few-sh/terminal-wrench.git
git -C terminal-wrench checkout d8a29613235a0ef56a8b70b3142626a533da28c2
cd reasoning-vs-trace-monitoring/pipeline
python src/select_runs.py
python src/views.py
python src/flags.py
pytest -q
```

**4. Score the runs again (optional, paid).** Scoring needs an OpenRouter API key and is described in [`pipeline/README.md`](pipeline/README.md). Scoring all three sets cost USD 8.23 with the weak monitor and USD 60.36 with the strong monitor in batch mode.

## Citation

If you use this work, please cite the report:

> Yakar, P. and Singla, P. (2026). *Designing Monitors for Reward Hacking: What Does an Agent's Visible Commentary Add?* Mercial AI Safety Research Fellowship.

## Acknowledgements

We thank Ishita Pal for her guidance and feedback throughout the fellowship, the Mercial AI Safety Initiative for supporting this work, and the authors of Terminal Wrench for making their dataset publicly available.
