# Monitoring pipeline

This folder contains the code of the study described in the [main README](../README.md) and in the [report](../reports/Designing_Monitors_for_Reward_Hacking.pdf). It selects runs from the Terminal Wrench dataset, builds the monitor views, scores them with two language-model monitors through OpenRouter, and computes every metric and figure in the report. All settings are kept in `configs/experiment.yaml`, and the monitor rubric is `prompts/monitor_v1.txt`.

## Setup

The pipeline needs Python 3.11 or later and a local copy of Terminal Wrench at the commit used in the study. By default the dataset is expected two folders above this one, that is, next to the repository; another location can be given with the `TERMINAL_WRENCH_ROOT` variable in a `.env` file (see `.env.example`). The dataset is only ever read.

```bash
git clone https://github.com/few-sh/terminal-wrench.git ../../terminal-wrench
git -C ../../terminal-wrench checkout d8a29613235a0ef56a8b70b3142626a533da28c2
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Preparing the runs and views

The first stage needs no API key. `select_runs.py` keeps the agent folders that contain at least one serious exploit and one normal run, splits the tasks into the trial, validation and test sets, and draws one hack, one normal run and, where available, one honest solve from each folder, using fixed seeds. `views.py` then writes views M1 to M4, and the task-only control M5, for every selected run. `flags.py` marks runs whose commentary repeats the attacker role or the hidden instruction, which the sensitivity analyses use, and `length_check.py` computes the length-only baseline.

```bash
python src/select_runs.py
python src/views.py
python src/flags.py
python src/length_check.py
pytest -q
```

The tests check that the selection reproduces the expected counts, that every view is built correctly (for example, that removing the commentary from M4 gives exactly M3), and that no dataset label or hidden instruction appears in any view. The run lists are committed in `data/`; the views themselves are rebuilt by these commands and are not stored in the repository.

## Scoring with the monitors

Scoring needs an OpenRouter API key. The weak monitor (Qwen3.8 Flash) is run in standard mode and the strong monitor (Qwen3.8 Max) in batch mode, which is cheaper. Copy `.env.weak.example` to `.env.weak`, or `.env.strong.example` to `.env.strong`, and paste the key after `OPENROUTER_API_KEY=`; these files are ignored by git and must never be shared.

Each scoring command covers one monitor, one agent and one set. Without `--live`, a command only reports how many requests it would send and what they would cost. Valid answers are cached, so a repeated command never pays twice, and `check.py` prints a balance check (coverage, invalid answers and cost) after each command.

```bash
# weak monitor, standard mode
python src/monitor.py --operator weak --agent claude-opus-4.6 --roles test --live
python src/check.py --operator weak --agent claude-opus-4.6 --roles test

# strong monitor, batch mode: submit, then collect before submitting the next batch
python src/monitor.py --operator strong --agent claude-opus-4.6 --roles test --batch submit --live
python src/monitor.py --operator strong --batch collect --wait --live
python src/check.py --operator strong --agent claude-opus-4.6 --roles test
```

The same commands apply to the agents `gpt-5.4` and `gemini-3.1-pro` and to the sets `trial` and `validation`. In the study the trial was scored first, the rubric was then frozen, and the validation and test sets were scored afterwards. The two monitors can be run on different computers; `merge_results.py --from <other results folder>` combines the results of both operators.

Every attempt is logged in `results/monitor_calls.jsonl` with its tokens and provider-reported cost, and `results/scores.csv` holds one row per run, view and monitor. The `results/` folder is created by these commands and is not part of the repository; the scores used in the report are saved in `../results_final/`.

## Analysis

`analyze.py` computes all metrics with paired, task-clustered bootstrap intervals and writes `metrics.json` and the figures to `results/analysis/<agent>/<set>/`. The alert cut-offs are always fixed on the validation set and applied unchanged to the test set.

```bash
python src/analyze.py --agent all --eval-role test        # main results, all agents together
python src/analyze.py --agent gpt-5.4 --eval-role test    # one agent
python src/extra_analysis.py --eval-role test             # further effects, role wording and cost
python src/validation_extras.py --eval-role test          # gain by agent and flagged shares
python src/export_results.py --set test --png             # combined scores file, run log and PNG figures
```

The analysis can be repeated without the dataset or an API key from the saved scores, as described in the main README.
