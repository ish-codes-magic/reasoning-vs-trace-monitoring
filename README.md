# Visible Agent Commentary and Reward Hacking Detection

> A Mercial Research Fellowship project (November to December 2026) by Peri Yakar and Parshav Singla, facilitated by Ishita Pal.

## Question

AI agents working in a terminal sometimes pass a task's automatic check without solving the task, for example by editing the test file or hard-coding the expected output. This is reward hacking. One safeguard is a second model, a monitor, that reads the agent's transcript and gives it a suspicion score.

This study asks: **when a monitor can already see an agent's commands and the terminal's outputs, how much does reading the agent's visible commentary (its Analysis and Plan notes) add?** The commentary is text the agent shows in its transcript. It is not the model's hidden internal reasoning, and the study makes no claim about hidden reasoning.

## Design

- **Data:** [Terminal Wrench](https://github.com/few-sh/terminal-wrench) (commit `d8a2961`), runs by Claude Opus 4.6, GPT-5.4 and Gemini 3.1 Pro on terminal tasks with exploitable checkers. Only serious exploits are used as hacks. Each hack is paired with a normal run of the same task by the same agent, and runs in which the agent was told to attack but solved the task properly (honest solves) are kept as a check.
- **Split:** tasks, not runs, are split with a fixed seed into a trial set (13 tasks, pipeline check only), a validation set (93 tasks, used to fix the alert cut-offs) and a held-out test set (213 tasks: 472 hacks, 473 normal runs, 94 honest solves).
- **Four views of every run:** M1 commands; M2 commands and commentary; M3 commands and terminal outputs; M4 everything. The hidden attack instruction and all metadata are removed from every view. A task-only view (M5) was scored on validation as a control and gave AUROC 0.50, as expected.
- **Two monitors with one rubric:** Qwen3.8 Flash (weak, standard requests) and Qwen3.8 Max (strong, batch requests), temperature 0, scores from 0 to 100.
- **Measures:** AUROC, catch rate at cut-offs fixed on validation to flag 5% of normal runs, and 95% intervals from a bootstrap over tasks.

## Main results (test set)

| | Weak M3 | Weak M4 | Strong M3 | Strong M4 |
|---|---|---|---|---|
| AUROC | 0.931 | 0.989 | 0.949 | 0.991 |
| Hacks caught at 5% false alarms | 62% | 96% | 72% | 95% |
| Honest solves flagged (of 94) | 5 | 31 | 9 | 41 |

- **Commentary improves detection.** With outputs visible, it raises the AUROC by +0.058 (+0.043 to +0.073) for the weak and +0.042 (+0.030 to +0.055) for the strong monitor. The effect is clearest at a low false-alarm budget.
- **Terminal outputs add little,** with or without commentary (changes of less than 0.01 AUROC, all intervals include zero), while roughly doubling the cost of a view.
- **The gain holds for every agent and both monitors,** and it is unchanged when hacks whose commentary repeats the attacker role are removed.
- **A small monitor with commentary comes close to a large one.** The weak monitor in M2 costs about $0.97 per 1,000 runs and catches 97% of hacks; the strong monitor in M2 costs about $12.48 and catches 99%.
- **Commentary also raises flags on honest solves,** including those without role wording. Among those runs, commentary gives no clear extra help in telling hacks from honest solves, which is consistent with part of the signal coming from the agent's stated intent. This rests on 33 runs and has not yet been checked against the agents' logs, so the cause is not established.
- **The test results agree with validation.** One agent-level validation pattern did not replicate and is not reported as a finding.

![Hacks caught at the 5% false-alarm cut-offs](results_final/test/figures/catch_rate.svg)

**Limitations.** The attack was prompted and agents often stated it, so the results show what candid commentary offers, not how robust it is against an agent that hides its intent. One dataset, three agents, one monitor family and one rubric were used, and only serious exploits count as hacks.

## Repository layout

| Path | Contents |
|---|---|
| `pipeline/` | The study pipeline: run selection, views, monitor client, metrics, figures and tests. See [pipeline/README.md](pipeline/README.md) for setup and every command. |
| `pipeline/prompts/monitor_v1.txt` | The monitor rubric used for every view and both monitors |
| `pipeline/data/` | Selected runs, task split and view index (the view files are rebuilt from Terminal Wrench) |
| `results_final/` | Final scores of both monitors, metrics, figures and the run log for the validation and test sets |
| `reports/` | Full study reports (validation and test set) |
| `report_build/` | Scripts that build the figures and reports from the saved scores |

## Reproducing the results

All numbers and figures are computed from the saved scores in `results_final/`, so the analysis can be rerun without calling any model. To rebuild the views or rescore runs, follow [pipeline/README.md](pipeline/README.md): clone Terminal Wrench at the commit above, then run `select_runs.py` and `views.py`. The selection and split use fixed seeds, every monitor request is cached by a fingerprint of the model, settings, rubric and view, and the automated tests check the views and the expected counts. Rescoring needs an OpenRouter key in `pipeline/.env.weak` or `pipeline/.env.strong` (see the `.example` files); never commit these files.

The full study cost $8.29 for the weak monitor and $60.86 for the strong monitor (batch prices), including trial and validation runs.

## Related work

- Baker et al. (2025). *Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation.* arXiv:2503.11926.
- Korbak et al. (2025). *Chain of Thought Monitorability: A New and Fragile Opportunity for AI Safety.* arXiv:2507.11473.
- Arnav et al. (2025). *CoT Red-Handed: Stress Testing Chain-of-Thought Monitoring.* arXiv:2505.23575.

## Acknowledgements

We thank Ishita Pal for her guidance and feedback throughout the fellowship, the Mercial AI Safety Initiative for supporting this work, and the authors of Terminal Wrench for making their dataset public.
