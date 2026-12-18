# Contributor and Agent Instructions

## Project Scope

This repository supports a Mercial Research Fellowship project on whether visible agent commentary improves AI agent monitoring beyond observable action traces. The study is complete: the design, data and final results are described in README.md, and the pipeline in pipeline/README.md. Treat any new analysis as exploratory unless it is agreed before it is run.

- Treat all research claims as provisional unless supported by documented evidence.
- Do not present hypotheses, assumptions, or exploratory observations as results.
- Keep changes focused on the agreed research question. Discuss material changes to scope or methodology before implementing them.
- Prefer the smallest change that advances a clearly stated research need.

## Repository Layout

- `data/`: Approved research data and trajectory artifacts. Record provenance and access conditions for any added data.
- `src/`: Reusable source code once an implementation is agreed.
- `experiments/`: Experiment configurations and scripts.
- `notebooks/`: Exploratory analysis. Make substantive findings reproducible outside notebooks before relying on them.
- `results/`: Approved, derived artifacts. Do not commit large or transient outputs without agreement.
- `docs/`: Methodology notes, decision records, and research write-ups.

## Research Integrity and Data Handling

- Never commit credentials, API keys, private datasets, personally identifiable information, or unapproved model traces.
- Confirm that data and trajectories may be stored and redistributed in this public repository before adding them.
- Document data provenance, filtering, labeling, and transformations needed to reproduce an analysis.
- Preserve uncertainty and report negative or inconclusive results when they are supported by rigorous experiments.
- Do not fabricate trajectories, labels, baselines, metrics, citations, or findings.

## Code and Experiments

- Target Python 3.11 or later.
- Do not add dependencies, infrastructure, or an evaluation pipeline until there is an agreed experimental need.
- When experiments are introduced, make monitoring views directly comparable by documenting the shared trajectories, available observations, and outcome labels.
- Record random seeds, model versions, prompts, configurations, and metric definitions needed for reproducibility.
- Keep generated outputs out of version control unless they are small, reviewed research artifacts intended for publication.
- Add focused validation or tests with new code where practical, and state any validation that could not be run.

## Documentation and Collaboration

- Update documentation when a methodology, data source, metric, or directory convention changes.
- Use GitHub issues to discuss research decisions and pull requests for reviewable changes.
- Keep commits small and descriptive. Avoid mixing generated artifacts, refactors, and research changes in one commit.
- Before committing, review `git status` and the staged diff to ensure only intended files are included.
