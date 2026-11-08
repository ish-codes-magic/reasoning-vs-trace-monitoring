# When Does Chain-of-Thought Improve AI Agent Monitoring?

> A Mercial Research Fellowship project.

## Overview

AI agents increasingly interact with external tools and environments, making reliable monitoring important for AI safety. Monitors may assess an agent through its visible reasoning, through its observable action trace, or through both.

Reasoning-based monitoring uses an agent's visible chain-of-thought as evidence about its intent, plans, and decisions. Action-trace monitoring instead relies on observable behaviour, such as tool calls, tool outputs, and environmental changes. This project investigates whether visible reasoning provides additional safety-relevant information beyond observable behaviour alone when detecting unsafe or unauthorized agent behaviour.

## Research Questions

- Does access to visible chain-of-thought improve detection of unsafe or unauthorized agent behaviour beyond detailed action traces?
- When are external observations, such as tool outputs and environmental changes, sufficient?
- Under what conditions does reasoning provide useful, redundant, or misleading evidence?

## Potential Approach

This exploratory project may:

1. Obtain existing agent trajectories with independently established outcomes.
2. Construct different monitoring views of the same trajectories.
3. Compare monitoring performance using appropriate detection metrics.
4. Analyze disagreements and failure cases.
5. Investigate implications for AI-control systems.

This is a preliminary research direction, not a finalized experimental protocol. The dataset, experimental methodology, hypotheses, and technical implementation will be decided collaboratively by the fellows.

## Expected Outcomes

- Reproducible empirical evaluations.
- Analysis of the incremental value of reasoning.
- Documentation of monitoring failure modes and limitations.
- A research write-up summarizing findings and implications.

Negative or inconclusive results are valuable when supported by rigorous experiments.

## Repository Structure

- `data/`: Approved research data and trajectory artifacts.
- `src/`: Project source code.
- `experiments/`: Experimental configurations and scripts.
- `notebooks/`: Exploratory analyses and research notebooks.
- `results/`: Approved evaluation outputs and derived artifacts.
- `docs/`: Research notes, methodology documentation, and write-ups.

## Project Status

Initial setup — research design and experiments are under development.

## Contributing

This is a collaborative research project. Please use GitHub issues to discuss proposed work and pull requests to contribute changes.

## Research Context

This project is conducted as part of the Mercial Research Fellowship. The [working research document](https://docs.google.com/document/d/1-O15ZSykPxKZNgzfofC814rPBEEm5KoAhVGxXaaWS9A/edit) contains the current collaborative research context.
