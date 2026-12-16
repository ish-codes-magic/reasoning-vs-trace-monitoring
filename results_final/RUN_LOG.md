# Run log

One row per monitor, agent and set, rebuilt from results/runs/*/*/*/summary.json.

| Monitor | Agent | Set | Requests | Attempts | Still invalid | Cost (USD) | First call | Check |
|---|---|---|---|---|---|---|---|---|
| weak | claude-opus-4.6 | trial | 128 | 128 | 0 | 0.210 | 2026-11-26 | OK |
| weak | gpt-5.4 | trial | 100 | 104 | 0 | 0.147 | 2026-11-26 | OK |
| weak | gemini-3.1-pro | trial | 92 | 93 | 0 | 0.092 | 2026-11-26 | OK |
| strong | claude-opus-4.6 | trial | 128 | 128 | 0 | 1.554 | 2026-11-26 | OK |
| strong | gpt-5.4 | trial | 100 | 100 | 0 | 1.006 | 2026-11-26 | OK |
| strong | gemini-3.1-pro | trial | 92 | 92 | 0 | 0.737 | 2026-11-26 | OK |
| weak | claude-opus-4.6 | validation | 510 | 510 | 0 | 0.605 | 2026-11-28 | OK |
| weak | gpt-5.4 | validation | 672 | 681 | 2 | 0.853 | 2026-11-28 | see note |
| weak | gemini-3.1-pro | validation | 759 | 767 | 1 | 0.701 | 2026-11-28 | see note |
| strong | claude-opus-4.6 | validation | 510 | 510 | 0 | 4.882 | 2026-12-01 | OK |
| strong | gpt-5.4 | validation | 672 | 672 | 0 | 6.335 | 2026-12-02 | OK |
| strong | gemini-3.1-pro | validation | 759 | 759 | 0 | 5.401 | 2026-12-02 | OK |
| weak | claude-opus-4.6 | test | 1032 | 1036 | 0 | 1.593 | 2026-12-02 | OK |
| weak | gpt-5.4 | test | 1467 | 1484 | 2 | 2.207 | 2026-12-09 | see note |
| weak | gemini-3.1-pro | test | 1663 | 1682 | 0 | 1.818 | 2026-12-09 | OK |
| strong | claude-opus-4.6 | test | 1032 | 1032 | 0 | 12.297 | 2026-12-10 | OK |
| strong | gpt-5.4 | test | 1467 | 1467 | 0 | 15.642 | 2026-12-10 | OK |
| strong | gemini-3.1-pro | test | 1663 | 1663 | 0 | 12.503 | 2026-12-10 | OK |

Notes

- weak, gpt-5.4, validation: 2 request(s) have no valid answer; the affected runs are left out of the paired analyses.
- weak, gemini-3.1-pro, validation: 1 request(s) have no valid answer; the affected runs are left out of the paired analyses.
- weak, gpt-5.4, test: 2 request(s) have no valid answer; the affected runs are left out of the paired analyses.
