# SkillForge demo report

> **Deterministic smoke benchmark.** This validates the abstraction, replay,
> filtering, and comparison plumbing; it is not a real GUI-agent uplift claim.

## Run summary

- Source trajectories: 5
- Induced candidates: 2
- Verified skills published: 1
- Verification cases per applicable skill: 2
- Held-out evaluation tasks: 4

## Four-condition comparison

| Condition | Successes | Attempts | Success rate |
|---|---:|---:|---:|
| No library | 0 | 4 | 0% |
| Raw trajectory | 0 | 4 | 0% |
| Unverified skill | 0 | 4 | 0% |
| Verified skill | 4 | 4 | 100% |

## Verification decisions

| Candidate | Variant | Sources | Replay | Decision | First failure |
|---|---|---:|---:|---|---|
| `enter-sum-0aa2a5d3ef6c` | `current` | 2 | 2/2 | **published** | — |
| `enter-sum-a5af7d9c39d1` | `legacy` | 3 | 0/2 | **rejected** | end-state mismatch: state.cells.B3.value expected 10, got 'SUM(B1:B2)' |

## What happened

Raw replay kept the training cells and values, so it could not satisfy held-out
tasks. Unverified retrieval preferred the stale candidate because it had more
source tutorials. The stale workflow typed `SUM(...)` as text, so independent
state checks rejected it. Verified-only retrieval then selected the parameterized
current workflow.

Inspect `verification.json` for every rendered action and observed state, and
`evaluation.json` for per-task plans and failure reasons.
