# Quality register (PRINCE2)

> The record of quality activities planned and performed (GOAL §9). The QA ceremony writes here; each
> evaluated commit's `commits/<sha>/qa-report.md` is the detailed evidence this register summarizes.
> Seeded 2026-06-25 at instantiation; historical sprint gates live in the legacy plan.md "Verification gates".

| ID | Date | Product / vertex | Check | Method | Result | Evidence |
|---|---|---|---|---|---|---|
| Q1 | 2026-06-25 | ontology (whole graph) | owner resolution + path discipline + registry coverage (validate.py rules 1–6) | programmatic | PASS | `validate.py` exit 0 — 23 vertices, 9 edges, 12 agents, coverage complete |
| Q2 | 2026-06-25 | repro-benchmark | released-weights reproduction (avg-rank ≤ 1.2) | programmatic | PASS | `tabicl_repro/results/results.{md,json}` (1.125, 7/8) |
| Q3 | 2026-06-25 | rag-eval | TabICL-channel A/B lift | programmatic | PASS (no detectable lift → OFF) | `eval/results/metrics.{md,json}` + MLflow `tabcl-rag-eval` |
| Q4 | 2026-06-25 | qa-reward-eval | typed reward + source-F1, single-pass vs agentic | programmatic | PASS | MLflow `tabcl-qa-eval`; `eval/qa/results/{singlepass,agentic}/` |
| Q5 | 2026-06-25 | citation-contract | citations resolve to retrieved indices; Ollama-down → 200 | programmatic | PASS | S12/S13 gates; `pytest eval/qa/tests` 17 |
