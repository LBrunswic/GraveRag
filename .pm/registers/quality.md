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
| Q6 | 2026-06-25 | canon-contract / corpus-ontology | 12-family header→field re-check, 0 unmapped | programmatic (contract-auditor) | PASS | `canonicalize_headers` over 9,953 rows / 12 families → 0 `x_` (only 2 intentional EDGAR extension fields); flow.log E5 |
| Q7 | 2026-06-25 | rag (structured channel) | new-family scalar prefilters (fee-threshold + categorical) wired & live | programmatic | PASS | node1 index rebuilt 9,953 rows + 4 new BTree indexes (expense_ratio/entity_status/jurisdiction/clause_category); S18.1 verify (a)(b)(c) |
| Q8 | 2026-06-25 | qa-reward-eval (5 mined real sets) | per-dataset programmatic reward, single-pass + agentic | programmatic | PASS (honest real-data baseline) | 10 runs in MLflow `tabcl-qa-eval`; `eval/qa/datasets/REPORT.md`; `eval/qa/results/s18/` |
| Q9 | 2026-06-25 | real-corpus (5 new families) | test-only/never-train governance contract present | programmatic (grep) | PASS | 5/5 READMEs carry `test-only — never train/finetune`; CC BY files in `data/{cuad,maud}` |
