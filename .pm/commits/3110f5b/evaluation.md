# Evaluation — cadence EVALUATE (2026-06-25) · heartbeat 3110f5b · stage S18

## State vs intent
The project is mid-Phase-3. Phase-1 objectives (O1–O8, O10) are MET; Phase-2/3 are active. This cadence
advanced **O9** (agentic QA dataset + programmatic reward) by scoring the 5 agentic-mined **real-data** QA
sets — the deliverable that re-closes O9 after its 2026-06-25 re-opening.

- **O9 → re-closed `[x]`:** 5 mined sets (485 items) scored single-pass + agentic → 10 MLflow runs in
  `tabcl-qa-eval`; honest per-dataset baseline in `eval/qa/datasets/REPORT.md`.
- **O5 (corpus):** the 12-family expansion is consistency-clean (E5 canon re-check: 0 unmapped).
- **O11 (honesty-stance):** upheld — the eval-owner corrected an over-claim relayed by the master
  (low source-F1 is **under-citation/refusal-driven**, precision 0.82–0.96, not over-citation) and the
  write-up carries the anchor-leakage/retrieval-triviality disclosure (O11 scoped to "gold is non-circular").

## QA outcome (detail in qa-report.md)
- Programmatic: pytest 24/24; backends up; index 9,953 rows.
- Semantic: 9 consistent / 1 inconsistent (E7) / 1 ambiguous (E5); **0 deep deviations**; max-crit 5.

## Deviation flags raised this cadence
| flag | type | severity | disposition |
|---|---|---|---|
| E7 repro-benchmark→node1-gpu mis-bound (runs on laptop) | drift | crit 5 | change C12 / issue I7 → maintenance pass (ontology edit) |
| E5 EDGAR `x_cik`/`x_segments` wording | drift | crit 2 | low-priority contract clarification |
| E9 env-overridable `OLLAMA_HOST` | drift | crit 6 (consistent) | low-priority offline hardening |
| synthetic/tiered `corpus_hash` stale after typing change | problem | low | issue I8 (per-family sets unaffected) |
| CUAD `governing_law` paragraph pollution at fetcher layer | off-spec | low | issue I9 |

## Business justification
**Continues = yes.** No objective is obsolete; no deep deviation challenges the business case. The honest
real-data baseline (lower than the synthetic set on hard legal/financial free-text) is the expected,
worthwhile signal — it sets up S19 (chat-LLM panel) and S20 (TabICL retrieval-lift) on a credible footing.

## Forward flags consumed by the next PLAN
- **S19/O13:** audit `reward.py` value-extraction bias + the answer fill-rate **before** any "best answerer" claim.
- **S20/O12:** the anchor-leaked mined sets cannot measure retrieval lift → the **key-free / paraphrased**
  query A/B (recall@k ON−OFF) is the only valid instrument; pre-register the O4 null.
