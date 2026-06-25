# Sprint 17 Stage A — Tiered QA dataset audit

**Tiered dataset:** `/home/maxbrain/TabCL/eval/qa/dataset_tiered.jsonl` — 750 records
**Base dataset:** `/home/maxbrain/TabCL/eval/qa/dataset.jsonl` — 150 items
**corpus_hash:** `85e1250b97c4b0b6` (expected `85e1250b97c4b0b6`) — OK
**base md5:** `7fc324f0a6bcd3c4e801f166cf1aceb6` (UNCHANGED)

## Verdict: ALL CORE CHECKS PASS (0 failures)

| check | result |
|---|---|
| n_records_eq_750 | PASS |
| n_base_groups_eq_150 | PASS |
| all_5_tiers_per_base | PASS |
| all_150_base_ids_present | PASS |
| corpus_hash_on_every_record | PASS |
| well_formed_eq_template_150 | PASS |
| tiers1_4_gold_pinned_150 | PASS |
| entity_anchor_verbatim_150 | PASS |
| carry_metadata_pinned_150 | PASS |
| unanswerable_all_absent_150 | PASS |
| unanswerable_refusal_gold_150 | PASS |

## Counts (out of 150 base items)
- well_formed == reconstructed template: **150/150**
- tiers 1-4 gold pinned (answer+uids+extract identical to base): **150/150**
- entity anchors survive verbatim in tiers 1-4: **150/150**
- carry-through metadata pinned: **150/150**
- unanswerable concept grep+synonym ABSENT: **150/150**
- unanswerable refusal-gold well-formed: **150/150**

## Phrasing provenance (vague/lazy/unanswerable)
- lazy:fallback: 24
- lazy:llm: 126
- unanswerable:fallback: 8
- unanswerable:llm: 142
- vague:fallback: 29
- vague:llm: 121
- hinted expanded: 38 · hint=none: 112

## Side-by-side — `qa-0033-lookup_cp_csa` (gold answer: `True`)
- **hinted**: Is a Credit Support Annex (CSA) in place for Halcyon Holdings?
- **well_formed**: Is a CSA in place for Halcyon Holdings?
- **vague**: is there a csa for Halcyon Holdings?
- **lazy**: csa 4 Halcyon Holdings?
- **unanswerable**: Is there a custodial account setup for Halcyon Holdings?
- *(unanswerable substitutes the absent concept `Custodial Account`)*

## LLM answerability spot-check (8B on node1)
- vague: 15/15 still point at gold (yes_rate=1.0)
- lazy:  13/15 still point at gold (yes_rate=0.867)
