# Sprint 16 — QA Dataset Quality Review (diagnostic, read-only)

**Target:** `eval/qa/dataset.jsonl` (150 items, corpus_hash `85e1250b97c4b0b6`)
**Date:** 2026-06-25 · **Mode:** read-only (dataset & corpus untouched; md5 verified pre/post) · **Heavy LLM judging on node1**
**Leads:** chat-agent-expert (S16.1) · finance-data-expert (S16.2/16.3) · evaluation-expert (S16.4) · synthesis: PM
**Machine-readable:** `eval/qa/review/review.json` (rollup + 4 embedded dimension reports) · per-dimension partials `s16_{1..4}_*.json`

## Why this pass exists
The prior "0/150 gold-vs-corpus mismatch" audit is **circular** — it re-derives gold from the *same* `rag.ontology` canonicalization the dataset was built with, so it is blind to canonicalization drift, cross-sheet contradictions, and question quality. This review answers the user's four questions with **genuinely independent** checks (raw-`.xlsx` re-read, cross-corpus probe, LLM judge + template-diff).

## Verdict
**The gold answers are accurate and internally consistent — independently confirmed.** The dataset's real weaknesses are not in its answers but in (1) **question phrasing** (the LLM rephraser drifts a question's *reference*) and (2) two **representativeness limits** (heavy single-sourcing; an all-positive bool class) that bound what the benchmark can *claim*, not whether it is *correct*.

Genuine per-item defects: **3 high · 5 medium · 14 low** (128/150 fully clean). All 3 high and the constraint-drift class are question-phrasing defects; gold values are unaffected.

## The four questions

### 1. Well-formed questions? — **MOSTLY** (128/150 clean)
- **Programmatic:** 0 defects — no template artifacts (`{}`/`None`/`nan`/`??`), no encoding/control-char issues, **0 answer-leakage** (questions carry only the lookup *key*, never the gold).
- **Template-diff (corpus_hash reconstructed & matched):** **105/150 (70%) are LLM-rephrased**, 45 are template-phrased. ⚠ *This corrects the S16 plan preamble's "~28 rephrased" — the S13 entry's 70% was right.* **22 rephrasings drifted constraints.**
- **Root cause:** `eval/qa/generate.py::_phrase_with_llm` only guards param **values**; acronyms / units / field-nouns are unprotected, so the phrasing model invents **wrong glosses**:
  - `qa-0033` **(high):** "CSA" → "**Custodial Account**" — a concept *absent from the corpus*.
  - `qa-0064` **(high):** "CSA" → "**Centralized Securities Agreement**" (fabricated).
  - `qa-0125` **(high):** "CSA" → "**Collective Security Agreement**" (fabricated).
  - `qa-0006`/`qa-0143` **(med):** "CSA" → "Canadian Securities Administrator"; `qa-0052` **(med):** "minimum transfer amount" reworded losing the technical term.
  - `qa-0015` vs `qa-0124` **(low):** same MIC code **XTSE** glossed as two *different* fake exchange names (code retained → answer unaffected, but inconsistent).
- **LLM judge (llama3:8b, node1, 150 items in 130 s): unreliable** — pass-all-4 only 47%, dominated by its *own* false positives (mislabels asked-for fields/keys as "leakage", real corpus fields as "unanswerable"). Used for aggregate signal only; it surfaced **zero** genuine defects beyond the template-diff set. A larger judge (gemma2:9b / qwen2.5:32b on node1) would be needed for trustworthy per-item phrasing judgments.

### 2. Accurate answers? — **YES, independently** (150/150 clean)
Every gold field was re-read **straight from the raw workbook cell** with python-calamine, **bypassing all `rag.ontology` value canonicalization**, and compared type-aware to `gold_answer`: **0 mismatches over 208 source cells** (0 raw-value, 0 unit-drift, 0 date calendar-drift, 0 synonym-drift, 0 unresolvable uids). Negative-control injections confirmed every detector fires. This is **not trivial** — the checker reconciled real surface transforms the canonicalization normally hides (12 `Y`/`N`→bool, 4 native Excel datetimes + 8 non-ISO string dates, thousands-separated strings, int→float). **The "0/150" is real, not a circular artifact.**

### 3. Several sources per answer? — **NO, by design** (single_source_rate 0.76)
- **114/150 (76%) single-source**; of the 114 single-fact items, **97 (85%) are fragile** — nothing else in the corpus can independently confirm the gold.
- Corroboration exists **only for instrument-intrinsic facts** joinable across blotter/term_sheet/positions/instrument via instrument_id/ISIN (currency mean 9 sheets, maturity, notional, ISIN).
- **Structural finding:** all **38/38 counterparty items** source from the standalone ISDA registers and never from the overlapping `trade_pack_alpha::Counterparties`; the two registers are **disjoint** (0 shared LEIs) and the generator **never samples the ~20 cross-listed LEIs** → every counterparty fact is uncorroborable.
- **Integrity positive:** where corroboration *does* exist, **0 cross-source value conflicts** — multi-sheet facts agree exactly. Fragility is a design property (flagged **low**), with a **medium** meta-defect for the counterparty blind spot.

### 4. Consistent answers? — **YES** (150/150 clean)
- **0 cross-item entity contradictions** — 150 distinct (op, attribute, entity) signatures, max group size 1 (no entity+field is even asked twice); structurally precluded by `execute.py`'s corpus-unique-key gating.
- **0** gold-absent-from-own-source · **0** multi-source disagreements · **0** stale extracts (all 186 `gold_source_extract` strings byte-match a fresh `serialize_record()`).
- **Format uniform:** date_iso_rate **1.0**, bool tokens uniform, units uniform per field, ISO currency codes only (0 symbols).
- **One low set-level advisory:** the **bool class is 100% positive** (12/12 `True`). The corpus *has* negatives (9 csa-`N`, 3 netting-`N`) but none were sampled → a constant "Yes" predictor scores 1.0 and bool balanced-accuracy is degenerate. This is a **representativeness** issue, not a consistency defect.

## Honesty caveat (circularity)
Dimensions **2 (accurate)** and **3 (several_sources)** are genuinely independent (raw-cell re-read / cross-corpus probe). **1 (well-formed)** is independent via the LLM judge + template-diff (its programmatic sub-check is not). **4 (consistent)** is *partly tautological by construction* — gold is derived from the same canonical rows that get serialized into the extract, so it mainly confirms the serializer/rounding never breaks that guarantee (it doesn't) and that no extract is stale (none are). Stated plainly rather than implying independent corroboration.

## Severity-ranked remediation (separate, gated follow-up — NOT done this pass)
1. **[HIGH · well-formed]** Revert/repin the 7 CSA-gloss rephrasings (`qa-0033/0064/0125` high; `0006/0143/0052` + the XTSE pair) and harden `_phrase_with_llm` with an **acronym/code/unit anti-gloss guard** (reject added parenthetical full-names; pin a glossary, e.g. CSA→"Credit Support Annex"). *Root cause: the phrasing gate protects param values but not field-nouns/acronyms.*
2. **[MED · several_sources]** If multi-source synthesis is a benchmark goal, rebalance generation to draw some counterparty questions from the ~20 cross-listed LEIs and add a few **deliberate-contradiction** items (corpus has none today) to exercise conflict handling.
3. **[MED · consistent]** Sample some `bool=N` (csa/netting) items so the bool class is not 100% positive (9 + 3 negatives available) — fixes the degenerate bool metric.
4. **[LOW · well-formed]** Optionally raise the template-phrased fraction for high-value fields, or add a 2-stage rubric-constrained rephrase check, to cut paraphrase noise (70% are rephrased today).
5. **[LOW · several_sources]** Document single-sourcing (76%) as a known design property in the report/plan rather than treating it as a defect.

## Severity rubric (adopted across all four dimensions)
- **high** — changes the correct answer or makes the item unscorable/misleading (gold ≠ its own source; two items contradict for the same entity+field; a format error makes the typed scorer reject a correct response; a question references a corpus-absent concept).
- **medium** — a real defect that biases a metric or confuses interpretation while the answer stays roughly right.
- **low** — cosmetic / by-design fragility with no effect on the correct answer or aggregate metric.
