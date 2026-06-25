# S17 Stage A — phrasing-quality tiered QA benchmark (5 tiers × 150 = 750)

**Date:** 2026-06-25
**Author:** chat-agent-expert
**Scope:** Building `eval/qa/dataset_tiered.jsonl` — for each of the 150 base items in
`eval/qa/dataset.jsonl` (corpus_hash `85e1250b97c4b0b6`), 5 phrasing variants sharing
the base gold by construction. New code: `eval/qa/gen_tiered.py` (generator),
`eval/qa/audit_tiered.py` (audit). LLM phrasing (8B) + audit spot-check ran on node1;
deterministic checks re-confirmed on the laptop. Base `dataset.jsonl` untouched.
**Confidence:** High — programmatic audit, 0 failures, independently re-run on two hosts.

## The 5 tiers (one per quality register; gold is corpus-derived, never invented)
- **well_formed** — the deterministic template, reconstructed from `generating_intent`
  + params **re-derived from the gold source rows** (lookup/free_text → key_fields of
  the single gold row; list/table → filter_fields, asserted constant across gold rows).
  No LLM. This is the clean reference tier (matches the S16.1 template reconstruction).
- **hinted** — well_formed + a **pinned-glossary** acronym expansion (`CSA`→"Credit
  Support Annex (CSA)", `ISDA`→"ISDA Master Agreement", `ISIN/CUSIP/FIGI/MIC/MTA/LEI/PnL`).
  Regex, first-hit-per-rule, acronym kept so it still resolves; never the source
  table/sheet, never an invented full-name. 38/150 expand; 112 have no acronym → `hint=none`.
- **vague** — under-specified (drop a precision qualifier / loose synonym) but every
  param anchor survives **verbatim** so it still resolves to the SAME unique gold. 8B
  primary; deterministic fallback strips a qualifier or **drops the entity-type noun**
  ("trade"/"term sheet"/"instrument") before the ID. vague==well_formed only 9/150.
- **lazy** — sloppy real-user register (lowercase chrome, typos, terse) with anchors
  verbatim. 8B primary; we **restore each anchor's casing into the LLM output before
  the guard** (a lazy user lowercases the chrome but the ID must survive) → 126/150 LLM,
  0/150 equal to well_formed. Deterministic fallback = lowercase + restore anchors + drop "?".
- **unanswerable** (INVERSE guard) — the asked field is replaced by a plausible-but-
  **corpus-absent** concept; the real entity is kept; the only correct answer is a
  **refusal**. `gold_answer={"insufficient_context": true}`, `gold_source_uids=[]`,
  `gold_source_extract={}`, plus `unanswerable_concept` + `unanswerable_reason`.

## The absence guarantee is what makes "refusal is correct" rigorous
`CorpusProbe` builds a lowercased blob of every row's `serialize_record()` text + all
field values, plus the set of normalized `SYNONYMS` keys. A concept is **absent** iff
(a) `normalize_header(concept)` is not a synonym/canonical field key AND (b) the phrase
is not a substring of the blob. **All 150 unanswerable concepts (32 distinct) pass**,
re-verified inside the audit. Mined the S16.1 CSA-gloss class for the seed ("Custodial
Account"); the rest are field-appropriate absent terms (SEDOL/WKN/RIC for identifiers,
greeks gamma/theta/convexity for positions, "rehypothecation right"/"haircut percentage"/
"novation date"/"arbitration venue"/"first coupon date" for ISDA/term-sheet fields).
`vega`/`carry` were rejected by the probe (substring-present) — the check earns its keep.

## Guards are programmatic post-checks with retry-then-deterministic-repair
Every LLM variant is validated; on failure it retries once, then falls back to a
deterministic phrasing (never crashes, never blanks). Repairs on the full run:
**vague 29/150, lazy 24/150, unanswerable 8/150**; the 8B was strongest on
unanswerable (142 LLM) and lazy (126), weakest on vague (121) — it sometimes mangles
the ID or won't loosen, so the noun-drop fallback carries those.

## Audit (`eval/qa/review/s17_audit.{json,md}`) — ALL 11 CORE CHECKS PASS, 0 failures
750 records · 150 paired base groups · all 5 tiers each · corpus_hash on every record ·
**well_formed == reconstructed template 150/150** · **tiers 1-4 gold (answer+uids+extract)
byte-identical to base 150/150** · **entity anchor verbatim in tiers 1-4 150/150** ·
carry-metadata pinned 150/150 · **unanswerable absent-verified 150/150** · refusal-gold
well-formed 150/150 · base `dataset.jsonl` md5 `7fc324…` **unchanged**.

## 8B phrasing quality + judge noise (matters for Stage B)
- Phrasings are genuinely register-distinct (e.g. qa-0033: well_formed "Is a CSA in
  place for Halcyon Holdings?" → vague "is there a csa for Halcyon Holdings?" → lazy
  "csa 4 Halcyon Holdings?" → unanswerable "Is there a custodial account setup for
  Halcyon Holdings?").
- **The 8B answerability judge is NOISY** (confirms S16.1): the spot-check scored
  vague 15/15 but lazy 13/15 — both "misses" ("get FIXED_BOND AUD ids pls", "XTSE FX
  ids pls") are perfectly answerable terse phrasings the 8B couldn't map. For
  trustworthy per-item answerability in Stage B, use a **bigger node1 judge**
  (gemma2:9b or qwen2.5:32b — both installed on node1).
- The 8B occasionally **embellishes unanswerable list/table phrasings** (adds framing
  like "trades executed by CREDIT") but the absent concept + all anchors survive, so
  refusal stays the correct gold.

## Ops / reproducibility
- `gen_tiered.py --no-llm` runs fully deterministic on the laptop (no GPU) for dev; the
  150-item 8B run on node1 took **252 s** (~450 calls), `OLLAMA_KEEP_ALIVE=10m`.
- Param re-derivation, well_formed reconstruction, and the absence probe are
  host-independent (same corpus) → the audit was re-run on the laptop and reproduced
  all 11 PASSes against the node1-generated file (transit-integrity check).
- Files: `eval/qa/dataset_tiered.jsonl`, `eval/qa/gen_tiered.py`,
  `eval/qa/audit_tiered.py`, `eval/qa/review/s17_audit.{json,md}` (synced to laptop + node1).

## Stage B.1 — refusal scoring + tier-aware aggregation (DONE 2026-06-25)
- **`reward.py` refusal branch** (`is_refusal_gold(gold)` = `dict` with truthy
  `insufficient_context`; a `table` gold dict is NOT a refusal). On a refusal item:
  answer = **1.0 iff the model declared `insufficient_context`** else 0.0; source-F1 =
  **1.0 iff it cites nothing** else 0.0 (this is exactly `prf1(cited, ∅)`: a clean
  refusal is `(∅,∅)→1.0`, any over-citation `→0.0`). `combined = 0.6·answer + 0.4·srcF1`,
  `grounded_correct = answer_correct`. Branch runs BEFORE the typed scorers so
  `float(dict)` never crashes. The 4 answerable tiers are byte-for-byte unchanged
  (full S13 suite still green). New `RewardResult` fields: `phrasing_tier`, `base_id`,
  `is_refusal`.
- **`score.py`**: `phrasing_tier`/`base_id` flow QAItem→predictions→summary; new
  `by_phrasing_tier` block (per-tier n, combined, answer, srcF1, grounded,
  insufficient-ctx rate; **`refusal_accuracy`** = frac of refusal-gold items correctly
  refused, emitted only for the unanswerable tier). MLflow gets `backend` +
  `phrasing_tier` distribution tags and per-tier metrics. Added `--data` alias for
  `--dataset`, `--agent-max-iters` alias for `--max-iters`, and the `genlocal`
  backend-label (so the single-pass MLflow `backend` tag reads `genlocal`, not `http`).
- **Tests:** `eval/qa/tests/test_refusal.py` (correct-refusal→1.0, fabricated-on-
  unanswerable→0.0, every base type, tier carried, answerable unchanged). `pytest
  eval/qa/tests -q` = **24 passed** (laptop; node1 tabcl has no pytest — pure-Python
  logic is identical).
- **SMOKE on node1** (live `/retrieve`@:8000, 8B, `--limit 10` over 5 tiers incl. 2
  unanswerable): single-pass (genlocal) **2.05 s/item** mean (max 4.66), agentic
  (max_iters=3) **8.11 s/item** mean (max 16.6, n_rounds mostly 1, a few 2-3). Both
  rc=0, `by_phrasing_tier` populated, unanswerable `refusal_accuracy` computed (0.5 =
  1/2 on the tiny sample), no tier-5 crash. Full 750×2 ≈ **~30-45 min single-pass +
  ~1.5-2.5 h agentic** on node1.
- **Driver handed back** (NOT executed): `eval/qa/run_tiered_bench.sh` — runs both
  backends over all 750, writes `results/tiered_singlepass/` + `results/tiered_agentic/`,
  MLflow run names `qa-eval--llama3_8b--tiered-{singlepass,agentic}`, tee'd to
  `results/_bench_s17.log`, env-parameterized for `nohup … &` on node1.

## Open (for the full Stage B run, PM-launched)
- Bigger node1 judge for answerability + for any LLM-graded free-text tier scoring.
- Watch the **unanswerable text/number tiers**: in the smoke the 8B fabricated on
  `qa-0001…--unanswerable` (text) — refusal recall on the absent-concept tier is the
  headline metric to watch across the full 750.
